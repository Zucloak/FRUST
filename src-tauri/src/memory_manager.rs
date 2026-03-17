//! # Tiered-Tensor Memory Manager
//!
//! Implements a hardware-aware memory hierarchy for model inference:
//! - **Hardware sensing**: detects available VRAM (NVIDIA via nvidia-smi) and System RAM (sysinfo).
//! - **Layer splitting**: computes a per-layer `DeviceMap` that pins hot layers to GPU and
//!   offloads the rest to CPU, using a greedy bin-packing algorithm.
//! - **Virtual paging**: when VRAM is critically low, `LayerPager` streams individual layers
//!   from CPU→GPU on-the-fly during the forward pass (NVIDIA Dynamo-style).
//! - **RAM pressure monitoring**: periodic sampler for the stats pipeline.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

/// Compare two `Device` values.
/// candle's `Device` doesn't implement `PartialEq`, so we compare via Debug.
fn device_same(a: &Device, b: &Device) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

// ─── Hardware Profile ────────────────────────────────────────────────────────

/// Snapshot of available compute resources at model-load time.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HardwareProfile {
    /// Total system RAM in MB
    pub ram_total_mb: f64,
    /// Available (free) system RAM in MB
    pub ram_available_mb: f64,
    /// Total VRAM in MB (0 if no GPU)
    pub vram_total_mb: f64,
    /// Free VRAM in MB (0 if no GPU)
    pub vram_free_mb: f64,
    /// Whether a CUDA GPU was detected
    pub has_cuda: bool,
    /// Whether Metal (Apple GPU) was detected
    pub has_metal: bool,
    /// Whether this is a unified memory architecture (Apple Silicon)
    pub unified_memory: bool,
}

impl HardwareProfile {
    /// Probe the current machine for available compute resources.
    pub fn detect() -> Self {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_memory();

        let ram_total_mb = sys.total_memory() as f64 / 1024.0 / 1024.0;
        let ram_available_mb = sys.available_memory() as f64 / 1024.0 / 1024.0;

        let (vram_total_mb, vram_free_mb) = query_vram();

        let has_cuda = vram_total_mb > 0.0 || cfg!(feature = "cuda");
        let has_metal = cfg!(feature = "metal");
        let unified_memory = has_metal; // Apple Silicon = unified

        tracing::info!(
            "HardwareProfile: RAM {:.0}/{:.0} MB, VRAM {:.0}/{:.0} MB, CUDA={}, Metal={}",
            ram_available_mb, ram_total_mb, vram_free_mb, vram_total_mb, has_cuda, has_metal
        );

        Self {
            ram_total_mb,
            ram_available_mb,
            vram_total_mb,
            vram_free_mb,
            has_cuda,
            has_metal,
            unified_memory,
        }
    }

    /// Best available device (used as primary for DeviceMap).
    /// Priority: CUDA > Metal > CPU
    pub fn primary_device(&self) -> Result<Device> {
        #[cfg(feature = "cuda")]
        {
            tracing::info!("[CUDA] Feature enabled, has_cuda={}", self.has_cuda);
            if self.has_cuda {
                match Device::new_cuda(0) {
                    Ok(d) => {
                        tracing::info!("[CUDA] Device created successfully!");
                        return Ok(d);
                    }
                    Err(e) => tracing::error!("[CUDA] Device::new_cuda(0) failed: {e}"),
                }
            }
        }
        
        #[cfg(not(feature = "cuda"))]
        {
            tracing::debug!("[CUDA] Feature NOT enabled - compiling without CUDA support");
        }

        #[cfg(feature = "metal")]
        {
            if self.has_metal {
                match Device::new_metal(0) {
                    Ok(d) => return Ok(d),
                    Err(e) => tracing::warn!("Metal init failed: {e}"),
                }
            }
        }

        tracing::warn!("[DEVICE] Falling back to CPU - no GPU acceleration available");
        Ok(Device::Cpu)
    }
}

/// Query VRAM via nvidia-smi (Windows/Linux).
/// Returns (total_mb, free_mb).
fn query_vram() -> (f64, f64) {
    use std::process::Command;
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;

    // On Windows, hide the console window to prevent CMD popup
    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x08000000;

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]);
    
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd.output();

    match out {
        Ok(output) if output.status.success() => {
            let s = String::from_utf8_lossy(&output.stdout);
            let mut parts = s.trim().splitn(2, ',');
            let total = parts.next().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let free  = parts.next().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);
            (total, free)
        }
        _ => (0.0, 0.0),
    }
}

// ─── Device Map ──────────────────────────────────────────────────────────────

/// Per-layer device assignment for the transformer model.
///
/// Uses greedy bin-packing: fill GPU VRAM with layers from layer 0 upward,
/// then spill remaining layers to CPU.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DeviceMap {
    /// Device assigned to each layer (index = layer index)
    pub layer_devices: Vec<DeviceKind>,
    /// How many layers live on GPU
    pub gpu_layers: usize,
    /// How many layers live on CPU
    pub cpu_layers: usize,
    /// Whether layer paging is needed (VRAM < single layer)
    pub paging_required: bool,
}

/// Simplified device kind for serialization to the frontend.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Gpu,
    Cpu,
}

impl DeviceMap {
    /// Compute the optimal layer→device assignment.
    ///
    /// # Arguments
    /// - `num_layers`:       total transformer layers
    /// - `layer_weight_mb`:  estimated weight size per layer in MB
    /// - `profile`:          detected hardware capabilities
    /// - `vram_reserve_mb`:  VRAM headroom to keep for KV-cache + activations (default: 512 MB)
    pub fn compute(
        num_layers: usize,
        layer_weight_mb: f64,
        profile: &HardwareProfile,
        vram_reserve_mb: f64,
    ) -> Self {
        // If no GPU or unified memory, everything is on the same "device"
        if !profile.has_cuda && !profile.has_metal {
            tracing::info!("DeviceMap: no GPU → all {} layers on CPU", num_layers);
            return Self {
                layer_devices: vec![DeviceKind::Cpu; num_layers],
                gpu_layers: 0,
                cpu_layers: num_layers,
                paging_required: false,
            };
        }

        // For unified memory (Metal), all layers share the same memory pool
        if profile.unified_memory {
            tracing::info!("DeviceMap: unified memory → all {} layers on GPU", num_layers);
            return Self {
                layer_devices: vec![DeviceKind::Gpu; num_layers],
                gpu_layers: num_layers,
                cpu_layers: 0,
                paging_required: false,
            };
        }

        // Greedy bin-packing: fill VRAM from layer 0 upward
        let usable_vram = (profile.vram_free_mb - vram_reserve_mb).max(0.0);
        let max_gpu_layers = if layer_weight_mb > 0.0 {
            (usable_vram / layer_weight_mb).floor() as usize
        } else {
            num_layers
        };
        let gpu_layers = max_gpu_layers.min(num_layers);
        let cpu_layers = num_layers - gpu_layers;

        // If we can't even fit one layer, enable paging
        let paging_required = gpu_layers == 0 && (profile.has_cuda || profile.has_metal);

        let mut layer_devices = vec![DeviceKind::Gpu; gpu_layers];
        layer_devices.extend(vec![DeviceKind::Cpu; cpu_layers]);

        tracing::info!(
            "DeviceMap: {} GPU layers, {} CPU layers (layer={:.1}MB, usable VRAM={:.0}MB, paging={})",
            gpu_layers, cpu_layers, layer_weight_mb, usable_vram, paging_required
        );

        Self { layer_devices, gpu_layers, cpu_layers, paging_required }
    }

    /// Estimate per-layer weight size from model config dimensions.
    ///
    /// Each decoder layer has:
    /// - Attention: Q, K, V, O projections + RoPE (negligible) + norms
    /// - MLP: gate_proj, up_proj, down_proj
    /// - 2 × RMSNorm (small)
    ///
    /// Returns size in MB for F16 weights.
    pub fn estimate_layer_weight_mb(
        hidden_size: usize,
        intermediate_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        dtype_bytes: usize, // 2 for f16/bf16, 4 for f32
    ) -> f64 {
        let qkv_dim = num_attention_heads * head_dim
            + 2 * num_key_value_heads * head_dim;
        let attn_params = hidden_size * qkv_dim       // Q, K, V projections
            + num_attention_heads * head_dim * hidden_size; // O projection
        let mlp_params = hidden_size * intermediate_size * 3; // gate + up + down
        let norm_params = hidden_size * 2;              // input_ln + post_attn_ln

        let total_params = attn_params + mlp_params + norm_params;
        (total_params * dtype_bytes) as f64 / (1024.0 * 1024.0)
    }

    /// Get the `candle_core::Device` for a given layer index.
    pub fn device_for_layer(&self, layer_idx: usize, gpu_device: &Device) -> Device {
        match self.layer_devices.get(layer_idx) {
            Some(DeviceKind::Gpu) => gpu_device.clone(),
            _ => Device::Cpu,
        }
    }
}

// ─── Layer Pager ─────────────────────────────────────────────────────────────

/// Virtual paging engine for extreme low-VRAM scenarios.
///
/// When the `DeviceMap` determines that no layers fit in VRAM but a GPU is
/// available, the pager copies individual layer weights from CPU→GPU just
/// before each layer's forward pass, then drops the GPU copy immediately after.
///
/// This is much slower than pinned layers (~2× overhead per layer from the
/// PCIe transfer) but allows running models that exceed available VRAM.
pub struct LayerPager {
    /// Whether paging is currently active
    active: AtomicBool,
    /// Target GPU device for the page-in
    gpu_device: Device,
}

impl LayerPager {
    pub fn new(gpu_device: Device, initially_active: bool) -> Self {
        Self {
            active: AtomicBool::new(initially_active),
            gpu_device,
        }
    }

    /// Check whether paging is currently active.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Activate or deactivate paging.
    pub fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::Relaxed);
    }

    /// Page a tensor from CPU into VRAM for the duration of a computation.
    ///
    /// Returns the tensor on the GPU device. The caller should use this tensor
    /// for the forward pass and then let it drop (freeing the GPU copy).
    pub fn page_in(&self, tensor: &Tensor) -> Result<Tensor> {
        if !self.is_active() || device_same(tensor.device(), &self.gpu_device) {
            return Ok(tensor.clone());
        }
        tensor.to_device(&self.gpu_device)
            .context("LayerPager: page_in transfer CPU→GPU")
    }

    /// Transfer a tensor back to CPU after a layer's forward pass.
    /// Only needed when the next layer is also on CPU.
    pub fn page_out(&self, tensor: &Tensor) -> Result<Tensor> {
        if !self.is_active() || device_same(tensor.device(), &Device::Cpu) {
            return Ok(tensor.clone());
        }
        tensor.to_device(&Device::Cpu)
            .context("LayerPager: page_out transfer GPU→CPU")
    }

    /// Reference to the GPU device.
    pub fn gpu_device(&self) -> &Device {
        &self.gpu_device
    }
}

// ─── RAM Pressure Monitor ────────────────────────────────────────────────────

/// Lightweight RAM pressure indicator.
///
/// Returns a percentage (0–100) representing how much memory pressure
/// the system is under. >80% triggers aggressive KV-cache pruning.
pub struct RamPressureMonitor;

impl RamPressureMonitor {
    /// Sample the current RAM pressure as a percentage.
    pub fn sample() -> f64 {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_memory();

        let total = sys.total_memory() as f64;
        let available = sys.available_memory() as f64;

        if total > 0.0 {
            ((total - available) / total * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        }
    }

    /// Estimate sparsity savings in MB.
    ///
    /// Compares what the KV-cache *would* be at full size vs its current size.
    /// - `current_cache_mb`: actual cache footprint
    /// - `total_tokens_seen`: number of tokens that have passed through
    /// - `bytes_per_token_per_layer`: 2 * n_heads * head_dim * sizeof(f16)
    /// - `n_layers`: number of transformer layers
    pub fn estimate_sparsity_savings(
        current_cache_mb: f64,
        total_tokens_seen: usize,
        bytes_per_token_per_layer: usize,
        n_layers: usize,
    ) -> f64 {
        let hypothetical_mb = (total_tokens_seen * bytes_per_token_per_layer * n_layers) as f64
            / (1024.0 * 1024.0);
        (hypothetical_mb - current_cache_mb).max(0.0)
    }
}
