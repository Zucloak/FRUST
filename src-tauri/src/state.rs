//! # Model State
//!
//! Thread-safe container for the `InferenceEngine` singleton.
//! Managed by Tauri's state system; lives for the application lifetime.

use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};
use anyhow::Result;

use crate::inference::{InferenceEngine, load_qwen25_model};
use crate::kv_cache::SparsityConfig;
use crate::stats::{sample_stats, SystemStats};

/// The Tauri-managed state struct.
pub struct ModelState {
    /// The active inference engine (None when no model is loaded).
    pub engine: Mutex<Option<InferenceEngine>>,
    /// Set to true to abort the current generation.
    pub cancel_flag: Arc<AtomicBool>,
}

impl ModelState {
    pub fn new() -> Self {
        Self {
            engine:      Mutex::new(None),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Is a model currently loaded?
    pub fn is_loaded(&self) -> bool {
        self.engine.lock().map(|g| g.is_some()).unwrap_or(false)
    }
    
    /// Get the model ID of the currently loaded model
    pub fn model_id(&self) -> Option<String> {
        self.engine.lock().ok()?.as_ref().map(|e| e.model_id.clone())
    }

    /// Load a model into the engine.  Emits structured progress events via `progress_cb`.
    pub async fn load(
        &self,
        model_id: &str,
        sparsity: SparsityConfig,
        progress_cb: impl Fn(crate::inference::DownloadProgress) + Send + Sync + 'static,
    ) -> Result<()> {
        let handle = load_qwen25_model(model_id, progress_cb).await?;
        let engine = InferenceEngine::new(handle, sparsity, model_id.to_string());
        
        // Handle poisoned mutex by recovering from it
        let mut guard = match self.engine.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("Recovering from poisoned mutex during load");
                e.into_inner()
            }
        };
        *guard = Some(engine);
        Ok(())
    }

    /// Unload the model — drops all tensors, achieving zero-idle footprint.
    pub fn unload(&self) {
        tracing::info!("Unloading model — freeing RAM/VRAM");
        // Clear the poison state and set to None
        match self.engine.lock() {
            Ok(mut guard) => {
                if let Some(mut engine) = guard.take() {
                    // Step 1: Clear KV cache
                    engine.handle.model.clear_kv_cache();
                    
                    // Step 2: Destroy GPU KV cache to free VRAM
                    #[cfg(feature = "wgpu")]
                    {
                        engine.handle.model.destroy_gpu_cache();
                        engine.handle.wgpu_engine = None;
                    }
                    
                    // Step 3: Drop engine - all CUDA/WebGPU resources are freed
                    // Note: CUDA uses memory pooling and may not immediately release to OS,
                    // but the memory will be available for reuse by the next model load
                    drop(engine);
                    tracing::info!("[Unload] Model engine dropped");
                    
                    // Step 4: Force CUDA memory cleanup
                    crate::cuda_cleanup::sync_and_cleanup();
                }
                *guard = None;
                tracing::info!("[Unload] Model unloaded successfully");
            }
            Err(e) => {
                // Mutex is poisoned, recover by clearing the poison
                let mut guard = e.into_inner();
                *guard = None;
            }
        }
    }

    /// Collect current system stats, including DMS metrics.
    pub fn system_stats(&self) -> SystemStats {
        let guard = match self.engine.lock() {
            Ok(g) => g,
            Err(e) => {
                // Recover from poisoned mutex
                e.into_inner()
            }
        };
        match guard.as_ref() {
            Some(engine) => {
                let cache_mb = engine.kv_cache_estimate_mb();
                let dm = engine.device_map_info();
                let sparsity_savings = engine.sparsity_savings_mb();
                let paging = engine.paging_active();
                let stats = sample_stats(cache_mb, sparsity_savings, dm.0, dm.1, paging);
                
                // Log WebGPU status for verification
                #[cfg(feature = "wgpu")]
                {
                    if let Some(ref gpu_cache) = engine.handle.gpu_kv_cache {
                        let gpu_stats = gpu_cache.stats();
                        tracing::info!(
                            "[WebGPU] GPU KV Cache: {} layers, {} tokens, {:.1}MB VRAM",
                            gpu_stats.num_layers,
                            gpu_stats.total_tokens,
                            gpu_stats.vram_used_mb
                        );
                    }
                    if let Some(ref wgpu_engine) = engine.handle.wgpu_engine {
                        tracing::info!(
                            "[WebGPU] Compute Engine: {:.1}MB VRAM allocated",
                            wgpu_engine.vram_usage_mb()
                        );
                    }
                }
                
                stats
            }
            None => sample_stats(0.0, 0.0, 0, 0, false),
        }
    }
    
    /// Check if WebGPU is active and return status info.
    #[cfg(feature = "wgpu")]
    pub fn wgpu_status(&self) -> Option<String> {
        let guard = self.engine.lock().ok()?;
        let engine = guard.as_ref()?;
        
        let mut status = String::new();
        
        if engine.handle.wgpu_engine.is_some() {
            status.push_str("WebGPU Compute Engine: ACTIVE\n");
        }
        if let Some(ref gpu_cache) = engine.handle.gpu_kv_cache {
            let stats = gpu_cache.stats();
            status.push_str(&format!(
                "GPU KV Cache: {} layers, {} tokens, {:.1}MB / {:.1}MB VRAM\n",
                stats.num_layers,
                stats.total_tokens,
                stats.vram_used_mb,
                stats.vram_budget_mb
            ));
        }
        
        if status.is_empty() {
            status.push_str("WebGPU: Initialized but no GPU resources allocated");
        }
        
        Some(status)
    }
    
    #[cfg(not(feature = "wgpu"))]
    pub fn wgpu_status(&self) -> Option<String> {
        None
    }

    /// Signal the running generation to cancel.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }
}

// DMS helper methods on InferenceEngine
impl InferenceEngine {
    /// Estimate KV-cache memory footprint based on sequence length.
    /// Uses seqlen_offset which tracks the current token position.
    pub fn kv_cache_estimate_mb(&self) -> f64 {
        // If WebGPU GPU KV cache is available, use its stats
        #[cfg(feature = "wgpu")]
        if let Some(ref gpu_cache) = self.handle.gpu_kv_cache {
            return gpu_cache.vram_mb();
        }
        
        // Estimate: 2 (K+V) * n_layers * n_heads * head_dim * seq_len * sizeof(f32)
        // For Qwen2.5-0.5B: 24 layers, 14 KV heads, 64 head dim
        let n_layers = 24;
        let n_kv_heads = 14;
        let head_dim = 64;
        let bytes_per_element = 4.0; // F32
        
        let seq_len = self.seq_len();
        if seq_len == 0 {
            return 0.0;
        }
        
        let total_elements = 2.0 * n_layers as f64 * n_kv_heads as f64 * head_dim as f64 * seq_len as f64;
        let bytes = total_elements * bytes_per_element;
        bytes / (1024.0 * 1024.0)
    }

    /// Returns (gpu_layers, cpu_layers) for the device map.
    pub fn device_map_info(&self) -> (usize, usize) {
        // Check if WebGPU engine is active
        #[cfg(feature = "wgpu")]
        if self.handle.wgpu_engine.is_some() {
            // WebGPU is active - all layers on GPU
            let n_layers = 24; // Default for Qwen2.5-0.5B
            return (n_layers, 0);
        }
        
        let is_gpu = !matches!(self.handle.device, candle_core::Device::Cpu);
        if is_gpu {
            // If on GPU, all layers are on GPU (simplified - actual layer splitting
            // would require modifying the model architecture)
            let n_layers = 24; // Default for Qwen2.5-0.5B
            (n_layers, 0)
        } else {
            (0, 24)
        }
    }

    /// Estimate sparsity savings from DMS/GPU KV cache.
    pub fn sparsity_savings_mb(&self) -> f64 {
        #[cfg(feature = "wgpu")]
        if let Some(ref gpu_cache) = self.handle.gpu_kv_cache {
            let stats = gpu_cache.stats();
            // Calculate savings from sparsity: capacity - used = savings
            if stats.total_capacity > stats.total_tokens {
                let saved_tokens = stats.total_capacity - stats.total_tokens;
                // Approximate bytes per token (F16 = 2 bytes, K+V = 2, layers, heads, head_dim)
                let bytes_per_token = 2.0 * 24.0 * 14.0 * 64.0 * 2.0;
                return (saved_tokens as f64 * bytes_per_token) / (1024.0 * 1024.0);
            }
        }
        
        // Check DMS cache for CPU sparsity savings
        if let Some(ref dms) = self.handle.dms_cache {
            let stats = dms.stats();
            if stats.total_evicted > 0 {
                let bytes_per_token = 2.0 * 24.0 * 14.0 * 64.0 * 4.0; // F32
                return (stats.total_evicted as f64 * bytes_per_token) / (1024.0 * 1024.0);
            }
        }
        
        0.0
    }

    /// Check if virtual paging is active (memory pressure on GPU).
    /// Only returns true when VRAM usage is high (>80% of budget).
    pub fn paging_active(&self) -> bool {
        #[cfg(feature = "wgpu")]
        if let Some(ref gpu_cache) = self.handle.gpu_kv_cache {
            let stats = gpu_cache.stats();
            // Only show paging warning when VRAM usage exceeds 80%
            if stats.vram_budget_mb > 0.0 {
                let usage_pct = stats.vram_used_mb / stats.vram_budget_mb * 100.0;
                return usage_pct > 80.0;
            }
        }
        false
    }
}
