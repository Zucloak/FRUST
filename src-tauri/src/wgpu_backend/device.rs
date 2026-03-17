//! # WebGPU Device Management
//!
//! Manages WebGPU device initialization, memory allocation, and kernel execution.
//! Includes hardware tier detection for unified memory optimization on iGPUs.

use anyhow::{Context, Result};
use std::sync::Arc;
use wgpu::{Device, Queue, Buffer, BufferDescriptor, BufferUsages, Features, Limits, AdapterInfo};

use super::hardware_tier::{HardwareTier, HardwareProfile, BufferStrategy};

/// WebGPU device wrapper for tensor operations.
pub struct WgpuDevice {
    pub(crate) device: Arc<Device>,
    pub(crate) queue: Arc<Queue>,
    /// Memory statistics
    stats: std::sync::atomic::AtomicU64,
    /// Hardware tier classification
    pub hardware_tier: HardwareTier,
    /// Hardware profile with detailed info
    pub hardware_profile: HardwareProfile,
    /// Buffer strategy based on hardware tier
    pub buffer_strategy: BufferStrategy,
}

impl WgpuDevice {
    /// Create a new WebGPU device with default settings.
    pub async fn new() -> Result<Self> {
        // Request a high-performance GPU adapter
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("Failed to find a suitable GPU adapter. Ensure your GPU drivers are up to date.")?;

        // Get adapter info for logging
        let info = adapter.get_info();
        tracing::info!(
            "WebGPU Adapter: {} ({:?}) on {:?}",
            info.name,
            info.device_type,
            info.backend
        );

        // Request device with features needed for ML workloads
        // Start with minimal features and check what's available
        let supported_features = adapter.features();
        let mut requested_features = Features::empty();
        
        // Only request features the adapter actually supports
        if supported_features.contains(Features::SHADER_F16) {
            requested_features |= Features::SHADER_F16;
            tracing::info!("GPU supports SHADER_F16 - enabling");
        } else {
            tracing::warn!("GPU does not support SHADER_F16 - using FP32 fallback");
        }
        
        if supported_features.contains(Features::FLOAT32_FILTERABLE) {
            requested_features |= Features::FLOAT32_FILTERABLE;
        }
        
        // Get adapter limits and use them as base
        let adapter_limits = adapter.limits();
        let limits = Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size.min(1024 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(4 * 1024 * 1024 * 1024),
            ..adapter_limits
        };
        
        tracing::info!("Requesting WebGPU device with features: {:?}", requested_features);
        tracing::debug!("Using limits: max_buffer_size={}MB", limits.max_buffer_size / (1024 * 1024));
        
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("FRUST WebGPU Device"),
                    required_features: requested_features,
                    required_limits: limits,
                },
                None,
            )
            .await
            .context("Failed to create WebGPU device. Your GPU may not support required features.")?;

        tracing::info!("WebGPU device created successfully");

        // Detect hardware tier and profile
        let hardware_profile = HardwareProfile::from_adapter(&adapter, &info);
        let hardware_tier = hardware_profile.tier;
        let buffer_strategy = match hardware_tier {
            HardwareTier::Integrated => {
                tracing::info!("Integrated GPU detected - using unified memory (zero-copy) strategy");
                BufferStrategy::UnifiedMemory
            }
            _ => {
                tracing::info!("Discrete GPU detected - using standard VRAM strategy");
                BufferStrategy::GpuOnly
            }
        };

        tracing::info!(
            "Hardware tier: {:?}, total VRAM: {}MB, buffer strategy: {:?}",
            hardware_tier,
            hardware_profile.total_vram / (1024 * 1024),
            buffer_strategy
        );

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            stats: std::sync::atomic::AtomicU64::new(0),
            hardware_tier,
            hardware_profile,
            buffer_strategy,
        })
    }

    /// Create a GPU buffer with the appropriate strategy for this hardware tier.
    /// For iGPUs (Integrated), uses MAP_READ | MAP_WRITE for zero-copy unified memory.
    /// For discrete GPUs, uses standard storage buffers.
    pub fn create_buffer(&self, size: u64, label: Option<&str>) -> Buffer {
        self.stats.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        
        match self.buffer_strategy {
            BufferStrategy::UnifiedMemory => {
                // iGPU: Create buffer with MAP_READ | MAP_WRITE for zero-copy access
                self.device.create_buffer(&BufferDescriptor {
                    label,
                    size,
                    usage: BufferUsages::STORAGE
                        | BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC
                        | BufferUsages::MAP_READ
                        | BufferUsages::MAP_WRITE,
                    mapped_at_creation: false,
                })
            }
            BufferStrategy::GpuOnly => {
                // Discrete GPU: Standard storage buffer
                self.device.create_buffer(&BufferDescriptor {
                    label,
                    size,
                    usage: BufferUsages::STORAGE
                        | BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            }
        }
    }
    
    /// Create a buffer specifically for KV cache with hardware-appropriate strategy.
    /// This is the primary method for KV cache allocation.
    pub fn create_kv_buffer(&self, size: u64, layer_idx: usize, label: Option<&str>) -> Buffer {
        let full_label = label.map(|l| format!("{} (layer {})", l, layer_idx));
        self.create_buffer(size, full_label.as_deref())
    }
    
    /// Notify that a buffer was destroyed (decrements allocated memory tracking).
    pub fn buffer_destroyed(&self, size: u64) {
        self.stats.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
    }

    /// Write data to a buffer.
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buffer, offset, data);
    }

    /// Submit a command buffer for execution.
    pub fn submit(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Get the underlying wgpu Device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Get the underlying wgpu Queue.
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Get total allocated memory in bytes.
    pub fn allocated_memory(&self) -> u64 {
        self.stats.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Create a compute pass encoder.
    pub fn create_compute_encoder(&self, label: Option<&str>) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label })
    }
}

impl std::fmt::Debug for WgpuDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuDevice")
            .field("allocated_memory", &self.allocated_memory())
            .finish()
    }
}
