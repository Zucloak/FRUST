//! # WebGPU Compute Engine — Q4_K Fused Dequant+MatMul
//!
//! Orchestrates the GPU-accelerated inference pipeline:
//! - Compiles the Q4_K dequant+matmul WGSL shader into a compute pipeline
//! - Manages ping-pong GPU buffers for layer-by-layer weight streaming
//! - Dispatches fused kernels that avoid CPU↔GPU roundtrips
//!
//! ## Memory Layout (GT 1030, 2GB VRAM)
//!
//! | Region          | Size   | Purpose                              |
//! |-----------------|--------|--------------------------------------|
//! | Ping buffer     | ~40MB  | Layer N weights (quantized)          |
//! | Pong buffer     | ~40MB  | Layer N+1 preload (async DMA)        |
//! | Activation buf  | ~8MB   | Input/output activations (F32)       |
//! | KV Cache        | ~1.5GB | Sparsified K/V tensors (F16)         |
//! | Overhead        | ~20MB  | Uniforms, staging, command buffers   |

use anyhow::{Context, Result};
use std::sync::Arc;
use wgpu;

use super::WgpuDevice;

/// Size of a Q4_K super-block in bytes (256 weights per block).
const Q4K_BLOCK_BYTES: usize = 144;
/// Number of weights per Q4_K super-block.
const QK_K: usize = 256;

/// Parameters passed as a uniform buffer to the Q4K matmul shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q4kMatmulParams {
    m: u32,              // Input rows (batch × seq_len)
    k: u32,              // Input dimension (hidden_size)
    n: u32,              // Output dimension (out_features)
    blocks_per_row: u32, // = K / QK_K
}

/// Ping-pong buffer pair for zero-stall layer streaming.
struct PingPongBuffers {
    /// Buffer currently being computed on
    active: wgpu::Buffer,
    /// Buffer being pre-loaded with the next layer
    staging: wgpu::Buffer,
    /// Size of each buffer in bytes
    buffer_size: u64,
}

impl PingPongBuffers {
    fn new(device: &WgpuDevice, size: u64) -> Self {
        let active = device.create_buffer(size, Some("Q4K Active Layer"));
        let staging = device.create_buffer(size, Some("Q4K Staging Layer"));
        Self {
            active,
            staging,
            buffer_size: size,
        }
    }

    /// Swap active ↔ staging (zero-copy pointer swap).
    fn swap(&mut self) {
        std::mem::swap(&mut self.active, &mut self.staging);
    }
}

/// The WebGPU Compute Engine for accelerated inference.
pub struct WebGpuEngine {
    /// The underlying WebGPU device.
    device: Arc<WgpuDevice>,
    /// Compiled compute pipeline for Q4K dequant+matmul.
    q4k_pipeline: wgpu::ComputePipeline,
    /// Bind group layout for the Q4K pipeline.
    q4k_bind_group_layout: wgpu::BindGroupLayout,
    /// Ping-pong buffers for layer weight streaming.
    layer_buffers: PingPongBuffers,
    /// Activation input buffer (F32).
    input_buffer: wgpu::Buffer,
    /// Activation output buffer (F32).
    output_buffer: wgpu::Buffer,
    /// Uniform parameter buffer.
    params_buffer: wgpu::Buffer,
    /// Staging buffer for CPU readback.
    readback_buffer: wgpu::Buffer,
    /// Maximum supported dimensions.
    max_m: u32,
    max_k: u32,
    max_n: u32,
}

impl WebGpuEngine {
    /// Create a new WebGPU compute engine.
    ///
    /// Compiles shaders, allocates buffers, and prepares the compute pipeline.
    pub async fn new(max_hidden: u32, max_intermediate: u32) -> Result<Self> {
        let device = Arc::new(WgpuDevice::new().await?);

        // Compile the Q4K dequant+matmul shader
        let shader_source = include_str!("shaders/q4k_matmul.wgsl");
        let shader_module = device.device().create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Q4K DequantMatMul Shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        // Bind group layout: input_acts, weight_blocks, output, params
        let bind_group_layout = device.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Q4K BindGroup Layout"),
            entries: &[
                // Input activations (F32, read)
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Weight blocks (Q4K raw bytes, read)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Output (F32, read_write)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Params (uniform)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Q4K Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Q4K DequantMatMul Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: "main",
            compilation_options: Default::default(),
        });

        // ─── Allocate buffers ────────────────────────────────────────────────

        // Layer weight buffer: largest layer is intermediate_size × hidden_size
        // Each weight is ~0.5625 bytes (144 bytes / 256 weights)
        let max_weights_per_layer = (max_intermediate as u64) * (max_hidden as u64);
        let max_blocks = (max_weights_per_layer + QK_K as u64 - 1) / QK_K as u64;
        let layer_buffer_size = max_blocks * Q4K_BLOCK_BYTES as u64;

        let layer_buffers = PingPongBuffers::new(&device, layer_buffer_size);

        // Input activation buffer: [max_seq_len, hidden_size] F32
        let max_seq = 2048u64; // max context window
        let input_size = max_seq * (max_hidden as u64) * 4; // F32 = 4 bytes
        let input_buffer = device.create_buffer(input_size, Some("Q4K Input Activations"));

        // Output activation buffer: [max_seq, intermediate_size] F32
        let output_size = max_seq * (max_intermediate as u64) * 4;
        let output_buffer = device.create_buffer(output_size, Some("Q4K Output Activations"));

        // Params uniform buffer
        let params_buffer = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("Q4K Params"),
            size: std::mem::size_of::<Q4kMatmulParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Readback buffer for copying results back to CPU
        let readback_buffer = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("Q4K Readback"),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        tracing::info!(
            "WebGPU Engine initialized: layer_buf={}MB, input={}MB, output={}MB",
            layer_buffer_size / 1024 / 1024,
            input_size / 1024 / 1024,
            output_size / 1024 / 1024
        );

        Ok(Self {
            device,
            q4k_pipeline: pipeline,
            q4k_bind_group_layout: bind_group_layout,
            layer_buffers,
            input_buffer,
            output_buffer,
            params_buffer,
            readback_buffer,
            max_m: max_seq as u32,
            max_k: max_hidden,
            max_n: max_intermediate,
        })
    }

    /// Upload quantized layer weights to the staging (ping-pong) buffer.
    ///
    /// Call this while the previous layer is being computed on the active buffer.
    pub fn preload_layer_weights(&self, q4k_data: &[u8]) {
        assert!(q4k_data.len() as u64 <= self.layer_buffers.buffer_size,
            "Layer weights ({} bytes) exceed buffer size ({} bytes)",
            q4k_data.len(), self.layer_buffers.buffer_size
        );
        self.device.write_buffer(&self.layer_buffers.staging, 0, q4k_data);
    }

    /// Swap ping-pong buffers after a layer computation completes.
    pub fn swap_layer_buffers(&mut self) {
        self.layer_buffers.swap();
    }

    /// Perform fused Q4K dequantize + matmul on the GPU.
    ///
    /// Computes: output[M, N] = input[M, K] @ Q4K_weights[N, K]^T
    ///
    /// The weights must already be in the active ping-pong buffer.
    pub fn dispatch_q4k_matmul(
        &self,
        input_data: &[f32],
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        assert!(m <= self.max_m, "M={m} exceeds max_m={}", self.max_m);
        assert!(k <= self.max_k, "K={k} exceeds max_k={}", self.max_k);
        assert!(n <= self.max_n, "N={n} exceeds max_n={}", self.max_n);

        // Upload input activations
        let input_bytes = bytemuck::cast_slice(input_data);
        self.device.write_buffer(&self.input_buffer, 0, input_bytes);

        // Upload params
        let params = Q4kMatmulParams {
            m,
            k,
            n,
            blocks_per_row: (k + QK_K as u32 - 1) / QK_K as u32,
        };
        self.device.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        // Create bind group
        let bind_group = self.device.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Q4K Dispatch"),
            layout: &self.q4k_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.input_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.layer_buffers.active.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.output_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.params_buffer.as_entire_binding() },
            ],
        });

        // Dispatch compute shader
        let mut encoder = self.device.create_compute_encoder(Some("Q4K MatMul"));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Q4K DequantMatMul Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.q4k_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);

            // Workgroup size is (16, 16), so dispatch ceil(N/16) × ceil(M/16)
            let wg_x = (n + 15) / 16;
            let wg_y = (m + 15) / 16;
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Copy output to readback buffer
        let copy_size = (m as u64) * (n as u64) * 4; // F32
        encoder.copy_buffer_to_buffer(&self.output_buffer, 0, &self.readback_buffer, 0, copy_size);

        self.device.submit(encoder);

        Ok(())
    }

    /// Read back the matmul result from GPU to CPU.
    ///
    /// Must be called after `dispatch_q4k_matmul` and GPU submission completes.
    pub async fn read_output(&self, m: u32, n: u32) -> Result<Vec<f32>> {
        let size = (m as u64) * (n as u64) * 4;

        let buffer_slice = self.readback_buffer.slice(..size);
        let (tx, rx) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        self.device.device().poll(wgpu::Maintain::Wait);
        rx.await
            .context("GPU readback channel closed")?
            .map_err(|e| anyhow::anyhow!("GPU buffer map failed: {e:?}"))?;

        let data = buffer_slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.readback_buffer.unmap();

        Ok(result)
    }

    /// Get the underlying WebGPU device.
    pub fn device(&self) -> &WgpuDevice {
        &self.device
    }

    /// Get a clone of the Arc to the WebGPU device.
    pub fn device_arc(&self) -> Arc<WgpuDevice> {
        self.device.clone()
    }

    /// Report VRAM usage.
    pub fn vram_usage_mb(&self) -> f64 {
        self.device.allocated_memory() as f64 / (1024.0 * 1024.0)
    }
}
