//! # WebGPU Compute Kernels
//!
//! Pre-compiled WGSL compute shaders for tensor operations.

use wgpu::{Device, ShaderModule, ComputePipeline, BindGroupLayout, PipelineLayout};

/// Kernel manager for WebGPU compute operations.
pub struct KernelManager {
    // Basic operations
    pub add_kernel: ComputePipeline,
    pub mul_kernel: ComputePipeline,
    pub sub_kernel: ComputePipeline,
    pub div_kernel: ComputePipeline,
    
    // Activation functions
    pub relu_kernel: ComputePipeline,
    pub silu_kernel: ComputePipeline,
    pub gelu_kernel: ComputePipeline,
    pub softmax_kernel: ComputePipeline,
    
    // Normalization
    pub rms_norm_kernel: ComputePipeline,
    pub layer_norm_kernel: ComputePipeline,
    
    // Matrix operations
    pub matmul_kernel: ComputePipeline,
    pub matmul_transpose_kernel: ComputePipeline,
    
    // Attention
    pub attention_kernel: ComputePipeline,
    pub rope_kernel: ComputePipeline,
    
    // Reduction
    pub sum_kernel: ComputePipeline,
    pub max_kernel: ComputePipeline,
    
    // Gated DeltaNet - Parallel Scan (uses separate bind group layout)
    pub parallel_scan_kernel: ComputePipeline,
    /// Bind group layout for parallel scan kernel (5 bindings)
    pub parallel_scan_bind_layout: BindGroupLayout,
}

impl KernelManager {
    /// Create and compile all kernels.
    pub fn new(device: &Device) -> Self {
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tensor_bind_layout"),
            entries: &[
                // Input tensor A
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
                // Input tensor B (or output for unary ops)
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
                // Output tensor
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
                // Parameters (shape info, scalars, etc.)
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kernel_pipeline_layout"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });

        // Create parallel scan bind group layout (5 bindings for Gated DeltaNet)
        let parallel_scan_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("parallel_scan_bind_layout"),
            entries: &[
                // Binding 0: Input values (read-only)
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
                // Binding 1: Gates (read-only)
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
                // Binding 2: Output values (read-write)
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
                // Binding 3: Output gates (read-write)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Binding 4: Parameters (uniform)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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

        let parallel_scan_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("parallel_scan_pipeline_layout"),
            bind_group_layouts: &[&parallel_scan_bind_layout],
            push_constant_ranges: &[],
        });

        Self {
            add_kernel: create_add_kernel(device, &pipeline_layout),
            mul_kernel: create_mul_kernel(device, &pipeline_layout),
            sub_kernel: create_sub_kernel(device, &pipeline_layout),
            div_kernel: create_div_kernel(device, &pipeline_layout),
            relu_kernel: create_relu_kernel(device, &pipeline_layout),
            silu_kernel: create_silu_kernel(device, &pipeline_layout),
            gelu_kernel: create_gelu_kernel(device, &pipeline_layout),
            softmax_kernel: create_softmax_kernel(device, &pipeline_layout),
            rms_norm_kernel: create_rms_norm_kernel(device, &pipeline_layout),
            layer_norm_kernel: create_layer_norm_kernel(device, &pipeline_layout),
            matmul_kernel: create_matmul_kernel(device, &pipeline_layout),
            matmul_transpose_kernel: create_matmul_transpose_kernel(device, &pipeline_layout),
            attention_kernel: create_attention_kernel(device, &pipeline_layout),
            rope_kernel: create_rope_kernel(device, &pipeline_layout),
            sum_kernel: create_sum_kernel(device, &pipeline_layout),
            max_kernel: create_max_kernel(device, &pipeline_layout),
            parallel_scan_kernel: create_parallel_scan_kernel(device, &parallel_scan_pipeline_layout),
            parallel_scan_bind_layout,
        }
    }
}

// ─── Kernel Creation Functions ────────────────────────────────────────────────

fn create_add_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("add_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/add.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("add_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_mul_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mul_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mul.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mul_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_sub_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sub_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sub.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sub_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_div_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("div_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/div.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("div_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_relu_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relu_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/relu.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relu_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_silu_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("silu_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/silu.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("silu_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_gelu_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gelu_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gelu.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gelu_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_softmax_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("softmax_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/softmax.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("softmax_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_rms_norm_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rms_norm_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rms_norm.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("rms_norm_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_layer_norm_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("layer_norm_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/layer_norm.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("layer_norm_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_matmul_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("matmul_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/matmul.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("matmul_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_matmul_transpose_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("matmul_transpose_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/matmul_transpose.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("matmul_transpose_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_attention_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("attention_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/attention.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("attention_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_rope_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rope_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rope.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("rope_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_sum_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sum_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sum.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sum_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn create_max_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("max_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/max.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("max_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

// ─── Gated DeltaNet Kernels ─────────────────────────────────────────────────────

/// Create parallel scan kernel for Gated DeltaNet recurrent state updates.
///
/// This kernel implements the Blelloch work-efficient parallel prefix scan
/// algorithm for computing recurrent state updates in O(log N) parallel time:
///
/// S_t = S_{t-1} × g_t + input_t
///
/// The gated delta monoid operation is:
/// (s1, g1) ⊗ (s2, g2) = (s2 + g2 × s1, g1 × g2)
fn create_parallel_scan_kernel(device: &Device, layout: &PipelineLayout) -> ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("parallel_scan_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/parallel_scan.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("parallel_scan_pipeline"),
        layout: Some(layout),
        module: &shader,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}
