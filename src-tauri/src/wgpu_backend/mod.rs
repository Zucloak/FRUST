//! # WebGPU Backend for Candle
//!
//! A custom WebGPU implementation that provides GPU acceleration on any GPU
//! (NVIDIA, AMD, Intel, Apple) without requiring CUDA Toolkit installation.
//!
//! This module implements the core tensor operations needed for transformer inference:
//! - Matrix multiplication (GEMM)
//! - Element-wise operations (add, mul, relu, silu, softmax)
//! - Layer normalization (RMSNorm)
//! - Rotary position embeddings (RoPE)
//!
//! ## Architecture
//!
//! The backend consists of:
//! 1. `WgpuDevice` - Manages the WebGPU device, queue, and command buffers
//! 2. `WgpuTensor` - GPU-allocated tensor data with shape and dtype metadata
//! 3. `WgpuKernel` - Pre-compiled compute shaders for each operation
//!
//! ## Usage
//!
//! ```rust,ignore
//! use crate::wgpu_backend::WgpuDevice;
//!
//! let device = WgpuDevice::new().await?;
//! let a = device.create_tensor(&[2.0, 3.0, 4.0], &[3])?;
//! let b = device.create_tensor(&[1.0, 2.0, 3.0], &[3])?;
//! let c = device.add(&a, &b)?;
//! ```

mod device;
mod tensor;
mod kernels;
mod ops;
pub mod compute_engine;
pub mod gpu_kv_cache;
pub mod hardware_tier;
pub mod tiered_kv_cache;
pub mod sparse_kv;

pub use device::WgpuDevice;
pub use tensor::{WgpuTensor, DType};
pub use ops::*;
pub use compute_engine::WebGpuEngine;
pub use gpu_kv_cache::{GpuKvCache, GpuKvCacheConfig, GpuKvCacheStats};
pub use hardware_tier::{HardwareTier, HardwareProfile, HardwareConfig, BufferStrategy, KvCacheConfig};
pub use tiered_kv_cache::{TieredKvCacheManager, KvCacheTier, KvBlock};
pub use sparse_kv::{SparseKvCache, SparseKvConfig, SaliencyScores, ActiveMask};

