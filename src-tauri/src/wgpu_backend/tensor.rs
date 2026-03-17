//! # WebGPU Tensor
//!
//! GPU-allocated tensor with shape and dtype metadata.

use anyhow::{Context, Result};
use wgpu::Buffer;
use std::sync::Arc;
use super::WgpuDevice;

/// Data type for tensor elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit floating point
    F32,
    /// 16-bit floating point (IEEE 754 half precision)
    F16,
    /// 16-bit brain floating point (BF16)
    BF16,
    /// 32-bit signed integer
    I32,
    /// 8-bit unsigned integer
    U8,
}

impl DType {
    /// Size in bytes for this data type.
    pub fn size_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::BF16 => 2,
            DType::I32 => 4,
            DType::U8 => 1,
        }
    }
}

/// A tensor stored on the GPU.
#[derive(Clone)]
pub struct WgpuTensor {
    /// The GPU buffer containing the tensor data
    pub(crate) buffer: Arc<Buffer>,
    /// Shape of the tensor (e.g., [batch, seq, hidden])
    pub(crate) shape: Vec<usize>,
    /// Data type of elements
    pub(crate) dtype: DType,
    /// Strides for each dimension
    pub(crate) strides: Vec<usize>,
    /// Reference to the device
    pub(crate) device: Arc<WgpuDevice>,
}

impl WgpuTensor {
    /// Create a new tensor from a buffer.
    pub fn new(
        buffer: Arc<Buffer>,
        shape: Vec<usize>,
        dtype: DType,
        device: Arc<WgpuDevice>,
    ) -> Self {
        let strides = compute_strides(&shape);
        Self { buffer, shape, dtype, strides, device }
    }

    /// Create a tensor from CPU data.
    pub fn from_data<T: bytemuck::Pod>(
        data: &[T],
        shape: Vec<usize>,
        dtype: DType,
        device: Arc<WgpuDevice>,
    ) -> Result<Self> {
        let expected_elements: usize = shape.iter().product();
        let actual_elements = data.len();
        
        if expected_elements != actual_elements {
            anyhow::bail!(
                "Shape mismatch: expected {} elements, got {}",
                expected_elements, actual_elements
            );
        }

        let bytes = bytemuck::cast_slice(data);
        let buffer = device.create_buffer(bytes.len() as u64, Some("tensor_buffer"));
        device.write_buffer(&buffer, 0, bytes);

        Ok(Self::new(Arc::new(buffer), shape, dtype, device))
    }

    /// Create a zeros tensor.
    pub fn zeros(shape: Vec<usize>, dtype: DType, device: Arc<WgpuDevice>) -> Result<Self> {
        let num_elements: usize = shape.iter().product();
        let bytes = num_elements * dtype.size_bytes();
        let buffer = device.create_buffer(bytes as u64, Some("zeros_tensor"));
        // Buffer is zero-initialized by default in WebGPU
        Ok(Self::new(Arc::new(buffer), shape, dtype, device))
    }

    /// Get the number of elements in the tensor.
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Get the size in bytes.
    pub fn nbytes(&self) -> usize {
        self.num_elements() * self.dtype.size_bytes()
    }

    /// Get the shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get the data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the underlying buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Reshape the tensor (no data copy).
    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        let new_elements: usize = shape.iter().product();
        if new_elements != self.num_elements() {
            anyhow::bail!(
                "Cannot reshape: {} elements -> {} elements",
                self.num_elements(), new_elements
            );
        }
        let strides = compute_strides(&shape);
        Ok(Self {
            buffer: self.buffer.clone(),
            shape,
            dtype: self.dtype,
            strides,
            device: self.device.clone(),
        })
    }

    /// Read tensor data back to CPU.
    pub async fn to_cpu<T: bytemuck::Pod>(&self) -> Result<Vec<T>> {
        let bytes = self.nbytes();
        let staging_buffer = self.device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_buffer"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_compute_encoder(Some("copy_to_cpu"));
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging_buffer, 0, bytes as u64);
        self.device.submit(encoder);

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.device().poll(wgpu::Maintain::Wait);

        rx.await.context("Failed to map staging buffer")??;

        let data = buffer_slice.get_mapped_range();
        let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buffer.unmap();

        Ok(result)
    }
}

impl std::fmt::Debug for WgpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuTensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("nbytes", &self.nbytes())
            .finish()
    }
}

/// Compute strides for contiguous tensor layout.
fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    if ndim == 0 {
        return vec![];
    }
    let mut strides = vec![1; ndim];
    for i in (0..ndim - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}
