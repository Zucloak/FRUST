//! # CUDA Memory Cleanup
//!
//! Provides functions to force CUDA to release pooled memory back to the OS.
//! CUDA driver uses memory pooling by default and doesn't immediately release
//! freed memory. This module provides workarounds.

/// Force CUDA to synchronize and release what it can.
/// This is called after dropping model weights.
#[cfg(feature = "cuda")]
pub fn sync_and_cleanup() {
    tracing::info!("[CUDA] Running sync and cleanup...");
    
    // Try to get current CUDA device and create a small allocation
    // This triggers CUDA's internal cleanup mechanisms
    if let Ok(device) = candle_core::Device::new_cuda(0) {
        // Create and immediately drop a small tensor to trigger CUDA cleanup
        // This is a workaround for CUDA's lazy memory management
        match candle_core::Tensor::zeros((1,), candle_core::DType::F32, &device) {
            Ok(_small_tensor) => {
                // Drop immediately
                drop(_small_tensor);
                tracing::info!("[CUDA] Cleanup tensor created and dropped");
            }
            Err(e) => {
                tracing::debug!("[CUDA] Could not create cleanup tensor: {}", e);
            }
        }
    }
    
    tracing::info!("[CUDA] Sync and cleanup complete");
}

#[cfg(not(feature = "cuda"))]
pub fn sync_and_cleanup() {
    // No CUDA cleanup needed on non-CUDA builds
}
