//! # GPU KV Cache — Sparsified Attention Cache on VRAM
//!
//! Stores the Key and Value tensors for attention layers directly on GPU VRAM
//! using F16 precision (half the memory of F32). Integrates with the
//! SparsifiedKVCache pruning logic to manage the 1.5GB VRAM budget.
//!
//! ## Memory Budget (GT 1030, 2GB total)
//!
//! - Layer weights (ping-pong): ~80MB
//! - Activations: ~16MB
//! - KV Cache: ~1.5GB → supports ~4096 tokens at 1.5B model scale
//! - Overhead: ~20MB

use anyhow::{Context, Result};
use std::collections::HashMap;
use wgpu;

use super::WgpuDevice;

/// Configuration for the GPU KV cache.
#[derive(Debug, Clone)]
pub struct GpuKvCacheConfig {
    /// Maximum VRAM budget in bytes for KV cache
    pub vram_budget_bytes: u64,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads (for KV, often num_kv_heads)
    pub num_kv_heads: usize,
    /// Dimension per head
    pub head_dim: usize,
    /// Maximum sequence length supported
    pub max_seq_len: usize,
}

impl Default for GpuKvCacheConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: 1536 * 1024 * 1024, // 1.5GB
            num_layers: 28,
            num_kv_heads: 2,
            head_dim: 128,
            max_seq_len: 4096,
        }
    }
}

/// A single layer's K and V cache on GPU.
struct LayerKvBuffers {
    /// Key cache: [seq_len, num_kv_heads, head_dim] as F16
    k_buffer: wgpu::Buffer,
    /// Value cache: [seq_len, num_kv_heads, head_dim] as F16
    v_buffer: wgpu::Buffer,
    /// Current sequence length stored
    seq_len: usize,
    /// Capacity (max tokens)
    capacity: usize,
}

/// GPU-resident KV cache manager.
pub struct GpuKvCache {
    device: std::sync::Arc<WgpuDevice>,
    config: GpuKvCacheConfig,
    layers: HashMap<usize, LayerKvBuffers>,
    /// Total VRAM used by KV cache
    total_vram_used: u64,
}

impl GpuKvCache {
    /// Create a new GPU KV cache with the given configuration.
    pub fn new(device: std::sync::Arc<WgpuDevice>, config: GpuKvCacheConfig) -> Result<Self> {
        let bytes_per_token_per_layer = (config.num_kv_heads * config.head_dim * 2 * 2) as u64; // K+V, F16=2bytes
        let total_bytes_needed = bytes_per_token_per_layer * config.max_seq_len as u64 * config.num_layers as u64;

        tracing::info!(
            "GPU KV Cache: {} layers × {} kv_heads × {} head_dim, max_seq={}, budget={}MB, needed={}MB",
            config.num_layers, config.num_kv_heads, config.head_dim,
            config.max_seq_len,
            config.vram_budget_bytes / 1024 / 1024,
            total_bytes_needed / 1024 / 1024,
        );

        // If needed > budget, reduce max_seq_len to fit
        let effective_max_seq = if total_bytes_needed > config.vram_budget_bytes {
            let tokens_per_byte = 1.0 / (bytes_per_token_per_layer * config.num_layers as u64) as f64;
            let max_tokens = (config.vram_budget_bytes as f64 * tokens_per_byte) as usize;
            tracing::warn!(
                "KV Cache budget exceeded, reducing max_seq from {} to {}",
                config.max_seq_len, max_tokens
            );
            max_tokens
        } else {
            config.max_seq_len
        };

        let mut cache = Self {
            device,
            config: config.clone(),
            layers: HashMap::new(),
            total_vram_used: 0,
        };

        // Pre-allocate buffers for all layers
        for layer_idx in 0..config.num_layers {
            cache.allocate_layer(layer_idx, effective_max_seq)?;
        }

        tracing::info!("GPU KV Cache allocated: {}MB VRAM", cache.total_vram_used / 1024 / 1024);

        Ok(cache)
    }

    /// Allocate K and V buffers for a single layer.
    fn allocate_layer(&mut self, layer_idx: usize, capacity: usize) -> Result<()> {
        let buffer_size = (self.config.num_kv_heads * self.config.head_dim * capacity * 2) as u64; // F16 = 2 bytes

        let k_buffer = self.device.create_buffer(
            buffer_size,
            Some(&format!("KV_K_L{}", layer_idx)),
        );
        let v_buffer = self.device.create_buffer(
            buffer_size,
            Some(&format!("KV_V_L{}", layer_idx)),
        );

        self.total_vram_used += buffer_size * 2; // K + V

        self.layers.insert(layer_idx, LayerKvBuffers {
            k_buffer,
            v_buffer,
            seq_len: 0,
            capacity,
        });

        Ok(())
    }

    /// Append K and V data to a layer's cache.
    ///
    /// Data should be F16-packed bytes: [new_tokens, num_kv_heads, head_dim] × 2 bytes.
    pub fn append_kv(&mut self, layer_idx: usize, k_data: &[u8], v_data: &[u8], new_tokens: usize) -> Result<()> {
        let layer = self.layers.get_mut(&layer_idx)
            .context(format!("Layer {} not found in GPU KV cache", layer_idx))?;

        if layer.seq_len + new_tokens > layer.capacity {
            // Evict oldest tokens (shift buffer) — in practice, the sparsification
            // logic would select which tokens to evict based on attention scores
            let evict_count = layer.seq_len + new_tokens - layer.capacity;
            tracing::debug!("KV L{}: evicting {} oldest tokens", layer_idx, evict_count);
            layer.seq_len = layer.seq_len.saturating_sub(evict_count);
        }

        let bytes_per_token = (self.config.num_kv_heads * self.config.head_dim * 2) as u64; // F16
        let offset = layer.seq_len as u64 * bytes_per_token;

        self.device.write_buffer(&layer.k_buffer, offset, k_data);
        self.device.write_buffer(&layer.v_buffer, offset, v_data);
        layer.seq_len += new_tokens;

        Ok(())
    }

    /// Reset all layers (new conversation).
    pub fn reset(&mut self) {
        for layer in self.layers.values_mut() {
            layer.seq_len = 0;
        }
    }
    
    /// Destroy all buffers and free VRAM.
    /// This is called when unloading the model.
    pub fn destroy(&mut self) {
        tracing::info!("[GPU KV Cache] Destroying {} layer buffers, freeing {}MB VRAM",
            self.layers.len(), self.total_vram_used / 1024 / 1024);
        
        // Notify the device of buffer destruction for memory tracking
        self.device.buffer_destroyed(self.total_vram_used);
        
        self.layers.clear();
        self.total_vram_used = 0;
    }
    
    /// Apply sparsification by evicting low-importance tokens.
    /// This implements a simple LRU-style eviction based on position.
    /// Returns the number of tokens evicted.
    pub fn sparsify(&mut self, eviction_ratio: f64, sink_tokens: usize) -> usize {
        if eviction_ratio <= 0.0 {
            return 0;
        }
        
        let mut total_evicted = 0;
        
        for (layer_idx, layer) in self.layers.iter_mut() {
            if layer.seq_len <= sink_tokens {
                continue;
            }
            
            // Calculate how many tokens to evict (keep sink tokens)
            let evictable = layer.seq_len.saturating_sub(sink_tokens);
            let to_evict = (evictable as f64 * eviction_ratio) as usize;
            
            if to_evict > 0 {
                // Simple eviction: shift out oldest tokens (after sink)
                // In a full implementation, this would use attention scores
                layer.seq_len = layer.seq_len.saturating_sub(to_evict);
                total_evicted += to_evict;
                
                tracing::trace!(
                    "[GPU KV Cache] Layer {}: evicted {} tokens, seq_len now {}",
                    layer_idx, to_evict, layer.seq_len
                );
            }
        }
        
        if total_evicted > 0 {
            tracing::info!(
                "[GPU KV Cache] Sparsification evicted {} total tokens ({:.0}% ratio)",
                total_evicted, eviction_ratio * 100.0
            );
        }
        
        total_evicted
    }
    
    /// Check if sparsification is needed based on capacity.
    pub fn needs_sparsification(&self, threshold_ratio: f64) -> bool {
        let total_tokens: usize = self.layers.values().map(|l| l.seq_len).sum();
        let total_capacity: usize = self.layers.values().map(|l| l.capacity).sum();
        
        if total_capacity == 0 {
            return false;
        }
        
        (total_tokens as f64 / total_capacity as f64) > threshold_ratio
    }

    /// Get the current sequence length for a layer.
    pub fn seq_len(&self, layer_idx: usize) -> usize {
        self.layers.get(&layer_idx).map_or(0, |l| l.seq_len)
    }

    /// Get total VRAM used by the KV cache in MB.
    pub fn vram_mb(&self) -> f64 {
        self.total_vram_used as f64 / (1024.0 * 1024.0)
    }

    /// Get the K buffer for a layer (for attention computation on GPU).
    pub fn k_buffer(&self, layer_idx: usize) -> Option<&wgpu::Buffer> {
        self.layers.get(&layer_idx).map(|l| &l.k_buffer)
    }

    /// Get the V buffer for a layer (for attention computation on GPU).
    pub fn v_buffer(&self, layer_idx: usize) -> Option<&wgpu::Buffer> {
        self.layers.get(&layer_idx).map(|l| &l.v_buffer)
    }

    /// Report cache statistics.
    pub fn stats(&self) -> GpuKvCacheStats {
        let total_tokens: usize = self.layers.values().map(|l| l.seq_len).sum();
        let total_capacity: usize = self.layers.values().map(|l| l.capacity).sum();

        GpuKvCacheStats {
            num_layers: self.config.num_layers,
            total_tokens,
            total_capacity,
            vram_used_mb: self.vram_mb(),
            vram_budget_mb: self.config.vram_budget_bytes as f64 / (1024.0 * 1024.0),
        }
    }
}

/// Statistics for the GPU KV cache.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuKvCacheStats {
    pub num_layers: usize,
    pub total_tokens: usize,
    pub total_capacity: usize,
    pub vram_used_mb: f64,
    pub vram_budget_mb: f64,
}
