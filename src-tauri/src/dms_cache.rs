//! # DMS (Dynamic Memory Selection) KV-Cache
//!
//! An advanced KV-cache implementation with:
//! - **Learned Eviction**: Saliency scoring based on attention weights + L2 norm
//! - **Delayed Eviction Buffer**: "Trash-can" buffer with TTL for representation merging
//! - **Top-K Pruning**: Hard-cap on cache size with intelligent token selection
//!
//! This is designed for the "thinking process" where long context needs intelligent
//! compression while preserving important tokens.

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use std::collections::VecDeque;

// ─── Configuration ────────────────────────────────────────────────────────────

/// Configuration for DMS KV-Cache behavior
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DmsConfig {
    /// Enable DMS sparsification (set false for standard behavior)
    pub enabled: bool,
    
    /// Target sparsity ratio (0.0 = no pruning, 0.3 = keep 70% of tokens)
    pub sparsity_ratio: f64,
    
    /// Minimum tokens to keep before pruning kicks in
    pub min_tokens_before_prune: usize,
    
    /// Hard cap on total cache tokens (immediate pruning when exceeded)
    pub max_cache_tokens: usize,
    
    /// Number of sink tokens at start (never evicted - StreamingLLM style)
    pub sink_tokens: usize,
    
    /// Recent token window (never evicted - keeps recent context)
    pub recent_window: usize,
    
    /// Trash buffer TTL - steps before final eviction
    pub trash_ttl: usize,
    
    /// Minimum entries in trash before merging kicks in
    pub merge_threshold: usize,
    
    /// Attention score weight in blended saliency (0.0 = pure L2, 1.0 = pure attention)
    pub attention_weight: f64,
    
    /// EMA decay rate for attention score accumulation
    pub ema_decay: f64,
    
    /// Pruning interval (run every N tokens)
    pub prune_interval: usize,
}

impl Default for DmsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sparsity_ratio: 0.30,
            min_tokens_before_prune: 256,
            max_cache_tokens: 4096,
            sink_tokens: 4,
            recent_window: 16,
            trash_ttl: 8,
            merge_threshold: 2,
            attention_weight: 0.6,
            ema_decay: 0.9,
            prune_interval: 64,
        }
    }
}

// ─── Saliency Score Tracker ───────────────────────────────────────────────────

/// Tracks saliency scores for cached tokens
#[derive(Debug, Clone)]
pub struct SaliencyTracker {
    /// L2-norm based saliency per position
    l2_scores: Vec<f32>,
    
    /// Attention-weight EMA per position
    attention_scores: Vec<f32>,
    
    /// Combined saliency (computed on demand)
    cached_combined: Option<Vec<f32>>,
}

impl SaliencyTracker {
    pub fn new() -> Self {
        Self {
            l2_scores: Vec::new(),
            attention_scores: Vec::new(),
            cached_combined: None,
        }
    }
    
    /// Add a new token's saliency score
    pub fn push(&mut self, l2_score: f32, attention_score: f32) {
        self.l2_scores.push(l2_score);
        self.attention_scores.push(attention_score);
        self.cached_combined = None;
    }
    
    /// Update attention score with EMA
    pub fn update_attention(&mut self, pos: usize, new_score: f32, decay: f64) {
        if pos < self.attention_scores.len() {
            let old = self.attention_scores[pos];
            self.attention_scores[pos] = (decay as f32 * old) + ((1.0 - decay) as f32 * new_score);
            self.cached_combined = None;
        }
    }
    
    /// Get combined saliency score for a position
    pub fn combined_score(&self, pos: usize, attention_weight: f64) -> f32 {
        if pos >= self.l2_scores.len() {
            return 0.0;
        }
        let l2 = self.l2_scores[pos];
        let attn = self.attention_scores[pos];
        let w = attention_weight as f32;
        (1.0 - w) * l2 + w * attn
    }
    
    /// Get all combined scores (cached for efficiency)
    pub fn all_combined(&mut self, attention_weight: f64) -> &[f32] {
        if self.cached_combined.is_none() {
            let combined: Vec<f32> = (0..self.l2_scores.len())
                .map(|i| self.combined_score(i, attention_weight))
                .collect();
            self.cached_combined = Some(combined);
        }
        self.cached_combined.as_ref().unwrap()
    }
    
    /// Remove entries at given positions and return survivors
    pub fn prune(&mut self, keep_indices: &[usize]) {
        let new_l2: Vec<f32> = keep_indices.iter()
            .map(|&i| self.l2_scores.get(i).copied().unwrap_or(0.0))
            .collect();
        let new_attn: Vec<f32> = keep_indices.iter()
            .map(|&i| self.attention_scores.get(i).copied().unwrap_or(0.0))
            .collect();
        self.l2_scores = new_l2;
        self.attention_scores = new_attn;
        self.cached_combined = None;
    }
    
    pub fn len(&self) -> usize {
        self.l2_scores.len()
    }
    
    pub fn is_empty(&self) -> bool {
        self.l2_scores.is_empty()
    }
}

// ─── Trash Buffer Entry ───────────────────────────────────────────────────────

/// An evicted token held in the trash buffer for potential merging
#[derive(Debug, Clone)]
pub struct TrashEntry {
    /// Token position in original sequence (for debugging)
    pub original_pos: usize,
    /// Key tensor slice [1, n_heads, 1, head_dim]
    pub k: Tensor,
    /// Value tensor slice [1, n_heads, 1, head_dim]
    pub v: Tensor,
    /// Remaining TTL (steps until permanent deletion)
    pub ttl: usize,
    /// Saliency score at eviction time
    pub score: f32,
    /// Layer index
    pub layer_idx: usize,
}

// ─── DMS KV-Cache ──────────────────────────────────────────────────────────────

/// Per-layer KV cache state with DMS enhancements
#[derive(Debug, Clone)]
pub struct DmsLayerCache {
    /// Key tensor [1, n_heads, seq_len, head_dim]
    pub k: Tensor,
    /// Value tensor [1, n_heads, seq_len, head_dim]
    pub v: Tensor,
    /// Saliency tracker for this layer
    pub saliency: SaliencyTracker,
}

impl DmsLayerCache {
    pub fn seq_len(&self) -> usize {
        self.k.dim(2).unwrap_or(0)
    }
}

/// The full DMS KV-Cache with delayed eviction and representation merging
pub struct DmsKVCache {
    /// Per-layer caches
    pub layers: Vec<Option<DmsLayerCache>>,
    
    /// Configuration
    pub config: DmsConfig,
    
    /// Trash buffer per layer (delayed eviction)
    pub trash_buffers: Vec<VecDeque<TrashEntry>>,
    
    /// Tokens since last prune
    tokens_since_prune: usize,
    
    /// Total tokens processed (for statistics)
    pub total_tokens_processed: usize,
    
    /// Tokens evicted (for statistics)
    pub total_tokens_evicted: usize,
    
    /// Summary tokens created via merging
    pub summary_tokens_created: usize,
    
    /// Device for tensor operations
    device: Device,
    
    /// Number of KV heads (for GQA)
    n_kv_heads: usize,
    
    /// Head dimension
    head_dim: usize,
}

impl DmsKVCache {
    /// Create a new DMS KV-Cache
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        device: Device,
        config: DmsConfig,
    ) -> Self {
        Self {
            layers: vec![None; n_layers],
            trash_buffers: vec![VecDeque::new(); n_layers],
            config,
            tokens_since_prune: 0,
            total_tokens_processed: 0,
            total_tokens_evicted: 0,
            summary_tokens_created: 0,
            device,
            n_kv_heads,
            head_dim,
        }
    }
    
    /// Reset the cache completely
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            *layer = None;
        }
        for buf in &mut self.trash_buffers {
            buf.clear();
        }
        self.tokens_since_prune = 0;
        self.total_tokens_processed = 0;
        self.total_tokens_evicted = 0;
        self.summary_tokens_created = 0;
    }
    
    /// Get current sequence length (from layer 0)
    pub fn current_seq_len(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.as_ref().map(|l| l.seq_len()))
            .next()
            .unwrap_or(0)
    }
    
    /// Append new K/V tensors for a layer
    pub fn append(
        &mut self,
        layer_idx: usize,
        k_new: &Tensor,
        v_new: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (_b, _h, new_len, _d) = k_new.shape().dims4()?;
        
        // Compute saliency for new tokens
        let saliency_scores = self.compute_saliency(k_new)?;
        
        // Concatenate with existing cache
        let (k_cat, v_cat) = match &self.layers[layer_idx] {
            None => (k_new.clone(), v_new.clone()),
            Some(existing) => {
                let k_cat = Tensor::cat(&[&existing.k, k_new], 2)?;
                let v_cat = Tensor::cat(&[&existing.v, v_new], 2)?;
                (k_cat, v_cat)
            }
        };
        
        // Update saliency tracker
        if let Some(ref mut layer) = self.layers[layer_idx] {
            for &score in &saliency_scores {
                layer.saliency.push(score, 0.0); // Initial attention score is 0
            }
            layer.k = k_cat.clone();
            layer.v = v_cat.clone();
        } else {
            let mut saliency = SaliencyTracker::new();
            for &score in &saliency_scores {
                saliency.push(score, 0.0);
            }
            self.layers[layer_idx] = Some(DmsLayerCache {
                k: k_cat.clone(),
                v: v_cat.clone(),
                saliency,
            });
        }
        
        // Track tokens and maybe prune (on last layer)
        if layer_idx == self.layers.len() - 1 {
            self.tokens_since_prune += new_len;
            self.total_tokens_processed += new_len;
            
            // Check for pruning conditions
            if self.config.enabled {
                let seq_len = self.current_seq_len();
                
                // Hard cap enforcement
                if seq_len > self.config.max_cache_tokens {
                    tracing::debug!(
                        "DMS: Hard cap exceeded ({} > {}), emergency prune",
                        seq_len, self.config.max_cache_tokens
                    );
                    self.prune_all_layers()?;
                }
                // Interval-based pruning
                else if self.tokens_since_prune >= self.config.prune_interval
                    && seq_len >= self.config.min_tokens_before_prune
                {
                    tracing::debug!(
                        "DMS: Interval prune triggered ({} tokens since last)",
                        self.tokens_since_prune
                    );
                    self.prune_all_layers()?;
                    self.tokens_since_prune = 0;
                }
            }
            
            // Tick trash buffers
            self.tick_trash_buffers()?;
        }
        
        Ok((k_cat, v_cat))
    }
    
    /// Compute L2-norm saliency for key tensor
    fn compute_saliency(&self, k: &Tensor) -> Result<Vec<f32>> {
        let (_b, _h, seq_len, _d) = k.shape().dims4()?;
        let mut scores = Vec::with_capacity(seq_len);
        
        for pos in 0..seq_len {
            let k_pos = k.i((.., .., pos..=pos, ..))?;
            // L2 norm: sqrt(sum(x^2))
            let sq = k_pos.sqr()?;
            let sum = sq.sum(candle_core::D::Minus1)?;
            let norm = sum.sqrt()?;
            let mean_norm = norm.mean_all()?.to_scalar::<f32>()?;
            scores.push(mean_norm);
        }
        
        Ok(scores)
    }
    
    /// Update attention scores from attention weights
    /// Called after each attention computation
    pub fn update_attention_scores(
        &mut self,
        layer_idx: usize,
        attn_weights: &Tensor, // [batch, n_heads, q_len, kv_len]
    ) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }
        
        // Mean across batch and heads: [q_len, kv_len] -> [kv_len]
        let mean_attn = attn_weights
            .mean(1)?  // mean over heads
            .squeeze(0)?  // [q_len, kv_len]
            .mean(0)?;  // [kv_len]
        
        let scores: Vec<f32> = mean_attn.to_dtype(DType::F32)?.to_vec1()?;
        
        if let Some(ref mut layer) = self.layers[layer_idx] {
            for (i, &score) in scores.iter().enumerate() {
                layer.saliency.update_attention(
                    i,
                    score,
                    self.config.ema_decay,
                );
            }
        }
        
        Ok(())
    }
    
    /// Prune all layers using DMS algorithm
    fn prune_all_layers(&mut self) -> Result<()> {
        for layer_idx in 0..self.layers.len() {
            if self.layers[layer_idx].is_none() {
                continue;
            }
            
            self.prune_layer(layer_idx)?;
        }
        
        Ok(())
    }
    
    /// Prune a single layer with DMS algorithm
    fn prune_layer(&mut self, layer_idx: usize) -> Result<()> {
        let mut layer = match self.layers[layer_idx].take() {
            Some(l) => l,
            None => return Ok(()),
        };
        
        let seq_len = layer.seq_len();
        let sink_n = self.config.sink_tokens.min(seq_len);
        let recent_n = self.config.recent_window.min(seq_len.saturating_sub(sink_n));
        let pruneable_start = sink_n;
        let pruneable_end = seq_len.saturating_sub(recent_n);
        
        if pruneable_end <= pruneable_start {
            // Nothing to prune
            self.layers[layer_idx] = Some(layer);
            return Ok(());
        }
        
        // Get combined saliency scores
        let scores = layer.saliency.all_combined(self.config.attention_weight);
        
        // Build list of (score, position) for pruneable region
        let mut indexed: Vec<(f32, usize)> = (pruneable_start..pruneable_end)
            .map(|pos| (scores.get(pos).copied().unwrap_or(0.0), pos))
            .collect();
        
        // Sort ascending (lowest scores first = evict first)
        indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        
        // Calculate how many to evict
        let pruneable_count = pruneable_end - pruneable_start;
        let evict_count = ((pruneable_count as f64 * self.config.sparsity_ratio) as usize)
            .max(1)
            .min(pruneable_count);
        
        // Collect positions to evict
        let evict_positions: Vec<usize> = indexed.iter()
            .take(evict_count)
            .map(|(_, pos)| *pos)
            .collect();
        
        // Send to trash buffer
        self.evict_to_trash(layer_idx, &layer.k, &layer.v, &evict_positions)?;
        
        // Build keep indices: sinks + non-evicted pruneable + recent
        let evict_set: std::collections::HashSet<usize> = evict_positions.iter().copied().collect();
        let mut keep_indices: Vec<usize> = Vec::with_capacity(seq_len - evict_count);
        
        // Always keep sink tokens
        keep_indices.extend(0..sink_n);
        
        // Keep non-evicted pruneable tokens
        for pos in pruneable_start..pruneable_end {
            if !evict_set.contains(&pos) {
                keep_indices.push(pos);
            }
        }
        
        // Always keep recent tokens
        keep_indices.extend(pruneable_end..seq_len);
        
        keep_indices.sort();
        
        // Slice tensors to keep only selected positions
        let (k_pruned, v_pruned) = self.index_select(&layer.k, &layer.v, &keep_indices)?;
        
        // Update saliency tracker
        let mut new_saliency = SaliencyTracker::new();
        for &pos in &keep_indices {
            let l2 = layer.saliency.l2_scores.get(pos).copied().unwrap_or(0.0);
            let attn = layer.saliency.attention_scores.get(pos).copied().unwrap_or(0.0);
            new_saliency.push(l2, attn);
        }
        
        self.total_tokens_evicted += evict_count;
        
        self.layers[layer_idx] = Some(DmsLayerCache {
            k: k_pruned,
            v: v_pruned,
            saliency: new_saliency,
        });
        
        tracing::debug!(
            "DMS: Layer {} pruned: {} -> {} tokens (evicted {})",
            layer_idx, seq_len, keep_indices.len(), evict_count
        );
        
        Ok(())
    }
    
    /// Move evicted entries to trash buffer
    fn evict_to_trash(
        &mut self,
        layer_idx: usize,
        k: &Tensor,
        v: &Tensor,
        positions: &[usize],
    ) -> Result<()> {
        if self.config.trash_ttl == 0 || positions.is_empty() {
            return Ok(());
        }
        
        for &pos in positions {
            let k_slice = k.i((.., .., pos..=pos, ..))?;
            let v_slice = v.i((.., .., pos..=pos, ..))?;
            
            // Get score for this position
            let score = self.layers[layer_idx]
                .as_ref()
                .map(|l| l.saliency.combined_score(pos, self.config.attention_weight))
                .unwrap_or(0.0);
            
            self.trash_buffers[layer_idx].push_back(TrashEntry {
                original_pos: pos,
                k: k_slice,
                v: v_slice,
                ttl: self.config.trash_ttl,
                score,
                layer_idx,
            });
        }
        
        Ok(())
    }
    
    /// Tick trash buffers: decrement TTL, merge expired entries
    fn tick_trash_buffers(&mut self) -> Result<()> {
        if self.config.trash_ttl == 0 {
            return Ok(());
        }
        
        for layer_idx in 0..self.trash_buffers.len() {
            // Decrement TTL
            for entry in self.trash_buffers[layer_idx].iter_mut() {
                entry.ttl = entry.ttl.saturating_sub(1);
            }
            
            // Partition into expired and surviving
            let mut expired: Vec<TrashEntry> = Vec::new();
            let mut surviving: VecDeque<TrashEntry> = VecDeque::new();
            
            for entry in self.trash_buffers[layer_idx].drain(..) {
                if entry.ttl == 0 {
                    expired.push(entry);
                } else {
                    surviving.push_back(entry);
                }
            }
            
            self.trash_buffers[layer_idx] = surviving;
            
            // Merge expired entries if we have enough
            if expired.len() >= self.config.merge_threshold {
                if let Some((k_summary, v_summary)) = self.merge_entries(&expired)? {
                    // Reinsert summary into main cache
                    if let Some(ref mut layer) = self.layers[layer_idx] {
                        layer.k = Tensor::cat(&[&layer.k, &k_summary], 2)?;
                        layer.v = Tensor::cat(&[&layer.v, &v_summary], 2)?;
                        
                        // Add saliency score for summary (average of merged)
                        let avg_score: f32 = expired.iter()
                            .map(|e| e.score)
                            .sum::<f32>() / expired.len() as f32;
                        layer.saliency.push(avg_score, 0.0);
                        
                        self.summary_tokens_created += 1;
                        
                        tracing::debug!(
                            "DMS: Created summary token from {} expired entries (layer {})",
                            expired.len(), layer_idx
                        );
                    }
                }
            }
        }
        
        Ok(())
    }
    
    /// Merge multiple trash entries into a single summary token
    fn merge_entries(&self, entries: &[TrashEntry]) -> Result<Option<(Tensor, Tensor)>> {
        if entries.is_empty() {
            return Ok(None);
        }
        
        if entries.len() == 1 {
            return Ok(Some((entries[0].k.clone(), entries[0].v.clone())));
        }
        
        // Stack and average
        let k_refs: Vec<&Tensor> = entries.iter().map(|e| &e.k).collect();
        let v_refs: Vec<&Tensor> = entries.iter().map(|e| &e.v).collect();
        
        let k_stacked = Tensor::cat(&k_refs, 2)?; // [1, H, N, D]
        let v_stacked = Tensor::cat(&v_refs, 2)?;
        
        // Mean across stacked dimension
        let k_summary = k_stacked.mean(2)?.unsqueeze(2)?; // [1, H, 1, D]
        let v_summary = v_stacked.mean(2)?.unsqueeze(2)?;
        
        Ok(Some((k_summary, v_summary)))
    }
    
    /// Select specific positions from K/V tensors
    fn index_select(
        &self,
        k: &Tensor,
        v: &Tensor,
        indices: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        if indices.is_empty() {
            let shape = k.shape();
            let empty_k = Tensor::zeros(
                (shape.dims()[0], shape.dims()[1], 0, shape.dims()[3]),
                k.dtype(),
                &self.device,
            )?;
            let empty_v = Tensor::zeros(
                (v.shape().dims()[0], v.shape().dims()[1], 0, v.shape().dims()[3]),
                v.dtype(),
                &self.device,
            )?;
            return Ok((empty_k, empty_v));
        }
        
        if indices.len() == k.dim(2)? {
            return Ok((k.clone(), v.clone()));
        }
        
        // Slice each position and concatenate
        let k_slices: Vec<Tensor> = indices
            .iter()
            .map(|&pos| k.i((.., .., pos..=pos, ..)).map_err(anyhow::Error::from))
            .collect::<Result<_>>()?;
        let v_slices: Vec<Tensor> = indices
            .iter()
            .map(|&pos| v.i((.., .., pos..=pos, ..)).map_err(anyhow::Error::from))
            .collect::<Result<_>>()?;
        
        let k_pruned = Tensor::cat(&k_slices.iter().collect::<Vec<_>>(), 2)?;
        let v_pruned = Tensor::cat(&v_slices.iter().collect::<Vec<_>>(), 2)?;
        
        Ok((k_pruned, v_pruned))
    }
    
    /// Get estimated memory usage in MB
    pub fn estimated_memory_mb(&self) -> f64 {
        let bytes_per_elem = 2.0; // f16
        let total_elems: usize = self.layers.iter()
            .filter_map(|l| l.as_ref())
            .map(|l| {
                let (_, h, s, d) = l.k.shape().dims4().unwrap_or((0, 0, 0, 0));
                2 * h * s * d // k + v
            })
            .sum();
        
        (total_elems as f64 * bytes_per_elem) / (1024.0 * 1024.0)
    }
    
    /// Get statistics about the cache
    pub fn stats(&self) -> DmsStats {
        DmsStats {
            current_tokens: self.current_seq_len(),
            total_processed: self.total_tokens_processed,
            total_evicted: self.total_tokens_evicted,
            summary_tokens: self.summary_tokens_created,
            memory_mb: self.estimated_memory_mb(),
            trash_buffer_size: self.trash_buffers.iter().map(|b| b.len()).sum(),
        }
    }
}

/// Statistics about DMS cache state
#[derive(Debug, Clone, serde::Serialize)]
pub struct DmsStats {
    pub current_tokens: usize,
    pub total_processed: usize,
    pub total_evicted: usize,
    pub summary_tokens: usize,
    pub memory_mb: f64,
    pub trash_buffer_size: usize,
}
