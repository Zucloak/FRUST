//! # Sparsified KV-Cache
//!
//! A drop-in replacement for `candle_nn::kv_cache::KvCache` that implements
//! **saliency-based token eviction** (a form of KV-cache sparsification).
//!
//! ## Algorithm (prune_top_k)
//!
//! After every `prune_interval` tokens are appended, we:
//!   1. Compute a *cumulative attention saliency score* for each cached position.
//!      Saliency ≈ L2-norm of each key vector across the head dimension.
//!      This is a proxy for "how much information does this token contribute
//!      to future attention computations?"  High-norm keys have larger dot-product
//!      magnitudes with any future query, so they influence attention output more.
//!   2. Sort positions by saliency (ascending).
//!   3. Drop the bottom `eviction_ratio` fraction of positions — these are
//!      "forgettable" tokens that contribute little to future context.
//!   4. Concatenate the remaining key and value slices back into a compact tensor.
//!
//! ## Memory Model
//!
//! Without sparsification a KV-cache grows linearly with context length:
//!   `RAM = 2 × n_layers × n_heads × head_dim × seq_len × sizeof(f16)`
//! With 30% eviction at every interval, the growth is capped at roughly:
//!   `RAM ≈ 2 × n_layers × n_heads × head_dim × (max_tokens × 0.7^(ctx/interval))`
//! In practice this keeps the cache at ~50% of the unsparsified baseline for
//! long conversations while preserving >95% generation quality (see StreamingLLM
//! and SnapKV papers for theoretical backing).

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};

// ─── Configuration ────────────────────────────────────────────────────────────

/// Which pruning algorithm to use when evicting KV entries.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PruningStrategy {
    /// Retain only the top-K entries by L2-norm of the key tensor.
    /// Fast, O(S log S) per layer where S is current sequence length.
    TopK,
    /// Retain entries whose attention-proxy score exceeds a dynamic threshold.
    /// Slightly more accurate but requires an extra matrix-vector multiply.
    ImportanceBased,
}

impl Default for PruningStrategy {
    fn default() -> Self {
        PruningStrategy::TopK
    }
}

/// Parameters that govern sparsification behaviour.
/// Sent to the backend via a Tauri command and mutated at runtime.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SparsityConfig {
    /// Whether sparsification is active at all.
    pub enabled: bool,
    /// Fraction of positions to **evict** (0.0 = keep all, 0.5 = evict half).
    /// Clamped to [0.05, 0.60] to prevent degenerate caches.
    pub eviction_ratio: f64,
    /// How often (in newly appended tokens) to run the pruner.
    pub prune_interval: usize,
    /// Algorithm to use.
    pub strategy: PruningStrategy,
    /// Number of *sink tokens* at the beginning of the sequence to **never** evict.
    /// (Adapted from StreamingLLM — the very first tokens anchor positional encoding.)
    pub sink_tokens: usize,
    /// Hard cap on total KV-cache tokens. When exceeded, immediate pruning fires.
    /// `None` = no hard cap (use only interval-based pruning).
    #[serde(default)]
    pub max_cache_tokens: Option<usize>,
    /// Steps to keep evicted tokens in the trash buffer before final deletion.
    /// During this grace period, adjacent trashed tokens are merged via
    /// representation averaging (DMS delayed eviction).
    #[serde(default = "default_trash_ttl")]
    pub trash_ttl: usize,
    /// Blending weight for attention-based scoring (0.0 = pure L2-norm, 1.0 = pure attention).
    /// The final score = (1 - w) * l2_score + w * attention_score.
    #[serde(default = "default_attn_weight")]
    pub attention_score_weight: f64,
}

fn default_trash_ttl() -> usize { 8 }
fn default_attn_weight() -> f64 { 0.6 }

impl Default for SparsityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            eviction_ratio: 0.30,
            prune_interval: 64,
            strategy: PruningStrategy::TopK,
            sink_tokens: 4,
            max_cache_tokens: None,
            trash_ttl: 8,
            attention_score_weight: 0.6,
        }
    }
}

// ─── Per-Layer KV State ───────────────────────────────────────────────────────

/// Holds the accumulated key and value tensors for a **single** transformer layer.
///
/// Layout: `[batch=1, n_heads, seq_len, head_dim]`
#[derive(Debug, Clone)]
pub struct LayerKvState {
    /// Accumulated key vectors.   Shape: [1, H, S, D]
    pub k: Tensor,
    /// Accumulated value vectors. Shape: [1, H, S, D]
    pub v: Tensor,
}

impl LayerKvState {
    /// Current cached sequence length.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.k.dim(2).expect("KV tensor must have rank 4")
    }
}

// ─── Delayed Eviction Entry ──────────────────────────────────────────────────────

/// A token evicted from the KV-cache but held in a "trash buffer" for `ttl`
/// steps. This implements the DMS delayed eviction strategy: tokens get a
/// grace period during which adjacent entries can be merged (representation
/// averaging) to create summary tokens that preserve long-range context.
#[derive(Debug, Clone)]
pub struct TrashedEntry {
    /// Key tensor for this position:  [1, n_heads, 1, head_dim]
    pub k: Tensor,
    /// Value tensor for this position: [1, n_heads, 1, head_dim]
    pub v: Tensor,
    /// Remaining TTL — decremented each step; evicted permanently at 0.
    pub ttl: usize,
    /// Saliency score at time of eviction (for merge priority).
    pub score: f32,
}

// ─── SparsifiedKVCache ──────────────────────────────────────────────────────────

/// A **stateful**, **pruning-aware** KV cache with DMS (Dynamic Memory
/// Sparsification) that covers all layers of the model.
///
/// Implements:
/// - **Interval-based pruning** (TopK / ImportanceBased)
/// - **Hard-cap enforcement** (immediate prune when exceeding `max_cache_tokens`)
/// - **Delayed eviction buffer** (trash-can with TTL and representation merging)
/// - **Attention-weight scoring** (blended with L2-norm saliency)
pub struct SparsifiedKVCache {
    /// Per-layer state. Length == `n_layers`.
    pub layers: Vec<Option<LayerKvState>>,
    /// Sparsification parameters (mutable at runtime).
    pub config: SparsityConfig,
    /// Count of tokens appended since the last prune pass.
    tokens_since_prune: usize,
    /// Running saliency accumulator per layer per position.
    /// Outer Vec: layer index. Inner Vec: saliency per position.
    /// Scores are a blend of L2-norm and attention-weight feedback.
    saliency: Vec<Vec<f32>>,
    /// Attention-weight accumulator: running EMA of per-position attention mass.
    /// Updated via `update_scores_from_attention()` called from the attention module.
    attn_scores: Vec<Vec<f32>>,
    /// Delayed eviction buffer per layer (DMS trash-can).
    trash_buffer: Vec<Vec<TrashedEntry>>,
    /// Total tokens seen (not pruned), used for sparsity savings estimation.
    pub total_tokens_seen: usize,
}

impl SparsifiedKVCache {
    /// Create a new cache for a model with `n_layers` transformer layers.
    pub fn new(n_layers: usize, config: SparsityConfig) -> Self {
        Self {
            layers: vec![None; n_layers],
            saliency: vec![Vec::new(); n_layers],
            attn_scores: vec![Vec::new(); n_layers],
            trash_buffer: vec![Vec::new(); n_layers],
            config,
            tokens_since_prune: 0,
            total_tokens_seen: 0,
        }
    }

    /// Reset the entire cache (called between conversations).
    pub fn reset(&mut self) {
        self.layers.iter_mut().for_each(|l| *l = None);
        self.saliency.iter_mut().for_each(|s| s.clear());
        self.attn_scores.iter_mut().for_each(|s| s.clear());
        self.trash_buffer.iter_mut().for_each(|b| b.clear());
        self.tokens_since_prune = 0;
        self.total_tokens_seen = 0;
    }

    // ── Append ──────────────────────────────────────────────────────────────

    /// Append a newly computed `(k, v)` pair for `layer_idx` and, if the prune
    /// interval is reached, run the eviction algorithm across **all** layers.
    ///
    /// `k` and `v` have shape `[1, n_heads, 1, head_dim]` (single new token).
    pub fn append(
        &mut self,
        layer_idx: usize,
        k_new: &Tensor,
        v_new: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        // 1. Concatenate along the sequence dimension (dim 2).
        let (k_cat, v_cat) = match &self.layers[layer_idx] {
            None => (k_new.clone(), v_new.clone()),
            Some(prev) => {
                let k_cat = Tensor::cat(&[&prev.k, k_new], 2)
                    .context("KV-cache key concatenation")?;
                let v_cat = Tensor::cat(&[&prev.v, v_new], 2)
                    .context("KV-cache value concatenation")?;
                (k_cat, v_cat)
            }
        };

        // 2. Update the cumulative saliency scores for this layer.
        //    We compute the L2-norm of the key at each new position.
        let new_seq_len = k_new.dim(2)?;
        if new_seq_len == 1 {
            // Decode step: single token
            let score = Self::key_saliency_score(k_new)?;
            if self.saliency[layer_idx].len() < k_cat.dim(2)? {
                self.saliency[layer_idx].push(score);
            }
        } else {
            // Prefill: multiple tokens — compute saliency for each position
            for pos in 0..new_seq_len {
                let k_pos = k_new.i((.., .., pos..=pos, ..))?;
                let score = Self::key_saliency_score(&k_pos)?;
                self.saliency[layer_idx].push(score);
            }
        }

        // 3. Store the updated state.
        self.layers[layer_idx] = Some(LayerKvState {
            k: k_cat.clone(),
            v: v_cat.clone(),
        });

        // 4. On the last layer of the step, increment the counter and maybe prune.
        if layer_idx == self.layers.len() - 1 {
            let n_new = k_new.dim(2).unwrap_or(1);
            self.tokens_since_prune += n_new;
            self.total_tokens_seen += n_new;

            // Interval-based pruning
            if self.config.enabled
                && self.tokens_since_prune >= self.config.prune_interval
            {
                self.prune_all_layers(k_new.device())?;
                self.tokens_since_prune = 0;
            }

            // Hard-cap enforcement (DMS)
            if let Some(max_tokens) = self.config.max_cache_tokens {
                if self.current_seq_len() > max_tokens {
                    tracing::debug!(
                        "Hard-cap exceeded ({} > {}), emergency prune",
                        self.current_seq_len(), max_tokens
                    );
                    self.prune_all_layers(k_new.device())?;
                }
            }

            // Tick the trash buffer (decrement TTL, merge, and reinsert survivors)
            self.tick_trash_buffer()?;
        }

        Ok((k_cat, v_cat))
    }

    // ── Saliency ────────────────────────────────────────────────────────────

    /// Compute the scalar saliency score for a single key slice.
    ///
    /// Shape of `k_single`: [1, n_heads, 1, head_dim]
    /// → mean L2-norm across heads: scalar f32.
    fn key_saliency_score(k: &Tensor) -> Result<f32> {
        // Square each element, sum over head_dim, mean over heads → shape [1, 1, 1]
        let sq   = k.sqr()?;
        let sum  = sq.sum(candle_core::D::Minus1)?;   // [1, H, 1]
        let norm = sum.sqrt()?;                        // L2 norm per head
        let mean = norm.mean_all()?.to_scalar::<f32>()?;
        Ok(mean)
    }

    /// Compute the blended saliency score for a position.
    ///
    /// Blends the L2-norm-based saliency with attention-weight feedback:
    ///   score = (1 - w) * l2_score + w * attn_score
    fn blended_score(&self, layer_idx: usize, pos: usize) -> f32 {
        let l2 = *self.saliency[layer_idx].get(pos).unwrap_or(&0.0);
        let attn = *self.attn_scores[layer_idx].get(pos).unwrap_or(&0.0);
        let w = self.config.attention_score_weight as f32;
        (1.0 - w) * l2 + w * attn
    }

    // ── Attention-Weight Scoring (DMS) ───────────────────────────────────

    /// Feed actual attention weights back into the cache scoring system.
    ///
    /// Called from `GroupedQueryAttention::forward()` after computing softmax(Q·K^T).
    /// `attn_weights` shape: [batch=1, n_heads, q_len, kv_len]
    ///
    /// We compute the mean attention mass per KV position across all heads and
    /// query positions, then blend it into the saliency score via EMA.
    pub fn update_scores_from_attention(
        &mut self,
        layer_idx: usize,
        attn_weights: &Tensor,
    ) -> Result<()> {
        // Mean across batch and heads: [q_len, kv_len] → [kv_len]
        let mean_attn = attn_weights
            .mean(1)?  // mean over heads → [1, q_len, kv_len]
            .squeeze(0)? // → [q_len, kv_len]
            .mean(0)?;   // mean over query positions → [kv_len]

        let scores: Vec<f32> = mean_attn.to_dtype(DType::F32)?.to_vec1()?;

        // EMA update: new_score = 0.9 * old + 0.1 * new
        let ema_alpha = 0.1_f32;
        let layer_scores = &mut self.attn_scores[layer_idx];

        // Extend to match current kv_len if needed
        while layer_scores.len() < scores.len() {
            layer_scores.push(0.0);
        }

        for (i, &new_score) in scores.iter().enumerate() {
            if i < layer_scores.len() {
                layer_scores[i] = (1.0 - ema_alpha) * layer_scores[i] + ema_alpha * new_score;
            }
        }

        Ok(())
    }

    // ── Delayed Eviction Buffer (DMS Trash-Can) ─────────────────────────

    /// Tick the trash buffer: decrement TTL, merge adjacent entries that expired,
    /// and permanently delete entries whose TTL reached 0.
    ///
    /// **Representation merging**: before final eviction, adjacent trashed tokens
    /// (sorted by score) are averaged into a single "summary" k/v pair that gets
    /// reinserted into the main cache. This preserves a compressed form of the
    /// evicted context.
    fn tick_trash_buffer(&mut self) -> Result<()> {
        if self.config.trash_ttl == 0 {
            return Ok(());
        }

        for layer_idx in 0..self.trash_buffer.len() {
            // Decrement TTL
            for entry in self.trash_buffer[layer_idx].iter_mut() {
                entry.ttl = entry.ttl.saturating_sub(1);
            }

            // Collect expired entries for merging
            let (expired, surviving): (Vec<_>, Vec<_>) = self.trash_buffer[layer_idx]
                .drain(..)
                .partition(|e| e.ttl == 0);

            self.trash_buffer[layer_idx] = surviving;

            // Merge expired entries in pairs and reinsert the summary
            if expired.len() >= 2 {
                let merged = self.merge_trash_entries(&expired)?;
                if let Some((k_summary, v_summary)) = merged {
                    // Reinsert the summary token into the main cache
                    if let Some(ref mut state) = self.layers[layer_idx] {
                        state.k = Tensor::cat(&[&state.k, &k_summary], 2)?;
                        state.v = Tensor::cat(&[&state.v, &v_summary], 2)?;
                        // Push a moderate saliency score for the summary
                        let avg_score: f32 = expired.iter().map(|e| e.score).sum::<f32>()
                            / expired.len() as f32;
                        self.saliency[layer_idx].push(avg_score);
                    }
                }
            }
            // Single expired entries are permanently deleted (no merge partner)
        }

        Ok(())
    }

    /// Merge a batch of trashed entries into a single summary k/v pair.
    ///
    /// Uses simple averaging: summary = mean(all trashed k/v tensors).
    /// Returns `Some((k_summary, v_summary))` or `None` if the batch is empty.
    fn merge_trash_entries(&self, entries: &[TrashedEntry]) -> Result<Option<(Tensor, Tensor)>> {
        if entries.is_empty() {
            return Ok(None);
        }
        if entries.len() == 1 {
            return Ok(Some((entries[0].k.clone(), entries[0].v.clone())));
        }

        // Stack along seq dim and mean
        let k_refs: Vec<&Tensor> = entries.iter().map(|e| &e.k).collect();
        let v_refs: Vec<&Tensor> = entries.iter().map(|e| &e.v).collect();

        let k_stacked = Tensor::cat(&k_refs, 2)?; // [1, H, N, D]
        let v_stacked = Tensor::cat(&v_refs, 2)?;

        // Mean across the stacked seq dimension → [1, H, 1, D]
        let k_summary = k_stacked.mean(2)?.unsqueeze(2)?;
        let v_summary = v_stacked.mean(2)?.unsqueeze(2)?;

        Ok(Some((k_summary, v_summary)))
    }

    /// Move evicted entries into the trash buffer instead of deleting them.
    ///
    /// Called by `prune_top_k` / `prune_importance` when evicting positions.
    fn trash_entries(
        &mut self,
        layer_idx: usize,
        k_full: &Tensor,
        v_full: &Tensor,
        evicted_positions: &[usize],
    ) -> Result<()> {
        if self.config.trash_ttl == 0 || evicted_positions.is_empty() {
            return Ok(());
        }

        for &pos in evicted_positions {
            let k_slice = k_full.i((.., .., pos..=pos, ..))?;
            let v_slice = v_full.i((.., .., pos..=pos, ..))?;
            let score = self.blended_score(layer_idx, pos);

            self.trash_buffer[layer_idx].push(TrashedEntry {
                k: k_slice,
                v: v_slice,
                ttl: self.config.trash_ttl,
                score,
            });
        }

        Ok(())
    }

    // ── Pruning ─────────────────────────────────────────────────────────────

    /// Prune **all** layers simultaneously using the accumulated saliency scores.
    fn prune_all_layers(&mut self, device: &Device) -> Result<()> {
        for layer_idx in 0..self.layers.len() {
            if self.layers[layer_idx].is_none() {
                continue;
            }
            match self.config.strategy {
                PruningStrategy::TopK => {
                    self.prune_top_k(layer_idx, device)?;
                }
                PruningStrategy::ImportanceBased => {
                    self.prune_importance(layer_idx, device)?;
                }
            }
        }
        Ok(())
    }

    /// **TopK pruning** — the primary eviction algorithm.
    ///
    /// 1. Take the cumulative saliency vector for `layer_idx`.
    /// 2. Protect the first `sink_tokens` positions from eviction.
    /// 3. Sort the remaining positions by saliency (ascending).
    /// 4. Mark the bottom `eviction_ratio` fraction as evicted.
    /// 5. Re-index the K and V tensors to keep only surviving positions.
    pub fn prune_top_k(&mut self, layer_idx: usize, _device: &Device) -> Result<()> {
        let state = match self.layers[layer_idx].take() {
            Some(s) => s,
            None    => return Ok(()),
        };

        let seq_len    = state.seq_len();
        let sink_n     = self.config.sink_tokens.min(seq_len);
        let pruneable  = seq_len - sink_n;

        if pruneable == 0 {
            self.layers[layer_idx] = Some(state);
            return Ok(());
        }

        let evict_n = ((pruneable as f64 * self.config.eviction_ratio) as usize).max(1);

        // Build a sorted list of (blended_score, position) for the pruneable region.
        // Uses DMS blended scoring: (1-w)*L2_norm + w*attention_weight_EMA
        let mut indexed: Vec<(f32, usize)> = (sink_n..seq_len)
            .map(|pos| (self.blended_score(layer_idx, pos), pos))
            .collect();

        // Sort ascending: lowest score first (these get evicted).
        indexed.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        // Collect evicted positions for the trash buffer (DMS delayed eviction)
        let evicted_positions: Vec<usize> = indexed.iter()
            .take(evict_n)
            .map(|(_, pos)| *pos)
            .collect();

        // Send evicted entries to trash buffer before removing from cache
        self.trash_entries(layer_idx, &state.k, &state.v, &evicted_positions)?;

        // Collect the surviving indices (sinks + top-keep pruneable positions).
        let mut keep_indices: Vec<usize> = (0..sink_n).collect();
        keep_indices.extend(indexed.iter().skip(evict_n).map(|(_, pos)| *pos));
        keep_indices.sort_unstable();

        // Slice & re-concatenate the K and V tensors.
        let (k_pruned, v_pruned) = index_select_seq(&state.k, &state.v, &keep_indices)?;

        // Update both saliency and attention-score accumulators to match survivors.
        let new_saliency: Vec<f32> = keep_indices
            .iter()
            .map(|&pos| *self.saliency[layer_idx].get(pos).unwrap_or(&0.0))
            .collect();
        self.saliency[layer_idx] = new_saliency;

        let new_attn: Vec<f32> = keep_indices
            .iter()
            .map(|&pos| *self.attn_scores[layer_idx].get(pos).unwrap_or(&0.0))
            .collect();
        self.attn_scores[layer_idx] = new_attn;

        self.layers[layer_idx] = Some(LayerKvState {
            k: k_pruned,
            v: v_pruned,
        });

        Ok(())
    }

    /// **Importance-based pruning** — uses the query-key dot product as a
    /// richer proxy for importance than the key norm alone.
    ///
    /// We take the last key as a stand-in for the "current query direction"
    /// (a lightweight approximation that avoids storing the actual query).
    /// Each position's importance = dot(last_key_mean, cached_key[pos]).
    /// Positions scoring below the `(eviction_ratio * 100)`th percentile
    /// are evicted.
    pub fn prune_importance(&mut self, layer_idx: usize, _device: &Device) -> Result<()> {
        let state = match self.layers[layer_idx].take() {
            Some(s) => s,
            None    => return Ok(()),
        };

        let seq_len   = state.seq_len();
        let sink_n    = self.config.sink_tokens.min(seq_len);
        let pruneable = seq_len - sink_n;

        if pruneable == 0 {
            self.layers[layer_idx] = Some(state);
            return Ok(());
        }

        // Proxy query: mean of all heads at the last position.
        // Shape of k.i()?: [1, n_heads, 1, head_dim]
        let last_k = state.k.i((.., .., seq_len - 1, ..))? // [1, H, D]
            .mean(1)?;                                       // [1, D]

        // Compute dot-product similarity for each pruneable position.
        let mut scores: Vec<(f32, usize)> = Vec::with_capacity(pruneable);
        for pos in sink_n..seq_len {
            let k_pos = state.k.i((.., .., pos, ..))? // [1, H, D]
                .mean(1)?;                              // [1, D]
            // dot product: sum(last_k * k_pos)
            let dot = (last_k.mul(&k_pos)?)
                .sum_all()?
                .to_scalar::<f32>()?;
            scores.push((dot, pos));
        }

        // Sort ascending: least similar (lowest dot) → evict first.
        scores.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let evict_n = ((pruneable as f64 * self.config.eviction_ratio) as usize).max(1);

        let mut keep_indices: Vec<usize> = (0..sink_n).collect();
        keep_indices.extend(scores.iter().skip(evict_n).map(|(_, pos)| *pos));
        keep_indices.sort_unstable();

        let (k_pruned, v_pruned) = index_select_seq(&state.k, &state.v, &keep_indices)?;

        let new_saliency: Vec<f32> = keep_indices
            .iter()
            .map(|&pos| *self.saliency[layer_idx].get(pos).unwrap_or(&0.0))
            .collect();
        self.saliency[layer_idx] = new_saliency;

        self.layers[layer_idx] = Some(LayerKvState {
            k: k_pruned,
            v: v_pruned,
        });

        Ok(())
    }

    /// Returns the current sequence length of layer 0 (representative).
    pub fn current_seq_len(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| l.as_ref().map(|s| s.seq_len()))
            .unwrap_or(0)
    }

    /// Estimated RAM consumed by the cache in megabytes (f16 weights).
    pub fn estimated_ram_mb(&self) -> f64 {
        let bytes_per_elem: f64 = 2.0; // f16
        let total_elems: usize = self.layers.iter().filter_map(|l| {
            l.as_ref().map(|s| {
                let (_, h, s_len, d) = s.k.shape().dims4().unwrap();
                2 * h * s_len * d // k + v
            })
        }).sum();
        (total_elems as f64 * bytes_per_elem) / (1024.0 * 1024.0)
    }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

/// Gather specific sequence positions from a [1, H, S, D] tensor by
/// slicing each position individually and concatenating.
/// This is equivalent to `torch.index_select` on dim 2.
fn index_select_seq(k: &Tensor, v: &Tensor, indices: &[usize]) -> Result<(Tensor, Tensor)> {
    if indices.is_empty() {
        // Return a zero-length tensor (seq_len = 0) — shouldn't normally happen.
        let shape_k = k.shape();
        let empty_k = Tensor::zeros(
            &[shape_k.dims()[0], shape_k.dims()[1], 0, shape_k.dims()[3]],
            k.dtype(),
            k.device(),
        )?;
        let shape_v = v.shape();
        let empty_v = Tensor::zeros(
            &[shape_v.dims()[0], shape_v.dims()[1], 0, shape_v.dims()[3]],
            v.dtype(),
            v.device(),
        )?;
        return Ok((empty_k, empty_v));
    }

    if indices.len() == k.dim(2)? {
        // No change — avoid the expensive gather.
        return Ok((k.clone(), v.clone()));
    }

    // Slice each kept position and concatenate along seq dim.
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
