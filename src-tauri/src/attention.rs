//! # Grouped-Query Attention with RoPE + Optional Flash Attention
//!
//! Implements the attention mechanism used by Qwen 2.5, which uses:
//! - **GQA** (Grouped-Query Attention): num_key_value_heads < num_attention_heads
//!   → KV heads are shared across groups of query heads, reducing the KV-cache size.
//! - **RoPE** (Rotary Position Embeddings): applied to Q and K before the dot product.
//! - **Flash Attention 2**: used when the `cuda` feature is enabled; otherwise falls
//!   back to a manual scaled dot-product with a causal mask.
//!
//! The `SparsifiedKVCache` is threaded through every forward call so that pruning
//! happens transparently inside this module.

use anyhow::{bail, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};

use crate::kv_cache::{LayerKvState, SparsifiedKVCache};

// ─── RoPE ─────────────────────────────────────────────────────────────────────

/// Pre-computed cosine/sine tables for Rotary Position Embeddings.
///
/// Qwen 2.5 uses RoPE with `rope_theta = 1_000_000.0` (YaRN-based extended context).
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor, // [max_seq, head_dim/2]
    sin: Tensor, // [max_seq, head_dim/2]
}

impl RotaryEmbedding {
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        rope_theta: f64,
        device: &Device,
    ) -> Result<Self> {
        let half_dim = head_dim / 2;
        // inv_freq[i] = 1 / theta^(2i / head_dim)
        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| 1.0_f32 / (rope_theta as f32).powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (half_dim,), device)?;

        // positions [0, 1, ..., max_seq_len-1]
        let positions: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
        let positions = Tensor::from_vec(positions, (max_seq_len,), device)?;

        // outer product: [max_seq, half_dim]
        let freqs = positions
            .unsqueeze(1)?
            .broadcast_mul(&inv_freq.unsqueeze(0)?)?;

        let cos = freqs.cos()?.to_dtype(DType::F32)?;
        let sin = freqs.sin()?.to_dtype(DType::F32)?;

        Ok(Self { cos, sin })
    }

    /// Apply RoPE to a query or key tensor.
    ///
    /// x shape: [batch, n_heads, seq, head_dim]
    /// Returns the same shape with rotary embeddings applied.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let (_b, _h, s, _d) = x.shape().dims4()?;
        let x_dtype = x.dtype();

        // Slice the cos/sin tables to [s, half_d] at the correct offset.
        let cos = self.cos.i(offset..offset + s)?;
        let sin = self.sin.i(offset..offset + s)?;

        // candle_nn::rotary_emb::rope expects inputs to be contiguous
        // and cos/sin to be [seq_len, head_dim/2] or Broadcastable arrays.
        let out = candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)?
            .to_dtype(x_dtype)?;
        Ok(out)
    }
}

// ─── Causal Mask ──────────────────────────────────────────────────────────────

/// Build a causal mask with -inf above the diagonal so past tokens cannot attend
/// to future tokens.  Shape: [1, 1, q_len, kv_len].
pub fn causal_mask(q_len: usize, kv_len: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..q_len)
        .flat_map(|q| {
            (0..kv_len).map(move |k| {
                // Allow attending to positions up to and including the current q position.
                if k <= q + (kv_len - q_len) {
                    0.0_f32
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    Ok(Tensor::from_vec(mask, (1, 1, q_len, kv_len), device)?)
}

// ─── GroupedQueryAttention ────────────────────────────────────────────────────

/// Configuration for GQA, loaded from the Qwen 2.5 `config.json`.
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,    // Q heads
    pub num_key_value_heads: usize,    // KV heads (< Q heads for GQA)
    pub head_dim: usize,               // hidden_size / num_attention_heads
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub layer_idx: usize,
}

/// GQA multi-head attention with:
/// - Separate QKV projection weights (not fused, matching Qwen 2.5 architecture).
/// - RoPE applied in float32 then cast to the compute dtype.
/// - Flash Attention when compiled with `--features cuda`.
/// - Manual scaled-dot-product attention with causal mask otherwise.
pub struct GroupedQueryAttention {
    q_proj: candle_nn::Linear,
    k_proj: candle_nn::Linear,
    v_proj: candle_nn::Linear,
    o_proj: candle_nn::Linear,
    rope:   RotaryEmbedding,
    cfg:    AttentionConfig,
    /// Expansion factor: how many Q heads share each KV head.
    kv_groups: usize,
}

impl GroupedQueryAttention {
    pub fn new(cfg: AttentionConfig, vb: VarBuilder) -> Result<Self> {
        let h  = cfg.hidden_size;
        let qd = cfg.num_attention_heads    * cfg.head_dim;
        let kd = cfg.num_key_value_heads    * cfg.head_dim;

        let q_proj = candle_nn::linear_no_bias(h, qd, vb.pp("q_proj"))?;
        let k_proj = candle_nn::linear_no_bias(h, kd, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear_no_bias(h, kd, vb.pp("v_proj"))?;
        let o_proj = candle_nn::linear_no_bias(qd, h,  vb.pp("o_proj"))?;

        let rope = RotaryEmbedding::new(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            vb.device(),
        )?;

        let kv_groups = cfg.num_attention_heads / cfg.num_key_value_heads;

        Ok(Self { q_proj, k_proj, v_proj, o_proj, rope, cfg, kv_groups })
    }

    /// Run the attention forward pass for one new token.
    ///
    /// - `x`:            [batch, seq=1, hidden]      ← the current token hidden state
    /// - `kv_cache`:     mutable reference to the full-model KV cache
    /// - `seq_offset`:   how many tokens have already been generated (used for RoPE)
    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut SparsifiedKVCache,
        seq_offset: usize,
    ) -> Result<Tensor> {
        let (b, q_len, _) = x.shape().dims3()?;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let dk = self.cfg.head_dim;

        // ── Project ──────────────────────────────────────────────────────────
        // Keep input in the same dtype as the weights to avoid dtype mismatch.
        // The weights are loaded in the model's compute dtype (BF16 for Qwen 2.5).
        let q = self.q_proj.forward(x)?  // [b, q_len, nq * dk]
            .reshape((b, q_len, nq, dk))?
            .transpose(1, 2)?;                 // [b, nq, q_len, dk]

        let k = self.k_proj.forward(x)?  // [b, q_len, nkv * dk]
            .reshape((b, q_len, nkv, dk))?
            .transpose(1, 2)?;                 // [b, nkv, q_len, dk]

        let v = self.v_proj.forward(x)?  // [b, q_len, nkv * dk]
            .reshape((b, q_len, nkv, dk))?
            .transpose(1, 2)?;                 // [b, nkv, q_len, dk]

        // ── RoPE ─────────────────────────────────────────────────────────────
        let q = self.rope.apply(&q, seq_offset)?;
        let k = self.rope.apply(&k, seq_offset)?;

        // ── KV Cache append + (maybe) sparsification ─────────────────────────
        let (k_full, v_full) = kv_cache.append(self.cfg.layer_idx, &k, &v)?;

        let kv_len = k_full.dim(2)?;

        // ── Expand KV for GQA ─────────────────────────────────────────────────
        // Use the same approach as candle's official repeat_kv:
        // cat along dim 2 (seq), then reshape to merge into head dimension.
        // This correctly interleaves: [h0,h0,...,h0,h1,h1,...,h1]
        let k_exp = if self.kv_groups > 1 {
            let (b_k, n_kv_head, seq, head_dim) = k_full.dims4()?;
            Tensor::cat(&vec![&k_full; self.kv_groups], 2)?
                .reshape((b_k, n_kv_head * self.kv_groups, seq, head_dim))?
                .contiguous()?
        } else {
            k_full.clone()
        };
        let v_exp = if self.kv_groups > 1 {
            let (b_v, n_kv_head, seq, head_dim) = v_full.dims4()?;
            Tensor::cat(&vec![&v_full; self.kv_groups], 2)?
                .reshape((b_v, n_kv_head * self.kv_groups, seq, head_dim))?
                .contiguous()?
        } else {
            v_full.clone()
        };

        // ── Scaled Dot-Product Attention ──────────────────────────────────────
        let scale = (dk as f64).sqrt();

        #[cfg(feature = "cuda-flash")]
        let attn_out = {
            // Flash Attention 2 path: avoids materialising the full [nq, q_len, kv_len] matrix.
            // Requires q, k, v in [b, seq, heads, dk] (FA2's expected layout).
            use candle_flash_attn::flash_attn;
            let q_fa = q.transpose(1, 2)?.contiguous()?; // [b, q_len, nq, dk]
            let k_fa = k_exp.transpose(1, 2)?.contiguous()?;
            let v_fa = v_exp.transpose(1, 2)?.contiguous()?;
            // softmax_scale = 1 / sqrt(dk)
            let softmax_scale = (dk as f32).powf(-0.5);
            // causal=true → lower-triangular mask baked in
            flash_attn(&q_fa, &k_fa, &v_fa, softmax_scale, q_len > 1)?
                .transpose(1, 2)? // back to [b, nq, q_len, dk]
        };

        #[cfg(not(feature = "cuda-flash"))]
        let attn_out = {
            // Manual SDPA: fully correct but O(seq^2) memory.
            let k_t = k_exp.transpose(2, 3)?; // [b, nq, dk, kv_len]
            let logits = (q.matmul(&k_t)? / scale)?; // [b, nq, q_len, kv_len]

            // Apply causal mask (for prefill q_len > 1; for decode q_len = 1 no-op).
            let logits = if q_len > 1 {
                let mask = causal_mask(q_len, kv_len, logits.device())?;
                // Broadcast mask from [1, 1, q_len, kv_len] to [b, nq, q_len, kv_len]
                let mask = mask.broadcast_as(logits.shape())?;
                (logits + mask)?
            } else {
                logits
            };

            let weights = candle_nn::ops::softmax_last_dim(&logits)?; // [b, nq, q_len, kv_len]

            // DMS: Feed attention weights back into the KV-cache scoring system.
            // This enables blended saliency = (1-w)*L2_norm + w*attention_EMA
            // TEMPORARILY DISABLED for debugging decode gibberish
            // let _ = kv_cache.update_scores_from_attention(self.cfg.layer_idx, &weights);

            weights.matmul(&v_exp)?                                     // [b, nq, q_len, dk]
        };

        // ── Output projection ─────────────────────────────────────────────────
        let out = attn_out
            .transpose(1, 2)?              // [b, q_len, nq, dk]
            .reshape((b, q_len, nq * dk))? // [b, q_len, hidden]
            .to_dtype(x.dtype())?;         // cast back to model dtype

        self.o_proj.forward(&out).map_err(anyhow::Error::from)
    }
}
