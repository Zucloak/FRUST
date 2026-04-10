//! # Qwen 2.5 Transformer Model
//!
//! Implements the full Qwen2ForCausalLM architecture in Candle, matching
//! the exact layer naming schema used in the Hugging Face safetensors checkpoints
//! so that weights load directly via `VarBuilder::from_tensors`.
//!
//! Architecture recap:
//! - Embedding lookup (vocab_size × hidden_size)
//! - N × DecoderLayer:
//!     - RMSNorm (input_layernorm)
//!     - GroupedQueryAttention (with SparsifiedKVCache)
//!     - Residual add
//!     - RMSNorm (post_attention_layernorm)
//!     - SwiGLU MLP (gate_proj, up_proj, down_proj)
//!     - Residual add
//! - Final RMSNorm
//! - LM head (tied to embedding weights in Qwen 2.5)

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, Module, RmsNorm, VarBuilder};

use crate::attention::{AttentionConfig, GroupedQueryAttention};
use crate::kv_cache::SparsifiedKVCache;
use crate::memory_manager::{DeviceMap, LayerPager};

/// Compare two `Device` values via Debug (candle's `Device` lacks `PartialEq`).
fn device_same(a: &Device, b: &Device) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

// ─── Config ───────────────────────────────────────────────────────────────────

/// Subset of Qwen 2.5 `config.json` fields needed for model construction.
/// Populated by deserialising the JSON from the HF checkpoint directory.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen25Config {
    pub vocab_size:                 usize,
    pub hidden_size:                usize,
    pub intermediate_size:          usize,
    pub num_hidden_layers:          usize,
    pub num_attention_heads:        usize,
    pub num_key_value_heads:        usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings:    usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps:               f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta:                 f64,
    /// Compute dtype: "bfloat16", "float16", or "float32"
    pub torch_dtype:                String,
}

fn default_max_pos() -> usize { 32768 }
fn default_rms_eps() -> f64 { 1e-6 }
fn default_rope_theta() -> f64 { 1_000_000.0 }  // Qwen 2.5 uses YaRN with 1M theta

impl Qwen25Config {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn compute_dtype(&self) -> DType {
        match self.torch_dtype.as_str() {
            "bfloat16" => DType::BF16,
            "float16"  => DType::F16,
            _          => DType::F32,
        }
    }
}

// ─── SwiGLU MLP ──────────────────────────────────────────────────────────────

/// Feed-forward block using the SwiGLU activation:
///   output = down_proj( silu(gate_proj(x)) * up_proj(x) )
struct Mlp {
    gate_proj: Linear,
    up_proj:   Linear,
    down_proj: Linear,
}

impl Mlp {
    fn new(hidden: usize, intermediate: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, intermediate, vb.pp("gate_proj"))?,
            up_proj:   linear_no_bias(hidden, intermediate, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(intermediate, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up   = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?).map_err(anyhow::Error::from)
    }
}

// ─── DecoderLayer ─────────────────────────────────────────────────────────────

struct DecoderLayer {
    input_ln:   RmsNorm,
    attn:       GroupedQueryAttention,
    post_attn_ln: RmsNorm,
    mlp:        Mlp,
    /// Which device this layer's weights live on
    device:     Device,
}

impl DecoderLayer {
    fn new(cfg: &Qwen25Config, layer_idx: usize, vb: VarBuilder, device: Device) -> Result<Self> {
        let attn_cfg = AttentionConfig {
            hidden_size:              cfg.hidden_size,
            num_attention_heads:      cfg.num_attention_heads,
            num_key_value_heads:      cfg.num_key_value_heads,
            head_dim:                 cfg.head_dim(),
            rope_theta:               cfg.rope_theta,
            max_position_embeddings:  cfg.max_position_embeddings,
            layer_idx,
        };

        Ok(Self {
            input_ln:     rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            attn:         GroupedQueryAttention::new(attn_cfg, vb.pp("self_attn"))?,
            post_attn_ln: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
            mlp:          Mlp::new(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
            device,
        })
    }

    /// Forward one decoder layer.
    ///
    /// `x`: [batch, seq, hidden]
    /// Returns updated hidden states of the same shape.
    fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut SparsifiedKVCache,
        seq_offset: usize,
    ) -> Result<Tensor> {
        // Pre-norm + attention + residual
        let residual = x;
        let normed   = self.input_ln.forward(x)?;
        let attn_out = self.attn.forward(&normed, kv_cache, seq_offset)?;
        let x        = (residual + attn_out)?;

        // Pre-norm + MLP + residual
        let residual = &x;
        let normed   = self.post_attn_ln.forward(&x)?;
        let mlp_out  = self.mlp.forward(&normed)?;
        let x        = (residual + mlp_out)?;

        Ok(x)
    }
}

// ─── Qwen25Model ─────────────────────────────────────────────────────────────

/// The full Qwen 2.5 causal LM, ready to run autoregressive generation
/// with a `SparsifiedKVCache` for memory-efficient long-context inference.
pub struct Qwen25Model {
    embed_tokens: Embedding,
    layers:       Vec<DecoderLayer>,
    norm:         RmsNorm,
    lm_head:      Linear,
    cfg:          Qwen25Config,
    device_map:   DeviceMap,
    pager:        Option<LayerPager>,
}

impl Qwen25Model {
    /// Construct all layers from a `VarBuilder` pointing at the loaded safetensors.
    ///
    /// `device_map` controls per-layer placement. `pager` is `Some` when VRAM
    /// is too small even for a single layer (virtual paging mode).
    pub fn new(
        cfg: Qwen25Config,
        vb: VarBuilder,
        device_map: DeviceMap,
        gpu_device: &Device,
        pager: Option<LayerPager>,
    ) -> Result<Self> {
        // Debug: check if we can find the embedding weights
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("model.embed_tokens"))
            .context("Failed to load embed_tokens - check weight naming")?;
        
        tracing::info!("Loaded embed_tokens with shape {:?}", embed_tokens.embeddings().shape());

        let layers: Vec<DecoderLayer> = (0..cfg.num_hidden_layers)
            .map(|i| {
                let layer_device = device_map.device_for_layer(i, gpu_device);
                DecoderLayer::new(&cfg, i, vb.pp(&format!("model.layers.{i}")), layer_device)
            })
            .collect::<Result<_>>()
            .context("Failed to load decoder layers")?;

        let norm    = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model.norm"))
            .context("Failed to load final norm")?;
        
        // Qwen 2.5 ties lm_head weights to embed_tokens (no separate lm_head weights file),
        // so we construct a linear layer from the embedding weight directly.
        let lm_head = Linear::new(embed_tokens.embeddings().clone(), None);

        tracing::info!(
            "Model loaded: {} layers ({} GPU / {} CPU), {} vocab",
            cfg.num_hidden_layers, device_map.gpu_layers, device_map.cpu_layers, cfg.vocab_size
        );
        Ok(Self { embed_tokens, layers, norm, lm_head, cfg, device_map, pager })
    }

    /// Forward pass through the full model.
    ///
    /// `input_ids`:  [batch=1, seq]   — token IDs for this step (single token during generation)
    /// `kv_cache`:    mutable ref to the shared SparsifiedKVCache
    /// `seq_offset`:  number of tokens already in the KV cache (for RoPE)
    ///
    /// Returns logits: [batch=1, seq, vocab_size]
    pub fn forward(
        &self,
        input_ids: &Tensor,
        kv_cache:  &mut SparsifiedKVCache,
        seq_offset: usize,
    ) -> Result<Tensor> {
        let dtype = self.cfg.compute_dtype();

        // Token embedding
        let mut hidden = self.embed_tokens.forward(input_ids)?
            .to_dtype(dtype)?; // [1, seq, hidden]

        // Transformer layers — with cross-device transfer support
        let mut prev_device: Option<&Device> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            // Transfer hidden states if crossing device boundaries
            let need_transfer = prev_device
                .map(|pd| !device_same(pd, &layer.device))
                .unwrap_or(false);

            if need_transfer {
                // If pager is active, use it; otherwise direct device transfer
                if let Some(ref pager) = self.pager {
                    if pager.is_active() {
                        hidden = pager.page_in(&hidden)?;
                    } else {
                        hidden = hidden.to_device(&layer.device)?;
                    }
                } else {
                    hidden = hidden.to_device(&layer.device)?;
                }
            }

            hidden = layer.forward(&hidden, kv_cache, seq_offset)
                .with_context(|| format!("forward pass through decoder layer {i}"))?;

            // If pager is active and this layer was paged in, page out
            if let Some(ref pager) = self.pager {
                if pager.is_active() && !device_same(&layer.device, &Device::Cpu) {
                    hidden = pager.page_out(&hidden)?;
                }
            }

            prev_device = Some(&layer.device);
        }

        // Ensure final hidden is on the right device for lm_head
        if !device_same(hidden.device(), self.embed_tokens.embeddings().device()) {
            hidden = hidden.to_device(self.embed_tokens.embeddings().device())?;
        }

        // Final norm + LM head (only need the last token's logits for generation)
        let last_hidden = hidden.i((.., hidden.dim(1)? - 1, ..))?.unsqueeze(1)?; // [1, 1, hidden]
        let normed      = self.norm.forward(&last_hidden)?;
        let logits      = self.lm_head.forward(&normed)?; // [1, 1, vocab_size]

        // Return as [vocab_size] for easy argmax / sampling
        let logits = logits.squeeze(0)?.squeeze(0)?; // [vocab_size]
        Ok(logits)
    }

    pub fn config(&self) -> &Qwen25Config {
        &self.cfg
    }

    pub fn device_map(&self) -> &DeviceMap {
        &self.device_map
    }
}

// ─── Sampling ─────────────────────────────────────────────────────────────────

/// Greedy + top-p + temperature sampling from logits.
///
/// This gives the user a continuum from deterministic (temp=0, pure greedy)
/// to creative (high temp + nucleus sampling) generation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SamplingParams {
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default = "default_top_p")]
    pub top_p:       f64,
    #[serde(default = "default_top_k")]
    pub top_k:       usize,
    /// Penalty for repeated tokens (1.0 = no penalty, >1.0 = more penalty)
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f64,
    /// Additive presence penalty: subtracted from logits of any token that has
    /// appeared in the generated sequence. 0.0 = no effect, 2.0 = strong penalty.
    /// Qwen 3.5 officially requires 2.0 for non-thinking mode to prevent loops.
    #[serde(default = "default_presence_penalty")]
    pub presence_penalty: f64,
}

fn default_temperature() -> f64 { 0.7 }
fn default_top_p() -> f64 { 0.9 }
fn default_top_k() -> usize { 50 }
fn default_repetition_penalty() -> f64 { 1.1 }
fn default_presence_penalty() -> f64 { 0.0 }

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 50,
            repetition_penalty: 1.5,  // Stronger penalty needed for small models (0.8B) to prevent loops
            presence_penalty: 0.2,    // Presence penalty helps break repetition cycles
        }
    }
}

/// Sample the next token from `logits` [vocab_size].
/// If `generated_tokens` is provided, applies repetition penalty to those tokens.
pub fn sample_next_token(
    logits: &Tensor,
    params: &SamplingParams,
) -> Result<u32> {
    sample_next_token_with_repetition(logits, params, &[])
}

/// Sample with optional repetition penalty on generated tokens.
pub fn sample_next_token_with_repetition(
    logits: &Tensor,
    params: &SamplingParams,
    generated_tokens: &[u32],
) -> Result<u32> {
    // Temperature scaling
    let logits = if params.temperature > 0.0 {
        (logits / params.temperature)?
    } else {
        logits.clone()
    };

    let mut logits_v: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
    
    // Apply repetition penalty to generated tokens
    // Penalize tokens that have already been generated
    if (params.repetition_penalty > 1.0 || params.presence_penalty > 0.0) && !generated_tokens.is_empty() {
        // Use a HashSet to avoid penalizing the same token multiple times
        let seen_tokens: std::collections::HashSet<u32> = generated_tokens.iter().copied().collect();
        for &token in &seen_tokens {
            if (token as usize) < logits_v.len() {
                // Multiplicative repetition penalty (scales the logit)
                if params.repetition_penalty > 1.0 {
                    let logit = logits_v[token as usize];
                    if logit > 0.0 {
                        // Positive logits: divide by penalty
                        logits_v[token as usize] = logit / params.repetition_penalty as f32;
                    } else {
                        // Negative logits: multiply by penalty (makes more negative)
                        logits_v[token as usize] = logit * params.repetition_penalty as f32;
                    }
                }
                // Additive presence penalty (subtracts a flat amount)
                // This is what OpenAI/Qwen calls "presence_penalty" — it discourages
                // ANY token that has appeared before, regardless of how many times.
                if params.presence_penalty > 0.0 {
                    logits_v[token as usize] -= params.presence_penalty as f32;
                }
            }
        }
    }

    // Greedy mode: just return argmax
    if params.temperature <= 0.0 {
        let argmax = logits_v
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite()) // Filter out NaN/Inf
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Less))
            .map(|(i, _)| i)
            .unwrap_or(0);
        return Ok(argmax as u32);
    }

    // ── Step 1: Top-K ────────────────────────────────────────────────────
    // Build (logit, vocab_idx) pairs and sort descending
    let mut candidates: Vec<(f32, u32)> = logits_v
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite()) // Filter out NaN/Inf
        .map(|(i, &v)| (v, i as u32))
        .collect();
    candidates.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Less));

    // Keep only top-k
    let k = params.top_k.min(candidates.len());
    candidates.truncate(k);

    // Handle case where all logits were NaN/Inf - return token 0 as fallback
    if candidates.is_empty() {
        return Ok(0);
    }

    // ── Step 2: Softmax over the filtered candidates ─────────────────────
    let max_l = candidates[0].0 as f64;
    let exps: Vec<f64> = candidates.iter().map(|(l, _)| ((*l as f64) - max_l).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let probs: Vec<(f64, u32)> = exps.iter().zip(candidates.iter())
        .map(|(&e, &(_, idx))| (e / sum_exp, idx))
        .collect();
    // probs is already sorted descending (by logit ≈ by prob after softmax)

    // ── Step 3: Top-P (nucleus) ──────────────────────────────────────────
    let mut cumprob = 0.0;
    let mut nucleus: Vec<(f64, u32)> = Vec::new();
    for &(p, idx) in &probs {
        nucleus.push((p, idx));
        cumprob += p;
        if cumprob >= params.top_p {
            break;
        }
    }

    // ── Step 4: Renormalize and sample ───────────────────────────────────
    let total: f64 = nucleus.iter().map(|(p, _)| p).sum();
    let r: f64 = rand_f64();
    let mut cumsum = 0.0;
    for &(p, idx) in &nucleus {
        cumsum += p / total;
        if r < cumsum {
            return Ok(idx);
        }
    }

    // Fallback: first candidate (highest probability)
    Ok(nucleus[0].1)
}

/// Minimal LCG-based random f64 in [0, 1) — avoids pulling in a large rand crate.
/// Uses thread-local state for thread safety.
fn rand_f64() -> f64 {
    use std::cell::Cell;
    thread_local! {
        static SEED: Cell<u64> = Cell::new(
            // Initialise from the current time (nanoseconds mod a prime)
            std::time::SystemTime::UNIX_EPOCH
                .elapsed()
                .unwrap_or_default()
                .subsec_nanos() as u64
        );
    }
    SEED.with(|s| {
        // LCG parameters from Knuth — good enough for sampling
        let next = s.get().wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s.set(next);
        (next >> 11) as f64 / (1u64 << 53) as f64
    })
}
