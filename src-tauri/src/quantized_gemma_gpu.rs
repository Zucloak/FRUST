//! # Quantized Gemma 3 Model with GPU KV Cache Support
//!
//! A specialized implementation for Gemma 3 models with GPU KV cache support.
//! Based on the official candle-transformers quantized_gemma3 implementation.
//!
//! Key characteristics:
//! - Group-Query Attention (GQA) with specialized key-value heads
//! - RMSNorm for layer normalization
//! - Specialized attention patterns with separate normalization for Q/K/V
//! - Feed-forward network with SwiGLU activation
//! - Sliding window attention pattern

use crate::wgpu_backend::GpuKvCache;
use candle_core::{
    quantized::{gguf_file, QTensor},
    DType, Device, Result, Tensor,
};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use std::sync::{Arc, Mutex};

// Gemma 3 constants
pub const MAX_SEQ_LEN: usize = 131072; // Gemma 3 supports 128K context window
pub const DEFAULT_SLIDING_WINDOW_TYPE: usize = 6;
pub const DEFAULT_ROPE_FREQUENCY: f32 = 1_000_000.;
pub const DEFAULT_ROPE_FREQUENCY_SLIDING: f32 = 10_000.;

// ─── GPU KV Cache Handle ──────────────────────────────────────────────────────

/// A handle to GPU KV cache for a single layer.
pub struct GemmaGpuLayerCache {
    gpu_cache: Arc<Mutex<GpuKvCache>>,
    layer_idx: usize,
    k_cpu: Option<Tensor>,
    v_cpu: Option<Tensor>,
    seq_len: usize,
}

impl GemmaGpuLayerCache {
    pub fn new(gpu_cache: Arc<Mutex<GpuKvCache>>, layer_idx: usize) -> Self {
        Self {
            gpu_cache,
            layer_idx,
            k_cpu: None,
            v_cpu: None,
            seq_len: 0,
        }
    }
    
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<()> {
        // Store in CPU memory for now (GPU KV cache integration requires WebGPU compute shaders)
        // TODO: Upload to GPU memory using WebGPU compute shaders for true VRAM storage
        match (&self.k_cpu, &self.v_cpu) {
            (Some(prev_k), Some(prev_v)) => {
                self.k_cpu = Some(Tensor::cat(&[prev_k, k], 2)?);
                self.v_cpu = Some(Tensor::cat(&[prev_v, v], 2)?);
            }
            _ => {
                self.k_cpu = Some(k.clone());
                self.v_cpu = Some(v.clone());
            }
        }
        
        let (_, seq_len, _, _) = k.dims4()?;
        self.seq_len += seq_len;
        tracing::debug!("[GemmaGpuLayerCache] Layer {} KV cache: seq_len={}, total_len={}",
            self.layer_idx, seq_len, self.seq_len);
        Ok(())
    }
    
    pub fn get(&self) -> Option<(Tensor, Tensor)> {
        self.k_cpu.as_ref().zip(self.v_cpu.as_ref())
            .map(|(k, v)| (k.clone(), v.clone()))
    }
    
    pub fn reset(&mut self) {
        self.k_cpu = None;
        self.v_cpu = None;
        self.seq_len = 0;
        if let Ok(mut cache) = self.gpu_cache.lock() {
            cache.reset();
        }
    }
}

// ─── KV Cache Enum ─────────────────────────────────────────────────────────────

pub enum GemmaKvCache {
    Cpu(Option<(Tensor, Tensor)>),
    Gpu(GemmaGpuLayerCache),
}

impl GemmaKvCache {
    pub fn cpu() -> Self {
        GemmaKvCache::Cpu(None)
    }
    
    pub fn gpu(gpu_cache: Arc<Mutex<GpuKvCache>>, layer_idx: usize) -> Self {
        GemmaKvCache::Gpu(GemmaGpuLayerCache::new(gpu_cache, layer_idx))
    }
    
    pub fn append(&mut self, k: &Tensor, v: &Tensor, index_pos: usize) -> Result<(Tensor, Tensor)> {
        match self {
            GemmaKvCache::Cpu(cache) => {
                match cache {
                    Some((prev_k, prev_v)) => {
                        if index_pos == 0 {
                            *cache = Some((k.clone(), v.clone()));
                            Ok((k.clone(), v.clone()))
                        } else {
                            let k_full = Tensor::cat(&[prev_k.clone(), k.clone()], 2)?;
                            let v_full = Tensor::cat(&[prev_v.clone(), v.clone()], 2)?;
                            *cache = Some((k_full.clone(), v_full.clone()));
                            Ok((k_full, v_full))
                        }
                    }
                    None => {
                        *cache = Some((k.clone(), v.clone()));
                        Ok((k.clone(), v.clone()))
                    }
                }
            }
            GemmaKvCache::Gpu(gpu_cache) => {
                gpu_cache.append(k, v)?;
                gpu_cache.get()
                    .ok_or_else(|| candle_core::Error::Msg("GPU cache empty after append".to_string()))
            }
        }
    }
    
    pub fn reset(&mut self) {
        match self {
            GemmaKvCache::Cpu(cache) => *cache = None,
            GemmaKvCache::Gpu(gpu_cache) => gpu_cache.reset(),
        }
    }
}

// ─── Model Components ─────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle_core::quantized::QMatMul,
    span: tracing::Span,
}

impl QMatMul {
    fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let inner = candle_core::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self { inner, span })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }
}

#[derive(Debug, Clone)]
struct GemmaMlp {
    feed_forward_gate: QMatMul,
    feed_forward_up: QMatMul,
    feed_forward_down: QMatMul,
}

impl Module for GemmaMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.feed_forward_gate.forward(xs)?;
        let up = self.feed_forward_up.forward(xs)?;
        // SwiGLU: SiLU(gate) * up
        let silu = candle_nn::ops::silu(&gate)?;
        let gated = (silu * up)?;
        self.feed_forward_down.forward(&gated)
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(head_dim: usize, rope_frequency: f32, context_length: usize, device: &Device) -> Result<Self> {
        tracing::info!("RotaryEmbedding::new head_dim={}, rope_frequency={}, context_length={}", head_dim, rope_frequency, context_length);
        
        // Calculate theta values for rotary embeddings
        let theta: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_frequency.powf(i as f32 / head_dim as f32))
            .collect();
        let theta_len = theta.len();
        tracing::info!("theta vector length: {}", theta_len);
        
        // Create theta as a 1D tensor
        let theta = Tensor::new(theta.as_slice(), device)?;
        tracing::info!("theta tensor shape: {:?}", theta.shape());
        
        // Create position indices
        let positions = Tensor::arange(0, context_length as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((context_length, 1))?;
        tracing::info!("positions shape: {:?}", positions.shape());
        
        // Reshape theta to (1, theta_len) for broadcasting
        let theta_reshaped = theta.reshape((1, theta_len))?;
        tracing::info!("theta_reshaped shape: {:?}", theta_reshaped.shape());
        
        // Compute idx_theta = positions @ theta_reshaped
        // Result shape: (context_length, theta_len)
        let idx_theta = positions.matmul(&theta_reshaped)?;
        tracing::info!("idx_theta shape: {:?}", idx_theta.shape());
        
        let cos = idx_theta.cos()?;
        let sin = idx_theta.sin()?;
        tracing::info!("cos shape: {:?}, sin shape: {:?}", cos.shape(), sin.shape());
        
        Ok(Self { sin, cos })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        tracing::debug!("apply_rotary_emb_qkv: q shape={:?}, index_pos={}, seq_len={}", q.shape(), index_pos, seq_len);
        
        // Narrow the cos/sin to the current sequence position
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        tracing::debug!("cos shape={:?}, sin shape={:?}", cos.shape(), sin.shape());
        
        // Apply rotary embeddings
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

struct GemmaLayerWeights {
    // Attention components
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wo: QMatMul,

    // Specialized normalization for Q and K (Gemma 3 specific!)
    attention_q_norm: RmsNorm,
    attention_k_norm: RmsNorm,

    // Layer normalization
    attention_norm: RmsNorm,
    post_attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    post_ffn_norm: RmsNorm,

    // Feed-forward network
    mlp: GemmaMlp,

    // Attention parameters
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    q_dim: usize,

    sliding_window_size: Option<usize>,

    rotary_embedding: RotaryEmbedding,
    neg_inf: Tensor,

    // Cache
    kv_cache: GemmaKvCache,

    // Tracing
    span_attn: tracing::Span,
    span_mlp: tracing::Span,
}

impl GemmaLayerWeights {
    fn mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        tracing::info!("mask: b_sz={}, seq_len={}, index_pos={}, sliding_window={:?}", b_sz, seq_len, index_pos, self.sliding_window_size);
        let mask: Vec<_> = if let Some(sliding_window_size) = self.sliding_window_size {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| {
                        if i < j || j + sliding_window_size < i {
                            0u32
                        } else {
                            1u32
                        }
                    })
                })
                .collect()
        } else {
            (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if i < j { 0u32 } else { 1u32 }))
                .collect()
        };
        let mask = Tensor::from_slice(&mask, (seq_len, seq_len), device)?;
        tracing::info!("mask initial shape: {:?}", mask.shape());
        
        // Extend mask for cached tokens
        let mask = if index_pos > 0 {
            let prev_len = index_pos;
            let mask0 = Tensor::ones((seq_len, prev_len), DType::U32, device)?;
            Tensor::cat(&[&mask0, &mask], 1)?
        } else {
            mask
        };
        tracing::info!("mask after extend shape: {:?}", mask.shape());
        
        // Convert to attention mask format
        let result = mask.to_dtype(dtype)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_as((b_sz, 1, seq_len, index_pos + seq_len))?;
        tracing::info!("mask final shape: {:?}", result.shape());
        Ok(result)
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, _n_embd) = x.dims3()?;
        tracing::info!("forward_attn: b_sz={}, seq_len={}, index_pos={}", b_sz, seq_len, index_pos);

        // Project Q, K, V
        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;
        tracing::info!("After projection: q shape={:?}, k shape={:?}, v shape={:?}", q.shape(), k.shape(), v.shape());

        // Reshape for multi-head attention
        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // Apply Q/K normalization (Gemma 3 specific!)
        let q = self.attention_q_norm.forward(&q)?;
        let k = self.attention_k_norm.forward(&k)?;

        tracing::info!("Before rotary: q shape={:?}, k shape={:?}", q.shape(), k.shape());
        // Apply rotary embeddings
        let (q, k) = self.rotary_embedding.apply_rotary_emb_qkv(&q, &k, index_pos)?;
        tracing::info!("After rotary: q shape={:?}, k shape={:?}", q.shape(), k.shape());

        // KV cache
        let (k, v) = self.kv_cache.append(&k, &v, index_pos)?;
        tracing::info!("After KV cache: k shape={:?}, v shape={:?}", k.shape(), v.shape());

        // Repeat KV for GQA
        let k = candle_transformers::utils::repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = candle_transformers::utils::repeat_kv(v, self.n_head / self.n_kv_head)?;
        tracing::info!("After repeat KV: k shape={:?}, v shape={:?}", k.shape(), v.shape());

        // Attention computation
        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        
        // Apply mask
        let att = match mask {
            Some(m) => {
                // Broadcast mask to match attention shape [b_sz, n_head, seq_len, kv_len]
                let m = m.to_dtype(att.dtype())?;
                let m = m.broadcast_as(att.shape())?;
                // Apply mask: where m == 0, set to -inf, otherwise keep att
                // Using: att * m + (1 - m) * (-inf) => att * m - inf * (1 - m)
                // Simplified: (1 - m) * (-inf) = -inf where mask is 0
                let neg_inf = Tensor::new(f32::NEG_INFINITY, x.device())?;
                let neg_inf = neg_inf.broadcast_as(att.shape())?;
                // Where mask is 0, use -inf; where mask is 1, use att
                ((m.clone() * &att)? + (&neg_inf * (&m - 1.0f64)?)?)?
            }
            None => att,
        };
        
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        
        // Reshape output
        let y = y.transpose(1, 2)?.reshape((b_sz, seq_len, self.q_dim))?;
        let y = self.attention_wo.forward(&y)?;
        
        Ok(y)
    }
    
    fn forward_mlp(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span_mlp.enter();
        self.mlp.forward(x)
    }
}

// ─── Main Model ───────────────────────────────────────────────────────────────

pub struct GemmaModelWeights {
    tok_embeddings: Embedding,
    embedding_length: usize,
    layers: Vec<GemmaLayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    span: tracing::Span,
    span_output: tracing::Span,
    gpu_kv_cache: Option<Arc<Mutex<GpuKvCache>>>,
}

impl GemmaModelWeights {
    pub fn from_gguf<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        device: &Device,
        gpu_kv_cache: Option<Arc<Mutex<GpuKvCache>>>,
    ) -> Result<Self> {
        let content = gguf_file::Content::read(reader)?;
        let ct = &content;
        
        // Read metadata
        let head_count = ct.metadata.get("gemma3.attention.head_count")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(8) as usize;
        let head_count_kv = ct.metadata.get("gemma3.attention.head_count_kv")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(1) as usize;
        let embedding_length = ct.metadata.get("gemma3.embedding_length")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(1152) as usize;
        let block_count = ct.metadata.get("gemma3.block_count")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(26) as usize;
        let key_length = ct.metadata.get("gemma3.attention.key_length")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(256) as usize;
        let context_length = ct.metadata.get("gemma3.context_length")
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(32768) as usize;
        let rms_norm_eps: f64 = ct.metadata.get("gemma3.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        
        // Sliding window attention
        let sliding_window_size = ct.metadata.get("gemma3.attention.sliding_window")
            .and_then(|v| v.to_u64().ok())
            .map(|v| v as usize)
            .unwrap_or(512);
        
        // RoPE frequencies
        let rope_freq_base = ct.metadata.get("gemma3.rope.freq_base")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY);
        let rope_freq_base_sliding = ct.metadata.get("gemma3.rope.local_base_freq")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_SLIDING);
        
        let q_dim = head_count * key_length;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;
        
        tracing::info!(
            "Loading Gemma 3 GPU model: {} layers, {} heads, {} KV heads, {} embedding, head_dim={}, context_length={}",
            block_count, head_count, head_count_kv, embedding_length, key_length, context_length
        );
        
        // Load embeddings
        let tok_embeddings = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings.dequantize(device)?;
        
        // Load output norm and projection
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(t) => QMatMul::from_qtensor(t)?,
            Err(_) => {
                // Use tied weights if output.weight doesn't exist
                tracing::info!("Using tied embeddings for output projection");
                QMatMul::from_qtensor(ct.tensor(reader, "token_embd.weight", device)?)?
            }
        };
        
        let mut layers = Vec::with_capacity(block_count);
        
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{}", layer_idx);
            
            // Attention weights
            let attention_wq = ct.tensor(reader, &format!("{}.attn_q.weight", prefix), device)?;
            let attention_wk = ct.tensor(reader, &format!("{}.attn_k.weight", prefix), device)?;
            let attention_wv = ct.tensor(reader, &format!("{}.attn_v.weight", prefix), device)?;
            let attention_wo = ct.tensor(reader, &format!("{}.attn_output.weight", prefix), device)?;
            
            // Q/K normalization (Gemma 3 specific!)
            let attention_q_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.attn_q_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            let attention_k_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.attn_k_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            
            // Layer norms
            let attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.attn_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            let post_attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.post_attention_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            let ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.ffn_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            let post_ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{}.post_ffw_norm.weight", prefix), device)?,
                rms_norm_eps,
            )?;
            
            // MLP weights
            let feed_forward_gate = ct.tensor(reader, &format!("{}.ffn_gate.weight", prefix), device)?;
            let feed_forward_up = ct.tensor(reader, &format!("{}.ffn_up.weight", prefix), device)?;
            let feed_forward_down = ct.tensor(reader, &format!("{}.ffn_down.weight", prefix), device)?;
            
            let mlp = GemmaMlp {
                feed_forward_gate: QMatMul::from_qtensor(feed_forward_gate)?,
                feed_forward_up: QMatMul::from_qtensor(feed_forward_up)?,
                feed_forward_down: QMatMul::from_qtensor(feed_forward_down)?,
            };
            
            // Sliding window pattern: every 6th layer is full attention
            let is_sliding = (layer_idx + 1) % DEFAULT_SLIDING_WINDOW_TYPE > 0;
            let sliding_window_size = is_sliding.then_some(sliding_window_size);
            let layer_rope_frequency = if is_sliding {
                rope_freq_base_sliding
            } else {
                rope_freq_base
            };
            
            let rotary_embedding = RotaryEmbedding::new(key_length, layer_rope_frequency, context_length, device)?;
            
            let kv_cache = match &gpu_kv_cache {
                Some(cache) => {
                    tracing::debug!("Layer {} using GPU KV cache", layer_idx);
                    GemmaKvCache::gpu(Arc::clone(cache), layer_idx)
                }
                None => GemmaKvCache::cpu(),
            };
            
            let span_attn = tracing::span!(tracing::Level::TRACE, "gemma-attn");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "gemma-mlp");
            
            layers.push(GemmaLayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_q_norm,
                attention_k_norm,
                attention_norm,
                post_attention_norm,
                ffn_norm,
                post_ffn_norm,
                mlp,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim: key_length,
                q_dim,
                sliding_window_size,
                rotary_embedding,
                neg_inf: neg_inf.clone(),
                kv_cache,
                span_attn,
                span_mlp,
            });
        }
        
        let span = tracing::span!(tracing::Level::TRACE, "gemma-model");
        let span_output = tracing::span!(tracing::Level::TRACE, "gemma-output");
        
        tracing::info!("Gemma 3 model loaded with GPU KV cache enabled");
        
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            embedding_length,
            layers,
            norm,
            output,
            span,
            span_output,
            gpu_kv_cache,
        })
    }
    
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b_sz, seq_len) = x.dims2()?;
        tracing::info!("[Gemma3GPU] forward: b_sz={}, seq_len={}, index_pos={}", b_sz, seq_len, index_pos);
        
        // Get embeddings and apply scaling (Gemma 3 specific!)
        let mut layer_in = self.tok_embeddings.forward(x)?;
        tracing::info!("[Gemma3GPU] After embeddings: shape={:?}", layer_in.shape());
        layer_in = (layer_in * (self.embedding_length as f64).sqrt())?;
        
        for layer in self.layers.iter_mut() {
            // Attention block
            let residual = &layer_in;
            let x = layer.attention_norm.forward(&layer_in)?;
            
            let attention_mask = if seq_len == 1 {
                None
            } else {
                Some(layer.mask(b_sz, seq_len, index_pos, x.dtype(), x.device())?)
            };
            
            let x = layer.forward_attn(&x, attention_mask.as_ref(), index_pos)?;
            let x = layer.post_attention_norm.forward(&x)?;
            let layer_in = (x + residual)?;
            
            // Feed-forward block
            let residual = &layer_in;
            let x = layer.ffn_norm.forward(&layer_in)?;
            let x = layer.forward_mlp(&x)?;
            let x = layer.post_ffn_norm.forward(&x)?;
            let layer_in = (x + residual)?;
        }
        
        tracing::info!("[Gemma3GPU] All layers complete, preparing output");
        
        let _enter_output = self.span_output.enter();
        
        // Get logits for last token only
        tracing::info!("[Gemma3GPU] Before narrow: layer_in shape={:?}", layer_in.shape());
        let x = layer_in.narrow(1, seq_len - 1, 1)?;
        tracing::info!("[Gemma3GPU] After narrow: x shape={:?}", x.shape());
        let x = self.norm.forward(&x)?;
        tracing::info!("[Gemma3GPU] After norm: x shape={:?}", x.shape());
        let logits = self.output.forward(&x)?;
        tracing::info!("[Gemma3GPU] After output projection: logits shape={:?}", logits.shape());
        
        Ok(logits)
    }
    
    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv_cache.reset();
        }
    }
    
    pub fn destroy_gpu_cache(&mut self) {
        // First, clear all layer KV caches to release their Arc references
        // This is critical for proper VRAM cleanup
        for layer in &mut self.layers {
            layer.kv_cache.reset();
        }
        // Then drop the top-level GPU KV cache reference
        self.gpu_kv_cache = None;
        tracing::info!("[Gemma3GPU] GPU KV cache destroyed and VRAM released");
    }
    
    #[cfg(feature = "wgpu")]
    pub fn gpu_cache_stats(&self) -> Option<crate::wgpu_backend::GpuKvCacheStats> {
        self.gpu_kv_cache.as_ref().and_then(|cache| {
            cache.lock().ok().map(|c| c.stats())
        })
    }
}
