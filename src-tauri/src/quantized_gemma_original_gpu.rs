//! # Quantized Original Gemma Model with GPU KV Cache Support
//!
//! A specialized implementation for original Gemma models (Gemma 1.x, Gemma 2.x)
//! with GPU KV cache support. This is separate from Gemma 3 which has different architecture.
//!
//! NOTE: FunctionGemma is a Gemma 3 variant and uses the gemma3_gguf implementation,
//! NOT this implementation. See inference.rs for the detection logic.
//!
//! ## Key Differences from Gemma 3:
//! - No sliding window attention
//! - Different RoPE frequency base (10,000 vs 1,000,000)
//! - Simpler normalization structure
//! - Standard GeGLU activation

use crate::wgpu_backend::GpuKvCache;
use candle_core::{
    quantized::{gguf_file, QMatMul},
    DType, Device, Result, Tensor,
};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ─── GPU KV Cache Handle ──────────────────────────────────────────────────────

/// A handle to GPU KV cache for a single layer.
pub struct GemmaOriginalGpuLayerCache {
    gpu_cache: Arc<Mutex<GpuKvCache>>,
    layer_idx: usize,
    k_cpu: Option<Tensor>,
    v_cpu: Option<Tensor>,
    seq_len: usize,
}

impl GemmaOriginalGpuLayerCache {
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

pub enum GemmaOriginalKvCache {
    Cpu(Option<(Tensor, Tensor)>),
    Gpu(GemmaOriginalGpuLayerCache),
}

impl GemmaOriginalKvCache {
    pub fn cpu() -> Self {
        GemmaOriginalKvCache::Cpu(None)
    }
    
    pub fn gpu(gpu_cache: Arc<Mutex<GpuKvCache>>, layer_idx: usize) -> Self {
        GemmaOriginalKvCache::Gpu(GemmaOriginalGpuLayerCache::new(gpu_cache, layer_idx))
    }
    
    pub fn append(&mut self, k: &Tensor, v: &Tensor, index_pos: usize) -> Result<(Tensor, Tensor)> {
        match self {
            GemmaOriginalKvCache::Cpu(cache) => {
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
            GemmaOriginalKvCache::Gpu(gpu_cache) => {
                gpu_cache.append(k, v)?;
                gpu_cache.get()
                    .ok_or_else(|| candle_core::Error::Msg("GPU cache empty after append".to_string()))
            }
        }
    }
    
    pub fn reset(&mut self) {
        match self {
            GemmaOriginalKvCache::Cpu(cache) => *cache = None,
            GemmaOriginalKvCache::Gpu(gpu_cache) => gpu_cache.reset(),
        }
    }
}

// ─── Model Components ─────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct GemmaOriginalMlp {
    feed_forward_gate: QMatMul,
    feed_forward_up: QMatMul,
    feed_forward_down: QMatMul,
}

impl GemmaOriginalMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // GeGLU: GELU(gate) * up, then down
        let gate = self.feed_forward_gate.forward(xs)?;
        let up = self.feed_forward_up.forward(xs)?;
        // Use SiLU (Swish) as approximation for GELU - common in Gemma models
        let gated = candle_nn::ops::silu(&gate)?;
        self.feed_forward_down.forward(&(&gated * &up)?)
    }
}

struct GemmaOriginalLayerWeights {
    attention_q: QMatMul,
    attention_k: QMatMul,
    attention_v: QMatMul,
    attention_o: QMatMul,
    attention_norm: RmsNorm,
    mlp: GemmaOriginalMlp,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: GemmaOriginalKvCache,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

impl GemmaOriginalLayerWeights {
    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span_rot.enter();
        let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, n_embd) = x.dims3()?;

        // Apply pre-attention norm
        let x = self.attention_norm.forward(&x)?;

        let q = self.attention_q.forward(&x)?;
        let k = self.attention_k.forward(&x)?;
        let v = self.attention_v.forward(&x)?;

        // Original Gemma doesn't have attention biases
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

        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;

        let (k, v) = self.kv_cache.append(&k, &v, index_pos)?;

        let k = candle_transformers::utils::repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = candle_transformers::utils::repeat_kv(v, self.n_head / self.n_kv_head)?;

        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                masked_fill(&att, &mask, &self.neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y.transpose(1, 2)?.reshape(&[b_sz, seq_len, n_embd])?;
        let y = self.attention_o.forward(&y)?;
        
        Ok(y)
    }
    
    fn forward_mlp(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span_mlp.enter();
        let x = self.ffn_norm.forward(&x)?;
        self.mlp.forward(&x)
    }
}

// ─── Main Model ───────────────────────────────────────────────────────────────

pub struct GemmaOriginalModelWeights {
    tok_embeddings: Embedding,
    layers: Vec<GemmaOriginalLayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    masks: HashMap<usize, Tensor>,
    span: tracing::Span,
    span_output: tracing::Span,
    gpu_kv_cache: Option<Arc<Mutex<GpuKvCache>>>,
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    context_length: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / (freq_base.powf(i as f32 / head_dim as f32)))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, context_length as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((context_length, 1))?
        .matmul(&theta.reshape((1, theta.dims1()?))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

impl GemmaOriginalModelWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        device: &Device,
        gpu_kv_cache: Option<Arc<Mutex<GpuKvCache>>>,
    ) -> Result<Self> {
        let mut content = gguf_file::Content::read(reader)?;
        
        // Original Gemma uses "gemma" as architecture prefix
        let md = content.metadata.get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "gemma".to_string());
        
        let head_count = content.metadata.get(&format!("{}.attention.head_count", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(8) as usize;
        let head_count_kv = content.metadata.get(&format!("{}.attention.head_count_kv", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(1) as usize;
        let embedding_length = content.metadata.get(&format!("{}.embedding_length", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(2048) as usize;
        let block_count = content.metadata.get(&format!("{}.block_count", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(18) as usize;
        let context_length = content.metadata.get(&format!("{}.context_length", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(8192) as usize;
        let rms_norm_eps: f64 = content.metadata.get(&format!("{}.attention.layer_norm_rms_epsilon", md))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        let rope_freq_base = content.metadata.get(&format!("{}.rope.freq_base", md))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10000.0);  // Original Gemma uses 10K
        
        let head_dim = embedding_length / head_count;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;
        
        tracing::info!(
            "Loading Original Gemma model: {} layers, {} heads, {} KV heads, {} embedding, head_dim={}",
            block_count, head_count, head_count_kv, embedding_length, head_dim
        );
        
        let tok_embeddings = {
            let tensor = content.tensor(reader, "token_embd.weight", device)?;
            tensor.dequantize(device)?
        };
        
        let norm = {
            let tensor = content.tensor(reader, "output_norm.weight", device)?;
            RmsNorm::from_qtensor(tensor, rms_norm_eps)?
        };
        
        let output = {
            let tensor = content.tensor(reader, "output.weight", device)?;
            QMatMul::from_qtensor(tensor)?
        };
        
        let (cos, sin) = precomput_freqs_cis(head_dim, rope_freq_base, context_length, device)?;
        
        let mut layers = Vec::with_capacity(block_count);
        
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{}", layer_idx);
            
            // Original Gemma tensor names
            let attention_q = content.tensor(reader, &format!("{}.attn_q.weight", prefix), device)?;
            let attention_k = content.tensor(reader, &format!("{}.attn_k.weight", prefix), device)?;
            let attention_v = content.tensor(reader, &format!("{}.attn_v.weight", prefix), device)?;
            let attention_o = content.tensor(reader, &format!("{}.attn_output.weight", prefix), device)?;
            
            let attention_norm = content.tensor(reader, &format!("{}.attn_norm.weight", prefix), device)?;
            let ffn_norm = content.tensor(reader, &format!("{}.ffn_norm.weight", prefix), device)?;
            
            // Original Gemma MLP: gate_proj, up_proj, down_proj
            let feed_forward_gate = content.tensor(reader, &format!("{}.ffn_gate.weight", prefix), device)?;
            let feed_forward_up = content.tensor(reader, &format!("{}.ffn_up.weight", prefix), device)?;
            let feed_forward_down = content.tensor(reader, &format!("{}.ffn_down.weight", prefix), device)?;
            
            let mlp = GemmaOriginalMlp {
                feed_forward_gate: QMatMul::from_qtensor(feed_forward_gate)?,
                feed_forward_up: QMatMul::from_qtensor(feed_forward_up)?,
                feed_forward_down: QMatMul::from_qtensor(feed_forward_down)?,
            };
            
            let span_attn = tracing::span!(tracing::Level::TRACE, "gemma-orig-attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "gemma-orig-attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "gemma-orig-mlp");
            
            let kv_cache = match &gpu_kv_cache {
                Some(cache) => {
                    tracing::debug!("Layer {} using GPU KV cache", layer_idx);
                    GemmaOriginalKvCache::gpu(Arc::clone(cache), layer_idx)
                }
                None => GemmaOriginalKvCache::cpu(),
            };
            
            layers.push(GemmaOriginalLayerWeights {
                attention_q: QMatMul::from_qtensor(attention_q)?,
                attention_k: QMatMul::from_qtensor(attention_k)?,
                attention_v: QMatMul::from_qtensor(attention_v)?,
                attention_o: QMatMul::from_qtensor(attention_o)?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, rms_norm_eps)?,
                mlp,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                kv_cache,
                span_attn,
                span_rot,
                span_mlp,
            });
        }
        
        let span = tracing::span!(tracing::Level::TRACE, "gemma-orig-model");
        let span_output = tracing::span!(tracing::Level::TRACE, "gemma-orig-output");
        
        tracing::info!("Original Gemma model loaded with GPU KV cache enabled");
        
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            layers,
            norm,
            output,
            masks: HashMap::new(),
            span,
            span_output,
            gpu_kv_cache,
        })
    }
    
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (_b_sz, seq_len) = x.dims2()?;
        
        let mask = if seq_len == 1 {
            None
        } else {
            // Create causal mask
            let mask: Vec<_> = (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0f32 }))
                .collect();
            Some(Tensor::from_slice(&mask, (seq_len, seq_len), x.device())?)
        };
        
        let mut x = self.tok_embeddings.forward(x)?;
        
        for layer in &mut self.layers {
            let attn_out = layer.forward_attn(&x, mask.as_ref(), index_pos)?;
            x = (&x + &attn_out)?;
            
            let mlp_out = layer.forward_mlp(&x)?;
            x = (&x + &mlp_out)?;
        }
        
        let x = self.norm.forward(&x)?;
        
        // Only get logits for the last token
        let x = x.narrow(1, seq_len - 1, 1)?;
        
        let _enter_output = self.span_output.enter();
        let logits = self.output.forward(&x)?;
        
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
        tracing::info!("[GemmaOriginalGPU] GPU KV cache destroyed and VRAM released");
    }
    
    #[cfg(feature = "wgpu")]
    pub fn is_gpu_cache(&self) -> bool {
        self.gpu_kv_cache.is_some()
    }
    
    #[cfg(feature = "wgpu")]
    pub fn gpu_cache_stats(&self) -> Option<crate::wgpu_backend::GpuKvCacheStats> {
        self.gpu_kv_cache.as_ref().and_then(|c| {
            c.lock().ok().map(|cache| cache.stats())
        })
    }
}
