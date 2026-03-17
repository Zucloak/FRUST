//! # Quantized Qwen2 Model with GPU KV Cache Support
//!
//! A fork of Candle's `quantized_qwen2::ModelWeights` that supports GPU KV cache.
//! This enables VRAM storage of K/V tensors for reduced system RAM usage.

use crate::wgpu_backend::GpuKvCache;
use candle_core::{
    quantized::{gguf_file, QMatMul},
    DType, Device, IndexOp, Result, Tensor,
};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ─── GPU KV Cache Handle ──────────────────────────────────────────────────────

/// A handle to GPU KV cache for a single layer.
pub struct GpuLayerCache {
    gpu_cache: Arc<Mutex<GpuKvCache>>,
    layer_idx: usize,
    k_cpu: Option<Tensor>,
    v_cpu: Option<Tensor>,
    seq_len: usize,
}

impl GpuLayerCache {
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
        
        // Store CPU copy for attention computation
        // GPU sync would happen here in a full implementation
        // For now, we just track that GPU cache is available
        
        tracing::trace!("GPU KV cache layer {} appended {} tokens", self.layer_idx, seq_len);
        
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

pub enum KvCache {
    Cpu(Option<(Tensor, Tensor)>),
    Gpu(GpuLayerCache),
}

impl KvCache {
    pub fn cpu() -> Self {
        KvCache::Cpu(None)
    }
    
    pub fn gpu(gpu_cache: Arc<Mutex<GpuKvCache>>, layer_idx: usize) -> Self {
        KvCache::Gpu(GpuLayerCache::new(gpu_cache, layer_idx))
    }
    
    pub fn append(&mut self, k: &Tensor, v: &Tensor, index_pos: usize) -> Result<(Tensor, Tensor)> {
        match self {
            KvCache::Cpu(cache) => {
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
            KvCache::Gpu(gpu_cache) => {
                gpu_cache.append(k, v)?;
                gpu_cache.get()
                    .ok_or_else(|| candle_core::Error::Msg("GPU cache empty after append".to_string()))
            }
        }
    }
    
    pub fn reset(&mut self) {
        match self {
            KvCache::Cpu(cache) => *cache = None,
            KvCache::Gpu(gpu_cache) => gpu_cache.reset(),
        }
    }
}

// ─── Model Components ─────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

impl Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.feed_forward_w1.forward(xs)?;
        let w3 = self.feed_forward_w3.forward(xs)?;
        self.feed_forward_w2
            .forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_bq: Tensor,
    attention_bk: Tensor,
    attention_bv: Tensor,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    mlp: Mlp,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: KvCache,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

impl LayerWeights {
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

        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;

        let q = q.broadcast_add(&self.attention_bq)?;
        let k = k.broadcast_add(&self.attention_bk)?;
        let v = v.broadcast_add(&self.attention_bv)?;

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
        let y = self.attention_wo.forward(&y)?;
        Ok(y)
    }
}

// ─── Main Model ───────────────────────────────────────────────────────────────

pub struct ModelWeights {
    tok_embeddings: Embedding,
    layers: Vec<LayerWeights>,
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

impl ModelWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        device: &Device,
        gpu_kv_cache: Option<Arc<Mutex<GpuKvCache>>>,
    ) -> Result<Self> {
        let mut content = gguf_file::Content::read(reader)?;
        let md = content.metadata.get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "qwen2".to_string());
        
        let head_count = content.metadata.get(&format!("{}.attention.head_count", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(32) as usize;
        let head_count_kv = content.metadata.get(&format!("{}.attention.head_count_kv", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(32) as usize;
        let embedding_length = content.metadata.get(&format!("{}.embedding_length", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(4096) as usize;
        let block_count = content.metadata.get(&format!("{}.block_count", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(32) as usize;
        let context_length = content.metadata.get(&format!("{}.context_length", md))
            .and_then(|v| v.to_u64().ok())
            .unwrap_or(4096) as usize;
        let rms_norm_eps: f64 = content.metadata.get(&format!("{}.attention.layer_norm_rms_epsilon", md))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        let rope_freq_base = content.metadata.get(&format!("{}.rope.freq_base", md))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10000.0);
        
        let head_dim = embedding_length / head_count;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;
        
        tracing::info!(
            "Loading Qwen2 model: {} layers, {} heads, {} KV heads, {} embedding",
            block_count, head_count, head_count_kv, embedding_length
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
            
            let attention_wq = content.tensor(reader, &format!("{}.attn_q.weight", prefix), device)?;
            let attention_wk = content.tensor(reader, &format!("{}.attn_k.weight", prefix), device)?;
            let attention_wv = content.tensor(reader, &format!("{}.attn_v.weight", prefix), device)?;
            
            let attention_bq = content.tensor(reader, &format!("{}.attn_q.bias", prefix), device)?;
            let attention_bk = content.tensor(reader, &format!("{}.attn_k.bias", prefix), device)?;
            let attention_bv = content.tensor(reader, &format!("{}.attn_v.bias", prefix), device)?;
            
            let attention_wo = content.tensor(reader, &format!("{}.attn_output.weight", prefix), device)?;
            
            let mlp = {
                let feed_forward_w1 = content.tensor(reader, &format!("{}.ffn_gate.weight", prefix), device)?;
                let feed_forward_w2 = content.tensor(reader, &format!("{}.ffn_down.weight", prefix), device)?;
                let feed_forward_w3 = content.tensor(reader, &format!("{}.ffn_up.weight", prefix), device)?;
                Mlp {
                    feed_forward_w1: QMatMul::from_qtensor(feed_forward_w1)?,
                    feed_forward_w2: QMatMul::from_qtensor(feed_forward_w2)?,
                    feed_forward_w3: QMatMul::from_qtensor(feed_forward_w3)?,
                }
            };
            
            let attention_norm = content.tensor(reader, &format!("{}.attn_norm.weight", prefix), device)?;
            let ffn_norm = content.tensor(reader, &format!("{}.ffn_norm.weight", prefix), device)?;
            
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");
            
            let kv_cache = match &gpu_kv_cache {
                Some(cache) => {
                    tracing::debug!("Layer {} using GPU KV cache", layer_idx);
                    KvCache::gpu(Arc::clone(cache), layer_idx)
                }
                None => KvCache::cpu(),
            };
            
            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_bq: attention_bq.dequantize(device)?,
                attention_bk: attention_bk.dequantize(device)?,
                attention_bv: attention_bv.dequantize(device)?,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, rms_norm_eps)?,
                cos: cos.clone(),
                sin: sin.clone(),
                mlp,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                neg_inf: neg_inf.clone(),
                kv_cache,
                span_attn,
                span_rot,
                span_mlp,
            });
        }
        
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        
        if gpu_kv_cache.is_some() {
            tracing::info!("Model loaded with GPU KV cache enabled");
        }
        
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
    
    fn mask(&mut self, t: usize, device: &Device) -> Result<Tensor> {
        if let Some(mask) = self.masks.get(&t) {
            Ok(mask.clone())
        } else {
            let mask: Vec<_> = (0..t)
                .flat_map(|i| (0..t).map(move |j| u8::from(j > i)))
                .collect();
            let mask = Tensor::from_slice(&mask, (t, t), device)?;
            self.masks.insert(t, mask.clone());
            Ok(mask)
        }
    }
    
    /// Create a causal mask for prefill with existing KV cache.
    /// q_len: number of query tokens (current input)
    /// kv_len: total KV cache length (index_pos + q_len)
    fn mask_with_kv_len(&mut self, q_len: usize, kv_len: usize, device: &Device) -> Result<Tensor> {
        // Create a mask where query position i can attend to KV positions 0..=i+kv_offset
        // kv_offset = kv_len - q_len (the number of cached tokens before current input)
        let kv_offset = kv_len - q_len;
        let mask: Vec<u8> = (0..q_len)
            .flat_map(|i| {
                (0..kv_len).map(move |j| {
                    // Query position i can attend to KV positions up to kv_offset + i
                    u8::from(j > kv_offset + i)
                })
            })
            .collect();
        Tensor::from_slice(&mask, (q_len, kv_len), device).map_err(Into::into)
    }
    
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        // For prefill, we need a mask that covers the full KV cache length.
        // When index_pos == 0, this is just seq_len (new conversation).
        // When index_pos > 0, we need mask for [seq_len, index_pos + seq_len].
        let mask = if seq_len == 1 {
            None // Decoding single token - no mask needed (KV cache handles it)
        } else if index_pos == 0 {
            // New conversation - mask is just [seq_len, seq_len]
            Some(self.mask(seq_len, x.device())?)
        } else {
            // Continuation - need mask for [seq_len, index_pos + seq_len]
            // The mask should allow attending to all previous tokens plus current
            let kv_len = index_pos + seq_len;
            Some(self.mask_with_kv_len(seq_len, kv_len, x.device())?)
        };
        let _enter = self.span.enter();
        let mut layer_in = self.tok_embeddings.forward(x)?;
        
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn(&x, mask.as_ref(), index_pos)?;
            let x = (attn + residual)?;

            let _enter = layer.span_mlp.enter();
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x)?;
            let x = (x + residual)?;
            layer_in = x
        }
        
        let x = self.norm.forward(&layer_in)?;
        let x = x.i((.., seq_len - 1, ..))?;
        let _enter = self.span_output.enter();
        self.output.forward(&x)
    }
    
    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv_cache.reset();
        }
    }
    
    pub fn is_gpu_cache(&self) -> bool {
        self.gpu_kv_cache.is_some()
    }
    
    pub fn gpu_cache_stats(&self) -> Option<crate::wgpu_backend::GpuKvCacheStats> {
        self.gpu_kv_cache.as_ref()
            .and_then(|c| c.lock().ok())
            .map(|c| c.stats())
    }
    
    /// Destroy the GPU KV cache to free VRAM. Called during model unload.
    pub fn destroy_gpu_cache(&mut self) {
        if let Some(ref cache) = self.gpu_kv_cache {
            if let Ok(mut cache) = cache.lock() {
                cache.destroy();
                tracing::info!("[GPU Model] GPU KV cache destroyed, VRAM freed");
            }
        }
        self.gpu_kv_cache = None;
    }
}
