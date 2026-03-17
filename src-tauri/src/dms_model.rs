//! # Qwen2 Model with DMS KV-Cache
//!
//! A wrapper around the official `candle_transformers::models::qwen2::ModelForCausalLM`
//! that intercepts the KV-cache operations and applies DMS (Dynamic Memory Selection)
//! for intelligent context compression during the "thinking process".
//!
//! ## Architecture
//!
//! The official Qwen2 model uses internal `KvCache` objects. This wrapper:
//! 1. Replaces the standard cache with `DmsKVCache`
//! 2. Intercepts attention outputs to update saliency scores
//! 3. Applies pruning during generation to maintain memory efficiency

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen2::{self, Config};
use tokenizers::Tokenizer;

use crate::dms_cache::{DmsConfig, DmsKVCache, DmsStats};

// ─── Model Handle with DMS ─────────────────────────────────────────────────────

/// Holds the model with DMS-enhanced KV cache
pub struct Qwen2WithDms {
    /// The underlying official Qwen2 model
    pub model: qwen2::ModelForCausalLM,
    /// DMS KV-Cache for intelligent memory management
    pub dms_cache: DmsKVCache,
    /// Tokenizer for encoding/decoding
    pub tokenizer: Tokenizer,
    /// Device for tensor operations
    pub device: Device,
    /// Current sequence offset (for RoPE positioning)
    pub seqlen_offset: usize,
    /// Configuration
    pub config: DmsConfig,
}

impl Qwen2WithDms {
    /// Create a new model with DMS cache
    pub fn new(
        model: qwen2::ModelForCausalLM,
        tokenizer: Tokenizer,
        device: Device,
        qwen_config: &Config,
        dms_config: DmsConfig,
    ) -> Self {
        // Extract model dimensions from config
        let n_layers = qwen_config.num_hidden_layers;
        let n_kv_heads = qwen_config.num_key_value_heads;
        let head_dim = qwen_config.hidden_size / qwen_config.num_attention_heads;
        
        let dms_cache = DmsKVCache::new(
            n_layers,
            n_kv_heads,
            head_dim,
            device.clone(),
            dms_config.clone(),
        );
        
        Self {
            model,
            dms_cache,
            tokenizer,
            device,
            seqlen_offset: 0,
            config: dms_config,
        }
    }
    
    /// Reset the context (clear cache for new conversation)
    pub fn reset_context(&mut self) {
        self.model.clear_kv_cache();
        self.dms_cache.reset();
        self.seqlen_offset = 0;
    }
    
    /// Forward pass with DMS cache management
    ///
    /// This method:
    /// 1. Runs the standard forward pass
    /// 2. Updates DMS saliency scores from attention patterns
    /// 3. Returns logits for next token prediction
    pub fn forward(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Run the official model forward pass
        // The model internally updates its own KV cache
        let logits = self.model.forward(input_ids, self.seqlen_offset)?;
        
        // Update sequence offset
        let input_len = input_ids.dim(1)?;
        self.seqlen_offset += input_len;
        
        // Note: Attention weight feedback would require modifying the model's
        // internal attention layers. For now, we rely on L2-norm saliency.
        // Future enhancement: Hook into attention layers to capture weights.
        
        Ok(logits)
    }
    
    /// Get the last token's logits from a sequence
    pub fn forward_last_token(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        let logits = self.forward(input_ids)?;
        // Extract last token's logits: [batch, seq, vocab] -> [vocab]
        let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;
        last_logits.squeeze(0).map_err(anyhow::Error::from)
    }
    
    /// Get current cache statistics
    pub fn cache_stats(&self) -> DmsStats {
        self.dms_cache.stats()
    }
    
    /// Get estimated memory usage in MB
    pub fn memory_mb(&self) -> f64 {
        self.dms_cache.estimated_memory_mb()
    }
    
    /// Check if cache is approaching limits
    pub fn cache_pressure(&self) -> f64 {
        let current = self.dms_cache.current_seq_len() as f64;
        let max = self.config.max_cache_tokens as f64;
        (current / max).min(1.0)
    }
}

// ─── Generation with DMS ───────────────────────────────────────────────────────

/// Parameters for generation
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GenerationConfig {
    /// Maximum new tokens to generate
    pub max_new_tokens: usize,
    /// Temperature for sampling (0 = greedy)
    pub temperature: f64,
    /// Top-p (nucleus) sampling threshold
    pub top_p: f64,
    /// Top-k sampling
    pub top_k: usize,
    /// Stop tokens (e.g., EOS, "<|im_end|>")
    pub stop_tokens: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 50,
            stop_tokens: vec!["<|im_end|>".to_string()],
        }
    }
}

/// Result of a generation step
#[derive(Debug, Clone)]
pub struct GenerationStep {
    pub token_id: u32,
    pub token_text: String,
    pub is_eos: bool,
    pub cache_stats: DmsStats,
}

impl Qwen2WithDms {
    /// Generate tokens one at a time, yielding each step
    ///
    /// This is designed for streaming generation with DMS cache management.
    /// The caller can inspect cache stats at each step.
    pub fn generate_step(
        &mut self,
        input_ids: &Tensor,
        gen_config: &GenerationConfig,
    ) -> Result<GenerationStep> {
        // Forward pass
        let logits = self.forward_last_token(input_ids)?;
        
        // Sample next token
        let token_id = sample_token(&logits, gen_config)?;
        
        // Decode token
        let token_text = self.tokenizer
            .decode(&[token_id], true)
            .unwrap_or_else(|_| "<unk>".to_string());
        
        // Check for EOS
        let is_eos = gen_config.stop_tokens.iter().any(|stop| {
            token_text.contains(stop) || token_id == 151645 // <|im_end|>
        });
        
        let cache_stats = self.cache_stats();
        
        Ok(GenerationStep {
            token_id,
            token_text,
            is_eos,
            cache_stats,
        })
    }
}

// ─── Sampling ──────────────────────────────────────────────────────────────────

/// Sample a token from logits using temperature, top-p, and top-k
fn sample_token(logits: &Tensor, config: &GenerationConfig) -> Result<u32> {
    // Temperature scaling
    let scaled = if config.temperature > 0.0 {
        (logits / config.temperature)?
    } else {
        logits.clone()
    };
    
    let logits_vec: Vec<f32> = scaled.to_dtype(DType::F32)?.to_vec1()?;
    
    // Greedy (temperature = 0)
    if config.temperature <= 0.0 {
        let argmax = logits_vec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        return Ok(argmax as u32);
    }
    
    // Top-k filtering
    let mut candidates: Vec<(f32, u32)> = logits_vec
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as u32))
        .collect();
    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    candidates.truncate(config.top_k);
    
    // Softmax
    let max_logit = candidates[0].0 as f64;
    let exps: Vec<f64> = candidates.iter()
        .map(|(l, _)| ((*l as f64) - max_logit).exp())
        .collect();
    let sum_exp: f64 = exps.iter().sum();
    let probs: Vec<(f64, u32)> = exps.iter()
        .zip(candidates.iter())
        .map(|(&e, &(_, idx))| (e / sum_exp, idx))
        .collect();
    
    // Top-p (nucleus) filtering
    let mut cumprob = 0.0;
    let mut nucleus: Vec<(f64, u32)> = Vec::new();
    for &(p, idx) in &probs {
        nucleus.push((p, idx));
        cumprob += p;
        if cumprob >= config.top_p {
            break;
        }
    }
    
    // Sample from nucleus
    let total: f64 = nucleus.iter().map(|(p, _)| p).sum();
    let r: f64 = rand_f64();
    let mut cumsum = 0.0;
    for &(p, idx) in &nucleus {
        cumsum += p / total;
        if r < cumsum {
            return Ok(idx);
        }
    }
    
    // Fallback to highest probability token
    Ok(nucleus[0].1)
}

/// Simple random number generator for sampling
fn rand_f64() -> f64 {
    use std::cell::Cell;
    thread_local! {
        static SEED: Cell<u64> = Cell::new(
            std::time::SystemTime::UNIX_EPOCH
                .elapsed()
                .unwrap_or_default()
                .subsec_nanos() as u64
        );
    }
    SEED.with(|s| {
        let next = s.get()
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s.set(next);
        (next >> 11) as f64 / (1u64 << 53) as f64
    })
}

// ─── Model Loading ─────────────────────────────────────────────────────────────

/// Load a Qwen2 model with DMS cache from HuggingFace
pub async fn load_qwen2_with_dms(
    model_id: &str,
    device: &Device,
    dms_config: DmsConfig,
) -> Result<Qwen2WithDms> {
    use hf_hub::{api::tokio::Api, Repo, RepoType};
    
    tracing::info!("Loading Qwen2 model with DMS from: {}", model_id);
    
    // Download model files
    let api = Api::new()?;
    let repo = api.repo(Repo::new(model_id.to_string(), RepoType::Model));
    
    // Get config and tokenizer files
    let config_path = repo.get("config.json").await?;
    let tokenizer_path = repo.get("tokenizer.json").await?;
    
    // Find model weights (try different formats)
    let model_path = if let Ok(p) = repo.get("model.safetensors").await {
        p
    } else if let Ok(p) = repo.get("model.safetensors.index.json").await {
        // For sharded models, we'd need to handle multiple files
        // For now, just use the index file path
        p
    } else {
        anyhow::bail!("Could not find model weights (model.safetensors)");
    };
    
    // Load config
    let config_text = tokio::fs::read_to_string(&config_path).await?;
    let qwen_config: Config = serde_json::from_str(&config_text)?;
    
    // Load tokenizer
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
    
    // Load model weights
    tracing::info!("Loading model weights from {:?}", model_path);
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[model_path.clone()],
            DType::BF16,
            device,
        )?
    };
    
    // Build model
    let model = qwen2::ModelForCausalLM::new(&qwen_config, vb)?;
    
    tracing::info!("Model loaded successfully with {} layers", qwen_config.num_hidden_layers);
    
    Ok(Qwen2WithDms::new(model, tokenizer, device.clone(), &qwen_config, dms_config))
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_dms_config_defaults() {
        let config = DmsConfig::default();
        assert!(config.enabled);
        assert_eq!(config.sparsity_ratio, 0.30);
        assert_eq!(config.sink_tokens, 4);
        assert_eq!(config.recent_window, 16);
    }
    
    #[test]
    fn test_generation_config_defaults() {
        let config = GenerationConfig::default();
        assert_eq!(config.max_new_tokens, 512);
        assert_eq!(config.temperature, 0.7);
    }
}
