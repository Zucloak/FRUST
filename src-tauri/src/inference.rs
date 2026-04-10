//! # Inference Engine
//!
//! Orchestrates model loading, the autoregressive generation loop, KV-cache
//! lifecycle, and token streaming back to the Tauri command layer.
//!
//! ## Design Decisions
//!
//! - **Thread isolation**: The heavy Candle operations run in a Tokio
//!   `spawn_blocking` call so they never block the async runtime.
//! - **Streaming via mpsc**: Each decoded token is sent through an
//!   `std::sync::mpsc::Sender<StreamEvent>`. The Tauri command receiver
//!   converts these into Tauri events pushed to the frontend.
//! - **Zero-Idle Policy**: `ModelHandle` is held inside an `Option` in
//!   `ModelState`. Calling `unload()` drops the `Option`, freeing all
//!   Candle tensors from RAM/VRAM immediately.
//! - **Cancellation**: A `std::sync::atomic::AtomicBool` flag (`cancel_flag`)
//!   is checked every token. Setting it to `true` aborts generation.

use std::io::Seek;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor, DType};
use candle_core::quantized::gguf_file;
use tokenizers::Tokenizer;

use crate::model::{sample_next_token_with_repetition, SamplingParams};

use candle_transformers::models::quantized_qwen2 as qwen2_gguf;
use candle_transformers::models::quantized_qwen3 as qwen3_gguf;
use candle_transformers::models::quantized_gemma3 as gemma3_gguf;
use crate::qwen35_gguf;
use crate::kv_cache::SparsityConfig;
use crate::dms_cache::{DmsConfig, DmsKVCache, DmsStats};
// Tokenizer builders are used via fully qualified paths in the tokenizer building section

#[cfg(feature = "wgpu")]
use crate::quantized_model_gpu;
#[cfg(feature = "wgpu")]
use crate::quantized_gemma_gpu;
#[cfg(feature = "wgpu")]
use crate::quantized_gemma_original_gpu;

// WebGPU backend imports (conditionally compiled)
#[cfg(feature = "wgpu")]
use crate::wgpu_backend::{WebGpuEngine, GpuKvCache, GpuKvCacheConfig};

// ─── Device Selection ─────────────────────────────────────────────────────────

/// Select the best available compute device at runtime.
///
/// Priority order (matches compile-time feature flags):
///   WebGPU (any GPU) > CUDA (NVIDIA) > Metal (Apple) > CPU
///
/// WebGPU is preferred because it works on any GPU (NVIDIA, AMD, Intel, Apple)
/// without requiring CUDA Toolkit installation.
///
/// For GT 1030 (Pascal, compute_61) with CUDA, ensure CUDA Toolkit 12.x is installed
/// and set CUDA_COMPUTE_CAP=61 in environment.
pub fn select_device() -> Result<Device> {
    // WebGPU has highest priority - works on any GPU without CUDA Toolkit
    #[cfg(feature = "wgpu")]
    {
        tracing::info!("WebGPU feature enabled — attempting wgpu device");
        // Note: Candle doesn't have native wgpu support yet, but we've created
        // a custom wgpu_backend module. For now, we fall through to CUDA/Metal/CPU.
        // In the future, this would use: Device::new_wgpu(0)
        tracing::info!("WebGPU backend available via custom wgpu_backend module");
    }

    #[cfg(feature = "cuda")]
    {
        tracing::info!("CUDA feature enabled — attempting GPU device");
        match Device::new_cuda(0) {
            Ok(dev) => {
                tracing::info!("Using CUDA device 0");
                return Ok(dev);
            }
            Err(e) => tracing::warn!("CUDA unavailable: {e}; falling back"),
        }
    }

    #[cfg(feature = "metal")]
    {
        tracing::info!("Metal feature enabled — attempting Metal device");
        match Device::new_metal(0) {
            Ok(dev) => {
                tracing::info!("Using Metal device 0");
                return Ok(dev);
            }
            Err(e) => tracing::warn!("Metal unavailable: {e}; falling back"),
        }
    }

    tracing::info!("Using CPU device - no GPU acceleration available");
    Ok(Device::Cpu)
}

// ─── Stream Events ────────────────────────────────────────────────────────────

/// Events emitted by the inference loop to the Tauri command layer.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// A single decoded token string (shown to user).
    Token { text: String },
    /// A thinking/reasoning token (hidden from user, for reasoning models).
    /// This is emitted when the model is in a "thinking" phase, typically
    /// enclosed tags or similar markers.
    Thinking { text: String },
    /// Generation finished normally.
    Done {
        tokens_generated: usize,
        cache_size_tokens: usize,
        cache_ram_mb: f64,
        /// DMS statistics for the thinking process
        dms_stats: Option<DmsStats>,
    },
    /// An error occurred during generation.
    Error { message: String },
    /// Status update (agentic tools, reasoning steps)
    Status { text: String },
    /// New 5W1H context to cache locally in IndexedDB for warm-start
    AgenticContextUpdate { query: String, context: String },
    /// The LLM requested a tool call (shown in UI)
    ToolCall { tool_name: String, arguments: String },
    /// A tool call completed (show result in UI)
    ToolResult { tool_name: String, success: bool, result: String },
}

// ─── ModelHandle ─────────────────────────────────────────────────────────────

/// Enum holding various quantized model weights.
/// This allows the same codebase to load multiple model families.
pub enum QwenModel {
    Qwen25(qwen2_gguf::ModelWeights),
    Qwen3(qwen3_gguf::ModelWeights),
    Qwen35(qwen35_gguf::ModelWeights),
    Gemma3(gemma3_gguf::ModelWeights),
    #[cfg(feature = "wgpu")]
    Qwen25Gpu(quantized_model_gpu::ModelWeights),
    #[cfg(feature = "wgpu")]
    Gemma3Gpu(quantized_gemma_gpu::GemmaModelWeights),
    #[cfg(feature = "wgpu")]
    GemmaOriginalGpu(quantized_gemma_original_gpu::GemmaOriginalModelWeights),
}

impl QwenModel {
    /// Forward pass delegating to the appropriate model type.
    pub fn forward(&mut self, input: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        match self {
            QwenModel::Qwen25(m) => m.forward(input, pos),
            QwenModel::Qwen3(m) => m.forward(input, pos),
            QwenModel::Qwen35(m) => m.forward(input, pos),
            QwenModel::Gemma3(m) => m.forward(input, pos),
            #[cfg(feature = "wgpu")]
            QwenModel::Qwen25Gpu(m) => m.forward(input, pos),
            #[cfg(feature = "wgpu")]
            QwenModel::Gemma3Gpu(m) => m.forward(input, pos),
            #[cfg(feature = "wgpu")]
            QwenModel::GemmaOriginalGpu(m) => m.forward(input, pos),
        }
    }
    
    /// Destroy GPU KV cache to free VRAM (only for GPU models).
    #[cfg(feature = "wgpu")]
    pub fn destroy_gpu_cache(&mut self) {
        match self {
            QwenModel::Qwen25(_) | QwenModel::Qwen3(_) | QwenModel::Qwen35(_) | QwenModel::Gemma3(_) => {},
            QwenModel::Qwen25Gpu(m) => m.destroy_gpu_cache(),
            QwenModel::Gemma3Gpu(m) => m.destroy_gpu_cache(),
            QwenModel::GemmaOriginalGpu(m) => m.destroy_gpu_cache(),
        }
    }
    
    /// Clear the KV cache.
    pub fn clear_kv_cache(&mut self) {
        match self {
            QwenModel::Qwen25(m) => { let _ = m; /* Candle handles this internally */ }
            QwenModel::Qwen3(m) => { let _ = m; /* Candle handles this internally */ }
            QwenModel::Qwen35(m) => m.clear_kv_cache(),
            QwenModel::Gemma3(m) => { let _ = m; /* Candle handles this internally */ }
            #[cfg(feature = "wgpu")]
            QwenModel::Qwen25Gpu(m) => m.clear_kv_cache(),
            #[cfg(feature = "wgpu")]
            QwenModel::Gemma3Gpu(m) => m.clear_kv_cache(),
            #[cfg(feature = "wgpu")]
            QwenModel::GemmaOriginalGpu(m) => m.clear_kv_cache(),
        }
    }
    
    /// Clear KV cache but preserve recurrent state for linear attention layers.
    /// This is used for Qwen 3.5 hybrid models where the recurrent state encodes
    /// conversation history and should be preserved between turns.
    pub fn clear_kv_cache_preserve_recurrent(&mut self) {
        match self {
            QwenModel::Qwen35(m) => m.clear_kv_cache_preserve_recurrent(),
            // For other models, fall back to regular clear
            _ => self.clear_kv_cache(),
        }
    }
    
    /// Check if this model uses hybrid attention (linear + full).
    /// Used to determine whether to preserve recurrent state.
    pub fn is_hybrid_attention(&self) -> bool {
        matches!(self, QwenModel::Qwen35(_))
    }
    
    /// Check if using GPU KV cache.
    #[cfg(feature = "wgpu")]
    pub fn is_gpu_cache(&self) -> bool {
        matches!(self, QwenModel::Qwen25Gpu(_) | QwenModel::Gemma3Gpu(_) | QwenModel::GemmaOriginalGpu(_))
    }
}

/// Holds the loaded model and tokenizer with optional DMS tracking.
/// Dropping this frees all GPU/RAM.
pub struct ModelHandle {
    pub model:     QwenModel,
    pub tokenizer: Tokenizer,
    pub device:    Device,
    /// EOS token ID for this model (critical for stopping generation)
    pub eos_token_id: u32,
    /// Additional stop token IDs (e.g., <end_of_turn> for Gemma models)
    pub stop_token_ids: Vec<u32>,
    /// Prompt template format for this model
    pub template: PromptTemplate,
    /// Optional DMS cache for tracking saliency and memory stats
    pub dms_cache: Option<DmsKVCache>,
    /// DMS configuration
    pub dms_config: DmsConfig,
    /// Optional WebGPU compute engine for GPU acceleration
    #[cfg(feature = "wgpu")]
    pub wgpu_engine: Option<Arc<WebGpuEngine>>,
    /// Optional GPU KV cache for WebGPU acceleration
    #[cfg(feature = "wgpu")]
    pub gpu_kv_cache: Option<GpuKvCache>,
    /// Raw token vocabulary for direct token string lookup (preserves space markers)
    pub token_vocab: Vec<String>,
    /// Model ID string (e.g., "functiongemma-270m-q4") for detecting model capabilities
    pub model_id: String,
}

// ─── Generation Request ───────────────────────────────────────────────────────

/// Parameters for a single generation request, sent from the Tauri command.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateRequest {
    pub prompt:          String,
    pub max_new_tokens:  usize,
    pub sampling:        SamplingParams,
    pub sparsity:        SparsityConfig,
    /// Conversation history as (role, content) pairs. Role is "user" or "assistant".
    #[serde(default)]
    pub history:         Vec<(String, String)>,
    /// Whether to clear the KV cache and start fresh (new conversation)
    #[serde(default)]
    pub reset_context:   bool,
    /// When false, skip the  reasoning phase for faster responses
    #[serde(default = "default_thinking_enabled")]
    pub thinking_enabled: bool,
    /// Agentic Search context directly injected from the frontend
    #[serde(default)]
    pub agentic_search_results: Option<Vec<crate::search::SearchResult>>,
    /// Cached 5W1H reasoning from IndexedDB to skip the router phase
    #[serde(default)]
    pub cached_5w1h: Option<String>,
    /// Whether to use custom sampling params (true) or model defaults (false)
    #[serde(default)]
    pub use_custom_sampling: bool,
    /// When true, enable OS-level tool calling (autopilot/agentic mode)
    #[serde(default)]
    pub agentic_mode: bool,
    /// Optional prefix to pre-fill the assistant's response (for small models)
    /// This is appended after the model turn marker WITHOUT an end marker
    #[serde(default)]
    pub response_prefix: Option<String>,
    /// Optional stop sequences - when any of these strings appear in the output, stop generation
    #[serde(default)]
    pub stop_sequences: Vec<String>,
}

fn default_thinking_enabled() -> bool { true }

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            prompt:         String::new(),
            max_new_tokens: 512,
            sampling:       SamplingParams::default(),
            sparsity:       SparsityConfig::default(),
            history:        Vec::new(),
            reset_context:  true,
            thinking_enabled: true,
            agentic_search_results: None,
            cached_5w1h: None,
            use_custom_sampling: false,
            agentic_mode: false,
            response_prefix: None,
            stop_sequences: Vec::new(),
        }
    }
}

// ─── InferenceEngine ─────────────────────────────────────────────────────────

/// The stateful inference engine.  One instance per loaded model.
///
/// `run_generation` must be called from a blocking (non-async) context,
/// e.g., inside `tokio::task::spawn_blocking`.
pub struct InferenceEngine {
    pub(crate) handle: ModelHandle,
    seqlen_offset: usize,
    pub model_id: String,
    /// Model-specific default sampling parameters (from model config)
    default_sampling: Option<SamplingParams>,
    /// For hybrid attention models (Qwen 3.5): tracks tokens already processed in recurrent state.
    /// This allows us to only process NEW tokens during multi-turn conversations.
    recurrent_tokens_processed: usize,
}

impl InferenceEngine {
    /// Build an engine from a loaded `ModelHandle` and a `SparsityConfig`.
    pub fn new(handle: ModelHandle, sparsity: SparsityConfig, model_id: String) -> Self {
        // Get model-specific default sampling from the model catalog
        let default_sampling = crate::models::find_model(&model_id)
            .and_then(|m| m.default_sampling);
        
        // Convert SparsityConfig to DmsConfig for the thinking process
        let dms_config = DmsConfig {
            enabled: sparsity.enabled,
            sparsity_ratio: sparsity.eviction_ratio,
            min_tokens_before_prune: 256,
            max_cache_tokens: sparsity.max_cache_tokens.unwrap_or(4096),
            sink_tokens: sparsity.sink_tokens,
            recent_window: 16,
            trash_ttl: sparsity.trash_ttl,
            merge_threshold: 2,
            attention_weight: sparsity.attention_score_weight,
            ema_decay: 0.9,
            prune_interval: sparsity.prune_interval,
        };
        
        Self {
            handle: ModelHandle {
                model: handle.model,
                tokenizer: handle.tokenizer,
                device: handle.device,
                eos_token_id: handle.eos_token_id,
                stop_token_ids: handle.stop_token_ids,
                template: handle.template,
                dms_cache: None, // Will be initialized on first generation
                dms_config,
                #[cfg(feature = "wgpu")]
                wgpu_engine: handle.wgpu_engine,
                #[cfg(feature = "wgpu")]
                gpu_kv_cache: handle.gpu_kv_cache,
                token_vocab: handle.token_vocab,
                model_id: model_id.to_string(),
            },
            seqlen_offset: 0,
            model_id,
            default_sampling,
            recurrent_tokens_processed: 0,
        }
    }

    /// Reset state between conversations (new chat session).
    pub fn reset_context(&mut self) {
        // Quantized model resets KV cache automatically when index_pos=0
        if let Some(ref mut dms) = self.handle.dms_cache {
            dms.reset();
        }
        // Reset GPU KV cache if present
        #[cfg(feature = "wgpu")]
        if let Some(ref mut gpu_cache) = self.handle.gpu_kv_cache {
            gpu_cache.reset();
        }
        self.seqlen_offset = 0;
        // Reset recurrent state tracking for hybrid attention models
        self.recurrent_tokens_processed = 0;
    }

    /// Get the current sequence length offset (number of tokens in KV cache).
    pub fn seq_len(&self) -> usize {
        self.seqlen_offset
    }

    /// Run the full generation loop.
    ///
    /// Sends `StreamEvent`s through `tx` as tokens are produced.
    /// Checks `cancel_flag` after every token; sets `Ordering::Relaxed` for perf.
    pub fn run_generation(
        &mut self,
        req:         &GenerateRequest,
        tx:          &mpsc::Sender<StreamEvent>,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<()> {
        let tokenizer = &self.handle.tokenizer;
        let device    = &self.handle.device;
        
        // Apply sampling based on use_custom_sampling flag:
        // - If use_custom_sampling is true: use the request's sampling params (user override)
        // - If use_custom_sampling is false: use model-specific defaults if available
        // - SAFE MODE: For sub-1B models (hybrid attention), apply aggressive anti-repetition params
        let is_hybrid_for_sampling = self.handle.model.is_hybrid_attention();
        
        // DIAGNOSTIC: Log the hybrid attention detection result
        tracing::info!("[DIAG] is_hybrid_attention() = {}, model_id = {}", is_hybrid_for_sampling, self.handle.model_id);
        
        let mut sampling = if req.use_custom_sampling {
            tracing::info!(
                "[SAMPLING] Using custom params: temp={}, top_p={}, top_k={}, rep_penalty={}, presence_penalty={}",
                req.sampling.temperature, req.sampling.top_p, req.sampling.top_k, req.sampling.repetition_penalty, req.sampling.presence_penalty
            );
            req.sampling.clone()
        } else if let Some(ref default) = self.default_sampling {
            tracing::info!(
                "[SAMPLING] Using model defaults: temp={}, top_p={}, top_k={}, rep_penalty={}, presence_penalty={}",
                default.temperature, default.top_p, default.top_k, default.repetition_penalty, default.presence_penalty
            );
            default.clone()
        } else {
            tracing::info!(
                "[SAMPLING] Using global defaults: temp={}, top_p={}, top_k={}, rep_penalty={}, presence_penalty={}",
                req.sampling.temperature, req.sampling.top_p, req.sampling.top_k, req.sampling.repetition_penalty, req.sampling.presence_penalty
            );
            req.sampling.clone()
        };
        
        // ── SAFE MODE SAMPLING for Sub-1B Models ───────────────────────────────────────────
        // Qwen 3.5 0.8B suffers from severe repetition loops in multi-turn.
        // Apply aggressive anti-repetition parameters to break the loop.
        if is_hybrid_for_sampling {
            // Override sampling params for sub-1B models
            sampling.temperature = 0.5;           // Lower temperature for more focused output
            sampling.top_p = 0.85;                // Slightly lower top_p
            sampling.top_k = 40;                  // Limit vocabulary choices
            sampling.repetition_penalty = 2.0;   // STRONG repetition penalty (default is 1.0)
            sampling.presence_penalty = 0.5;     // Additional penalty for repeated tokens
            
            tracing::info!(
                "[SAFE MODE SAMPLING] Sub-1B model: temp={}, top_p={}, top_k={}, rep_penalty={}, presence_penalty={}",
                sampling.temperature, sampling.top_p, sampling.top_k, sampling.repetition_penalty, sampling.presence_penalty
            );
        }
        
        // Log sparsity config for debugging
        tracing::info!("[SPARSITY] enabled={}, eviction_ratio={}, prune_interval={}",
            req.sparsity.enabled, req.sparsity.eviction_ratio, req.sparsity.prune_interval);

        // GGUF quantized model: reset KV cache before each generation.
        // The quantized attention mask is [seq_len, seq_len] and can't broadcast
        // to [batch, heads, seq_len, cached+seq_len] for incremental prefill.
        // Since the full conversation history is already embedded in the prompt,
        // no context is lost by rebuilding from scratch each turn.
        //
        // EXCEPTION: For hybrid attention models (Qwen 3.5), we preserve the
        // recurrent state for linear attention layers, as it encodes the
        // conversation history.
        if let Some(ref mut dms) = self.handle.dms_cache {
            dms.reset();
        }
        // CRITICAL: Clear the model's internal KV cache.
        // For Qwen 3.5 hybrid attention models:
        // - Full attention layers use KV cache that needs to see FULL context
        // - Linear attention layers use recurrent state that encodes conversation history
        //
        // For Qwen 3.5 multi-turn:
        // - Clear KV cache for full attention (they need full context with proper positions)
        // - Preserve recurrent state for linear attention (it encodes conversation history)
        // - Process ALL tokens (not just "new" ones) with offset=0
        //
        // This approach:
        // 1. Full attention layers get fresh KV cache with correct RoPE positions
        // 2. Linear attention layers continue from preserved recurrent state
        // 3. No shape mismatch because KV cache starts empty
        
        // DIAGNOSTIC: Log history details
        tracing::info!("[DIAG] Request history length: {}", req.history.len());
        for (i, (role, content)) in req.history.iter().enumerate() {
            tracing::info!("[DIAG] History[{}]: role={}, content_len={}, preview={:?}",
                i, role, content.len(), &content.chars().take(50).collect::<String>());
        }
        
        // ── Qwen 3.5 State Management (Fix 17: Incremental Processing) ─────────────────────
        // HYBRID ATTENTION ARCHITECTURE:
        // - Full attention layers: Use KV cache with RoPE positional encoding
        // - Linear attention layers: Use recurrent state (conversation "memory")
        //
        // KEY INSIGHT: The recurrent state encodes conversation history incrementally.
        // If we clear it and feed full history, the model sees the conversation fresh.
        // If we preserve it and feed full history, the model sees content TWICE.
        //
        // SOLUTION: Incremental processing for multi-turn:
        // 1. Preserve recurrent state (linear attention memory)
        // 2. Clear KV cache (full attention needs fresh positions)
        // 3. Feed ONLY new tokens (not full history)
        //
        // This matches how hybrid attention models are designed to work.
        //
        let is_multi_turn = req.history.len() > 0;
        let is_hybrid = self.handle.model.is_hybrid_attention();
        
        tracing::info!("[FIX23] Generation request (history_len={}, is_hybrid={}, is_multi_turn={})",
            req.history.len(), is_hybrid, is_multi_turn);
        
        // State management depends on whether this is first turn or multi-turn
        if is_hybrid {
            // FIX 23: Always clear ALL state for Qwen 3.5
            // The recurrent state from linear attention layers encodes the conversation
            // history, but when we re-prefill the entire history, we get duplicated context.
            // Solution: Clear all state and start fresh for each turn.
            tracing::info!("[FIX23] Qwen 3.5: clearing ALL state (is_multi_turn={})", is_multi_turn);
            self.handle.model.clear_kv_cache();
            self.recurrent_tokens_processed = 0;
            self.seqlen_offset = 0;
            
            // Verify the state was cleared
            tracing::info!("[FIX23] After clear_kv_cache: seqlen_offset={}", self.seqlen_offset);
        } else {
            // Non-hybrid models: always clear all state
            self.handle.model.clear_kv_cache();
            self.seqlen_offset = 0;
        }
        
        tracing::info!("[FIX23] State management complete, seqlen_offset={}", self.seqlen_offset);

        // ── Safe Mode for Sub-1B Models ─────────────────────────────────────────────────
        // Small models (< 1B parameters) suffer from attention dilution in multi-turn.
        // We limit history and apply stronger EOS suppression to prevent hallucination.
        // See: docs/SLM_MULTI_TURN_ACTION_PLAN.md for the mathematical explanation.
        //
        // Detection: Qwen 3.5 0.8B uses hybrid attention (is_hybrid=true), which is our proxy
        // for detecting small models that need safe mode. Larger models don't use hybrid attention.
        const MAX_HISTORY_TURNS_SUB_1B: usize = 2;  // Only keep last 2 turns
        let safe_mode = is_hybrid;  // Hybrid attention = Qwen 3.5 0.8B = sub-1B model
        
        // Limit history for sub-1B models to prevent attention dilution
        let limited_history: Vec<(String, String)>;
        let effective_history = if safe_mode && is_multi_turn && req.history.len() > MAX_HISTORY_TURNS_SUB_1B * 2 {
            let max_entries = MAX_HISTORY_TURNS_SUB_1B * 2;
            limited_history = req.history[req.history.len() - max_entries..].to_vec();
            tracing::info!(
                "[SAFE MODE] Sub-1B model detected (hybrid attention): limiting history from {} to {} turns",
                req.history.len() / 2,
                MAX_HISTORY_TURNS_SUB_1B
            );
            &limited_history
        } else {
            &req.history
        };

        let mut extracted_search_context = String::new();
        let eos_token_id: u32 = self.handle.eos_token_id;
        
        // Diagnostic: Log EOS token and stop tokens for debugging multi-turn issues
        {
            let eos_text = self.handle.token_vocab.get(eos_token_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("<unk:{}>" , eos_token_id));
            tracing::info!("[EOS DIAG] eos_token_id={}, eos_text=\"{}\", stop_token_ids={:?}",
                eos_token_id, eos_text, self.handle.stop_token_ids);
        }

        // ── Direct RAG Injection (No Extraction Pass) ─────────────────────────────
        // The search results now contain REAL page content (fetched by enrich_results),
        // not just tiny DDG snippets. We inject this directly as <search_context> —
        // no separate inference call needed. This makes search queries use only 1
        // inference call total (the response itself).
        let thinking_start = std::time::Instant::now();
        let has_search_results = if let Some(cached) = &req.cached_5w1h {
            // Warm-start: use cached context from IndexedDB
            tracing::info!("[RAG] Using cached context from IndexedDB");
            extracted_search_context.push_str(cached);
            let _ = tx.send(StreamEvent::Thinking { text: format!("[Cached context]\n{}", cached) });
            true
        } else if let Some(results) = &req.agentic_search_results {
            if !results.is_empty() {
                tracing::info!("[RAG] Injecting {} enriched search results directly as context", results.len());
                let _ = tx.send(StreamEvent::Status { text: "Preparing search context...".to_string() });

                // Build context directly from enriched search results
                let mut context_lines = Vec::new();
                for (i, res) in results.iter().enumerate().take(5) {
                    let snippet = if res.snippet.len() > 600 {
                        format!("{}...", &res.snippet[..597])
                    } else {
                        res.snippet.clone()
                    };
                    
                    if !snippet.is_empty() {
                        let line = format!("[{}] {} — {}", i + 1, res.title, snippet);
                        context_lines.push(line);
                    } else {
                        context_lines.push(format!("[{}] {}", i + 1, res.title));
                    }
                }

                let context = context_lines.join("\n\n");
                extracted_search_context.push_str(&context);
                
                // Stream the context to the Thinking Process UI
                let _ = tx.send(StreamEvent::Thinking { text: context.clone() });

                // Cache for future warm-starts
                let _ = tx.send(StreamEvent::AgenticContextUpdate {
                    query: req.prompt.clone(),
                    context: context,
                });

                let _ = tx.send(StreamEvent::Status { text: String::new() });
                tracing::info!("[RAG] Context injected: {} chars from {} sources", extracted_search_context.len(), results.len());
                true
            } else {
                false
            }
        } else {
            false
        };

        // Calculate and send thinking time
        if has_search_results {
            let elapsed = thinking_start.elapsed();
            let elapsed_secs = elapsed.as_secs_f64();
            let _ = tx.send(StreamEvent::Thinking {
                text: format!("\n\n Prepared in {:.1}s", elapsed_secs),
            });
            tracing::info!("[RAG] Context prepared in {:.2}s", elapsed_secs);
        }

        // ── Pass 2: Build prompt with RAG context ─────────────────────────────────────────
        // The model NEVER sees  tags. Search context is injected as structured
        // <search_context> data. The model answers directly using these facts.

        // Clean any stray think-tag-like text from the extracted context
        let clean_context = sanitize_output_text(&extracted_search_context);

        // For Gemma models (including FunctionGemma), use a simpler format without XML-like tags
        // Small models like FunctionGemma 270M get confused by <search_context> tags
        let search_context_block = if !clean_context.trim().is_empty() {
            match self.handle.template {
                PromptTemplate::Gemma => {
                    // For 270M models: just the raw facts, no instructions
                    // The model can't handle complex nested instructions
                    let max_context_chars = 300; // Very short for 270M models
                    let truncated = if clean_context.len() > max_context_chars {
                        &clean_context[..max_context_chars]
                    } else {
                        clean_context.trim()
                    };
                    // Remove any bracket-like characters that might confuse the small model
                    let cleaned = truncated
                        .replace('[', "")
                        .replace(']', "")
                        .replace('—', "-")
                        .replace("–", "-")
                        .replace("(", "")
                        .replace(")", "");
                    // Just the facts - let the model use them to answer the question
                    cleaned.trim().to_string()
                }
                PromptTemplate::ChatML => {
                    // ChatML models (Qwen, etc.) handle XML tags better
                    format!(
                        "\n\n<search_context>\n{}\n</search_context>\n\
                        Answer the user's question using the search context above. Cite sources by [number] when relevant.",
                        clean_context.trim()
                    )
                }
            }
        } else {
            String::new()
        };

        // System prompt — no  tags, ever
        // Build prompt based on model's template format
        let mut chat_prompt = String::new();
        
        match self.handle.template {
            PromptTemplate::ChatML => {
                // Check if this is a Qwen 3.5 model (hybrid attention)
                // Qwen 3.5 requires a simpler prompt format without system prompt
                let is_qwen35 = self.handle.model.is_hybrid_attention();
                
                if is_qwen35 {
                    // ── Qwen 3.5 Prompt Building (Fix 19: Truncated History) ───────────
                    // FIX 19: For hybrid attention models, we clear all state on multi-turn
                    // and rebuild with truncated history. This is simpler and more reliable.
                    //
                    // - First turn: Full prompt (system + user + assistant prefix)
                    // - Multi-turn: Truncated history (last 1-2 turns) + new message
                    
                    // System prompt (always included)
                    chat_prompt.push_str("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
                    
                    tracing::info!("[FIX19] is_multi_turn={}, effective_history.len()={}", is_multi_turn, effective_history.len());
                    for (i, (role, content)) in effective_history.iter().enumerate() {
                        tracing::info!("[FIX19] history[{}]: role={}, content_len={}", i, role, content.len());
                    }
                    
                    if is_multi_turn {
                        // ── Multi-turn: Truncated history ─────────────────────────────
                        // Feed last 1-2 turns of conversation history
                        tracing::info!("[FIX19] Qwen 3.5 multi-turn: building truncated history prompt");
                        
                        // Get last 2 turns (4 history entries: user, assistant, user, assistant)
                        let max_history_entries = 4; // 2 turns
                        let history_start = if effective_history.len() > max_history_entries {
                            effective_history.len() - max_history_entries
                        } else {
                            0
                        };
                        
                        // Add truncated history
                        for (role, content) in effective_history.iter().skip(history_start) {
                            match role.as_str() {
                                "user" => {
                                    chat_prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", content));
                                }
                                "assistant" => {
                                    let clean = strip_think_tags(content);
                                    let clean = strip_search_context_tags(&clean);
                                    let clean = clean.replace('\u{FFFD}', "");
                                    let clean = clean.replace("<|im_end|>", "").trim().to_string();
                                    // FIX 22: Restore proper ChatML format for history
                                    // Each complete message must end with <|im_end|>\n
                                    // The model was echoing history because the prompt was malformed
                                    // (missing <|im_end|> between messages)
                                    chat_prompt.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", clean));
                                }
                                _ => {}
                            }
                        }
                        
                        // Add current user message
                        chat_prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", req.prompt));
                        
                        // Assistant prefix
                        chat_prompt.push_str("<|im_start|>assistant\n");
                        
                        tracing::info!("[FIX19] Truncated history prompt built with {} history entries",
                            effective_history.len().saturating_sub(history_start));
                    } else {
                        // ── First turn: Just the current message ───────────────────────────────────────
                        tracing::info!("[FIX19] Qwen 3.5 first turn: building fresh prompt");
                        
                        // User message
                        chat_prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", req.prompt));
                        
                        // Assistant prefix
                        chat_prompt.push_str("<|im_start|>assistant\n");
                    }
                } else {
                    // Standard Qwen 2.5 / ChatML format with system prompt
                    // Extract any system instructions from history
                    let mut additional_system = String::new();
                    for (role, content) in &req.history {
                        if role == "system" {
                            additional_system.push_str("\n");
                            additional_system.push_str(content);
                        }
                    }

                    // Qwen/ChatML format
                    let system_prompt = format!(
                        "<|im_start|>system\nYou are FRUST, a helpful and friendly AI assistant. \
                        Answer directly without any preamble or labels like 'Final Answer:'. \
                        Your name is FRUST.{}{}<|im_end|>\n",
                        search_context_block,
                        additional_system
                    );
                    chat_prompt.push_str(&system_prompt);

                    // Add conversation history
                    for (role, content) in &req.history {
                        match role.as_str() {
                            "user" => {
                                chat_prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", content));
                            }
                            "assistant" => {
                                // Strip think/search_context tags from history
                                let clean = strip_think_tags(content);
                                let clean = strip_search_context_tags(&clean);
                                // Remove replacement characters (corrupted UTF-8)
                                let clean = clean.replace('\u{FFFD}', "");
                                // Strip premature <|im_end|> tokens from the content
                                let clean = clean.replace("<|im_end|>", "");
                                // Standard ChatML: include <|im_end|> after assistant response
                                chat_prompt.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", clean.trim()));
                            }
                            _ => {} // Skip unknown roles
                        }
                    }

                    // Add current user message
                    chat_prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", req.prompt));

                    // Assistant prefix — direct response
                    chat_prompt.push_str("<|im_start|>assistant\n");
                }
            }
            PromptTemplate::Gemma => {
                // Gemma 3 format: <bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
                // Gemma models DO NOT natively support a <start_of_turn>system role.
                // System instructions MUST be prepended to the first user turn.
                chat_prompt.push_str("<bos>");
                
                // Extract any system instructions from history
                let mut additional_system = String::new();
                for (role, content) in &req.history {
                    if role == "system" {
                        additional_system.push_str("\n");
                        additional_system.push_str(content);
                    }
                }

                let system_prefix = if search_context_block.is_empty() && additional_system.trim().is_empty() {
                    "You are FRUST, a helpful and friendly AI assistant. Answer directly without any preamble. Your name is FRUST.\n\n".to_string()
                } else {
                    // For 270M models: put context BEFORE the question
                    // Format: "Context: [facts]\n\nQuestion: [user query]\n\nAnswer: "
                    // This matches QA training data format
                    format!("Context: {}\n\n", search_context_block)
                };

                let mut is_first_user_turn = true;

                // Add conversation history
                for (role, content) in &req.history {
                    match role.as_str() {
                        "user" => {
                            chat_prompt.push_str("<start_of_turn>user\n");
                            if is_first_user_turn {
                                chat_prompt.push_str(&system_prefix);
                                is_first_user_turn = false;
                            }
                            chat_prompt.push_str(content);
                            chat_prompt.push_str("<end_of_turn>\n");
                        }
                        "assistant" => {
                            let clean = strip_think_tags(content);
                            let clean = strip_search_context_tags(&clean);
                            chat_prompt.push_str("<start_of_turn>model\n");
                            chat_prompt.push_str(&clean);
                            chat_prompt.push_str("<end_of_turn>\n");
                        }
                        _ => {}
                    }
                }

                // Add current user message
                chat_prompt.push_str("<start_of_turn>user\n");
                if is_first_user_turn {
                    chat_prompt.push_str(&system_prefix);
                }
                chat_prompt.push_str("Question: ");
                chat_prompt.push_str(&req.prompt);
                chat_prompt.push_str("\n\nAnswer: ");
                chat_prompt.push_str("<end_of_turn>\n");

                chat_prompt.push_str("<start_of_turn>model\n");
                
                // If response_prefix is set, append it to guide small models
                if let Some(ref prefix) = req.response_prefix {
                    tracing::info!("[INFERENCE] Appending response_prefix to prompt: {}", prefix);
                    chat_prompt.push_str(prefix);
                }
            }
        }
        
        tracing::info!("[CONTEXT] Full prompt length: {} chars, {} history turns", chat_prompt.len(), req.history.len());
        tracing::info!("[CONTEXT] Prompt template: {:?}", self.handle.template);
        tracing::info!("[CONTEXT] is_qwen35: {}", self.handle.model.is_hybrid_attention());
        
        // For Qwen 3.5, log the FULL prompt to debug multi-turn issues
        if self.handle.model.is_hybrid_attention() {
            tracing::info!("[QWEN35 PROMPT] Full prompt:\n{}", chat_prompt);
        } else {
            tracing::info!("[CONTEXT] Prompt preview (first 200 chars): {:?}", &chat_prompt.chars().take(200).collect::<String>());
        }

        let encoding = tokenizer
            .encode(chat_prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
        let prompt_ids = encoding.get_ids();
        
        // Diagnostic: log first 20 token IDs
        tracing::info!("[CONTEXT] First 20 prompt token IDs: {:?}", &prompt_ids[..prompt_ids.len().min(20)]);

        // ── Prefill ────────────────────────────────────────────────────────
        // Fix 18: For hybrid attention models:
        // - First turn: seqlen_offset = 0, process full prompt
        // - Multi-turn: seqlen_offset preserved, process incremental prompt
        //
        // FULL ATTENTION: KV cache preserved, positions continue from offset
        // LINEAR ATTENTION: recurrent_state preserved, continues from previous state
        //
        // We feed INCREMENTAL tokens (only new user message + assistant prefix).
        // The KV cache appends new entries, positions continue correctly.
        // No shape mismatch because we're appending, not replacing.
        let prefix_tensor = Tensor::from_slice(prompt_ids, (1, prompt_ids.len()), device)
            .context("building prompt tensor")?;
        let tokens_to_process = prompt_ids.len();
        // Use seqlen_offset for proper RoPE positioning
        // For first turn: seqlen_offset = 0
        // For multi-turn: seqlen_offset = total tokens processed so far
        let offset_for_forward = self.seqlen_offset;
        
        // Get model type for conditional logic
        let is_hybrid = self.handle.model.is_hybrid_attention();
        let is_multi_turn = req.history.len() > 0;

        // Quantized Qwen2 model: forward returns [batch, vocab] for last token
        tracing::info!("[DIAG] Calling model.forward() for prefill with {} tokens at offset {}...", tokens_to_process, offset_for_forward);
        let prefill_logits = self.handle.model
            .forward(&prefix_tensor, offset_for_forward)
            .map_err(|e| anyhow::anyhow!("Prefill forward error: {e}"))?;
        tracing::info!("[DIAG] Prefill forward returned, logits shape={:?}", prefill_logits.shape());
        
        // Output shape is [1, 1, vocab_size] or [1, vocab_size] — squeeze to [vocab_size]
        // Use squeeze_all to handle both cases (Gemma 3 returns [1, 1, vocab])
        tracing::info!("[DIAG] Squeezing logits...");
        let prefill_logits = prefill_logits.squeeze(0)?.squeeze(0)?;
        tracing::info!("[DIAG] After squeeze, logits shape={:?}", prefill_logits.shape());
        
        // Update offsets
        self.seqlen_offset += tokens_to_process;
        if is_hybrid {
            self.recurrent_tokens_processed += tokens_to_process;
            tracing::info!("[QWEN35] recurrent_tokens_processed now: {}", self.recurrent_tokens_processed);
        }

        // ── Diagnostic ────────────────────────────────────────────────────
        {
            let logits_f32: Vec<f32> = prefill_logits.to_dtype(DType::F32)?.to_vec1()?;
            let argmax = logits_f32
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite()) // Filter out NaN/Inf
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Less))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let argmax_text = tokenizer
                .decode(&[argmax as u32], true)
                .unwrap_or_else(|_| "<unk>".to_string());
            tracing::info!(
                "[DIAG] Prefill logits: argmax={} (\"{}\")",
                argmax, argmax_text
            );
        }

        // ── EOS Suppression for Qwen 3.5 (ALL generations) ─────────────────────────────
        // Qwen 3.5 0.8B tends to output EOS immediately on BOTH first turn AND multi-turn.
        // Fix 10: Apply EOS suppression for ALL Qwen 3.5 generations, not just multi-turn.
        // The previous fix (gated behind is_multi_turn) caused the first prompt to fail
        // because the model would output EOS immediately with no suppression active.
        let prefill_logits = if is_hybrid {
            tracing::info!("[QWEN35] Suppressing EOS token {} for prefill (is_multi_turn={})", eos_token_id, is_multi_turn);
            
            // Convert to f32 for manipulation
            let mut logits_vec: Vec<f32> = prefill_logits.to_dtype(DType::F32)?.to_vec1()
                .context("converting logits to vec for EOS suppression")?;
            
            // Suppress EOS token by setting its logit to negative infinity
            if (eos_token_id as usize) < logits_vec.len() {
                let original_eos_logit = logits_vec[eos_token_id as usize];
                tracing::info!("[QWEN35] EOS token {} original logit: {}", eos_token_id, original_eos_logit);
                logits_vec[eos_token_id as usize] = f32::NEG_INFINITY;
                
                // Also suppress common stop tokens that might cause early termination
                // For ChatML format, also suppress <|im_start|> if it exists
                // Token 151644 is <|im_start|> in Qwen tokenizer
                let im_start_token = 151644u32;
                if (im_start_token as usize) < logits_vec.len() {
                    logits_vec[im_start_token as usize] = f32::NEG_INFINITY;
                    tracing::info!("[QWEN35] Also suppressing <|im_start|> token {}", im_start_token);
                }
            }
            
            // Convert back to tensor
            Tensor::from_slice(&logits_vec, prefill_logits.shape().dims(), device)?
                .to_dtype(prefill_logits.dtype())?
        } else {
            prefill_logits
        };

        let first_token = sample_next_token_with_repetition(&prefill_logits, &sampling, &[])
            .context("sampling first token from prefill")?;

        tracing::info!("[DIAG] First token sampled: id={}", first_token);
        
        let first_text = tokenizer
            .decode(&[first_token], false)
            .map_err(|e| anyhow::anyhow!("Token decode error: {e}"))?;
        tracing::info!("[DIAG] First token: id={}, text=\"{}\"", first_token, first_text);
        
        // Also check the raw token string from vocabulary
        let first_token_str = self.handle.token_vocab.get(first_token as usize)
            .cloned()
            .unwrap_or_else(|| format!("<unk:{}>", first_token));
        tracing::info!("[DIAG] First token raw string from vocab: \"{}\"", first_token_str);

        // ── Direct output pipeline ────────────────────────────────────────
        // Since  tags are never injected into the prompt, the model
        // generates directly. We use a lightweight sanitizer to catch any
        // stray tag fragments, but no heavy state machine is needed.
        let mut prefix_stripped = false;

        // DON'T emit the first token separately - let the decode loop handle it
        // This avoids duplicate tokens when decoding the full sequence

        let mut last_token_id: u32 = first_token;
        let mut tokens_generated = 1usize;
        // Track generated tokens for repetition penalty
        let mut generated_tokens: Vec<u32> = vec![first_token];
        // Track text length for incremental decoding (preserves spacing)
        // IMPORTANT: Start at 0 because the decoder output for a single token
        // differs from decoding it as part of a sequence (ByteLevel/Metaspace decoders
        // work on the full sequence context). The first loop iteration will send
        // the complete decoded text including the first token.
        let mut prev_text_len: usize = 0;

        if first_token == eos_token_id {
            let _ = tx.send(StreamEvent::Done {
                tokens_generated,
                cache_size_tokens: 0,
                cache_ram_mb: 0.0,
                dms_stats: None,
            });
            return Ok(());
        }

        // ── Autoregressive decode loop ──────────────────────────────────
        tracing::info!("[DIAG] Starting decode loop, max_new_tokens={}", req.max_new_tokens);
        for step in 0..req.max_new_tokens {
            if step % 100 == 0 {
                tracing::info!("[DIAG] Decode step {}", step);
            }
            if cancel_flag.load(Ordering::Relaxed) {
                tracing::info!("Generation cancelled by user");
                break;
            }

            let input = Tensor::from_slice(&[last_token_id], (1, 1), device)?;

            let logits = self.handle.model
                .forward(&input, self.seqlen_offset)
                .map_err(|e| anyhow::anyhow!("Decode forward error: {e}"))?
                .squeeze(0)?.squeeze(0)?;  // [1, 1, vocab] or [1, vocab] → [vocab]
            self.seqlen_offset += 1;

            // ── GPU KV Cache Sparsification ──────────────────────────────────
            #[cfg(feature = "wgpu")]
            if req.sparsity.enabled && false {  // Disabled - breaks attention computation
                if let Some(ref mut _gpu_cache) = self.handle.gpu_kv_cache {
                    // Sparsification disabled
                }
            }

            // Diagnostic: first 3 decode steps
            if step < 3 {
                let logits_f32: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
                let argmax = logits_f32
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Less))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let argmax_text = self.handle.token_vocab.get(argmax as usize)
                    .cloned()
                    .unwrap_or_else(|| "<unk>".to_string());
                tracing::info!(
                    "[DIAG] Decode step {}: argmax={} (\"{}\")",
                    step, argmax, argmax_text
                );
            }
            // ── Fix 12: Extended EOS suppression for Qwen 3.5 ──────────────
            // Qwen 3.5 0.8B has a strong tendency to emit EOS in the first few decode steps
            // on BOTH first turn AND multi-turn.
            //
            // Fix 10 used 10 steps which worked for first turn but not multi-turn.
            // Fix 12 extends this to 20 steps for multi-turn to give the model more runway.
            //
            // The small model needs more tokens to "warm up" and get into a good generation
            // pattern, especially on multi-turn where it sees more context.
            let eos_suppression_steps = if is_multi_turn { 20 } else { 10 };
            let logits = if is_hybrid && step < eos_suppression_steps {
                let mut logits_vec: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()
                    .context("converting logits for EOS suppression in decode")?;
                if (eos_token_id as usize) < logits_vec.len() {
                    logits_vec[eos_token_id as usize] = f32::NEG_INFINITY;
                }
                // Also suppress <|im_start|> to prevent the model from starting a new turn
                let im_start_token = 151644u32;
                if (im_start_token as usize) < logits_vec.len() {
                    logits_vec[im_start_token as usize] = f32::NEG_INFINITY;
                }
                Tensor::from_slice(&logits_vec, logits.shape().dims(), device)?
                    .to_dtype(logits.dtype())?
            } else {
                logits
            };

            let next_token = sample_next_token_with_repetition(&logits, &sampling, &generated_tokens)
                .context("sampling next token")?;
            
            // Track for repetition penalty
            generated_tokens.push(next_token);

            // Decode all generated tokens together to preserve spacing context.
            // BPE tokenizers use Ġ (GPT-2) or ▁ (SentencePiece) to mark word boundaries,
            // but these markers only make sense when decoding the full sequence.
            // We track the previously sent text and only send the new portion.
            // Diagnostic: log the raw token strings from vocabulary before decoding
            if step < 5 {
                let token_strings: Vec<String> = generated_tokens.iter()
                    .map(|&id| self.handle.token_vocab.get(id as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("<unk:{}>", id)))
                    .collect();
                tracing::info!("[DIAG] Decode step {}: token IDs = {:?}", step, generated_tokens);
                tracing::info!("[DIAG] Decode step {}: raw token strings = {:?}", step, token_strings);
            }
            
            let mut full_text = tokenizer
                .decode(&generated_tokens, false)
                .map_err(|e| anyhow::anyhow!("Token decode error: {e}"))?;
            
            // Post-process for Gemma/SentencePiece tokenizers: replace ▁ (U+2581) with space
            // This handles the case where the Metaspace decoder doesn't work correctly
            if full_text.contains('\u{2581}') {
                full_text = full_text.replace('\u{2581}', " ");
            }
            
            // Diagnostic: log the decoded text to verify decoder is working
            if step < 5 {
                tracing::info!("[DIAG] Decode step {}: decoded text = {:?}", step, full_text);
            }
            
            // Get only the new portion (full_text minus what we've already sent)
            // Use saturating bounds check to prevent panic if tokenizer output changes
            // IMPORTANT: We must slice at a valid UTF-8 character boundary to avoid panic
            // with multi-byte characters like emojis (e.g., '🌟' is 4 bytes)
            let slice_start = prev_text_len.min(full_text.len());
            
            // Find the nearest valid UTF-8 boundary at or after slice_start
            // This prevents "byte index X is not a char boundary" panics
            let safe_slice_start = if slice_start < full_text.len() {
                // Find the char boundary at or after slice_start
                full_text.char_indices()
                    .find(|(idx, _)| *idx >= slice_start)
                    .map(|(idx, _)| idx)
                    .unwrap_or(full_text.len())
            } else {
                slice_start
            };
            
            let new_text = full_text[safe_slice_start..].to_string();
            
            // Diagnostic: show the slice operation
            if step < 10 {
                tracing::info!("[DIAG] Slice: prev_text_len={}, safe_slice_start={}, full_text.len={}, new_text={:?}",
                    prev_text_len, safe_slice_start, full_text.len(), new_text);
            }
            
            prev_text_len = full_text.len();

            // Lightweight sanitization — strip any stray think tags
            let clean = sanitize_output_text(&new_text);
            
            // Diagnostic: show what sanitize_output_text does
            if step < 10 {
                tracing::info!("[DIAG] After sanitize: clean={:?}", clean);
            }
            
            if !clean.is_empty() {
                let stripped = strip_response_prefix(&clean, &mut prefix_stripped);
                
                // Diagnostic: show what strip_response_prefix does
                if step < 10 {
                    tracing::info!("[DIAG] After strip_prefix: stripped={:?}", stripped);
                }
                
                if !stripped.is_empty() {
                    // Diagnostic: log what we're sending to frontend
                    if step < 10 {
                        tracing::info!("[DIAG] Sending token to frontend: {:?}", stripped);
                    }
                    let _ = tx.send(StreamEvent::Token { text: stripped });
                }
            }

            last_token_id = next_token;
            tokens_generated += 1;

            if next_token == eos_token_id || self.handle.stop_token_ids.contains(&next_token) {
                tracing::debug!("Stop token reached after {tokens_generated} tokens (token_id: {})", next_token);
                break;
            }
            
            // Check for string-based stop sequences
            if !req.stop_sequences.is_empty() {
                let full_text_so_far = tokenizer.decode(&generated_tokens, false).unwrap_or_default();
                for stop_seq in &req.stop_sequences {
                    if full_text_so_far.contains(stop_seq) {
                        tracing::debug!("Stop sequence '{}' reached after {tokens_generated} tokens", stop_seq);
                        break;
                    }
                }
            }
        }

        // Collect cache statistics from the official model's internal cache
        let cache_size_tokens = self.seqlen_offset;
        
        // Estimate memory: 2 (K+V) * n_layers * n_heads * head_dim * seq_len * 2 bytes (f16)
        let estimated_ram_mb = (2.0 * 24.0 * 14.0 * 64.0 * cache_size_tokens as f64 * 2.0) / (1024.0 * 1024.0);
        
        let dms_stats = self.handle.dms_cache.as_ref().map(|dms| dms.stats());

        let _ = tx.send(StreamEvent::Done {
            tokens_generated,
            cache_size_tokens,
            cache_ram_mb: estimated_ram_mb,
            dms_stats,
        });

        Ok(())
    }
}

// ─── Download Progress Events ─────────────────────────────────────────────────

/// Rich progress events emitted during model loading.
/// The frontend renders these as a live download panel.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DownloadProgress {
    /// Resolving what files need to be fetched.
    Resolving { model_id: String },
    /// A single file download started or is in progress.
    File {
        file_name:        String,
        file_index:       usize,  // 1-based
        total_files:      usize,
        downloaded_bytes: u64,
        total_bytes:      Option<u64>,
        cached:           bool,   // true → already in local cache
    },
    /// All downloads done; now loading weights into memory.
    Loading { step: String },
    /// Everything complete.
    Ready,
    /// Model has been unloaded.
    Unloaded,
}

// ─── Streaming file downloader ────────────────────────────────────────────────

/// Download a single file with per-chunk progress callbacks.
/// Uses the HF Hub cache directory so that hf-hub recognises the files later.
async fn download_file_with_progress(
    url:      &str,
    dest:     &std::path::Path,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<()> {
    use futures_util::StreamExt;

    // If file already exists and is non-empty, skip download.
    if dest.exists() && dest.metadata().map(|m| m.len()).unwrap_or(0) > 0 {
        let size = dest.metadata()?.len();
        on_progress(size, Some(size));
        return Ok(());
    }

    // Create parent dirs if needed.
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let client = reqwest::Client::new();
    let mut request = client
        .get(url)
        .header("User-Agent", "FRUST/0.1");
    
    // Add HF_TOKEN authorization if available (required for gated models like Gemma)
    if let Ok(hf_token) = std::env::var("HF_TOKEN") {
        tracing::info!("Using HF_TOKEN for authentication");
        request = request.header("Authorization", format!("Bearer {}", hf_token));
    }
    
    let response = request
        .send()
        .await
        .with_context(|| format!("GET {url}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error for {url}"))?;

    let total = response.content_length();

    // Write to a temp file then rename atomically.
    let tmp_path = dest.with_extension("tmp");
    let mut file = tokio::fs::File::create(&tmp_path)
        .await
        .context("Creating tmp file")?;

    let mut downloaded: u64 = 0;
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("Reading response chunk")?;
        tokio::io::AsyncWriteExt::write_all(&mut file, &chunk).await
            .context("Writing chunk")?;
        downloaded += chunk.len() as u64;
        on_progress(downloaded, total);
    }

    drop(file);
    tokio::fs::rename(&tmp_path, dest).await
        .context("Renaming tmp → dest")?;

    Ok(())
}

// ─── Model Loader ─────────────────────────────────────────────────────────────

/// HuggingFace Hub URL for a given model file.
fn hf_url(model_id: &str, filename: &str) -> String {
    let endpoint = std::env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string());
    format!("{endpoint}/{model_id}/resolve/main/{filename}")
}

/// Return the local hf-hub cache path for a model file.
/// hf-hub uses `~/.cache/huggingface/hub/models--{org}--{name}/snapshots/main/{file}`.
pub fn hf_cache_path(model_id: &str, filename: &str) -> Result<PathBuf> {
    let cache = hf_hub::Cache::default();
    let repo = cache.repo(hf_hub::Repo::new(model_id.to_string(), hf_hub::RepoType::Model));

    // 1. If hf-hub already knows about this file locally, use that exact path.
    if let Some(path) = repo.get(filename) {
        return Ok(path);
    }

    // 2. Otherwise, construct a path within the standard hf-hub cache root.
    let safe_id = model_id.replace('/', "--");
    let mut p = cache.path().to_path_buf();
    p.push(format!("models--{safe_id}"));
    p.push("snapshots");
    p.push("main");
    p.push(filename);
    Ok(p)
}

/// Check which models are already downloaded (GGUF files exist in cache)
pub fn get_installed_models() -> Vec<String> {
    let catalog = model_catalog();
    catalog
        .into_iter()
        .filter(|entry| {
            // Check if GGUF file exists in cache
            if let Ok(path) = hf_cache_path(&entry.gguf_repo, &entry.gguf_file) {
                path.exists() && path.metadata().map(|m| m.len() > 0).unwrap_or(false)
            } else {
                false
            }
        })
        .map(|entry| entry.id)
        .collect()
}

// ─── Model Catalog ────────────────────────────────────────────────────────────

/// Prompt template format for different model families
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PromptTemplate {
    /// Qwen/ChatML format: <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
    ChatML,
    /// Gemma format: <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
    Gemma,
}

impl Default for PromptTemplate {
    fn default() -> Self { Self::ChatML }
}

/// A model available in the FRUST catalog.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelCatalogEntry {
    /// Display name shown in UI
    pub name: String,
    /// Unique key used to identify this model (sent from frontend)
    pub id: String,
    /// HF repo containing the tokenizer (original model)
    pub tokenizer_repo: String,
    /// HF repo containing the GGUF weights
    pub gguf_repo: String,
    /// Filename of the GGUF file within the repo
    pub gguf_file: String,
    /// Approximate RAM usage in MB
    pub ram_mb: usize,
    /// Parameter count description
    pub params: String,
    /// Short description
    pub description: String,
    /// Prompt template format for this model
    pub template: PromptTemplate,
    /// Model-specific default sampling parameters (optional, uses global defaults if not specified)
    #[serde(default)]
    pub default_sampling: Option<SamplingParams>,
}

/// Built-in model catalog — all GGUF Q4_K_M quantized for low RAM.
/// Get the model catalog.
///
/// This delegates to the modular models system which provides:
/// - Model-specific sampling parameters
/// - Isolated configuration per model family
/// - Easy addition of new models without affecting existing ones
pub fn model_catalog() -> Vec<ModelCatalogEntry> {
    crate::models::model_catalog()
}

/// Load a GGUF quantized model from the catalog.
///
/// Accepts a `model_id` key from the catalog (e.g. "qwen2.5-1.5b").
/// Falls back to Qwen 2.5 1.5B if the model_id isn't found.
pub async fn load_qwen25_model(
    model_id: &str,
    progress_cb: impl Fn(DownloadProgress) + Send + Sync + 'static,
) -> Result<ModelHandle> {
    if std::env::var("HF_ENDPOINT").is_err() {
        std::env::set_var("HF_ENDPOINT", "https://huggingface.co");
    }

    let cb = std::sync::Arc::new(progress_cb);
    cb(DownloadProgress::Resolving { model_id: model_id.to_string() });

    // ── Look up model in catalog ─────────────────────────────────────────────
    let catalog = model_catalog();
    let entry = catalog.iter()
        .find(|e| e.id == model_id)
        .or_else(|| catalog.iter().find(|e| e.tokenizer_repo == model_id))
        .cloned()
        .unwrap_or_else(|| {
            tracing::warn!("Model '{}' not in catalog, defaulting to qwen2.5-1.5b", model_id);
            catalog.into_iter().find(|e| e.id == "qwen2.5-1.5b").unwrap()
        });

    tracing::info!("Loading model: {} ({}, ~{}MB RAM)", entry.name, entry.params, entry.ram_mb);

    // Download GGUF weights (tokenizer is embedded in GGUF)
    let gguf_url   = hf_url(&entry.gguf_repo, &entry.gguf_file);
    let gguf_cache = hf_cache_path(&entry.gguf_repo, &entry.gguf_file)?;

    // Download GGUF file only - tokenizer is extracted from GGUF metadata
    let files: Vec<(String, String, PathBuf)> = vec![
        (entry.gguf_file.clone(), gguf_url, gguf_cache.clone()),
    ];

    let total_files = files.len();
    for (idx, (name, url, dest)) in files.iter().enumerate() {
        let file_index = idx + 1;
        let name_c = name.clone();
        let cb2 = cb.clone();
        let cached = dest.exists() && dest.metadata().map(|m| m.len()).unwrap_or(0) > 0;

        download_file_with_progress(url, dest, move |dl, tot| {
            cb2(DownloadProgress::File {
                file_name:        name_c.clone(),
                file_index,
                total_files,
                downloaded_bytes: dl,
                total_bytes:      tot,
                cached,
            });
        }).await
            .with_context(|| format!("Failed to download {name}"))?;
    }

    // ── Load GGUF model into memory (quantized — ~1GB) ───────────────────────
    cb(DownloadProgress::Loading { step: "Loading GGUF quantized weights…".to_string() });
    
    let gguf_cache_c = gguf_cache.clone();
    let cb_c = cb.clone();
    let model_id_c = model_id.to_string();

    let handle = tokio::task::spawn_blocking(move || {
        let mut gguf_file = std::fs::File::open(&gguf_cache_c)
            .context("Opening GGUF file")?;
        let gguf_content = gguf_file::Content::read(&mut gguf_file)
            .map_err(|e| anyhow::anyhow!("Failed to parse GGUF: {e}"))?;
        
        let device = Device::Cpu; // GGUF quantized ops run efficiently on CPU
        
        cb_c(DownloadProgress::Loading { step: "Parsing GGUF metadata…".to_string() });
        
        // Log all metadata keys for debugging
        tracing::info!("GGUF metadata keys: {:?}", gguf_content.metadata.keys().take(20).collect::<Vec<_>>());
        
        // Detect model type from GGUF metadata and load appropriate model
        // Qwen 3.5 uses "qwen35." prefix, Qwen 3.x uses "qwen3." prefix, Qwen 2.x uses "qwen2." prefix
        // Gemma 3 uses "gemma3." prefix, original Gemma uses "gemma." prefix
        let is_qwen35 = gguf_content.metadata.keys().any(|k| k.starts_with("qwen35."));
        let is_qwen3 = gguf_content.metadata.keys().any(|k| k.starts_with("qwen3.") || k == "qwen3.context_length");
        let is_gemma3 = gguf_content.metadata.keys().any(|k| k.starts_with("gemma3."));
        let is_gemma = gguf_content.metadata.keys().any(|k| k.starts_with("gemma.") || k == "gemma.context_length");
        
        // Extract tokenizer data BEFORE loading model weights (which moves gguf_content)
        cb_c(DownloadProgress::Loading { step: "Extracting tokenizer from GGUF…".to_string() });
        
        // Get tokenizer model type
        let tok_model = gguf_content.metadata.get("tokenizer.ggml.model")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.clone())
            .unwrap_or_else(|| "gpt2".to_string());
        tracing::info!("Tokenizer model type: {} (is_gemma3={}, is_gemma={})", tok_model, is_gemma3, is_gemma);
        
        // Get tokens list
        let tokens: Vec<String> = gguf_content.metadata.get("tokenizer.ggml.tokens")
            .and_then(|v| {
                match v {
                    gguf_file::Value::Array(arr) => {
                        Some(arr.iter().filter_map(|item| {
                            if let gguf_file::Value::String(s) = item {
                                Some(s.clone())
                            } else {
                                None
                            }
                        }).collect::<Vec<_>>())
                    }
                    _ => None
                }
            })
            .unwrap_or_default();
        tracing::info!("Found {} tokens in GGUF metadata", tokens.len());
        
        // Diagnostic: Log sample tokens to see if they have space markers
        if tokens.len() > 0 {
            let sample_tokens: Vec<&String> = tokens.iter().take(20).collect();
            tracing::info!("[DIAG] Sample tokens (first 20): {:?}", sample_tokens);
            // Also log tokens around index 500-520 (common words)
            if tokens.len() > 520 {
                let mid_tokens: Vec<&String> = tokens[500..520].iter().collect();
                tracing::info!("[DIAG] Sample tokens (500-520): {:?}", mid_tokens);
            }
        }
        
        // Get merges for BPE tokenizers
        let merges: Vec<String> = gguf_content.metadata.get("tokenizer.ggml.merges")
            .and_then(|v| {
                match v {
                    gguf_file::Value::Array(arr) => {
                        Some(arr.iter().filter_map(|item| {
                            if let gguf_file::Value::String(s) = item {
                                Some(s.clone())
                            } else {
                                None
                            }
                        }).collect::<Vec<_>>())
                    }
                    _ => None
                }
            })
            .unwrap_or_default();
        tracing::info!("Found {} merges in GGUF metadata", merges.len());
        
        // Get special tokens IDs
        let bos_token_id: u32 = gguf_content.metadata.get("tokenizer.ggml.bos_token_id")
            .map(|v| v.to_u64().unwrap_or(1))
            .unwrap_or(1) as u32;
        let eos_token_id: u32 = gguf_content.metadata.get("tokenizer.ggml.eos_token_id")
            .map(|v| v.to_u64().unwrap_or(2))
            .unwrap_or(2) as u32;
        let unk_token_id: u32 = gguf_content.metadata.get("tokenizer.ggml.unknown_token_id")
            .map(|v| v.to_u64().unwrap_or(0))
            .unwrap_or(0) as u32;
        tracing::info!("BOS token ID: {}, EOS token ID: {}, UNK token ID: {}", bos_token_id, eos_token_id, unk_token_id);
        
        cb_c(DownloadProgress::Loading { step: "Building quantized model graph…".to_string() });
        
        // Initialize WebGPU engine and GPU KV cache if available
        #[cfg(feature = "wgpu")]
        let (wgpu_engine, gpu_kv_cache) = {
            cb_c(DownloadProgress::Loading { step: "Initializing WebGPU engine…".to_string() });
            match tokio::runtime::Handle::try_current() {
                Ok(rt) => {
                    let engine = rt.block_on(async {
                        WebGpuEngine::new(896, 4864).await
                    });
                    match engine {
                        Ok(eng) => {
                            tracing::info!("WebGPU engine initialized successfully");
                            let device = eng.device_arc();
                            let cache_config = GpuKvCacheConfig {
                                vram_budget_bytes: 1536 * 1024 * 1024, // 1.5GB
                                num_layers: 24,
                                num_kv_heads: 14,
                                head_dim: 64,
                                max_seq_len: 4096,
                            };
                            let gpu_cache = GpuKvCache::new(device, cache_config).ok();
                            if gpu_cache.is_some() {
                                tracing::info!("GPU KV cache allocated successfully");
                            }
                            (Some(std::sync::Arc::new(eng)), gpu_cache)
                        }
                        Err(e) => {
                            tracing::warn!("WebGPU engine initialization failed: {}", e);
                            (None, None)
                        }
                    }
                }
                Err(_) => {
                    tracing::warn!("No tokio runtime available for WebGPU init");
                    (None, None)
                }
            }
        };
        
        #[cfg(not(feature = "wgpu"))]
        let (wgpu_engine, gpu_kv_cache): (Option<Arc<WebGpuEngine>>, Option<GpuKvCache>) = (None, None);

        // Load model - use GPU model if WebGPU cache is available
        #[cfg(feature = "wgpu")]
        let (model, gpu_kv_cache) = if let Some(gpu_cache) = gpu_kv_cache {
            if is_gemma3 {
                // Gemma 3 - Use CPU fallback (official gemma3_gguf implementation)
                // Custom GPU implementation disabled due to output issues
                tracing::info!("Loading Gemma 3 model with CPU implementation (GPU kernels disabled)");
                gguf_file.seek(std::io::SeekFrom::Start(0))?;
                let m = gemma3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                    .map_err(|e| anyhow::anyhow!("Failed to build Gemma 3 quantized model: {e}"))?;
                (QwenModel::Gemma3(m), None)
            } else if is_gemma {
                // Original Gemma (1.x, 2.x) - Use custom GPU implementation
                // NOTE: FunctionGemma is a Gemma 3 variant and is handled by is_gemma3 branch above
                tracing::info!("Loading Original Gemma model with GPU KV cache");
                let cache_arc = std::sync::Arc::new(std::sync::Mutex::new(gpu_cache));
                gguf_file.seek(std::io::SeekFrom::Start(0))?;
                match quantized_gemma_original_gpu::GemmaOriginalModelWeights::from_gguf(&mut gguf_file, &device, Some(cache_arc)) {
                    Ok(m) => {
                        tracing::info!("Original Gemma GPU-accelerated model loaded successfully");
                        (QwenModel::GemmaOriginalGpu(m), None)
                    }
                    Err(e) => {
                        tracing::warn!("Original Gemma GPU model loading failed, falling back to CPU: {}", e);
                        gguf_file.seek(std::io::SeekFrom::Start(0))?;
                        let m = qwen2_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                            .map_err(|e| anyhow::anyhow!("Failed to build model: {e}"))?;
                        (QwenModel::Qwen25(m), None)
                    }
                }
            } else if is_qwen35 {
                // Qwen 3.5 - Hybrid architecture with Gated DeltaNet + Full Attention
                tracing::info!("Detected Qwen 3.5 model from metadata (hybrid attention/SSM architecture)");
                gguf_file.seek(std::io::SeekFrom::Start(0))?;
                let m = qwen35_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                    .map_err(|e| anyhow::anyhow!("Failed to build Qwen 3.5 quantized model: {e}"))?;
                (QwenModel::Qwen35(m), None)
            } else if is_qwen3 {
                // Qwen3 - GPU cache not yet supported
                tracing::info!("Detected Qwen 3.x model from metadata (GPU cache not supported for Qwen3)");
                gguf_file.seek(std::io::SeekFrom::Start(0))?;
                let m = qwen3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                    .map_err(|e| anyhow::anyhow!("Failed to build Qwen3 quantized model: {e}"))?;
                (QwenModel::Qwen3(m), None)
            } else {
                tracing::info!("Loading Qwen 2.x model with GPU KV cache");
                let cache_arc = std::sync::Arc::new(std::sync::Mutex::new(gpu_cache));
                // Reset file position to beginning before loading
                gguf_file.seek(std::io::SeekFrom::Start(0))?;
                match quantized_model_gpu::ModelWeights::from_gguf(&mut gguf_file, &device, Some(cache_arc)) {
                    Ok(m) => {
                        tracing::info!("GPU-accelerated model loaded successfully");
                        // GPU cache is now managed internally by the model
                        (QwenModel::Qwen25Gpu(m), None)
                    }
                    Err(e) => {
                        tracing::warn!("GPU model loading failed, falling back to CPU: {}", e);
                        // Reset file position again for CPU fallback
                        gguf_file.seek(std::io::SeekFrom::Start(0))?;
                        let m = qwen2_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                            .map_err(|e| anyhow::anyhow!("Failed to build Qwen2 quantized model: {e}"))?;
                        (QwenModel::Qwen25(m), None)
                    }
                }
            }
        } else if is_gemma3 {
            tracing::info!("Detected Gemma 3 model from metadata (CPU mode)");
            gguf_file.seek(std::io::SeekFrom::Start(0))?;
            let m = gemma3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Gemma 3 quantized model: {e}"))?;
            (QwenModel::Gemma3(m), None)
        } else if is_gemma {
            tracing::info!("Detected Original Gemma model from metadata (CPU mode)");
            gguf_file.seek(std::io::SeekFrom::Start(0))?;
            let m = qwen2_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build model: {e}"))?;
            (QwenModel::Qwen25(m), None)
        } else if is_qwen3 {
            gguf_file.seek(std::io::SeekFrom::Start(0))?;
            tracing::info!("Detected Qwen 3.x model from metadata");
            let m = qwen3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Qwen3 quantized model: {e}"))?;
            (QwenModel::Qwen3(m), None)
        } else {
            tracing::info!("Loading Qwen 2.x model (CPU mode)");
            let m = qwen2_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Qwen2 quantized model: {e}"))?;
            (QwenModel::Qwen25(m), None)
        };
        
        #[cfg(not(feature = "wgpu"))]
        let model = if is_qwen35 {
            // Qwen 3.5 - Hybrid architecture with Gated DeltaNet + Full Attention
            tracing::info!("Detected Qwen 3.5 model from metadata (hybrid attention/SSM architecture)");
            gguf_file.seek(std::io::SeekFrom::Start(0))?;
            let m = qwen35_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Qwen 3.5 quantized model: {e}"))?;
            QwenModel::Qwen35(m)
        } else if is_qwen3 {
            tracing::info!("Detected Qwen 3.x model from metadata");
            let m = qwen3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Qwen3 quantized model: {e}"))?;
            QwenModel::Qwen3(m)
        } else if is_gemma3 {
            tracing::info!("Detected Gemma 3 model from metadata");
            let m = gemma3_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Gemma 3 quantized model: {e}"))?;
            QwenModel::Gemma3(m)
        } else {
            tracing::info!("Loading as Qwen 2.x model");
            let m = qwen2_gguf::ModelWeights::from_gguf(gguf_content, &mut gguf_file, &device)
                .map_err(|e| anyhow::anyhow!("Failed to build Qwen2 quantized model: {e}"))?;
            QwenModel::Qwen25(m)
        };

        cb_c(DownloadProgress::Loading { step: "Building tokenizer from GGUF metadata…".to_string() });
        
        // Build tokenizer from pre-extracted GGUF metadata
        let tokenizer = {
            if tokens.is_empty() {
                return Err(anyhow::anyhow!(
                    "No tokenizer found. The GGUF file does not contain tokenizer data.\n\
                    Please try a different model or ensure the GGUF file is valid."
                ));
            }
            
            // Build tokenizer from GGUF metadata using modular tokenizer builders
            tracing::info!("Building tokenizer from {} pre-extracted tokens", tokens.len());
            
            use tokenizers::AddedToken;
            use crate::tokenizers::TokenizerBuilder;
            
            // Gemma models use GemmaTokenizerBuilder with Metaspace decoder for ▁ markers
            // Qwen and other models use QwenTokenizerBuilder with ByteLevel decoder
            let mut tok = if is_gemma3 || is_gemma {
                tracing::info!("Using Gemma tokenizer builder for Gemma model");
                crate::tokenizers::gemma::GemmaTokenizerBuilder::build(
                    &tokens,
                    &merges,
                    bos_token_id,
                    eos_token_id,
                    unk_token_id,
                )?
            } else if tok_model == "llama" || tok_model == "gpt2" {
                tracing::info!("Using Qwen/BPE tokenizer builder for model type: {}", tok_model);
                crate::tokenizers::qwen::QwenTokenizerBuilder::build(
                    &tokens,
                    &merges,
                    bos_token_id,
                    eos_token_id,
                    unk_token_id,
                )?
            } else if tok_model == "unigram" {
                tracing::info!("Using Gemma tokenizer builder for Unigram model type");
                crate::tokenizers::gemma::GemmaTokenizerBuilder::build(
                    &tokens,
                    &merges,
                    bos_token_id,
                    eos_token_id,
                    unk_token_id,
                )?
            } else {
                tracing::info!("Using default Qwen tokenizer builder for model type: {}", tok_model);
                crate::tokenizers::qwen::QwenTokenizerBuilder::build(
                    &tokens,
                    &merges,
                    bos_token_id,
                    eos_token_id,
                    unk_token_id,
                )?
            };
            
            // Add special tokens
            let mut special_tokens_list = Vec::new();
            for token in tokens.iter() {
                if token.starts_with("<|") || token.starts_with("[") || token == "<pad>" || token == "<s>" || token == "</s>" {
                    special_tokens_list.push(AddedToken::from(token.clone(), true));
                }
                if token.starts_with("<") && token.ends_with(">") && !token.contains("▁") {
                    special_tokens_list.push(AddedToken::from(token.clone(), true));
                }
            }
            tok.add_special_tokens(&special_tokens_list);
            
            tracing::info!("Tokenizer built successfully from GGUF metadata");
            tok
        };

        tracing::info!("GGUF quantized model loaded (Q4_K_M, ~1GB RAM)");

        let dms_config = DmsConfig::default();

        // Build stop token IDs based on model template
        // Gemma models use <end_of_turn> (token 106) as a stop token in addition to EOS
        let stop_token_ids = match entry.template {
            PromptTemplate::Gemma => vec![106], // <end_of_turn> token
            PromptTemplate::ChatML => vec![],
        };

        Ok::<ModelHandle, anyhow::Error>(ModelHandle {
            model,
            tokenizer,
            device,
            eos_token_id,
            stop_token_ids,
            template: entry.template,
            dms_cache: None,
            dms_config,
            #[cfg(feature = "wgpu")]
            wgpu_engine,
            #[cfg(feature = "wgpu")]
            gpu_kv_cache,
            token_vocab: tokens,
            model_id: model_id_c,
        })
    }).await.context("spawn_blocking failed")??;

    cb(DownloadProgress::Ready);
    Ok(handle)
}

// ─── Output Helpers ───────────────────────────────────────────────────────────

/// Remove ALL think-related and search_context tag fragments from a string.
/// Lightweight sanitizer — since we never inject  in the prompt,
/// these are rare edge cases from model hallucination.
fn sanitize_output_text(text: &str) -> String {
    // First, convert tokenizer space markers to actual spaces
    // GPT-2/BPE uses Ġ (U+0120) to mark where spaces should be
    // SentencePiece/Unigram uses ▁ (U+2581) as the space character
    // NOTE: The decoder should already handle this, but we keep this as a fallback
    // for any edge cases where raw tokens slip through.
    let mut clean = text.replace('Ġ', " ").replace('▁', " ");
    
    // Handle byte fallback tokens like <0x20> (space), <0x0A> (newline), etc.
    // These appear when the tokenizer uses byte-level encoding for unknown characters
    // Simple manual implementation without regex dependency
    for (byte_hex, replacement) in [
        ("<0x20>", " "),   // space
        ("<0x21>", "!"),   // exclamation
        ("<0x22>", "\""),  // quote
        ("<0x23>", "#"),   // hash
        ("<0x24>", "$"),   // dollar
        ("<0x25>", "%"),   // percent
        ("<0x26>", "&"),   // ampersand
        ("<0x27>", "'"),   // single quote
        ("<0x28>", "("),   // left paren
        ("<0x29>", ")"),   // right paren
        ("<0x2A>", "*"),   // asterisk
        ("<0x2B>", "+"),   // plus
        ("<0x2C>", ","),   // comma
        ("<0x2D>", "-"),   // dash
        ("<0x2E>", "."),   // period
        ("<0x2F>", "/"),   // slash
        ("<0x3A>", ":"),   // colon
        ("<0x3B>", ";"),   // semicolon
        ("<0x3C>", "<"),   // less than
        ("<0x3D>", "="),   // equals
        ("<0x3E>", ">"),   // greater than
        ("<0x3F>", "?"),   // question mark
        ("<0x40>", "@"),   // at
        ("<0x5B>", "["),   // left bracket
        ("<0x5C>", "\\"),  // backslash
        ("<0x5D>", "]"),   // right bracket
        ("<0x5E>", "^"),   // caret
        ("<0x5F>", "_"),   // underscore
        ("<0x60>", "`"),   // backtick
        ("<0x7B>", "{"),   // left brace
        ("<0x7C>", "|"),   // pipe
        ("<0x7D>", "}"),   // right brace
        ("<0x7E>", "~"),   // tilde
        ("<0x0A>", "\n"),  // newline
        ("<0x0D>", "\r"),  // carriage return
        ("<0x09>", "\t"),  // tab
    ] {
        clean = clean.replace(byte_hex, replacement);
    }
    
    // Handle remaining <0xXX> patterns for printable ASCII (0x30-0x39, 0x41-0x5A, 0x61-0x7A)
    // This handles digits, uppercase and lowercase letters
    for byte_val in b'0'..=b'9' {
        let pattern = format!("<0x{:02X}>", byte_val);
        clean = clean.replace(&pattern, &(byte_val as char).to_string());
    }
    for byte_val in b'A'..=b'Z' {
        let pattern = format!("<0x{:02X}>", byte_val);
        clean = clean.replace(&pattern, &(byte_val as char).to_string());
    }
    for byte_val in b'a'..=b'z' {
        let pattern = format!("<0x{:02X}>", byte_val);
        clean = clean.replace(&pattern, &(byte_val as char).to_string());
    }
    
    // Unescape common escape sequences that appear in token vocabularies
    // Some tokenizers have tokens like \" (backslash-quote as literal chars)
    // which should be unescaped to just "
    clean = clean.replace(r#"\""#, "\"");
    clean = clean.replace(r#"\n"#, "\n");
    clean = clean.replace(r#"\t"#, "\t");
    clean = clean.replace(r#"\\"#, "\\");
    
    // Remove think/search tag fragments in a loop until stable (handles adjacent/nested garbage)
    // IMPORTANT: We do NOT remove regular spaces here - only tag-related patterns
    loop {
        let prev = clean.clone();
        for pat in [
            "</think>", "</ think>", "</Think>", "/Think>",
            "<think>", "< think>", "<Think>",
            "</think", "/think>", "< /think",
            "<search_context>", "</search_context>",
            // Special tokens - Qwen chat format
            "<|im_end|>", "<|im_start|>",
            // Special tokens - Gemma format
            "<end_of_turn>", "<start_of_turn>",
            // Common special tokens
            "<|end|>", "<|begin|>",
            "<eos>", "<bos>",
        ] {
            clean = clean.replace(pat, "");
        }
        if clean == prev { break; }
    }
    clean
}

/// Strip prefix labels like "Final Answer:", "Answer:", etc.
/// Returns the cleaned text.
///
/// NOTE: We do NOT trim leading spaces here because BPE tokenizers use
/// special characters (Ġ, ▁) to represent spaces, which are converted
/// to actual spaces by sanitize_output_text(). Trimming would remove
/// the word boundary spaces that are essential for readable output.
fn strip_response_prefix(text: &str, prefix_stripped: &mut bool) -> String {
    if *prefix_stripped {
        return text.to_string();
    }
    // Don't trim leading spaces - they represent word boundaries from tokenizer
    let lower = text.to_lowercase();
    for p in ["final answer", "answer", "response", "output"] {
        if lower.starts_with(p) {
            let after = &text[p.len()..];
            let clean = after.trim_start_matches(|c: char| {
                c.is_whitespace() || c == ':' || c == '*' || c == '-'
            });
            *prefix_stripped = true;
            return clean.to_string();
        }
    }
    *prefix_stripped = true;
    text.to_string()
}

/// Strip `<think>...</think>` blocks from a string.
/// Used to clean assistant history so the thinking context doesn't bloat the prompt.
fn strip_think_tags(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut remaining = input;
    
    loop {
        if let Some(start) = remaining.find("<think>") {
            result.push_str(&remaining[..start]);
            if let Some(end) = remaining[start..].find("</think>") {
                // Skip past </think> (9 characters)
                remaining = &remaining[start + end + 9..];
            } else {
                // Unclosed tag — skip everything after <think>
                break;
            }
        } else {
            result.push_str(remaining);
            break;
        }
    }
    
    result.trim().to_string()
}

/// Strip `<search_context>...</search_context>` blocks from a string.
/// Used to clean assistant history.
fn strip_search_context_tags(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut remaining = input;
    
    loop {
        if let Some(start) = remaining.find("<search_context>") {
            result.push_str(&remaining[..start]);
            if let Some(end) = remaining[start..].find("</search_context>") {
                remaining = &remaining[start + end + 17..];
            } else {
                break;
            }
        } else {
            result.push_str(remaining);
            break;
        }
    }
    
    result.trim().to_string()
} 
