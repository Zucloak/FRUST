//! Qwen Model Family Configuration
//!
//! Qwen 2.5 is a series of language models from Alibaba, optimized for
//! both general chat and code generation tasks.
//!
//! ## Model Variants
//! - **Qwen 2.5 Instruct**: General-purpose instruction-following models
//! - **Qwen 2.5 Coder**: Specialized for code generation and understanding
//!
//! ## Recommended Settings
//! - Temperature: 0.7 (balanced creativity/coherence)
//! - Top-P: 0.9 (good for most tasks)
//! - Repetition Penalty: 1.0 (Critical: BPE models drop spaces if > 1.0)

use super::{ModelConfig, ModelFamily};
use crate::inference::PromptTemplate;
use crate::model::SamplingParams;

pub struct QwenModelFamily;

impl ModelFamily for QwenModelFamily {
    fn family_name(&self) -> &'static str {
        "Qwen"
    }
    
    fn models(&self) -> Vec<ModelConfig> {
        vec![
            // === Qwen 2.5 Instruct Series ===
            ModelConfig::new(
                "Qwen 2.5 0.5B Instruct",
                "qwen2.5-0.5b",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
                "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                400,
                "0.5B",
                "Ultra-light, fastest responses",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
            }),
            
            ModelConfig::new(
                "Qwen 2.5 1.5B Instruct",
                "qwen2.5-1.5b",
                "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                1000,
                "1.5B",
                "Balanced speed & quality",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
            }),
            
            ModelConfig::new(
                "Qwen 2.5 3B Instruct",
                "qwen2.5-3b",
                "Qwen/Qwen2.5-3B-Instruct",
                "Qwen/Qwen2.5-3B-Instruct-GGUF",
                "qwen2.5-3b-instruct-q4_k_m.gguf",
                2000,
                "3B",
                "Higher quality reasoning",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
            }),
            
            // === Qwen 2.5 Coder Series ===
            ModelConfig::new(
                "Qwen 2.5 Coder 0.5B",
                "qwen2.5-coder-0.5b",
                "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                "unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF",
                "Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
                400,
                "0.5B",
                "Ultra-light code assistant",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.6,      // Lower for code precision
                top_p: 0.95,
                top_k: 50,
                repetition_penalty: 1.0, // No penalty for code patterns
                presence_penalty: 0.0,
            }),
            
            ModelConfig::new(
                "Qwen 2.5 Coder 1.5B",
                "qwen2.5-coder-1.5b",
                "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
                "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
                1000,
                "1.5B",
                "Optimized for code generation",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.6,      // Lower for code precision
                top_p: 0.95,
                top_k: 50,
                repetition_penalty: 1.0, // No penalty for code patterns
                presence_penalty: 0.0,
            }),
            
            ModelConfig::new(
                "Qwen 2.5 Coder 3B",
                "qwen2.5-coder-3b",
                "Qwen/Qwen2.5-Coder-3B-Instruct",
                "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
                "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
                2000,
                "3B",
                "Best code quality in compact size",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 50,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
            }),
            
            // === Qwen 3.5 Series (Next Generation) ===
            // Real GGUF models from unsloth on HuggingFace
            
            ModelConfig::new(
                "Qwen 3.5 0.8B",
                "qwen3.5-0.8b",
                "Qwen/Qwen3.5-0.8B",  // Correct Qwen 3.5 tokenizer
                "unsloth/Qwen3.5-0.8B-GGUF",
                "Qwen3.5-0.8B-Q4_K_M.gguf",
                600,
                "0.8B",
                "Next-gen Qwen with improved reasoning",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.7,       // Lower for more focused output
                top_p: 0.9,             // Standard nucleus sampling
                top_k: 40,              // Increased for better diversity
                repetition_penalty: 1.05, // Slight penalty to prevent loops
                presence_penalty: 0.5,  // Moderate penalty (2.0 was too aggressive)
            }),
            
            ModelConfig::new(
                "Qwen 3.5 2B",
                "qwen3.5-2b",
                "Qwen/Qwen3.5-2B",  // Correct Qwen 3.5 tokenizer
                "unsloth/Qwen3.5-2B-GGUF",
                "Qwen3.5-2B-Q4_K_M.gguf",
                1400,
                "2B",
                "Balanced next-gen model",
                PromptTemplate::ChatML,
            ).with_sampling(SamplingParams {
                temperature: 0.7,       // Lower for more focused output
                top_p: 0.9,             // Standard nucleus sampling
                top_k: 40,              // Increased for better diversity
                repetition_penalty: 1.05, // Slight penalty to prevent loops
                presence_penalty: 0.5,  // Moderate penalty (2.0 was too aggressive)
            }),
        ]
    }
}
