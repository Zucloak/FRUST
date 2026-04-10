//! Function Calling Gemma Model Family Configuration
//!
//! Function Calling Gemma is a specialized variant of **Gemma 3** fine-tuned
//! for tool/function calling use cases, ideal for building AI agents.
//!
//! ## Architecture
//! - Based on Gemma 3 architecture (uses `quantized_gemma3` from candle-transformers)
//! - Same tokenizer as Gemma 3 (262,144 token vocabulary, Unigram with Metaspace)
//! - Detected via `gemma3.` prefix in GGUF metadata
//!
//! ## Model Variants
//! - **270M Q4_0**: Ultra-lightweight 4-bit quantization
//! - **270M Q8_0**: Ultra-lightweight 8-bit quantization  
//! - **270M BF16**: Ultra-lightweight full precision
//!
//! ## Recommended Settings
//! - Temperature: 0.3-0.5 (lower for more deterministic function calls)
//! - Top-P: 0.9
//! - Repetition Penalty: 1.0 (no penalty - function patterns are intentional)

use super::{ModelConfig, ModelFamily};
use crate::inference::PromptTemplate;
use crate::model::SamplingParams;

pub struct FunctionGemmaModelFamily;

impl ModelFamily for FunctionGemmaModelFamily {
    fn family_name(&self) -> &'static str {
        "FunctionGemma"
    }
    
    fn models(&self) -> Vec<ModelConfig> {
        // Function calling models benefit from lower temperature for deterministic output
        // Higher repetition penalty needed for small 270M model to prevent loops
        let function_sampling = SamplingParams {
            temperature: 0.4,      // Lower for more deterministic function calls
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.2, // Higher penalty for small model to prevent loops
            presence_penalty: 0.0,
        };
        
        vec![
            // === Function Calling Gemma — Specialized for tool/function use ===
            // Using unsloth publicly accessible GGUF repos (no HF_TOKEN required)
            
            ModelConfig::new(
                "Function Calling Gemma 270M (Q4_0)",
                "functiongemma-270m-q4",
                "unsloth/functiongemma-270m-it-GGUF",
                "unsloth/functiongemma-270m-it-GGUF",
                "functiongemma-270m-it-Q4_0.gguf",
                240,
                "270M",
                "Ultra-light function calling (4-bit)",
                PromptTemplate::Gemma,
            ).with_sampling(function_sampling.clone()),
            
            ModelConfig::new(
                "Function Calling Gemma 270M (Q8)",
                "functiongemma-270m-q8",
                "unsloth/functiongemma-270m-it-GGUF",
                "unsloth/functiongemma-270m-it-GGUF",
                "functiongemma-270m-it-Q8_0.gguf",
                297,
                "270M",
                "Ultra-light function calling (8-bit)",
                PromptTemplate::Gemma,
            ).with_sampling(function_sampling.clone()),
            
            ModelConfig::new(
                "Function Calling Gemma 270M (BF16)",
                "functiongemma-270m-bf16",
                "unsloth/functiongemma-270m-it-GGUF",
                "unsloth/functiongemma-270m-it-GGUF",
                "functiongemma-270m-it-BF16.gguf",
                540,
                "270M",
                "Ultra-light function calling (full precision)",
                PromptTemplate::Gemma,
            ).with_sampling(function_sampling),
        ]
    }
}
