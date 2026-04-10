//! Gemma 3 Model Family Configuration
//!
//! Gemma 3 is Google's latest generation of open language models with multimodal
//! capabilities. They offer excellent quality-to-size ratios.
//!
//! ## Model Variants
//! - **Gemma 3 1B**: Ultra-fast, ideal for simple tasks
//! - **Gemma 3 4B**: Balanced performance for most use cases
//! - **Gemma 3 12B**: High quality reasoning
//! - **Gemma 3 27B**: Flagship model with best quality
//!
//! ## Recommended Settings
//! - Temperature: 0.7 (balanced)
//! - Top-P: 0.9
//! - Repetition Penalty: 1.1 (slight penalty to prevent loops)

use super::{ModelConfig, ModelFamily};
use crate::inference::PromptTemplate;
use crate::model::SamplingParams;

pub struct GemmaModelFamily;

impl ModelFamily for GemmaModelFamily {
    fn family_name(&self) -> &'static str {
        "Gemma"
    }
    
    fn models(&self) -> Vec<ModelConfig> {
        vec![
            // === Gemma 3 Series — Latest generation with multimodal support ===
            // Using unsloth GGUF repos which are known to be well-converted
            // Tokenizer is extracted directly from the GGUF file
            //
            // NOTE: Gemma models, especially smaller ones (1B, 4B), are prone to
            // repetitive output loops. We use higher repetition penalty (1.15-1.2)
            // to mitigate this while maintaining output quality.
            //
            // IMPORTANT: All models use unsloth repos for uniform debugging and
            // consistent GGUF conversion quality.
            
            // Gemma 3 1B - using unsloth for consistent quality
            ModelConfig::new(
                "Gemma 3 1B Instruct",
                "gemma3-1b",
                "unsloth/gemma-3-1b-it-GGUF",
                "unsloth/gemma-3-1b-it-GGUF",
                "gemma-3-1b-it-Q4_K_M.gguf",
                800,
                "1B",
                "Gemma 3 1B, ultra-fast inference",
                PromptTemplate::Gemma,
            ).with_sampling(SamplingParams {
                temperature: 0.0,  // Greedy sampling - fixes garbage token issue
                top_p: 1.0,        // Not used with temp=0
                top_k: 0,          // Not used with temp=0
                repetition_penalty: 1.2,  // Higher penalty for small model
                presence_penalty: 0.0,
            }),
            
            // Gemma 3 4B - using unsloth for consistent quality
            ModelConfig::new(
                "Gemma 3 4B Instruct",
                "gemma3-4b",
                "unsloth/gemma-3-4b-it-GGUF",
                "unsloth/gemma-3-4b-it-GGUF",
                "gemma-3-4b-it-Q4_K_M.gguf",
                2800,
                "4B",
                "Gemma 3 4B, balanced performance",
                PromptTemplate::Gemma,
            ).with_sampling(SamplingParams {
                temperature: 0.0,  // Greedy sampling - fixes garbage token issue
                top_p: 1.0,        // Not used with temp=0
                top_k: 0,          // Not used with temp=0
                repetition_penalty: 1.15,  // Moderate penalty for 4B model
                presence_penalty: 0.0,
            }),
            
            // Gemma 3 27B - using unsloth for consistent quality
            ModelConfig::new(
                "Gemma 3 27B Instruct",
                "gemma3-27b",
                "unsloth/gemma-3-27b-it-GGUF",
                "unsloth/gemma-3-27b-it-GGUF",
                "gemma-3-27b-it-Q4_K_M.gguf",
                16000,
                "27B",
                "Gemma 3 27B, flagship multimodal",
                PromptTemplate::Gemma,
            ).with_sampling(SamplingParams {
                temperature: 0.0,  // Greedy sampling - fixes garbage token issue
                top_p: 1.0,        // Not used with temp=0
                top_k: 0,          // Not used with temp=0
                repetition_penalty: 1.1,  // Standard penalty for flagship model
                presence_penalty: 0.0,
            }),
        ]
    }
}
