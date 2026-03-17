//! SmolLM Model Family Configuration
//!
//! SmolLM2 is a series of small language models from Hugging Face designed
//! for ultra-fast inference on edge devices.
//!
//! ## Model Variants
//! - **SmolLM2 360M**: Tiny and instant, great for testing and simple tasks
//!
//! ## Recommended Settings
//! - Temperature: 0.7 (balanced)
//! - Top-P: 0.9
//! - Repetition Penalty: 1.1 (slight penalty to prevent loops)

use super::{ModelConfig, ModelFamily};
use crate::inference::PromptTemplate;

pub struct SmolLMModelFamily;

impl ModelFamily for SmolLMModelFamily {
    fn family_name(&self) -> &'static str {
        "SmolLM"
    }
    
    fn models(&self) -> Vec<ModelConfig> {
        vec![
            ModelConfig::new(
                "SmolLM2 360M Instruct",
                "smollm2-360m",
                "HuggingFaceTB/SmolLM2-360M-Instruct",
                "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
                "smollm2-360m-instruct-q8_0.gguf",
                250,
                "360M",
                "Tiny & instant, great for testing",
                PromptTemplate::ChatML,
            ),
        ]
    }
}
