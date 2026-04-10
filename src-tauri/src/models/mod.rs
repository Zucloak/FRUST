//! Model Configuration Module
//!
//! This module provides a modular, sustainable architecture for model configurations.
//! Each model family has its own configuration file, making it easy to:
//! - Add new models without affecting existing ones
//! - Debug model-specific issues in isolation
//! - Maintain backward compatibility as the engine evolves
//!
//! ## Architecture
//!
//! ```text
//! src/models/
//! ├── mod.rs           # This file - registry and common types
//! ├── qwen.rs          # Qwen 2.5/3.x family configurations
//! ├── gemma.rs         # Gemma 3 family configurations
//! ├── smollm.rs        # SmolLM family configurations
//! └── function_gemma.rs # Function-calling Gemma variants
//! ```
//!
//! ## Adding a New Model
//!
//! 1. Create a new file in this directory (e.g., `llama.rs`)
//! 2. Define the model entries using `ModelConfig::new()`
//! 3. Add the module to this file's imports
//! 4. Add the entries to `all_models()` function

use crate::model::SamplingParams;
use crate::inference::PromptTemplate;

mod qwen;
mod gemma;
mod smollm;
mod function_gemma;
mod gated_delta_net;

/// Re-export for convenience
pub use qwen::QwenModelFamily;
pub use gemma::GemmaModelFamily;
pub use smollm::SmolLMModelFamily;
pub use function_gemma::FunctionGemmaModelFamily;
pub use gated_delta_net::{GatedDeltaNetModelFamily, GatedDeltaNetConfig, GatedDeltaNetState};

/// Model configuration entry with all metadata needed for loading and inference.
///
/// This struct is designed to be self-contained - each model carries its own
/// configuration, including recommended sampling parameters.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelConfig {
    // === Identification ===
    /// Display name shown in UI
    pub name: String,
    /// Unique key used to identify this model (sent from frontend)
    pub id: String,
    
    // === HuggingFace Resources ===
    /// HF repo containing the tokenizer (original model)
    pub tokenizer_repo: String,
    /// HF repo containing the GGUF weights
    pub gguf_repo: String,
    /// Filename of the GGUF file within the repo
    pub gguf_file: String,
    
    // === Resource Requirements ===
    /// Approximate RAM usage in MB
    pub ram_mb: usize,
    /// Parameter count description
    pub params: String,
    
    // === UI/UX ===
    /// Short description
    pub description: String,
    /// Prompt template format for this model
    pub template: PromptTemplate,
    
    // === Model-Specific Defaults ===
    /// Model-specific default sampling parameters.
    /// If None, uses the global defaults from SamplingParams::default().
    /// 
    /// Use this to tune each model's behavior:
    /// - Smaller models may need lower temperature for coherence
    /// - Code models may benefit from lower repetition penalty
    /// - Creative models may want higher temperature
    #[serde(default)]
    pub default_sampling: Option<SamplingParams>,
}

impl ModelConfig {
    /// Create a new model configuration with required fields.
    /// Optional fields can be set using builder methods.
    pub fn new(
        name: impl Into<String>,
        id: impl Into<String>,
        tokenizer_repo: impl Into<String>,
        gguf_repo: impl Into<String>,
        gguf_file: impl Into<String>,
        ram_mb: usize,
        params: impl Into<String>,
        description: impl Into<String>,
        template: PromptTemplate,
    ) -> Self {
        Self {
            name: name.into(),
            id: id.into(),
            tokenizer_repo: tokenizer_repo.into(),
            gguf_repo: gguf_repo.into(),
            gguf_file: gguf_file.into(),
            ram_mb,
            params: params.into(),
            description: description.into(),
            template,
            default_sampling: None,
        }
    }
    
    /// Set model-specific sampling parameters.
    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.default_sampling = Some(sampling);
        self
    }
    
    /// Convert to the legacy ModelCatalogEntry format for backward compatibility.
    pub fn to_catalog_entry(&self) -> crate::inference::ModelCatalogEntry {
        crate::inference::ModelCatalogEntry {
            name: self.name.clone(),
            id: self.id.clone(),
            tokenizer_repo: self.tokenizer_repo.clone(),
            gguf_repo: self.gguf_repo.clone(),
            gguf_file: self.gguf_file.clone(),
            ram_mb: self.ram_mb,
            params: self.params.clone(),
            description: self.description.clone(),
            template: self.template,
            default_sampling: self.default_sampling.clone(),
        }
    }
}

/// Trait for model family modules.
/// Each model family implements this to provide its catalog of models.
pub trait ModelFamily {
    /// The family name (e.g., "Qwen", "Gemma")
    fn family_name(&self) -> &'static str;
    
    /// All models in this family
    fn models(&self) -> Vec<ModelConfig>;
}

/// Get all available models from all families.
/// This is the main entry point for the model catalog.
pub fn all_models() -> Vec<ModelConfig> {
    let mut models = Vec::new();
    
    // Add models from each family
    models.extend(QwenModelFamily.models());
    models.extend(GemmaModelFamily.models());
    models.extend(SmolLMModelFamily.models());
    models.extend(FunctionGemmaModelFamily.models());
    
    models
}

/// Get the model catalog in the legacy format.
/// This provides backward compatibility with existing code.
pub fn model_catalog() -> Vec<crate::inference::ModelCatalogEntry> {
    all_models()
        .into_iter()
        .map(|m| m.to_catalog_entry())
        .collect()
}

/// Find a model by ID.
pub fn find_model(id: &str) -> Option<ModelConfig> {
    all_models().into_iter().find(|m| m.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_all_models_have_unique_ids() {
        let models = all_models();
        let mut ids = std::collections::HashSet::new();
        for model in &models {
            assert!(ids.insert(&model.id), "Duplicate model ID: {}", model.id);
        }
    }
    
    #[test]
    fn test_find_model() {
        assert!(find_model("qwen2.5-1.5b").is_some());
        assert!(find_model("nonexistent").is_none());
    }
}
