//! # The Scout — Qwen2.5-0.5B One-Token Classifier Bridge
//!
//! When the Reflex classifier has low confidence (<0.7), the Scout
//! loads Qwen2.5-0.5B as a one-token classifier to disambiguate.
//!
//! ## Design
//!
//! - Uses the existing model loading infrastructure
//! - Prompts: `"Classify this prompt into CHAT, CODE, or TOOL:\n{prompt}\nCategory:"`
//! - Constrains decoding to a single token from the valid set
//! - Loads on-demand, unloads after classification to stay within 100MB baseline
//!
//! ## Memory Budget
//!
//! Qwen2.5-0.5B quantized (Q4_0) ≈ 350MB on disk, ~400MB in VRAM
//! Since it's loaded on-demand and unloaded after, it doesn't count toward
//! the 100MB baseline.

use super::{Category, DecisionSource, RouterDecision};

/// The Scout classifier bridge configuration.
pub struct ScoutConfig {
    /// Model ID for the scout model
    pub model_id: String,
    /// Maximum tokens to generate (should be 1 for classification)
    pub max_tokens: usize,
}

impl Default for ScoutConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen2.5-0.5b".to_string(),
            max_tokens: 1,
        }
    }
}

/// The Scout classifier that bridges to a small LLM for disambiguation.
pub struct Scout {
    config: ScoutConfig,
}

impl Scout {
    /// Create a new Scout with default configuration.
    pub fn new() -> Self {
        Self {
            config: ScoutConfig::default(),
        }
    }

    /// Create a Scout with custom configuration.
    pub fn with_config(config: ScoutConfig) -> Self {
        Self { config }
    }

    /// Build the classification prompt for the scout model.
    pub fn build_prompt(&self, user_prompt: &str) -> String {
        format!(
            "Classify this user prompt into exactly one category.\n\
             Categories: CHAT (general conversation), CODE (programming), TOOL (web search, files, tools)\n\
             \n\
             User prompt: \"{}\"\n\
             \n\
             Category:",
            user_prompt
        )
    }

    /// Parse the scout model's output token into a Category.
    pub fn parse_response(&self, response: &str) -> Option<Category> {
        let trimmed = response.trim().to_uppercase();
        
        // Try exact match first
        if let Some(cat) = Category::from_token(&trimmed) {
            return Some(cat);
        }

        // Try prefix match (model might output "CHAT." or "CODE\n")
        if trimmed.starts_with("CHAT") { return Some(Category::Chat); }
        if trimmed.starts_with("CODE") { return Some(Category::Code); }
        if trimmed.starts_with("TOOL") { return Some(Category::Tool); }

        // Try contains match as last resort
        if trimmed.contains("CHAT") { return Some(Category::Chat); }
        if trimmed.contains("CODE") { return Some(Category::Code); }
        if trimmed.contains("TOOL") { return Some(Category::Tool); }

        tracing::warn!("[Scout] Could not parse response: '{}'", response);
        None
    }

    /// Create a RouterDecision from a scout classification.
    pub fn make_decision(
        &self,
        category: Category,
        model_map: &std::collections::HashMap<Category, String>,
    ) -> RouterDecision {
        let model_id = model_map
            .get(&category)
            .cloned()
            .unwrap_or_else(|| "qwen2.5-1.5b".to_string());

        RouterDecision {
            category,
            model_id,
            confidence: 0.85, // Scout decisions are reasonably confident
            source: DecisionSource::Scout,
            form_name: super::category_to_form_name(category),
        }
    }

    /// Get the scout model ID.
    pub fn model_id(&self) -> &str {
        &self.config.model_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_prompt() {
        let scout = Scout::new();
        let prompt = scout.build_prompt("Hello, how are you?");
        assert!(prompt.contains("Hello, how are you?"));
        assert!(prompt.contains("Category:"));
        assert!(prompt.contains("CHAT"));
        assert!(prompt.contains("CODE"));
        assert!(prompt.contains("TOOL"));
    }

    #[test]
    fn test_parse_response() {
        let scout = Scout::new();
        
        assert_eq!(scout.parse_response("CHAT"), Some(Category::Chat));
        assert_eq!(scout.parse_response(" code "), Some(Category::Code));
        assert_eq!(scout.parse_response("TOOL."), Some(Category::Tool));
        assert_eq!(scout.parse_response("CHAT\n"), Some(Category::Chat));
        assert_eq!(scout.parse_response("The category is CODE"), Some(Category::Code));
        assert_eq!(scout.parse_response("xyz"), None);
    }

    #[test]
    fn test_make_decision() {
        let scout = Scout::new();
        let mut model_map = std::collections::HashMap::new();
        model_map.insert(Category::Code, "qwen2.5-coder-3b".to_string());

        let decision = scout.make_decision(Category::Code, &model_map);
        assert_eq!(decision.category, Category::Code);
        assert_eq!(decision.model_id, "qwen2.5-coder-3b");
        assert_eq!(decision.confidence, 0.85);
    }
}
