//! # Router Module — The Omnitrix
//!
//! Intercepts user prompts and automatically determines the optimal model
//! configuration based on intent classification. Designed to be "Potato PC" friendly
//! with <100MB baseline RAM.
//!
//! ## Components
//!
//! - **Reflex** — Lightweight logistic regression classifier (<1MB)
//! - **Scout** — Qwen2.5-0.5B bridge for ambiguous prompts
//! - **Swap** — mmap-based model hot-swapping with zero-copy semantics
//! - **GpuFence** — Unified memory fencing across CUDA/Metal/wgpu
//! - **Omnitrix** — Form switching handshake protocol for autopilot

pub mod reflex;
pub mod scout;
pub mod swap;
pub mod gpu_fence;
pub mod omnitrix;

// Re-export key types from omnitrix
pub use omnitrix::{Form, Omnitrix, OmnitrixConfig, HandshakeResult, FormStats, FormTransitionEvent};

use serde::{Deserialize, Serialize};

// ── Category Enum ────────────────────────────────────────────────────────────

/// The three broad categories a prompt can be classified into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Category {
    /// General conversation / Q&A
    Chat,
    /// Code generation, debugging, explanation
    Code,
    /// Tool use: web search, file operations, MCP calls
    Tool,
}

impl std::fmt::Display for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Category::Chat => write!(f, "CHAT"),
            Category::Code => write!(f, "CODE"),
            Category::Tool => write!(f, "TOOL"),
        }
    }
}

impl Category {
    /// Parse from a string token (case-insensitive).
    pub fn from_token(s: &str) -> Option<Self> {
        match s.trim().to_uppercase().as_str() {
            "CHAT" => Some(Category::Chat),
            "CODE" => Some(Category::Code),
            "TOOL" => Some(Category::Tool),
            _ => None,
        }
    }
}

// ── Router Decision ──────────────────────────────────────────────────────────

/// The result of prompt classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterDecision {
    /// Classified category
    pub category: Category,
    /// Recommended model ID for this category
    pub model_id: String,
    /// Confidence score (0.0 – 1.0)
    pub confidence: f32,
    /// Which classifier made the decision
    pub source: DecisionSource,
    /// Human-readable form name (e.g. "Coder Form", "Chat Form")
    pub form_name: String,
}

/// Which sub-system made the classification decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DecisionSource {
    /// The fast logistic regression classifier
    Reflex,
    /// The Qwen2.5-0.5B one-token classifier
    Scout,
    /// User-pinned override (no classification needed)
    Pinned,
}

// ── Router ───────────────────────────────────────────────────────────────────

/// The main Router struct that orchestrates prompt classification.
pub struct Router {
    /// The fast, lightweight classifier
    reflex: reflex::ReflexClassifier,
    /// Confidence threshold below which we escalate to Scout
    escalation_threshold: f32,
    /// Model mapping: category → preferred model ID
    model_map: std::collections::HashMap<Category, String>,
}

impl Router {
    /// Create a new Router with default model mappings.
    pub fn new() -> Self {
        let mut model_map = std::collections::HashMap::new();
        // Default mappings — can be overridden by crew assignments
        model_map.insert(Category::Chat, "qwen2.5-1.5b".to_string());
        model_map.insert(Category::Code, "qwen2.5-coder-3b".to_string());
        model_map.insert(Category::Tool, "qwen2.5-3b".to_string());

        Self {
            reflex: reflex::ReflexClassifier::new(),
            escalation_threshold: 0.7,
            model_map,
        }
    }

    /// Update model mapping for a specific category.
    pub fn set_model_for_category(&mut self, category: Category, model_id: String) {
        self.model_map.insert(category, model_id);
    }

    /// Classify a prompt and return a routing decision.
    ///
    /// 1. Try the fast Reflex classifier first
    /// 2. If confidence < threshold, escalate to Scout (if available)
    /// 3. Return the decision with recommended model
    pub fn classify(&self, prompt: &str) -> RouterDecision {
        // Step 1: Fast classification via Reflex
        let (category, confidence) = self.reflex.classify(prompt);

        tracing::info!(
            "[Router] Reflex classified '{}...' as {} (confidence: {:.3})",
            &prompt[..prompt.len().min(50)],
            category,
            confidence
        );

        if confidence >= self.escalation_threshold {
            // High confidence — use Reflex result directly
            let model_id = self.model_map
                .get(&category)
                .cloned()
                .unwrap_or_else(|| "qwen2.5-1.5b".to_string());

            return RouterDecision {
                form_name: category_to_form_name(category),
                category,
                model_id,
                confidence,
                source: DecisionSource::Reflex,
            };
        }

        // Step 2: Low confidence — would escalate to Scout here
        // For now, use the Reflex result with a note
        tracing::info!(
            "[Router] Confidence {:.3} below threshold {:.3}, would escalate to Scout",
            confidence,
            self.escalation_threshold
        );

        let model_id = self.model_map
            .get(&category)
            .cloned()
            .unwrap_or_else(|| "qwen2.5-1.5b".to_string());

        RouterDecision {
            form_name: category_to_form_name(category),
            category,
            model_id,
            confidence,
            source: DecisionSource::Reflex, // Would be Scout if available
        }
    }

    /// Create a pinned decision (user override, no classification).
    pub fn pinned_decision(model_id: &str, category: Category) -> RouterDecision {
        RouterDecision {
            category,
            model_id: model_id.to_string(),
            confidence: 1.0,
            source: DecisionSource::Pinned,
            form_name: category_to_form_name(category),
        }
    }
}

/// Convert a category to a human-friendly "form" name for the UI.
fn category_to_form_name(category: Category) -> String {
    match category {
        Category::Chat => "Chat Form".to_string(),
        Category::Code => "Coder Form".to_string(),
        Category::Tool => "Tool Form".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_router_classify_chat() {
        let router = Router::new();
        let decision = router.classify("Hello, how are you today?");
        assert_eq!(decision.category, Category::Chat);
    }

    #[test]
    fn test_router_classify_code() {
        let router = Router::new();
        let decision = router.classify("Write a Python function to sort a list using quicksort");
        assert_eq!(decision.category, Category::Code);
    }

    #[test]
    fn test_router_classify_tool() {
        let router = Router::new();
        let decision = router.classify("Search the web for latest AI news");
        assert_eq!(decision.category, Category::Tool);
    }

    #[test]
    fn test_category_from_token() {
        assert_eq!(Category::from_token("CHAT"), Some(Category::Chat));
        assert_eq!(Category::from_token("code"), Some(Category::Code));
        assert_eq!(Category::from_token("Tool"), Some(Category::Tool));
        assert_eq!(Category::from_token("invalid"), None);
    }

    #[test]
    fn test_pinned_decision() {
        let decision = Router::pinned_decision("custom-model", Category::Code);
        assert_eq!(decision.confidence, 1.0);
        assert_eq!(decision.model_id, "custom-model");
        matches!(decision.source, DecisionSource::Pinned);
    }
}
