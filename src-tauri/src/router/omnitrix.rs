//! # Omnitrix Handshake - Form Switching System
//!
//! The Omnitrix is the autopilot logic that handles automatic form switching
//! based on user intent and system state. Named after the device from Ben 10
//! that allows transformation into different forms.
//!
//! ## Forms
//!
//! - **Chat Form** - General conversation and Q&A
//! - **Coder Form** - Code generation, debugging, and explanation
//! - **Tool Form** - Web search, file operations, MCP calls
//! - **Crawler Form** - Research and knowledge acquisition
//!
//! ## Handshake Protocol
//!
//! 1. User sends a prompt
//! 2. Router classifies the intent
//! 3. Omnitrix evaluates if a form switch is needed
//! 4. If switch is beneficial, handshake is initiated
//! 5. Resources are swapped, form is activated
//! 6. Response is generated in the new form

use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::collections::HashMap;
use tokio::sync::RwLock;
use std::time::{Duration, Instant};

use super::{Category, RouterDecision, DecisionSource};

/// Represents the different forms the Omnitrix can switch to
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Form {
    /// General conversation and Q&A
    Chat,
    /// Code generation, debugging, explanation
    Coder,
    /// Tool use: web search, file operations, MCP calls
    Tool,
    /// Research and knowledge acquisition (Mastery System)
    Crawler,
}

impl std::fmt::Display for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Form::Chat => write!(f, "Chat Form"),
            Form::Coder => write!(f, "Coder Form"),
            Form::Tool => write!(f, "Tool Form"),
            Form::Crawler => write!(f, "Crawler Form"),
        }
    }
}

impl From<Category> for Form {
    fn from(category: Category) -> Self {
        match category {
            Category::Chat => Form::Chat,
            Category::Code => Form::Coder,
            Category::Tool => Form::Tool,
        }
    }
}

/// The result of a handshake attempt
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HandshakeResult {
    /// Form switch was successful
    Switched {
        from: Form,
        to: Form,
        model_id: String,
        switch_time_ms: u64,
    },
    /// Already in the correct form
    AlreadyActive(Form),
    /// Switch was rejected due to constraints
    Rejected {
        reason: String,
        current_form: Form,
    },
    /// Switch is pending (async operation)
    Pending {
        target_form: Form,
        estimated_time_ms: u64,
    },
}

/// Configuration for the Omnitrix
#[derive(Debug, Clone)]
pub struct OmnitrixConfig {
    /// Minimum time between form switches (prevents thrashing)
    pub min_switch_interval: Duration,
    /// Whether to allow automatic form switching
    pub auto_switch_enabled: bool,
    /// Confidence threshold for automatic switching
    pub auto_switch_threshold: f32,
    /// Whether to prefer staying in current form (hysteresis)
    pub form_stickiness: f32,
    /// Maximum memory overhead allowed for form switch
    pub max_memory_overhead_mb: u64,
}

impl Default for OmnitrixConfig {
    fn default() -> Self {
        Self {
            min_switch_interval: Duration::from_secs(2),
            auto_switch_enabled: true,
            auto_switch_threshold: 0.75,
            form_stickiness: 0.1,
            max_memory_overhead_mb: 500,
        }
    }
}

/// State for tracking form usage and transitions
#[derive(Debug, Clone)]
pub struct FormState {
    /// Currently active form
    pub active_form: Form,
    /// Model ID currently loaded
    pub active_model: Option<String>,
    /// Time of last form switch
    pub last_switch: Instant,
    /// Number of switches per form (for analytics)
    pub switch_counts: HashMap<Form, u64>,
    /// Total time spent in each form
    pub form_time: HashMap<Form, Duration>,
    /// Form entry time
    pub form_entered_at: Instant,
}

impl Default for FormState {
    fn default() -> Self {
        Self {
            active_form: Form::Chat,
            active_model: None,
            last_switch: Instant::now(),
            switch_counts: HashMap::new(),
            form_time: HashMap::new(),
            form_entered_at: Instant::now(),
        }
    }
}

/// Event emitted when a form transition occurs
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormTransitionEvent {
    /// Timestamp of the transition
    pub timestamp: u64,
    /// Form transitioned from
    pub from: Form,
    /// Form transitioned to
    pub to: Form,
    /// Model that was loaded
    pub model_id: String,
    /// Time taken for the switch
    pub switch_time_ms: u64,
    /// What triggered the switch
    pub trigger: TransitionTrigger,
}

/// What triggered a form transition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TransitionTrigger {
    /// Automatic classification by router
    AutoClassified { confidence: f32 },
    /// Explicit user request
    UserRequest,
    /// System optimization (e.g., memory pressure)
    SystemOptimization { reason: String },
    /// Mastery system triggered research
    MasteryResearch { topic: String },
}

/// The Omnitrix - manages form switching and handshakes
pub struct Omnitrix {
    /// Configuration
    config: OmnitrixConfig,
    /// Current state
    state: Arc<RwLock<FormState>>,
    /// Model mapping per form
    model_map: HashMap<Form, String>,
    /// Transition history (last N transitions)
    transition_history: Arc<RwLock<Vec<FormTransitionEvent>>>,
    /// Callbacks for form transitions
    on_transition: Option<Arc<dyn Fn(&FormTransitionEvent) + Send + Sync>>,
}

impl Omnitrix {
    /// Create a new Omnitrix with default configuration
    pub fn new() -> Self {
        Self::with_config(OmnitrixConfig::default())
    }

    /// Create a new Omnitrix with custom configuration
    pub fn with_config(config: OmnitrixConfig) -> Self {
        let mut model_map = HashMap::new();
        model_map.insert(Form::Chat, "qwen2.5-1.5b".to_string());
        model_map.insert(Form::Coder, "qwen2.5-coder-3b".to_string());
        model_map.insert(Form::Tool, "qwen2.5-3b".to_string());
        model_map.insert(Form::Crawler, "qwen2.5-1.5b".to_string());

        Self {
            config,
            state: Arc::new(RwLock::new(FormState::default())),
            model_map,
            transition_history: Arc::new(RwLock::new(Vec::new())),
            on_transition: None,
        }
    }

    /// Set the model for a specific form
    pub fn set_model_for_form(&mut self, form: Form, model_id: String) {
        self.model_map.insert(form, model_id);
    }

    /// Set a callback for form transitions
    pub fn on_transition<F: Fn(&FormTransitionEvent) + Send + Sync + 'static>(&mut self, callback: F) {
        self.on_transition = Some(Arc::new(callback));
    }

    /// Get the currently active form
    pub async fn active_form(&self) -> Form {
        self.state.read().await.active_form
    }

    /// Get the currently active model
    pub async fn active_model(&self) -> Option<String> {
        self.state.read().await.active_model.clone()
    }

    /// Evaluate a router decision and determine if a form switch is needed
    pub async fn evaluate(&self, decision: &RouterDecision) -> HandshakeResult {
        let target_form = Form::from(decision.category);
        let state = self.state.read().await;

        // Check if we're already in the correct form
        if state.active_form == target_form {
            return HandshakeResult::AlreadyActive(target_form);
        }

        // Check minimum switch interval
        let time_since_last = state.last_switch.elapsed();
        if time_since_last < self.config.min_switch_interval {
            return HandshakeResult::Rejected {
                reason: format!(
                    "Minimum switch interval not elapsed ({:?} remaining)",
                    self.config.min_switch_interval - time_since_last
                ),
                current_form: state.active_form,
            };
        }

        // Check confidence threshold for auto-switching
        if self.config.auto_switch_enabled {
            let effective_threshold = self.config.auto_switch_threshold - self.config.form_stickiness;
            if decision.confidence < effective_threshold {
                return HandshakeResult::Rejected {
                    reason: format!(
                        "Confidence too low for auto-switch ({:.2} < {:.2})",
                        decision.confidence, effective_threshold
                    ),
                    current_form: state.active_form,
                };
            }
        } else {
            return HandshakeResult::Rejected {
                reason: "Auto-switching is disabled".to_string(),
                current_form: state.active_form,
            };
        }

        // Switch is viable
        let model_id = self.model_map
            .get(&target_form)
            .cloned()
            .unwrap_or_else(|| "qwen2.5-1.5b".to_string());

        drop(state);

        // Perform the handshake
        self.perform_handshake(target_form, model_id, decision.confidence).await
    }

    /// Request a form switch explicitly (user-initiated)
    pub async fn request_switch(&self, target_form: Form) -> HandshakeResult {
        let state = self.state.read().await;

        if state.active_form == target_form {
            return HandshakeResult::AlreadyActive(target_form);
        }

        let model_id = self.model_map
            .get(&target_form)
            .cloned()
            .unwrap_or_else(|| "qwen2.5-1.5b".to_string());

        drop(state);

        self.perform_handshake(target_form, model_id, 1.0).await
    }

    /// Perform the actual form switch
    async fn perform_handshake(
        &self,
        target_form: Form,
        model_id: String,
        confidence: f32,
    ) -> HandshakeResult {
        let start = Instant::now();
        
        // Update state
        let mut state = self.state.write().await;
        let from = state.active_form;
        
        // Record time spent in previous form
        let time_in_form = state.form_entered_at.elapsed();
        *state.form_time.entry(from).or_insert(Duration::ZERO) += time_in_form;
        
        // Update active form
        state.active_form = target_form;
        state.active_model = Some(model_id.clone());
        state.last_switch = Instant::now();
        state.form_entered_at = Instant::now();
        *state.switch_counts.entry(target_form).or_insert(0) += 1;

        let switch_time_ms = start.elapsed().as_millis() as u64;

        // Create transition event
        let event = FormTransitionEvent {
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            from,
            to: target_form,
            model_id: model_id.clone(),
            switch_time_ms,
            trigger: TransitionTrigger::AutoClassified { confidence },
        };

        // Record in history
        let mut history = self.transition_history.write().await;
        history.push(event.clone());
        // Keep only last 100 transitions
        if history.len() > 100 {
            history.remove(0);
        }

        // Call callback if set
        if let Some(callback) = &self.on_transition {
            callback(&event);
        }

        HandshakeResult::Switched {
            from,
            to: target_form,
            model_id,
            switch_time_ms,
        }
    }

    /// Get transition history
    pub async fn get_history(&self) -> Vec<FormTransitionEvent> {
        self.transition_history.read().await.clone()
    }

    /// Get form statistics
    pub async fn get_stats(&self) -> FormStats {
        let state = self.state.read().await;
        FormStats {
            active_form: state.active_form,
            total_switches: state.switch_counts.values().sum(),
            switches_by_form: state.switch_counts.clone(),
            time_by_form: state.form_time.clone(),
            current_form_duration: state.form_entered_at.elapsed(),
        }
    }

    /// Enable or disable auto-switching
    pub fn set_auto_switch(&mut self, enabled: bool) {
        self.config.auto_switch_enabled = enabled;
    }

    /// Check if auto-switching is enabled
    pub fn is_auto_switch_enabled(&self) -> bool {
        self.config.auto_switch_enabled
    }
}

impl Default for Omnitrix {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about form usage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormStats {
    /// Currently active form
    pub active_form: Form,
    /// Total number of form switches
    pub total_switches: u64,
    /// Switches per form
    pub switches_by_form: HashMap<Form, u64>,
    /// Time spent in each form
    pub time_by_form: HashMap<Form, Duration>,
    /// How long we've been in the current form
    pub current_form_duration: Duration,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_omnitrix_creation() {
        let omnitrix = Omnitrix::new();
        assert_eq!(omnitrix.active_form().await, Form::Chat);
    }

    #[tokio::test]
    async fn test_form_switch() {
        let omnitrix = Omnitrix::new();
        
        let decision = RouterDecision {
            category: Category::Code,
            model_id: "qwen2.5-coder-3b".to_string(),
            confidence: 0.9,
            source: DecisionSource::Reflex,
            form_name: "Coder Form".to_string(),
        };

        let result = omnitrix.evaluate(&decision).await;
        
        match result {
            HandshakeResult::Switched { to, .. } => {
                assert_eq!(to, Form::Coder);
            }
            _ => panic!("Expected Switched result"),
        }
    }

    #[tokio::test]
    async fn test_already_active() {
        let omnitrix = Omnitrix::new();
        
        let decision = RouterDecision {
            category: Category::Chat,
            model_id: "qwen2.5-1.5b".to_string(),
            confidence: 0.9,
            source: DecisionSource::Reflex,
            form_name: "Chat Form".to_string(),
        };

        let result = omnitrix.evaluate(&decision).await;
        
        match result {
            HandshakeResult::AlreadyActive(form) => {
                assert_eq!(form, Form::Chat);
            }
            _ => panic!("Expected AlreadyActive result"),
        }
    }

    #[tokio::test]
    async fn test_low_confidence_rejection() {
        let omnitrix = Omnitrix::new();
        
        let decision = RouterDecision {
            category: Category::Code,
            model_id: "qwen2.5-coder-3b".to_string(),
            confidence: 0.5, // Below threshold
            source: DecisionSource::Reflex,
            form_name: "Coder Form".to_string(),
        };

        let result = omnitrix.evaluate(&decision).await;
        
        match result {
            HandshakeResult::Rejected { .. } => {}
            _ => panic!("Expected Rejected result due to low confidence"),
        }
    }

    #[tokio::test]
    async fn test_stats() {
        let omnitrix = Omnitrix::new();
        
        // Perform a switch
        let decision = RouterDecision {
            category: Category::Code,
            model_id: "qwen2.5-coder-3b".to_string(),
            confidence: 0.9,
            source: DecisionSource::Reflex,
            form_name: "Coder Form".to_string(),
        };
        omnitrix.evaluate(&decision).await;

        let stats = omnitrix.get_stats().await;
        assert_eq!(stats.active_form, Form::Coder);
        assert!(stats.total_switches >= 1);
    }
}
