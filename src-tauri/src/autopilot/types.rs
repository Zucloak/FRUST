//! # Shared Types for Autopilot Remote Access
//!
//! These types are shared between:
//! - The Axum local server (desktop backend)
//! - The Leptos mobile client (phone frontend)
//!
//! For the mobile client, these types should be copied or shared via a common crate.

use serde::{Deserialize, Serialize};

/// Request payload sent from the mobile client to trigger AI inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptRequest {
    /// The user's prompt text to send to the AI.
    pub prompt: String,
    
    /// Optional conversation ID for multi-turn conversations.
    /// If provided, the server may use this to maintain context.
    #[serde(default)]
    pub conversation_id: Option<String>,
    
    /// Optional system prompt override.
    /// If provided, this replaces the default system prompt.
    #[serde(default)]
    pub system_prompt: Option<String>,
    
    /// Optional sampling parameters override.
    #[serde(default)]
    pub sampling_params: Option<SamplingParamsOverride>,
}

/// Optional sampling parameters that can be overridden per-request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParamsOverride {
    /// Temperature for sampling (higher = more random).
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    
    /// Top-p (nucleus) sampling threshold.
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    
    /// Maximum tokens to generate.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    
    /// Repetition penalty.
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f64,
}

fn default_temperature() -> f64 { 0.7 }
fn default_top_p() -> f64 { 0.9 }
fn default_max_tokens() -> usize { 512 }
fn default_repeat_penalty() -> f64 { 1.1 }

impl Default for SamplingParamsOverride {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            top_p: default_top_p(),
            max_tokens: default_max_tokens(),
            repeat_penalty: default_repeat_penalty(),
        }
    }
}

/// Response payload returned from the server after inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptResponse {
    /// The generated text response.
    pub response: String,
    
    /// Number of tokens generated.
    pub tokens_generated: usize,
    
    /// Time taken for inference in milliseconds.
    pub inference_time_ms: u64,
    
    /// Conversation ID for follow-up requests.
    pub conversation_id: Option<String>,
    
    /// Model ID that was used for inference.
    pub model_id: String,
}

/// Error response when something goes wrong.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    /// Error message.
    pub error: String,
    
    /// Error code for programmatic handling.
    pub code: ErrorCode,
}

/// Error codes for the API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// Authentication failed (invalid or missing API key).
    Unauthorized,
    /// No model is loaded on the server.
    NoModelLoaded,
    /// Invalid request payload.
    InvalidRequest,
    /// Generation failed.
    GenerationFailed,
    /// Server is busy (another generation in progress).
    ServerBusy,
    /// Internal server error.
    InternalError,
}

/// Configuration for the Autopilot feature.
/// Stored persistently and used to configure the tunnel and server.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AutopilotConfig {
    /// Cloudflare Tunnel Token (from Cloudflare Zero Trust dashboard).
    pub tunnel_token: String,
    
    /// Secret API key for Bearer Token authentication.
    /// This must be provided by the user and kept secret.
    pub api_key: String,
    
    /// Local port for the Axum server (default: 3030).
    #[serde(default = "default_port")]
    pub port: u16,
    
    /// Whether Autopilot is currently enabled.
    #[serde(default)]
    pub enabled: bool,
}

fn default_port() -> u16 { 3030 }

/// Current status of the Autopilot system.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutopilotStatus {
    /// Whether the tunnel is currently running.
    pub tunnel_running: bool,
    
    /// Whether the local API server is running.
    pub server_running: bool,
    
    /// The public URL of the tunnel (if available).
    pub tunnel_url: Option<String>,
    
    /// Error message if something failed.
    pub error: Option<String>,
    
    /// Port the server is listening on.
    pub port: u16,
}

impl Default for AutopilotStatus {
    fn default() -> Self {
        Self {
            tunnel_running: false,
            server_running: false,
            tunnel_url: None,
            error: None,
            port: 3030,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prompt_request_serialization() {
        let request = PromptRequest {
            prompt: "Hello, world!".to_string(),
            conversation_id: Some("conv-123".to_string()),
            system_prompt: None,
            sampling_params: Some(SamplingParamsOverride {
                temperature: 0.8,
                top_p: 0.95,
                max_tokens: 256,
                repeat_penalty: 1.2,
            }),
        };
        
        let json = serde_json::to_string(&request).unwrap();
        let parsed: PromptRequest = serde_json::from_str(&json).unwrap();
        
        assert_eq!(request.prompt, parsed.prompt);
        assert_eq!(request.conversation_id, parsed.conversation_id);
    }

    #[test]
    fn test_prompt_response_serialization() {
        let response = PromptResponse {
            response: "Hello! How can I help you?".to_string(),
            tokens_generated: 42,
            inference_time_ms: 1234,
            conversation_id: Some("conv-123".to_string()),
            model_id: "Qwen/Qwen2.5-3B-Instruct-GGUF".to_string(),
        };
        
        let json = serde_json::to_string(&response).unwrap();
        let parsed: PromptResponse = serde_json::from_str(&json).unwrap();
        
        assert_eq!(response.response, parsed.response);
        assert_eq!(response.tokens_generated, parsed.tokens_generated);
    }
}
