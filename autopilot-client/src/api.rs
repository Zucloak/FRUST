//! # API Client for Autopilot Server
//!
//! HTTP client for communicating with the desktop FRUST server through
//! the Cloudflare Tunnel.

use gloo_net::http::{Request, RequestBuilder, Response};
use serde::{Deserialize, Serialize};

/// API error type
#[derive(Debug, Clone)]
pub struct ApiError {
    pub message: String,
    pub status: Option<u16>,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "API Error: {}", self.message)
    }
}

/// Prompt request matching the server's expected format
#[derive(Debug, Clone, Serialize)]
pub struct PromptRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_history: Option<Vec<ConversationMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingParams>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConversationMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SamplingParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
}

/// Prompt response from the server
#[derive(Debug, Clone, Deserialize)]
pub struct PromptResponse {
    pub response: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tokens_generated: Option<usize>,
    #[serde(default)]
    pub tokens_per_second: Option<f64>,
}

/// Server status response
#[derive(Debug, Clone, Deserialize)]
pub struct ServerStatus {
    pub model_loaded: bool,
    pub model_name: Option<String>,
    pub uptime_secs: Option<f64>,
}

/// API client for the Autopilot server
pub struct AutopilotApi {
    base_url: String,
    api_key: String,
}

impl AutopilotApi {
    pub fn new(base_url: String, api_key: String) -> Self {
        Self { base_url, api_key }
    }
    
    /// Check server health
    pub async fn health_check(&self) -> Result<bool, ApiError> {
        let url = format!("{}/api/health", self.base_url);
        
        let response = Request::get(&url)
            .header("Authorization", &format!("Bearer {}", self.api_key))
            .send()
            .await
            .map_err(|e| ApiError {
                message: format!("Network error: {}", e),
                status: None,
            })?;
        
        Ok(response.ok())
    }
    
    /// Get server status
    pub async fn get_status(&self) -> Result<ServerStatus, ApiError> {
        let url = format!("{}/api/status", self.base_url);
        
        let response = Request::get(&url)
            .header("Authorization", &format!("Bearer {}", self.api_key))
            .send()
            .await
            .map_err(|e| ApiError {
                message: format!("Network error: {}", e),
                status: None,
            })?;
        
        if !response.ok() {
            return Err(ApiError {
                message: "Server returned error".to_string(),
                status: Some(response.status()),
            });
        }
        
        response.json().await.map_err(|e| ApiError {
            message: format!("JSON parse error: {}", e),
            status: None,
        })
    }
    
    /// Send a prompt and get a response
    pub async fn send_prompt(&self, request: PromptRequest) -> Result<PromptResponse, ApiError> {
        let url = format!("{}/api/prompt", self.base_url);
        
        let body = serde_json::to_string(&request).map_err(|e| ApiError {
            message: format!("Serialization error: {}", e),
            status: None,
        })?;
        
        let response = Request::post(&url)
            .header("Authorization", &format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .body(&body)
            .map_err(|e| ApiError {
                message: format!("Request error: {}", e),
                status: None,
            })?
            .send()
            .await
            .map_err(|e| ApiError {
                message: format!("Network error: {}", e),
                status: None,
            })?;
        
        if !response.ok() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ApiError {
                message: error_text,
                status: Some(status),
            });
        }
        
        response.json().await.map_err(|e| ApiError {
            message: format!("JSON parse error: {}", e),
            status: None,
        })
    }
    
    /// Send a prompt and stream the response
    /// Returns the full response text after streaming completes
    pub async fn send_prompt_streaming(
        &self,
        request: PromptRequest,
        on_chunk: impl Fn(&str) + 'static,
    ) -> Result<PromptResponse, ApiError> {
        // For now, use non-streaming since gloo-net doesn't support streaming well
        // In a production app, you'd use fetch with ReadableStream
        let result = self.send_prompt(request).await?;
        on_chunk(&result.response);
        Ok(result)
    }
}

/// Parse QR code URL to extract connection info
/// QR code format: https://pages.dev/?tunnel=...&key=...
pub fn parse_qr_url(url: &str) -> Option<(String, String)> {
    let url = web_sys::Url::new(url).ok()?;
    
    let params = url.search_params();
    let tunnel_url = params.get("tunnel")?;
    let api_key = params.get("key")?;
    
    Some((tunnel_url, api_key))
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_parse_qr_url() {
        let url = "https://my-app.pages.dev/?tunnel=https://abc.trycloudflare.com&key=frust_abc123";
        let result = parse_qr_url(url);
        assert!(result.is_some());
        let (tunnel, key) = result.unwrap();
        assert_eq!(tunnel, "https://abc.trycloudflare.com");
        assert_eq!(key, "frust_abc123");
    }
}
