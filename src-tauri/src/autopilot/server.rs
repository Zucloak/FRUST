//! # Autopilot API Server
//!
//! A lightweight Axum web server that runs on localhost and handles
//! incoming requests from the Cloudflare tunnel.
//!
//! ## Endpoints
//! - `POST /api/prompt` - Submit a prompt for inference
//! - `GET /api/health` - Health check endpoint
//! - `GET /api/status` - Get server status
//! - `POST /api/tools/execute` - Execute Open Claw tool calls
//! - `GET /api/tools/list` - List available tools
//!
//! ## Authentication
//! All endpoints require Bearer Token authentication via the `Authorization` header.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Json},
    routing::{get, post},
    Router,
};
use axum_extra::{
    headers::{authorization::Bearer, Authorization},
    TypedHeader,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::oneshot;
use tower_http::cors::CorsLayer;

use super::types::{PromptRequest, PromptResponse, ErrorResponse, ErrorCode};
use crate::os_agent::{ToolCall, ToolResponse, ToolRegistry, ToolSchema};

/// The Autopilot API server state.
pub struct AutopilotServer {
    /// The port the server listens on.
    pub port: u16,
    
    /// The API key for Bearer Token authentication.
    api_key: String,
    
    /// Shutdown signal sender.
    shutdown_tx: std::sync::Mutex<Option<oneshot::Sender<()>>>,
    
    /// Whether the server is running.
    running: std::sync::atomic::AtomicBool,
}

impl AutopilotServer {
    /// Create a new Autopilot server.
    pub fn new(port: u16, api_key: String) -> Self {
        Self {
            port,
            api_key,
            shutdown_tx: std::sync::Mutex::new(None),
            running: std::sync::atomic::AtomicBool::new(false),
        }
    }
    
    /// Start the server in the background.
    /// 
    /// This spawns the server on a Tokio async runtime.
    /// Call `stop()` to shut it down.
    pub async fn start(&self, model_state: Arc<crate::state::ModelState>) -> Result<(), String> {
        // Check if already running
        if self.running.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("Server is already running".into());
        }
        
        let api_key = self.api_key.clone();
        let port = self.port;
        
        // Create the router with routes
        let app = Router::new()
            .route("/api/health", get(health_handler))
            .route("/api/status", get(status_handler))
            .route("/api/prompt", post(prompt_handler))
            .route("/api/tools/list", get(tools_list_handler))
            .route("/api/tools/execute", post(tools_execute_handler))
            .layer(
                CorsLayer::new()
                    .allow_origin(tower_http::cors::Any)
                    .allow_methods(tower_http::cors::Any)
                    .allow_headers(tower_http::cors::Any)
            )
            .with_state(AppState {
                model_state,
                api_key,
            });
        
        // Create shutdown channel
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        
        // Store the shutdown sender
        {
            let mut guard = self.shutdown_tx.lock()
                .map_err(|_| "Failed to acquire lock")?;
            *guard = Some(shutdown_tx);
        }
        
        // Mark as running
        self.running.store(true, std::sync::atomic::Ordering::SeqCst);
        
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| format!("Failed to bind to port {}: {}", port, e))?;
        
        tracing::info!("Autopilot API server listening on {}", addr);
        
        // Spawn the server
        let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let running_clone = running.clone();
        tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                    tracing::info!("Autopilot server shutting down");
                })
                .await
                .ok();
            
            running_clone.store(false, std::sync::atomic::Ordering::SeqCst);
        });
        
        Ok(())
    }
    
    /// Stop the server.
    pub fn stop(&self) -> Result<(), String> {
        let mut guard = self.shutdown_tx.lock()
            .map_err(|_| "Failed to acquire lock")?;
        
        if let Some(tx) = guard.take() {
            let _ = tx.send(());
            tracing::info!("Sent shutdown signal to Autopilot server");
        }
        
        self.running.store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    
    /// Check if the server is running.
    pub fn is_running(&self) -> bool {
        self.running.load(std::sync::atomic::Ordering::SeqCst)
    }
    
    /// Get the port the server is listening on.
    pub fn port(&self) -> u16 {
        self.port
    }
}

/// Application state shared across handlers.
#[derive(Clone)]
pub struct AppState {
    /// Reference to the model state for inference.
    pub model_state: Arc<crate::state::ModelState>,
    
    /// API key for authentication.
    pub api_key: String,
}

/// Check authorization header and return error if invalid.
fn check_auth(
    auth: &Authorization<Bearer>,
    api_key: &str,
) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    if auth.token() != api_key {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Invalid or missing API key".into(),
                code: ErrorCode::Unauthorized,
            }),
        ));
    }
    Ok(())
}

/// Health check endpoint.
async fn health_handler() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "frust-autopilot",
    }))
}

/// Status endpoint - returns information about the server and model.
async fn status_handler(
    State(state): State<AppState>,
    TypedHeader(auth): TypedHeader<Authorization<Bearer>>,
) -> Result<impl IntoResponse, (StatusCode, Json<ErrorResponse>)> {
    check_auth(&auth, &state.api_key)?;
    
    let model_loaded = state.model_state.is_loaded();
    let stats = state.model_state.system_stats();
    
    Ok(Json(json!({
        "status": "ok",
        "model_loaded": model_loaded,
        "ram_used_gb": stats.ram_used_mb / 1024.0,
        "ram_total_gb": stats.ram_total_mb / 1024.0,
    })))
}

/// Prompt endpoint - handles inference requests.
async fn prompt_handler(
    State(state): State<AppState>,
    TypedHeader(auth): TypedHeader<Authorization<Bearer>>,
    Json(request): Json<PromptRequest>,
) -> Result<impl IntoResponse, (StatusCode, Json<ErrorResponse>)> {
    check_auth(&auth, &state.api_key)?;
    
    let start_time = Instant::now();
    
    // Check if model is loaded
    if !state.model_state.is_loaded() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "No model is loaded on the server".into(),
                code: ErrorCode::NoModelLoaded,
            }),
        ));
    }
    
    // Validate prompt
    if request.prompt.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Prompt cannot be empty".into(),
                code: ErrorCode::InvalidRequest,
            }),
        ));
    }
    
    tracing::info!("Received prompt: {}...", &request.prompt[..50.min(request.prompt.len())]);
    
    // TODO: Actually run inference
    // For now, return a placeholder response
    // In a real implementation, you would:
    // 1. Create a GenerateRequest from the PromptRequest
    // 2. Run inference using the model_state
    // 3. Collect the tokens and return them
    
    // Placeholder response
    let response = PromptResponse {
        response: "This is a placeholder response. Inference integration pending.".into(),
        tokens_generated: 10,
        inference_time_ms: start_time.elapsed().as_millis() as u64,
        conversation_id: request.conversation_id,
        model_id: "placeholder".into(),
    };
    
    Ok(Json(response))
}

/// Tools list endpoint - returns available Open Claw tools.
async fn tools_list_handler(
    State(state): State<AppState>,
    TypedHeader(auth): TypedHeader<Authorization<Bearer>>,
) -> Result<impl IntoResponse, (StatusCode, Json<ErrorResponse>)> {
    check_auth(&auth, &state.api_key)?;
    
    let schemas = ToolSchema::all_schemas();
    
    Ok(Json(json!({
        "tools": schemas,
    })))
}

/// Tools execute endpoint - executes Open Claw tool calls.
async fn tools_execute_handler(
    State(state): State<AppState>,
    TypedHeader(auth): TypedHeader<Authorization<Bearer>>,
    Json(call): Json<ToolCall>,
) -> Result<impl IntoResponse, (StatusCode, Json<ErrorResponse>)> {
    check_auth(&auth, &state.api_key)?;
    
    tracing::info!("Executing tool: {}", call.name);
    
    // Create a tool registry and execute the call
    let registry = ToolRegistry::new();
    let response = registry.execute(call);
    
    // Check if the response contains an error
    if let Some(error_msg) = &response.error {
        tracing::error!("Tool execution failed: {}", error_msg);
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: error_msg.clone(),
                code: ErrorCode::InternalError,
            }),
        ));
    }
    
    Ok(Json(response))
}

/// Generate the QR code URL for mobile client login.
/// 
/// This constructs a URL like:
/// `https://your-app.pages.dev/?url=<CLOUDFLARE_URL>&key=<SECRET_API_KEY>`
/// 
/// # Arguments
/// * `pages_url` - The base URL of the Cloudflare Pages deployment (e.g., "https://frust.pages.dev")
/// * `tunnel_url` - The Cloudflare tunnel URL (e.g., "https://xxx.trycloudflare.com")
/// * `api_key` - The secret API key for authentication
pub fn generate_qr_login_url(pages_url: &str, tunnel_url: &str, api_key: &str) -> String {
    use urlencoding::encode;
    
    format!(
        "{}?url={}&key={}",
        pages_url.trim_end_matches('/'),
        encode(tunnel_url),
        encode(api_key)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_qr_login_url() {
        let url = generate_qr_login_url(
            "https://frust.pages.dev",
            "https://abc123.trycloudflare.com",
            "my-secret-key"
        );
        
        assert!(url.contains("https://frust.pages.dev"));
        assert!(url.contains("url=https%3A%2F%2Fabc123.trycloudflare.com"));
        assert!(url.contains("key=my-secret-key"));
    }

    #[test]
    fn test_server_creation() {
        let server = AutopilotServer::new(3030, "test-key".into());
        assert_eq!(server.port(), 3030);
        assert!(!server.is_running());
    }
}
