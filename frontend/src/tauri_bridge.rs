//! Tauri 2.0 command bridge for WASM
//!
//! Tauri 2.0 exposes `window.__TAURI__.core.invoke` for the WASM → backend bridge
//! when `withGlobalTauri: true` is set in tauri.conf.json.

use wasm_bindgen::prelude::*;
use serde::Serialize;
use js_sys::Reflect;

/// Get the Tauri core invoke function from window.__TAURI__.core.invoke
fn get_tauri_invoke() -> Option<js_sys::Function> {
    let window = web_sys::window()?;
    let tauri = Reflect::get(&window, &JsValue::from_str("__TAURI__")).ok()?;
    if tauri.is_undefined() || tauri.is_null() {
        return None;
    }
    let core = Reflect::get(&tauri, &JsValue::from_str("core")).ok()?;
    if core.is_undefined() || core.is_null() {
        return None;
    }
    let invoke = Reflect::get(&core, &JsValue::from_str("invoke")).ok()?;
    if invoke.is_undefined() || invoke.is_null() {
        return None;
    }
    js_sys::Function::from(invoke).into()
}

/// Invoke a Tauri backend command and return the JSON-deserialized result.
pub async fn invoke<A: Serialize, R: for<'de> serde::Deserialize<'de>>(
    cmd: &str,
    args: &A,
) -> Result<R, String> {
    let invoke_fn = get_tauri_invoke()
        .ok_or_else(|| "Tauri API not found. Are you running in a standard browser instead of the FRUST desktop window?".to_string())?;
    
    let args_js = serde_wasm_bindgen::to_value(args)
        .map_err(|e| e.to_string())?;
    
    // Create a promise for the invoke call
    let promise = invoke_fn
        .call2(&JsValue::NULL, &JsValue::from_str(cmd), &args_js)
        .map_err(|e| format!("Failed to call Tauri invoke: {:?}", e))?;
    
    let promise = js_sys::Promise::from(promise);
    
    // Convert promise to future
    let result = wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|e| format!("Tauri invoke failed: {:?}", e))?;
    
    serde_wasm_bindgen::from_value(result)
        .map_err(|e| format!("deser: {e}"))
}

/// Fire-and-forget invoke (errors are manually caught so we don't panic the WASM thread).
pub async fn invoke_unit<A: Serialize>(cmd: &str, args: &A) -> Result<(), String> {
    let invoke_fn = get_tauri_invoke()
        .ok_or_else(|| "Tauri API not found. Are you running in a standard browser instead of the FRUST desktop window?".to_string())?;
    
    let args_js = serde_wasm_bindgen::to_value(args)
        .map_err(|e| e.to_string())?;
    
    let promise = invoke_fn
        .call2(&JsValue::NULL, &JsValue::from_str(cmd), &args_js)
        .map_err(|e| format!("Failed to call Tauri invoke: {:?}", e))?;
    
    let promise = js_sys::Promise::from(promise);
    
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|e| format!("Tauri invoke failed: {:?}", e))?;
    
    Ok(())
}

/// Search result from web search
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Perform a web search via the backend
pub async fn web_search(query: &str, max_results: usize) -> Result<Vec<SearchResult>, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        query: String,
        max_results: Option<usize>,
    }
    
    invoke::<Args, Vec<SearchResult>>("web_search", &Args {
        query: query.to_string(),
        max_results: Some(max_results),
    }).await
}

/// Clear all downloaded models from cache
pub async fn clear_model_cache() -> Result<u64, String> {
    invoke::<serde_json::Value, u64>("clear_model_cache", &serde_json::json!({})).await
}

/// Get the current model cache directory path
pub async fn get_cache_directory() -> Result<String, String> {
    invoke::<serde_json::Value, String>("get_cache_directory", &serde_json::json!({})).await
}

/// Get cache size in bytes
pub async fn get_cache_size() -> Result<u64, String> {
    invoke::<serde_json::Value, u64>("get_cache_size", &serde_json::json!({})).await
}

// ─── Autopilot Remote Access ─────────────────────────────────────────────────────

/// Autopilot configuration
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutopilotConfig {
    pub tunnel_token: String,
    pub api_key: String,
    pub port: u16,
    pub enabled: bool,
}

/// Autopilot status
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutopilotStatus {
    pub tunnel_running: bool,
    pub server_running: bool,
    pub tunnel_url: Option<String>,
    pub error: Option<String>,
    pub port: u16,
}

/// Get the current Autopilot status
pub async fn autopilot_status() -> Result<AutopilotStatus, String> {
    invoke::<serde_json::Value, AutopilotStatus>("autopilot_status", &serde_json::json!({})).await
}

/// Check if cloudflared is available
pub async fn autopilot_check_cloudflared() -> Result<bool, String> {
    invoke::<serde_json::Value, bool>("autopilot_check_cloudflared", &serde_json::json!({})).await
}

/// Get the current Autopilot configuration
pub async fn autopilot_get_config() -> Result<AutopilotConfig, String> {
    invoke::<serde_json::Value, AutopilotConfig>("autopilot_get_config", &serde_json::json!({})).await
}

/// Update the Autopilot configuration
pub async fn autopilot_set_config(config: &AutopilotConfig) -> Result<(), String> {
    invoke::<AutopilotConfig, ()>("autopilot_set_config", config).await
}

/// Set the Cloudflare Pages URL for QR code generation
pub async fn autopilot_set_pages_url(url: &str) -> Result<(), String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        url: String,
    }
    invoke::<Args, ()>("autopilot_set_pages_url", &Args { url: url.to_string() }).await
}

/// Enable Autopilot (start tunnel and server)
pub async fn autopilot_enable() -> Result<(), String> {
    invoke::<serde_json::Value, ()>("autopilot_enable", &serde_json::json!({})).await
}

/// Disable Autopilot (stop tunnel and server)
pub async fn autopilot_disable() -> Result<(), String> {
    invoke::<serde_json::Value, ()>("autopilot_disable", &serde_json::json!({})).await
}

/// Get the QR code login URL
pub async fn autopilot_get_qr_url() -> Result<Option<String>, String> {
    invoke::<serde_json::Value, Option<String>>("autopilot_get_qr_url", &serde_json::json!({})).await
}

/// Get the QR code as SVG string
pub async fn autopilot_get_qr_image() -> Result<Option<String>, String> {
    invoke::<serde_json::Value, Option<String>>("autopilot_get_qr_image", &serde_json::json!({})).await
}

// ─── CLI Manager ─────────────────────────────────────────────────────────────────

/// CLI tool category
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub enum CliCategory {
    /// AI Coding Assistants (Claude Code, Aider, etc.)
    CodingAssistant,
    /// Multi-model/Local LLM support
    LocalLLM,
    /// Code completion/IDE integration
    IDEIntegration,
    /// General purpose AI CLI
    General,
}

/// CLI tool definition
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CliTool {
    /// Unique identifier for the CLI tool
    pub id: String,
    /// Display name
    pub name: String,
    /// Description of the tool
    pub description: String,
    /// Installation command
    pub install_command: String,
    /// Command to run the CLI
    pub run_command: String,
    /// Default arguments
    pub default_args: Vec<String>,
    /// Whether the tool requires an API key
    pub requires_api_key: bool,
    /// Environment variable name for API key
    pub api_key_env_var: Option<String>,
    /// Category of the CLI tool
    pub category: CliCategory,
    /// Documentation URL
    pub docs_url: Option<String>,
    /// Whether the tool is installed
    pub installed: bool,
}

/// CLI process status
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CliProcessStatus {
    /// CLI tool ID
    pub cli_id: String,
    /// Whether the process is running
    pub running: bool,
    /// Process ID if running
    pub pid: Option<u32>,
    /// Port the CLI is listening on
    pub port: Option<u16>,
    /// Error message if failed
    pub error: Option<String>,
}

/// Get all available CLI tools
pub async fn cli_get_tools() -> Result<Vec<CliTool>, String> {
    invoke::<serde_json::Value, Vec<CliTool>>("cli_get_tools", &serde_json::json!({})).await
}

/// Get a specific CLI tool
pub async fn cli_get_tool(id: &str) -> Result<Option<CliTool>, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, Option<CliTool>>("cli_get_tool", &Args { id: id.to_string() }).await
}

/// Check if a CLI tool is installed
pub async fn cli_check_installed(id: &str) -> Result<bool, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, bool>("cli_check_installed", &Args { id: id.to_string() }).await
}

/// Install a CLI tool
pub async fn cli_install(id: &str) -> Result<String, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, String>("cli_install", &Args { id: id.to_string() }).await
}

/// Start a CLI tool
pub async fn cli_start(id: &str, port: Option<u16>) -> Result<CliProcessStatus, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
        port: Option<u16>,
    }
    invoke::<Args, CliProcessStatus>("cli_start", &Args { id: id.to_string(), port }).await
}

/// Stop a CLI tool
pub async fn cli_stop(id: &str) -> Result<CliProcessStatus, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, CliProcessStatus>("cli_stop", &Args { id: id.to_string() }).await
}

/// Get status of a CLI tool
pub async fn cli_get_status(id: &str) -> Result<CliProcessStatus, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, CliProcessStatus>("cli_get_status", &Args { id: id.to_string() }).await
}

/// Get status of all CLI tools
pub async fn cli_get_all_status() -> Result<Vec<CliProcessStatus>, String> {
    invoke::<serde_json::Value, Vec<CliProcessStatus>>("cli_get_all_status", &serde_json::json!({})).await
}

/// Check if all CLI tools are installed
pub async fn cli_check_all_installed() -> Result<Vec<(String, bool)>, String> {
    invoke::<serde_json::Value, Vec<(String, bool)>>("cli_check_all_installed", &serde_json::json!({})).await
}

/// Set API key for a CLI tool
pub async fn cli_set_api_key(id: &str, key: &str) -> Result<(), String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
        key: String,
    }
    invoke::<Args, ()>("cli_set_api_key", &Args { id: id.to_string(), key: key.to_string() }).await
}

/// Get masked API key for a CLI tool
pub async fn cli_get_api_key_masked(id: &str) -> Result<Option<String>, String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, Option<String>>("cli_get_api_key_masked", &Args { id: id.to_string() }).await
}

/// Add a custom CLI tool
pub async fn cli_add_custom_tool(tool: &CliTool) -> Result<(), String> {
    invoke::<CliTool, ()>("cli_add_custom_tool", tool).await
}

/// Remove a custom CLI tool
pub async fn cli_remove_custom_tool(id: &str) -> Result<(), String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        id: String,
    }
    invoke::<Args, ()>("cli_remove_custom_tool", &Args { id: id.to_string() }).await
}
