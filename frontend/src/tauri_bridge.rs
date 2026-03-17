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
