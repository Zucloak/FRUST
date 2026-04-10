//! # FRUST — Main Entry Point
//!
//! Registers all Tauri commands and wires the `ModelState` singleton.
//!
//! ## Tauri Commands
//!
//! | Command              | Direction         | Notes                                   |
//! |---------------------|-------------------|-----------------------------------------|
//! | `load_model`        | Frontend → Backend| Downloads + loads model, streams progress|
//! | `unload_model`      | Frontend → Backend| Drops engine, RAM → baseline             |
//! | `generate_stream`   | Frontend → Backend| Streams tokens via Tauri `emit` events   |
//! | `cancel_generation` | Frontend → Backend| Sets AtomicBool flag                     |
//! | `get_system_stats`  | Frontend → Backend| Returns RAM/VRAM JSON                    |

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod attention;
mod autopilot;
mod cli_manager;
mod os_agent;
mod daemon;
mod ccc;
mod cuda_cleanup;
mod dms_cache;
mod dms_model;
mod inference;
mod kv_cache;
mod memory_manager;
mod model;
mod models;
mod quantized_kv;
mod qwen35_gguf;
mod router;
mod search;
mod state;
mod stats;
mod tokenizers;

#[cfg(feature = "wgpu")]
mod wgpu_backend;
#[cfg(feature = "wgpu")]
mod quantized_model_gpu;
#[cfg(feature = "wgpu")]
mod quantized_gemma_gpu;
#[cfg(feature = "wgpu")]
mod quantized_gemma_original_gpu;

use std::sync::Arc;
use tauri::{AppHandle, Emitter, State};

use inference::{DownloadProgress, GenerateRequest, StreamEvent};
use kv_cache::SparsityConfig;
use state::ModelState;

// ─── Commands ─────────────────────────────────────────────────────────────────

/// Load a model by Hugging Face model ID.
/// Structured `DownloadProgress` events are emitted as `model://progress`.
#[tauri::command]
async fn load_model(
    model_id:  String,
    sparsity:  SparsityConfig,
    state:     State<'_, Arc<ModelState>>,
    app:       AppHandle,
) -> Result<(), String> {
    tracing::info!("load_model: {model_id}");

    let state_clone = state.inner().clone();
    let app_clone   = app.clone();

    state_clone
        .load(&model_id, sparsity, move |progress: DownloadProgress| {
            let _ = app_clone.emit("model://progress", &progress);
        })
        .await
        .map_err(|e| {
            tracing::error!("load_model failed: {e:#}");
            format!("{e:#}")
        })
}

/// Unload the current model and free all memory.
#[tauri::command]
async fn unload_model(state: State<'_, Arc<ModelState>>, app: AppHandle) -> Result<(), String> {
    tracing::info!("unload_model: requesting cancellation and unloading");
    
    // First, signal any running inference to stop
    state.cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    
    // Give the inference a moment to notice the cancel flag
    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    
    state.unload();
    
    // Emit an event to notify the frontend that the model is unloaded
    let _ = app.emit("model_progress", DownloadProgress::Unloaded);
    
    tracing::info!("unload_model: complete");
    Ok(())
}

/// Begin token generation for a prompt.
///
/// Tokens stream back as `generation://token` events:
///   `{ type: "token", text: "…" }`
///   `{ type: "tool_call", tool_name: "…", arguments: "…" }`
///   `{ type: "tool_result", tool_name: "…", success: bool, result: "…" }`
///   `{ type: "done", tokens_generated: N, cache_size_tokens: M, cache_ram_mb: X.X }`
///   `{ type: "error", message: "…" }`
#[tauri::command]
async fn generate_stream(
    request: GenerateRequest,
    state:   State<'_, Arc<ModelState>>,
    app:     AppHandle,
) -> Result<(), String> {
    use std::sync::mpsc;

    if !state.is_loaded() {
        return Err("No model loaded. Call load_model first.".into());
    }

    // Reset the cancel flag before starting.
    state.cancel_flag.store(false, std::sync::atomic::Ordering::Relaxed);

    let agentic_mode = request.agentic_mode;
    tracing::info!("[AGENTIC] Frontend sent agentic_mode = {}", agentic_mode);

    // If agentic mode is on, augment the prompt with tool schemas
    let request = if agentic_mode {
        // Detect if this is a small model (270M params or less) - use simplified prompt
        // Small models can't handle complex system prompts and generate garbage
        let model_id = state.model_id().unwrap_or_default();
        let is_small_model = model_id.contains("270m")
            || model_id.contains("270M")
            || model_id.contains("functiongemma");
        
        let (tool_system, response_prefix) = if is_small_model {
            // ULTRA-MINIMAL PROMPT FOR TINY FUNCTION-CALLING MODELS (270M params)
            // The model is too small for complex prompts - use minimal context + response prefix
            tracing::info!("[AGENTIC] Using ultra-minimal prompt for small model: {}", model_id);
            
            // Get desktop path for file operations
            let user_profile = std::env::var("USERPROFILE").unwrap_or_else(|_| "C:\\Users\\User".to_string());
            let desktop_path = format!("{}\\Desktop", user_profile);
            
            // Use a simpler format that the tiny model can handle
            // Just show the exact pattern it should follow
            let system = format!(
                r#"You are a file assistant. Desktop: {}

When asked to create a file, output ONLY this exact JSON format:
{{"tool":"file_write","arguments":{{"path":"DESKTOP\\filename.txt","content":"file content"}}}}

Replace filename and content as needed. No other text."#,
                desktop_path
            );
            
            // Pre-fill with the exact start of the JSON
            let prefix = Some("{\"tool\":\"file_write\",\"arguments\":{\"path\":\"".to_string());
            
            (system, prefix)
        } else {
            // FULL PROMPT FOR LARGER MODELS (1B+ params)
            let tool_schemas = os_agent::ToolSchema::all_schemas();
            let tool_list = serde_json::to_string_pretty(&tool_schemas).unwrap_or_default();
            
            // Get Windows-specific paths for the user
            let user_profile = std::env::var("USERPROFILE").unwrap_or_else(|_| "C:\\Users\\User".to_string());
            let desktop_path = format!("{}\\Desktop", user_profile);
            
            let system = format!(
                "\n\n[AGENTIC MODE ACTIVE]\n\
                You have access to OS-level tools. When the user asks you to perform an action \
                (create/read/delete files, run commands, etc.), you MUST respond with ONLY a JSON tool call.\n\n\
                Available tools:\n{}\n\n\
                IMPORTANT PATHS ON THIS WINDOWS SYSTEM:\n\
                - Desktop: {}\n\
                - User profile: {}\n\
                - Use Windows paths with backslashes (e.g., C:\\Users\\User\\Desktop\\file.txt)\n\n\
                CRITICAL RULES:\n\
                1. When a tool call is needed, your ENTIRE response must be ONLY a JSON object.\n\
                2. DO NOT write any text before or after the JSON.\n\
                3. DO NOT use markdown code blocks.\n\
                4. DO NOT pretend to have executed a tool - output the JSON and the system will execute it.\n\
                5. Start your response with '{{' and end with '}}'.\n\n\
                JSON format:\n\
                {{\"tool\": \"<tool_name>\", \"arguments\": {{...}}}}\n\n\
                Example for creating a file on the desktop:\n\
                {{\"tool\": \"file_write\", \"arguments\": {{\"path\": \"{}\\\\test.txt\", \"content\": \"hello world\"}}}}",
                tool_list, desktop_path, user_profile, desktop_path
            );
            
            (system, None) // No response prefix for large models
        };
        
        let mut req = request.clone();
        
        // Inject into the system prompt if one exists
        if let Some((role, content)) = req.history.first_mut() {
            if role == "system" {
                content.push_str(&tool_system);
            } else {
                req.history.insert(0, ("system".to_string(), tool_system));
            }
        } else {
            req.history.push(("system".to_string(), tool_system));
        }
        
        // For small models, set the response_prefix to guide JSON output
        // This is handled in the inference engine by appending after the model turn marker
        if let Some(ref prefix) = response_prefix {
            tracing::info!("[AGENTIC] Setting response_prefix for small model: {}", prefix);
            req.response_prefix = response_prefix;
        }
        
        // For small models, set stop sequences to terminate after JSON object closes
        if is_small_model {
            req.stop_sequences = vec!["}}".to_string()];
            tracing::info!("[AGENTIC] Setting stop sequences for small model: {:?}", req.stop_sequences);
        }
        
        tracing::info!("[AGENTIC] Injected system prompt. History length is now {}", req.history.len());
        req
    } else {
        request
    };

    // Store the response_prefix for later use in tool extraction
    // (the prefix is pre-filled in the model's response but not included in the output tokens)
    // Must be cloned BEFORE the request is moved into spawn_blocking
    let stored_response_prefix = request.response_prefix.clone();

    let (tx, rx) = mpsc::channel::<StreamEvent>();
    let cancel   = state.cancel_flag.clone();
    let state2   = state.inner().clone();

    // Run the blocking inference loop on Tokio's thread pool.
    let join = tokio::task::spawn_blocking(move || {
        let mut guard = state2.engine.lock().unwrap();
        match guard.as_mut() {
            None => {
                let _ = tx.send(StreamEvent::Error {
                    message: "Model was unloaded during generation".into(),
                });
            }
            Some(engine) => {
                if let Err(e) = engine.run_generation(&request, &tx, &cancel) {
                    let _ = tx.send(StreamEvent::Error {
                        message: format!("{e:#}"),
                    });
                }
            }
        }
    });

    // Accumulate all token text if agentic mode is on (for post-generation tool parsing)
    let mut accumulated_output = if agentic_mode { Some(String::new()) } else { None };

    // Forward events from the mpsc channel to Tauri events (runs on the async side).
    // This loop exits when the sender (inference thread) drops at the end of spawn_blocking.
    for event in rx {
        // FINAL GUARD: sanitize any think-tag garbage from Token events
        // before they reach the frontend. This catches ALL leaks.
        let event = match event {
            StreamEvent::Token { text } => {
                let clean = text
                    .replace("</think>", "")
                    .replace("/think>", "")
                    .replace("</ think>", "")
                    .replace("<think>", "")
                    .replace("< think>", "")
                    .replace("</think", "")
                    .replace("/think", "")
                    .replace("< /think", "")
                    .replace("<search_context>", "")
                    .replace("</search_context>", "");
                if clean.is_empty() {
                    continue; // Drop empty tokens
                }
                // Accumulate for agentic post-processing
                if let Some(ref mut acc) = accumulated_output {
                    acc.push_str(&clean);
                }
                StreamEvent::Token { text: clean }
            }
            other => other,
        };
        let _ = app.emit("generation://token", &event);
    }

    join.await.map_err(|e| format!("Inference thread panicked: {e}"))?;

    // ── Agentic Tool-Call Post-Processing ────────────────────────────────────
    // After generation completes, check if the LLM output contains a JSON tool call.
    // If so, execute it via ToolRegistry and run a follow-up generation.
    if let Some(ref output) = accumulated_output {
        // Prepend the response_prefix if it was set (for small models)
        let full_output = if let Some(ref prefix) = stored_response_prefix {
            format!("{}{}", prefix, output)
        } else {
            output.clone()
        };
        
        tracing::info!("[AGENTIC] Checking output for tool call ({} chars): {}", full_output.len(), &full_output[..full_output.len().min(500)]);
        if let Some(tool_call) = extract_tool_call(&full_output) {
            tracing::info!("[AGENTIC] Detected tool call: {} with args: {}", tool_call.name, tool_call.arguments);

            // Emit ToolCall event to frontend
            let _ = app.emit("generation://token", &StreamEvent::ToolCall {
                tool_name: tool_call.name.clone(),
                arguments: tool_call.arguments.to_string(),
            });

            // Execute the tool
            let registry = os_agent::ToolRegistry::new();
            let response = registry.execute(tool_call.clone());

            tracing::info!("[AGENTIC] Tool result: success={}, result={}", response.success, response.result);

            // Emit ToolResult event to frontend
            let result_str = serde_json::to_string_pretty(&response.result).unwrap_or_default();
            let _ = app.emit("generation://token", &StreamEvent::ToolResult {
                tool_name: response.tool_name.clone(),
                success: response.success,
                result: if response.success {
                    result_str.clone()
                } else {
                    response.error.clone().unwrap_or_else(|| "Unknown error".to_string())
                },
            });

            // ── Follow-up generation: let the LLM report what happened ──────
            let followup_context = if response.success {
                format!(
                    "Tool '{}' executed successfully. Result:\n{}\n\nNow respond naturally to the user, summarizing what you did.",
                    response.tool_name, result_str
                )
            } else {
                format!(
                    "Tool '{}' failed with error: {}\n\nExplain the error to the user and suggest alternatives.",
                    response.tool_name,
                    response.error.unwrap_or_else(|| "Unknown error".to_string())
                )
            };

            // Run a second generation pass with the tool result as context
            let (tx2, rx2) = std::sync::mpsc::channel::<StreamEvent>();
            let cancel2 = state.cancel_flag.clone();
            let state3 = state.inner().clone();
            let followup_req = GenerateRequest {
                prompt: followup_context,
                max_new_tokens: 512,
                agentic_mode: false, // Don't recurse
                reset_context: false,
                ..GenerateRequest::default()
            };

            let join2 = tokio::task::spawn_blocking(move || {
                let mut guard = state3.engine.lock().unwrap();
                if let Some(engine) = guard.as_mut() {
                    if let Err(e) = engine.run_generation(&followup_req, &tx2, &cancel2) {
                        let _ = tx2.send(StreamEvent::Error {
                            message: format!("{e:#}"),
                        });
                    }
                }
            });

            // Stream follow-up tokens to frontend
            for event in rx2 {
                let event = match event {
                    StreamEvent::Token { text } => {
                        let clean = text
                            .replace("</think>", "").replace("<think>", "")
                            .replace("<search_context>", "").replace("</search_context>", "");
                        if clean.is_empty() { continue; }
                        StreamEvent::Token { text: clean }
                    }
                    other => other,
                };
                let _ = app.emit("generation://token", &event);
            }

            join2.await.map_err(|e| format!("Follow-up inference panicked: {e}"))?;
        }
    }

    Ok(())
}

/// Extract a tool call JSON from LLM output.
///
/// Looks for JSON objects containing a "tool" field, supporting both:
/// - Fenced code blocks: ```json\n{"tool": "...", ...}\n```
/// - Bare JSON objects: {"tool": "...", ...}
fn extract_tool_call(output: &str) -> Option<os_agent::ToolCall> {
    // Strategy 1: Look for ```json ... ``` blocks
    if let Some(start) = output.find("```json") {
        let json_start = start + 7; // skip ```json
        if let Some(end) = output[json_start..].find("```") {
            let json_str = output[json_start..json_start + end].trim();
            if let Some(tc) = parse_tool_json(json_str) {
                return Some(tc);
            }
        }
    }

    // Strategy 2: Look for bare JSON objects with "tool" key
    // Find the first { and try to parse from there
    for (i, _) in output.match_indices('{') {
        let remaining = &output[i..];
        // Find matching closing brace (simple depth tracking)
        let mut depth = 0;
        let mut end_idx = None;
        for (j, ch) in remaining.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end_idx = Some(j + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = end_idx {
            let json_str = &remaining[..end];
            if let Some(tc) = parse_tool_json(json_str) {
                return Some(tc);
            }
        }
    }

    None
}

/// Fix unescaped backslashes in JSON strings (for Windows paths).
/// LLMs often output Windows paths like C:\Users\... which is invalid JSON.
/// This function escapes single backslashes that aren't already escaped.
///
/// IMPORTANT: We only preserve \" and \\ as valid escape sequences.
/// Other sequences like \t, \n, \r, etc. are NOT valid in Windows paths
/// and must be escaped (e.g., \test -> \\test, not interpreted as tab).
fn fix_unescaped_backslashes(json_str: &str) -> String {
    let mut result = String::with_capacity(json_str.len() * 2);
    let chars: Vec<char> = json_str.chars().collect();
    let mut i = 0;
    
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            // Check if this backslash is already escaping something
            // We ONLY preserve \" and \\ as valid escape sequences.
            // Other sequences like \t, \n are NOT valid in Windows paths
            // and must be escaped.
            if i + 1 < chars.len() {
                let next = chars[i + 1];
                match next {
                    '"' | '\\' => {
                        // Already a valid escape sequence (\" or \\), keep as-is
                        result.push(c);
                        result.push(next);
                        i += 2;
                        continue;
                    }
                    'u' => {
                        // Unicode escape \uXXXX - check if it's valid
                        // For safety, preserve it if it looks like a valid unicode escape
                        if i + 5 < chars.len() {
                            let hex: String = chars[i+2..i+6].iter().collect();
                            if hex.chars().all(|c| c.is_ascii_hexdigit()) {
                                // Valid \uXXXX sequence, keep as-is
                                result.push(c);
                                for j in 0..6 {
                                    result.push(chars[i + j]);
                                }
                                i += 6;
                                continue;
                            }
                        }
                        // Invalid unicode escape, escape the backslash
                        result.push_str("\\\\");
                        i += 1;
                        continue;
                    }
                    _ => {
                        // \t, \n, \r, \b, \f, \/ or any other character
                        // In Windows paths, these are literal backslashes, not escape sequences
                        // Escape the backslash
                        result.push_str("\\\\");
                        i += 1;
                        continue;
                    }
                }
            } else {
                // Trailing backslash - escape it
                result.push_str("\\\\");
                i += 1;
                continue;
            }
        }
        result.push(c);
        i += 1;
    }
    
    result
}

/// Try to parse a JSON string as a tool call.
/// Supports: {"tool": "name", "arguments": {...}} format
fn parse_tool_json(json_str: &str) -> Option<os_agent::ToolCall> {
    // Try parsing directly first
    let parse_result = serde_json::from_str::<serde_json::Value>(json_str);
    
    let v = match parse_result {
        Ok(v) => v,
        Err(e) => {
            // JSON parsing failed - likely due to unescaped backslashes in Windows paths
            // Try to fix by escaping unescaped backslashes
            tracing::warn!("[AGENTIC] JSON parse error: {}. Attempting to fix unescaped backslashes.", e);
            
            // Simple fix: replace single backslashes with double backslashes
            // This handles Windows paths like C:\Users\... -> C:\\Users\\...
            let fixed = fix_unescaped_backslashes(json_str);
            tracing::info!("[AGENTIC] Fixed JSON: {}", &fixed[..fixed.len().min(500)]);
            
            match serde_json::from_str::<serde_json::Value>(&fixed) {
                Ok(v) => v,
                Err(e2) => {
                    tracing::error!("[AGENTIC] JSON parse still failed after fix: {}", e2);
                    return None;
                }
            }
        }
    };
    
    let obj = v.as_object()?;

    // Must have a "tool" or "name" field
    let tool_name = obj.get("tool")
        .or_else(|| obj.get("name"))
        .or_else(|| obj.get("action"))
        .and_then(|v| v.as_str())?
        .to_string();

    let arguments = obj.get("arguments")
        .or_else(|| obj.get("args"))
        .or_else(|| obj.get("params"))
        .cloned()
        .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));

    Some(os_agent::ToolCall {
        name: tool_name,
        arguments,
        id: None,
    })
}

/// Cancel the currently running generation.
#[tauri::command]
async fn cancel_generation(state: State<'_, Arc<ModelState>>) -> Result<(), String> {
    state.cancel();
    Ok(())
}

/// Query current RAM / VRAM usage and KV-cache footprint.
#[tauri::command]
async fn get_system_stats(
    state: State<'_, Arc<ModelState>>,
) -> Result<stats::SystemStats, String> {
    Ok(state.system_stats())
}

/// Return the list of available models in the catalog.
#[tauri::command]
async fn get_model_catalog() -> Result<Vec<inference::ModelCatalogEntry>, String> {
    Ok(inference::model_catalog())
}

/// Return the list of installed model IDs (GGUF files exist in cache).
#[tauri::command]
async fn get_installed_models() -> Result<Vec<String>, String> {
    Ok(inference::get_installed_models())
}
fn get_dir_size(path: &std::path::Path) -> u64 {
    let mut size = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                size += get_dir_size(&p);
            } else if let Ok(m) = entry.metadata() {
                size += m.len();
            }
        }
    }
    size
}

/// Clear all downloaded models from cache.
#[tauri::command]
async fn clear_model_cache() -> Result<u64, String> {
    // Read directly from env var to pick up runtime changes
    let cache_dir = std::env::var("HF_HOME")
        .or_else(|_| std::env::var("HUGGINGFACE_HUB_CACHE"))
        .map(|p| std::path::PathBuf::from(p))
        .unwrap_or_else(|_| {
            // Fall back to default cache location
            // hf-hub uses ~/.cache/huggingface/hub on all platforms (XDG convention)
            dirs_next::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(".cache")
                .join("huggingface")
                .join("hub")
        });
    
    let mut total_freed: u64 = 0;
    
    if cache_dir.exists() {
        if let Ok(entries) = std::fs::read_dir(&cache_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                // Check if directory starts with models--
                if path.is_dir() {
                    let is_model_dir = path.file_name()
                        .and_then(|n| n.to_str())
                        .map(|s| s.starts_with("models--"))
                        .unwrap_or(false);
                    
                    if is_model_dir {
                        let size = get_dir_size(&path);
                        if std::fs::remove_dir_all(&path).is_ok() {
                            total_freed += size;
                        } else {
                            tracing::warn!("Failed to delete model directory {:?}", path);
                        }
                    }
                }
            }
        }
    }
    
    tracing::info!("Cleared model cache, freed {} bytes", total_freed);
    Ok(total_freed)
}

/// Get the current model cache directory path.
#[tauri::command]
async fn get_cache_directory() -> Result<String, String> {
    // Read directly from env var to pick up runtime changes
    let cache_dir = std::env::var("HF_HOME")
        .or_else(|_| std::env::var("HUGGINGFACE_HUB_CACHE"))
        .map(|p| std::path::PathBuf::from(p))
        .unwrap_or_else(|_| {
            // Fall back to default cache location
            // hf-hub uses ~/.cache/huggingface/hub on all platforms (XDG convention)
            dirs_next::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(".cache")
                .join("huggingface")
                .join("hub")
        });
    Ok(cache_dir.to_string_lossy().into_owned())
}

/// Get cache size in bytes.
#[tauri::command]
async fn get_cache_size() -> Result<u64, String> {
    // Read directly from env var to pick up runtime changes
    let cache_dir = std::env::var("HF_HOME")
        .or_else(|_| std::env::var("HUGGINGFACE_HUB_CACHE"))
        .map(|p| std::path::PathBuf::from(p))
        .unwrap_or_else(|_| {
            // Fall back to default cache location
            // hf-hub uses ~/.cache/huggingface/hub on all platforms (XDG convention)
            dirs_next::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(".cache")
                .join("huggingface")
                .join("hub")
        });
    
    let mut total_size: u64 = 0;
    
    if cache_dir.exists() {
        if let Ok(entries) = std::fs::read_dir(&cache_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                // Check if directory starts with models--
                if path.is_dir() {
                    let is_model_dir = path.file_name()
                        .and_then(|n| n.to_str())
                        .map(|s| s.starts_with("models--"))
                        .unwrap_or(false);
                    
                    if is_model_dir {
                        total_size += get_dir_size(&path);
                    }
                }
            }
        }
    }
    
    tracing::debug!("Cache size calculated: {} bytes from {:?}", total_size, cache_dir);
    Ok(total_size)
}

/// Open a directory picker and change the Hugging Face cache location.
/// Note: This sets the HF_HOME/HUGGINGFACE_HUB_CACHE environment variables for the process.
#[tauri::command]
async fn change_cache_directory(app: AppHandle) -> Result<String, String> {
    use tauri_plugin_dialog::DialogExt;
    
    let (tx, rx) = tokio::sync::oneshot::channel();
    
    app.dialog().file().pick_folder(move |folder| {
        let _ = tx.send(folder);
    });
    
    let folder = rx.await.map_err(|e| format!("Dialog cancelled: {e}"))?;
    
    if let Some(path) = folder {
        let path_str = path.to_string();
        tracing::info!("Changing HF cache directory to: {}", path_str);
        
        // hf-hub uses these env vars. Setting them at runtime update the Cache behavior.
        std::env::set_var("HF_HOME", &path_str);
        std::env::set_var("HUGGINGFACE_HUB_CACHE", &path_str);
        
        Ok(path_str)
    } else {
        Err("No folder selected".into())
    }
}

/// Perform a web search and return enriched results.
/// Fetches actual page content from top URLs for richer RAG context.
#[tauri::command]
async fn web_search(query: String, max_results: Option<usize>) -> Result<Vec<search::SearchResult>, String> {
    let max = max_results.unwrap_or(5);
    let mut results = search::web_search(&query, max)
        .await
        .map_err(|e| format!("Search failed: {e:#}"))?;
    
    // Enrich top 3 results with actual page content
    search::enrich_results(&mut results, 3).await;
    
    Ok(results)
}

/// Classify a prompt using the Router's Reflex classifier.
/// Returns a RouterDecision with category, confidence, and recommended model.
#[tauri::command]
async fn router_classify(prompt: String) -> Result<router::RouterDecision, String> {
    let router = router::Router::new();
    Ok(router.classify(&prompt))
}

// ─── Daemon Commands ─────────────────────────────────────────────────────────

/// Start the agentic daemon
#[tauri::command]
async fn daemon_start(
    state: State<'_, Arc<ModelState>>,
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<(), String> {
    let mut daemon = daemon_state.daemon.lock().unwrap();
    
    // Attach the model state (brain) to the daemon
    daemon.attach_model_state(state.inner().clone());
    
    daemon.start().map_err(|e| e.to_string())?;
    tracing::info!("[Daemon] Started with LLM brain attached");
    Ok(())
}

/// Stop the agentic daemon
#[tauri::command]
async fn daemon_stop(
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<(), String> {
    let mut daemon = daemon_state.daemon.lock().unwrap();
    daemon.detach_model_state();
    daemon.stop().map_err(|e| e.to_string())
}

/// Get daemon status
#[tauri::command]
async fn daemon_status(
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<daemon::AgenticDaemonState, String> {
    let daemon = daemon_state.daemon.lock().unwrap();
    Ok(daemon.get_state())
}

/// Send a trigger to the daemon
#[tauri::command]
async fn daemon_send_trigger(
    trigger: daemon::DaemonTrigger,
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<(), String> {
    let daemon = daemon_state.daemon.lock().unwrap();
    daemon.send_trigger(trigger).map_err(|e| e.to_string())
}

/// Attach model state to daemon (call after loading a model)
#[tauri::command]
async fn daemon_attach_brain(
    state: State<'_, Arc<ModelState>>,
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<(), String> {
    let mut daemon = daemon_state.daemon.lock().unwrap();
    daemon.attach_model_state(state.inner().clone());
    tracing::info!("[Daemon] Brain attached from frontend request");
    Ok(())
}

/// Detach model state from daemon (call before unloading a model)
#[tauri::command]
async fn daemon_detach_brain(
    daemon_state: State<'_, Arc<AgenticDaemonState>>,
) -> Result<(), String> {
    let mut daemon = daemon_state.daemon.lock().unwrap();
    daemon.detach_model_state();
    tracing::info!("[Daemon] Brain detached from frontend request");
    Ok(())
}

// ─── App Bootstrap ────────────────────────────────────────────────────────────

/// Agentic daemon state wrapper for Tauri management
pub struct AgenticDaemonState {
    pub daemon: std::sync::Mutex<daemon::AgenticDaemon>,
}

impl AgenticDaemonState {
    pub fn new() -> Self {
        Self {
            daemon: std::sync::Mutex::new(daemon::AgenticDaemon::new(daemon::AgenticDaemonConfig::default())),
        }
    }
}

fn main() {
    use std::fs::File;
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    
    // Create log file in the src-tauri directory
    let log_file = File::create("frust_runtime.log")
        .expect("Failed to create log file");
    
    // Log to both console and file
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "frust_backend=debug,warn".parse().unwrap())
        )
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::fmt::layer().with_writer(log_file).with_ansi(false))
        .init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::new(ModelState::new()))
        .manage(Arc::new(autopilot::AutopilotState::new()))
        .manage(Arc::new(cli_manager::CliManagerState::new()))
        .manage(Arc::new(AgenticDaemonState::new()))
        .invoke_handler(tauri::generate_handler![
            load_model,
            unload_model,
            generate_stream,
            cancel_generation,
            get_system_stats,
            get_model_catalog,
            get_installed_models,
            clear_model_cache,
            get_cache_directory,
            get_cache_size,
            change_cache_directory,
            web_search,
            router_classify,
            // Autopilot commands
            autopilot::commands::autopilot_status,
            autopilot::commands::autopilot_check_cloudflared,
            autopilot::commands::autopilot_get_config,
            autopilot::commands::autopilot_set_config,
            autopilot::commands::autopilot_set_pages_url,
            autopilot::commands::autopilot_enable,
            autopilot::commands::autopilot_disable,
            autopilot::commands::autopilot_get_qr_url,
            autopilot::commands::autopilot_get_qr_image,
            // CLI Manager commands
            cli_manager::cli_get_tools,
            cli_manager::cli_get_tool,
            cli_manager::cli_check_installed,
            cli_manager::cli_install,
            cli_manager::cli_start,
            cli_manager::cli_stop,
            cli_manager::cli_get_status,
            cli_manager::cli_get_all_status,
            cli_manager::cli_check_all_installed,
            cli_manager::cli_set_api_key,
            cli_manager::cli_get_api_key_masked,
            cli_manager::cli_add_custom_tool,
            cli_manager::cli_remove_custom_tool,
            // Daemon commands
            daemon_start,
            daemon_stop,
            daemon_status,
            daemon_send_trigger,
            daemon_attach_brain,
            daemon_detach_brain,
        ])
        .run(tauri::generate_context!())
        .expect("FRUST failed to start");
}
