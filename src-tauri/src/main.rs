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
mod cuda_cleanup;
mod dms_cache;
mod dms_model;
mod inference;
mod kv_cache;
mod memory_manager;
mod model;
mod models;
mod quantized_kv;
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
async fn unload_model(state: State<'_, Arc<ModelState>>) -> Result<(), String> {
    tracing::info!("unload_model");
    state.unload();
    Ok(())
}

/// Begin token generation for a prompt.
///
/// Tokens stream back as `generation://token` events:
///   `{ type: "token", text: "…" }`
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
                StreamEvent::Token { text: clean }
            }
            other => other,
        };
        let _ = app.emit("generation://token", &event);
    }

    join.await.map_err(|e| format!("Inference thread panicked: {e}"))?;
    Ok(())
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

// ─── App Bootstrap ────────────────────────────────────────────────────────────

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "frust_backend=debug,warn".parse().unwrap()),
        )
        .init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::new(ModelState::new()))
        .manage(Arc::new(autopilot::AutopilotState::new()))
        .manage(Arc::new(cli_manager::CliManagerState::new()))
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
        ])
        .run(tauri::generate_context!())
        .expect("FRUST failed to start");
}
