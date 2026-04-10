//! # Settings Panel (Leptos 0.7) — Premium UI
//!
//! ## Model Capabilities System
//!
//! Each model has defined capabilities for:
//! - **Thinking**: Whether the model supports structured reasoning (<tool_call>...</think> tags)
//! - **Multimodal**: Whether the model accepts images, videos, or files
//! - **Tool Calling**: Whether the model supports function/tool calling
//!
//! ### Thinking Support by Model:
//! - Qwen 2.5 0.5B/1.5B: ❌ Too small for reliable thinking
//! - Qwen 2.5 3B: ✅ Supports thinking
//! - Qwen 2.5 Coder 1.5B: ❌ Too small for reliable thinking
//! - Qwen 2.5 Coder 3B: ✅ Supports thinking (code-optimized)
//! - Qwen 3.5 0.8B/2B: ❌ Too small for reliable thinking
//! - Qwen 3.5 4B: ✅ Enhanced thinking support
//! - SmolLM2 360M: ❌ No thinking support
//! - Gemma 2 2B: ❌ Too small for reliable thinking
//! - Gemma 2 9B/27B: ✅ Excellent reasoning capabilities
//! - Gemma 3 1B: ❌ Too small for reliable thinking
//! - Gemma 3 4B/12B/27B: ✅ Enhanced thinking support
//!
//! ### Multimodal Support:
//! Currently no models in the list support multimodal input.
//! Future additions: Qwen2-VL, LLaVA, Phi-3-vision for image/video support.

use leptos::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::app::{SamplingParams, SparsityConfig};
use crate::components::global_settings_modal::RemoteAccessContext;
use crate::tauri_bridge;

// ─── Model Capabilities ─────────────────────────────────────────────────────

/// Capabilities that a model can support.
/// Used to dynamically enable/disable UI features based on model selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Whether the model supports structured thinking/reasoning (<tool_call>...</think> tags)
    pub thinking: bool,
    /// Whether the model can process images
    pub vision: bool,
    /// Whether the model can process video frames
    pub video: bool,
    /// Whether the model can process arbitrary files (PDF, etc.)
    pub file_upload: bool,
    /// Whether the model supports tool/function calling
    pub tool_calling: bool,
    /// Minimum parameter count for reliable thinking (in billions)
    pub min_thinking_params: f64,
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            thinking: false,
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0, // Default: 3B+ for thinking
        }
    }
}

/// Model metadata including display info and capabilities.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub params_b: f64,        // Parameter count in billions
    pub capabilities: ModelCapabilities,
}

impl ModelInfo {
    /// Check if this model supports thinking based on size and capability flag.
    pub fn supports_thinking(&self) -> bool {
        self.capabilities.thinking && self.params_b >= self.capabilities.min_thinking_params
    }
    
    /// Check if this model supports any multimodal input.
    pub fn supports_multimodal(&self) -> bool {
        self.capabilities.vision || self.capabilities.video || self.capabilities.file_upload
    }
}

/// All available models with their capabilities.
///
/// **Thinking Support**: Models with 3B+ parameters support structured reasoning.
/// Smaller models (0.5B-2B) are auto-disabled for thinking as they can't reliably
/// follow the <arg_key>...</think> protocol.
///
/// **Multimodal Support**: Currently no models support images/video.
/// To add multimodal capabilities, integrate Qwen2-VL or similar vision models.
const MODELS: &[ModelInfo] = &[
    // Qwen 2.5 Series - General purpose models
    ModelInfo {
        id: "qwen2.5-0.5b",
        label: "Qwen 2.5 — 0.5B  ·  ~400 MB",
        params_b: 0.5,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for reliable thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "qwen2.5-1.5b",
        label: "Qwen 2.5 — 1.5B  ·  ~1 GB",
        params_b: 1.5,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for reliable thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "qwen2.5-3b",
        label: "Qwen 2.5 — 3B    ·  ~2 GB",
        params_b: 3.0,
        capabilities: ModelCapabilities {
            thinking: true,   // 3B+ supports thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Qwen 2.5 3B supports function calling
            min_thinking_params: 3.0,
        },
    },
    // Qwen 2.5 Coder Series - Code-optimized models
    ModelInfo {
        id: "qwen2.5-coder-0.5b",
        label: "Qwen 2.5 Coder 0.5B  ·  ~400 MB",
        params_b: 0.5,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for reliable thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Coder models excel at structured output
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "qwen2.5-coder-1.5b",
        label: "Qwen 2.5 Coder 1.5B  ·  ~1 GB",
        params_b: 1.5,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for reliable thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Coder models excel at structured output
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "qwen2.5-coder-3b",
        label: "Qwen 2.5 Coder 3B    ·  ~2 GB",
        params_b: 3.0,
        capabilities: ModelCapabilities {
            thinking: true,   // 3B+ supports thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Excellent at function calling
            min_thinking_params: 3.0,
        },
    },
    // Qwen 3.5 Series - Enhanced reasoning models
    ModelInfo {
        id: "qwen3.5-0.8b",
        label: "⚡ Qwen 3.5 — 0.8B  ·  ~600 MB",
        params_b: 0.8,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for reliable thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "qwen3.5-2b",
        label: "⚡ Qwen 3.5 — 2B    ·  ~1.5 GB",
        params_b: 2.0,
        capabilities: ModelCapabilities {
            thinking: false,  // Below 3B threshold
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Qwen 3.5 has improved tool calling
            min_thinking_params: 3.0,
        },
    },
    // SmolLM2 Series - Ultra-lightweight models
    ModelInfo {
        id: "smollm2-360m",
        label: "SmolLM2 — 360M   ·  ~250 MB",
        params_b: 0.36,
        capabilities: ModelCapabilities {
            thinking: false,  // No thinking support
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0,
        },
    },
    // Gemma 3 Series - Latest generation with enhanced capabilities
    ModelInfo {
        id: "gemma3-1b",
        label: "⚡ Gemma 3 — 1B   ·  ~800 MB",
        params_b: 1.0,
        capabilities: ModelCapabilities {
            thinking: false,  // Below 3B threshold
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: false,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "gemma3-4b",
        label: "⚡ Gemma 3 — 4B   ·  ~2.8 GB",
        params_b: 4.0,
        capabilities: ModelCapabilities {
            thinking: true,   // 4B supports thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "gemma3-12b",
        label: "⚡ Gemma 3 — 12B  ·  ~8 GB",
        params_b: 12.0,
        capabilities: ModelCapabilities {
            thinking: true,   // High quality reasoning
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "gemma3-27b",
        label: "⚡ Gemma 3 — 27B  ·  ~16 GB",
        params_b: 27.0,
        capabilities: ModelCapabilities {
            thinking: true,   // Flagship with multimodal potential
            vision: false,    // Vision support coming soon
            video: false,
            file_upload: false,
            tool_calling: true,
            min_thinking_params: 3.0,
        },
    },
    // Function Calling Gemma - Specialized for tool/function use
    // 270M variants - Ultra-lightweight for edge deployment (from unsloth)
    ModelInfo {
        id: "functiongemma-270m-q4",
        label: "🔧 FuncGemma 270M Q4  ·  ~240 MB",
        params_b: 0.27,
        capabilities: ModelCapabilities {
            thinking: false,  // Too small for thinking
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,  // Specialized for function calling
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "functiongemma-270m-q8",
        label: "🔧 FuncGemma 270M Q8  ·  ~297 MB",
        params_b: 0.27,
        capabilities: ModelCapabilities {
            thinking: false,
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,
            min_thinking_params: 3.0,
        },
    },
    ModelInfo {
        id: "functiongemma-270m-bf16",
        label: "🔧 FuncGemma 270M BF16 ·  ~540 MB",
        params_b: 0.27,
        capabilities: ModelCapabilities {
            thinking: false,
            vision: false,
            video: false,
            file_upload: false,
            tool_calling: true,
            min_thinking_params: 3.0,
        },
    },
];

/// Get model info by ID.
pub fn get_model_info(id: &str) -> Option<&'static ModelInfo> {
    MODELS.iter().find(|m| m.id == id)
}

// ─── MCP Server Configuration ───────────────────────────────────────────────

/// Configuration for an MCP (Model Context Protocol) server.
/// MCP servers provide tools, resources, and prompts to the inference engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub command: String,
    pub args: Vec<String>,
    pub env: std::collections::HashMap<String, String>,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: String::new(),
            enabled: true,
            command: String::new(),
            args: Vec::new(),
            env: std::collections::HashMap::new(),
        }
    }
}

// ─── Cogs (Plugins) Configuration ────────────────────────────────────────────

/// Configuration for a Cog (plugin) that extends the inference engine.
/// Cogs can provide custom tools, processors, or output formatters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CogConfig {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub description: String,
    pub cog_type: CogType,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CogType {
    /// Processes input before sending to model
    PreProcessor,
    /// Processes model output before display
    PostProcessor,
    /// Provides custom tools for function calling
    ToolProvider,
    /// Custom sampling strategy
    Sampler,
}

impl Default for CogConfig {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: String::new(),
            enabled: true,
            description: String::new(),
            cog_type: CogType::ToolProvider,
        }
    }
}

// ─── Download Progress Types & Listener ──────────────────────────────────────

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DownloadProgress {
    Resolving { model_id: String },
    File {
        file_name:        String,
        file_index:       usize,
        total_files:      usize,
        downloaded_bytes: u64,
        total_bytes:      Option<u64>,
        cached:           bool,
    },
    Loading { step: String },
    Ready,
    Unloaded,
}
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window, js_name = frust_listen_progress)]
    fn frust_listen_progress(handler: &js_sys::Function);
}

fn listen_progress(stat_sig: RwSignal<String>, on_progress: impl Fn(DownloadProgress) + 'static) {
    spawn_local(async move {
        let handler = Closure::wrap(Box::new(move |payload: JsValue| {
            if let Ok(v) = serde_wasm_bindgen::from_value::<serde_json::Value>(payload) {
                // If the payload has a 'kind' field of 'error', our JS script caught an issue:
                if let Some(kind) = v.get("kind").and_then(|k| k.as_str()) {
                    if kind == "error" {
                        let msg = v.get("message").and_then(|m| m.as_str()).unwrap_or("Unknown Error");
                        stat_sig.set(format!("Tauri API Error: {}", msg));
                        return;
                    }
                }
                
                let inner = v.get("payload").cloned().unwrap_or(v);
                if let Ok(prog) = serde_json::from_value::<DownloadProgress>(inner) {
                    on_progress(prog);
                }
            }
        }) as Box<dyn Fn(JsValue)>);
        
        frust_listen_progress(handler.as_ref().unchecked_ref());
        handler.forget();
    });
}

fn format_bytes(b: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;
    
    let b_f64 = b as f64;
    
    if b_f64 >= TB {
        format!("{:.1} TB", b_f64 / TB)
    } else if b_f64 >= GB {
        format!("{:.1} GB", b_f64 / GB)
    } else if b_f64 >= MB {
        format!("{:.1} MB", b_f64 / MB)
    } else if b_f64 >= KB {
        format!("{:.0} KB", b_f64 / KB)
    } else {
        format!("{} B", b)
    }
}

// ─── SettingsPanel Component ──────────────────────────────────────────────────

#[component]
pub fn SettingsPanel(
    model_id:     RwSignal<String>,
    model_loaded: RwSignal<bool>,
    model_status: RwSignal<String>,
    sparsity:     RwSignal<SparsityConfig>,
    sampling:     RwSignal<SamplingParams>,
    use_custom_sampling: RwSignal<bool>,
    context_config: RwSignal<crate::app::ContextConfig>,
    cogs:         RwSignal<Vec<CogConfig>>,
    autopilot_enabled: RwSignal<bool>,
    web_search_config: RwSignal<crate::app::WebSearchConfig>,
) -> impl IntoView {

    let dl_prog = RwSignal::new(None::<DownloadProgress>);
    let installed_models = RwSignal::new(Vec::<String>::new());
    let cache_size = RwSignal::new(None::<u64>);
    let cache_dir = RwSignal::new(None::<String>);
    let clearing_cache = RwSignal::new(false);
    
    let show_all_models = RwSignal::new(false);
    let show_dropdown = RwSignal::new(false);
    let show_crew_setup = RwSignal::new(false);
    let show_all_cogs = RwSignal::new(false);
    
    // Fetch installed models on mount
    Effect::new(move |_| {
        let installed_sig = installed_models;
        spawn_local(async move {
            if let Ok(models) = crate::tauri_bridge::invoke::<serde_json::Value, Vec<String>>("get_installed_models", &serde_json::json!({})).await {
                installed_sig.set(models);
            }
        });
    });
    
    // Fetch cache info on mount
    Effect::new(move |_| {
        let cache_size_sig = cache_size;
        let cache_dir_sig = cache_dir;
        spawn_local(async move {
            if let Ok(size) = crate::tauri_bridge::get_cache_size().await {
                cache_size_sig.set(Some(size));
            }
            if let Ok(dir) = crate::tauri_bridge::get_cache_directory().await {
                cache_dir_sig.set(Some(dir));
            }
        });
    });
    
    // Clear cache handler
    let clear_cache = move |_: leptos::ev::MouseEvent| {
        let clearing_sig = clearing_cache;
        let cache_size_sig = cache_size;
        let installed_sig = installed_models;
        spawn_local(async move {
            clearing_sig.set(true);
            if let Ok(_bytes_freed) = crate::tauri_bridge::clear_model_cache().await {
                cache_size_sig.set(Some(0));
                installed_sig.set(Vec::new());
            }
            clearing_sig.set(false);
        });
    };
    
    // MCP Server state
    let mcp_servers = RwSignal::new(Vec::<McpServerConfig>::new());
    let show_add_mcp = RwSignal::new(false);
    let new_mcp_name = RwSignal::new(String::new());
    let new_mcp_command = RwSignal::new(String::new());
    let new_mcp_args = RwSignal::new(String::new());
    
    // Cogs state is now passed from parent (App)
    let cog_filter = RwSignal::new(String::new());
    let show_add_cog = RwSignal::new(false);
    let new_cog_name = RwSignal::new(String::new());
    let new_cog_desc = RwSignal::new(String::new());
    let new_cog_type = RwSignal::new(String::new());
    let cog_file_name = RwSignal::new(String::new());
    
    // Web search cog settings visibility
    let show_ws_settings = RwSignal::new(false);
    
    // ─── Remote Access State (from global context) ─────────────────────────────────────────
    let remote_ctx = use_context::<RemoteAccessContext>()
        .expect("RemoteAccessContext should be provided by App");
    
    // Crew custom roles
    let custom_roles = RwSignal::new(Vec::<(String, String, String)>::new()); // (name, description, model_id)
    let show_add_role = RwSignal::new(false);
    let new_role_name = RwSignal::new(String::new());
    let new_role_desc = RwSignal::new(String::new());
    let new_role_model = RwSignal::new(String::new());
    
    // Crew role assignments: role_name -> model_id
    let crew_assignments = RwSignal::new(std::collections::HashMap::<String, String>::new());

    // Listen to model progress
    let _ = Effect::new(move |_| {
        let loaded_sig = model_loaded;
        let stat_sig   = model_status;
        let prog_sig   = dl_prog;
        let cache_size_sig = cache_size;

        listen_progress(stat_sig, move |prog| {
            match &prog {
                DownloadProgress::Ready => {
                    loaded_sig.set(true);
                    stat_sig.set("Ready".into());
                    prog_sig.set(None);
                    // Refresh cache size after model loads
                    let cache_size_clone = cache_size_sig;
                    spawn_local(async move {
                        if let Ok(size) = crate::tauri_bridge::get_cache_size().await {
                            cache_size_clone.set(Some(size));
                        }
                    });
                }
                DownloadProgress::Loading { step } => {
                    stat_sig.set(step.clone());
                    prog_sig.set(Some(prog));
                }
                DownloadProgress::File { file_index, total_files, .. } => {
                    stat_sig.set(format!("Downloading ({}/{})", file_index, total_files));
                    prog_sig.set(Some(prog));
                }
                DownloadProgress::Resolving { .. } => {
                    stat_sig.set("Resolving...".into());
                    prog_sig.set(Some(prog));
                }
                DownloadProgress::Unloaded => {
                    loaded_sig.set(false);
                    stat_sig.set("Unloaded".into());
                    prog_sig.set(None);
                }
            }
        });
    });

    let load_model = move |_| {
        let id = model_id.get_untracked();
        let sp = sparsity.get_untracked();
        dl_prog.set(None);
        model_status.set("Starting…".into());
        spawn_local(async move {
            #[derive(Serialize)]
            struct Args { #[serde(rename="modelId")] model_id: String, sparsity: SparsityConfig }
            // The result will be Ok when ready, but progress events happen via listeners
            if let Err(e) = tauri_bridge::invoke_unit("load_model", &Args { model_id: id, sparsity: sp }).await {
                model_status.set(format!("Error: {e}"));
                dl_prog.set(None);
            }
        });
    };

    let unload_model = move |_| {
        spawn_local(async move {
            let _ = tauri_bridge::invoke_unit("unload_model", &json!({})).await;
            model_loaded.set(false);
            model_status.set("Unloaded".into());
            dl_prog.set(None);
        });
    };

    view! {
        <div style="display:flex;flex-direction:column;height:100%;padding:20px 16px;gap:24px;">

            // ── Remote Access Section (at top) ───────────────────────────────────────────────
            <div style="display:flex;flex-direction:column;gap:12px;">
                // Status row with toggle
                <div style="display:flex;align-items:center;justify-content:space-between;padding:10px 12px;background:rgba(255,255,255,0.02);border-radius:8px;">
                    <div style="display:flex;align-items:center;gap:10px;">
                        // Status indicator
                        <div style=move || format!(
                            "width:8px;height:8px;border-radius:50%;background:{};box-shadow:{};",
                            if remote_ctx.enabled.get() { "#22c55e" } else { "var(--text-3)" },
                            if remote_ctx.enabled.get() { "0 0 8px rgba(34,197,94,0.5)" } else { "none" }
                        )></div>
                        <div style="display:flex;flex-direction:column;gap:2px;">
                            <span style="font-size:12px;font-weight:500;color:var(--text-1);">"Remote Access"</span>
                            {move || {
                                let status = remote_ctx.status.get();
                                if let Some(ref s) = status {
                                    if let Some(ref url) = s.tunnel_url {
                                        return view! {
                                            <span style="font-size:10px;color:var(--text-3);max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                                                {url.clone()}
                                            </span>
                                        }.into_any();
                                    }
                                }
                                if remote_ctx.enabled.get() {
                                    view! { <span style="font-size:10px;color:var(--text-3);">"Connected"</span> }.into_any()
                                } else {
                                    view! { <span style="font-size:10px;color:var(--text-3);">"Configure via Settings"</span> }.into_any()
                                }
                            }}
                        </div>
                    </div>
                    // Toggle switch
                    <label style="display:flex;align-items:center;cursor:pointer;position:relative;">
                        <input
                            type="checkbox"
                            style="opacity:0;position:absolute;width:0;height:0;"
                            prop:checked=move || remote_ctx.enabled.get()
                            prop:disabled=move || remote_ctx.loading.get()
                            on:change=move |_| {
                                if !remote_ctx.enabled.get() && !remote_ctx.is_config_valid() {
                                    remote_ctx.show_settings_modal.set(true);
                                } else if remote_ctx.enabled.get() {
                                    remote_ctx.disable();
                                } else {
                                    remote_ctx.enable();
                                }
                            }
                        />
                        <div style=move || format!(
                            "width:40px;height:22px;background:{};border-radius:11px;position:relative;transition:all 0.2s;border:1px solid {};",
                            if remote_ctx.enabled.get() { "var(--or-3)" } else { "rgba(255,255,255,0.08)" },
                            if remote_ctx.enabled.get() { "rgba(255,140,0,0.3)" } else { "rgba(255,255,255,0.1)" }
                        )>
                            <div style=move || format!(
                                "width:16px;height:16px;background:{};border-radius:50%;position:absolute;top:2px;left:{};transition:all 0.2s;box-shadow:0 1px 3px rgba(0,0,0,0.3);",
                                if remote_ctx.enabled.get() { "white" } else { "var(--text-2)" },
                                if remote_ctx.enabled.get() { "21px" } else { "3px" }
                            )></div>
                        </div>
                    </label>
                </div>
                
                // Error display
                <Show when=move || remote_ctx.error.get().is_some()>
                    <div style="font-size:10px;color:#ef4444;padding:8px 12px 0;">
                        {move || remote_ctx.error.get().unwrap_or_default()}
                    </div>
                </Show>
                
                // QR Code display (show when enabled)
                <Show when=move || remote_ctx.enabled.get()>
                    <div style="display:flex;flex-direction:column;align-items:center;gap:8px;margin-top:4px;padding:12px;background:rgba(255,255,255,0.02);border-radius:8px;">
                        <span style="font-size:11px;color:var(--text-2);">"Scan to connect mobile app"</span>
                        {move || {
                            if let Some(ref qr_svg) = remote_ctx.qr_image.get() {
                                view! {
                                    <div
                                        style="width:120px;height:120px;background:white;border-radius:8px;display:flex;align-items:center;justify-content:center;padding:8px;"
                                        inner_html=qr_svg.clone()
                                    ></div>
                                }.into_any()
                            } else {
                                view! {
                                    <div style="width:120px;height:120px;background:rgba(255,255,255,0.05);border-radius:8px;display:flex;align-items:center;justify-content:center;">
                                        <span style="font-size:10px;color:var(--text-3);">"Loading..."</span>
                                    </div>
                                }.into_any()
                            }
                        }}
                    </div>
                </Show>
            </div>

            // ── Autopilot Mode (Automatic Model Switching) ───────────────────────────────
            <div style="display:flex;flex-direction:column;gap:8px;background:rgba(255,255,255,0.02);border:1px solid var(--border);border-radius:var(--radius-md);padding:12px;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div style="display:flex;align-items:center;gap:8px;">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--text-1);"><path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/><path d="M5 3v4"/><path d="M19 17v4"/><path d="M3 5h4"/><path d="M17 19h4"/></svg>
                        <span style="font-weight:600;color:var(--text-1);">"Autopilot Mode"</span>
                    </div>
                    <label style="display:flex;align-items:center;cursor:pointer;position:relative;">
                        <input
                            type="checkbox"
                            style="opacity:0;position:absolute;width:0;height:0;"
                            prop:checked=move || autopilot_enabled.get()
                            on:change=move |e| {
                                let el: web_sys::HtmlInputElement = event_target(&e);
                                autopilot_enabled.set(el.checked());
                            }
                        />
                        <div style=move || format!(
                            "width:36px;height:20px;background:{};border-radius:10px;position:relative;transition:background 0.2s;",
                            if autopilot_enabled.get() { "var(--or-3)" } else { "rgba(255,255,255,0.1)" }
                        )>
                            <div style=move || format!(
                                "width:16px;height:16px;background:{};border-radius:50%;position:absolute;top:2px;left:{};transition:left 0.2s;",
                                if autopilot_enabled.get() { "white" } else { "var(--text-3)" },
                                if autopilot_enabled.get() { "18px" } else { "2px" }
                            )></div>
                        </div>
                    </label>
                </div>
                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                    "Agents run autonomously across multiple modalities."
                </div>
                <button
                    class="btn btn-ghost"
                    style="font-size:11px;padding:6px 10px;height:auto;border-color:var(--border);color:var(--text-2);margin-top:4px;display:flex;align-items:center;justify-content:center;gap:6px;"
                    on:click=move |_| show_crew_setup.set(true)
                >
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
                    <span>"Setup your crew"</span>
                </button>
            </div>

            <div style="height:1px;background:var(--border);flex-shrink:0;"></div>

            // ── Model selection ────────────────────────────────────────────────
            <div style="display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="label">"Model"</span>
                    <button
                        class="btn btn-ghost"
                        style="font-size:10px;padding:2px 8px;height:22px;"
                        on:click=move |_| show_all_models.set(true)
                    >
                        "View All"
                    </button>
                </div>
                
                // Custom Scrollable Dropdown with Animated Arrow
                <div style="position:relative;">
                    <button
                        class="btn btn-ghost"
                        style="width:100%; justify-content:space-between; text-align:left; padding:9px 10px; font-size:12px; background:var(--bg-input); border-color:var(--border);"
                        on:click=move |_| show_dropdown.set(!show_dropdown.get())
                        prop:disabled=move || model_loaded.get() || dl_prog.get().is_some()
                    >
                        {move || {
                            let mid = model_id.get();
                            let installed = installed_models.get();
                            if let Some(m) = get_model_info(&mid) {
                                let is_installed = installed.iter().any(|s| s == m.id);
                                let icon_think = if m.supports_thinking() { " 🧠" } else { "" };
                                let icon_tool = if m.capabilities.tool_calling { " 🔧" } else { "" };
                                let icon_inst = if is_installed { " ✓" } else { "" };
                                format!("{}{}{}{}", m.label, icon_think, icon_tool, icon_inst)
                            } else {
                                "Select a model...".to_string()
                            }
                        }}
                        // Animated dropdown arrow (rotates when open)
                        <svg
                            class="accordion-arrow"
                            width="12"
                            height="12"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="var(--text-4)"
                            stroke-width="2.5"
                            stroke-linecap="round"
                            stroke-linejoin="round"
                            style=move || format!("transition: transform 0.2s ease; transform: rotate({}deg);", if show_dropdown.get() { 180 } else { 0 })
                        >
                            <polyline points="6 9 12 15 18 9"></polyline>
                        </svg>
                    </button>
                    
                    <Show when=move || show_dropdown.get()>
                        <>
                            <div style="position:fixed; inset:0; z-index:99;" on:click=move |_| show_dropdown.set(false)></div>
                            <div style="position:absolute; top:calc(100% + 4px); left:0; right:0; max-height:250px; overflow-y:auto; background:#11141d; border:1px solid var(--border); border-radius:var(--radius-sm); z-index:100; box-shadow:0 10px 30px rgba(0,0,0,0.5); display:flex; flex-direction:column;">
                                {move || {
                                    let installed = installed_models.get();
                                    MODELS.iter().map(move |m| {
                                        let is_installed = installed.iter().any(|s| s == m.id);
                                        let id_clone = m.id.to_string();
                                        view! {
                                            <button
                                                class="model-option"
                                                style=if is_installed { "background:transparent; border:none; padding:10px; text-align:left; font-size:12px; color:#22c55e; cursor:pointer; border-bottom:1px solid rgba(255,255,255,0.03); transition:background 0.2s;" } else { "background:transparent; border:none; padding:10px; text-align:left; font-size:12px; color:var(--text-1); cursor:pointer; border-bottom:1px solid rgba(255,255,255,0.03); transition:background 0.2s;" }
                                                on:click=move |_| {
                                                    model_id.set(id_clone.clone());
                                                    if let Some(info) = get_model_info(&id_clone) {
                                                        context_config.update(|c| c.thinking_supported = info.supports_thinking());
                                                    }
                                                    show_dropdown.set(false);
                                                }
                                            >
                                                {m.label}
                                                {if m.supports_thinking() { " 🧠" } else { "" }}
                                                {if m.capabilities.tool_calling { " 🔧" } else { "" }}
                                                {if is_installed { " ✓" } else { "" }}
                                            </button>
                                        }
                                    }).collect::<Vec<_>>()
                                }}
                            </div>
                        </>
                    </Show>
                </div>
                <style>".model-option:hover { background: rgba(255,255,255,0.05) !important; }"</style>
                
                // Model status indicator (installed/ready to download)
                {move || {
                    let mid = model_id.get();
                    let installed = installed_models.get();
                    let is_installed = installed.iter().any(|s| s == &mid);
                    
                    view! {
                        <div style="display:flex;align-items:center;gap:8px;margin-top:4px;">
                            {if is_installed {
                                view! {
                                    <span style="font-size:10px;padding:2px 8px;border-radius:12px;background:rgba(34,197,94,.15);color:#22c55e;border:1px solid rgba(34,197,94,.3);">
                                        "✓ Ready to load"
                                    </span>
                                }.into_any()
                            } else {
                                view! {
                                    <span style="font-size:10px;padding:2px 8px;border-radius:12px;background:rgba(255,255,255,.05);color:var(--text-3);border:1px solid rgba(255,255,255,.1);">
                                        "⬇ Download required"
                                    </span>
                                }.into_any()
                            }}
                        </div>
                    }.into_any()
                }}
                
                // Model capabilities indicator
                {move || {
                    let mid = model_id.get();
                    if let Some(info) = get_model_info(&mid) {
                        view! {
                            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px;">
                                {if info.supports_thinking() {
                                    view! {
                                        <span style="font-size:10px;padding:2px 8px;border-radius:12px;background:rgba(59,130,246,.15);color:#3b82f6;border:1px solid rgba(59,130,246,.3);">
                                            "🧠 Thinking"
                                        </span>
                                    }.into_any()
                                } else {
                                    view! { <span></span> }.into_any()
                                }}
                                {if info.capabilities.tool_calling {
                                    view! {
                                        <span style="font-size:10px;padding:2px 8px;border-radius:12px;background:rgba(34,197,94,.15);color:#22c55e;border:1px solid rgba(34,197,94,.3);">
                                            "🔧 Tools"
                                        </span>
                                    }.into_any()
                                } else {
                                    view! { <span></span> }.into_any()
                                }}
                                {if info.supports_multimodal() {
                                    view! {
                                        <span style="font-size:10px;padding:2px 8px;border-radius:12px;background:rgba(168,85,247,.15);color:#a855f7;border:1px solid rgba(168,85,247,.3);">
                                            "🖼️ Multimodal"
                                        </span>
                                    }.into_any()
                                } else {
                                    view! { <span></span> }.into_any()
                                }}
                            </div>
                        }.into_any()
                    } else {
                        view! { <span></span> }.into_any()
                    }
                }}

                <div style="display:flex;gap:8px;">
                    <button
                        id="load-btn"
                        class="btn btn-primary"
                        style="flex:1;"
                        on:click=load_model
                        prop:disabled=move || model_loaded.get() || dl_prog.get().is_some()
                    >"Load"</button>
                    <button
                        id="unload-btn"
                        class="btn btn-ghost"
                        style="flex:1;"
                        on:click=unload_model
                        prop:disabled=move || !model_loaded.get()
                    >"Unload"</button>
                </div>
            </div>

            // ── Download Progress Panel ─────────────────────────────────────────
            <Show when=move || dl_prog.get().is_some()>
                <div style="padding:16px;background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:var(--radius-md);display:flex;flex-direction:column;gap:10px;">
                    {move || match dl_prog.get().unwrap() {
                        DownloadProgress::Resolving { model_id } => view! {
                            <div style="font-size:11.5px;color:var(--text-2);">"Resolving index for "<span style="color:var(--text-1);">{model_id}</span>"…"</div>
                        }.into_any(),

                        DownloadProgress::File { file_name, file_index, total_files, downloaded_bytes, total_bytes, cached } => {
                            let pct = total_bytes.map(|t| (downloaded_bytes as f64 / t as f64 * 100.0).min(100.0)).unwrap_or(0.0);
                            view! {
                                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
                                    <span style="font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--text-1);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:140px;">
                                        {file_name}
                                    </span>
                                    <span style="font-size:10px;color:var(--text-3);">
                                        {format!("File {}/{}", file_index, total_files)}
                                    </span>
                                </div>
                                <div style="height:4px;background:rgba(255,255,255,.1);border-radius:2px;overflow:hidden;margin-bottom:6px;">
                                    <div style=format!("height:100%;width:{}%;background:var(--or-3);transition:width 0.2s;", pct)></div>
                                </div>
                                <div style="display:flex;justify-content:space-between;align-items:center;">
                                    <span style="font-size:10px;font-family:'JetBrains Mono',monospace;color:var(--text-2);">
                                        {if cached { "Cached offline".to_string() } else if let Some(t) = total_bytes {
                                            format!("{} / {}", format_bytes(downloaded_bytes), format_bytes(t))
                                        } else {
                                            format!("{} downloaded", format_bytes(downloaded_bytes))
                                        }}
                                    </span>
                                    {if !cached {
                                        view! { <span style="font-size:10px;color:var(--or-3);font-family:'JetBrains Mono',monospace;">{format!("{:.0}%", pct)}</span> }.into_any()
                                    } else {
                                        view! { <span></span> }.into_any()
                                    }}
                                </div>
                            }.into_any()
                        }

                        DownloadProgress::Loading { step } => view! {
                            <div style="display:flex;flex-direction:column;gap:8px;">
                                <div style="font-size:11.5px;color:var(--or-3);font-family:'JetBrains Mono',monospace;">"Loading weights to RAM"</div>
                                <div style="font-size:11px;color:var(--text-2);">{step}</div>
                                <div style="height:4px;background:rgba(255,107,43,.2);border-radius:2px;overflow:hidden;margin-top:2px;">
                                    <div style="height:100%;width:100%;background:var(--or-3);animation:pulse 1.5s infinite;"></div>
                                </div>
                            </div>
                        }.into_any(),

                        _ => view! { <div></div> }.into_any()
                    }}
                </div>
            </Show>

            // ── Model Cache Management (Minimal Inline) ──────────────────────────────
            <div style="display:flex;align-items:center;justify-content:space-between;margin-top:4px;">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="font-size:11px;color:var(--text-3);">"Cache size:"</span>
                    {move || {
                        let size = cache_size.get();
                        let size_str = size.map(|s| format_bytes(s)).unwrap_or_else(|| "—".to_string());
                        view! {
                            <div style="display:flex;align-items:center;gap:6px;">
                                <span style="font-size:11px;color:var(--text-2);font-family:'JetBrains Mono',monospace;">
                                    {size_str}
                                </span>
                                {move || {
                                    let dir = cache_dir.get().unwrap_or_default();
                                    view! {
                                        <div style="display:flex;align-items:center;gap:4px;">
                                            <span 
                                                title=format!("Models are stored at: {}", dir)
                                                style="color:var(--text-4);cursor:help;font-size:10px;background:rgba(255,255,255,.05);width:14px;height:14px;display:flex;align-items:center;justify-content:center;border-radius:50%;"
                                            >
                                                "?"
                                            </span>
                                            <button
                                                title="Change cache location"
                                                style="padding:2px;min-width:unset;height:auto;color:var(--text-4);background:transparent;border:none;cursor:pointer;"
                                                on:click=move |_| {
                                                    spawn_local(async move {
                                                        let _ = crate::tauri_bridge::invoke::<serde_json::Value, String>("change_cache_directory", &serde_json::json!({})).await;
                                                        // Refresh directories after user closes dialogue
                                                        if let Ok(dir) = crate::tauri_bridge::get_cache_directory().await {
                                                            cache_dir.set(Some(dir));
                                                        }
                                                        if let Ok(size) = crate::tauri_bridge::get_cache_size().await {
                                                            cache_size.set(Some(size));
                                                        }
                                                    });
                                                }
                                            >
                                                <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
                                                    <path d="M19.14,12.94c0.04-0.3,0.06-0.61,0.06-0.94c0-0.32-0.02-0.64-0.06-0.94l2.03-1.58c0.18-0.14,0.23-0.41,0.12-0.61 l-1.92-3.32c-0.12-0.22-0.37-0.29-0.59-0.22l-2.39,0.96c-0.5-0.38-1.03-0.7-1.62-0.94L14.4,2.81c-0.04-0.24-0.24-0.41-0.48-0.41 h-3.84c-0.24,0-0.43,0.17-0.47,0.41L9.25,5.35C8.66,5.59,8.12,5.92,7.63,6.29L5.24,5.33c-0.22-0.08-0.47,0-0.59,0.22L2.73,8.87 C2.62,9.08,2.66,9.34,2.86,9.48l2.03,1.58C4.84,11.36,4.8,11.69,4.8,12s0.02,0.64,0.06,0.94l-2.03,1.58 c-0.18,0.14-0.23,0.41-0.12,0.61l1.92,3.32c0.12,0.22,0.37,0.29,0.59,0.22l2.39-0.96c0.5,0.38,1.03,0.7,1.62,0.94l0.36,2.54 c0.05,0.24,0.24,0.41,0.48,0.41h3.84c0.24,0,0.44-0.17,0.47-0.41l0.36-2.54c0.59-0.24,1.13-0.56,1.62-0.94l2.39,0.96 c0.22,0.08,0.47,0,0.59-0.22l1.92-3.32c0.12-0.22,0.07-0.49-0.12-0.61L19.14,12.94z M12,15.6c-1.98,0-3.6-1.62-3.6-3.6 s1.62-3.6,3.6-3.6s3.6,1.62,3.6,3.6S13.98,15.6,12,15.6z"/>
                                                </svg>
                                            </button>
                                        </div>
                                    }.into_any()
                                }}
                            </div>
                        }
                    }}
                </div>
                
                <button
                    class="btn btn-ghost"
                    style="font-size:10px;padding:4px 8px;color:#ef4444;height:auto;"
                    on:click=clear_cache
                    prop:disabled=move || clearing_cache.get() || model_loaded.get()
                >
                    {move || if clearing_cache.get() { "Clearing..." } else { "Clear Cache" }}
                </button>
            </div>

            // ── Advanced Settings (collapsible) ──────────────────────────────────────────────
            <details style="margin-top:8px;">
                <summary style="cursor:pointer;color:var(--text-3);font-size:12px;font-weight:500;user-select:none;display:flex;align-items:center;justify-content:space-between;outline:none;">
                    <span>"Advanced Settings"</span>
                    <svg class="accordion-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--text-4)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
                </summary>
                
                <div style="display:flex;flex-direction:column;gap:20px;margin-top:16px;">
                    
                    // ── KV Sparsification ──────────────────────────────────────────────
                    <div style="display:flex;flex-direction:column;gap:14px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;">
                            <span class="label">"KV Sparsification"</span>
                            <Show when=move || sparsity.get().enabled>
                                <span style="font-size:10px;padding:2px 8px;border-radius:20px;background:rgba(255,107,43,.12);color:var(--or-3);border:1px solid rgba(255,107,43,.2);">
                                    "ACTIVE"
                                </span>
                            </Show>
                        </div>

                        <label style="display:flex;align-items:center;gap:10px;cursor:pointer;">
                            <input
                                id="sparsity-toggle"
                                type="checkbox"
                                prop:checked=move || sparsity.get().enabled
                                on:change=move |e| {
                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                    sparsity.update(|s| s.enabled = el.checked());
                                }
                            />
                            <span style="font-size:13px;color:var(--text-2);">"Enable pruning"</span>
                            <span class="value-tag" style="margin-left:auto;">
                                {move || format!("{:.0}%", sparsity.get().eviction_ratio * 100.0)}
                            </span>
                        </label>

                        <Show when=move || sparsity.get().enabled>
                            <div style="display:flex;flex-direction:column;gap:12px;padding:12px;background:rgba(255,107,43,.04);border:1px solid rgba(255,107,43,.1);border-radius:var(--radius-md);">
                                <div>
                                    <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                                        <span style="font-size:12px;color:var(--text-2);">"Eviction ratio"</span>
                                        <span class="value-tag">{move || format!("{:.0}%", sparsity.get().eviction_ratio * 100.0)}</span>
                                    </div>
                                    <input
                                        id="eviction-slider"
                                        type="range" min="5" max="60" step="5"
                                        prop:value=move || (sparsity.get().eviction_ratio * 100.0) as u32
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            sparsity.update(|s| s.eviction_ratio = el.value().parse::<f64>().unwrap_or(30.0) / 100.0);
                                        }
                                    />
                                </div>

                                <div>
                                    <span style="font-size:12px;color:var(--text-2);display:block;margin-bottom:6px;">"Strategy"</span>
                                    <select
                                        id="strategy-select"
                                        style="font-size:12px;padding:7px 10px;"
                                        on:change=move |e| {
                                            let el: web_sys::HtmlSelectElement = event_target(&e);
                                            sparsity.update(|s| s.strategy = el.value());
                                        }
                                    >
                                        <option value="top_k" style="background:#0c0e15;">"TopK — L2-norm saliency"</option>
                                        <option value="importance_based" style="background:#0c0e15;">"Importance — dot-product"</option>
                                    </select>
                                </div>

                                <div>
                                    <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                                        <span style="font-size:12px;color:var(--text-2);">"Prune interval"</span>
                                        <span class="value-tag">{move || format!("every {}tok", sparsity.get().prune_interval)}</span>
                                    </div>
                                    <input
                                        id="interval-slider"
                                        type="range" min="16" max="256" step="16"
                                        prop:value=move || sparsity.get().prune_interval as u32
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            sparsity.update(|s| s.prune_interval = el.value().parse().unwrap_or(64));
                                        }
                                    />
                                </div>
                            </div>
                        </Show>
                    </div>

                    <div style="height:1px;background:var(--border);flex-shrink:0;"></div>

                    // ── Sampling ──────────────────────────────────────────────────────
                    <div style="display:flex;flex-direction:column;gap:14px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span class="label">"Sampling"</span>
                            <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
                                <input
                                    type="checkbox"
                                    checked=move || use_custom_sampling.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        use_custom_sampling.set(el.checked());
                                    }
                                />
                                <span style="font-size:11px;color:var(--text-2);">"Custom"</span>
                            </label>
                        </div>
                        
                        // Show sampling controls only when custom is enabled
                        <Show when=move || use_custom_sampling.get()>
                            <div style="padding:8px;background:rgba(255,255,255,0.03);border-radius:var(--radius-sm);">
                                <div style="font-size:11px;color:var(--text-3);margin-bottom:10px;">
                                    "Override model defaults"
                                </div>
                                <div>
                                    <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                                        <span style="font-size:12px;color:var(--text-2);">"Temperature"</span>
                                        <span class="value-tag">{move || format!("{:.2}", sampling.get().temperature)}</span>
                                    </div>
                                    <input
                                        id="temp-slider"
                                        type="range" min="0" max="200" step="5"
                                        prop:value=move || (sampling.get().temperature * 100.0) as u32
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            sampling.update(|s| s.temperature = el.value().parse::<f64>().unwrap_or(70.0) / 100.0);
                                        }
                                    />
                                </div>

                                <div style="margin-top:12px;">
                                    <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                                        <span style="font-size:12px;color:var(--text-2);">"Top-P"</span>
                                        <span class="value-tag">{move || format!("{:.2}", sampling.get().top_p)}</span>
                                    </div>
                                    <input
                                        id="topp-slider"
                                        type="range" min="50" max="100" step="1"
                                        prop:value=move || (sampling.get().top_p * 100.0) as u32
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            sampling.update(|s| s.top_p = el.value().parse::<f64>().unwrap_or(90.0) / 100.0);
                                        }
                                    />
                                </div>
                            </div>
                        </Show>
                        
                        // Show info when using model defaults
                        <Show when=move || !use_custom_sampling.get()>
                            <div style="font-size:11px;color:var(--text-3);padding:8px;background:rgba(255,255,255,0.02);border-radius:var(--radius-sm);">
                                "Using model-optimized defaults (enable Custom to override)"
                            </div>
                        </Show>
                    </div>
                    
                    <div style="height:1px;background:var(--border);flex-shrink:0;"></div>
                    
                    // ── Context Settings ─────────────────────────────────────────────────
                    <div style="display:flex;flex-direction:column;gap:14px;">
                        <span class="label">"Context"</span>
                        
                        <div>
                            <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                                <span style="font-size:12px;color:var(--text-2);">"Max Context Length"</span>
                                <span class="value-tag">{move || format!("{} tokens", context_config.get().max_context_length)}</span>
                            </div>
                            // Preset dropdown
                            <select
                                id="context-length-select"
                                style="font-size:12px;padding:7px 10px;width:100%;margin-bottom:8px;"
                                on:change=move |e| {
                                    let el: web_sys::HtmlSelectElement = event_target(&e);
                                    let val = el.value();
                                    if val != "custom" {
                                        context_config.update(|c| {
                                            c.max_context_length = val.parse().unwrap_or(4096);
                                        });
                                    }
                                }
                            >
                                <option value="2048" style="background:#0c0e15;">"2048 tokens (Low VRAM)"</option>
                                <option value="4096" selected style="background:#0c0e15;">"4096 tokens (Default)"</option>
                                <option value="8192" style="background:#0c0e15;">"8192 tokens (Mid-Range)"</option>
                                <option value="16384" style="background:#0c0e15;">"16384 tokens (High-End)"</option>
                                <option value="32768" style="background:#0c0e15;">"32768 tokens (Enthusiast)"</option>
                                <option value="65536" style="background:#0c0e15;">"65536 tokens (Maximum)"</option>
                                <option value="custom" style="background:#0c0e15;">"Custom…"</option>
                            </select>
                            // Custom input field
                            <div style="display:flex;gap:8px;align-items:center;">
                                <input
                                    id="context-length-custom"
                                    type="number"
                                    min="512"
                                    max="131072"
                                    step="512"
                                    placeholder="Custom tokens…"
                                    style="font-size:12px;padding:7px 10px;flex:1;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        if let Ok(val) = el.value().parse::<usize>() {
                                            if val >= 512 && val <= 131072 {
                                                context_config.update(|c| {
                                                    c.max_context_length = val;
                                                });
                                            }
                                        }
                                    }
                                />
                                <span style="font-size:11px;color:var(--text-3);">"tokens"</span>
                            </div>
                            <div style="font-size:10px;color:var(--text-4);margin-top:6px;">
                                "Range: 512 – 131,072 tokens. Higher values require more VRAM."
                            </div>
                        </div>
                        
                        <label style="display:flex;align-items:center;gap:10px;cursor:pointer;">
                            <input
                                type="checkbox"
                                prop:checked=move || context_config.get().auto_condense_threshold.is_some()
                                on:change=move |e| {
                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                    context_config.update(|c| {
                                        c.auto_condense_threshold = if el.checked() { Some(0.8) } else { None };
                                    });
                                }
                            />
                            <span style="font-size:13px;color:var(--text-2);">"Auto-condense context"</span>
                        </label>
                        
                        <Show when=move || context_config.get().auto_condense_threshold.is_some()>
                            <div style="padding:10px;background:rgba(255,255,255,.03);border-radius:var(--radius-sm);">
                                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                                    <span style="font-size:11px;color:var(--text-3);">"Condense at"</span>
                                    <span style="font-size:11px;color:var(--text-2);">
                                        {move || format!("{}% capacity", (context_config.get().auto_condense_threshold.unwrap_or(0.8) * 100.0) as u32)}
                                    </span>
                                </div>
                                <input
                                    type="range" min="50" max="95" step="5"
                                    prop:value=move || (context_config.get().auto_condense_threshold.unwrap_or(0.8) * 100.0) as u32
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        context_config.update(|c| {
                                            c.auto_condense_threshold = Some(el.value().parse::<f64>().unwrap_or(80.0) / 100.0);
                                        });
                                    }
                                />
                                <div style="font-size:10px;color:var(--text-4);margin-top:6px;">
                                    "Automatically summarize old context when threshold is reached"
                                </div>
                            </div>
                        </Show>
                    </div>
                </div>
            </details>

            // ── Extensions Section (MCP Servers & Cogs) ─────────────────────────────────────
            <details style="margin-top:8px;" open=true>
                <summary style="cursor:pointer;color:var(--text-3);font-size:12px;font-weight:500;user-select:none;display:flex;align-items:center;justify-content:space-between;outline:none;">
                    <div style="display:flex;align-items:center;gap:6px;">
                        <span>"Extensions"</span>
                        <span style="font-size:10px;background:rgba(255,107,43,.1);color:var(--or-3);padding:1px 6px;border-radius:8px;">"BETA"</span>
                    </div>
                    <svg class="accordion-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--text-4)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
                </summary>
                
                <div style="display:flex;flex-direction:column;gap:20px;margin-top:16px;">
                    
                    // ── MCP Servers ──────────────────────────────────────────────
                    <div style="display:flex;flex-direction:column;gap:14px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;">
                            <span class="label">"MCP Servers"</span>
                            <span style="font-size:10px;color:var(--text-4);">"Model Context Protocol"</span>
                        </div>
                        
                        <div style="font-size:11px;color:var(--text-3);line-height:1.5;padding:10px;background:rgba(255,255,255,.02);border-radius:var(--radius-sm);border:1px solid var(--border);">
                            "MCP servers provide tools, resources, and prompts to extend the inference engine. Configure external tools like file systems, databases, or API integrations."
                        </div>
                        
                        // MCP Server list
                        <div style="display:flex;flex-direction:column;gap:8px;">
                            <For
                                each=move || mcp_servers.get()
                                key=|s| s.id.clone()
                                children=move |server| {
                                    let server_id_for_toggle = server.id.clone();
                                    let server_id_for_delete = server.id.clone();
                                    let server_enabled = server.enabled;
                                    view! {
                                        <div style="display:flex;align-items:center;gap:10px;padding:10px;background:rgba(255,255,255,.02);border:1px solid var(--border);border-radius:var(--radius-sm);">
                                            <input
                                                type="checkbox"
                                                checked=server_enabled
                                                on:change=move |_| {
                                                    let id = server_id_for_toggle.clone();
                                                    mcp_servers.update(|servers| {
                                                        if let Some(s) = servers.iter_mut().find(|s| s.id == id) {
                                                            s.enabled = !s.enabled;
                                                        }
                                                    });
                                                }
                                            />
                                            <div style="flex:1;">
                                                <div style="font-size:12px;color:var(--text-2);">{server.name.clone()}</div>
                                                <div style="font-size:10px;color:var(--text-4);">{server.command.clone()}</div>
                                            </div>
                                            <button
                                                style="background:transparent;border:none;color:var(--text-4);cursor:pointer;padding:4px;font-size:14px;"
                                                on:click=move |_| {
                                                    let id = server_id_for_delete.clone();
                                                    mcp_servers.update(|servers| {
                                                        servers.retain(|s| s.id != id);
                                                    });
                                                }
                                            >
                                                "×"
                                            </button>
                                        </div>
                                    }
                                }
                            />
                        </div>
                        
                        // Add MCP Server Form
                        <Show when=move || show_add_mcp.get()>
                            <div style="padding:12px;background:rgba(18,20,28,0.98);border:1px solid rgba(255,255,255,0.15);border-radius:var(--radius-md);display:flex;flex-direction:column;gap:10px;">
                                <input
                                    type="text"
                                    placeholder="Server name (e.g., filesystem)"
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    prop:value=move || new_mcp_name.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        new_mcp_name.set(el.value());
                                    }
                                />
                                <input
                                    type="text"
                                    placeholder="Command (e.g., npx -y @modelcontextprotocol/server-filesystem)"
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    prop:value=move || new_mcp_command.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        new_mcp_command.set(el.value());
                                    }
                                />
                                <input
                                    type="text"
                                    placeholder="Arguments (space-separated, optional)"
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    prop:value=move || new_mcp_args.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        new_mcp_args.set(el.value());
                                    }
                                />
                                <div style="display:flex;gap:8px;">
                                    <button
                                        class="btn btn-primary"
                                        style="flex:1;font-size:11px;padding:8px 12px;"
                                        on:click=move |_| {
                                            let name = new_mcp_name.get();
                                            let command = new_mcp_command.get();
                                            let args: Vec<String> = new_mcp_args.get().split_whitespace().map(String::from).collect();
                                            
                                            if !name.is_empty() && !command.is_empty() {
                                                mcp_servers.update(|servers| {
                                                    servers.push(McpServerConfig {
                                                        id: uuid::Uuid::new_v4().to_string(),
                                                        name,
                                                        enabled: true,
                                                        command,
                                                        args,
                                                        env: std::collections::HashMap::new(),
                                                    });
                                                });
                                                new_mcp_name.set(String::new());
                                                new_mcp_command.set(String::new());
                                                new_mcp_args.set(String::new());
                                                show_add_mcp.set(false);
                                            }
                                        }
                                    >
                                        "Add Server"
                                    </button>
                                    <button
                                        class="btn btn-ghost"
                                        style="font-size:11px;padding:8px 12px;"
                                        on:click=move |_| show_add_mcp.set(false)
                                    >
                                        "Cancel"
                                    </button>
                                </div>
                            </div>
                        </Show>
                        
                        <button
                            class="btn btn-ghost"
                            style="font-size:11px;padding:8px 12px;"
                            on:click=move |_| show_add_mcp.set(true)
                        >
                            "+ Add MCP Server"
                        </button>
                    </div>

                    <div style="height:1px;background:var(--border);flex-shrink:0;"></div>

                    // ── Cogs (Plugins) ─────────────────────────────────────────────
                    <div style="display:flex;flex-direction:column;gap:14px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;">
                            <span class="label">"Cogs (Plugins)"</span>
                            <button class="btn btn-ghost" style="font-size:10px;padding:2px 8px;height:22px;" on:click=move |_| show_all_cogs.set(true)>"View All"</button>
                        </div>
                        
                        // Cog type filters
                        <div style="display:flex;gap:6px;flex-wrap:wrap;">
                            <button
                                style=move || format!("font-size:10px;padding:4px 10px;border-radius:12px;border:1px solid {};background:{};color:{};",
                                    if cog_filter.get().is_empty() { "var(--or-3)" } else { "var(--border)" },
                                    if cog_filter.get().is_empty() { "rgba(255,107,43,.1)" } else { "transparent" },
                                    if cog_filter.get().is_empty() { "var(--or-3)" } else { "var(--text-3)" },
                                )
                                on:click=move |_| cog_filter.set(String::new())
                            >
                                "All"
                            </button>
                            <button
                                style=move || format!("font-size:10px;padding:4px 10px;border-radius:12px;border:1px solid {};background:{};color:{};",
                                    if cog_filter.get() == "tool" { "var(--or-3)" } else { "var(--border)" },
                                    if cog_filter.get() == "tool" { "rgba(255,107,43,.1)" } else { "transparent" },
                                    if cog_filter.get() == "tool" { "var(--or-3)" } else { "var(--text-3)" },
                                )
                                on:click=move |_| cog_filter.set("tool".to_string())
                            >
                                "Tools"
                            </button>
                            <button
                                style=move || format!("font-size:10px;padding:4px 10px;border-radius:12px;border:1px solid {};background:{};color:{};",
                                    if cog_filter.get() == "pre" { "var(--or-3)" } else { "var(--border)" },
                                    if cog_filter.get() == "pre" { "rgba(255,107,43,.1)" } else { "transparent" },
                                    if cog_filter.get() == "pre" { "var(--or-3)" } else { "var(--text-3)" },
                                )
                                on:click=move |_| cog_filter.set("pre".to_string())
                            >
                                "Pre-processors"
                            </button>
                            <button
                                style=move || format!("font-size:10px;padding:4px 10px;border-radius:12px;border:1px solid {};background:{};color:{};",
                                    if cog_filter.get() == "post" { "var(--or-3)" } else { "var(--border)" },
                                    if cog_filter.get() == "post" { "rgba(255,107,43,.1)" } else { "transparent" },
                                    if cog_filter.get() == "post" { "var(--or-3)" } else { "var(--text-3)" },
                                )
                                on:click=move |_| cog_filter.set("post".to_string())
                            >
                                "Post-processors"
                            </button>
                        </div>
                        
                        // Cog list
                        <div style="display:flex;flex-direction:column;gap:8px;">
                            <For
                                each=move || cogs.get()
                                key=|c| c.id.clone()
                                children=move |cog| {
                                    let cog_id_for_toggle = cog.id.clone();
                                    let cog_id_for_delete = cog.id.clone();
                                    let cog_type_label = match &cog.cog_type {
                                        CogType::PreProcessor => "Pre",
                                        CogType::PostProcessor => "Post",
                                        CogType::ToolProvider => "Tool",
                                        CogType::Sampler => "Sampler",
                                    };
                                    let cog_id_for_checked = cog.id.clone();
                                    let cog_name = cog.name.clone();
                                    let cog_desc = cog.description.clone();
                                    view! {
                                        <div title=cog_desc style="display:flex;align-items:center;gap:10px;padding:10px;background:rgba(255,255,255,.02);border:1px solid var(--border);border-radius:var(--radius-sm);">
                                            <input
                                                type="checkbox"
                                                checked=move || cogs.with(|list| list.iter().find(|c| c.id == cog_id_for_checked).map(|c| c.enabled).unwrap_or(false))
                                                on:change=move |_| {
                                                    let id = cog_id_for_toggle.clone();
                                                    cogs.update(|cogs_list| {
                                                        if let Some(c) = cogs_list.iter_mut().find(|c| c.id == id) {
                                                            c.enabled = !c.enabled;
                                                            web_sys::console::log_1(&format!("[Cog Toggle] {} enabled: {}", id, c.enabled).into());
                                                        }
                                                    });
                                                }
                                            />
                                            <div style="flex:1;display:flex;align-items:center;gap:8px;">
                                                <div style="font-size:12px;color:var(--text-2);">{cog_name}</div>
                                                <button
                                                    title="Cog settings"
                                                    style="background:transparent;border:none;cursor:pointer;padding:2px;display:flex;align-items:center;color:var(--text-4);transition:color .2s;"
                                                    on:click={
                                                        let cog_id = cog.id.clone();
                                                        move |_| {
                                                            if cog_id == "builtin-web-search" {
                                                                show_ws_settings.update(|v| *v = !*v);
                                                            }
                                                            // Med-Triage opens the panel directly when clicking settings
                                                            if cog_id == "builtin-med-triage" {
                                                                // Signal to open med-triage panel - handled via context
                                                                web_sys::console::log_1(&"Med-Triage settings clicked".into());
                                                            }
                                                        }
                                                    }
                                                >
                                                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
                                                </button>
                                            </div>
                                            <span style="font-size:9px;padding:2px 6px;border-radius:8px;background:rgba(59,130,246,.1);color:#3b82f6;">
                                                {cog_type_label}
                                            </span>
                                            <button
                                                style="background:transparent;border:none;color:var(--text-4);cursor:pointer;padding:4px;font-size:14px;"
                                                on:click=move |_| {
                                                    let id = cog_id_for_delete.clone();
                                                    cogs.update(|cogs_list| {
                                                        cogs_list.retain(|c| c.id != id);
                                                    });
                                                }
                                            >
                                                "×"
                                            </button>
                                        </div>
                                        // Inline web search settings panel
                                        {let cog_is_ws = cog.id.clone();
                                         move || {
                                            if cog_is_ws == "builtin-web-search" && show_ws_settings.get() {
                                                view! {
                                                    <div style="padding:12px;background:rgba(255,107,43,.04);border:1px solid rgba(255,107,43,.1);border-radius:var(--radius-sm);margin-top:8px;display:flex;flex-direction:column;gap:10px;">
                                                        <div style="font-size:11px;font-weight:600;color:var(--or-3);letter-spacing:0.5px;">"WEB SEARCH SETTINGS"</div>
                                                        
                                                        // Max Results slider
                                                        <div>
                                                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                                                <span style="font-size:11px;color:var(--text-2);">"Max Results"</span>
                                                                <span class="value-tag">{move || format!("{}", web_search_config.get().max_results)}</span>
                                                            </div>
                                                            <input
                                                                type="range" min="1" max="15" step="1"
                                                                prop:value=move || web_search_config.get().max_results as u32
                                                                on:input=move |e| {
                                                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                                                    web_search_config.update(|c| c.max_results = el.value().parse().unwrap_or(7));
                                                                }
                                                            />
                                                        </div>
                                                        
                                                        // Search Timeout slider
                                                        <div>
                                                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                                                <span style="font-size:11px;color:var(--text-2);">"Search Timeout"</span>
                                                                <span class="value-tag">{move || format!("{}s", web_search_config.get().search_timeout_secs)}</span>
                                                            </div>
                                                            <input
                                                                type="range" min="2" max="15" step="1"
                                                                prop:value=move || web_search_config.get().search_timeout_secs as u32
                                                                on:input=move |e| {
                                                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                                                    web_search_config.update(|c| c.search_timeout_secs = el.value().parse().unwrap_or(5));
                                                                }
                                                            />
                                                        </div>
                                                        
                                                        // Page Fetch Timeout slider
                                                        <div>
                                                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                                                <span style="font-size:11px;color:var(--text-2);">"Page Fetch Timeout"</span>
                                                                <span class="value-tag">{move || format!("{}s", web_search_config.get().fetch_timeout_secs)}</span>
                                                            </div>
                                                            <input
                                                                type="range" min="1" max="10" step="1"
                                                                prop:value=move || web_search_config.get().fetch_timeout_secs as u32
                                                                on:input=move |e| {
                                                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                                                    web_search_config.update(|c| c.fetch_timeout_secs = el.value().parse().unwrap_or(4));
                                                                }
                                                            />
                                                        </div>
                                                        
                                                        // Enrich Top N slider
                                                        <div>
                                                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                                                <span style="font-size:11px;color:var(--text-2);">"Enrich Top N"</span>
                                                                <span class="value-tag">{move || format!("{} pages", web_search_config.get().enrich_top_n)}</span>
                                                            </div>
                                                            <input
                                                                type="range" min="0" max="10" step="1"
                                                                prop:value=move || web_search_config.get().enrich_top_n as u32
                                                                on:input=move |e| {
                                                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                                                    web_search_config.update(|c| c.enrich_top_n = el.value().parse().unwrap_or(3));
                                                                }
                                                            />
                                                        </div>
                                                        
                                                        // Safe Search toggle
                                                        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
                                                            <input
                                                                type="checkbox"
                                                                prop:checked=move || web_search_config.get().safe_search
                                                                on:change=move |e| {
                                                                    let el: web_sys::HtmlInputElement = event_target(&e);
                                                                    web_search_config.update(|c| c.safe_search = el.checked());
                                                                }
                                                            />
                                                            <span style="font-size:11px;color:var(--text-2);">"Safe Search"</span>
                                                        </label>
                                                        
                                                        <div style="font-size:10px;color:var(--text-4);line-height:1.4;">
                                                            "Configure how many sources to fetch and how aggressively to enrich results with page content."
                                                        </div>
                                                    </div>
                                                }.into_any()
                                            } else {
                                                view! { <span></span> }.into_any()
                                            }
                                         }}
                                    }
                                }
                            />
                        </div>
                        
                        // Add Cog Form
                        <Show when=move || show_add_cog.get()>
                            <div style="padding:12px;background:rgba(18,20,28,0.98);border:1px solid rgba(255,255,255,0.15);border-radius:var(--radius-md);display:flex;flex-direction:column;gap:10px;">
                                <div style="font-size:12px;font-weight:500;color:var(--text-2);">"Install New Cog"</div>
                                <input
                                    type="text"
                                    placeholder="Cog name"
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    prop:value=move || new_cog_name.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        new_cog_name.set(el.value());
                                    }
                                />
                                <input
                                    type="text"
                                    placeholder="Description"
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                    prop:value=move || new_cog_desc.get()
                                    on:input=move |e| {
                                        let el: web_sys::HtmlInputElement = event_target(&e);
                                        new_cog_desc.set(el.value());
                                    }
                                />
                                <select
                                    style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(12,14,21,1);color:var(--text-1);"
                                    on:change=move |e| {
                                        let el: web_sys::HtmlSelectElement = event_target(&e);
                                        new_cog_type.set(el.value());
                                    }
                                >
                                    <option value="tool" style="background:#0c0e15;">"Tool Provider"</option>
                                    <option value="pre" style="background:#0c0e15;">"Pre-Processor"</option>
                                    <option value="post" style="background:#0c0e15;">"Post-Processor"</option>
                                    <option value="sampler" style="background:#0c0e15;">"Custom Sampler"</option>
                                </select>
                                
                                // Custom cog upload section
                                <div style="border-top:1px solid var(--border);padding-top:10px;margin-top:4px;">
                                    <div style="font-size:11px;color:var(--text-3);margin-bottom:8px;">"Or specify a custom cog file path:"</div>
                                    <input
                                        type="text"
                                        placeholder="Path to .wasm, .js, or .json file"
                                        style="font-size:11px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);width:100%;"
                                        prop:value=move || cog_file_name.get()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            cog_file_name.set(el.value());
                                        }
                                    />
                                    <Show when=move || !cog_file_name.get().is_empty()>
                                        <div style="font-size:10px;color:var(--or-3);margin-top:6px;">
                                            {move || format!("File: {}", cog_file_name.get())}
                                        </div>
                                    </Show>
                                </div>
                                
                                <div style="display:flex;gap:8px;margin-top:4px;">
                                    <button
                                        class="btn btn-primary"
                                        style="flex:1;font-size:11px;padding:8px 12px;"
                                        on:click=move |_| {
                                            let name = new_cog_name.get();
                                            let desc = new_cog_desc.get();
                                            let cog_type = match new_cog_type.get().as_str() {
                                                "pre" => CogType::PreProcessor,
                                                "post" => CogType::PostProcessor,
                                                "sampler" => CogType::Sampler,
                                                _ => CogType::ToolProvider,
                                            };
                                            
                                            if !name.is_empty() {
                                                cogs.update(|cogs_list| {
                                                    cogs_list.push(CogConfig {
                                                        id: uuid::Uuid::new_v4().to_string(),
                                                        name,
                                                        enabled: true,
                                                        description: if desc.is_empty() { "Custom cog".to_string() } else { desc },
                                                        cog_type,
                                                    });
                                                });
                                                new_cog_name.set(String::new());
                                                new_cog_desc.set(String::new());
                                                new_cog_type.set("tool".to_string());
                                                cog_file_name.set(String::new());
                                                show_add_cog.set(false);
                                            }
                                        }
                                    >
                                        "Install Cog"
                                    </button>
                                    <button
                                        class="btn btn-ghost"
                                        style="font-size:11px;padding:8px 12px;"
                                        on:click=move |_| {
                                            show_add_cog.set(false);
                                            cog_file_name.set(String::new());
                                        }
                                    >
                                        "Cancel"
                                    </button>
                                </div>
                            </div>
                        </Show>
                        
                        <button
                            class="btn btn-ghost"
                            style="font-size:11px;padding:8px 12px;"
                            on:click=move |_| show_add_cog.set(true)
                        >
                            "+ Install Cog"
                        </button>
                    </div>
                    
                </div>
            </details>

            <Show when=move || show_all_models.get()>
                <div style="position:fixed; inset:0; background:rgba(0,0,0,0.8); backdrop-filter:blur(8px); z-index:999; display:flex; align-items:center; justify-content:center; padding:40px;">
                    <div style="background:#0c0e15; border:1px solid var(--border); border-radius:var(--radius-lg); width:100%; max-width:900px; max-height:90vh; display:flex; flex-direction:column; box-shadow:0 20px 60px rgba(0,0,0,0.8);">
                        <div style="padding:24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-shrink:0;">
                            <div>
                                <h2 style="font-size:20px; font-weight:600; margin-bottom:4px;">"Model Library"</h2>
                                <p style="font-size:13px; color:var(--text-3);">"Select an offline LLM to run locally. Models scale from fast 0.5B to powerful 27B."</p>
                            </div>
                            <button class="btn btn-ghost" on:click=move |_| show_all_models.set(false)>"✕ Close"</button>
                        </div>
                        <div style="padding:24px; overflow-y:auto; flex:1; display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:16px;">
                            {move || {
                                let installed = installed_models.get();
                                MODELS.iter().map(move |m| {
                                    let is_installed = installed.iter().any(|s| s == m.id);
                                    let id_clone = m.id.to_string();
                                    view! {
                                        <div
                                            style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:var(--radius-md); padding:16px; display:flex; flex-direction:column; gap:12px; transition:all 0.2s; cursor:pointer;"
                                            class="model-card"
                                            on:click=move |_| {
                                                model_id.set(id_clone.clone());
                                                if let Some(info) = get_model_info(&id_clone) {
                                                    context_config.update(|c| c.thinking_supported = info.supports_thinking());
                                                }
                                                show_all_models.set(false);
                                            }
                                        >
                                            <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                                                <div style="font-size:14px; font-weight:600; color:var(--text-1);">
                                                    {m.label.split(" · ").next().unwrap_or(m.label).to_string()}
                                                </div>
                                                {if is_installed {
                                                    view! { <span style="font-size:10px; color:#22c55e; background:rgba(34,197,94,0.1); padding:2px 6px; border-radius:4px;">"Installed"</span> }.into_any()
                                                } else {
                                                    view! { <span style="font-size:10px; color:var(--text-3); background:rgba(255,255,255,0.05); padding:2px 6px; border-radius:4px;">"Download"</span> }.into_any()
                                                }}
                                            </div>
                                            
                                            <div style="display:flex; flex-wrap:wrap; gap:6px;">
                                                {if m.supports_thinking() {
                                                    view! { <span style="font-size:10px; padding:2px 8px; border-radius:12px; background:rgba(59,130,246,.15); color:#3b82f6;">"🧠 Thinking"</span> }.into_any()
                                                } else { view! { <span></span> }.into_any() }}
                                                {if m.capabilities.tool_calling {
                                                    view! { <span style="font-size:10px; padding:2px 8px; border-radius:12px; background:rgba(34,197,94,.15); color:#22c55e;">"🔧 Tools"</span> }.into_any()
                                                } else { view! { <span></span> }.into_any() }}
                                            </div>
                                            
                                            <div style="margin-top:auto; font-size:11px; color:var(--text-3); font-family:'JetBrains Mono',monospace;">
                                                {format!("~{}B Params", m.params_b)}
                                            </div>
                                        </div>
                                    }
                                }).collect::<Vec<_>>()
                            }}
                        </div>
                    </div>
                </div>
                <style>
                    ".model-card:hover { background:rgba(255,255,255,0.06) !important; border-color:rgba(255,255,255,0.15) !important; transform:translateY(-2px); }"
                </style>
            </Show>

            <Show when=move || show_crew_setup.get()>
                <div style="position:fixed; inset:0; background:rgba(0,0,0,0.8); backdrop-filter:blur(8px); z-index:999; display:flex; align-items:center; justify-content:center; padding:40px;">
                    <div style="background:#0c0e15; border:1px solid var(--border); border-radius:var(--radius-lg); width:100%; max-width:600px; max-height:90vh; display:flex; flex-direction:column; box-shadow:0 20px 60px rgba(0,0,0,0.8);">
                        <div style="padding:24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-shrink:0;">
                            <div>
                                <h2 style="font-size:20px; font-weight:600; margin-bottom:4px; display:flex; align-items:center; gap:8px;">
                                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--text-1);"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
                                    "Crew Setup"
                                </h2>
                                <p style="font-size:13px; color:var(--text-3);">"Assign specialized models to specific operational roles."</p>
                            </div>
                            <button class="btn btn-ghost" on:click=move |_| show_crew_setup.set(false)>"✕ Close"</button>
                        </div>
                        <div style="padding:24px; overflow-y:auto; flex:1; display:flex; flex-direction:column; gap:16px;">
                            {
                                let roles = vec![
                                    ("Mediator", "Orchestrates tasks and routing", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg> }.into_any()),
                                    ("Vision", "Handles image analysis", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/></svg> }.into_any()),
                                    ("Audio", "Processes speech and sound", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg> }.into_any()),
                                    ("Text", "General purpose text generation", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" x2="8" y1="13" y2="13"/><line x1="16" x2="8" y1="17" y2="17"/><line x1="10" x2="8" y1="9" y2="9"/></svg> }.into_any()),
                                    ("Video", "Analyzes video frames", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="15" x="2" y="7" rx="2" ry="2"/><polyline points="17 2 12 7 7 2"/></svg> }.into_any()),
                                    ("Tool Calling", "Executes local tools and MCPs", view!{ <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg> }.into_any()),
                                ];
                                roles.into_iter().map(|(name, desc, icon)| {
                                    let role_name = name.to_string();
                                    let role_name_for_change = name.to_string();
                                    view! {
                                        <div style="display:flex; justify-content:space-between; align-items:center; padding:16px; background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:var(--radius-md);">
                                            <div style="display:flex; align-items:center; gap:12px;">
                                                <div style="color:var(--or-3); display:flex; align-items:center; justify-content:center;">{icon}</div>
                                                <div>
                                                    <div style="font-size:13px; font-weight:600; color:var(--text-1);">{name}</div>
                                                    <div style="font-size:11px; color:var(--text-4);">{desc}</div>
                                                </div>
                                            </div>
                                            <select
                                                style="font-size:12px; padding:6px 10px; background:var(--bg-input); border:1px solid var(--border); border-radius:var(--radius-sm); color:var(--text-1); width:180px; outline:none;"
                                                on:change={
                                                    let rn = role_name_for_change.clone();
                                                    move |e| {
                                                        let el: web_sys::HtmlSelectElement = event_target(&e);
                                                        let val = el.value();
                                                        crew_assignments.update(|map| {
                                                            if val.is_empty() {
                                                                map.remove(&rn);
                                                            } else {
                                                                map.insert(rn.clone(), val);
                                                            }
                                                        });
                                                    }
                                                }
                                                prop:value=move || crew_assignments.with(|map| map.get(&role_name).cloned().unwrap_or_default())
                                            >
                                                <option value="" style="background:#0c0e15;">"Auto (Default)"</option>
                                                {MODELS.iter().map(|m| {
                                                    let id_str = m.id.to_string();
                                                    let think_badge = if m.supports_thinking() { " 🧠" } else { "" };
                                                    let tool_badge = if m.capabilities.tool_calling { " 🔧" } else { "" };
                                                    let label = format!("{}{}{}", m.label.split(" · ").next().unwrap_or(m.label), think_badge, tool_badge);
                                                    view! {
                                                        <option value=id_str style="background:#0c0e15;">{label}</option>
                                                    }
                                                }).collect::<Vec<_>>()}
                                            </select>
                                        </div>
                                    }
                                }).collect::<Vec<_>>()
                            }
                            // Custom roles
                            <For
                                each=move || custom_roles.get()
                                key=|(name, _, _)| name.clone()
                                children=move |(name, desc, _mid)| {
                                    let role_name = name.clone();
                                    let role_name_for_change = name.clone();
                                    let role_name_for_delete = name.clone();
                                    view! {
                                        <div style="display:flex; justify-content:space-between; align-items:center; padding:16px; background:rgba(255,255,255,0.02); border:1px solid rgba(168,85,247,0.15); border-radius:var(--radius-md);">
                                            <div style="display:flex; align-items:center; gap:12px;">
                                                <div style="color:#a855f7; display:flex; align-items:center; justify-content:center;">
                                                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/></svg>
                                                </div>
                                                <div>
                                                    <div style="font-size:13px; font-weight:600; color:var(--text-1);">{name.clone()}</div>
                                                    <div style="font-size:11px; color:var(--text-4);">{desc}</div>
                                                </div>
                                            </div>
                                            <div style="display:flex;align-items:center;gap:6px;">
                                                <select
                                                    style="font-size:12px; padding:6px 10px; background:var(--bg-input); border:1px solid var(--border); border-radius:var(--radius-sm); color:var(--text-1); width:160px; outline:none;"
                                                    on:change={
                                                        let rn = role_name_for_change.clone();
                                                        move |e| {
                                                            let el: web_sys::HtmlSelectElement = event_target(&e);
                                                            crew_assignments.update(|map| {
                                                                map.insert(rn.clone(), el.value());
                                                            });
                                                        }
                                                    }
                                                    prop:value=move || crew_assignments.with(|map| map.get(&role_name).cloned().unwrap_or_default())
                                                >
                                                    <option value="" style="background:#0c0e15;">"Auto (Default)"</option>
                                                    {MODELS.iter().map(|m| {
                                                        let id_str = m.id.to_string();
                                                        let label = m.label.split(" · ").next().unwrap_or(m.label).to_string();
                                                        view! { <option value=id_str style="background:#0c0e15;">{label}</option> }
                                                    }).collect::<Vec<_>>()}
                                                </select>
                                                <button
                                                    style="background:transparent;border:none;color:#ef4444;cursor:pointer;padding:4px;font-size:14px;"
                                                    on:click=move |_| {
                                                        let rn = role_name_for_delete.clone();
                                                        custom_roles.update(|roles| roles.retain(|(n, _, _)| n != &rn));
                                                    }
                                                >"×"</button>
                                            </div>
                                        </div>
                                    }
                                }
                            />
                            // Add Custom Role button + form
                            <Show when=move || show_add_role.get()>
                                <div style="padding:16px; border:1px solid rgba(168,85,247,0.2); border-radius:var(--radius-md); background:rgba(168,85,247,0.04); display:flex; flex-direction:column; gap:10px;">
                                    <div style="font-size:12px;font-weight:600;color:#a855f7;">"New Custom Role"</div>
                                    <input
                                        type="text"
                                        placeholder="Role name (e.g., Analyst)"
                                        style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                        prop:value=move || new_role_name.get()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            new_role_name.set(el.value());
                                        }
                                    />
                                    <input
                                        type="text"
                                        placeholder="Description (e.g., Analyzes data and provides insights)"
                                        style="font-size:12px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:rgba(255,255,255,.03);color:var(--text-1);"
                                        prop:value=move || new_role_desc.get()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            new_role_desc.set(el.value());
                                        }
                                    />
                                    <div style="display:flex;gap:8px;">
                                        <button
                                            class="btn btn-primary"
                                            style="flex:1;font-size:11px;padding:8px 12px;"
                                            on:click=move |_| {
                                                let name = new_role_name.get();
                                                let desc = new_role_desc.get();
                                                if !name.is_empty() {
                                                    custom_roles.update(|roles| {
                                                        roles.push((name, if desc.is_empty() { "Custom role".to_string() } else { desc }, String::new()));
                                                    });
                                                    new_role_name.set(String::new());
                                                    new_role_desc.set(String::new());
                                                    show_add_role.set(false);
                                                }
                                            }
                                        >"Add Role"</button>
                                        <button
                                            class="btn btn-ghost"
                                            style="font-size:11px;padding:8px 12px;"
                                            on:click=move |_| show_add_role.set(false)
                                        >"Cancel"</button>
                                    </div>
                                </div>
                            </Show>
                            <button
                                class="btn btn-ghost"
                                style="padding:16px; border:1px dashed var(--border); border-radius:var(--radius-md); color:var(--text-3); display:flex; justify-content:center; align-items:center; gap:8px;"
                                on:click=move |_| show_add_role.set(true)
                            >
                                <span style="font-size:16px;">"+"</span>
                                <span>"Add Custom Role"</span>
                            </button>
                        </div>
                    </div>
                </div>
            </Show>

            <Show when=move || show_all_cogs.get()>
                <div style="position:fixed; inset:0; background:rgba(0,0,0,0.8); backdrop-filter:blur(8px); z-index:999; display:flex; align-items:center; justify-content:center; padding:40px;">
                    <div style="background:#0c0e15; border:1px solid var(--border); border-radius:var(--radius-lg); width:100%; max-width:900px; max-height:90vh; display:flex; flex-direction:column; box-shadow:0 20px 60px rgba(0,0,0,0.8);">
                        <div style="padding:24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-shrink:0;">
                            <div>
                                <h2 style="font-size:20px; font-weight:600; margin-bottom:4px;">"Cogs Library"</h2>
                                <p style="font-size:13px; color:var(--text-3);">"Manage, install, and configure your local plugins and processing tools."</p>
                            </div>
                            <button class="btn btn-ghost" on:click=move |_| show_all_cogs.set(false)>"✕ Close"</button>
                        </div>
                        <div style="padding:24px; overflow-y:auto; flex:1; display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:16px;">
                            <For
                                each=move || cogs.get()
                                key=|c| c.id.clone()
                                children=move |cog| {
                                    let cog_id_for_toggle = cog.id.clone();
                                    let cog_id_for_delete = cog.id.clone();
                                    let cog_type_label = match &cog.cog_type {
                                        CogType::PreProcessor => "Pre",
                                        CogType::PostProcessor => "Post",
                                        CogType::ToolProvider => "Tool",
                                        CogType::Sampler => "Sampler",
                                    };
                                    let cog_id_for_checked = cog.id.clone();
                                    let cog_name = cog.name.clone();
                                    let cog_desc = cog.description.clone();
                                    view! {
                                        <div class="model-card" style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:var(--radius-md); padding:16px; display:flex; flex-direction:column; gap:12px; transition:all 0.2s;">
                                            <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                                                <div style="font-size:14px; font-weight:600; color:var(--text-1);">
                                                    {cog_name}
                                                </div>
                                                <input
                                                    type="checkbox"
                                                    checked=move || cogs.with(|list| list.iter().find(|c| c.id == cog_id_for_checked).map(|c| c.enabled).unwrap_or(false))
                                                    on:change=move |_| {
                                                        let id = cog_id_for_toggle.clone();
                                                        cogs.update(|cogs_list| {
                                                            if let Some(c) = cogs_list.iter_mut().find(|c| c.id == id) {
                                                                c.enabled = !c.enabled;
                                                            }
                                                        });
                                                    }
                                                />
                                            </div>
                                            <div style="font-size:11px; color:var(--text-4); line-height:1.4; flex:1;">
                                                {cog_desc}
                                            </div>
                                            <div style="display:flex; justify-content:space-between; align-items:center; margin-top:auto; padding-top:12px; border-top:1px solid rgba(255,255,255,0.05);">
                                                <span style="font-size:9px; padding:2px 8px; border-radius:12px; background:rgba(59,130,246,.15); color:#3b82f6;">
                                                    {cog_type_label}
                                                </span>
                                                <button
                                                    style="background:transparent;border:none;color:#ef4444;cursor:pointer;padding:4px;font-size:11px;border-radius:var(--radius-sm);"
                                                    class="btn-ghost"
                                                    on:click=move |_| {
                                                        let id = cog_id_for_delete.clone();
                                                        cogs.update(|cogs_list| cogs_list.retain(|c| c.id != id));
                                                    }
                                                >
                                                    "Uninstall"
                                                </button>
                                            </div>
                                        </div>
                                    }
                                }
                            />
                        </div>
                    </div>
                </div>
            </Show>

            // ── Footer ───────────────────────────────────────────────────────────────
            <div style="margin-top:auto;padding-top:16px;text-align:center;">
                <div style="font-size:10px;color:var(--text-3);line-height:1.6;">
                    "Pure Rust - Candle - Tauri 2.0"
                </div>
                <div style="font-size:9px;color:var(--text-4);margin-top:2px;">
                    "No Python - No Electron"
                </div>
            </div>
        </div>
    }
}
