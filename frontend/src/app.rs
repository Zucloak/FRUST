//! FRUST App — minimal shell (rebuild incrementally from here)
use leptos::prelude::*;
use serde::{Deserialize, Serialize};
use wasm_bindgen_futures::spawn_local;

use crate::components::{
    chat::{ChatMessage, ChatView},
    chat_history::ChatHistorySidebar,
    global_settings_modal::{GlobalSettingsModal, RemoteAccessContext},
    med_triage::MedTriage,
    settings::{CogConfig, CogType, SettingsPanel},
    stats_bar::StatsBar,
};
use crate::storage;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparsityConfig {
    pub enabled:        bool,
    pub eviction_ratio: f64,
    pub prune_interval: usize,
    pub strategy:       String,
    pub sink_tokens:    usize,
    #[serde(default)]
    pub max_cache_tokens: Option<usize>,
    #[serde(default = "default_trash_ttl")]
    pub trash_ttl:      usize,
    #[serde(default = "default_attn_weight")]
    pub attention_score_weight: f64,
}
fn default_trash_ttl() -> usize { 8 }
fn default_attn_weight() -> f64 { 0.6 }
impl Default for SparsityConfig {
    fn default() -> Self { Self { enabled: false, eviction_ratio: 0.30, prune_interval: 64, strategy: "top_k".into(), sink_tokens: 4, max_cache_tokens: None, trash_ttl: 8, attention_score_weight: 0.6 } }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p:       f64,
    pub top_k:       usize,
    /// Penalty for repeated tokens (1.0 = no penalty, >1.0 = more penalty)
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f64,
}

fn default_repetition_penalty() -> f64 { 1.1 }

impl Default for SamplingParams {
    fn default() -> Self { Self { temperature: 0.7, top_p: 0.9, top_k: 50, repetition_penalty: 1.1 } }
}

/// Context configuration for memory management
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextConfig {
    /// Maximum context length in tokens
    pub max_context_length: usize,
    /// Auto-condense when context exceeds threshold (percentage)
    pub auto_condense_threshold: Option<f64>,
    /// Whether thinking mode is supported for current model
    #[serde(default)]
    pub thinking_supported: bool,
}
impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_context_length: 4096,
            auto_condense_threshold: Some(0.8),
            thinking_supported: true,
        }
    }
}

/// Web search configuration for the search cog
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WebSearchConfig {
    /// Maximum number of search results to fetch
    pub max_results: usize,
    /// Search request timeout in seconds
    pub search_timeout_secs: u64,
    /// Page fetch timeout in seconds (for enrichment)
    pub fetch_timeout_secs: u64,
    /// Number of top results to enrich with page content
    pub enrich_top_n: usize,
    /// Enable safe search mode
    pub safe_search: bool,
}
impl Default for WebSearchConfig {
    fn default() -> Self {
        Self {
            max_results: 7,
            search_timeout_secs: 5,
            fetch_timeout_secs: 4,
            enrich_top_n: 3,
            safe_search: false,
        }
    }
}

#[component]
pub fn App() -> impl IntoView {
    let model_loaded  = RwSignal::new(false);
    let model_id      = RwSignal::new("qwen2.5-1.5b".to_string());
    let model_status  = RwSignal::new("No model loaded".to_string());
    let messages      = RwSignal::new(Vec::<ChatMessage>::new());
    let is_generating = RwSignal::new(false);
    let sparsity      = RwSignal::new(SparsityConfig::default());
    let sampling      = RwSignal::new(SamplingParams::default());
    let use_custom_sampling = RwSignal::new(false);  // Toggle for custom sampling
    let context_config = RwSignal::new(ContextConfig::default());
    let thinking_enabled = RwSignal::new(true);
    
    // ── Multi-Chat State ─────────────────────────────────────────────────────
    let active_conversation_id = RwSignal::new(None::<String>);
    let refresh_trigger = RwSignal::new(0usize);
    let show_chat_history = RwSignal::new(true);
    let show_configs = RwSignal::new(false);
    
    // Cogs state - shared between SettingsPanel and ChatView
    let cogs = RwSignal::new(vec![
        CogConfig {
            id: "builtin-web-search".to_string(),
            name: "Web Search".to_string(),
            enabled: false,
            description: "Search the web using DuckDuckGo. Provides real-time information to the model.".to_string(),
            cog_type: CogType::ToolProvider,
        },
        CogConfig {
            id: "builtin-med-triage".to_string(),
            name: "Med-Triage".to_string(),
            enabled: false,
            description: "Privacy-first medical symptom self-check. AI-powered triage with dynamic questioning.".to_string(),
            cog_type: CogType::ToolProvider,
        },
    ]);
    
    // Med-Triage panel visibility and initial symptom
    let show_med_triage = RwSignal::new(false);
    let med_triage_symptom = RwSignal::new(String::new());
    
    // Autopilot mode
    let autopilot_enabled = RwSignal::new(false);
    
    // Web search configuration
    let web_search_config = RwSignal::new(WebSearchConfig::default());
    
    // Remote Access Context - shared globally via provide_context
    let remote_access_context = RemoteAccessContext::new();
    
    // Initialize storage on mount
    Effect::new(move |_| {
        spawn_local(async move {
            if let Err(e) = storage::init_storage().await {
                web_sys::console::error_1(&format!("Failed to init storage: {}", e).into());
            }
        });
    });
    
    // Fetch initial state on mount
    Effect::new(move |_| {
        remote_access_context.fetch_state();
    });
    
    // Provide context for child components
    provide_context(remote_access_context);
    
    // ── Chat History Callbacks ───────────────────────────────────────────────
    let (on_select_conv, on_select_conv_set) = create_signal(String::new());
    let (on_new_chat_sig, on_new_chat_set) = create_signal(false);
    
    // Handle conversation selection
    Effect::new(move |_| {
        let conv_id = on_select_conv.get();
        if !conv_id.is_empty() {
            active_conversation_id.set(Some(conv_id.clone()));
            // Load messages for this conversation
            let msgs_sig = messages;
            let conv_id_clone = conv_id.clone();
            spawn_local(async move {
                match storage::load_messages(&conv_id_clone, 0, 1000).await {
                    Ok(stored_msgs) => {
                        msgs_sig.set(stored_msgs.into_iter().map(|m| ChatMessage {
                            role: if m.role == "user" { crate::components::chat::Role::User } else { crate::components::chat::Role::Assistant },
                            content: RwSignal::new(m.content),
                            thinking_content: RwSignal::new(String::new()),
                            is_thinking: m.is_thinking,
                            token_count: RwSignal::new(m.token_count),
                            id: m.id,
                            conversation_id: m.conversation_id,
                            diagnosis_data: RwSignal::new(None),
                        }).collect());
                    }
                    Err(e) => {
                        web_sys::console::error_1(&format!("Failed to load messages: {}", e).into());
                    }
                }
            });
            on_select_conv_set.set(String::new()); // Reset
        }
    });
    
    // Handle new chat creation
    Effect::new(move |_| {
        if on_new_chat_sig.get() {
            // Clear current messages and create new conversation
            messages.set(Vec::new());
            active_conversation_id.set(None);
            refresh_trigger.update(|r| *r += 1);
            on_new_chat_set.set(false);
        }
    });

    view! {
        <div style="position:relative;z-index:1;display:flex;flex-direction:column;height:100vh;overflow:hidden;background:#0c0e15;">

            // ── Global Settings Modal ─────────────────────────────────────────
            <GlobalSettingsModal context=remote_access_context />

            // ── Header ────────────────────────────────────────────────────────
            <header style="flex-shrink:0;height:52px;display:flex;align-items:center;justify-content:space-between;padding:0 20px;background:rgba(12,14,21,0.9);border-bottom:1px solid rgba(255,255,255,0.07);backdrop-filter:blur(20px);">
                <div style="display:flex;align-items:center;gap:12px;">
                    // Toggle chat history sidebar button
                    <button
                        style="display:flex;align-items:center;justify-content:center;width:32px;height:32px;background:transparent;border:1px solid var(--border);border-radius:6px;cursor:pointer;color:var(--text-2);transition:all 0.2s;"
                        on:click=move |_| show_chat_history.update(|s| *s = !*s)
                        title="Toggle chat history"
                    >
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <line x1="3" y1="12" x2="21" y2="12"></line>
                            <line x1="3" y1="6" x2="21" y2="6"></line>
                            <line x1="3" y1="18" x2="21" y2="18"></line>
                        </svg>
                    </button>
                    <span class="glow-text" style="font-size:18px;font-weight:800;letter-spacing:-.3px;">"FRUST"</span>
                    <span style="font-size:11px;color:rgba(255,255,255,0.4);font-family:'JetBrains Mono',monospace;letter-spacing:1px;margin-top:2px;user-select:none;">"INFERENCE ENGINE"</span>
                </div>
                <StatsBar />
                <div style="display:flex;align-items:center;gap:8px;">
                    {move || if model_loaded.get() {
                        view! { <><div class="dot-live"></div><span style="font-size:12px;color:#8b96b0;">{move || model_status.get()}</span></> }.into_any()
                    } else {
                        view! { <><div class="dot-idle"></div><span style="font-size:12px;color:#8b96b0;">{move || model_status.get()}</span></> }.into_any()
                    }}
                    // Settings Gear Icon
                    <button
                        style="display:flex;align-items:center;justify-content:center;width:32px;height:32px;background:transparent;border:1px solid var(--border);border-radius:6px;cursor:pointer;color:var(--text-2);transition:all 0.2s;margin-left:8px;"
                        on:click=move |_| remote_access_context.show_settings_modal.set(true)
                    >
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="3"/>
                            <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/>
                        </svg>
                    </button>
                </div>
            </header>

            // ── Body ─────────────────────────────────────────────────────────
            <div style="flex:1;display:flex;overflow:hidden;min-height:0;">
                // ── Chat History Sidebar (toggleable) ───────────────────────────
                <Show when=move || show_chat_history.get()>
                    <aside style="width:220px;flex-shrink:0;background:rgba(8,10,14,0.8);border-right:1px solid rgba(255,255,255,0.07);overflow:hidden;">
                        <ChatHistorySidebar
                            active_conversation_id=active_conversation_id
                            on_select=on_select_conv_set
                            on_new_chat=on_new_chat_set
                            refresh_trigger=refresh_trigger
                        />
                    </aside>
                </Show>
                
                // ── Settings Panel ─────────────────────────────────────────────
                <Show when=move || show_configs.get()>
                    <aside class="fade-in" style="width:280px;flex-shrink:0;background:rgba(10,12,18,0.6);border-right:1px solid rgba(255,255,255,0.07);overflow-y:auto;z-index:10;">
                        <SettingsPanel
                            model_id=model_id
                            model_loaded=model_loaded
                            model_status=model_status
                            sparsity=sparsity
                            sampling=sampling
                            use_custom_sampling=use_custom_sampling
                            context_config=context_config
                            cogs=cogs
                            autopilot_enabled=autopilot_enabled
                            web_search_config=web_search_config
                        />
                    </aside>
                </Show>
                <main style="flex:1;display:flex;flex-direction:column;overflow:hidden;min-height:0;position:relative;">
                    // Configs Toggle Tab
                    <div
                        class="configs-toggle-tab"
                        class=("active", move || show_configs.get())
                        class=("needs-attention", move || !show_configs.get() && !model_loaded.get())
                        style="position:absolute;left:0;top:50%;transform:translateY(-50%);z-index:20;display:flex;align-items:center;justify-content:center;padding:16px 4px;cursor:pointer;border-radius:0 8px 8px 0;transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);box-shadow:2px 0 10px rgba(0,0,0,0.2);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.1);border-left:none;"
                        on:click=move |_| show_configs.update(|s| *s = !*s)
                    >
                        <span style="writing-mode:vertical-rl;text-orientation:mixed;transform:rotate(180deg);font-size:10px;font-weight:800;letter-spacing:2px;text-transform:uppercase;">
                            "Configs"
                        </span>
                        
                        // Tooltip prompting user to load connection
                        <Show when=move || !show_configs.get() && !model_loaded.get()>
                            <div class="configs-tooltip">
                                <span>"Load Model"</span>
                                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                    <polyline points="9 18 15 12 9 6"></polyline>
                                </svg>
                            </div>
                        </Show>
                    </div>

                    <ChatView
                        messages=messages
                        is_generating=is_generating
                        model_loaded=model_loaded
                        sparsity=sparsity
                        sampling=sampling
                        use_custom_sampling=use_custom_sampling
                        context_config=context_config
                        thinking_enabled=thinking_enabled
                        model_id=model_id
                        cogs=cogs
                        web_search_config=web_search_config
                        autopilot_enabled=autopilot_enabled
                        active_conversation_id=active_conversation_id
                        refresh_trigger=refresh_trigger
                        show_med_triage=show_med_triage
                        med_triage_symptom=med_triage_symptom
                    />
                </main>
            </div>

            // ── Med-Triage Panel ────────────────────────────────────────────────
            <MedTriage visible=show_med_triage initial_symptom=med_triage_symptom />
        </div>
    }
}
