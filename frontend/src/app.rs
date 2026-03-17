//! FRUST App — minimal shell (rebuild incrementally from here)
use leptos::prelude::*;
use serde::{Deserialize, Serialize};

use crate::components::{
    chat::{ChatMessage, ChatView},
    settings::{CogConfig, CogType, SettingsPanel},
    stats_bar::StatsBar,
};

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

#[component]
pub fn App() -> impl IntoView {
    let model_loaded  = RwSignal::new(false);
    let model_id      = RwSignal::new("qwen2.5-1.5b".to_string());
    let model_status  = RwSignal::new("No model loaded".to_string());
    let messages      = RwSignal::new(Vec::<ChatMessage>::new());
    let is_generating = RwSignal::new(false);
    let sparsity      = RwSignal::new(SparsityConfig::default());
    let sampling      = RwSignal::new(SamplingParams::default());
    let context_config = RwSignal::new(ContextConfig::default());
    let thinking_enabled = RwSignal::new(true);
    
    // Cogs state - shared between SettingsPanel and ChatView
    let cogs = RwSignal::new(vec![
        CogConfig {
            id: "builtin-web-search".to_string(),
            name: "Web Search".to_string(),
            enabled: false,
            description: "Search the web using DuckDuckGo. Provides real-time information to the model.".to_string(),
            cog_type: CogType::ToolProvider,
        },
    ]);

    view! {
        <div style="position:relative;z-index:1;display:flex;flex-direction:column;height:100vh;overflow:hidden;background:#0c0e15;">

            // ── Header ────────────────────────────────────────────────────────
            <header style="flex-shrink:0;height:52px;display:flex;align-items:center;justify-content:space-between;padding:0 20px;background:rgba(12,14,21,0.9);border-bottom:1px solid rgba(255,255,255,0.07);backdrop-filter:blur(20px);">
                <div style="display:flex;align-items:center;gap:12px;">
                    <span class="glow-text" style="font-size:18px;font-weight:800;letter-spacing:-.3px;">"FRUST"</span>
                </div>
                <StatsBar />
                <div style="display:flex;align-items:center;gap:8px;">
                    {move || if model_loaded.get() {
                        view! { <><div class="dot-live"></div><span style="font-size:12px;color:#8b96b0;">{move || model_status.get()}</span></> }.into_any()
                    } else {
                        view! { <><div class="dot-idle"></div><span style="font-size:12px;color:#8b96b0;">{move || model_status.get()}</span></> }.into_any()
                    }}
                </div>
            </header>

            // ── Body ─────────────────────────────────────────────────────────
            <div style="flex:1;display:flex;overflow:hidden;min-height:0;">
                <aside style="width:280px;flex-shrink:0;background:rgba(10,12,18,0.6);border-right:1px solid rgba(255,255,255,0.07);overflow-y:auto;">
                    <SettingsPanel
                        model_id=model_id
                        model_loaded=model_loaded
                        model_status=model_status
                        sparsity=sparsity
                        sampling=sampling
                        context_config=context_config
                        cogs=cogs
                    />
                </aside>
                <main style="flex:1;display:flex;flex-direction:column;overflow:hidden;min-height:0;">
                    <ChatView
                        messages=messages
                        is_generating=is_generating
                        model_loaded=model_loaded
                        sparsity=sparsity
                        sampling=sampling
                        context_config=context_config
                        thinking_enabled=thinking_enabled
                        model_id=model_id
                        cogs=cogs
                    />
                </main>
            </div>
        </div>
    }
}
