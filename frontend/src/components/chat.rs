//! # Chat View (Leptos 0.7) — Premium UI with Character-by-Character Animation
//!
//! Features:
//! - Character-by-character typing animation at ~60fps for seamless output
//! - Expandable "Thought Process" UI similar to ChatGPT
//! - Conversation history for multi-turn context
//! - IndexedDB persistence with checkpoint every 5 tokens

use leptos::prelude::*;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;
use uuid::Uuid;
use js_sys::Function;

use crate::app::{SamplingParams, SparsityConfig};
use crate::tauri_bridge;
use crate::storage;
use crate::components::med_triage::{parse_diagnosis_from_text, get_random_health_fact, strip_diagnosis_block};

// JavaScript interop for file uploads
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window, js_name = frust_trigger_file_input)]
    fn frust_trigger_file_input(input_id: &str) -> bool;
    
    #[wasm_bindgen(js_namespace = window, js_name = frust_register_file_callback)]
    fn frust_register_file_callback(input_id: &str, callback: &Function);
}

/// File info received from JavaScript
#[derive(Deserialize, Clone)]
struct JsFileInfo {
    name: String,
    #[serde(rename = "type")]
    mime_type: String,
    size: u64,
    data: String, // Base64 data URL
}

// ─── Types ────────────────────────────────────────────────────────────────────

/// Attached file for multimodal input
#[derive(Clone, Debug)]
pub struct AttachedFile {
    pub id: String,
    pub name: String,
    pub file_type: FileType,
    pub size: u64,
    pub preview: Option<String>, // Base64 preview for images
    pub content: Option<String>, // Base64 content or extracted text
}

/// Search result for tool calling UI
#[derive(Clone, Debug)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// State for tool calling (web search) UI
pub struct ToolCallState {
    pub is_searching: RwSignal<bool>,
    pub search_query: RwSignal<String>,
    pub search_results: RwSignal<Vec<SearchResultItem>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FileType {
    Image,
    Video,
    Document,
    Code,
    Other,
}

impl FileType {
    pub fn from_mime(mime: &str) -> Self {
        if mime.starts_with("image/") {
            FileType::Image
        } else if mime.starts_with("video/") {
            FileType::Video
        } else if mime.contains("pdf") || mime.contains("document") || mime.contains("text") {
            FileType::Document
        } else if mime.contains("javascript") || mime.contains("python") || mime.contains("rust")
            || mime.contains("json") || mime.contains("html") || mime.contains("css") {
            FileType::Code
        } else {
            FileType::Other
        }
    }
    
    pub fn icon(&self) -> &'static str {
        match self {
            FileType::Image => "🖼️",
            FileType::Video => "🎬",
            FileType::Document => "📄",
            FileType::Code => "💻",
            FileType::Other => "📎",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role:    Role,
    pub content: RwSignal<String>,
    pub thinking_content: RwSignal<String>,
    /// Whether this is a purely hidden system thinking message (currently unused, keeping for compat)
    pub is_thinking: bool,
    /// Token count for checkpointing
    pub token_count: RwSignal<usize>,
    /// Unique ID for storage
    pub id: String,
    /// Conversation ID
    pub conversation_id: String,
    /// Optional diagnosis result for med-triage (contains severity, commonality, recovery)
    pub diagnosis_data: RwSignal<Option<DiagnosisData>>,
}

/// Diagnosis data extracted from med-triage responses
#[derive(Clone, Debug, Default)]
pub struct DiagnosisData {
    pub condition: String,
    pub severity: f64,
    pub commonality: f64,
    pub recovery: f64,
    pub summary: String,
    pub recommendations: Vec<String>,
    pub warning_signs: Vec<String>,
    pub differential_diagnoses: Vec<crate::components::med_triage::DifferentialDiagnosis>,
    pub home_remedies: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Role { User, Assistant }

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerateArgs {
    request: GenerateRequest,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerateRequest {
    prompt:          String,
    max_new_tokens:  usize,
    sampling:        SamplingParams,
    sparsity:        SparsityConfig,
    /// Conversation history as (role, content) pairs
    #[serde(skip_serializing_if = "Vec::is_empty")]
    history:         Vec<(String, String)>,
    /// Whether to reset context (new conversation)
    #[serde(skip_serializing_if = "Option::is_none")]
    reset_context:   Option<bool>,
    /// When false, skip deep thinking for faster responses
    thinking_enabled: bool,
    /// Raw search results to be agentically evaluated by the backend
    #[serde(skip_serializing_if = "Option::is_none")]
    agentic_search_results: Option<Vec<crate::tauri_bridge::SearchResult>>,
    /// Cached 5W1H reasoning to skip the thinking phase
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_5w1h: Option<String>,
    /// Whether to use custom sampling params (true) or model defaults (false)
    #[serde(skip_serializing_if = "Option::is_none")]
    use_custom_sampling: Option<bool>,
    /// When true, enable OS-level tool calling (autopilot/agentic mode)
    #[serde(skip_serializing_if = "Option::is_none")]
    agentic_mode: Option<bool>,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamEvent {
    Token { text: String },
    /// Thinking token (shown inside expandable Thought Process)
    Thinking { text: String },
    /// Status update (agentic tools, reasoning steps)
    Status { text: String },
    /// New 5W1H context to cache locally in IndexedDB
    AgenticContextUpdate { query: String, context: String },
    /// Tool call initiated by the LLM
    ToolCall { tool_name: String, arguments: String },
    /// Tool call completed
    ToolResult { tool_name: String, success: bool, result: String },
    Done  {
        tokens_generated: usize,
        cache_size_tokens: usize,
        cache_ram_mb: f64,
        #[serde(default)]
        dms_stats: Option<DmsStats>,
    },
    Error { message: String },
}

#[derive(Deserialize, Debug, Default)]
struct DmsStats {
    current_tokens: usize,
    total_processed: usize,
    total_evicted: usize,
    summary_tokens: usize,
    memory_mb: f64,
    trash_buffer_size: usize,
}

// ─── Character-by-Character Animation Engine ──────────────────────────────────

/// Buffer of text waiting to be revealed character by character.
/// Incoming tokens are pushed here; a JS interval drains chars smoothly.
thread_local! {
    /// Incoming text buffer (tokens arrive in chunks, we drip chars out)
    static CHAR_BUFFER: std::cell::RefCell<String> = std::cell::RefCell::new(String::new());
    /// Active interval handle (so we can clear it)
    static INTERVAL_HANDLE: std::cell::Cell<Option<i32>> = std::cell::Cell::new(None);
    /// Whether the model is currently in "thinking" mode
    static IS_THINKING: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

/// Push new text into the character buffer (called when tokens arrive)
fn push_to_char_buffer(text: &str) {
    CHAR_BUFFER.with(|buf| {
        buf.borrow_mut().push_str(text);
    });
}

/// Start the character-drip animation interval.
/// Reveals characters smoothly to prevent the "pause after word" effect.
fn start_char_animation(target: RwSignal<String>) {
    // Don't start if already running
    let already_running = INTERVAL_HANDLE.with(|h| h.get().is_some());
    if already_running {
        return;
    }

    let window = web_sys::window().expect("no window");
    let closure = Closure::wrap(Box::new(move || {
        let ch = CHAR_BUFFER.with(|buf| {
            let mut b = buf.borrow_mut();
            let b_len = b.len();
            if b_len == 0 {
                return None;
            }
            
            // ChatGPT-style burst streaming: drain as many chars as possible
            // per tick to eliminate visible word-boundary pauses.
            let take_n = if b_len > 200 { 80 } else if b_len > 100 { 50 } else if b_len > 40 { 30 } else { 15 };
            
            let boundary = b.char_indices()
                .nth(take_n)
                .map(|(i, _)| i)
                .unwrap_or(b_len);
            let chunk: String = b.drain(..boundary).collect();
            Some(chunk)
        });

        if let Some(chars) = ch {
            target.update(|s| s.push_str(&chars));
        }
    }) as Box<dyn FnMut()>);

    let handle = window
        .set_interval_with_callback_and_timeout_and_arguments_0(
            closure.as_ref().unchecked_ref(),
            5, // ~200fps burst streaming — ChatGPT-style instant text appearance
        )
        .expect("setInterval failed");

    closure.forget();
    INTERVAL_HANDLE.with(|h| h.set(Some(handle)));
}

/// Stop the character animation and flush remaining buffer immediately.
fn stop_char_animation(target: RwSignal<String>) {
    // Clear the interval
    if let Some(handle) = INTERVAL_HANDLE.with(|h| h.get()) {
        if let Some(window) = web_sys::window() {
            window.clear_interval_with_handle(handle);
        }
        INTERVAL_HANDLE.with(|h| h.set(None));
    }

    // Flush any remaining chars immediately
    let remaining = CHAR_BUFFER.with(|buf| {
        let mut b = buf.borrow_mut();
        let text = b.clone();
        b.clear();
        text
    });
    if !remaining.is_empty() {
        target.update(|s| s.push_str(&remaining));
    }
    // Final sanitization pass on the entire accumulated content
    target.update(|s| {
        let clean = sanitize_think_tags(s);
        // Trim trailing whitespace to avoid extra space at bottom of chat bubble
        *s = clean.trim_end().to_string();
    });
}

/// Strip ALL think-tag and search_context garbage from text.
fn sanitize_think_tags(text: &str) -> String {
    let mut clean = text.to_string();
    loop {
        let prev = clean.clone();
        // Remove all known think-tag and search_context patterns
        for pat in [
            "</think>", "/think>", "</ think>", "</Think>", "/Think>",
            "<think>", "< think>", "<Think>",
            "</think", "/think", "< /think",
            "<search_context>", "</search_context>",
        ] {
            clean = clean.replace(pat, "");
        }
        if clean == prev { break; }
    }
    clean
}

/// Convert markdown text to sanitized HTML for display
fn markdown_to_html(text: &str) -> String {
    use pulldown_cmark::{Parser, html, Options};
    
    // Parse markdown with common extensions enabled
    let mut options = Options::empty();
    options.insert(Options::ENABLE_TABLES);
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);
    
    let parser = Parser::new_ext(text, options);
    let mut html_output = String::new();
    html::push_html(&mut html_output, parser);
    
    html_output
}

/// Decode base64 data URL to string content
fn base64_decode(data_url: &str) -> String {
    // Handle data URLs: data:content/type;base64,<data>
    let base64_part = if let Some(idx) = data_url.find(",") {
        &data_url[idx + 1..]
    } else {
        data_url
    };
    
    // Use web_sys window.atob for base64 decoding in WASM
    if let Some(window) = web_sys::window() {
        if let Ok(decoded) = window.atob(base64_part) {
            return decoded;
        }
    }
    
    // Fallback: return a placeholder
    format!("[Binary data: {} bytes]", base64_part.len())
}

// ─── Tauri event listener ─────────────────────────────────────────────────────

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["window", "__TAURI__", "event"], js_name = listen)]
    async fn tauri_listen(event: &str, handler: &js_sys::Function) -> JsValue;
}

fn listen_stream(
    on_token:      impl Fn(String) + 'static,
    on_thinking:   impl Fn(String) + 'static,
    on_status:     impl Fn(String) + 'static,
    on_agentic_ctx:impl Fn(String, String) + 'static,
    on_done:       impl Fn(usize, usize, f64) + 'static,
    on_error:      impl Fn(String) + 'static,
) {
    spawn_local(async move {
        let handler = Closure::wrap(Box::new(move |payload: JsValue| {
            if let Ok(v) = serde_wasm_bindgen::from_value::<serde_json::Value>(payload) {
                // Tauri wraps the payload: { payload: <our event> }
                let inner = v.get("payload").cloned().unwrap_or(v);
                match serde_json::from_value::<StreamEvent>(inner) {
                    Ok(StreamEvent::Token { text }) => on_token(text),
                    Ok(StreamEvent::Thinking { text }) => on_thinking(text),
                    Ok(StreamEvent::Status { text }) => on_status(text),
                    Ok(StreamEvent::AgenticContextUpdate { query, context }) => on_agentic_ctx(query, context),
                    Ok(StreamEvent::ToolCall { tool_name, arguments }) => {
                        on_status(format!("⚡ Executing tool: {} ...", tool_name));
                    }
                    Ok(StreamEvent::ToolResult { tool_name, success, result }) => {
                        if success {
                            on_status(format!("✅ {} completed", tool_name));
                        } else {
                            on_status(format!("❌ {} failed: {}", tool_name, result));
                        }
                    }
                    Ok(StreamEvent::Done { tokens_generated, cache_size_tokens, cache_ram_mb, .. }) =>
                        on_done(tokens_generated, cache_size_tokens, cache_ram_mb),
                    Ok(StreamEvent::Error { message }) => on_error(message),
                    Err(_) => {}
                }
            }
        }) as Box<dyn Fn(JsValue)>);

        tauri_listen("generation://token", handler.as_ref().unchecked_ref()).await;
        handler.forget();
    });
}

/// Helper to register file input callbacks with JavaScript
fn setup_file_callback(input_id: &'static str, attached_files: RwSignal<Vec<AttachedFile>>) {
    let callback = Closure::wrap(Box::new(move |info: JsValue| {
        if let Ok(file_info) = serde_wasm_bindgen::from_value::<JsFileInfo>(info) {
            let file_type = if file_info.mime_type.starts_with("image/") {
                FileType::Image
            } else if file_info.mime_type.starts_with("video/") {
                FileType::Video
            } else if file_info.mime_type.contains("pdf")
                || file_info.mime_type.contains("document")
                || file_info.mime_type.contains("text")
                || file_info.name.ends_with(".pdf")
                || file_info.name.ends_with(".txt")
                || file_info.name.ends_with(".md")
                || file_info.name.ends_with(".doc")
                || file_info.name.ends_with(".docx") {
                FileType::Document
            } else {
                FileType::Code
            };
            
            let is_image = file_type == FileType::Image;
            let content = if is_image {
                // For images, store the data URL as content
                Some(file_info.data.clone())
            } else {
                // For documents/code, store the base64 data
                Some(file_info.data)
            };
            attached_files.update(|files| {
                files.push(AttachedFile {
                    id: uuid::Uuid::new_v4().to_string(),
                    name: file_info.name,
                    file_type,
                    size: file_info.size,
                    preview: if is_image { content.clone() } else { None },
                    content,
                });
            });
        }
    }) as Box<dyn Fn(JsValue)>);
    
    frust_register_file_callback(input_id, callback.as_ref().unchecked_ref());
    callback.forget();
}

// ─── ChatView ─────────────────────────────────────────────────────────────────

#[component]
pub fn ChatView(
    messages:        RwSignal<Vec<ChatMessage>>,
    is_generating:   RwSignal<bool>,
    model_loaded:    RwSignal<bool>,
    sparsity:        RwSignal<SparsityConfig>,
    sampling:        RwSignal<SamplingParams>,
    use_custom_sampling: RwSignal<bool>,
    context_config:   RwSignal<crate::app::ContextConfig>,
    thinking_enabled: RwSignal<bool>,
    model_id:         RwSignal<String>,
    cogs:             RwSignal<Vec<crate::components::settings::CogConfig>>,
    web_search_config: RwSignal<crate::app::WebSearchConfig>,
    autopilot_enabled: RwSignal<bool>,
    active_conversation_id: RwSignal<Option<String>>,
    refresh_trigger: RwSignal<usize>,
    #[prop(optional)] show_med_triage: Option<RwSignal<bool>>,
    #[prop(optional)] med_triage_symptom: Option<RwSignal<String>>,
) -> impl IntoView {
    // These are used in the send_message closure for med-triage detection
    
    // Simple topic extractor heuristic
    fn extract_topic(prompt: &str) -> String {
        let stop_words = ["hi", "hello", "hey", "can", "you", "please", "help", "me", "with", "a", "an", "the", "i", "need", "want", "to", "how", "do", "what", "is", "explain", "create", "write", "make", "tell", "about"];
        
        let words: Vec<&str> = prompt.split_whitespace().collect();
        let mut topic_words = Vec::new();
        
        for w in words {
            let clean = w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
            if !clean.is_empty() && !stop_words.contains(&clean.as_str()) {
                topic_words.push(w);
                if topic_words.len() >= 4 { break; }
            }
        }
        
        if topic_words.is_empty() {
            let first_few: Vec<_> = prompt.split_whitespace().take(3).collect();
            let mut base = first_few.join(" ");
            if prompt.len() > base.len() { base.push_str("..."); }
            base
        } else {
            let mut title = topic_words.join(" ");
            // Capitalize first letter
            if let Some(c) = title.chars().next() {
                title = c.to_uppercase().collect::<String>() + &title[c.len_utf8()..];
            }
            title
        }
    }
    let input_text   = RwSignal::new(String::new());
    let gen_stats    = RwSignal::new(String::new());
    let is_thinking  = RwSignal::new(false);
    let show_attach_menu = RwSignal::new(false);
    let attached_files = RwSignal::new(Vec::<AttachedFile>::new());
    let show_all_files = RwSignal::new(false); // Toggle for expanded file list
    
    // Tool calling state for web search UI
    let is_searching = RwSignal::new(false);
    let search_query = RwSignal::new(String::new());
    let search_results = RwSignal::new(Vec::<SearchResultItem>::new());
    let agentic_status = RwSignal::new(Option::<String>::None);

    // ── Med-Triage Loading State ───────────────────────────────────────────
    let med_triage_analyzing = RwSignal::new(false);
    let med_triage_fact = RwSignal::new(String::new());
    let med_triage_fact_timer = RwSignal::new(Option::<i32>::None);

    // ── Thinking Timer ──────────────────────────────────────────────────────
    let thinking_start_time = RwSignal::new(Option::<f64>::None);
    let thinking_elapsed = RwSignal::new(0.0_f64);
    let thinking_timer_handle = RwSignal::new(Option::<i32>::None);

    // Initialize storage & load history on first render
    let _ = Effect::new(move |_| {
        spawn_local(async move {
            let _ = storage::init_storage().await;
            
            // Try to load the most recent conversation
            if let Ok(convs) = storage::list_conversations().await {
                if let Some(latest) = convs.first() {
                    // Load last 50 messages
                    if let Ok(stored_msgs) = storage::load_messages(&latest.id, 0, 50).await {
                        let mut loaded = Vec::new();
                        for sm in stored_msgs {
                            let role = if sm.role == "user" { Role::User } else { Role::Assistant };
                            let content = sm.content.clone();
                            
                            // Split out thinking content if present (supports both formats)
                            let mut txt = content.clone();
                            let mut thk = String::new();
                            if content.starts_with("<search_context>\n") {
                                if let Some(end_idx) = content.find("\n</search_context>\n") {
                                    thk = content[17..end_idx].to_string();
                                    txt = content[end_idx + 19..].to_string();
                                }
                            } else if content.starts_with("<think>\n") {
                                if let Some(end_idx) = content.find("\n</think>\n") {
                                    thk = content[8..end_idx].to_string();
                                    txt = content[end_idx + 10..].to_string();
                                }
                            }
                            
                            loaded.push(ChatMessage {
                                id: sm.id,
                                conversation_id: sm.conversation_id,
                                role,
                                content: RwSignal::new(txt),
                                thinking_content: RwSignal::new(thk),
                                is_thinking: sm.is_thinking,
                                token_count: RwSignal::new(sm.token_count),
                                diagnosis_data: RwSignal::new(None),
                            });
                        }
                        if !loaded.is_empty() {
                            messages.set(loaded);
                        }
                    }
                }
            }
        });
    });

    // Initialize file upload callbacks
    let _ = Effect::new(move |_| {
        let files = attached_files;
        setup_file_callback("file-input-image", files);
        setup_file_callback("file-input-video", files);
        setup_file_callback("file-input-document", files);
        setup_file_callback("file-input-code", files);
    });

    let _ = Effect::new(move |_| {
        let gen_is  = is_generating;
        let gen_st  = gen_stats;
        let msgs    = messages;
        let thinking = is_thinking;
        let a_status = agentic_status;
        let r_trigger = refresh_trigger;

        listen_stream(
            // on_token: push text into character animation buffer
            move |text| {
                // If we were thinking, transition to showing output
                if thinking.get_untracked() {
                    thinking.set(false);
                    IS_THINKING.with(|t| t.set(false));
                }

                // Sanitize before pushing to buffer
                let clean = sanitize_think_tags(&text);
                if clean.is_empty() {
                    return; // Drop empty/tag-only tokens
                }

                if let Some(last) = msgs.with(|m| m.last().cloned()) {
                    if last.role == Role::Assistant && !last.is_thinking {
                        if med_triage_analyzing.get_untracked() {
                            // During med-triage analysis, accumulate tokens directly
                            // into content WITHOUT animation (hidden behind loading UI)
                            last.content.update(|s| s.push_str(&clean));
                        } else {
                            // Start animation if not running
                            start_char_animation(last.content);
                            // Push text into buffer for character-by-character reveal
                            push_to_char_buffer(&clean);
                        }
                    }
                }
            },
            // on_thinking: stream into thinking_content (sanitized)
            move |text| {
                if !thinking.get_untracked() {
                    thinking.set(true);
                    IS_THINKING.with(|t| t.set(true));
                    // Start thinking timer
                    thinking_start_time.set(Some(js_sys::Date::now()));
                    thinking_elapsed.set(0.0);
                    // Start a 100ms interval to update elapsed time
                    if let Some(window) = web_sys::window() {
                        let start = thinking_start_time;
                        let elapsed = thinking_elapsed;
                        let timer_closure = Closure::wrap(Box::new(move || {
                            if let Some(t0) = start.get_untracked() {
                                let now = js_sys::Date::now();
                                elapsed.set((now - t0) / 1000.0);
                            }
                        }) as Box<dyn FnMut()>);
                        let handle = window
                            .set_interval_with_callback_and_timeout_and_arguments_0(
                                timer_closure.as_ref().unchecked_ref(),
                                100,
                            )
                            .unwrap_or(-1);
                        timer_closure.forget();
                        thinking_timer_handle.set(Some(handle));
                    }
                }
                let clean = sanitize_think_tags(&text);
                if clean.is_empty() {
                    return; // Drop empty/tag-only content
                }
                if let Some(last) = msgs.with(|m| m.last().cloned()) {
                    if last.role == Role::Assistant && !last.is_thinking {
                        last.thinking_content.update(|s| s.push_str(&clean));
                    }
                }
            },
            // on_status: update agentic UI status
            move |text| {
                if text.is_empty() {
                    a_status.set(None);
                } else {
                    a_status.set(Some(text));
                }
            },
            // on_agentic_context: save 5W1H persona to DB
            move |query, context| {
                spawn_local(async move {
                    let _ = storage::save_persona(&query, &context).await;
                });
            },
            // on_done: stop animation, flush remaining, update stats
            move |tok, cache, ram| {
                thinking.set(false);
                IS_THINKING.with(|t| t.set(false));
                // Stop thinking timer
                if let Some(handle) = thinking_timer_handle.get_untracked() {
                    if let Some(window) = web_sys::window() {
                        window.clear_interval_with_handle(handle);
                    }
                    thinking_timer_handle.set(None);
                }
                thinking_start_time.set(None);

                // Stop med-triage loading state
                med_triage_analyzing.set(false);
                if let Some(handle) = med_triage_fact_timer.get_untracked() {
                    if let Some(window) = web_sys::window() {
                        window.clear_interval_with_handle(handle);
                    }
                    med_triage_fact_timer.set(None);
                }

                // Stop animation and flush remaining chars
                if let Some(last) = msgs.with_untracked(|m| m.last().cloned()) {
                    if last.role == Role::Assistant {
                        stop_char_animation(last.content);

                        // FALLBACK: If response content is empty but thinking has content,
                        // the model's answer is trapped in the thinking section.
                        // This happens with tiny models (0.5B, 0.8B) that don't properly
                        // separate reasoning from response. Promote thinking → response.
                        let response_text = last.content.get_untracked();
                        let thinking_text = last.thinking_content.get_untracked();
                        let clean_response = sanitize_think_tags(&response_text);
                        let is_response_empty = clean_response.replace("</", "").trim().is_empty();
                        if is_response_empty && !thinking_text.trim().is_empty() {
                            let clean_thinking = sanitize_think_tags(&thinking_text);
                            if !clean_thinking.trim().is_empty() {
                                last.content.set(clean_thinking);
                                last.thinking_content.set(String::new()); // Clear thinking since it's now the response
                            }
                        }

                        // Save finished message to DB
                        let r_text = last.content.get_untracked();
                        let t_text = last.thinking_content.get_untracked();
                        let msg_id = last.id.clone();
                        let c_id = last.conversation_id.clone();
                        let is_thinking = last.is_thinking;
                        
                        let is_first_exchange = msgs.with_untracked(|m| m.len() == 2);
                        let first_prompt = if is_first_exchange {
                            msgs.with_untracked(|m| m.first().map(|msg| msg.content.get_untracked()).unwrap_or_default())
                        } else {
                            String::new()
                        };
                        
                        spawn_local(async move {
                            let mut full_content = r_text;
                            if !t_text.is_empty() {
                                full_content = format!("<search_context>\n{}\n</search_context>\n{}", t_text, full_content);
                            }
                            let _ = storage::save_message(&storage::StoredMessage {
                                id: msg_id,
                                conversation_id: c_id.clone(),
                                role: "assistant".to_string(),
                                content: full_content,
                                timestamp: js_sys::Date::now() as i64,
                                token_count: tok,
                                is_thinking,
                            }).await;
                            
                            let _ = storage::increment_message_count(&c_id).await;
                            
                            if is_first_exchange && !first_prompt.is_empty() {
                                let new_title = extract_topic(&first_prompt);
                                let _ = storage::set_conversation_title(&c_id, &new_title).await;
                                r_trigger.update(|r| *r += 1);
                            }
                        });
                    }
                }
                gen_st.set(format!("{tok} tokens · cache {cache} · {ram:.1} MB"));
                gen_is.set(false);
            },
            // on_error
            move |msg| {
                thinking.set(false);
                IS_THINKING.with(|t| t.set(false));
                // Stop thinking timer on error
                if let Some(handle) = thinking_timer_handle.get_untracked() {
                    if let Some(window) = web_sys::window() {
                        window.clear_interval_with_handle(handle);
                    }
                    thinking_timer_handle.set(None);
                }
                thinking_start_time.set(None);
                // Stop med-triage loading state on error
                med_triage_analyzing.set(false);
                if let Some(handle) = med_triage_fact_timer.get_untracked() {
                    if let Some(window) = web_sys::window() {
                        window.clear_interval_with_handle(handle);
                    }
                    med_triage_fact_timer.set(None);
                }
                a_status.set(None);
                gen_st.set(format!("Error: {msg}"));
                gen_is.set(false);
            },
        );
    });

    let send = {
        let input_text = input_text;
        move || {
            let prompt = input_text.get_untracked().trim().to_string();
            if prompt.is_empty() || !model_loaded.get_untracked() { return; }

            // Resolve conversation ID
            let is_new_conversation = active_conversation_id.get_untracked().is_none();
            let conversation_id = active_conversation_id.get_untracked().unwrap_or_else(|| {
                let new_id = Uuid::new_v4().to_string();
                active_conversation_id.set(Some(new_id.clone()));
                new_id
            });
            
            // DB initialization for new conversations has been moved to the spawn_local block below
            
            // Build conversation history from existing messages (excluding thinking messages)
            let history: Vec<(String, String)> = messages.get_untracked()
                .iter()
                .filter(|m| !m.is_thinking)
                .map(|m| {
                    let role = match m.role {
                        Role::User => "user".to_string(),
                        Role::Assistant => "assistant".to_string(),
                    };
                    (role, m.content.get_untracked())
                })
                .collect();
            
            // Build enhanced prompt with file content
            let files = attached_files.get_untracked();
            let enhanced_prompt = if !files.is_empty() {
                let mut parts = Vec::new();
                
                for file in &files {
                    match file.file_type {
                        FileType::Image => {
                            // For images, note that we have an image attachment
                            parts.push(format!("[Attached image: {}]", file.name));
                        }
                        FileType::Document | FileType::Code => {
                            // For documents/code, extract and include the content
                            if let Some(content) = &file.content {
                                // Decode base64 content
                                let decoded = base64_decode(content);
                                parts.push(format!(
                                    "--- Begin {} {} ---\n{}\n--- End {} ---",
                                    file.file_type.icon(),
                                    file.name,
                                    decoded,
                                    file.name
                                ));
                            }
                        }
                        _ => {
                            parts.push(format!("[Attached file: {}]", file.name));
                        }
                    }
                }
                
                if parts.is_empty() {
                    prompt.clone()
                } else {
                    format!("{}\n\n{}", parts.join("\n\n"), prompt)
                }
            } else {
                prompt.clone()
            };
            
            // Add user message (show original prompt without file content for display)
            let user_msg_id = Uuid::new_v4().to_string();
            let user_msg = ChatMessage {
                id: user_msg_id.clone(),
                conversation_id: conversation_id.clone(),
                role:    Role::User,
                content: RwSignal::new(prompt.clone()),
                thinking_content: RwSignal::new(String::new()),
                is_thinking: false,
                token_count: RwSignal::new(0),
                diagnosis_data: RwSignal::new(None),
            };
            messages.update(|m| m.push(user_msg.clone()));

            // Store user message asynchronously
            let p_clone = prompt.clone();
            let c_id = conversation_id.clone();
            let r_trigger = refresh_trigger;
            let title_clone = if is_new_conversation {
                if prompt.len() > 30 { format!("{}...", &prompt[..30].trim_end()) } else { prompt.clone() }
            } else {
                String::new()
            };
            
            spawn_local(async move {
                // Determine if we need to initialize the conversation metadata
                if is_new_conversation {
                    let now = js_sys::Date::now() as i64;
                    let _ = storage::save_conversation(&storage::StoredConversation {
                        id: c_id.clone(),
                        title: title_clone,
                        created_at: now,
                        updated_at: now,
                        message_count: 0,
                        total_tokens: 0,
                        checkpoint_tokens: 0,
                        is_pinned: false,
                    }).await;
                }
                
                let _ = storage::save_message(&storage::StoredMessage {
                    id: user_msg_id,
                    conversation_id: c_id.clone(),
                    role: "user".to_string(),
                    content: p_clone,
                    timestamp: js_sys::Date::now() as i64,
                    token_count: 0,
                    is_thinking: false,
                }).await;
                let _ = storage::increment_message_count(&c_id).await;
                
                // Only trigger sidebar refresh AFTER all creations are confirmed in IndexedDB
                if is_new_conversation {
                    r_trigger.update(|r| *r += 1);
                }
            });
            
            // Add empty assistant placeholder
            let assistant_msg_id = Uuid::new_v4().to_string();
            let assistant_content = RwSignal::new(String::new());
            let assistant_thinking = RwSignal::new(String::new());
            let assistant_msg = ChatMessage {
                id: assistant_msg_id.clone(),
                conversation_id: conversation_id.clone(),
                role:    Role::Assistant,
                content: assistant_content,
                thinking_content: assistant_thinking,
                is_thinking: false,
                token_count: RwSignal::new(0),
                diagnosis_data: RwSignal::new(None),
            };
            messages.update(|m| m.push(assistant_msg.clone()));

            // Store blank assistant message asynchronously (will be updated on Done)
            let c_id2 = conversation_id.clone();
            spawn_local(async move {
                let _ = storage::save_message(&storage::StoredMessage {
                    id: assistant_msg_id,
                    conversation_id: c_id2,
                    role: "assistant".to_string(),
                    content: String::new(),
                    timestamp: js_sys::Date::now() as i64,
                    token_count: 0,
                    is_thinking: false,
                }).await;
            });

            input_text.set(String::new());
            attached_files.set(Vec::new()); // Clear attached files after sending
            is_generating.set(true);
            is_thinking.set(false);
            gen_stats.set(String::new());

            // Clear any leftover char buffer from previous generation
            CHAR_BUFFER.with(|buf| buf.borrow_mut().clear());
            INTERVAL_HANDLE.with(|h| {
                if let Some(handle) = h.get() {
                    if let Some(window) = web_sys::window() {
                        window.clear_interval_with_handle(handle);
                    }
                    h.set(None);
                }
            });

            let sam = sampling.get_untracked();
            let sp  = sparsity.get_untracked();
            
            // Debug: Log entire cogs list
            let cogs_list = cogs.get_untracked();
            web_sys::console::log_1(&format!("[DEBUG] Cogs list: {:?}", cogs_list.iter().map(|c| format!("{}={}", c.id, c.enabled)).collect::<Vec<_>>()).into());
            
            // Check if web search cog is enabled
            let web_search_enabled = cogs_list
                .iter()
                .any(|c| c.id == "builtin-web-search" && c.enabled);
            
            // Check if med-triage cog is enabled
            let med_triage_enabled = cogs_list
                .iter()
                .any(|c| c.id == "builtin-med-triage" && c.enabled);
            
            // Log cog status for debugging
            web_sys::console::log_1(&format!("[Web Search Cog] enabled: {}", web_search_enabled).into());
            web_sys::console::log_1(&format!("[Med-Triage Cog] enabled: {}", med_triage_enabled).into());
            
            // Check if we're in an active medical triage session by looking at last assistant message
            // We're in triage mode if: last assistant message has a question AND no diagnosis was given yet
            let last_assistant_was_triage = messages.get_untracked().iter().rev()
                .filter(|m| matches!(m.role, Role::Assistant))
                .filter(|m| !m.content.get_untracked().is_empty())  // Skip empty placeholders
                .next()
                .map(|m| {
                    let content = m.content.get_untracked();
                    // In triage if: asking a question (has ?) AND hasn't given diagnosis yet (no [DIAGNOSIS] tag)
                    content.contains("?") && !content.contains("[DIAGNOSIS]")
                })
                .unwrap_or(false);
            
            web_sys::console::log_1(&format!("[Med-Triage Cog] last_assistant_was_triage: {}", last_assistant_was_triage).into());
            
            // Check if this is a medical symptom query OR we're continuing a triage session
            let needs_med_triage = med_triage_enabled && {
                let p = prompt.to_lowercase();
                let is_symptom = p.contains("hurt") || p.contains("pain") || p.contains("ache") ||
                    p.contains("sore") || p.contains("injury") || p.contains("wound") ||
                    p.contains("swollen") || p.contains("swelling") || p.contains("bruise") ||
                    p.contains("bleeding") || p.contains("rash") || p.contains("itch") ||
                    p.contains("cough") || p.contains("fever") || p.contains("cold") ||
                    p.contains("headache") || p.contains("migraine") || p.contains("nausea") ||
                    p.contains("dizzy") || p.contains("dizziness") || p.contains("fatigue") ||
                    p.contains("tired") || p.contains("weak") || p.contains("numb") ||
                    p.contains("tingling") || p.contains("stiff") || p.contains("cramp") ||
                    p.contains("burning") || p.contains("throbbing") || p.contains("sharp") ||
                    p.contains("dull") || p.contains("chronic") || p.contains("acute") ||
                    p.contains("symptom") || p.contains("diagnosis") || p.contains("medical") ||
                    p.contains("health") || p.contains("sick") || p.contains("ill") ||
                    p.contains("my neck") || p.contains("my back") || p.contains("my head") ||
                    p.contains("my chest") || p.contains("my stomach") || p.contains("my arm") ||
                    p.contains("my leg") || p.contains("my knee") || p.contains("my shoulder") ||
                    p.contains("my hand") || p.contains("my foot") || p.contains("my eye") ||
                    p.contains("my ear") || p.contains("my throat") || p.contains("my heart") ||
                    p.contains("neck is") || p.contains("back is") || p.contains("head is") ||
                    p.contains("chest is") || p.contains("stomach is") || p.contains("arm is") ||
                    p.contains("leg is") || p.contains("knee is") || p.contains("shoulder is");
                
                // Activate if: new symptom OR continuing triage session (and not ending it)
                let is_continuing = last_assistant_was_triage && !p.contains("stop") && !p.contains("cancel") && !p.contains("never mind");
                web_sys::console::log_1(&format!("[Med-Triage Cog] needs_triage: {}, continuing: {}, prompt: {}", is_symptom, is_continuing, p).into());
                is_symptom || is_continuing
            };
            
            // Store med-triage flag for use in async block
            let is_med_triage = needs_med_triage;
            
            // Keywords that suggest the query needs web search
            let needs_search = web_search_enabled && {
                let p = prompt.to_lowercase();
                let needs = p.contains("current") || p.contains("latest") || p.contains("recent") ||
                p.contains("news") || p.contains("today") || p.contains("now") ||
                p.contains("weather") || p.contains("price") || p.contains("stock") ||
                p.contains("who is") || p.contains("what is") && p.contains("now") ||
                p.contains("when") && (p.contains("next") || p.contains("this year")) ||
                p.contains("search") || p.contains("look up") || p.contains("find") ||
                p.contains("happening") || p.contains("going on") || p.contains("2024") ||
                p.contains("2025") || p.contains("2026") ||
                p.contains("situation") || p.contains("conflict") || p.contains("war") ||
                p.contains("crisis") || p.contains("update") || p.contains("events") ||
                p.contains("iran") || p.contains("israel") || p.contains("ukraine") ||
                p.contains("president") || p.contains("election") || p.contains("government") ||
                p.contains("real-time") || p.contains("right now") || p.contains("this week") ||
                p.contains("this month") || p.contains("this year");
                web_sys::console::log_1(&format!("[Web Search Cog] needs_search: {}, prompt: {}", needs, p).into());
                needs
            };

            // Clone signals for async block
            let is_searching_sig = is_searching;
            let search_query_sig = search_query;
            let search_results_sig = search_results;
            let is_gen_sig = is_generating;  // Clone for cancellation check
            
            spawn_local(async move {
                // Check if cancelled before starting
                if !is_gen_sig.get_untracked() {
                    return;
                }
                
                let mut agentic_results = None;
                let mut cached_5w1h = None;
                
                // Build the final prompt - inject medical triage system prompt if needed
                let final_prompt = if is_med_triage {
                    web_sys::console::log_1(&format!("[Med-Triage Cog] Injecting triage prompt for: {}", prompt).into());
                    
                    // Build conversation history for context
                    let msgs = messages.get_untracked();
                    let mut triage_history = String::new();
                    
                    // Get recent messages for context (last 10 messages max)
                    for msg in msgs.iter().rev().take(10).collect::<Vec<_>>().iter().rev() {
                        let content = msg.content.get_untracked();
                        if content.is_empty() { continue; }
                        
                        match msg.role {
                            Role::User => {
                                triage_history.push_str(&format!("User: {}\n", content));
                            }
                            Role::Assistant => {
                                triage_history.push_str(&format!("Assistant: {}\n", content));
                            }
                        }
                    }
                    
                    // Count actual Q&A exchanges
                    let user_count = triage_history.matches("User:").count();
                    let assistant_count = triage_history.matches("Assistant:").count();
                    let exchange_count = user_count.min(assistant_count);
                    
                    web_sys::console::log_1(&format!("[Med-Triage Cog] Exchange count: {}, History:\n{}", exchange_count, triage_history).into());
                    
                    // Check if user has already answered questions (multiple lines in their response)
                    let user_answers = triage_history.lines()
                        .filter(|l| l.starts_with("User:"))
                        .skip(1) // Skip initial symptom
                        .count();
                    
                    // If exchange_count >= 2 OR user has provided detailed answers, give diagnosis
                    if exchange_count >= 2 || user_answers >= 1 {
                        // Activate med-triage loading state with fun facts
                        med_triage_analyzing.set(true);
                        med_triage_fact.set(get_random_health_fact().to_string());
                        // Start rotating fun facts every 4 seconds
                        if let Some(window) = web_sys::window() {
                            let fact_sig = med_triage_fact;
                            let fact_closure = Closure::wrap(Box::new(move || {
                                fact_sig.set(get_random_health_fact().to_string());
                            }) as Box<dyn FnMut()>);
                            let handle = window
                                .set_interval_with_callback_and_timeout_and_arguments_0(
                                    fact_closure.as_ref().unchecked_ref(),
                                    4000,
                                )
                                .unwrap_or(-1);
                            fact_closure.forget();
                            med_triage_fact_timer.set(Some(handle));
                        }

                        // Enough questions answered - provide detailed diagnosis
                        format!(
                            "CONVERSATION SO FAR:\n{}\n\n\
                            You are a medical triage assistant. Based on the conversation above, diagnose the condition.\n\n\
                            CRITICAL RULE - BODY PART MATCHING:\n\
                            The condition you diagnose MUST affect the SAME body part the user mentioned.\n\
                            - If user says \"foot hurts\" → diagnose a FOOT condition (Plantar Fasciitis, Sprain, Tendinitis) NOT Gastritis or Stomach condition.\n\
                            - If user says \"headache\" → diagnose a HEAD condition (Migraine, Tension Headache) NOT Foot condition.\n\
                            - If user says \"chest pain\" → diagnose a CHEST condition (Angina, Costochondritis) NOT Stomach condition.\n\
                            The condition MUST be anatomically related to the body part the user described.\n\n\
                            RULES:\n\
                            1. Do NOT repeat the user's symptom as the condition name. Identify a SPECIFIC medical condition.\n\
                            2. Each array item MUST be unique. DO NOT repeat or rephrase the same item.\n\
                            3. Keep all text SHORT. Maximum 3 items per array.\n\n\
                            Output ONLY this JSON. No other text. STOP after [/DIAGNOSIS]:\n\
                            [DIAGNOSIS]{{\"condition\":\"Specific Condition\",\"severity\":50,\"commonality\":50,\"recovery\":50,\"recommendations\":[\"rec1\",\"rec2\",\"rec3\"],\"warning_signs\":[\"sign1\",\"sign2\"],\"differentials\":[{{\"condition\":\"Alt Condition\",\"likelihood\":30}}]}}[/DIAGNOSIS]\n\n\
                            Rules:\n\
                            - severity, commonality, recovery: 0-100\n\
                            - recommendations: 3 items max, all different\n\
                            - warning_signs: 2 items max, all different\n\
                            - differentials: 1-2 items\n\
                            - NO repeated items. STOP after [/DIAGNOSIS].",
                            triage_history
                        )
                    } else {
                        // Generate ALL remaining questions at once as a questionnaire
                        format!(
                            "The user reports: \"{}\"\n\n\
                            Generate 4 follow-up questions about this symptom. Each question must mention the body part from the symptom above.\n\
                            Do NOT answer the questions. Only write the questions.\n\
                            Do NOT use brackets or placeholders. Write actual questions.\n\n\
                            Example for foot pain:\n\
                            1. When did your foot start hurting?\n\
                            2. How severe is your foot pain on a scale of 1-10?\n\
                            3. Which part of your foot hurts the most?\n\
                            4. Does walking make your foot pain worse?\n\n\
                            Now write 4 questions for the symptom above. Output ONLY the numbered questions.",
                            prompt
                        )
                    }
                } else if needs_search {
                    // Try to recall cached 5W1H context before spinning up search
                    is_searching_sig.set(true);
                    let a_status = agentic_status;
                    a_status.set(Some("Recalling local context...".into()));
                    if let Ok(Some(cached_persona)) = storage::find_similar_persona(&prompt).await {
                        cached_5w1h = Some(cached_persona);
                    }
                    a_status.set(None);
                    
                    // Show searching UI
                    search_query_sig.set(prompt.clone());
                    search_results_sig.set(Vec::new());
                    
                    web_sys::console::log_1(&format!("[Web Search Cog] Performing search for: {}", prompt).into());
                    
                    // Perform web search with timeout handling, using configured max results
                    let ws_max = web_search_config.get_untracked().max_results;
                    let search_result = tauri_bridge::web_search(&prompt, ws_max).await;
                    
                    // Check if cancelled after search
                    if !is_gen_sig.get_untracked() {
                        is_searching_sig.set(false);
                        return;
                    }
                    
                    match search_result {
                        Ok(results) => {
                            // Update search results for UI
                            let ui_results: Vec<SearchResultItem> = results.iter()
                                .map(|r| SearchResultItem {
                                    title: r.title.clone(),
                                    url: r.url.clone(),
                                    snippet: r.snippet.clone(),
                                })
                                .collect();
                            search_results_sig.set(ui_results);
                            is_searching_sig.set(false);
                            
                            if !results.is_empty() {
                                agentic_results = Some(results);
                                enhanced_prompt
                            } else {
                                web_sys::console::log_1(&"[Web Search Cog] No results found, using original prompt".into());
                                enhanced_prompt
                            }
                        }
                        Err(e) => {
                            is_searching_sig.set(false);
                            // Log error but continue with original prompt
                            web_sys::console::log_1(&format!("[Web Search Error: {}]", e).into());
                            enhanced_prompt
                        }
                    }
                } else {
                    enhanced_prompt
                };
                
                let args = GenerateArgs {
                    request: GenerateRequest {
                        prompt: final_prompt,
                        max_new_tokens: 180,
                        sampling: sam,
                        sparsity: sp,
                        history,
                        reset_context: if is_new_conversation { Some(true) } else { Some(false) },
                        thinking_enabled: thinking_enabled.get_untracked(),
                        agentic_search_results: agentic_results,
                        cached_5w1h,
                        use_custom_sampling: Some(use_custom_sampling.get_untracked()),
                        agentic_mode: Some(autopilot_enabled.get_untracked()),
                    },
                };
                if let Err(e) = tauri_bridge::invoke_unit("generate_stream", &args).await {
                    assistant_content.update(|s| s.push_str(&format!("\n[Error: {e}]")));
                    is_generating.set(false);
                }
            });
        }
    };

    let cancel = move |_| {
        // Immediately update UI state
        is_generating.set(false);
        is_searching.set(false);
        search_results.set(Vec::new());
        agentic_status.set(None);
        
        // Then cancel backend generation
        #[derive(Serialize)] struct Empty {}
        spawn_local(async { let _ = tauri_bridge::invoke_unit("cancel_generation", &Empty {}).await; });
    };

    view! {
        <div style="display:flex;flex-direction:column;height:100%;min-height:0;overflow:hidden;position:relative;">

            // Background Jarvis visuals for autopilot (pure Rust canvas)
            <Show when=move || autopilot_enabled.get()>
                <div style="position:absolute;inset:0;z-index:0;pointer-events:none;overflow:hidden;">
                    // Top half: crisp, full opacity
                    <div style="position:absolute;top:0;left:0;right:0;height:55%;overflow:hidden;opacity:0.55;mix-blend-mode:screen;">
                        <crate::components::jarvis::JarvisCanvas model_id=model_id is_generating=is_generating is_thinking=is_thinking />
                    </div>
                    // Bottom half: blurred fade for depth
                    <div style="position:absolute;bottom:0;left:0;right:0;height:55%;overflow:hidden;opacity:0.2;filter:blur(6px);mix-blend-mode:screen;-webkit-mask-image:linear-gradient(to bottom, rgba(0,0,0,0.6), transparent);mask-image:linear-gradient(to bottom, rgba(0,0,0,0.6), transparent);">
                        <div style="position:relative;width:100%;height:100%;margin-top:-45%;">
                            <crate::components::jarvis::JarvisCanvas model_id=model_id is_generating=is_generating is_thinking=is_thinking />
                        </div>
                    </div>
                </div>
            </Show>

            // ── Agentic Mode Premium Animation ───────────────────────────────────
            <Show when=move || autopilot_enabled.get() && is_generating.get()>
                <div class="agentic-container" style="animation: fadeInUp 0.3s ease both;">
                    // Scan line effect
                    <div class="agentic-scan-line"></div>
                    
                    // Orbital animation system
                    <div class="agentic-orbital-system">
                        // Pulse rings
                        <div class="agentic-pulse-ring"></div>
                        <div class="agentic-pulse-ring"></div>
                        <div class="agentic-pulse-ring"></div>
                        
                        // Particles
                        <div class="agentic-particles">
                            <div class="agentic-particle"></div>
                            <div class="agentic-particle"></div>
                            <div class="agentic-particle"></div>
                            <div class="agentic-particle"></div>
                            <div class="agentic-particle"></div>
                            <div class="agentic-particle"></div>
                        </div>
                        
                        // Orbital rings
                        <div class="agentic-ring agentic-ring-1"></div>
                        <div class="agentic-ring agentic-ring-2"></div>
                        <div class="agentic-ring agentic-ring-3"></div>
                        
                        // Core
                        <div class="agentic-core"></div>
                    </div>
                    
                    // Status text
                    <div class="agentic-text-container">
                        <span class="agentic-label">Agentic Mode Active</span>
                        <span class="agentic-status agentic-status-cursor">
                            {move || {
                                let status = agentic_status.get();
                                status.unwrap_or_else(|| "Processing...".to_string())
                            }}
                        </span>
                    </div>
                </div>
            </Show>

            // ── Tool Calling UI (Web Search Progress) ───────────────────────────
            <Show when=move || !search_results.get().is_empty()>
                <div style="
                    padding:10px 16px;
                    background:rgba(255,107,43,.04);
                    border-bottom:1px solid rgba(255,107,43,.12);
                    animation:slideDown 0.3s ease;
                ">
                    // Header row: icon + status + source count + close button
                    // Header row: icon + status + source count + close button
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                        {move || if is_generating.get() {
                            view!{ <svg class="spin-animation" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--or-3)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg> }.into_any()
                        } else {
                            view!{ <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--success)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg> }.into_any()
                        }}
                        <div style="display:flex;flex:1;align-items:center;justify-content:space-between;">
                            <span style="font-weight:600;font-size:13px;color:var(--text-1);">
                                {move || if is_generating.get() {
                                    format!("Searching {} sources", search_results.get().len())
                                } else {
                                    format!("Searched {} sources", search_results.get().len())
                                }}
                            </span>
                            // Close button to dismiss search results
                            <button
                                title="Dismiss search results"
                                style="background:transparent;border:none;color:var(--text-3);cursor:pointer;padding:4px 6px;display:flex;align-items:center;justify-content:center;border-radius:4px;transition:all .2s;font-size:16px;line-height:1;"
                                on:click=move |_| {
                                    search_results.set(Vec::new());
                                    search_query.set(String::new());
                                }
                            >
                                "×"
                            </button>
                        </div>
                    </div>
                    // Compact source pills row
                    <div style="display:flex;flex-wrap:wrap;gap:6px;">
                        {move || {
                            let results = search_results.get();
                            results.iter().enumerate().map(|(i, r)| {
                                let url = r.url.clone();
                                let domain = {
                                    let u = r.url.clone();
                                    u.split("//").nth(1).unwrap_or(&u)
                                     .split('/').next().unwrap_or(&u)
                                     .replace("www.", "")
                                     .to_string()
                                };
                                let title_short = if r.title.len() > 30 { format!("{}…", &r.title[..28]) } else { r.title.clone() };
                                let delay = 0.08 + (i as f32 * 0.1);
                                view! {
                                    <a
                                        href=url
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        title=title_short.clone()
                                        style=format!(
                                            "display:inline-flex;align-items:center;gap:5px;
                                            padding:4px 10px;border-radius:20px;
                                            background:rgba(255,255,255,.04);
                                            border:1px solid rgba(255,255,255,.08);
                                            font-size:11px;color:var(--text-2);
                                            text-decoration:none;
                                            transition:all .2s ease;
                                            animation:fadeInSlide 0.35s ease {}s both;
                                            cursor:pointer;",
                                            delay
                                        )
                                    >
                                        <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="var(--or-4)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
                                        <span style="max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{domain}</span>
                                    </a>
                                }
                            }).collect::<Vec<_>>()
                        }}
                    </div>
                </div>
            </Show>

            // ── Attached Files Panel (above chat) ───────────────────────────────
            <Show when=move || !attached_files.get().is_empty()>
                <div style="
                    padding:8px 16px;
                    background:rgba(255,255,255,.02);
                    border-bottom:1px solid var(--border);
                    display:flex;
                    align-items:center;
                    gap:10px;
                    min-height:44px;
                ">
                    <div style="display:flex;align-items:center;gap:6px;flex:1;overflow:hidden;">
                        // Show first file always
                        {move || {
                            let files = attached_files.get();
                            if let Some(first) = files.first() {
                                let file_id = first.id.clone();
                                let file_name = first.name.clone();
                                let display_name = if file_name.len() > 20 { format!("{}...", &file_name[..17]) } else { file_name.clone() };
                                view! {
                                    <div style="
                                        display:flex;align-items:center;gap:6px;
                                        padding:6px 10px;border-radius:6px;
                                        background:rgba(255,107,43,.1);
                                        border:1px solid rgba(255,107,43,.2);
                                        font-size:12px;color:var(--text-2);
                                        flex-shrink:0;
                                    ">
                                        <span>{first.file_type.icon()}</span>
                                        <span>{display_name}</span>
                                        <button
                                            style="background:transparent;border:none;color:var(--text-4);cursor:pointer;padding:0;font-size:14px;line-height:1;"
                                            on:click=move |_| {
                                                attached_files.update(|files| {
                                                    files.retain(|f| f.id != file_id);
                                                });
                                            }
                                        >"×"</button>
                                    </div>
                                }.into_any()
                            } else {
                                view! { <span></span> }.into_any()
                            }
                        }}
                        
                        // Show count of additional files with toggle
                        <Show when=move || attached_files.with(|f| f.len() > 1)>
                            <button
                                style="
                                    padding:6px 10px;border-radius:6px;
                                    background:rgba(255,255,255,.05);
                                    border:1px solid var(--border);
                                    font-size:12px;color:var(--text-3);
                                    cursor:pointer;
                                    display:flex;align-items:center;gap:4px;
                                "
                                on:click=move |_| show_all_files.update(|v| *v = !*v)
                            >
                                "+"{move || attached_files.get().len() - 1}" more"
                                <span style=move || if show_all_files.get() { "transform:rotate(180deg);transition:transform .2s;" } else { "transition:transform .2s;" }>"▼"</span>
                            </button>
                        </Show>
                    </div>
                    
                    // Clear all button
                    <button
                        style="
                            padding:6px 12px;border-radius:6px;
                            background:rgba(239,68,68,.1);
                            border:1px solid rgba(239,68,68,.2);
                            font-size:12px;color:#ef4444;
                            cursor:pointer;
                            flex-shrink:0;
                        "
                        on:click=move |_| attached_files.set(Vec::new())
                    >
                        "Clear all"
                    </button>
                </div>
                
                // Expanded file list (dropdown) - horizontally scrollable
                <Show when=move || show_all_files.get() && attached_files.with(|f| f.len() > 1)>
                    <div style="
                        padding:8px 16px;
                        background:rgba(255,255,255,.02);
                        border-bottom:1px solid var(--border);
                        display:flex;flex-wrap:nowrap;gap:6px;
                        overflow-x:auto;
                        animation:slideDown .2s ease;
                    ">
                        {move || {
                            let files = attached_files.get();
                            files.iter().skip(1).map(|file| {
                                let file_id = file.id.clone();
                                let file_name = file.name.clone();
                                let display_name = if file_name.len() > 20 { format!("{}...", &file_name[..17]) } else { file_name.clone() };
                                view! {
                                    <div style="
                                        display:flex;align-items:center;gap:6px;
                                        padding:6px 10px;border-radius:6px;
                                        background:rgba(255,107,43,.1);
                                        border:1px solid rgba(255,107,43,.2);
                                        font-size:12px;color:var(--text-2);
                                        flex-shrink:0;
                                    ">
                                        <span>{file.file_type.icon()}</span>
                                        <span>{display_name}</span>
                                        <button
                                            style="background:transparent;border:none;color:var(--text-4);cursor:pointer;padding:0;font-size:14px;line-height:1;"
                                            on:click=move |_| {
                                                attached_files.update(|files| {
                                                    files.retain(|f| f.id != file_id);
                                                });
                                            }
                                        >"×"</button>
                                    </div>
                                }
                            }).collect::<Vec<_>>()
                        }}
                    </div>
                </Show>
            </Show>

            // ── Message list ──────────────────────────────────────────────────
            <div style="
                flex:1;overflow-y:auto;
                padding:24px;
                display:flex;flex-direction:column;gap:16px;
                min-height:0;
                position:relative;
                z-index:1;
            ">
                // Empty state - only count non-thinking messages
                <Show when=move || messages.get().iter().filter(|m| !m.is_thinking).count() == 0>
                    <div style=move || format!(
                        "flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;opacity:.6;padding-top:{}px;",
                        if autopilot_enabled.get() { 280 } else { 60 }
                    )>
                        <div style="
                            width:56px;height:56px;
                            display:flex;align-items:center;justify-content:center;
                        ">
                            <img src="thefinal.svg" alt="FRUST Logo" style="width:100%;height:100%;object-fit:contain;" />
                        </div>
                        <div style="text-align:center;">
                            <div style="font-size:18px;font-weight:600;color:var(--text-1);margin-bottom:6px;">"Ready to run"</div>
                            <div style="font-size:13px;color:var(--text-3);">"Load a model from the sidebar, then start chatting."</div>
                        </div>
                    </div>
                </Show>

                // Messages - filter out purely hidden system messages
                <For
                    each=move || messages.get().into_iter().enumerate().filter(|(_, m)| !m.is_thinking)
                    key=|(_, msg)| msg.id.clone()
                    children=move |(_, msg)| {
                        let is_user = msg.role == Role::User;
                        let msg_id_for_cursor = msg.id.clone();
                        let msg_id_for_think_cursor = msg.id.clone();
                        
                        view! {
                            <div class="fade-in" style=move || if is_user {
                                "align-self:flex-end;max-width:72%;".to_string()
                            } else {
                                "align-self:flex-start;max-width:88%;".to_string()
                            }>
                                // Role label
                                <div style=move || format!(
                                    "font-size:10px;font-weight:600;letter-spacing:.5px;margin-bottom:5px;{}",
                                    if is_user { "text-align:right;color:var(--or-3);" } else { "color:var(--text-3);" }
                                )>
                                    {if is_user { "YOU" } else { "FRUST" }}
                                </div>
                                // Sleek Expandable Thought Process (DeepSeek style)
                                <Show when=move || !msg.thinking_content.get().is_empty()>
                                    <details
                                        // Keep open while generating+thinking, OR if there's content and generation just finished
                                        prop:open=move || {
                                            let generating = is_generating.get();
                                            let thinking = is_thinking.get();
                                            let has_content = !msg.thinking_content.get().is_empty();
                                            // Open during active thinking, or keep open if has content
                                            (generating && thinking) || has_content
                                        }
                                        style="margin-bottom:4px;font-size:13px;"
                                    >
                                        <summary style="cursor:pointer;color:var(--text-2);font-weight:600;font-size:12px;user-select:none;display:flex;align-items:center;gap:8px;outline:none;margin-bottom:8px;padding:4px 0;">
                                            <svg class="accordion-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
                                            <span style="letter-spacing:0.5px;">"THINKING PROCESS"</span>
                                            // Live thinking timer
                                            {move || {
                                                let elapsed = thinking_elapsed.get();
                                                if is_generating.get() && is_thinking.get() {
                                                    view! {
                                                        <>
                                                            <span style="font-size:11px;color:var(--text-3);font-family:'JetBrains Mono',monospace;">
                                                                {format!("· {:.1}s", elapsed)}
                                                            </span>
                                                            <svg class="spin-animation" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="var(--text-4)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v4"/><path d="M12 18v4"/><path d="M4.93 4.93l2.83 2.83"/><path d="M16.24 16.24l2.83 2.83"/><path d="M2 12h4"/><path d="M18 12h4"/><path d="M4.93 19.07l2.83-2.83"/><path d="M16.24 7.76l2.83-2.83"/></svg>
                                                        </>
                                                    }.into_any()
                                                } else if elapsed > 0.0 {
                                                    // Show final elapsed time after thinking completes
                                                    view! {
                                                        <span style="font-size:11px;color:var(--text-3);font-family:'JetBrains Mono',monospace;">
                                                            {format!("· {:.1}s", elapsed)}
                                                        </span>
                                                    }.into_any()
                                                } else {
                                                    view! { <span></span> }.into_any()
                                                }
                                            }}
                                        </summary>
                                        <div 
                                            class=move || if is_generating.get() && is_thinking.get() { "thinking-shimmer" } else { "" }
                                            style="padding:12px 14px;border-left:2px solid rgba(255,255,255,0.06);border-radius:var(--radius-sm);background:var(--bg-card);border-top:1px solid rgba(255,255,255,0.03);border-right:1px solid rgba(255,255,255,0.03);border-bottom:1px solid rgba(255,255,255,0.03);white-space:pre-wrap;line-height:1.6;font-family:'JetBrains Mono',monospace;font-size:11.5px;color:var(--text-3);margin-top:4px;"
                                        >
                                            {let current_id = msg_id_for_think_cursor.clone();
                                             move || {
                                                let is_last = current_id == messages.with(|m| m.last().map(|l| l.id.clone()).unwrap_or_default());
                                                if is_last && is_generating.get() {
                                                    if let Some(status) = agentic_status.get() {
                                                        view! {
                                                            <div style="margin-bottom:8px;display:flex;align-items:center;gap:8px;color:var(--or-3);font-weight:600;">
                                                                <div class="dot-live" style="width:6px;height:6px;"></div>
                                                                <span>{status}</span>
                                                            </div>
                                                        }.into_any()
                                                    } else {
                                                        view! { <span></span> }.into_any()
                                                    }
                                                } else {
                                                    view! { <span></span> }.into_any()
                                                }
                                             }
                                            }
                                            {move || sanitize_think_tags(&msg.thinking_content.get())}
                                            {let current_id = msg_id_for_think_cursor.clone();
                                             move || {
                                                let is_last = current_id == messages.with(|m| m.last().map(|l| l.id.clone()).unwrap_or_default());
                                                if is_last && is_generating.get() && is_thinking.get() {
                                                    view! { <span class="typing-cursor">""</span> }.into_any()
                                                } else {
                                                    view! { <span></span> }.into_any()
                                                }
                                            }}
                                        </div>
                                    </details>
                                </Show>

                                // Bubble
                                {let current_id = msg_id_for_cursor.clone();
                                 move || {
                                    let is_last = current_id == messages.with(|m| m.last().map(|l| l.id.clone()).unwrap_or_default());
                                    let has_content = !msg.content.get().is_empty();
                                    let has_thinking = !msg.thinking_content.get().is_empty();
                                    
                                    if is_user || (has_content && !(is_last && is_generating.get() && med_triage_analyzing.get())) || (is_last && is_generating.get() && !is_thinking.get() && has_thinking) {
                                        view! {
                                            <div style=if is_user {
                                                "background:linear-gradient(135deg,rgba(255,69,0,.12),rgba(255,140,0,.1));border:1px solid rgba(255,107,43,.2);border-radius:16px 16px 4px 16px;padding:12px 16px;font-size:14px;line-height:1.65;white-space:pre-wrap;word-break:break-word;color:var(--text-1);"
                                            } else {
                                                "background:var(--bg-card);border:1px solid var(--border);border-radius:16px 16px 16px 4px;padding:12px 16px;font-size:14px;line-height:1.65;word-break:break-word;color:var(--text-1);font-family:'JetBrains Mono',monospace;font-size:13px;"
                                            }>
                                                {move || {
                                                    let text = msg.content.get();
                                                    if is_user {
                                                        view! { <span>{text}</span> }.into_any()
                                                    } else {
                                                        let sanitized = sanitize_think_tags(&text);
                                                        
                                                        // Check for diagnosis data to render chart
                                                        let diagnosis = parse_diagnosis_from_text(&sanitized);
                                                        
                                                        // Remove [DIAGNOSIS]...[/DIAGNOSIS] block from display text
                                                        // Uses robust normalization to handle malformed tags from 0.5B model
                                                        let display_text = if diagnosis.is_some() {
                                                            strip_diagnosis_block(&sanitized)
                                                        } else {
                                                            sanitized.clone()
                                                        };
                                                        
                                                        // Inject a unique text placeholder before markdown parsing so that
                                                        // the cursor stays semantically inline (inside lists, code blocks, etc.)
                                                        let html = if is_last && is_generating.get() && !is_thinking.get() {
                                                            let mk_with_cursor = format!("{}FRUSTCURSORPLACEHOLDER", display_text);
                                                            let parsed = markdown_to_html(&mk_with_cursor);
                                                            parsed.replace("FRUSTCURSORPLACEHOLDER", "<span class=\"typing-cursor\"></span>")
                                                        } else {
                                                            markdown_to_html(&display_text)
                                                        };
                                                        
                                                        // Render diagnosis chart if present (CSS-based visualization)
                                                        let diagnosis_chart = if let Some(ref diag) = diagnosis {
                                                            let condition = diag.condition.clone();
                                                            let severity = diag.severity;
                                                            let commonality = diag.commonality;
                                                            let recovery = diag.recovery;
                                                            let summary = diag.description.clone();
                                                            let recommendations = diag.recommendations.clone();
                                                            let warning_signs = diag.warning_signs.clone();
                                                            let differentials = diag.differential_diagnoses.clone();
                                                            let home_remedies = diag.home_remedies.clone();
                                                            
                                                            // Severity: high=red, mid=yellow, low=green
                                                            let severity_color = if severity > 66.0 { "#ff4757" } else if severity > 33.0 { "#ffa502" } else { "#2ed573" };
                                                            // Commonality: high=green, mid=yellow, low=red
                                                            let common_color = if commonality > 66.0 { "#2ed573" } else if commonality > 33.0 { "#ffa502" } else { "#ff4757" };
                                                            // Recovery: high=green, mid=yellow, low=red
                                                            let recovery_color = if recovery > 66.0 { "#2ed573" } else if recovery > 33.0 { "#ffa502" } else { "#ff4757" };
                                                            
                                                            view! {
                                                                <div style="margin-top:16px;padding:20px;background:linear-gradient(135deg,rgba(0,200,150,0.08),rgba(0,150,200,0.05));border-radius:12px;border:1px solid rgba(0,200,150,0.25);">
                                                                    // Header with condition name
                                                                    <div style="font-size:16px;font-weight:700;color:var(--or-3);margin-bottom:16px;display:flex;align-items:center;gap:8px;">
                                                                        <span style="font-size:20px;">"🔬"</span>
                                                                        <span>"Assessment: " {condition}</span>
                                                                    </div>
                                                                    
                                                                    // Visual metrics with circular progress indicators
                                                                    <div style="display:flex;justify-content:space-around;gap:12px;margin-bottom:16px;">
                                                                        // Severity metric
                                                                        <div style="display:flex;flex-direction:column;align-items:center;gap:6px;">
                                                                            <div style="position:relative;width:70px;height:70px;">
                                                                                <svg viewBox="0 0 36 36" style="width:70px;height:70px;transform:rotate(-90deg);">
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="3"></circle>
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke=severity_color stroke-width="3" stroke-dasharray=format!("{} 100", severity) stroke-linecap="round"></circle>
                                                                                </svg>
                                                                                <div style=format!("position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);font-size:14px;font-weight:600;color:{};", severity_color)>
                                                                                    {format!("{:.0}%", severity)}
                                                                                </div>
                                                                            </div>
                                                                            <span style="font-size:11px;color:var(--text-3);font-weight:500;">"Severity"</span>
                                                                        </div>
                                                                        
                                                                        // Commonality metric
                                                                        <div style="display:flex;flex-direction:column;align-items:center;gap:6px;">
                                                                            <div style="position:relative;width:70px;height:70px;">
                                                                                <svg viewBox="0 0 36 36" style="width:70px;height:70px;transform:rotate(-90deg);">
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="3"></circle>
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke=common_color stroke-width="3" stroke-dasharray=format!("{} 100", commonality) stroke-linecap="round"></circle>
                                                                                </svg>
                                                                                <div style=format!("position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);font-size:14px;font-weight:600;color:{};", common_color)>
                                                                                    {format!("{:.0}%", commonality)}
                                                                                </div>
                                                                            </div>
                                                                            <span style="font-size:11px;color:var(--text-3);font-weight:500;">"Common"</span>
                                                                        </div>
                                                                        
                                                                        // Recovery metric
                                                                        <div style="display:flex;flex-direction:column;align-items:center;gap:6px;">
                                                                            <div style="position:relative;width:70px;height:70px;">
                                                                                <svg viewBox="0 0 36 36" style="width:70px;height:70px;transform:rotate(-90deg);">
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="3"></circle>
                                                                                    <circle cx="18" cy="18" r="15.5" fill="none" stroke=recovery_color stroke-width="3" stroke-dasharray=format!("{} 100", recovery) stroke-linecap="round"></circle>
                                                                                </svg>
                                                                                <div style=format!("position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);font-size:14px;font-weight:600;color:{};", recovery_color)>
                                                                                    {format!("{:.0}%", recovery)}
                                                                                </div>
                                                                            </div>
                                                                            <span style="font-size:11px;color:var(--text-3);font-weight:500;">"Recovery"</span>
                                                                        </div>
                                                                    </div>
                                                                    
                                                                    // Summary
                                                                    <div style="padding:12px;background:rgba(0,0,0,0.2);border-radius:8px;font-size:13px;color:var(--text-2);line-height:1.6;margin-bottom:14px;">
                                                                        {summary}
                                                                    </div>

                                                                    // Recommendations
                                                                    {if !recommendations.is_empty() {
                                                                        let rec_items = recommendations.clone();
                                                                        view! {
                                                                            <div style="margin-bottom:14px;">
                                                                                <div style="font-size:12px;font-weight:600;color:#2ed573;margin-bottom:8px;display:flex;align-items:center;gap:6px;">
                                                                                    <span>"💡"</span>
                                                                                    <span>"Recommendations"</span>
                                                                                </div>
                                                                                <div style="padding-left:4px;">
                                                                                    {rec_items.into_iter().map(|rec| {
                                                                                        view! {
                                                                                            <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:6px;font-size:12px;color:var(--text-2);line-height:1.5;">
                                                                                                <span style="color:#2ed573;flex-shrink:0;margin-top:2px;">"•"</span>
                                                                                                <span>{rec}</span>
                                                                                            </div>
                                                                                        }
                                                                                    }).collect::<Vec<_>>()}
                                                                                </div>
                                                                            </div>
                                                                        }.into_any()
                                                                    } else {
                                                                        view! { <span></span> }.into_any()
                                                                    }}

                                                                    // Warning Signs
                                                                    {if !warning_signs.is_empty() {
                                                                        let warn_items = warning_signs.clone();
                                                                        view! {
                                                                            <div style="margin-bottom:14px;">
                                                                                <div style="font-size:12px;font-weight:600;color:#ffa502;margin-bottom:8px;display:flex;align-items:center;gap:6px;">
                                                                                    <span>"🚨"</span>
                                                                                    <span>"Warning Signs — Seek Urgent Care If"</span>
                                                                                </div>
                                                                                <div style="padding:10px 12px;background:rgba(255,165,2,0.08);border-radius:8px;border-left:3px solid #ffa502;">
                                                                                    {warn_items.into_iter().map(|sign| {
                                                                                        view! {
                                                                                            <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:6px;font-size:12px;color:var(--text-2);line-height:1.5;">
                                                                                                <span style="color:#ffa502;flex-shrink:0;margin-top:2px;">"⚠"</span>
                                                                                                <span>{sign}</span>
                                                                                            </div>
                                                                                        }
                                                                                    }).collect::<Vec<_>>()}
                                                                                </div>
                                                                            </div>
                                                                        }.into_any()
                                                                    } else {
                                                                        view! { <span></span> }.into_any()
                                                                    }}

                                                                    // Differential Diagnoses
                                                                    {if !differentials.is_empty() {
                                                                        let diff_items = differentials.clone();
                                                                        view! {
                                                                            <div style="margin-bottom:14px;">
                                                                                <div style="font-size:12px;font-weight:600;color:#a55eea;margin-bottom:8px;display:flex;align-items:center;gap:6px;">
                                                                                    <span>"🔄"</span>
                                                                                    <span>"Also Consider"</span>
                                                                                </div>
                                                                                <div style="display:flex;flex-wrap:wrap;gap:8px;">
                                                                                    {diff_items.into_iter().map(|diff| {
                                                                                        let likelihood_color = if diff.likelihood > 60.0 { "#a55eea" } else if diff.likelihood > 30.0 { "#5352ed" } else { "var(--text-4)" };
                                                                                        view! {
                                                                                            <div style="display:flex;align-items:center;gap:6px;padding:6px 10px;background:rgba(165,94,234,0.1);border-radius:6px;border:1px solid rgba(165,94,234,0.2);">
                                                                                                <span style="font-size:12px;color:var(--text-2);">{diff.condition.clone()}</span>
                                                                                                <span style=format!("font-size:10px;font-weight:600;color:{};", likelihood_color)>{format!("{:.0}%", diff.likelihood)}</span>
                                                                                            </div>
                                                                                        }
                                                                                    }).collect::<Vec<_>>()}
                                                                                </div>
                                                                            </div>
                                                                        }.into_any()
                                                                    } else {
                                                                        view! { <span></span> }.into_any()
                                                                    }}
                                                                    
                                                                    // Home Remedies (only for non-serious diagnoses)
                                                                    {if !home_remedies.is_empty() {
                                                                        let remedy_items = home_remedies.clone();
                                                                        view! {
                                                                            <div style="margin-bottom:14px;">
                                                                                <div style="font-size:12px;font-weight:600;color:#2ed573;margin-bottom:8px;display:flex;align-items:center;gap:6px;">
                                                                                    <span>"🏠"</span>
                                                                                    <span>"Home Remedies"</span>
                                                                                </div>
                                                                                <div style="padding:10px 12px;background:rgba(46,213,115,0.08);border-radius:8px;border-left:3px solid #2ed573;">
                                                                                    {remedy_items.into_iter().map(|remedy| {
                                                                                        view! {
                                                                                            <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:6px;font-size:12px;color:var(--text-2);line-height:1.5;">
                                                                                                <span style="color:#2ed573;flex-shrink:0;margin-top:2px;">"✦"</span>
                                                                                                <span>{remedy}</span>
                                                                                            </div>
                                                                                        }
                                                                                    }).collect::<Vec<_>>()}
                                                                                </div>
                                                                            </div>
                                                                        }.into_any()
                                                                    } else {
                                                                        view! { <span></span> }.into_any()
                                                                    }}

                                                                    // Disclaimer — prominent warning banner
                                                                    <div style="display:flex;align-items:center;gap:10px;padding:12px 14px;background:rgba(255,71,87,0.1);border:1px solid rgba(255,71,87,0.3);border-radius:8px;margin-top:4px;">
                                                                        <span style="font-size:18px;flex-shrink:0;">"⚠️"</span>
                                                                        <span style="font-size:13px;font-weight:600;color:#ff6b81;line-height:1.4;">"This is informational only and NOT a medical diagnosis. Consult a healthcare professional for proper diagnosis and treatment."</span>
                                                                    </div>
                                                                </div>
                                                            }.into_any()
                                                        } else {
                                                            view! { <span></span> }.into_any()
                                                        };
                                                        
                                                        view! {
                                                            <>
                                                                <div class="markdown-content" inner_html=html></div>
                                                                {diagnosis_chart}
                                                            </>
                                                        }.into_any()
                                                    }
                                                }}
                                            </div>
                                        }.into_any()
                                    } else if is_last && is_generating.get() && !is_thinking.get() && (!has_content || med_triage_analyzing.get()) && !has_thinking {
                                        if med_triage_analyzing.get() {
                                            view! {
                                                <div style="background:linear-gradient(135deg,rgba(0,200,150,0.08),rgba(0,150,200,0.05));border:1px solid rgba(0,200,150,0.25);border-radius:16px 16px 16px 4px;padding:16px 20px;max-width:380px;">
                                                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;">
                                                        <div style="width:28px;height:28px;border:3px solid rgba(0,200,150,0.3);border-top-color:var(--or-3);border-radius:50%;animation:spin 1s linear infinite;"></div>
                                                        <span style="font-size:14px;font-weight:600;color:var(--or-3);">"Analyzing symptoms..."</span>
                                                    </div>
                                                    <div style="padding:10px 12px;background:rgba(0,0,0,0.2);border-radius:8px;border-left:3px solid rgba(0,200,150,0.4);">
                                                        <div style="font-size:12px;text-transform:uppercase;letter-spacing:1.2px;color:rgba(0,200,150,0.8);margin-bottom:6px;font-weight:600;">"💡 Did you know?"</div>
                                                        <div style="font-size:12px;color:var(--text-2);line-height:1.5;">{move || med_triage_fact.get()}</div>
                                                    </div>
                                                </div>
                                                <style>{"
                                                    @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
                                                "}</style>
                                            }.into_any()
                                        } else {
                                            view! {
                                                <div style="background:var(--bg-card);border:1px solid var(--border);border-radius:16px 16px 16px 4px;padding:12px 18px;display:inline-flex;gap:5px;align-items:center;">
                                                    <span class="typing-dot" style="background:var(--or-2);animation-delay:0s;"></span>
                                                    <span class="typing-dot" style="background:var(--or-3);animation-delay:.24s;"></span>
                                                    <span class="typing-dot" style="background:var(--or-4);animation-delay:.48s;"></span>
                                                </div>
                                            }.into_any()
                                        }
                                    } else {
                                        view! { <span></span> }.into_any()
                                    }
                                 }}
                            </div>
                        }
                    }
                />


            </div>

            // ── Stats strip ───────────────────────────────────────────────────
            <Show when=move || !gen_stats.get().is_empty()>
                <div style="
                    flex-shrink:0;
                    padding:6px 24px;
                    font-size:11px;font-family:'JetBrains Mono',monospace;
                    color:var(--text-3);
                    background:rgba(255,107,43,.04);
                    border-top:1px solid rgba(255,107,43,.1);
                ">
                    {move || gen_stats.get()}
                </div>
            </Show>

            // ── Input row ─────────────────────────────────────────────────────
            <div style="
                flex-shrink:0;
                padding:16px 20px;
                border-top:1px solid var(--border);
                background:rgba(12,14,21,0.8);
                backdrop-filter:blur(12px);
            ">
                // Mode toggle row (Fast/Thinking) above input
                <div style="display:flex;gap:8px;margin-bottom:10px;align-items:center;">
                    <button
                        id="mode-fast"
                        title="Fast mode — quicker responses without reasoning"
                        style=move || format!("
                            padding:6px 14px;border-radius:var(--radius-md);
                            border:1px solid {};
                            background:{};
                            cursor:pointer;font-size:13px;font-weight:500;
                            color:{};
                            transition:all .2s ease;
                        ",
                            if !thinking_enabled.get() { "rgba(59,130,246,.5)" } else { "var(--border)" },
                            if !thinking_enabled.get() { "rgba(59,130,246,.15)" } else { "transparent" },
                            if !thinking_enabled.get() { "#3b82f6" } else { "var(--text-muted)" },
                        )
                        on:click=move |_| thinking_enabled.set(false)
                    >
                        "Fast"
                    </button>
                    <button
                        id="mode-thinking"
                        title=move || if context_config.get().thinking_supported {
                            "Thinking mode — reasoning with step-by-step analysis"
                        } else {
                            "Thinking not supported by this model"
                        }
                        style=move || format!("
                            padding:6px 14px;border-radius:var(--radius-md);
                            border:1px solid {};
                            background:{};
                            cursor:{};
                            font-size:13px;font-weight:500;
                            color:{};
                            transition:all .2s ease;
                            opacity:{};
                        ",
                            if thinking_enabled.get() && context_config.get().thinking_supported { "rgba(255,107,43,.4)" } else { "var(--border)" },
                            if thinking_enabled.get() && context_config.get().thinking_supported { "rgba(255,107,43,.12)" } else { "transparent" },
                            if context_config.get().thinking_supported { "pointer" } else { "not-allowed" },
                            if thinking_enabled.get() && context_config.get().thinking_supported { "#ff6b2b" } else { "var(--text-muted)" },
                            if context_config.get().thinking_supported { "1" } else { "0.5" },
                        )
                        on:click=move |_| {
                            if context_config.get().thinking_supported {
                                thinking_enabled.set(true);
                            }
                        }
                    >
                        {move || if context_config.get().thinking_supported { "Thinking" } else { "Thinking (not supported)" }}
                    </button>
                </div>
                
                // Input area with plus button and textarea
                <div style="display:flex;gap:10px;align-items:flex-end;">
                    // Plus button for file uploads with dropdown menu
                    <div style="position:relative;">
                        <button
                            id="upload-btn"
                            title=move || {
                                let mid = model_id.get();
                                if let Some(info) = crate::components::settings::get_model_info(&mid) {
                                    if info.supports_multimodal() {
                                        "Attach images, videos, or files"
                                    } else {
                                        "Attach files (text extraction only)"
                                    }
                                } else {
                                    "Attach files"
                                }
                            }
                            style=move || {
                                let mid = model_id.get();
                                let has_multimodal = crate::components::settings::get_model_info(&mid)
                                    .map(|i| i.supports_multimodal())
                                    .unwrap_or(false);
                                format!(
                                    "width:44px;height:44px;border-radius:var(--radius-md);
                                    border:1px solid {};
                                    background:{};
                                    cursor:pointer;font-size:20px;
                                    display:flex;align-items:center;justify-content:center;
                                    transition:all .2s ease;
                                    flex-shrink:0;
                                    color:{};",
                                    if show_attach_menu.get() { "var(--or-3)" } else { "var(--border)" },
                                    if show_attach_menu.get() { "rgba(255,107,43,.1)" } else { "transparent" },
                                    if has_multimodal { "var(--or-3)" } else { "var(--text-muted)" },
                                )
                            }
                            on:click=move |_| {
                                show_attach_menu.update(|v| *v = !*v);
                            }
                        >
                            {move || if attached_files.get().is_empty() { "+" } else { "📎" }}
                        </button>
                        
                        // Dropdown menu for attachments
                        <Show when=move || show_attach_menu.get()>
                            <div style="
                                position:absolute;bottom:50px;left:0;
                                min-width:200px;
                                background:rgba(18,20,28,0.98);
                                border:1px solid rgba(255,255,255,0.15);
                                border-radius:var(--radius-md);
                                box-shadow:0 12px 48px rgba(0,0,0,.8);
                                z-index:1000;
                                overflow:hidden;
                                backdrop-filter:blur(16px);
                            ">
                                // Model capabilities indicator
                                {move || {
                                    let mid = model_id.get();
                                    if let Some(info) = crate::components::settings::get_model_info(&mid) {
                                        if info.supports_multimodal() {
                                            view! {
                                                <div style="padding:10px 14px;font-size:11px;color:var(--or-3);background:rgba(255,107,43,.1);border-bottom:1px solid rgba(255,255,255,0.1);font-weight:500;">
                                                    "🖼️ Multimodal model — images/videos supported"
                                                </div>
                                            }.into_any()
                                        } else {
                                            view! {
                                                <div style="padding:10px 14px;font-size:11px;color:#f59e0b;background:rgba(245,158,11,.1);border-bottom:1px solid rgba(255,255,255,0.1);font-weight:500;">
                                                    "📄 Text extraction only — no vision support"
                                                </div>
                                            }.into_any()
                                        }
                                    } else {
                                        view! { <span></span> }.into_any()
                                    }
                                }}
                                
                                // Attachment options
                                <button
                                    style="width:100%;padding:10px 12px;text-align:left;font-size:12px;color:var(--text-2);background:transparent;border:none;cursor:pointer;display:flex;align-items:center;gap:10px;"
                                    on:click=move |_| {
                                        show_attach_menu.set(false);
                                        frust_trigger_file_input("file-input-image");
                                    }
                                >
                                    <span style="font-size:16px;">"🖼️"</span>
                                    <span>"Upload Image"</span>
                                    {move || {
                                        let mid = model_id.get();
                                        if let Some(info) = crate::components::settings::get_model_info(&mid) {
                                            if !info.capabilities.vision {
                                                view! {
                                                    <span style="font-size:9px;margin-left:auto;padding:2px 6px;border-radius:8px;background:rgba(255,255,255,.05);color:var(--text-4);">
                                                        "Text only"
                                                    </span>
                                                }.into_any()
                                            } else {
                                                view! { <span></span> }.into_any()
                                            }
                                        } else {
                                            view! { <span></span> }.into_any()
                                        }
                                    }}
                                </button>
                                
                                <button
                                    style="width:100%;padding:10px 12px;text-align:left;font-size:12px;color:var(--text-2);background:transparent;border:none;cursor:pointer;display:flex;align-items:center;gap:10px;"
                                    on:click=move |_| {
                                        show_attach_menu.set(false);
                                        frust_trigger_file_input("file-input-video");
                                    }
                                >
                                    <span style="font-size:16px;">"🎬"</span>
                                    <span>"Upload Video"</span>
                                    {move || {
                                        let mid = model_id.get();
                                        if let Some(info) = crate::components::settings::get_model_info(&mid) {
                                            if !info.capabilities.video {
                                                view! {
                                                    <span style="font-size:9px;margin-left:auto;padding:2px 6px;border-radius:8px;background:rgba(255,255,255,.05);color:var(--text-4);">
                                                        "Not supported"
                                                    </span>
                                                }.into_any()
                                            } else {
                                                view! { <span></span> }.into_any()
                                            }
                                        } else {
                                            view! { <span></span> }.into_any()
                                        }
                                    }}
                                </button>
                                
                                <button
                                    style="width:100%;padding:10px 12px;text-align:left;font-size:12px;color:var(--text-2);background:transparent;border:none;cursor:pointer;display:flex;align-items:center;gap:10px;"
                                    on:click=move |_| {
                                        show_attach_menu.set(false);
                                        frust_trigger_file_input("file-input-document");
                                    }
                                >
                                    <span style="font-size:16px;">"📄"</span>
                                    <span>"Upload Document"</span>
                                    <span style="font-size:9px;margin-left:auto;padding:2px 6px;border-radius:8px;background:rgba(34,197,94,.1);color:#22c55e;">
                                        "Available"
                                    </span>
                                </button>
                                
                                <div style="height:1px;background:var(--border);"></div>
                                
                                <button
                                    style="width:100%;padding:10px 12px;text-align:left;font-size:12px;color:var(--text-2);background:transparent;border:none;cursor:pointer;display:flex;align-items:center;gap:10px;"
                                    on:click=move |_| {
                                        show_attach_menu.set(false);
                                        frust_trigger_file_input("file-input-code");
                                    }
                                >
                                    <span style="font-size:16px;">"💻"</span>
                                    <span>"Upload Code File"</span>
                                    <span style="font-size:9px;margin-left:auto;padding:2px 6px;border-radius:8px;background:rgba(34,197,94,.1);color:#22c55e;">
                                        "Available"
                                    </span>
                                </button>
                            </div>
                        </Show>
                    </div>
                    
                    <textarea
                        id="chat_input"
                        rows=1
                        placeholder=move || if model_loaded.get() { "Message FRUST..." } else { "Load a model first..." }
                        style="flex:1;min-height:44px;max-height:140px;padding:11px 14px;font-family:Inter,sans-serif;font-size:14px;border-radius:var(--radius-md);"
                        prop:value=move || input_text.get()
                        prop:disabled=move || !model_loaded.get()
                        on:input=move |e| {
                            let el: web_sys::HtmlTextAreaElement = event_target(&e);
                            input_text.set(el.value());
                        }
                        on:keydown={
                            let send = send.clone();
                            move |e: web_sys::KeyboardEvent| {
                                if e.key() == "Enter" && !e.shift_key() {
                                    e.prevent_default();
                                    send();
                                }
                            }
                        }
                    />

                    <Show
                        when=move || is_generating.get()
                        fallback={
                            let send = send.clone();
                            move || view! {
                                <button
                                    id="send_btn"
                                    class="btn"
                                    style="min-width:80px;height:44px;background:var(--or-3);color:white;border:none;border-radius:var(--radius-md);cursor:pointer;font-weight:600;"
                                    on:click={
                                        let send = send.clone();
                                        move |_| send()
                                    }
                                    prop:disabled=move || !model_loaded.get()
                                >"Send"</button>
                            }
                        }
                    >
                        <button
                            id="cancel_btn"
                            class="btn"
                            style="min-width:80px;height:44px;background:#ef4444;color:white;border:none;border-radius:var(--radius-md);cursor:pointer;font-weight:600;"
                            on:click=cancel
                        >"Stop"</button>
                    </Show>
                </div>
            </div>
            
            // Hidden file inputs for file uploads (using JS interop) - multiple selection enabled
            <input type="file" id="file-input-image" accept="image/*" multiple style="display:none;" />
            <input type="file" id="file-input-video" accept="video/*" multiple style="display:none;" />
            <input type="file" id="file-input-document" accept=".pdf,.doc,.docx,.txt,.md,.rtf,.odt" multiple style="display:none;" />
            <input type="file" id="file-input-code" accept=".rs,.js,.ts,.py,.java,.c,.cpp,.h,.hpp,.cs,.go,.rb,.php,.swift,.kt,.scala,.lua,.pl,.sh,.json,.yaml,.yml,.toml,.xml,.html,.css,.sql" multiple style="display:none;" />
        </div>
    }
}
