//! # Chat View - Main chat interface
//!
//! Displays conversation and handles message sending

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;
use web_sys::HtmlTextAreaElement;

use crate::{api::PromptRequest, AppState, ViewType};

#[derive(Clone, Debug)]
struct Message {
    role: String,
    content: String,
    timestamp: i64,
}

#[component]
pub fn ChatView() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState not found");
    
    let messages = RwSignal::new(Vec::<Message>::new());
    let input_text = RwSignal::new(String::new());
    let error_msg = RwSignal::new(None::<String>);
    
    // Send message handler
    let send_message = move |_: leptos::ev::MouseEvent| {
        let text = input_text.get();
        if text.trim().is_empty() || state.is_generating.get() {
            return;
        }
        
        let connection = state.connection.get();
        if connection.is_none() {
            error_msg.set(Some("Not connected".to_string()));
            return;
        }
        
        let config = connection.unwrap();
        let user_message = text.trim().to_string();
        
        // Add user message
        messages.update(|msgs| {
            msgs.push(Message {
                role: "user".to_string(),
                content: user_message.clone(),
                timestamp: js_sys::Date::now() as i64,
            });
        });
        
        input_text.set(String::new());
        state.is_generating.set(true);
        error_msg.set(None);
        
        // Build conversation history
        let history: Vec<crate::api::ConversationMessage> = messages.get()
            .iter()
            .map(|m| crate::api::ConversationMessage {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect();
        
        spawn_local(async move {
            let api = crate::api::AutopilotApi::new(
                config.tunnel_url.clone(),
                config.api_key.clone(),
            );
            
            let request = PromptRequest {
                prompt: user_message,
                system_prompt: None,
                conversation_history: Some(history),
                sampling: None,
            };
            
            match api.send_prompt(request).await {
                Ok(response) => {
                    messages.update(|msgs| {
                        msgs.push(Message {
                            role: "assistant".to_string(),
                            content: response.response,
                            timestamp: js_sys::Date::now() as i64,
                        });
                    });
                }
                Err(e) => {
                    error_msg.set(Some(format!("Error: {}", e)));
                }
            }
            state.is_generating.set(false);
        });
    };
    
    // Clear conversation
    let clear_chat = move |_: leptos::ev::MouseEvent| {
        messages.set(Vec::new());
    };
    
    // Navigate to settings
    let go_settings = move |_: leptos::ev::MouseEvent| {
        state.current_view.set(ViewType::Settings);
    };
    
    view! {
        <div style="display:flex;flex-direction:column;height:100%;">
            // Header
            <div style="display:flex;justify-content:space-between;align-items:center;padding:12px 16px;background:var(--bg-secondary);border-bottom:1px solid var(--border);">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="font-size:20px;">"🚀"</span>
                    <span style="font-weight:600;color:var(--text-1);">"FRUST"</span>
                </div>
                <div style="display:flex;gap:8px;">
                    <button
                        style="padding:6px 10px;background:transparent;border:1px solid var(--border);border-radius:6px;color:var(--text-2);font-size:12px;cursor:pointer;"
                        on:click=clear_chat
                    >
                        "Clear"
                    </button>
                    <button
                        style="padding:6px 10px;background:transparent;border:1px solid var(--border);border-radius:6px;color:var(--text-2);font-size:12px;cursor:pointer;"
                        on:click=go_settings
                    >
                        "⚙"
                    </button>
                </div>
            </div>
            
            // Messages area
            <div style="flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px;">
                {move || {
                    let msgs = messages.get();
                    if msgs.is_empty() {
                        view! {
                            <div style="flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--text-3);gap:8px;">
                                <div style="font-size:48px;opacity:0.5;">"💬"</div>
                                <p style="font-size:14px;">"Start a conversation with your desktop AI"</p>
                            </div>
                        }.into_any()
                    } else {
                        view! {
                            <>
                                {msgs.iter().map(|msg| {
                                    let is_user = msg.role == "user";
                                    let content = msg.content.clone();
                                    view! {
                                        <div style=move || format!(
                                            "display:flex;justify-content:{};width:100%;",
                                            if is_user { "flex-end" } else { "flex-start" }
                                        )>
                                            <div style=move || format!(
                                                "max-width:80%;padding:10px 14px;border-radius:16px;font-size:14px;line-height:1.5;background:{};color:{};",
                                                if is_user { "var(--or-3)" } else { "var(--bg-secondary)" },
                                                if is_user { "white" } else { "var(--text-1)" }
                                            )>
                                                {content.clone()}
                                            </div>
                                        </div>
                                    }
                                }).collect::<Vec<_>>()
                            </>
                        }.into_any()
                    }
                }}
                
                // Generating indicator
                <Show when=move || state.is_generating.get()>
                    <div style="display:flex;justify-content:flex-start;width:100%;">
                        <div style="padding:10px 14px;border-radius:16px;background:var(--bg-secondary);color:var(--text-3);font-size:14px;">
                            <span style="animation:blink 1s infinite;">"Thinking..."</span>
                        </div>
                    </div>
                </Show>
                
                // Error message
                <Show when=move || error_msg.get().is_some()>
                    <div style="padding:10px;background:rgba(239,68,68,0.1);border-radius:8px;color:#ef4444;font-size:13px;">
                        {move || error_msg.get().unwrap_or_default()}
                    </div>
                </Show>
            </div>
            
            // Input area
            <div style="padding:12px 16px;background:var(--bg-secondary);border-top:1px solid var(--border);">
                <div style="display:flex;gap:8px;align-items:flex-end;">
                    <textarea
                        placeholder="Type a message..."
                        style="flex:1;padding:12px;background:var(--bg-input);border:1px solid var(--border);border-radius:12px;color:var(--text-1);font-size:14px;outline:none;resize:none;min-height:44px;max-height:120px;font-family:inherit;"
                        rows="1"
                        prop:value=move || input_text.get()
                        on:input=move |e| {
                            let el: HtmlTextAreaElement = event_target(&e);
                            input_text.set(el.value());
                            // Auto-resize
                            let _ = el.style().set_property("height", "auto");
                            let _ = el.style().set_property("height", &format!("{}px", el.scroll_height()));
                        }
                    />
                    <button
                        style=move || format!(
                            "width:44px;height:44px;background:var(--or-3);border:none;border-radius:12px;color:white;font-size:18px;cursor:pointer;display:flex;align-items:center;justify-content:center;opacity:{};",
                            if state.is_generating.get() { "0.5" } else { "1.0" }
                        )
                        prop:disabled=move || state.is_generating.get()
                        on:click=send_message
                    >
                        "↑"
                    </button>
                </div>
            </div>
        </div>
        
        <style>
            "@keyframes blink {
                0%, 50% { opacity: 1; }
                51%, 100% { opacity: 0.5; }
            }"
        </style>
    }
}
