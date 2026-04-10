//! # Chat History Sidebar
//! 
//! Displays a list of past conversations with ability to:
//! - Create new chats
//! - Switch between conversations
//! - Delete conversations
//! - Auto-generate titles from first message

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;
use crate::storage::{self, StoredConversation};

#[component]
pub fn ChatHistorySidebar(
    /// Currently active conversation ID
    active_conversation_id: RwSignal<Option<String>>,
    /// Callback when a conversation is selected
    on_select: WriteSignal<String>,
    /// Callback when a new chat is requested
    on_new_chat: WriteSignal<bool>,
    /// Signal to trigger refresh of conversation list
    refresh_trigger: RwSignal<usize>,
) -> impl IntoView {
    let conversations = RwSignal::new(Vec::<StoredConversation>::new());
    let loading = RwSignal::new(true);
    let show_delete_confirm = RwSignal::new(None::<String>);
    
    // Load conversations on mount and when refresh is triggered
    Effect::new(move |_| {
        let _ = refresh_trigger.get(); // Subscribe to refresh trigger
        let convs_sig = conversations;
        let loading_sig = loading;
        
        spawn_local(async move {
            loading_sig.set(true);
            match storage::list_conversations().await {
                Ok(list) => {
                    convs_sig.set(list);
                }
                Err(e) => {
                    web_sys::console::error_1(&format!("Failed to load conversations: {}", e).into());
                }
            }
            loading_sig.set(false);
        });
    });
    
    // Delete conversation handler
    let delete_conversation = move |conv_id: String| {
        let convs_sig = conversations;
        let active_sig = active_conversation_id;
        let refresh_sig = refresh_trigger;
        
        spawn_local(async move {
            match storage::delete_conversation(&conv_id).await {
                Ok(_) => {
                    // Remove from local list
                    convs_sig.update(|list| {
                        list.retain(|c| c.id != conv_id);
                    });
                    // If this was the active conversation, clear it
                    if active_sig.get_untracked() == Some(conv_id) {
                        active_sig.set(None);
                    }
                    refresh_sig.update(|r| *r += 1);
                }
                Err(e) => {
                    web_sys::console::error_1(&format!("Failed to delete conversation: {}", e).into());
                }
            }
        });
    };
    // Toggle pin handler
    let toggle_pin = move |conv_id: String, is_pinned: bool| {
        let refresh_sig = refresh_trigger;
        spawn_local(async move {
            if let Err(e) = storage::set_conversation_pinned(&conv_id, !is_pinned).await {
                web_sys::console::error_1(&format!("Failed to toggle pin: {}", e).into());
            } else {
                refresh_sig.update(|r| *r += 1);
            }
        });
    };
    
    // Edit title state
    let editing_conversation_id = RwSignal::new(None::<String>);
    let edit_input = RwSignal::new(String::new());

    let save_title = move |conv_id: String, new_title: String| {
        let refresh_sig = refresh_trigger;
        spawn_local(async move {
            if let Err(e) = storage::set_conversation_title(&conv_id, &new_title).await {
                web_sys::console::error_1(&format!("Failed to save title: {}", e).into());
            } else {
                refresh_sig.update(|r| *r += 1);
            }
        });
        editing_conversation_id.set(None);
    };

    view! {
        <div style="display:flex;flex-direction:column;height:100%;background:rgba(8,10,15,0.95);">
            // Header with title and new chat button
            <div style="flex-shrink:0;padding:16px;border-bottom:1px solid rgba(255,255,255,0.07);display:flex;align-items:center;justify-content:space-between;">
                <span style="font-size:13px;font-weight:600;color:var(--text-2);">"Chats"</span>
                <button
                    style="display:flex;align-items:center;justify-content:center;width:28px;height:28px;background:rgba(255,107,43,0.15);border:1px solid rgba(255,107,43,0.3);border-radius:6px;cursor:pointer;color:var(--or-3);transition:all 0.2s;"
                    on:click=move |_| on_new_chat.set(true)
                    title="New chat"
                >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="12" y1="5" x2="12" y2="19"></line>
                        <line x1="5" y1="12" x2="19" y2="12"></line>
                    </svg>
                </button>
            </div>
            
            // Conversation list
            <div style="flex:1;overflow-y:auto;padding:8px;">
                <Show when=move || loading.get()>
                    <div style="display:flex;align-items:center;justify-content:center;padding:20px;color:var(--text-4);font-size:12px;">
                        "Loading..."
                    </div>
                </Show>
                
                <Show when=move || !loading.get() && conversations.with(|c| c.is_empty())>
                    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;color:var(--text-4);font-size:12px;text-align:center;gap:8px;">
                        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="opacity:0.5;">
                            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
                        </svg>
                        <span>"No conversations yet"</span>
                        <span style="font-size:11px;opacity:0.7;">"Click + to start a new chat"</span>
                    </div>
                </Show>
                
                <For
                    each=move || conversations.get()
                    key=|conv| format!("{}-{}-{}", conv.id, conv.is_pinned, conv.title)
                    children=move |conv: StoredConversation| {
                        // Clone for each use to avoid borrow issues
                        let conv_id_1 = conv.id.clone();
                        let conv_id_2 = conv.id.clone();
                        let conv_id_3 = conv.id.clone();
                        let conv_id_4 = conv.id.clone();
                        let title = conv.title.clone();
                        let title_display = if title.is_empty() { "Untitled chat".to_string() } else { title };
                        let msg_count = conv.message_count;
                        let is_pinned = conv.is_pinned;
                        
                        view! {
                                <div
                                    style=move || {
                                        let is_active = active_conversation_id.get() == Some(conv_id_1.clone());
                                        format!(
                                            "position:relative;display:flex;align-items:center;gap:8px;padding:10px 12px;border-radius:6px;cursor:pointer;transition:all 0.2s;margin-bottom:4px;background:{};border:1px solid {};{}",
                                            if is_active { "rgba(255,107,43,0.12)" } else if is_pinned { "rgba(255,107,43,0.03)" } else { "transparent" },
                                            if is_active { "rgba(255,107,43,0.25)" } else { "transparent" },
                                            if is_pinned { "border-left:3px solid var(--or-3);" } else { "" }
                                        )
                                    }
                                    on:click=move |_| on_select.set(conv_id_2.clone())
                                >
                                // Chat icon
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style=move || {
                                    let is_active = active_conversation_id.get() == Some(conv_id_3.clone());
                                    format!("flex-shrink:0;color:{};", if is_active { "var(--or-3)" } else { "var(--text-4)" })
                                }>
                                    {if is_pinned {
                                        view! { <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path> }.into_any()
                                    } else {
                                        view! { <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path> }.into_any()
                                    }}
                                </svg>
                                
                                // Title and metadata
                                <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;">
                                    {let edit_cid = conv.id.clone();
                                     let title_clone = title_display.clone();
                                     let is_active = active_conversation_id.get() == Some(conv.id.clone());
                                     move || {
                                        let current_eid = editing_conversation_id.get();
                                        if current_eid == Some(edit_cid.clone()) {
                                            let sv_cid = edit_cid.clone();
                                            view! {
                                                <input
                                                    type="text"
                                                    style="width:100%;font-size:12px;color:var(--text-1);background:rgba(0,0,0,0.5);border:1px solid var(--or-3);border-radius:4px;padding:2px 4px;outline:none;"
                                                    prop:value=edit_input.get()
                                                    on:input=move |e| edit_input.set(event_target_value(&e))
                                                    on:keydown=move |e: leptos::ev::KeyboardEvent| {
                                                        if e.key() == "Enter" {
                                                            save_title(sv_cid.clone(), edit_input.get_untracked());
                                                        } else if e.key() == "Escape" || e.key() == "Esc" {
                                                            editing_conversation_id.set(None);
                                                        }
                                                    }
                                                    on:blur=move |_| {
                                                        editing_conversation_id.set(None);
                                                    }
                                                    autofocus=true
                                                />
                                            }.into_any()
                                        } else {
                                            let dbclick_cid = edit_cid.clone();
                                            let dbclick_title = title_clone.clone();
                                            view! {
                                                <span 
                                                    style=if is_active { "font-size:12px;color:var(--text-1);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:text;" } else { "font-size:12px;color:var(--text-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:text;" }
                                                    on:dblclick=move |e| {
                                                        e.stop_propagation();
                                                        edit_input.set(dbclick_title.clone());
                                                        editing_conversation_id.set(Some(dbclick_cid.clone()));
                                                    }
                                                    title="Double click to edit title"
                                                >
                                                    {dbclick_title.clone()}
                                                </span>
                                            }.into_any()
                                        }
                                     }
                                    }
                                    <span style="font-size:10px;color:var(--text-4);">
                                        {if msg_count > 100 { "100+ messages".to_string() } else if msg_count == 1 { "1 message".to_string() } else { format!("{} messages", msg_count) }}
                                    </span>
                                </div>
                                
                                <div class="chat-action-btns" style="display:flex;gap:4px;opacity:0;transition:opacity 0.2s;">
                                    // Pin button
                                    {let pin_id = conv.id.clone();
                                     let is_p = is_pinned;
                                     move || {
                                        let pin_id_click = pin_id.clone();
                                        view! {
                                            <button
                                                style="flex-shrink:0;display:flex;align-items:center;justify-content:center;width:24px;height:24px;background:transparent;border:none;border-radius:4px;cursor:pointer;color:var(--text-4);transition:all 0.2s;"
                                                class="chat-pin-btn"
                                                on:click=move |e: leptos::ev::MouseEvent| {
                                                    e.stop_propagation();
                                                    toggle_pin(pin_id_click.clone(), is_p);
                                                }
                                                title=if is_p { "Unpin chat" } else { "Pin chat" }
                                            >
                                                <svg width="12" height="12" viewBox="0 0 24 24" fill=if is_p { "currentColor" } else { "none" } stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                                    <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path>
                                                </svg>
                                            </button>
                                        }
                                     }
                                    }
                                    
                                    // Delete button
                                    {let del_id = conv.id.clone();
                                     move || {
                                        let del_id_click = del_id.clone();
                                        view! {
                                            <button
                                                style="flex-shrink:0;display:flex;align-items:center;justify-content:center;width:24px;height:24px;background:transparent;border:none;border-radius:4px;cursor:pointer;color:var(--text-4);transition:all 0.2s;"
                                                class="chat-delete-btn"
                                                on:click=move |e: leptos::ev::MouseEvent| {
                                                    e.stop_propagation();
                                                    show_delete_confirm.set(Some(del_id_click.clone()));
                                                }
                                                title="Delete chat"
                                            >
                                                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                                    <polyline points="3 6 5 6 21 6"></polyline>
                                                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                                                </svg>
                                            </button>
                                        }
                                     }
                                    }
                                </div>
                            </div>
                        }
                    }
                />
            </div>
            
            // Delete confirmation modal
            <Show when=move || show_delete_confirm.get().is_some()>
                <div style="position:fixed;inset:0;z-index:1000;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,0.7);backdrop-filter:blur(4px);">
                    <div style="background:#11141d;border:1px solid var(--border);border-radius:12px;padding:24px;max-width:320px;display:flex;flex-direction:column;gap:16px;box-shadow:0 20px 50px rgba(0,0,0,0.5);">
                        <div style="display:flex;align-items:center;gap:12px;">
                            <div style="width:40px;height:40px;border-radius:50%;background:rgba(239,68,68,0.15);display:flex;align-items:center;justify-content:center;">
                                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                    <polyline points="3 6 5 6 21 6"></polyline>
                                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                                </svg>
                            </div>
                            <div>
                                <div style="font-size:14px;font-weight:600;color:var(--text-1);">"Delete Chat?"</div>
                                <div style="font-size:12px;color:var(--text-3);">"This cannot be undone."</div>
                            </div>
                        </div>
                        <div style="display:flex;gap:8px;">
                            <button
                                style="flex:1;padding:10px 16px;font-size:12px;font-weight:500;border-radius:6px;border:1px solid var(--border);background:transparent;color:var(--text-2);cursor:pointer;transition:all 0.2s;"
                                on:click=move |_| show_delete_confirm.set(None)
                            >
                                "Cancel"
                            </button>
                            <button
                                style="flex:1;padding:10px 16px;font-size:12px;font-weight:500;border-radius:6px;border:none;background:#ef4444;color:white;cursor:pointer;transition:all 0.2s;"
                                on:click=move |_| {
                                    if let Some(conv_id) = show_delete_confirm.get_untracked() {
                                        delete_conversation(conv_id);
                                        show_delete_confirm.set(None);
                                    }
                                }
                            >
                                "Delete"
                            </button>
                        </div>
                    </div>
                </div>
            </Show>
            
            // Hover styles for action buttons
            <style>
                "
                .chat-action-btns { opacity: 0 !important; }
                div:hover > .chat-action-btns { opacity: 1 !important; }
                .chat-delete-btn:hover { background: rgba(239,68,68,0.15) !important; color: #ef4444 !important; }
                .chat-pin-btn:hover { background: rgba(255,255,255,0.1) !important; color: var(--text-1) !important; }
                "
            </style>
        </div>
    }
}
