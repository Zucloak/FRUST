//! # Settings View - Connection management
//!
//! View and manage connection settings

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::{AppState, ViewType};

#[component]
pub fn SettingsView() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState not found");
    
    let is_testing = RwSignal::new(false);
    let test_result = RwSignal::new(None::<bool>);
    let error_msg = RwSignal::new(None::<String>);
    
    // Test connection
    let test_connection = move |_: leptos::ev::MouseEvent| {
        let connection = state.connection.get();
        if connection.is_none() {
            error_msg.set(Some("Not connected".to_string()));
            return;
        }
        
        let config = connection.unwrap();
        is_testing.set(true);
        test_result.set(None);
        error_msg.set(None);
        
        spawn_local(async move {
            let api = crate::api::AutopilotApi::new(
                config.tunnel_url.clone(),
                config.api_key.clone(),
            );
            
            match api.health_check().await {
                Ok(true) => {
                    test_result.set(Some(true));
                }
                Ok(false) => {
                    test_result.set(Some(false));
                    error_msg.set(Some("Server returned error".to_string()));
                }
                Err(e) => {
                    test_result.set(Some(false));
                    error_msg.set(Some(format!("Connection failed: {}", e)));
                }
            }
            is_testing.set(false);
        });
    };
    
    // Disconnect
    let disconnect = move |_: leptos::ev::MouseEvent| {
        gloo_storage::LocalStorage::delete("autopilot_connection");
        state.connection.set(None);
        state.is_connected.set(false);
        state.current_view.set(ViewType::Connect);
    };
    
    // Go back to chat
    let go_back = move |_: leptos::ev::MouseEvent| {
        state.current_view.set(ViewType::Chat);
    };
    
    view! {
        <div style="display:flex;flex-direction:column;height:100%;">
            // Header
            <div style="display:flex;align-items:center;padding:12px 16px;background:var(--bg-secondary);border-bottom:1px solid var(--border);gap:12px;">
                <button
                    style="color:var(--text-2);background:transparent;border:none;font-size:20px;cursor:pointer;padding:0;"
                    on:click=go_back
                >
                    "←"
                </button>
                <span style="font-weight:600;color:var(--text-1);font-size:16px;">"Settings"</span>
            </div>
            
            <div style="flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:16px;">
                // Connection status
                {move || {
                    let conn = state.connection.get();
                    if let Some(config) = conn {
                        let tunnel_url = config.tunnel_url.clone();
                        let api_key_preview = format!("{}...", &config.api_key.chars().take(12).collect::<String>());
                        
                        view! {
                            <div style="display:flex;flex-direction:column;gap:12px;padding:16px;background:rgba(255,255,255,0.02);border:1px solid var(--border);border-radius:12px;">
                                <div style="display:flex;align-items:center;gap:8px;">
                                    <div style="width:10px;height:10px;border-radius:50%;background:#22c55e;"></div>
                                    <span style="font-weight:600;color:var(--text-1);">"Connected"</span>
                                </div>
                                
                                <div style="display:flex;flex-direction:column;gap:4px;">
                                    <label style="font-size:11px;color:var(--text-3);">"Tunnel URL"</label>
                                    <div style="font-size:12px;color:var(--text-2);word-break:break-all;">
                                        {tunnel_url}
                                    </div>
                                </div>
                                
                                <div style="display:flex;flex-direction:column;gap:4px;">
                                    <label style="font-size:11px;color:var(--text-3);">"API Key"</label>
                                    <div style="font-size:12px;color:var(--text-2);font-family:monospace;">
                                        {api_key_preview}
                                    </div>
                                </div>
                                
                                // Test result
                                <Show when=move || test_result.get().is_some()>
                                    <div style=move || format!(
                                        "padding:10px;border-radius:8px;font-size:13px;background:{};color:{};",
                                        if test_result.get() == Some(true) { "rgba(34,197,94,0.1)" } else { "rgba(239,68,68,0.1)" },
                                        if test_result.get() == Some(true) { "#22c55e" } else { "#ef4444" }
                                    )>
                                        {move || if test_result.get() == Some(true) { "✓ Connection OK" } else { "✗ Connection failed" }}
                                    </div>
                                </Show>
                                
                                // Error message
                                <Show when=move || error_msg.get().is_some()>
                                    <div style="padding:10px;background:rgba(239,68,68,0.1);border-radius:8px;color:#ef4444;font-size:13px;">
                                        {move || error_msg.get().unwrap_or_default()}
                                    </div>
                                </Show>
                                
                                <div style="display:flex;gap:8px;margin-top:8px;">
                                    <button
                                        style="flex:1;padding:12px;background:transparent;border:1px solid var(--border);border-radius:8px;color:var(--text-2);font-size:14px;cursor:pointer;"
                                        prop:disabled=move || is_testing.get()
                                        on:click=test_connection
                                    >
                                        {move || if is_testing.get() { "Testing..." } else { "Test Connection" }}
                                    </button>
                                    <button
                                        style="flex:1;padding:12px;background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);border-radius:8px;color:#ef4444;font-size:14px;cursor:pointer;"
                                        on:click=disconnect
                                    >
                                        "Disconnect"
                                    </button>
                                </div>
                            </div>
                        }.into_any()
                    } else {
                        view! {
                            <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:40px;gap:12px;">
                                <div style="font-size:48px;opacity:0.5;">"📡"</div>
                                <p style="color:var(--text-3);font-size:14px;text-align:center;">
                                    "Not connected"
                                </p>
                                <button
                                    style="padding:12px 24px;background:var(--or-3);border:none;border-radius:8px;color:white;font-size:14px;cursor:pointer;"
                                    on:click=move |_| state.current_view.set(ViewType::Connect)
                                >
                                    "Connect"
                                </button>
                            </div>
                        }.into_any()
                    }
                }}
                
                // About section
                <div style="padding:16px;background:rgba(255,255,255,0.02);border:1px solid var(--border);border-radius:12px;">
                    <h3 style="font-size:14px;font-weight:600;color:var(--text-1);margin:0 0 8px 0;">
                        "About"
                    </h3>
                    <p style="font-size:12px;color:var(--text-3);line-height:1.6;margin:0;">
                        "FRUST Autopilot allows you to control your desktop AI from anywhere using Cloudflare Tunnels. Your connection is end-to-end encrypted."
                    </p>
                </div>
                
                // Version
                <div style="text-align:center;padding:20px;">
                    <p style="font-size:11px;color:var(--text-3);margin:0;">
                        "FRUST Autopilot v0.1.0"
                    </p>
                </div>
            </div>
        </div>
    }
}
