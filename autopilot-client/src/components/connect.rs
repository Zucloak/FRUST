//! # Connect View - Initial connection setup
//!
//! Handles QR code scanning and manual connection entry

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;
use web_sys::HtmlInputElement;

use crate::{api::parse_qr_url, AppState, ConnectionConfig, ViewType};

#[component]
pub fn ConnectView() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState not found");
    
    let manual_url = RwSignal::new(String::new());
    let manual_key = RwSignal::new(String::new());
    let error_msg = RwSignal::new(None::<String>);
    let is_connecting = RwSignal::new(false);
    
    // Check if we have URL params from QR scan redirect
    Effect::new(move |_| {
        let window = web_sys::window().unwrap();
        let url = window.location().href().unwrap_or_default();
        
        if let Some((tunnel_url, api_key)) = parse_qr_url(&url) {
            // Save connection
            let config = ConnectionConfig {
                tunnel_url,
                api_key,
            };
            if let Ok(_) = gloo_storage::LocalStorage::set("autopilot_connection", &config) {
                state.connection.set(Some(config));
                state.current_view.set(ViewType::Chat);
            }
        }
    });
    
    // Manual connect handler
    let connect_manual = move |_: leptos::ev::MouseEvent| {
        let url = manual_url.get();
        let key = manual_key.get();
        
        if url.is_empty() || key.is_empty() {
            error_msg.set(Some("Please enter both URL and API key".to_string()));
            return;
        }
        
        is_connecting.set(true);
        error_msg.set(None);
        
        let config = ConnectionConfig {
            tunnel_url: url,
            api_key: key,
        };
        
        spawn_local(async move {
            // Test connection
            let api = crate::api::AutopilotApi::new(
                config.tunnel_url.clone(),
                config.api_key.clone(),
            );
            
            match api.health_check().await {
                Ok(true) => {
                    // Save to local storage
                    let _ = gloo_storage::LocalStorage::set("autopilot_connection", &config);
                    state.connection.set(Some(config));
                    state.is_connected.set(true);
                    state.current_view.set(ViewType::Chat);
                }
                Ok(false) => {
                    error_msg.set(Some("Server returned error. Check your credentials.".to_string()));
                }
                Err(e) => {
                    error_msg.set(Some(format!("Connection failed: {}", e)));
                }
            }
            is_connecting.set(false);
        });
    };
    
    view! {
        <div style="display:flex;flex-direction:column;height:100%;padding:20px;gap:20px;align-items:center;justify-content:center;">
            // Logo/Title
            <div style="display:flex;flex-direction:column;align-items:center;gap:8px;margin-bottom:20px;">
                <div style="font-size:48px;">"🚀"</div>
                <h1 style="font-size:24px;font-weight:700;color:var(--text-1);margin:0;">
                    "FRUST Autopilot"
                </h1>
                <p style="font-size:14px;color:var(--text-3);margin:0;text-align:center;">
                    "Connect to your desktop AI"
                </p>
            </div>
            
            // Error message
            <Show when=move || error_msg.get().is_some()>
                <div style="width:100%;max-width:320px;padding:12px;background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);border-radius:8px;color:#ef4444;font-size:13px;">
                    {move || error_msg.get().unwrap_or_default()}
                </div>
            </Show>
            
            // Manual connection form
            <div style="display:flex;flex-direction:column;gap:16px;width:100%;max-width:320px;">
                <div style="display:flex;flex-direction:column;gap:6px;">
                    <label style="font-size:12px;color:var(--text-2);">"Tunnel URL"</label>
                    <input
                        type="url"
                        placeholder="https://your-tunnel.trycloudflare.com"
                        style="padding:12px;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;color:var(--text-1);font-size:14px;outline:none;width:100%;"
                        prop:value=move || manual_url.get()
                        on:input=move |e| {
                            let el: HtmlInputElement = event_target(&e);
                            manual_url.set(el.value());
                        }
                    />
                </div>
                
                <div style="display:flex;flex-direction:column;gap:6px;">
                    <label style="font-size:12px;color:var(--text-2);">"API Key"</label>
                    <input
                        type="password"
                        placeholder="frust_..."
                        style="padding:12px;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;color:var(--text-1);font-size:14px;outline:none;width:100%;"
                        prop:value=move || manual_key.get()
                        on:input=move |e| {
                            let el: HtmlInputElement = event_target(&e);
                            manual_key.set(el.value());
                        }
                    />
                </div>
                
                <button
                    style=move || format!(
                        "padding:14px;background:var(--or-3);border:none;border-radius:8px;color:white;font-size:15px;font-weight:600;cursor:pointer;opacity:{};",
                        if is_connecting.get() { "0.7" } else { "1.0" }
                    )
                    prop:disabled=move || is_connecting.get()
                    on:click=connect_manual
                >
                    {move || if is_connecting.get() { "Connecting..." } else { "Connect" }}
                </button>
            </div>
            
            // Instructions
            <div style="margin-top:20px;padding:16px;background:rgba(255,255,255,0.02);border-radius:8px;max-width:320px;">
                <h3 style="font-size:13px;font-weight:600;color:var(--text-2);margin:0 0 8px 0;">
                    "How to connect:"
                </h3>
                <ol style="font-size:12px;color:var(--text-3);margin:0;padding-left:20px;line-height:1.6;">
                    <li>"Open FRUST on your desktop"</li>
                    <li>"Go to Settings → Remote Access"</li>
                    <li>"Enable and scan the QR code"</li>
                    <li>"Or copy the URL and API key manually"</li>
                </ol>
            </div>
        </div>
    }
}
