//! # FRUST Autopilot Mobile Client
//!
//! A Leptos CSR app for mobile browsers to control the desktop AI remotely.
//! Features:
//! - QR code scanning for easy setup
//! - Chat interface with streaming responses
//! - Connection management
//! - Local storage for credentials

mod api;
mod components;

use leptos::prelude::*;
use components::{ChatView, ConnectView, SettingsView};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConnectionConfig {
    pub tunnel_url: String,
    pub api_key: String,
}

#[derive(Clone)]
pub struct AppState {
    pub connection: RwSignal<Option<ConnectionConfig>>,
    pub is_connected: RwSignal<bool>,
    pub is_generating: RwSignal<bool>,
    pub current_view: RwSignal<ViewType>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ViewType {
    Connect,
    Chat,
    Settings,
}

impl Default for AppState {
    fn default() -> Self {
        // Try to load from local storage
        let connection = RwSignal::new(None::<ConnectionConfig>);
        
        // Load saved connection on startup
        if let Ok(Some(saved)) = gloo_storage::LocalStorage::get::<ConnectionConfig>("autopilot_connection") {
            connection.set(Some(saved));
        }
        
        Self {
            connection,
            is_connected: RwSignal::new(false),
            is_generating: RwSignal::new(false),
            current_view: RwSignal::new(ViewType::Connect),
        }
    }
}

#[component]
pub fn App() -> impl IntoView {
    provide_context(AppState::default());
    
    view! {
        <div style="display:flex;flex-direction:column;height:100vh;background:var(--bg-primary);">
            <MainView />
        </div>
    }
}

#[component]
fn MainView() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState not found");
    
    // Auto-navigate to chat if connected
    Effect::new(move |_| {
        if state.connection.get().is_some() {
            state.current_view.set(ViewType::Chat);
        }
    });
    
    view! {
        {move || {
            match state.current_view.get() {
                ViewType::Connect => view! { <ConnectView /> }.into_any(),
                ViewType::Chat => view! { <ChatView /> }.into_any(),
                ViewType::Settings => view! { <SettingsView /> }.into_any(),
            }
        }}
    }
}
