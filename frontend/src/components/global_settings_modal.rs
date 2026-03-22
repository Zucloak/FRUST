//! Global Settings Modal - Centralized configuration UI
//!
//! This modal provides access to application-wide settings including
//! Remote Access configuration (Cloudflare Tunnel, API Key, Mobile App URL),
//! Local AI Permissions, CLI Management, and Model Settings.

use std::sync::Arc;
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::tauri_bridge::{self, AutopilotConfig, AutopilotStatus, CliTool, CliProcessStatus};

/// Context for sharing remote access settings across components.
/// Provides signals for configuration, status, and UI state.
#[derive(Clone, Copy)]
pub struct RemoteAccessContext {
    /// Whether remote access is currently enabled
    pub enabled: RwSignal<bool>,
    /// Current autopilot status (tunnel/server running state)
    pub status: RwSignal<Option<AutopilotStatus>>,
    /// Configuration (tunnel token, api key, port)
    pub config: RwSignal<AutopilotConfig>,
    /// Cloudflare Pages URL for mobile app
    pub pages_url: RwSignal<String>,
    /// QR code SVG image for mobile connection
    pub qr_image: RwSignal<Option<String>>,
    /// Loading state for async operations
    pub loading: RwSignal<bool>,
    /// Error message to display
    pub error: RwSignal<Option<String>>,
    /// Signal to control the settings modal visibility
    pub show_settings_modal: RwSignal<bool>,
}

impl RemoteAccessContext {
    pub fn new() -> Self {
        Self {
            enabled: RwSignal::new(false),
            status: RwSignal::new(None),
            config: RwSignal::new(AutopilotConfig {
                tunnel_token: String::new(),
                api_key: String::new(),
                port: 8080,
                enabled: false,
            }),
            pages_url: RwSignal::new(String::new()),
            qr_image: RwSignal::new(None),
            loading: RwSignal::new(false),
            error: RwSignal::new(None),
            show_settings_modal: RwSignal::new(false),
        }
    }

    pub fn is_config_valid(&self) -> bool {
        let config = self.config.get();
        !config.tunnel_token.is_empty()
    }

    pub fn fetch_state(&self) {
        let enabled_sig = self.enabled;
        let status_sig = self.status;
        let config_sig = self.config;
        let error_sig = self.error;

        spawn_local(async move {
            match tauri_bridge::autopilot_status().await {
                Ok(status) => {
                    enabled_sig.set(status.tunnel_running || status.server_running);
                    status_sig.set(Some(status));
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            match tauri_bridge::autopilot_get_config().await {
                Ok(config) => {
                    config_sig.set(config);
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
        });
    }

    pub fn enable(&self) {
        let enabled_sig = self.enabled;
        let status_sig = self.status;
        let loading_sig = self.loading;
        let error_sig = self.error;

        spawn_local(async move {
            loading_sig.set(true);
            match tauri_bridge::autopilot_enable().await {
                Ok(_) => {
                    enabled_sig.set(true);
                    // Fetch updated status
                    match tauri_bridge::autopilot_status().await {
                        Ok(status) => {
                            status_sig.set(Some(status));
                        }
                        Err(e) => {
                            error_sig.set(Some(e));
                        }
                    }
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            loading_sig.set(false);
        });
    }

    pub fn disable(&self) {
        let enabled_sig = self.enabled;
        let status_sig = self.status;
        let loading_sig = self.loading;
        let error_sig = self.error;

        spawn_local(async move {
            loading_sig.set(true);
            match tauri_bridge::autopilot_disable().await {
                Ok(_) => {
                    enabled_sig.set(false);
                    status_sig.set(None);
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            loading_sig.set(false);
        });
    }

    pub fn generate_api_key(&self) {
        let config_sig = self.config;
        spawn_local(async move {
            // Generate a random API key
            let key = format!("sk-{}", uuid::Uuid::new_v4().simple());
            config_sig.update(|c| c.api_key = key);
        });
    }
}

impl Default for RemoteAccessContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Context for CLI management
#[derive(Clone, Copy)]
pub struct CliManagerContext {
    /// Available CLI tools
    pub tools: RwSignal<Vec<CliTool>>,
    /// Status of all CLI tools
    pub statuses: RwSignal<Vec<CliProcessStatus>>,
    /// Global loading state
    pub loading: RwSignal<bool>,
    /// Currently installing tool ID
    pub installing: RwSignal<Option<String>>,
    /// Currently starting tool ID
    pub starting: RwSignal<Option<String>>,
    /// Error message
    pub error: RwSignal<Option<String>>,
    /// Currently selected CLI for details view
    pub selected_cli: RwSignal<Option<String>>,
}

impl CliManagerContext {
    pub fn new() -> Self {
        Self {
            tools: RwSignal::new(Vec::new()),
            statuses: RwSignal::new(Vec::new()),
            loading: RwSignal::new(false),
            installing: RwSignal::new(None),
            starting: RwSignal::new(None),
            error: RwSignal::new(None),
            selected_cli: RwSignal::new(None),
        }
    }

    /// Fetch all CLI tools from backend and check installed status
    pub fn fetch_tools(&self) {
        let tools_sig = self.tools;
        let loading_sig = self.loading;
        let error_sig = self.error;

        spawn_local(async move {
            loading_sig.set(true);
            
            // Fetch tools
            match tauri_bridge::cli_get_tools().await {
                Ok(mut tools) => {
                    // Check installed status for all tools
                    if let Ok(installed_status) = tauri_bridge::cli_check_all_installed().await {
                        // Update installed status for each tool
                        for (id, installed) in installed_status {
                            if let Some(tool) = tools.iter_mut().find(|t| t.id == id) {
                                tool.installed = installed;
                            }
                        }
                    }
                    tools_sig.set(tools);
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            loading_sig.set(false);
        });
    }

    /// Fetch status of all CLI tools
    pub fn fetch_statuses(&self) {
        let statuses_sig = self.statuses;

        spawn_local(async move {
            if let Ok(statuses) = tauri_bridge::cli_get_all_status().await {
                statuses_sig.set(statuses);
            }
        });
    }

    /// Start a CLI tool
    pub fn start_cli(&self, id: String) {
        let statuses_sig = self.statuses;
        let error_sig = self.error;
        let starting_sig = self.starting;
        let id_owned = id.clone();

        spawn_local(async move {
            starting_sig.set(Some(id_owned.clone()));
            match tauri_bridge::cli_start(&id_owned, None).await {
                Ok(status) => {
                    // Update the status in the list
                    statuses_sig.update(|statuses| {
                        if let Some(existing) = statuses.iter_mut().find(|s| s.cli_id == id_owned) {
                            *existing = status;
                        } else {
                            statuses.push(status);
                        }
                    });
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            starting_sig.set(None);
        });
    }

    /// Stop a CLI tool
    pub fn stop_cli(&self, id: String) {
        let statuses_sig = self.statuses;
        let error_sig = self.error;
        let loading_sig = self.loading;
        let id_owned = id;

        spawn_local(async move {
            loading_sig.set(true);
            match tauri_bridge::cli_stop(&id_owned).await {
                Ok(status) => {
                    statuses_sig.update(|statuses| {
                        if let Some(existing) = statuses.iter_mut().find(|s| s.cli_id == id_owned) {
                            *existing = status;
                        }
                    });
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            loading_sig.set(false);
        });
    }

    /// Install a CLI tool
    pub fn install_cli(&self, id: String) {
        let tools_sig = self.tools;
        let error_sig = self.error;
        let installing_sig = self.installing;
        let id_owned = id.clone();

        spawn_local(async move {
            installing_sig.set(Some(id_owned.clone()));
            match tauri_bridge::cli_install(&id_owned).await {
                Ok(_msg) => {
                    // Update the installed status
                    tools_sig.update(|tools| {
                        if let Some(tool) = tools.iter_mut().find(|t| t.id == id_owned) {
                            tool.installed = true;
                        }
                    });
                }
                Err(e) => {
                    error_sig.set(Some(e));
                }
            }
            installing_sig.set(None);
        });
    }

    /// Check if a CLI is running
    pub fn is_running(&self, id: &str) -> bool {
        self.statuses.get().iter().find(|s| s.cli_id == id).map(|s| s.running).unwrap_or(false)
    }
}

impl Default for CliManagerContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Local AI Permissions settings
#[derive(Clone, Copy)]
pub struct LocalAiPermissionsContext {
    pub allow_file_access: RwSignal<bool>,
    pub allow_network_access: RwSignal<bool>,
    pub allow_code_execution: RwSignal<bool>,
    pub allow_web_search: RwSignal<bool>,
    pub auto_save: RwSignal<bool>,
    pub max_tokens: RwSignal<u32>,
}

impl LocalAiPermissionsContext {
    pub fn new() -> Self {
        Self {
            allow_file_access: RwSignal::new(true),
            allow_network_access: RwSignal::new(true),
            allow_code_execution: RwSignal::new(false),
            allow_web_search: RwSignal::new(true),
            auto_save: RwSignal::new(false),
            max_tokens: RwSignal::new(4096),
        }
    }
}

impl Default for LocalAiPermissionsContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Model Settings context
#[derive(Clone, Copy)]
pub struct ModelSettingsContext {
    /// Commands the AI can auto-execute
    pub auto_execute_commands: RwSignal<Vec<String>>,
    /// Commands the AI cannot auto-execute
    pub blocked_commands: RwSignal<Vec<String>>,
    /// Execution timer in hours (0 = unlimited)
    pub execution_timer_hours: RwSignal<u32>,
    /// Auto-execute code option
    pub auto_execute_code: RwSignal<bool>,
    /// New auto-execute command input
    pub new_command: RwSignal<String>,
    /// New blocked command input
    pub new_blocked_command: RwSignal<String>,
}

impl ModelSettingsContext {
    pub fn new() -> Self {
        Self {
            auto_execute_commands: RwSignal::new(vec![
                "npm install".to_string(),
                "npm run build".to_string(),
                "cargo build".to_string(),
                "cargo test".to_string(),
            ]),
            blocked_commands: RwSignal::new(vec![
                "rm -rf /".to_string(),
                "sudo rm".to_string(),
                "format c:".to_string(),
                "del /f /s".to_string(),
                "shutdown".to_string(),
            ]),
            execution_timer_hours: RwSignal::new(0), // 0 = unlimited
            auto_execute_code: RwSignal::new(false),
            new_command: RwSignal::new(String::new()),
            new_blocked_command: RwSignal::new(String::new()),
        }
    }
}

impl Default for ModelSettingsContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Context for Daemon settings
#[derive(Clone, Copy)]
pub struct DaemonContext {
    /// Whether daemon mode is enabled
    pub enabled: RwSignal<bool>,
    /// Whether to start on boot
    pub auto_start: RwSignal<bool>,
    /// CPU usage percentage
    pub cpu_usage: RwSignal<f32>,
    /// RAM usage percentage
    pub ram_usage: RwSignal<f32>,
    /// GPU temperature
    pub gpu_temp: RwSignal<Option<f32>>,
    /// VRAM usage percentage
    pub vram_usage: RwSignal<Option<f32>>,
    /// Memory pressure level
    pub memory_pressure: RwSignal<String>,
    /// Loading state
    pub loading: RwSignal<bool>,
    /// Error message
    pub error: RwSignal<Option<String>>,
}

impl DaemonContext {
    pub fn new() -> Self {
        Self {
            enabled: RwSignal::new(false),
            auto_start: RwSignal::new(false),
            cpu_usage: RwSignal::new(0.0),
            ram_usage: RwSignal::new(0.0),
            gpu_temp: RwSignal::new(None),
            vram_usage: RwSignal::new(None),
            memory_pressure: RwSignal::new("Unknown".to_string()),
            loading: RwSignal::new(false),
            error: RwSignal::new(None),
        }
    }

    pub fn fetch_status(&self) {
        // In a real implementation, this would call the backend
        // For now, we'll simulate telemetry data
        self.cpu_usage.set(45.0);
        self.ram_usage.set(62.5);
        self.gpu_temp.set(Some(72.0));
        self.vram_usage.set(Some(58.0));
        self.memory_pressure.set("Normal".to_string());
    }

    pub fn toggle(&self) {
        let enabled = self.enabled;
        let loading = self.loading;
        let error = self.error;
        
        spawn_local(async move {
            loading.set(true);
            // Simulate async toggle
            enabled.update(|e| *e = !*e);
            loading.set(false);
        });
    }
}

impl Default for DaemonContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Mastery topic for the UI
#[derive(Clone, PartialEq)]
pub struct MasteryTopicUi {
    pub id: String,
    pub name: String,
    pub description: String,
    pub active: bool,
    pub progress_percent: f32,
    pub chunks_count: usize,
}

/// Context for Mastery settings
#[derive(Clone, Copy)]
pub struct MasteryContext {
    /// Available mastery topics
    pub topics: RwSignal<Vec<MasteryTopicUi>>,
    /// Currently training topic
    pub training_topic: RwSignal<Option<String>>,
    /// Loading state
    pub loading: RwSignal<bool>,
    /// Error message
    pub error: RwSignal<Option<String>>,
}

impl MasteryContext {
    pub fn new() -> Self {
        Self {
            topics: RwSignal::new(vec![
                MasteryTopicUi {
                    id: "rust".to_string(),
                    name: "Rust Programming".to_string(),
                    description: "Master Rust language features, patterns, and best practices".to_string(),
                    active: true,
                    progress_percent: 35.0,
                    chunks_count: 142,
                },
                MasteryTopicUi {
                    id: "python".to_string(),
                    name: "Python".to_string(),
                    description: "Python programming and data science libraries".to_string(),
                    active: false,
                    progress_percent: 12.0,
                    chunks_count: 45,
                },
                MasteryTopicUi {
                    id: "cuda".to_string(),
                    name: "CUDA Programming".to_string(),
                    description: "GPU programming with CUDA for high-performance computing".to_string(),
                    active: false,
                    progress_percent: 5.0,
                    chunks_count: 18,
                },
                MasteryTopicUi {
                    id: "machine-learning".to_string(),
                    name: "Machine Learning".to_string(),
                    description: "ML fundamentals, neural networks, and deep learning".to_string(),
                    active: true,
                    progress_percent: 28.0,
                    chunks_count: 89,
                },
                MasteryTopicUi {
                    id: "web-dev".to_string(),
                    name: "Web Development".to_string(),
                    description: "Frontend and backend web technologies".to_string(),
                    active: false,
                    progress_percent: 0.0,
                    chunks_count: 0,
                },
            ]),
            training_topic: RwSignal::new(None),
            loading: RwSignal::new(false),
            error: RwSignal::new(None),
        }
    }

    pub fn toggle_topic(&self, topic_id: &str) {
        self.topics.update(|topics| {
            if let Some(topic) = topics.iter_mut().find(|t| t.id == topic_id) {
                topic.active = !topic.active;
            }
        });
    }

    pub fn start_training(&self, topic_id: &str) {
        let topic_id = topic_id.to_string();
        let training_topic = self.training_topic;
        let loading = self.loading;
        
        spawn_local(async move {
            loading.set(true);
            training_topic.set(Some(topic_id));
            // Simulate training
            loading.set(false);
        });
    }

    pub fn stop_training(&self) {
        self.training_topic.set(None);
    }
}

impl Default for MasteryContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Settings tab identifier
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    Config,
    Cli,
    Model,
    Remote,
    Daemon,
    Mastery,
}

impl SettingsTab {
    pub fn label(&self) -> &'static str {
        match self {
            SettingsTab::Config => "Config",
            SettingsTab::Cli => "CLI",
            SettingsTab::Model => "Model",
            SettingsTab::Remote => "Remote",
            SettingsTab::Daemon => "Daemon",
            SettingsTab::Mastery => "Mastery",
        }
    }

    pub fn icon(&self) -> &'static str {
        match self {
            SettingsTab::Config => "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1Z",
            SettingsTab::Cli => "M4 17l6-6-6-6M12 19h8",
            SettingsTab::Model => "M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1v1a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-1H2a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2M7.5 13A2.5 2.5 0 0 0 5 15.5A2.5 2.5 0 0 0 7.5 18a2.5 2.5 0 0 0 2.5-2.5A2.5 2.5 0 0 0 7.5 13m9 0a2.5 2.5 0 0 0-2.5 2.5a2.5 2.5 0 0 0 2.5 2.5a2.5 2.5 0 0 0 2.5-2.5a2.5 2.5 0 0 0-2.5-2.5Z",
            SettingsTab::Remote => "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",
            SettingsTab::Daemon => "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z",
            SettingsTab::Mastery => "M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z",
        }
    }
}

/// Global Settings Modal component
#[component]
pub fn GlobalSettingsModal(
    context: RemoteAccessContext,
) -> impl IntoView {
    let show_modal = context.show_settings_modal;
    let cli_context = CliManagerContext::new();
    let permissions_context = LocalAiPermissionsContext::new();
    let model_settings_context = ModelSettingsContext::new();
    let daemon_context = DaemonContext::new();
    let mastery_context = MasteryContext::new();
    let active_tab = RwSignal::new(SettingsTab::Config);

    // Fetch CLI tools when modal opens
    let cli_context_clone = cli_context;
    let daemon_context_clone = daemon_context;
    Effect::new(move || {
        if show_modal.get() {
            cli_context_clone.fetch_tools();
            cli_context_clone.fetch_statuses();
            daemon_context_clone.fetch_status();
        }
    });

    // Close modal handler
    let close_modal = move |_: leptos::ev::MouseEvent| {
        show_modal.set(false);
    };

    // Save and close handler
    let save_and_close = move |_: leptos::ev::MouseEvent| {
        show_modal.set(false);
    };

    view! {
        <Show when=move || show_modal.get()>
            <div
                style="position:fixed;inset:0;z-index:1000;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,0.7);backdrop-filter:blur(4px);"
                on:click=close_modal
            >
                <div
                    style="width:100%;max-width:800px;max-height:85vh;display:flex;flex-direction:column;background:#0c0e15;border:1px solid rgba(255,255,255,0.1);border-radius:12px;box-shadow:0 25px 50px rgba(0,0,0,0.5);"
                    on:click=move |e: leptos::ev::MouseEvent| e.stop_propagation()
                >
                    // Modal Header
                    <div style="display:flex;justify-content:space-between;align-items:center;padding:16px 20px;border-bottom:1px solid rgba(255,255,255,0.07);">
                        <div style="display:flex;align-items:center;gap:10px;">
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--text-1);">
                                <circle cx="12" cy="12" r="3"/>
                                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/>
                            </svg>
                            <span style="font-size:16px;font-weight:600;color:var(--text-1);">"Settings"</span>
                        </div>
                        <button
                            style="display:flex;align-items:center;justify-content:center;width:28px;height:28px;background:transparent;border:none;border-radius:6px;cursor:pointer;color:var(--text-3);transition:background 0.2s;"
                            on:click=close_modal
                        >
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <line x1="18" y1="6" x2="6" y2="18"/>
                                <line x1="6" y1="6" x2="18" y2="18"/>
                            </svg>
                        </button>
                    </div>

                    // Tab Navigation
                    <div style="display:flex;gap:4px;padding:12px 20px;border-bottom:1px solid rgba(255,255,255,0.07);background:rgba(0,0,0,0.2);flex-wrap:wrap;">
                        {move || {
                            let tabs = [SettingsTab::Config, SettingsTab::Cli, SettingsTab::Model, SettingsTab::Daemon, SettingsTab::Mastery, SettingsTab::Remote];
                            tabs.iter().map(|tab| {
                                let tab_val = *tab;
                                let is_active = active_tab.get() == tab_val;
                                view! {
                                    <button
                                        style=move || format!(
                                            "display:flex;align-items:center;gap:6px;padding:8px 14px;font-size:12px;font-weight:500;border-radius:6px;cursor:pointer;border:none;transition:all 0.2s;background:{};color:{};",
                                            if is_active { "rgba(139,92,246,0.2)" } else { "transparent" },
                                            if is_active { "#a78bfa" } else { "var(--text-3)" }
                                        )
                                        on:click=move |_| active_tab.set(tab_val)
                                    >
                                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                            <path d={tab_val.icon()}/>
                                        </svg>
                                        {tab_val.label()}
                                    </button>
                                }
                            }).collect::<Vec<_>>()
                        }}
                    </div>

                    // Tab Content
                    <div style="flex:1;overflow-y:auto;padding:20px;">
                        // Local AI Permissions Tab
                        <Show when=move || active_tab.get() == SettingsTab::Config>
                            <div style="display:flex;flex-direction:column;gap:16px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "Configure what your local AI assistant is allowed to do. These settings control the capabilities and restrictions of the AI."
                                </div>

                                // Permission toggles
                                <div style="display:flex;flex-direction:column;gap:8px;">
                                    // File System Access
                                    <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);">"File System Access"</div>
                                                <div style="font-size:10px;color:var(--text-3);">"Allow AI to read and write files"</div>
                                            </div>
                                        </div>
                                        <input
                                            type="checkbox"
                                            prop:checked=move || permissions_context.allow_file_access.get()
                                            on:change=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                permissions_context.allow_file_access.set(el.checked());
                                            }
                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                        />
                                    </label>

                                    // Network Access
                                    <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <circle cx="12" cy="12" r="10"/>
                                                <line x1="2" y1="12" x2="22" y2="12"/>
                                                <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);">"Network Access"</div>
                                                <div style="font-size:10px;color:var(--text-3);">"Allow AI to make network requests"</div>
                                            </div>
                                        </div>
                                        <input
                                            type="checkbox"
                                            prop:checked=move || permissions_context.allow_network_access.get()
                                            on:change=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                permissions_context.allow_network_access.set(el.checked());
                                            }
                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                        />
                                    </label>

                                    // Code Execution
                                    <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <polyline points="16 18 22 12 16 6"/>
                                                <polyline points="8 6 2 12 8 18"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);">"Code Execution"</div>
                                                <div style="font-size:10px;color:var(--text-3);">"Allow AI to execute code snippets"</div>
                                            </div>
                                        </div>
                                        <input
                                            type="checkbox"
                                            prop:checked=move || permissions_context.allow_code_execution.get()
                                            on:change=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                permissions_context.allow_code_execution.set(el.checked());
                                            }
                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                        />
                                    </label>

                                    // Web Search
                                    <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <circle cx="11" cy="11" r="8"/>
                                                <line x1="21" y1="21" x2="16.65" y2="16.65"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);">"Web Search"</div>
                                                <div style="font-size:10px;color:var(--text-3);">"Allow AI to search the web"</div>
                                            </div>
                                        </div>
                                        <input
                                            type="checkbox"
                                            prop:checked=move || permissions_context.allow_web_search.get()
                                            on:change=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                permissions_context.allow_web_search.set(el.checked());
                                            }
                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                        />
                                    </label>

                                    // Auto Save
                                    <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/>
                                                <polyline points="17 21 17 13 7 13 7 21"/>
                                                <polyline points="7 3 7 8 15 8"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);">"Auto Save"</div>
                                                <div style="font-size:10px;color:var(--text-3);">"Automatically save changes"</div>
                                            </div>
                                        </div>
                                        <input
                                            type="checkbox"
                                            prop:checked=move || permissions_context.auto_save.get()
                                            on:change=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                permissions_context.auto_save.set(el.checked());
                                            }
                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                        />
                                    </label>
                                </div>

                                // Max Tokens
                                <div style="display:flex;flex-direction:column;gap:8px;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                            <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);">"Max Tokens"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Maximum tokens per response"</div>
                                        </div>
                                    </div>
                                    <input
                                        type="range"
                                        min="512"
                                        max="32768"
                                        step="512"
                                        prop:value=move || permissions_context.max_tokens.get()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            if let Ok(val) = el.value().parse::<u32>() {
                                                permissions_context.max_tokens.set(val);
                                            }
                                        }
                                        style="width:100%;accent-color:var(--or-3);"
                                    />
                                    <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--text-3);">
                                        <span>"512"</span>
                                        <span style="color:var(--text-1);font-weight:500;">{move || permissions_context.max_tokens.get()}</span>
                                        <span>"32768"</span>
                                    </div>
                                </div>
                            </div>
                        </Show>

                        // CLI Management Tab
                        <Show when=move || active_tab.get() == SettingsTab::Cli>
                            <div style="display:flex;flex-direction:column;gap:16px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "One-click launch and manage AI CLI tools. Start, stop, and install various AI coding assistants without opening a terminal."
                                </div>

                                // CLI Library
                                <div style="display:flex;flex-direction:column;gap:8px;max-height:400px;overflow-y:auto;padding-right:4px;">
                                    <For
                                        each=move || cli_context.tools.get()
                                        key=|tool| tool.id.clone()
                                        children=move |tool: CliTool| {
                                            let tool_name = tool.name.clone();
                                            let tool_desc = tool.description.clone();
                                            let is_installed = tool.installed;
                                            let cli_ctx = cli_context;
                                            
                                            // Use Arc for cheap cloning - clone BEFORE the closures
                                            // Each Show closure needs its own clone
                                            let tool_id = Arc::new(tool.id);
                                            // For status badges in header
                                            let tool_id_running = Arc::clone(&tool_id);
                                            let tool_id_not_installed = Arc::clone(&tool_id);
                                            let tool_id_installing_badge = Arc::clone(&tool_id);
                                            let tool_id_starting_badge = Arc::clone(&tool_id);
                                            // For buttons area
                                            let tool_id_install_btn = Arc::clone(&tool_id);
                                            let tool_id_installing_spinner = Arc::clone(&tool_id);
                                            let tool_id_start_btn = Arc::clone(&tool_id);
                                            let tool_id_starting_spinner = Arc::clone(&tool_id);
                                            let tool_id_stop_btn = Arc::clone(&tool_id);
                                            // For click handlers
                                            let tool_id_click_install = Arc::clone(&tool_id);
                                            let tool_id_click_start = Arc::clone(&tool_id);
                                            let tool_id_click_stop = Arc::clone(&tool_id);

                                            view! {
                                                <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                                    <div style="display:flex;flex-direction:column;gap:4px;flex:1;min-width:0;">
                                                        <div style="display:flex;align-items:center;gap:8px;">
                                                            <span style="font-size:13px;font-weight:500;color:var(--text-1);">{tool_name}</span>
                                                            <Show when=move || cli_ctx.is_running(&tool_id_running)>
                                                                <span style="font-size:9px;padding:2px 8px;background:rgba(16,185,129,0.2);color:#10b981;border-radius:4px;font-weight:500;">"Running"</span>
                                                            </Show>
                                                            <Show when=move || !is_installed && !cli_ctx.is_running(&tool_id_not_installed)>
                                                                <span style="font-size:9px;padding:2px 8px;background:rgba(239,68,68,0.2);color:#ef4444;border-radius:4px;font-weight:500;">"Not Installed"</span>
                                                            </Show>
                                                            // Installing indicator
                                                            <Show when=move || cli_ctx.installing.get().as_ref().map(|i| i == &(*tool_id_installing_badge)).unwrap_or(false)>
                                                                <span style="font-size:9px;padding:2px 8px;background:rgba(139,92,246,0.2);color:#a78bfa;border-radius:4px;font-weight:500;">"Installing..."</span>
                                                            </Show>
                                                            // Starting indicator
                                                            <Show when=move || cli_ctx.starting.get().as_ref().map(|i| i == &(*tool_id_starting_badge)).unwrap_or(false)>
                                                                <span style="font-size:9px;padding:2px 8px;background:rgba(16,185,129,0.2);color:#34d399;border-radius:4px;font-weight:500;">"Starting..."</span>
                                                            </Show>
                                                        </div>
                                                        <span style="font-size:11px;color:var(--text-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{tool_desc}</span>
                                                    </div>
                                                    <div style="display:flex;gap:8px;margin-left:16px;">
                                                        // Install button - show when not installed and not currently installing
                                                        <Show when=move || !is_installed && !cli_ctx.installing.get().as_ref().map(|i| i == &(*tool_id_install_btn)).unwrap_or(false)>
                                                            <button
                                                                style="font-size:11px;padding:8px 14px;background:rgba(139,92,246,0.2);border:1px solid rgba(139,92,246,0.3);border-radius:6px;color:#a78bfa;cursor:pointer;white-space:nowrap;font-weight:500;"
                                                                on:click={
                                                                    let id = Arc::clone(&tool_id_click_install);
                                                                    move |_| { cli_ctx.install_cli((*id).clone()); }
                                                                }
                                                            >
                                                                "Install"
                                                            </button>
                                                        </Show>
                                                        // Installing spinner - show when installing this tool
                                                        <Show when=move || cli_ctx.installing.get().as_ref().map(|i| i == &(*tool_id_installing_spinner)).unwrap_or(false)>
                                                            <div style="display:flex;align-items:center;gap:6px;padding:8px 14px;background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.2);border-radius:6px;">
                                                                <svg style="animation:spin 1s linear infinite;width:14px;height:14px;color:#a78bfa;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                                                    <circle cx="12" cy="12" r="10" stroke-opacity="0.25"/>
                                                                    <path d="M12 2a10 10 0 0 1 10 10" stroke-opacity="1"/>
                                                                </svg>
                                                                <span style="font-size:11px;color:#a78bfa;font-weight:500;">"Installing..."</span>
                                                            </div>
                                                        </Show>
                                                        // Start button - show when installed, not running, and not currently starting
                                                        <Show when=move || is_installed && !cli_ctx.is_running(&tool_id_start_btn) && !cli_ctx.starting.get().as_ref().map(|i| i == &(*tool_id_start_btn)).unwrap_or(false)>
                                                            <button
                                                                style="font-size:11px;padding:8px 14px;background:rgba(16,185,129,0.2);border:1px solid rgba(16,185,129,0.3);border-radius:6px;color:#34d399;cursor:pointer;white-space:nowrap;font-weight:500;"
                                                                on:click={
                                                                    let id = Arc::clone(&tool_id_click_start);
                                                                    move |_| { cli_ctx.start_cli((*id).clone()); }
                                                                }
                                                            >
                                                                "Start"
                                                            </button>
                                                        </Show>
                                                        // Starting spinner - show when starting this tool
                                                        <Show when=move || cli_ctx.starting.get().as_ref().map(|i| i == &(*tool_id_starting_spinner)).unwrap_or(false)>
                                                            <div style="display:flex;align-items:center;gap:6px;padding:8px 14px;background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.2);border-radius:6px;">
                                                                <svg style="animation:spin 1s linear infinite;width:14px;height:14px;color:#34d399;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                                                    <circle cx="12" cy="12" r="10" stroke-opacity="0.25"/>
                                                                    <path d="M12 2a10 10 0 0 1 10 10" stroke-opacity="1"/>
                                                                </svg>
                                                                <span style="font-size:11px;color:#34d399;font-weight:500;">"Starting..."</span>
                                                            </div>
                                                        </Show>
                                                        // Stop button - show when running
                                                        <Show when=move || cli_ctx.is_running(&tool_id_stop_btn)>
                                                            <button
                                                                style="font-size:11px;padding:8px 14px;background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.3);border-radius:6px;color:#f87171;cursor:pointer;white-space:nowrap;font-weight:500;"
                                                                on:click={
                                                                    let id = Arc::clone(&tool_id_click_stop);
                                                                    move |_| { cli_ctx.stop_cli((*id).clone()); }
                                                                }
                                                            >
                                                                "Stop"
                                                            </button>
                                                        </Show>
                                                    </div>
                                                </div>
                                            }
                                        }
                                    />
                                </div>

                                // CLI Error display
                                <Show when=move || cli_context.error.get().is_some()>
                                    <div style="font-size:11px;color:#ef4444;background:rgba(239,68,68,0.1);padding:10px 14px;border-radius:8px;">
                                        {move || cli_context.error.get().unwrap_or_default()}
                                    </div>
                                </Show>
                            </div>
                        </Show>

                        // Model Settings Tab
                        <Show when=move || active_tab.get() == SettingsTab::Model>
                            <div style="display:flex;flex-direction:column;gap:20px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "Configure model behavior, execution limits, and auto-execute settings for AI operations."
                                </div>

                                // Execution Timer
                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                            <circle cx="12" cy="12" r="10"/>
                                            <polyline points="12 6 12 12 16 14"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Execution Timer"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Maximum hours for long-running tasks (0 = unlimited)"</div>
                                        </div>
                                    </div>
                                    <div style="display:flex;align-items:center;gap:12px;">
                                        <input
                                            type="range"
                                            min="0"
                                            max="24"
                                            step="1"
                                            prop:value=move || model_settings_context.execution_timer_hours.get()
                                            on:input=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                if let Ok(val) = el.value().parse::<u32>() {
                                                    model_settings_context.execution_timer_hours.set(val);
                                                }
                                            }
                                            style="flex:1;accent-color:var(--or-3);"
                                        />
                                        <div style="min-width:60px;text-align:center;font-size:12px;color:var(--text-1);font-weight:500;">
                                            {move || {
                                                let hours = model_settings_context.execution_timer_hours.get();
                                                if hours == 0 { "Unlimited".to_string() } else { format!("{}h", hours) }
                                            }}
                                        </div>
                                    </div>
                                </div>

                                // Auto Execute Code
                                <label style="display:flex;align-items:center;justify-content:space-between;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                            <polyline points="16 18 22 12 16 6"/>
                                            <polyline points="8 6 2 12 8 18"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Auto-Execute Code"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Allow AI to automatically execute generated code"</div>
                                        </div>
                                    </div>
                                    <input
                                        type="checkbox"
                                        prop:checked=move || model_settings_context.auto_execute_code.get()
                                        on:change=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            model_settings_context.auto_execute_code.set(el.checked());
                                        }
                                        style="width:18px;height:18px;accent-color:var(--or-3);"
                                    />
                                </label>

                                // Auto-Execute Commands
                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:#10b981;">
                                            <polyline points="9 11 12 14 22 4"/>
                                            <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Auto-Execute Commands"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Commands the AI can run without asking"</div>
                                        </div>
                                    </div>
                                    <div style="display:flex;gap:8px;">
                                        <input
                                            type="text"
                                            placeholder="Add command (e.g., npm run dev)"
                                            style="flex:1;font-size:11px;padding:8px 10px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;"
                                            prop:value=move || model_settings_context.new_command.get()
                                            on:input=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                model_settings_context.new_command.set(el.value());
                                            }
                                        />
                                        <button
                                            style="font-size:11px;padding:8px 12px;background:rgba(16,185,129,0.2);border:1px solid rgba(16,185,129,0.3);border-radius:6px;color:#34d399;cursor:pointer;font-weight:500;"
                                            on:click=move |_| {
                                                let cmd = model_settings_context.new_command.get();
                                                if !cmd.is_empty() {
                                                    model_settings_context.auto_execute_commands.update(|cmds| {
                                                        if !cmds.contains(&cmd) {
                                                            cmds.push(cmd);
                                                        }
                                                    });
                                                    model_settings_context.new_command.set(String::new());
                                                }
                                            }
                                        >
                                            "Add"
                                        </button>
                                    </div>
                                    <div style="display:flex;flex-wrap:wrap;gap:6px;">
                                        <For
                                            each=move || model_settings_context.auto_execute_commands.get()
                                            key=|cmd| cmd.clone()
                                            children=move |cmd: String| {
                                                let cmd_for_remove = cmd.clone();
                                                view! {
                                                    <div style="display:flex;align-items:center;gap:4px;padding:4px 8px;background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.2);border-radius:4px;">
                                                        <span style="font-size:10px;color:#34d399;font-family:monospace;">{cmd}</span>
                                                        <button
                                                            style="display:flex;align-items:center;justify-content:center;width:14px;height:14px;background:transparent;border:none;color:#ef4444;cursor:pointer;font-size:12px;"
                                                            on:click=move |_| {
                                                                let cmd = cmd_for_remove.clone();
                                                                model_settings_context.auto_execute_commands.update(|cmds| {
                                                                    cmds.retain(|c| c != &cmd);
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
                                </div>

                                // Blocked Commands
                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:#ef4444;">
                                            <circle cx="12" cy="12" r="10"/>
                                            <line x1="4.93" y1="4.93" x2="19.07" y2="19.07"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Blocked Commands"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Commands the AI cannot execute automatically"</div>
                                        </div>
                                    </div>
                                    <div style="display:flex;gap:8px;">
                                        <input
                                            type="text"
                                            placeholder="Add blocked command (e.g., rm -rf)"
                                            style="flex:1;font-size:11px;padding:8px 10px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;"
                                            prop:value=move || model_settings_context.new_blocked_command.get()
                                            on:input=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                model_settings_context.new_blocked_command.set(el.value());
                                            }
                                        />
                                        <button
                                            style="font-size:11px;padding:8px 12px;background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.3);border-radius:6px;color:#f87171;cursor:pointer;font-weight:500;"
                                            on:click=move |_| {
                                                let cmd = model_settings_context.new_blocked_command.get();
                                                if !cmd.is_empty() {
                                                    model_settings_context.blocked_commands.update(|cmds| {
                                                        if !cmds.contains(&cmd) {
                                                            cmds.push(cmd);
                                                        }
                                                    });
                                                    model_settings_context.new_blocked_command.set(String::new());
                                                }
                                            }
                                        >
                                            "Add"
                                        </button>
                                    </div>
                                    <div style="display:flex;flex-wrap:wrap;gap:6px;">
                                        <For
                                            each=move || model_settings_context.blocked_commands.get()
                                            key=|cmd| cmd.clone()
                                            children=move |cmd: String| {
                                                let cmd_for_remove = cmd.clone();
                                                view! {
                                                    <div style="display:flex;align-items:center;gap:4px;padding:4px 8px;background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.2);border-radius:4px;">
                                                        <span style="font-size:10px;color:#f87171;font-family:monospace;">{cmd}</span>
                                                        <button
                                                            style="display:flex;align-items:center;justify-content:center;width:14px;height:14px;background:transparent;border:none;color:var(--text-3);cursor:pointer;font-size:12px;"
                                                            on:click=move |_| {
                                                                let cmd = cmd_for_remove.clone();
                                                                model_settings_context.blocked_commands.update(|cmds| {
                                                                    cmds.retain(|c| c != &cmd);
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
                                </div>
                            </div>
                        </Show>

                        // Remote Access Tab
                        <Show when=move || active_tab.get() == SettingsTab::Remote>
                            <div style="display:flex;flex-direction:column;gap:16px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "Configure Cloudflare Tunnel for secure remote access to your desktop AI from mobile devices."
                                </div>

                                // Error display
                                <Show when=move || context.error.get().is_some()>
                                    <div style="font-size:11px;color:#ef4444;background:rgba(239,68,68,0.1);padding:10px 14px;border-radius:8px;">
                                        {move || context.error.get().unwrap_or_default()}
                                    </div>
                                </Show>

                                // Tunnel Token
                                <div style="display:flex;flex-direction:column;gap:8px;">
                                    <label style="font-size:11px;color:var(--text-2);font-weight:500;">"Cloudflare Tunnel Token"</label>
                                    <input
                                        type="password"
                                        placeholder="Enter your tunnel token"
                                        style="font-size:12px;padding:10px 12px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;transition:border-color 0.2s;"
                                        prop:value=move || context.config.get().tunnel_token.clone()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            context.config.update(|c| c.tunnel_token = el.value());
                                        }
                                    />
                                    <span style="font-size:10px;color:var(--text-3);">
                                        "Get this from Cloudflare Zero Trust Dashboard → Networks → Tunnels"
                                    </span>
                                </div>

                                // API Key
                                <div style="display:flex;flex-direction:column;gap:8px;">
                                    <label style="font-size:11px;color:var(--text-2);font-weight:500;">"API Key (for mobile client)"</label>
                                    <div style="display:flex;gap:8px;">
                                        <input
                                            type="text"
                                            placeholder="Auto-generated or custom key"
                                            style="flex:1;font-size:12px;padding:10px 12px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;transition:border-color 0.2s;"
                                            prop:value=move || context.config.get().api_key.clone()
                                            on:input=move |e| {
                                                let el: web_sys::HtmlInputElement = event_target(&e);
                                                context.config.update(|c| c.api_key = el.value());
                                            }
                                        />
                                        <button
                                            class="btn btn-ghost"
                                            style="font-size:11px;padding:8px 12px;height:auto;border-color:var(--border);color:var(--text-2);white-space:nowrap;"
                                            on:click=move |_| context.generate_api_key()
                                        >
                                            "Generate"
                                        </button>
                                    </div>
                                    <span style="font-size:10px;color:var(--text-3);">
                                        "Use this key to authenticate your mobile app connection"
                                    </span>
                                </div>

                                // Cloudflare Pages URL
                                <div style="display:flex;flex-direction:column;gap:8px;">
                                    <label style="font-size:11px;color:var(--text-2);font-weight:500;">"Mobile App URL (Cloudflare Pages)"</label>
                                    <input
                                        type="text"
                                        placeholder="https://your-app.pages.dev"
                                        style="font-size:12px;padding:10px 12px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;transition:border-color 0.2s;"
                                        prop:value=move || context.pages_url.get()
                                        on:input=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            context.pages_url.set(el.value());
                                        }
                                    />
                                    <span style="font-size:10px;color:var(--text-3);">
                                        "Optional: Your hosted mobile app URL for QR code generation"
                                    </span>
                                </div>

                                // Enable/Disable Remote Access
                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;justify-content:space-between;">
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Remote Access Status"</div>
                                            <div style="font-size:10px;color:var(--text-3);">
                                                {move || if context.enabled.get() { "Remote access is enabled" } else { "Remote access is disabled" }}
                                            </div>
                                        </div>
                                        <Show when=move || context.enabled.get()>
                                            <span style="font-size:10px;padding:4px 10px;background:rgba(16,185,129,0.2);color:#10b981;border-radius:4px;font-weight:500;">"Active"</span>
                                        </Show>
                                    </div>
                                    <div style="display:flex;gap:8px;">
                                        <Show when=move || !context.enabled.get()>
                                            <button
                                                style="flex:1;font-size:11px;padding:10px;background:rgba(16,185,129,0.2);border:1px solid rgba(16,185,129,0.3);border-radius:6px;color:#34d399;cursor:pointer;font-weight:500;"
                                                on:click=move |_| context.enable()
                                            >
                                                "Enable Remote Access"
                                            </button>
                                        </Show>
                                        <Show when=move || context.enabled.get()>
                                            <button
                                                style="flex:1;font-size:11px;padding:10px;background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.3);border-radius:6px;color:#f87171;cursor:pointer;font-weight:500;"
                                                on:click=move |_| context.disable()
                                            >
                                                "Disable Remote Access"
                                            </button>
                                        </Show>
                                    </div>
                                </div>
                            </div>
                        </Show>

                        // Daemon Tab
                        <Show when=move || active_tab.get() == SettingsTab::Daemon>
                            <div style="display:flex;flex-direction:column;gap:16px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "Daemon mode runs FRUST as a background service, enabling system monitoring, self-optimization, and automatic memory management."
                                </div>

                                // Daemon Status Card
                                <div style="display:flex;flex-direction:column;gap:12px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;justify-content:space-between;">
                                        <div style="display:flex;align-items:center;gap:10px;">
                                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                                <circle cx="12" cy="12" r="10"/>
                                                <path d="M12 6v6l4 2"/>
                                            </svg>
                                            <div>
                                                <div style="font-size:12px;color:var(--text-1);font-weight:500;">"Daemon Mode"</div>
                                                <div style="font-size:10px;color:var(--text-3);">
                                                    {move || if daemon_context.enabled.get() { "Running in background" } else { "Stopped" }}
                                                </div>
                                            </div>
                                        </div>
                                        <Show when=move || daemon_context.enabled.get()>
                                            <span style="font-size:10px;padding:4px 10px;background:rgba(16,185,129,0.2);color:#10b981;border-radius:4px;font-weight:500;">"Active"</span>
                                        </Show>
                                    </div>
                                    <div style="display:flex;gap:8px;">
                                        <Show when=move || !daemon_context.enabled.get()>
                                            <button
                                                style="flex:1;font-size:11px;padding:10px;background:rgba(16,185,129,0.2);border:1px solid rgba(16,185,129,0.3);border-radius:6px;color:#34d399;cursor:pointer;font-weight:500;"
                                                on:click=move |_| daemon_context.toggle()
                                            >
                                                "Start Daemon"
                                            </button>
                                        </Show>
                                        <Show when=move || daemon_context.enabled.get()>
                                            <button
                                                style="flex:1;font-size:11px;padding:10px;background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.3);border-radius:6px;color:#f87171;cursor:pointer;font-weight:500;"
                                                on:click=move |_| daemon_context.toggle()
                                            >
                                                "Stop Daemon"
                                            </button>
                                        </Show>
                                    </div>
                                </div>

                                // Auto-start on boot
                                <label style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;cursor:pointer;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                            <path d="M18 3a3 3 0 0 0-3 3v12a3 3 0 0 0 3 3 3 3 0 0 0 3-3 3 3 0 0 0-3-3H6a3 3 0 0 0-3 3 3 3 0 0 0 3 3 3 3 0 0 0 3-3V6a3 3 0 0 0-3-3 3 3 0 0 0-3 3 3 3 0 0 0 3 3h12a3 3 0 0 0 3-3 3 3 0 0 0-3-3z"/>
                                        </svg>
                                        <div>
                                            <div style="font-size:12px;color:var(--text-1);">"Start on Boot"</div>
                                            <div style="font-size:10px;color:var(--text-3);">"Automatically start daemon when system boots"</div>
                                        </div>
                                    </div>
                                    <input
                                        type="checkbox"
                                        prop:checked=move || daemon_context.auto_start.get()
                                        on:change=move |e| {
                                            let el: web_sys::HtmlInputElement = event_target(&e);
                                            daemon_context.auto_start.set(el.checked());
                                        }
                                        style="width:18px;height:18px;accent-color:var(--or-3);"
                                    />
                                </label>

                                // System Telemetry
                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:var(--text-2);">
                                            <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
                                        </svg>
                                        <span style="font-size:12px;color:var(--text-1);font-weight:500;">"System Telemetry"</span>
                                    </div>
                                    
                                    // CPU Usage
                                    <div style="display:flex;flex-direction:column;gap:4px;">
                                        <div style="display:flex;justify-content:space-between;font-size:10px;">
                                            <span style="color:var(--text-3);">"CPU Usage"</span>
                                            <span style="color:var(--text-1);">{move || format!("{:.1}%", daemon_context.cpu_usage.get())}</span>
                                        </div>
                                        <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;">
                                            <div style=move || format!("height:100%;width:{}%;background:linear-gradient(90deg,#8b5cf6,#a78bfa);border-radius:3px;transition:width 0.3s;", daemon_context.cpu_usage.get())></div>
                                        </div>
                                    </div>

                                    // RAM Usage
                                    <div style="display:flex;flex-direction:column;gap:4px;">
                                        <div style="display:flex;justify-content:space-between;font-size:10px;">
                                            <span style="color:var(--text-3);">"RAM Usage"</span>
                                            <span style="color:var(--text-1);">{move || format!("{:.1}%", daemon_context.ram_usage.get())}</span>
                                        </div>
                                        <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;">
                                            <div style=move || format!("height:100%;width:{}%;background:linear-gradient(90deg,#10b981,#34d399);border-radius:3px;transition:width 0.3s;", daemon_context.ram_usage.get())></div>
                                        </div>
                                    </div>

                                    // GPU Stats (if available)
                                    <Show when=move || daemon_context.gpu_temp.get().is_some()>
                                        <div style="display:flex;justify-content:space-between;font-size:10px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.05);">
                                            <span style="color:var(--text-3);">"GPU Temp"</span>
                                            <span style="color:var(--text-1);">{move || format!("{:.0}°C", daemon_context.gpu_temp.get().unwrap_or(0.0))}</span>
                                        </div>
                                    </Show>
                                    <Show when=move || daemon_context.vram_usage.get().is_some()>
                                        <div style="display:flex;flex-direction:column;gap:4px;">
                                            <div style="display:flex;justify-content:space-between;font-size:10px;">
                                                <span style="color:var(--text-3);">"VRAM Usage"</span>
                                                <span style="color:var(--text-1);">{move || format!("{:.1}%", daemon_context.vram_usage.get().unwrap_or(0.0))}</span>
                                            </div>
                                            <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;">
                                                <div style=move || format!("height:100%;width:{}%;background:linear-gradient(90deg,#f59e0b,#fbbf24);border-radius:3px;transition:width 0.3s;", daemon_context.vram_usage.get().unwrap_or(0.0))></div>
                                            </div>
                                        </div>
                                    </Show>

                                    // Memory Pressure
                                    <div style="display:flex;justify-content:space-between;font-size:10px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.05);">
                                        <span style="color:var(--text-3);">"Memory Pressure"</span>
                                        <span style=move || {
                                            let pressure = daemon_context.memory_pressure.get();
                                            let color = match pressure.as_str() {
                                                "Low" => "#10b981",
                                                "Normal" => "#34d399",
                                                "High" => "#f59e0b",
                                                "Critical" => "#ef4444",
                                                _ => "var(--text-1)",
                                            };
                                            format!("color:{};font-weight:500;", color)
                                        }>{move || daemon_context.memory_pressure.get()}</span>
                                    </div>
                                </div>
                            </div>
                        </Show>

                        // Mastery Tab
                        <Show when=move || active_tab.get() == SettingsTab::Mastery>
                            <div style="display:flex;flex-direction:column;gap:16px;">
                                <div style="font-size:11px;color:var(--text-3);line-height:1.4;">
                                    "Mastery topics allow the AI to learn and improve its knowledge over time. Active topics will be researched and trained in the background."
                                </div>

                                // Training Status
                                <Show when=move || mastery_context.training_topic.get().is_some()>
                                    <div style="display:flex;align-items:center;gap:10px;padding:10px 14px;background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.2);border-radius:8px;">
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color:#a78bfa;" class="animate-spin">
                                            <path d="M21 12a9 9 0 1 1-6.219-8.56"/>
                                        </svg>
                                        <div style="flex:1;">
                                            <div style="font-size:11px;color:var(--text-1);">"Training in progress..."</div>
                                            <div style="font-size:10px;color:var(--text-3);">{move || format!("Topic: {}", mastery_context.training_topic.get().unwrap_or_default())}</div>
                                        </div>
                                        <button
                                            style="font-size:10px;padding:4px 8px;background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.3);border-radius:4px;color:#f87171;cursor:pointer;"
                                            on:click=move |_| mastery_context.stop_training()
                                        >
                                            "Stop"
                                        </button>
                                    </div>
                                </Show>

                                // Topics List
                                <div style="display:flex;flex-direction:column;gap:8px;max-height:400px;overflow-y:auto;padding-right:4px;">
                                    <For
                                        each=move || mastery_context.topics.get()
                                        key=|topic| topic.id.clone()
                                        children=move |topic: MasteryTopicUi| {
                                            let topic_id = topic.id.clone();
                                            let topic_id_for_train = topic.id.clone();
                                            let topic_id_for_toggle = topic.id.clone();
                                            view! {
                                                <div style="display:flex;flex-direction:column;gap:10px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                                    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px;">
                                                        <div style="flex:1;">
                                                            <div style="display:flex;align-items:center;gap:8px;">
                                                                <span style="font-size:12px;color:var(--text-1);font-weight:500;">{topic.name.clone()}</span>
                                                                <Show when=move || topic.active>
                                                                    <span style="font-size:9px;padding:2px 6px;background:rgba(16,185,129,0.2);color:#10b981;border-radius:3px;font-weight:500;">"Active"</span>
                                                                </Show>
                                                            </div>
                                                            <div style="font-size:10px;color:var(--text-3);margin-top:2px;">{topic.description.clone()}</div>
                                                        </div>
                                                        <input
                                                            type="checkbox"
                                                            prop:checked=move || topic.active
                                                            on:change=move |_| {
                                                                mastery_context.toggle_topic(&topic_id_for_toggle);
                                                            }
                                                            style="width:18px;height:18px;accent-color:var(--or-3);"
                                                        />
                                                    </div>

                                                    // Progress Bar
                                                    <div style="display:flex;flex-direction:column;gap:4px;">
                                                        <div style="display:flex;justify-content:space-between;font-size:10px;">
                                                            <span style="color:var(--text-3);">"Progress"</span>
                                                            <span style="color:var(--text-1);">{move || format!("{:.0}%", topic.progress_percent)}</span>
                                                        </div>
                                                        <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;">
                                                            <div style=move || format!("height:100%;width:{}%;background:linear-gradient(90deg,#8b5cf6,#a78bfa);border-radius:3px;", topic.progress_percent)></div>
                                                        </div>
                                                        <div style="font-size:9px;color:var(--text-3);">
                                                            {move || format!("{} knowledge chunks", topic.chunks_count)}
                                                        </div>
                                                    </div>

                                                    // Train Button
                                                    <button
                                                        style="font-size:10px;padding:6px 10px;background:rgba(139,92,246,0.2);border:1px solid rgba(139,92,246,0.3);border-radius:6px;color:#a78bfa;cursor:pointer;font-weight:500;width:fit-content;"
                                                        on:click=move |_| {
                                                            mastery_context.start_training(&topic_id_for_train);
                                                        }
                                                    >
                                                        "Train Now"
                                                    </button>
                                                </div>
                                            }
                                        }
                                    />
                                </div>

                                // Add Custom Topic
                                <div style="display:flex;flex-direction:column;gap:8px;padding:14px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;">
                                    <div style="font-size:11px;color:var(--text-2);font-weight:500;">"Add Custom Topic"</div>
                                    <div style="display:flex;gap:8px;">
                                        <input
                                            type="text"
                                            placeholder="Enter topic name..."
                                            style="flex:1;font-size:11px;padding:8px 10px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;color:var(--text-1);outline:none;"
                                        />
                                        <button
                                            style="font-size:11px;padding:8px 12px;background:rgba(139,92,246,0.2);border:1px solid rgba(139,92,246,0.3);border-radius:6px;color:#a78bfa;cursor:pointer;font-weight:500;"
                                        >
                                            "Add"
                                        </button>
                                    </div>
                                </div>
                            </div>
                        </Show>
                    </div>

                    // Modal Footer
                    <div style="display:flex;justify-content:flex-end;gap:10px;padding:16px 20px;border-top:1px solid rgba(255,255,255,0.07);">
                        <button
                            class="btn btn-ghost"
                            style="font-size:12px;padding:8px 16px;height:auto;border-color:var(--border);color:var(--text-2);"
                            on:click=close_modal
                        >
                            "Cancel"
                        </button>
                        <button
                            class="btn btn-primary"
                            style="font-size:12px;padding:8px 16px;height:auto;background:var(--or-3);border:none;color:white;font-weight:500;"
                            on:click=save_and_close
                        >
                            "Save & Close"
                        </button>
                    </div>
                </div>
            </div>
        </Show>
    }
}
