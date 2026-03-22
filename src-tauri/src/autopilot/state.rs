//! # Autopilot State Management
//!
//! Manages the state of the Autopilot remote access feature.
//! This includes the tunnel manager, API server, and configuration.

use std::sync::{Arc, Mutex};

use super::tunnel::TunnelManager;
use super::server::AutopilotServer;
use super::types::{AutopilotConfig, AutopilotStatus};

/// The Autopilot state managed by Tauri.
pub struct AutopilotState {
    /// The tunnel manager for cloudflared.
    pub tunnel: TunnelManager,
    
    /// The local API server.
    pub server: Mutex<Option<Arc<AutopilotServer>>>,
    
    /// The configuration (persisted).
    pub config: Mutex<AutopilotConfig>,
    
    /// The Cloudflare Pages URL for QR code generation.
    /// This should be configured once (e.g., "https://frust.pages.dev").
    pub pages_url: Mutex<String>,
}

impl AutopilotState {
    /// Create a new Autopilot state.
    pub fn new() -> Self {
        Self {
            tunnel: TunnelManager::new(3030),
            server: Mutex::new(None),
            config: Mutex::new(AutopilotConfig::default()),
            pages_url: Mutex::new(String::new()),
        }
    }
    
    /// Get the current status.
    pub fn status(&self) -> AutopilotStatus {
        let tunnel_status = self.tunnel.status();
        let server_running = self.server.lock()
            .map(|g| g.is_some())
            .unwrap_or(false);
        
        AutopilotStatus {
            tunnel_running: tunnel_status.tunnel_running,
            server_running,
            tunnel_url: tunnel_status.tunnel_url,
            error: tunnel_status.error,
            port: self.tunnel.port(),
        }
    }
    
    /// Generate the QR code login URL.
    /// 
    /// Returns `None` if the tunnel is not running or pages URL is not configured.
    pub fn qr_login_url(&self) -> Option<String> {
        let status = self.tunnel.status();
        let tunnel_url = status.tunnel_url?;
        let pages_url = self.pages_url.lock().ok()?;
        let config = self.config.lock().ok()?;
        
        if pages_url.is_empty() || config.api_key.is_empty() {
            return None;
        }
        
        Some(super::server::generate_qr_login_url(
            &pages_url,
            &tunnel_url,
            &config.api_key,
        ))
    }
}

impl Default for AutopilotState {
    fn default() -> Self {
        Self::new()
    }
}
