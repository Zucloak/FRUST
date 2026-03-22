//! # Tauri Commands for Autopilot
//!
//! This module provides Tauri commands that can be called from the frontend
//! to control the Autopilot remote access feature.

use std::sync::Arc;
use tauri::State;

use super::state::AutopilotState;
use super::types::{AutopilotConfig, AutopilotStatus};
use super::tunnel::is_cloudflared_available;

/// Get the current Autopilot status.
#[tauri::command]
pub fn autopilot_status(state: State<'_, Arc<AutopilotState>>) -> AutopilotStatus {
    state.status()
}

/// Check if cloudflared is available on the system.
#[tauri::command]
pub fn autopilot_check_cloudflared() -> bool {
    is_cloudflared_available()
}

/// Get the current Autopilot configuration.
#[tauri::command]
pub fn autopilot_get_config(state: State<'_, Arc<AutopilotState>>) -> AutopilotConfig {
    state.config.lock()
        .map(|guard| guard.clone())
        .unwrap_or_default()
}

/// Update the Autopilot configuration.
/// This does NOT start the tunnel - it just saves the configuration.
#[tauri::command]
pub fn autopilot_set_config(
    state: State<'_, Arc<AutopilotState>>,
    config: AutopilotConfig,
) -> Result<(), String> {
    let mut guard = state.config.lock()
        .map_err(|_| "Failed to acquire config lock")?;
    *guard = config;
    tracing::info!("Autopilot configuration updated");
    Ok(())
}

/// Set the Cloudflare Pages URL for QR code generation.
#[tauri::command]
pub fn autopilot_set_pages_url(
    state: State<'_, Arc<AutopilotState>>,
    url: String,
) -> Result<(), String> {
    let mut guard = state.pages_url.lock()
        .map_err(|_| "Failed to acquire pages_url lock")?;
    *guard = url;
    tracing::info!("Cloudflare Pages URL set");
    Ok(())
}

/// Enable Autopilot - start the tunnel and API server.
#[tauri::command]
pub async fn autopilot_enable(
    state: State<'_, Arc<AutopilotState>>,
) -> Result<(), String> {
    // Get configuration
    let config = state.config.lock()
        .map(|guard| guard.clone())
        .map_err(|_| "Failed to acquire config lock")?;
    
    // Validate configuration
    if config.tunnel_token.trim().is_empty() {
        return Err("Cloudflare Tunnel Token is not configured".into());
    }
    if config.api_key.trim().is_empty() {
        return Err("API Key is not configured".into());
    }
    
    // Check if cloudflared is available
    if !is_cloudflared_available() {
        return Err("cloudflared is not installed or not in PATH. Please install it from https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/".into());
    }
    
    // Start the tunnel
    state.tunnel.start(&config.tunnel_token)
        .map_err(|e| format!("Failed to start tunnel: {}", e))?;
    
    tracing::info!("Autopilot enabled successfully");
    Ok(())
}

/// Disable Autopilot - stop the tunnel and API server.
#[tauri::command]
pub fn autopilot_disable(
    state: State<'_, Arc<AutopilotState>>,
) -> Result<(), String> {
    // Stop the tunnel
    state.tunnel.stop()
        .map_err(|e| format!("Failed to stop tunnel: {}", e))?;
    
    // Stop the server if running
    {
        let mut server_guard = state.server.lock()
            .map_err(|_| "Failed to acquire server lock")?;
        if let Some(server) = server_guard.take() {
            server.stop()
                .map_err(|e| format!("Failed to stop server: {}", e))?;
        }
    }
    
    tracing::info!("Autopilot disabled successfully");
    Ok(())
}

/// Get the QR code login URL for mobile client setup.
/// Returns None if the tunnel is not running or configuration is incomplete.
#[tauri::command]
pub fn autopilot_get_qr_url(state: State<'_, Arc<AutopilotState>>) -> Option<String> {
    state.qr_login_url()
}

/// Generate a QR code image as a base64-encoded PNG.
/// Returns None if the tunnel is not running or configuration is incomplete.
#[tauri::command]
pub fn autopilot_get_qr_image(state: State<'_, Arc<AutopilotState>>) -> Option<String> {
    let url = state.qr_login_url()?;
    
    // Generate QR code using the `qrcode` crate
    use qrcode::{QrCode, render::svg};
    
    let code = QrCode::new(url.as_bytes()).ok()?;
    let svg_string = code.render::<svg::Color>().build();
    
    // Return as SVG string (can be embedded directly in HTML)
    Some(svg_string)
}
