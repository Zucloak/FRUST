//! # Autopilot Remote Access Module
//!
//! This module provides remote access to the FRUST AI inference engine
//! via Cloudflare Tunnels. It enables prompting the desktop AI from
//! a mobile phone over the internet.
//!
//! ## Architecture
//!
//! 1. **Tunnel Manager** (`tunnel.rs`) - Spawns and manages the `cloudflared` process
//! 2. **API Server** (`server.rs`) - Axum web server with Bearer Token auth
//! 3. **State Management** (`state.rs`) - Tauri state for the Autopilot feature
//! 4. **Types** (`types.rs`) - Shared types for API communication
//!
//! ## Usage
//!
//! 1. User configures their Cloudflare Tunnel Token and a Secret API Key
//! 2. User enables Autopilot, which starts the tunnel and API server
//! 3. A QR code is generated containing the tunnel URL and API key
//! 4. User scans the QR code with their phone to configure the mobile client
//! 5. Mobile client sends prompts to the desktop AI via the tunnel

pub mod types;
pub mod tunnel;
pub mod server;
pub mod state;
pub mod commands;

pub use types::*;
pub use tunnel::TunnelManager;
pub use server::AutopilotServer;
pub use state::AutopilotState;
