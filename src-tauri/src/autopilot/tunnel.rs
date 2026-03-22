//! # Cloudflare Tunnel Manager
//!
//! Manages the lifecycle of the `cloudflared` child process.
//! Spawns the tunnel with a user-provided token and handles clean termination.

use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::io::{BufRead, BufReader};
use std::thread;

use anyhow::{Result, Context, bail};

use super::types::AutopilotStatus;

/// Manages the cloudflared tunnel process lifecycle.
/// 
/// # Security
/// The tunnel token is sensitive and should be handled carefully.
/// It is passed directly to the cloudflared process and not stored
/// in any persistent storage by this module.
pub struct TunnelManager {
    /// The running cloudflared child process (if any).
    process: Mutex<Option<Child>>,
    
    /// The port the tunnel forwards traffic to.
    port: u16,
    
    /// Current status of the tunnel.
    status: Arc<Mutex<AutopilotStatus>>,
}

impl TunnelManager {
    /// Create a new tunnel manager.
    pub fn new(port: u16) -> Self {
        Self {
            process: Mutex::new(None),
            port,
            status: Arc::new(Mutex::new(AutopilotStatus {
                port,
                ..Default::default()
            })),
        }
    }
    
    /// Start the cloudflared tunnel with the provided token.
    /// 
    /// # Arguments
    /// * `token` - The Cloudflare Tunnel Token from the Zero Trust dashboard.
    /// 
    /// # Returns
    /// `Ok(())` if the tunnel started successfully.
    /// 
    /// # Errors
    /// - If cloudflared binary is not found
    /// - If a tunnel is already running
    /// - If the process fails to start
    pub fn start(&self, token: &str) -> Result<()> {
        let mut process_guard = self.process.lock()
            .map_err(|_| anyhow::anyhow!("Failed to acquire process lock"))?;
        
        // Check if already running
        if process_guard.is_some() {
            bail!("Tunnel is already running. Call stop() first.");
        }
        
        // Validate token is not empty
        if token.trim().is_empty() {
            bail!("Tunnel token cannot be empty");
        }
        
        tracing::info!("Starting cloudflared tunnel on port {}", self.port);
        
        // Build the command to run cloudflared
        // The command: cloudflared tunnel --no-autoupdate run --token <TOKEN>
        // We also set the URL to forward to localhost:port
        let mut cmd = Command::new("cloudflared");
        cmd.args([
            "tunnel",
            "--no-autoupdate",
            "run",
            "--token",
            token,
        ])
        // Set environment variable to configure the ingress URL
        .env("TUNNEL_URL", format!("http://localhost:{}", self.port))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        
        // Spawn the process
        let mut child = cmd.spawn()
            .context("Failed to spawn cloudflared. Make sure it's installed and in PATH.")?;
        
        // Capture stderr for logging (cloudflared outputs tunnel URL here)
        if let Some(stderr) = child.stderr.take() {
            let status_clone = self.status.clone();
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().filter_map(|l| l.ok()) {
                    tracing::debug!("[cloudflared] {}", line);
                    
                    // Try to extract the tunnel URL from the output
                    // Cloudflared outputs something like:
                    // "Your quick Tunnel has been created! Visit it at: https://xxx.trycloudflare.com"
                    if line.contains("trycloudflare.com") || line.contains("cloudflare") {
                        // Try to extract URL
                        if let Some(url_start) = line.find("https://") {
                            let url_end = line[url_start..].find(|c: char| c.is_whitespace() || c == '"')
                                .unwrap_or(line.len() - url_start);
                            let url = &line[url_start..url_start + url_end];
                            
                            if let Ok(mut status) = status_clone.lock() {
                                status.tunnel_url = Some(url.to_string());
                            }
                            tracing::info!("Tunnel URL: {}", url);
                        }
                    }
                }
            });
        }
        
        // Capture stdout for logging
        if let Some(stdout) = child.stdout.take() {
            thread::spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().filter_map(|l| l.ok()) {
                    tracing::debug!("[cloudflared stdout] {}", line);
                }
            });
        }
        
        // Store the process
        *process_guard = Some(child);
        
        // Update status
        if let Ok(mut status) = self.status.lock() {
            status.tunnel_running = true;
            status.error = None;
        }
        
        tracing::info!("Cloudflared tunnel started successfully");
        Ok(())
    }
    
    /// Stop the cloudflared tunnel.
    /// 
    /// This sends a termination signal to the child process and waits for it to exit.
    /// On Windows, this uses `kill()`; on Unix, it sends SIGTERM first.
    pub fn stop(&self) -> Result<()> {
        let mut process_guard = self.process.lock()
            .map_err(|_| anyhow::anyhow!("Failed to acquire process lock"))?;
        
        if let Some(mut child) = process_guard.take() {
            tracing::info!("Stopping cloudflared tunnel...");
            
            // Try graceful shutdown first
            #[cfg(unix)]
            {
                use std::io::Write;
                // On Unix, we could send SIGTERM, but kill() works too
                // For simplicity, we just kill the process
            }
            
            match child.kill() {
                Ok(()) => {
                    tracing::info!("Cloudflared tunnel stopped");
                }
                Err(e) => {
                    tracing::warn!("Failed to kill cloudflared process: {}", e);
                }
            }
            
            // Wait for the process to actually exit
            match child.wait() {
                Ok(status) => {
                    tracing::debug!("Cloudflared exited with status: {}", status);
                }
                Err(e) => {
                    tracing::warn!("Failed to wait for cloudflared exit: {}", e);
                }
            }
        }
        
        // Update status
        if let Ok(mut status) = self.status.lock() {
            status.tunnel_running = false;
            status.tunnel_url = None;
        }
        
        Ok(())
    }
    
    /// Check if the tunnel is currently running.
    pub fn is_running(&self) -> bool {
        self.process.lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
    
    /// Get the current tunnel status.
    pub fn status(&self) -> AutopilotStatus {
        self.status.lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
    
    /// Get the port the tunnel is configured to use.
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for TunnelManager {
    fn drop(&mut self) {
        // Ensure the tunnel is stopped when the manager is dropped
        let _ = self.stop();
    }
}

/// Check if cloudflared is available in the system PATH.
pub fn is_cloudflared_available() -> bool {
    Command::new("cloudflared")
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tunnel_manager_creation() {
        let manager = TunnelManager::new(3030);
        assert!(!manager.is_running());
        assert_eq!(manager.port(), 3030);
    }

    #[test]
    fn test_tunnel_status_default() {
        let manager = TunnelManager::new(3030);
        let status = manager.status();
        assert!(!status.tunnel_running);
        assert!(!status.server_running);
        assert_eq!(status.port, 3030);
    }
}
