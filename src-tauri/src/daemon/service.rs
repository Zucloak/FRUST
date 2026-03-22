//! # Daemon Service
//!
//! The main daemon service that runs persistently in the background.
//! Coordinates telemetry collection, process monitoring, and self-optimization.
//!
//! ## Lifecycle
//!
//! 1. **Startup**: Initialize on OS boot (via registry on Windows, launchd on macOS, systemd on Linux)
//! 2. **Running**: Continuous monitoring loop with configurable intervals
//! 3. **Shutdown**: Graceful cleanup on system shutdown or user request

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};
use anyhow::Result;
use tokio::sync::broadcast;

use super::telemetry::{SystemTelemetry, TelemetrySnapshot};
use super::process_monitor::ProcessMonitor;
use super::memory_swap::{MemorySwapManager, SwapConfig};
use super::optimizer::{SelfOptimizer, OptimizerConfig, OptimizationEvent};

/// Daemon state for external querying.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonState {
    /// Whether the daemon is running
    pub running: bool,
    /// Uptime in seconds
    pub uptime_secs: u64,
    /// Number of optimization cycles completed
    pub optimization_cycles: u64,
    /// Last telemetry snapshot
    pub last_telemetry: Option<TelemetrySnapshot>,
    /// Whether a game is currently detected
    pub game_detected: bool,
    /// Whether background tasks are paused
    pub background_paused: bool,
    /// Whether inference is throttled
    pub inference_throttled: bool,
    /// Current memory pressure level
    pub memory_pressure: String,
    /// Last optimization event
    pub last_optimization: Option<OptimizationEvent>,
}

/// Configuration for the daemon service.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    /// Enable the daemon service
    pub enabled: bool,
    /// Telemetry collection interval (ms)
    pub telemetry_interval_ms: u64,
    /// Optimization check interval (ms)
    pub optimization_interval_ms: u64,
    /// Enable auto-start on boot
    pub auto_start: bool,
    /// Enable system tray icon
    pub system_tray: bool,
    /// Log level (trace, debug, info, warn, error)
    pub log_level: String,
    /// Optimizer configuration
    pub optimizer: OptimizerConfig,
    /// Swap manager configuration
    pub swap: SwapConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            telemetry_interval_ms: 1000,
            optimization_interval_ms: 2000,
            auto_start: true,
            system_tray: true,
            log_level: "info".to_string(),
            optimizer: OptimizerConfig::default(),
            swap: SwapConfig::default(),
        }
    }
}

/// The main daemon service.
pub struct DaemonService {
    /// Configuration
    config: DaemonConfig,
    /// Running flag
    running: Arc<AtomicBool>,
    /// Start time
    start_time: Arc<Mutex<Option<Instant>>>,
    /// Optimization cycles counter
    optimization_cycles: Arc<AtomicU64>,
    /// Self-optimizer (protected by mutex for interior mutability)
    optimizer: Arc<Mutex<Option<SelfOptimizer>>>,
    /// Last telemetry snapshot
    last_telemetry: Arc<Mutex<Option<TelemetrySnapshot>>>,
    /// Last optimization event
    last_optimization: Arc<Mutex<Option<OptimizationEvent>>>,
    /// Event broadcaster
    event_sender: broadcast::Sender<DaemonEvent>,
    /// Worker thread handle
    worker_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

use std::sync::atomic::AtomicU64;

/// Events emitted by the daemon service.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DaemonEvent {
    /// Daemon started
    Started,
    /// Daemon stopped
    Stopped,
    /// Telemetry updated
    TelemetryUpdated(TelemetrySnapshot),
    /// Optimization performed
    OptimizationPerformed(OptimizationEvent),
    /// Game detected
    GameDetected { process_name: String },
    /// Game ended
    GameEnded,
    /// Memory pressure changed
    MemoryPressureChanged { level: String },
    /// Thermal throttling started
    ThermalThrottlingStarted { temp_c: f32 },
    /// Thermal throttling ended
    ThermalThrottlingEnded,
    /// Error occurred
    Error { message: String },
}

impl DaemonService {
    /// Create a new daemon service.
    pub fn new(config: DaemonConfig) -> Self {
        let (event_sender, _) = broadcast::channel(100);
        
        Self {
            config,
            running: Arc::new(AtomicBool::new(false)),
            start_time: Arc::new(Mutex::new(None)),
            optimization_cycles: Arc::new(AtomicU64::new(0)),
            optimizer: Arc::new(Mutex::new(None)),
            last_telemetry: Arc::new(Mutex::new(None)),
            last_optimization: Arc::new(Mutex::new(None)),
            event_sender,
            worker_handle: Arc::new(Mutex::new(None)),
        }
    }

    /// Start the daemon service.
    pub fn start(&self) -> Result<()> {
        if self.running.compare_exchange(
            false, true, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Err(anyhow::anyhow!("Daemon is already running"));
        }

        tracing::info!("[Daemon] Starting service...");

        // Initialize optimizer
        {
            let optimizer = SelfOptimizer::new(self.config.optimizer.clone())?;
            let mut opt = self.optimizer.lock().unwrap();
            *opt = Some(optimizer);
        }

        // Record start time
        {
            let mut start = self.start_time.lock().unwrap();
            *start = Some(Instant::now());
        }

        // Emit started event
        let _ = self.event_sender.send(DaemonEvent::Started);

        // Spawn worker thread
        let running = self.running.clone();
        let config = self.config.clone();
        let optimizer = self.optimizer.clone();
        let last_telemetry = self.last_telemetry.clone();
        let last_optimization = self.last_optimization.clone();
        let optimization_cycles = self.optimization_cycles.clone();
        let event_sender = self.event_sender.clone();

        let handle = thread::spawn(move || {
            let mut telemetry = SystemTelemetry::new();
            let mut process_monitor = ProcessMonitor::new();
            
            let mut last_telemetry_time = Instant::now();
            let mut last_optimization_time = Instant::now();
            
            tracing::info!("[Daemon] Worker thread started");

            while running.load(Ordering::Relaxed) {
                let now = Instant::now();

                // Collect telemetry
                if now.duration_since(last_telemetry_time).as_millis() as u64 >= config.telemetry_interval_ms {
                    let snapshot = telemetry.snapshot();
                    
                    // Store snapshot
                    {
                        let mut tel = last_telemetry.lock().unwrap();
                        *tel = Some(snapshot.clone());
                    }

                    // Broadcast event
                    let _ = event_sender.send(DaemonEvent::TelemetryUpdated(snapshot));
                    
                    last_telemetry_time = now;
                }

                // Run optimization
                if now.duration_since(last_optimization_time).as_millis() as u64 >= config.optimization_interval_ms {
                    let mut opt = optimizer.lock().unwrap();
                    if let Some(ref mut o) = *opt {
                        match o.run_cycle() {
                            Ok(events) => {
                                if !events.is_empty() {
                                    optimization_cycles.fetch_add(events.len() as u64, Ordering::Relaxed);
                                    
                                    for event in events {
                                        // Store last event
                                        {
                                            let mut last = last_optimization.lock().unwrap();
                                            *last = Some(event.clone());
                                        }
                                        
                                        // Broadcast event
                                        let _ = event_sender.send(DaemonEvent::OptimizationPerformed(event));
                                    }
                                }
                            }
                            Err(e) => {
                                tracing::error!("[Daemon] Optimization error: {}", e);
                                let _ = event_sender.send(DaemonEvent::Error {
                                    message: e.to_string(),
                                });
                            }
                        }
                    }
                    
                    last_optimization_time = now;
                }

                // Check for game state changes
                process_monitor.refresh();
                let game_running = process_monitor.is_game_running();
                
                // Sleep to prevent busy-waiting
                thread::sleep(Duration::from_millis(100));
            }

            tracing::info!("[Daemon] Worker thread stopped");
        });

        // Store handle
        {
            let mut h = self.worker_handle.lock().unwrap();
            *h = Some(handle);
        }

        tracing::info!("[Daemon] Service started successfully");
        Ok(())
    }

    /// Stop the daemon service.
    pub fn stop(&self) -> Result<()> {
        if self.running.compare_exchange(
            true, false, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Err(anyhow::anyhow!("Daemon is not running"));
        }

        tracing::info!("[Daemon] Stopping service...");

        // Wait for worker thread to finish
        let handle = {
            let mut h = self.worker_handle.lock().unwrap();
            h.take()
        };

        if let Some(h) = handle {
            let _ = h.join();
        }

        // Clear optimizer
        {
            let mut opt = self.optimizer.lock().unwrap();
            *opt = None;
        }

        // Emit stopped event
        let _ = self.event_sender.send(DaemonEvent::Stopped);

        tracing::info!("[Daemon] Service stopped");
        Ok(())
    }

    /// Check if the daemon is running.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Get current daemon state.
    pub fn get_state(&self) -> DaemonState {
        let uptime_secs = {
            let start = self.start_time.lock().unwrap();
            start.map(|s| s.elapsed().as_secs()).unwrap_or(0)
        };

        let (game_detected, background_paused, inference_throttled, memory_pressure) = {
            let opt = self.optimizer.lock().unwrap();
            if let Some(ref o) = *opt {
                let state = o.get_state();
                (state.game_detected, state.background_paused, state.inference_throttled, state.memory_pressure.to_string())
            } else {
                (false, false, false, "Unknown".to_string())
            }
        };

        DaemonState {
            running: self.running.load(Ordering::Relaxed),
            uptime_secs,
            optimization_cycles: self.optimization_cycles.load(Ordering::Relaxed),
            last_telemetry: self.last_telemetry.lock().unwrap().clone(),
            game_detected,
            background_paused,
            inference_throttled,
            memory_pressure,
            last_optimization: self.last_optimization.lock().unwrap().clone(),
        }
    }

    /// Subscribe to daemon events.
    pub fn subscribe(&self) -> broadcast::Receiver<DaemonEvent> {
        self.event_sender.subscribe()
    }

    /// Force an optimization check.
    pub fn force_optimization(&self) -> Result<Vec<OptimizationEvent>> {
        let mut opt = self.optimizer.lock().unwrap();
        if let Some(ref mut o) = *opt {
            o.force_check()
        } else {
            Err(anyhow::anyhow!("Optimizer not initialized"))
        }
    }

    /// Get the swap manager.
    pub fn swap_manager(&self) -> Option<Arc<MemorySwapManager>> {
        let opt = self.optimizer.lock().unwrap();
        opt.as_ref().map(|o| o.swap_manager())
    }

    /// Register a model with the swap manager.
    pub fn register_model(&self, model_id: &str, size_bytes: u64) -> Result<()> {
        if let Some(sm) = self.swap_manager() {
            sm.register_model(model_id, size_bytes, super::memory_swap::MemoryTier::Vram);
            Ok(())
        } else {
            Err(anyhow::anyhow!("Swap manager not available"))
        }
    }

    /// Unregister a model from the swap manager.
    pub fn unregister_model(&self, model_id: &str) -> Result<()> {
        if let Some(sm) = self.swap_manager() {
            sm.unregister_model(model_id);
            Ok(())
        } else {
            Err(anyhow::anyhow!("Swap manager not available"))
        }
    }
}

impl Drop for DaemonService {
    fn drop(&mut self) {
        if self.running.load(Ordering::Relaxed) {
            let _ = self.stop();
        }
    }
}

// ─── Platform-Specific Auto-Start Implementation ─────────────────────────────

/// Configure the daemon to start on boot.
#[cfg(target_os = "windows")]
pub fn configure_auto_start(enable: bool) -> Result<()> {
    use std::path::PathBuf;
    
    let exe_path = std::env::current_exe()?;
    let key = winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey_with_flags(
            "Software\\Microsoft\\Windows\\CurrentVersion\\Run",
            winreg::enums::KEY_WRITE,
        )?;
    
    if enable {
        key.set_value("FRUST", &exe_path.to_string_lossy().to_string())?;
        tracing::info!("[Daemon] Auto-start enabled");
    } else {
        let _ = key.delete_value("FRUST");
        tracing::info!("[Daemon] Auto-start disabled");
    }
    
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn configure_auto_start(enable: bool) -> Result<()> {
    // macOS uses launchd
    let plist_path = dirs_next::home_dir()
        .map(|h| h.join("Library/LaunchAgents/com.frust.daemon.plist"));
    
    if enable {
        // Create launch agent plist
        tracing::info!("[Daemon] Auto-start configuration for macOS not yet implemented");
    } else {
        // Remove launch agent
        if let Some(path) = plist_path {
            let _ = std::fs::remove_file(path);
        }
    }
    
    Ok(())
}

#[cfg(target_os = "linux")]
pub fn configure_auto_start(enable: bool) -> Result<()> {
    // Linux uses systemd user services or desktop entry
    let autostart_dir = dirs_next::config_dir()
        .map(|c| c.join("autostart"));
    
    if enable {
        // Create desktop entry
        tracing::info!("[Daemon] Auto-start configuration for Linux not yet implemented");
    } else {
        // Remove desktop entry
        if let Some(dir) = autostart_dir {
            let _ = std::fs::remove_file(dir.join("frust.desktop"));
        }
    }
    
    Ok(())
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn configure_auto_start(_enable: bool) -> Result<()> {
    tracing::warn!("[Daemon] Auto-start not supported on this platform");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_daemon_creation() {
        let config = DaemonConfig::default();
        let daemon = DaemonService::new(config);
        
        assert!(!daemon.is_running());
    }

    #[test]
    fn test_daemon_lifecycle() {
        let config = DaemonConfig::default();
        let daemon = DaemonService::new(config);
        
        // Start
        assert!(daemon.start().is_ok());
        assert!(daemon.is_running());
        
        // Cannot start twice
        assert!(daemon.start().is_err());
        
        // Stop
        assert!(daemon.stop().is_ok());
        assert!(!daemon.is_running());
    }

    #[test]
    fn test_daemon_state() {
        let config = DaemonConfig::default();
        let daemon = DaemonService::new(config);
        
        let state = daemon.get_state();
        assert!(!state.running);
        assert_eq!(state.uptime_secs, 0);
    }
}
