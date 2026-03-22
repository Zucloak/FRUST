//! # Self-Optimization Engine
//!
//! Analyzes system telemetry and process information to make intelligent
//! decisions about resource allocation and model management.
//!
//! ## Optimization Triggers
//!
//! - **Heavy Game Detection**: Offload model to RAM/disk
//! - **Thermal Throttling**: Reduce inference batch size
//! - **Memory Pressure**: Unload non-essential models
//! - **Video Conference**: Pause background tasks

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use anyhow::Result;

use super::telemetry::{SystemTelemetry, TelemetrySnapshot, MemoryPressure};
use super::process_monitor::{ProcessMonitor, ProcessCategory, ResourceSummary};
use super::memory_swap::{MemorySwapManager, SwapAction, SwapDecision};

/// An optimization event that was triggered.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationEvent {
    /// Timestamp of the event (Unix millis)
    pub timestamp_ms: u64,
    /// Type of optimization
    pub event_type: OptimizationType,
    /// Reason for the optimization
    pub reason: String,
    /// Action taken
    pub action: String,
    /// Whether the action was successful
    pub success: bool,
}

/// Types of optimization events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizationType {
    /// Model offloaded to RAM
    ModelOffloadedToRam,
    /// Model offloaded to disk
    ModelOffloadedToDisk,
    /// Model reloaded to VRAM
    ModelReloaded,
    /// Model unloaded entirely
    ModelUnloaded,
    /// Inference throttled
    InferenceThrottled,
    /// Background tasks paused
    BackgroundPaused,
    /// Background tasks resumed
    BackgroundResumed,
    /// Thermal mitigation applied
    ThermalMitigation,
    /// Emergency cleanup
    EmergencyCleanup,
}

/// Configuration for the self-optimizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizerConfig {
    /// Enable automatic optimization
    pub enabled: bool,
    /// Interval between optimization checks (ms)
    pub check_interval_ms: u64,
    /// VRAM threshold for aggressive optimization (percentage)
    pub vram_aggressive_threshold: f32,
    /// RAM threshold for aggressive optimization (percentage)
    pub ram_aggressive_threshold: f32,
    /// Temperature threshold for thermal mitigation (Celsius)
    pub thermal_threshold_c: f32,
    /// Cooldown period between optimizations (ms)
    pub cooldown_ms: u64,
    /// Enable game detection
    pub game_detection: bool,
    /// Enable thermal monitoring
    pub thermal_monitoring: bool,
    /// Enable memory pressure monitoring
    pub memory_pressure_monitoring: bool,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            check_interval_ms: 2000,
            vram_aggressive_threshold: 85.0,
            ram_aggressive_threshold: 90.0,
            thermal_threshold_c: 85.0,
            cooldown_ms: 5000,
            game_detection: true,
            thermal_monitoring: true,
            memory_pressure_monitoring: true,
        }
    }
}

/// The self-optimization engine.
pub struct SelfOptimizer {
    /// Configuration
    config: OptimizerConfig,
    /// System telemetry
    telemetry: SystemTelemetry,
    /// Process monitor
    process_monitor: ProcessMonitor,
    /// Memory swap manager
    swap_manager: Arc<MemorySwapManager>,
    /// Event history
    events: Arc<Mutex<Vec<OptimizationEvent>>>,
    /// Last optimization timestamp
    last_optimization_ms: AtomicU64,
    /// Optimization in progress flag
    optimization_in_progress: AtomicBool,
    /// Background tasks paused flag
    background_paused: AtomicBool,
    /// Inference throttled flag
    inference_throttled: AtomicBool,
    /// Current optimization state
    state: Arc<Mutex<OptimizerState>>,
}

/// Current state of the optimizer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OptimizerState {
    /// Whether a game is detected
    pub game_detected: bool,
    /// Whether thermal throttling is active
    pub thermal_throttling: bool,
    /// Current memory pressure level
    pub memory_pressure: MemoryPressure,
    /// Whether background tasks are paused
    pub background_paused: bool,
    /// Whether inference is throttled
    pub inference_throttled: bool,
    /// Last optimization action
    pub last_action: Option<String>,
    /// Number of optimizations performed
    pub optimization_count: u64,
}

impl SelfOptimizer {
    /// Create a new self-optimizer.
    pub fn new(config: OptimizerConfig) -> Result<Self> {
        let swap_config = super::memory_swap::SwapConfig::default();
        let swap_manager = Arc::new(MemorySwapManager::new(swap_config)?);
        
        Ok(Self {
            config,
            telemetry: SystemTelemetry::new(),
            process_monitor: ProcessMonitor::new(),
            swap_manager,
            events: Arc::new(Mutex::new(Vec::new())),
            last_optimization_ms: AtomicU64::new(0),
            optimization_in_progress: AtomicBool::new(false),
            background_paused: AtomicBool::new(false),
            inference_throttled: AtomicBool::new(false),
            state: Arc::new(Mutex::new(OptimizerState::default())),
        })
    }

    /// Create with a shared swap manager.
    pub fn with_swap_manager(config: OptimizerConfig, swap_manager: Arc<MemorySwapManager>) -> Self {
        Self {
            config,
            telemetry: SystemTelemetry::new(),
            process_monitor: ProcessMonitor::new(),
            swap_manager,
            events: Arc::new(Mutex::new(Vec::new())),
            last_optimization_ms: AtomicU64::new(0),
            optimization_in_progress: AtomicBool::new(false),
            background_paused: AtomicBool::new(false),
            inference_throttled: AtomicBool::new(false),
            state: Arc::new(Mutex::new(OptimizerState::default())),
        }
    }

    /// Run a single optimization cycle.
    pub fn run_cycle(&mut self) -> Result<Vec<OptimizationEvent>> {
        if !self.config.enabled {
            return Ok(Vec::new());
        }

        // Check cooldown
        let now = current_time_ms();
        let last = self.last_optimization_ms.load(Ordering::Relaxed);
        if now - last < self.config.cooldown_ms {
            return Ok(Vec::new());
        }

        // Check if optimization is already in progress
        if self.optimization_in_progress.compare_exchange(
            false, true, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Ok(Vec::new());
        }

        let result = self.perform_optimization();

        // Update last optimization time
        self.last_optimization_ms.store(current_time_ms(), Ordering::Relaxed);
        self.optimization_in_progress.store(false, Ordering::Relaxed);

        result
    }

    /// Perform the actual optimization logic.
    fn perform_optimization(&mut self) -> Result<Vec<OptimizationEvent>> {
        let mut events = Vec::new();

        // Collect telemetry
        let snapshot = self.telemetry.snapshot();
        let resource_summary = self.process_monitor.get_resource_summary();

        // Update state
        {
            let mut state = self.state.lock().unwrap();
            state.game_detected = resource_summary.game_running;
            state.thermal_throttling = snapshot.thermal_throttling;
            state.memory_pressure = snapshot.memory_pressure;
        }

        // Check for game running
        if self.config.game_detection && resource_summary.game_running {
            if let Some(event) = self.handle_game_detected(&snapshot)? {
                events.push(event);
            }
        }

        // Check for thermal throttling
        if self.config.thermal_monitoring && snapshot.thermal_throttling {
            if let Some(event) = self.handle_thermal_throttling(&snapshot)? {
                events.push(event);
            }
        }

        // Check for memory pressure
        if self.config.memory_pressure_monitoring {
            if let Some(event) = self.handle_memory_pressure(&snapshot)? {
                events.push(event);
            }
        }

        // Check for video conference
        if resource_summary.video_conference_active {
            if let Some(event) = self.handle_video_conference()? {
                events.push(event);
            }
        }

        // Check if we can resume normal operation
        if !resource_summary.game_running && !snapshot.thermal_throttling 
            && snapshot.memory_pressure == MemoryPressure::Low {
            if let Some(event) = self.handle_normal_operation()? {
                events.push(event);
            }
        }

        // Store events
        {
            let mut stored_events = self.events.lock().unwrap();
            stored_events.extend(events.clone());
            
            // Keep only last 100 events
            if stored_events.len() > 100 {
                let drain_count = stored_events.len() - 100;
                stored_events.drain(0..drain_count);
            }
        }

        Ok(events)
    }

    /// Handle game detection - aggressive offloading.
    fn handle_game_detected(&mut self, snapshot: &TelemetrySnapshot) -> Result<Option<OptimizationEvent>> {
        let state = self.state.lock().unwrap();
        if state.game_detected && !state.background_paused {
            drop(state);
            
            // Determine swap action
            let vram_free = snapshot.vram_total_mb.unwrap_or(0.0) - snapshot.vram_used_mb.unwrap_or(0.0);
            let ram_free = snapshot.ram_total_mb - snapshot.ram_used_mb;
            
            let action = self.swap_manager.determine_action(
                vram_free,
                ram_free,
                snapshot.vram_usage_percent.unwrap_or(0.0),
                snapshot.ram_usage_percent,
                true, // game running
            );

            match &action {
                SwapAction::SwapOutToRam { model_id, estimated_time_ms } => {
                    self.swap_manager.execute_swap(&action)?;
                    self.background_paused.store(true, Ordering::Relaxed);
                    
                    let mut state = self.state.lock().unwrap();
                    state.background_paused = true;
                    state.last_action = Some(format!("Offloaded {} to RAM", model_id));
                    state.optimization_count += 1;
                    
                    Ok(Some(OptimizationEvent {
                        timestamp_ms: current_time_ms(),
                        event_type: OptimizationType::ModelOffloadedToRam,
                        reason: "Game detected - freeing GPU resources".to_string(),
                        action: format!("Offloaded {} to RAM ({}ms)", model_id, estimated_time_ms),
                        success: true,
                    }))
                }
                SwapAction::SwapOutToDisk { model_id, path, estimated_time_ms } => {
                    self.swap_manager.execute_swap(&action)?;
                    self.background_paused.store(true, Ordering::Relaxed);
                    
                    let mut state = self.state.lock().unwrap();
                    state.background_paused = true;
                    state.last_action = Some(format!("Offloaded {} to disk", model_id));
                    state.optimization_count += 1;
                    
                    Ok(Some(OptimizationEvent {
                        timestamp_ms: current_time_ms(),
                        event_type: OptimizationType::ModelOffloadedToDisk,
                        reason: "Game detected - critical memory pressure".to_string(),
                        action: format!("Offloaded {} to {:?} ({}ms)", model_id, path, estimated_time_ms),
                        success: true,
                    }))
                }
                _ => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    /// Handle thermal throttling.
    fn handle_thermal_throttling(&mut self, snapshot: &TelemetrySnapshot) -> Result<Option<OptimizationEvent>> {
        let throttled = self.inference_throttled.load(Ordering::Relaxed);
        
        if !throttled {
            self.inference_throttled.store(true, Ordering::Relaxed);
            
            let mut state = self.state.lock().unwrap();
            state.inference_throttled = true;
            state.last_action = Some("Thermal throttling enabled".to_string());
            state.optimization_count += 1;
            
            let temp = snapshot.cpu_temp_c.unwrap_or(0.0).max(snapshot.gpu_temp_c.unwrap_or(0.0));
            
            Ok(Some(OptimizationEvent {
                timestamp_ms: current_time_ms(),
                event_type: OptimizationType::ThermalMitigation,
                reason: format!("High temperature detected: {:.1}°C", temp),
                action: "Reduced inference batch size and paused background tasks".to_string(),
                success: true,
            }))
        } else {
            Ok(None)
        }
    }

    /// Handle memory pressure.
    fn handle_memory_pressure(&mut self, snapshot: &TelemetrySnapshot) -> Result<Option<OptimizationEvent>> {
        match snapshot.memory_pressure {
            MemoryPressure::Critical => {
                // Emergency unload
                let action = SwapAction::EmergencyUnload {
                    model_id: "current".to_string(),
                    reason: "Critical memory pressure".to_string(),
                };
                
                self.swap_manager.execute_swap(&action)?;
                
                let mut state = self.state.lock().unwrap();
                state.last_action = Some("Emergency model unload".to_string());
                state.optimization_count += 1;
                
                Ok(Some(OptimizationEvent {
                    timestamp_ms: current_time_ms(),
                    event_type: OptimizationType::EmergencyCleanup,
                    reason: format!("Critical memory pressure: {:.1}%", snapshot.ram_usage_percent),
                    action: "Emergency model unload performed".to_string(),
                    success: true,
                }))
            }
            MemoryPressure::High => {
                // Try to offload
                let vram_free = snapshot.vram_total_mb.unwrap_or(0.0) - snapshot.vram_used_mb.unwrap_or(0.0);
                let ram_free = snapshot.ram_total_mb - snapshot.ram_used_mb;
                
                let action = self.swap_manager.determine_action(
                    vram_free,
                    ram_free,
                    snapshot.vram_usage_percent.unwrap_or(0.0),
                    snapshot.ram_usage_percent,
                    false,
                );
                
                if !matches!(action, SwapAction::None) {
                    self.swap_manager.execute_swap(&action)?;
                    
                    let mut state = self.state.lock().unwrap();
                    state.last_action = Some(format!("Memory optimization: {:?}", action));
                    state.optimization_count += 1;
                    
                    Ok(Some(OptimizationEvent {
                        timestamp_ms: current_time_ms(),
                        event_type: OptimizationType::ModelOffloadedToRam,
                        reason: format!("High memory pressure: {:.1}%", snapshot.ram_usage_percent),
                        action: format!("{:?}", action),
                        success: true,
                    }))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// Handle video conference detection.
    fn handle_video_conference(&mut self) -> Result<Option<OptimizationEvent>> {
        let paused = self.background_paused.load(Ordering::Relaxed);
        
        if !paused {
            self.background_paused.store(true, Ordering::Relaxed);
            
            let mut state = self.state.lock().unwrap();
            state.background_paused = true;
            state.last_action = Some("Paused for video conference".to_string());
            state.optimization_count += 1;
            
            Ok(Some(OptimizationEvent {
                timestamp_ms: current_time_ms(),
                event_type: OptimizationType::BackgroundPaused,
                reason: "Video conference detected".to_string(),
                action: "Paused background tasks to prioritize video quality".to_string(),
                success: true,
            }))
        } else {
            Ok(None)
        }
    }

    /// Handle return to normal operation.
    fn handle_normal_operation(&mut self) -> Result<Option<OptimizationEvent>> {
        let mut events = Vec::new();
        
        if self.background_paused.load(Ordering::Relaxed) {
            self.background_paused.store(false, Ordering::Relaxed);
            
            let mut state = self.state.lock().unwrap();
            state.background_paused = false;
            state.last_action = Some("Resumed normal operation".to_string());
            
            events.push(OptimizationEvent {
                timestamp_ms: current_time_ms(),
                event_type: OptimizationType::BackgroundResumed,
                reason: "System resources normalized".to_string(),
                action: "Resumed background tasks".to_string(),
                success: true,
            });
        }
        
        if self.inference_throttled.load(Ordering::Relaxed) {
            self.inference_throttled.store(false, Ordering::Relaxed);
            
            let mut state = self.state.lock().unwrap();
            state.inference_throttled = false;
            
            events.push(OptimizationEvent {
                timestamp_ms: current_time_ms(),
                event_type: OptimizationType::InferenceThrottled,
                reason: "Temperature normalized".to_string(),
                action: "Resumed full-speed inference".to_string(),
                success: true,
            });
        }
        
        Ok(events.pop())
    }

    /// Get current optimizer state.
    pub fn get_state(&self) -> OptimizerState {
        self.state.lock().unwrap().clone()
    }

    /// Get recent optimization events.
    pub fn get_events(&self, count: usize) -> Vec<OptimizationEvent> {
        let events = self.events.lock().unwrap();
        events.iter().rev().take(count).cloned().collect()
    }

    /// Check if background tasks are paused.
    pub fn is_background_paused(&self) -> bool {
        self.background_paused.load(Ordering::Relaxed)
    }

    /// Check if inference is throttled.
    pub fn is_inference_throttled(&self) -> bool {
        self.inference_throttled.load(Ordering::Relaxed)
    }

    /// Get the swap manager.
    pub fn swap_manager(&self) -> Arc<MemorySwapManager> {
        self.swap_manager.clone()
    }

    /// Force an optimization check.
    pub fn force_check(&mut self) -> Result<Vec<OptimizationEvent>> {
        self.last_optimization_ms.store(0, Ordering::Relaxed);
        self.run_cycle()
    }
}

/// Helper to get current time in milliseconds.
fn current_time_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimizer_creation() {
        let config = OptimizerConfig::default();
        let optimizer = SelfOptimizer::new(config).unwrap();
        
        let state = optimizer.get_state();
        assert!(!state.game_detected);
        assert!(!state.thermal_throttling);
    }

    #[test]
    fn test_optimization_cycle() {
        let config = OptimizerConfig::default();
        let mut optimizer = SelfOptimizer::new(config).unwrap();
        
        // Run a cycle (should not panic)
        let result = optimizer.run_cycle();
        assert!(result.is_ok());
    }
}
