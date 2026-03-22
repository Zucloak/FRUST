//! # Memory Swap Manager
//!
//! Intelligent memory management for model weights using mmap-based swapping.
//! Enables seamless offloading between VRAM, System RAM, and disk storage.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                    MEMORY HIERARCHY                         │
//! ├─────────────────────────────────────────────────────────────┤
//! │  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐       │
//! │  │   VRAM      │   │  System RAM │   │    Disk     │       │
//! │  │  (Fastest)  │ → │   (Medium)  │ → │  (Slowest)  │       │
//! │  │  GPU Cache  │   │  mmap pool  │   │  swap file  │       │
//! │  └─────────────┘   └─────────────┘   └─────────────┘       │
//! │        ↓                  ↓                  ↓              │
//! │  Hot Layers         Warm Layers        Cold Layers          │
//! │  (Active Inference) (Cached, Ready)    (Compressed)         │
//! └─────────────────────────────────────────────────────────────┘
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write, Seek, SeekFrom};

use serde::{Deserialize, Serialize};
use memmap2::MmapMut;
use anyhow::{Context, Result};

/// Decision made by the swap manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SwapDecision {
    /// Keep model in VRAM (no action needed)
    KeepInVram,
    /// Move model to system RAM
    MoveToRam,
    /// Unload model entirely (save to disk)
    UnloadModel,
    /// Reload model back to VRAM
    ReloadToVram,
}

/// Action to be taken by the swap manager.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SwapAction {
    /// No action required
    None,
    /// Swap out to system RAM
    SwapOutToRam {
        model_id: String,
        estimated_time_ms: u64,
    },
    /// Swap out to disk
    SwapOutToDisk {
        model_id: String,
        path: PathBuf,
        estimated_time_ms: u64,
    },
    /// Swap in from RAM to VRAM
    SwapInFromRam {
        model_id: String,
        estimated_time_ms: u64,
    },
    /// Swap in from disk
    SwapInFromDisk {
        model_id: String,
        path: PathBuf,
        estimated_time_ms: u64,
    },
    /// Emergency unload
    EmergencyUnload {
        model_id: String,
        reason: String,
    },
}

/// Memory tier for model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryTier {
    /// GPU VRAM (fastest)
    Vram,
    /// System RAM (medium)
    Ram,
    /// Disk storage (slowest)
    Disk,
}

/// Information about a model's memory state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMemoryState {
    /// Model identifier
    pub model_id: String,
    /// Current memory tier
    pub tier: MemoryTier,
    /// Size in bytes
    pub size_bytes: u64,
    /// Last access timestamp (Unix millis)
    pub last_access_ms: u64,
    /// Number of times accessed
    pub access_count: u64,
    /// Whether the model is currently loaded
    pub is_loaded: bool,
    /// Path to swap file (if on disk)
    pub swap_path: Option<PathBuf>,
}

/// Configuration for the memory swap manager.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapConfig {
    /// Minimum free VRAM to maintain (MB)
    pub min_free_vram_mb: f64,
    /// Minimum free RAM to maintain (MB)
    pub min_free_ram_mb: f64,
    /// VRAM threshold for triggering swap (percentage)
    pub vram_swap_threshold_percent: f32,
    /// RAM threshold for triggering unload (percentage)
    pub ram_unload_threshold_percent: f32,
    /// Directory for swap files
    pub swap_directory: PathBuf,
    /// Maximum swap file size (MB)
    pub max_swap_size_mb: u64,
    /// Enable compression for disk swap
    pub enable_compression: bool,
    /// Cooldown period between swaps (ms)
    pub swap_cooldown_ms: u64,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            min_free_vram_mb: 500.0,
            min_free_ram_mb: 2048.0,
            vram_swap_threshold_percent: 85.0,
            ram_unload_threshold_percent: 90.0,
            swap_directory: std::env::temp_dir().join("frust_swap"),
            max_swap_size_mb: 16 * 1024, // 16 GB
            enable_compression: true,
            swap_cooldown_ms: 5000,
        }
    }
}

/// The memory swap manager handles intelligent model offloading.
pub struct MemorySwapManager {
    /// Configuration
    config: SwapConfig,
    /// Model states
    model_states: Arc<Mutex<HashMap<String, ModelMemoryState>>>,
    /// Swap file handles
    swap_files: Arc<Mutex<HashMap<String, File>>>,
    /// Memory-mapped regions
    mmaps: Arc<Mutex<HashMap<String, MmapMut>>>,
    /// Last swap timestamp
    last_swap_ms: AtomicU64,
    /// Swap in progress flag
    swap_in_progress: AtomicBool,
    /// Total bytes swapped out
    total_swapped_bytes: AtomicU64,
    /// Swap directory
    swap_dir: PathBuf,
}

use std::collections::HashMap;

impl MemorySwapManager {
    /// Create a new memory swap manager.
    pub fn new(config: SwapConfig) -> Result<Self> {
        // Ensure swap directory exists
        std::fs::create_dir_all(&config.swap_directory)
            .with_context(|| "Failed to create swap directory")?;
        
        Ok(Self {
            config,
            model_states: Arc::new(Mutex::new(HashMap::new())),
            swap_files: Arc::new(Mutex::new(HashMap::new())),
            mmaps: Arc::new(Mutex::new(HashMap::new())),
            last_swap_ms: AtomicU64::new(0),
            swap_in_progress: AtomicBool::new(false),
            total_swapped_bytes: AtomicU64::new(0),
            swap_dir: std::env::temp_dir().join("frust_swap"),
        })
    }

    /// Register a model with the swap manager.
    pub fn register_model(&self, model_id: &str, size_bytes: u64, tier: MemoryTier) {
        let mut states = self.model_states.lock().unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        
        states.insert(model_id.to_string(), ModelMemoryState {
            model_id: model_id.to_string(),
            tier,
            size_bytes,
            last_access_ms: now,
            access_count: 1,
            is_loaded: tier == MemoryTier::Vram,
            swap_path: None,
        });
        
        tracing::info!("[SwapManager] Registered model '{}' ({} bytes) in {:?}", 
            model_id, size_bytes, tier);
    }

    /// Unregister a model from the swap manager.
    pub fn unregister_model(&self, model_id: &str) {
        let mut states = self.model_states.lock().unwrap();
        if let Some(state) = states.remove(model_id) {
            // Clean up swap file if exists
            if let Some(path) = &state.swap_path {
                let _ = std::fs::remove_file(path);
            }
        }
        
        let mut files = self.swap_files.lock().unwrap();
        files.remove(model_id);
        
        let mut maps = self.mmaps.lock().unwrap();
        maps.remove(model_id);
        
        tracing::info!("[SwapManager] Unregistered model '{}'", model_id);
    }

    /// Record model access (updates LRU tracking).
    pub fn record_access(&self, model_id: &str) {
        let mut states = self.model_states.lock().unwrap();
        if let Some(state) = states.get_mut(model_id) {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            
            state.last_access_ms = now;
            state.access_count += 1;
        }
    }

    /// Analyze system state and determine swap decision.
    pub fn analyze(&self, vram_usage_percent: f32, ram_usage_percent: f32) -> SwapDecision {
        // Check if we're in a critical state
        if vram_usage_percent > 95.0 {
            tracing::warn!("[SwapManager] Critical VRAM usage: {:.1}%", vram_usage_percent);
            return SwapDecision::UnloadModel;
        }
        
        if vram_usage_percent > self.config.vram_swap_threshold_percent {
            tracing::info!("[SwapManager] High VRAM usage: {:.1}%, recommending swap to RAM", 
                vram_usage_percent);
            return SwapDecision::MoveToRam;
        }
        
        if ram_usage_percent > self.config.ram_unload_threshold_percent {
            tracing::warn!("[SwapManager] High RAM usage: {:.1}%, recommending unload", 
                ram_usage_percent);
            return SwapDecision::UnloadModel;
        }
        
        SwapDecision::KeepInVram
    }

    /// Determine the best swap action based on system state.
    pub fn determine_action(
        &self,
        vram_free_mb: f64,
        ram_free_mb: f64,
        vram_usage_percent: f32,
        ram_usage_percent: f32,
        game_running: bool,
    ) -> SwapAction {
        // Check cooldown
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        
        let last_swap = self.last_swap_ms.load(Ordering::Relaxed);
        if now - last_swap < self.config.swap_cooldown_ms {
            return SwapAction::None;
        }
        
        // Check if swap is already in progress
        if self.swap_in_progress.load(Ordering::Relaxed) {
            return SwapAction::None;
        }
        
        // Game running - aggressive offloading
        if game_running {
            let states = self.model_states.lock().unwrap();
            if let Some((model_id, state)) = states.iter()
                .filter(|(_, s)| s.tier == MemoryTier::Vram && s.is_loaded)
                .min_by_key(|(_, s)| s.access_count)
            {
                let model_id = model_id.clone();
                let size_bytes = state.size_bytes;
                drop(states);
                
                // Move to RAM if enough space, otherwise to disk
                if ram_free_mb > self.config.min_free_ram_mb + (size_bytes as f64 / 1024.0 / 1024.0) {
                    return SwapAction::SwapOutToRam {
                        model_id,
                        estimated_time_ms: self.estimate_swap_time_ms(size_bytes, MemoryTier::Ram),
                    };
                } else {
                    let swap_path = self.swap_dir.join(format!("{}.swap", model_id));
                    return SwapAction::SwapOutToDisk {
                        model_id,
                        path: swap_path,
                        estimated_time_ms: self.estimate_swap_time_ms(size_bytes, MemoryTier::Disk),
                    };
                }
            }
        }
        
        // High VRAM usage
        if vram_usage_percent > self.config.vram_swap_threshold_percent {
            let states = self.model_states.lock().unwrap();
            if let Some((model_id, state)) = states.iter()
                .filter(|(_, s)| s.tier == MemoryTier::Vram && s.is_loaded)
                .min_by_key(|(_, s)| s.last_access_ms)
            {
                let model_id = model_id.clone();
                let size_bytes = state.size_bytes;
                drop(states);
                
                if ram_free_mb > self.config.min_free_ram_mb + (size_bytes as f64 / 1024.0 / 1024.0) {
                    return SwapAction::SwapOutToRam {
                        model_id,
                        estimated_time_ms: self.estimate_swap_time_ms(size_bytes, MemoryTier::Ram),
                    };
                }
            }
        }
        
        // Critical memory pressure
        if ram_usage_percent > self.config.ram_unload_threshold_percent {
            let states = self.model_states.lock().unwrap();
            if let Some((model_id, state)) = states.iter()
                .filter(|(_, s)| s.tier == MemoryTier::Ram)
                .min_by_key(|(_, s)| s.last_access_ms)
            {
                let model_id = model_id.clone();
                let swap_path = self.swap_dir.join(format!("{}.swap", model_id));
                drop(states);
                
                return SwapAction::SwapOutToDisk {
                    model_id,
                    path: swap_path,
                    estimated_time_ms: 0, // Will be calculated
                };
            }
        }
        
        SwapAction::None
    }

    /// Estimate time to swap based on size and target tier.
    fn estimate_swap_time_ms(&self, size_bytes: u64, target_tier: MemoryTier) -> u64 {
        // Rough estimates based on typical transfer speeds
        let mb = size_bytes as f64 / 1024.0 / 1024.0;
        match target_tier {
            MemoryTier::Vram => (mb / 10000.0 * 1000.0) as u64, // ~10 GB/s PCIe
            MemoryTier::Ram => (mb / 25000.0 * 1000.0) as u64,   // ~25 GB/s RAM
            MemoryTier::Disk => (mb / 500.0 * 1000.0) as u64,    // ~500 MB/s SSD
        }
    }

    /// Execute a swap action.
    pub fn execute_swap(&self, action: &SwapAction) -> Result<()> {
        // Set swap in progress
        if self.swap_in_progress.compare_exchange(
            false, true, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Err(anyhow::anyhow!("Swap already in progress"));
        }
        
        let result = match action {
            SwapAction::None => Ok(()),
            SwapAction::SwapOutToRam { model_id, .. } => {
                self.swap_to_ram(model_id)
            }
            SwapAction::SwapOutToDisk { model_id, path, .. } => {
                self.swap_to_disk(model_id, path)
            }
            SwapAction::SwapInFromRam { model_id, .. } => {
                self.swap_from_ram(model_id)
            }
            SwapAction::SwapInFromDisk { model_id, path, .. } => {
                self.swap_from_disk(model_id, path)
            }
            SwapAction::EmergencyUnload { model_id, reason } => {
                tracing::error!("[SwapManager] Emergency unload for '{}': {}", model_id, reason);
                self.unregister_model(model_id);
                Ok(())
            }
        };
        
        // Update last swap time
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.last_swap_ms.store(now, Ordering::Relaxed);
        
        // Clear swap in progress
        self.swap_in_progress.store(false, Ordering::Relaxed);
        
        result
    }

    /// Swap model to system RAM.
    fn swap_to_ram(&self, model_id: &str) -> Result<()> {
        let states = self.model_states.lock().unwrap();
        let state = states.get(model_id)
            .context("Model not found")?
            .clone();
        drop(states);
        
        tracing::info!("[SwapManager] Swapping '{}' to RAM ({} bytes)", 
            model_id, state.size_bytes);
        
        // In a real implementation, this would:
        // 1. Allocate RAM buffer
        // 2. Copy weights from VRAM to RAM
        // 3. Free VRAM
        // 4. Update state
        
        let mut states = self.model_states.lock().unwrap();
        if let Some(s) = states.get_mut(model_id) {
            s.tier = MemoryTier::Ram;
            s.is_loaded = true;
        }
        
        self.total_swapped_bytes.fetch_add(state.size_bytes, Ordering::Relaxed);
        
        Ok(())
    }

    /// Swap model to disk.
    fn swap_to_disk(&self, model_id: &str, path: &Path) -> Result<()> {
        let states = self.model_states.lock().unwrap();
        let state = states.get(model_id)
            .context("Model not found")?
            .clone();
        drop(states);
        
        tracing::info!("[SwapManager] Swapping '{}' to disk: {:?}", model_id, path);
        
        // Create swap file
        let mut file = File::create(path)
            .with_context(|| "Failed to create swap file")?;
        
        // Write header (model ID length, model ID, size)
        let id_bytes = model_id.as_bytes();
        file.write_all(&(id_bytes.len() as u32).to_le_bytes())?;
        file.write_all(id_bytes)?;
        file.write_all(&state.size_bytes.to_le_bytes())?;
        
        // In a real implementation, write the actual weight data here
        // For now, just reserve the space
        file.set_len(state.size_bytes + 4 + 4 + id_bytes.len() as u64)?;
        
        let mut files = self.swap_files.lock().unwrap();
        files.insert(model_id.to_string(), file);
        
        let mut states = self.model_states.lock().unwrap();
        if let Some(s) = states.get_mut(model_id) {
            s.tier = MemoryTier::Disk;
            s.is_loaded = false;
            s.swap_path = Some(path.to_path_buf());
        }
        
        self.total_swapped_bytes.fetch_add(state.size_bytes, Ordering::Relaxed);
        
        Ok(())
    }

    /// Swap model from RAM back to VRAM.
    fn swap_from_ram(&self, model_id: &str) -> Result<()> {
        let mut states = self.model_states.lock().unwrap();
        if let Some(s) = states.get_mut(model_id) {
            s.tier = MemoryTier::Vram;
            s.is_loaded = true;
            tracing::info!("[SwapManager] Swapped '{}' back to VRAM", model_id);
        }
        Ok(())
    }

    /// Swap model from disk back to RAM/VRAM.
    fn swap_from_disk(&self, model_id: &str, path: &Path) -> Result<()> {
        let mut file = File::open(path)
            .with_context(|| "Failed to open swap file")?;
        
        // Read header
        let mut len_buf = [0u8; 4];
        file.read_exact(&mut len_buf)?;
        let id_len = u32::from_le_bytes(len_buf) as usize;
        
        let mut id_buf = vec![0u8; id_len];
        file.read_exact(&mut id_buf)?;
        let stored_id = String::from_utf8(id_buf)?;
        
        let mut size_buf = [0u8; 8];
        file.read_exact(&mut size_buf)?;
        let size = u64::from_le_bytes(size_buf);
        
        tracing::info!("[SwapManager] Loading '{}' from disk ({} bytes)", stored_id, size);
        
        let mut states = self.model_states.lock().unwrap();
        if let Some(s) = states.get_mut(model_id) {
            s.tier = MemoryTier::Ram; // Load to RAM first
            s.is_loaded = true;
        }
        
        Ok(())
    }

    /// Get current memory statistics.
    pub fn get_stats(&self) -> SwapStats {
        let states = self.model_states.lock().unwrap();
        
        let mut vram_bytes = 0u64;
        let mut ram_bytes = 0u64;
        let mut disk_bytes = 0u64;
        
        for state in states.values() {
            match state.tier {
                MemoryTier::Vram => vram_bytes += state.size_bytes,
                MemoryTier::Ram => ram_bytes += state.size_bytes,
                MemoryTier::Disk => disk_bytes += state.size_bytes,
            }
        }
        
        SwapStats {
            models_in_vram: states.values().filter(|s| s.tier == MemoryTier::Vram).count(),
            models_in_ram: states.values().filter(|s| s.tier == MemoryTier::Ram).count(),
            models_on_disk: states.values().filter(|s| s.tier == MemoryTier::Disk).count(),
            vram_bytes,
            ram_bytes,
            disk_bytes,
            total_swapped_bytes: self.total_swapped_bytes.load(Ordering::Relaxed),
        }
    }

    /// Clean up all swap files.
    pub fn cleanup(&self) -> Result<()> {
        let mut files = self.swap_files.lock().unwrap();
        files.clear();
        
        let mut maps = self.mmaps.lock().unwrap();
        maps.clear();
        
        // Remove swap directory contents
        if self.swap_dir.exists() {
            for entry in std::fs::read_dir(&self.swap_dir)? {
                if let Ok(entry) = entry {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        
        tracing::info!("[SwapManager] Cleanup complete");
        Ok(())
    }
}

/// Statistics about the swap manager state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapStats {
    /// Number of models in VRAM
    pub models_in_vram: usize,
    /// Number of models in RAM
    pub models_in_ram: usize,
    /// Number of models on disk
    pub models_on_disk: usize,
    /// Total bytes in VRAM
    pub vram_bytes: u64,
    /// Total bytes in RAM
    pub ram_bytes: u64,
    /// Total bytes on disk
    pub disk_bytes: u64,
    /// Total bytes swapped since startup
    pub total_swapped_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swap_decision() {
        let config = SwapConfig::default();
        let manager = MemorySwapManager::new(config).unwrap();
        
        // Low usage - keep in VRAM
        let decision = manager.analyze(50.0, 40.0);
        assert_eq!(decision, SwapDecision::KeepInVram);
        
        // High VRAM - move to RAM
        let decision = manager.analyze(90.0, 50.0);
        assert_eq!(decision, SwapDecision::MoveToRam);
        
        // Critical VRAM - unload
        let decision = manager.analyze(96.0, 50.0);
        assert_eq!(decision, SwapDecision::UnloadModel);
        
        // High RAM - unload
        let decision = manager.analyze(50.0, 95.0);
        assert_eq!(decision, SwapDecision::UnloadModel);
    }

    #[test]
    fn test_model_registration() {
        let config = SwapConfig::default();
        let manager = MemorySwapManager::new(config).unwrap();
        
        manager.register_model("test-model", 1024 * 1024 * 1024, MemoryTier::Vram);
        
        let stats = manager.get_stats();
        assert_eq!(stats.models_in_vram, 1);
        assert_eq!(stats.vram_bytes, 1024 * 1024 * 1024);
    }
}
