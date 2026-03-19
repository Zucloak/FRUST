//! # The Swap Logic — mmap-based Model Hot-Swapping
//!
//! Uses `memmap2` for zero-copy model weight mapping to enable
//! near-instant model switching in VRAM.
//!
//! ## Zero-Copy Flow
//!
//! 1. Drop current model weights (releases VRAM/RAM)
//! 2. Fence the GPU (ensure all pending work completes)
//! 3. Memory-map the target GGUF file from disk
//! 4. Load model from the mmap'd region
//! 5. Ready for inference
//!
//! ## Memory Benefits
//!
//! - OS page cache handles the heavy lifting
//! - Only pages actually accessed are loaded into RAM
//! - Kernel can evict pages under memory pressure
//! - No explicit allocation needed for the model file

use std::path::{Path, PathBuf};
use anyhow::{Result, Context};
use tracing::{info, warn};

/// State of the swap process, emitted as events to the frontend.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum SwapState {
    /// Starting the swap process
    Initiating { target_model: String, form_name: String },
    /// Dropping current model
    DroppingCurrent,
    /// Fencing GPU memory
    FencingGpu,
    /// Memory-mapping target model file
    MappingFile { path: String, size_bytes: u64 },
    /// Loading model from mmap
    Loading { target_model: String },
    /// Swap complete, model ready
    Ready { model_id: String, form_name: String },
    /// Swap failed
    Failed { error: String },
}

/// Configuration for model file locations.
pub struct SwapConfig {
    /// Base directory for model cache (HF hub cache)
    pub cache_dir: PathBuf,
}

impl Default for SwapConfig {
    fn default() -> Self {
        let cache_dir = std::env::var("HF_HOME")
            .or_else(|_| std::env::var("HUGGINGFACE_HUB_CACHE"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                dirs_next::home_dir()
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".cache")
                    .join("huggingface")
                    .join("hub")
            });

        Self { cache_dir }
    }
}

/// Find the GGUF model file path for a given model ID.
///
/// Searches the HF cache directory structure:
/// `{cache_dir}/models--{org}--{name}/snapshots/{hash}/*.gguf`
pub fn find_model_path(config: &SwapConfig, model_id: &str) -> Result<PathBuf> {
    // Convert model_id like "qwen2.5-1.5b" to potential HF repo patterns
    // The actual repo name format in HF hub cache is: models--{org}--{name}
    let model_dir_pattern = format!("models--*{}*", model_id.replace('.', "*"));

    info!("[Swap] Looking for model '{}' in cache: {:?}", model_id, config.cache_dir);

    if !config.cache_dir.exists() {
        anyhow::bail!("Cache directory does not exist: {:?}", config.cache_dir);
    }

    // Search for matching model directories
    for entry in std::fs::read_dir(&config.cache_dir)
        .context("Failed to read cache directory")?
    {
        let entry = entry?;
        let dir_name = entry.file_name().to_string_lossy().to_string();

        if dir_name.to_lowercase().contains(&model_id.replace('.', "").to_lowercase()) {
            // Look for GGUF files in snapshots
            let snapshots_dir = entry.path().join("snapshots");
            if snapshots_dir.exists() {
                for snapshot in std::fs::read_dir(&snapshots_dir)? {
                    let snapshot = snapshot?;
                    if snapshot.path().is_dir() {
                        for file in std::fs::read_dir(snapshot.path())? {
                            let file = file?;
                            let fname = file.file_name().to_string_lossy().to_string();
                            if fname.ends_with(".gguf") {
                                info!("[Swap] Found GGUF file: {:?}", file.path());
                                return Ok(file.path());
                            }
                        }
                    }
                }
            }

            // Also check for safetensors or bin files
            let blobs_dir = entry.path().join("blobs");
            if blobs_dir.exists() {
                info!("[Swap] Found model blobs directory: {:?}", blobs_dir);
                // Return the model directory itself — the loading logic
                // can handle finding the right files
                return Ok(entry.path());
            }
        }
    }

    anyhow::bail!("Model '{}' not found in cache at {:?}", model_id, config.cache_dir)
}

/// Memory-map a model file for zero-copy access.
///
/// # Safety
///
/// The returned `Mmap` must not outlive the file it maps. The caller
/// is responsible for ensuring the file is not modified while mapped.
pub fn mmap_model_file(path: &Path) -> Result<memmap2::Mmap> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open model file: {:?}", path))?;

    let metadata = file.metadata()?;
    let size = metadata.len();

    info!(
        "[Swap] Memory-mapping model file: {:?} ({:.1} MB)",
        path,
        size as f64 / 1_048_576.0
    );

    // SAFETY: We trust the file is a valid model file and won't be modified
    // while mapped. The OS handles page faults and memory management.
    let mmap = unsafe {
        memmap2::MmapOptions::new()
            .map(&file)
            .with_context(|| format!("Failed to mmap model file: {:?}", path))?
    };

    // Advise the OS that we'll be reading sequentially
    #[cfg(unix)]
    {
        let _ = mmap.advise(memmap2::Advice::Sequential);
    }

    info!(
        "[Swap] Successfully mmap'd {:.1} MB",
        mmap.len() as f64 / 1_048_576.0
    );

    Ok(mmap)
}

/// Get the size of a model file without loading it.
pub fn model_file_size(path: &Path) -> Result<u64> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("Failed to stat model file: {:?}", path))?;
    Ok(metadata.len())
}

/// Estimate VRAM usage for a model based on file size and quantization.
pub fn estimate_vram_mb(file_size_bytes: u64) -> f64 {
    // GGUF models generally use slightly more VRAM than their file size
    // due to KV cache, activation memory, and metadata overhead.
    // Rule of thumb: VRAM ≈ file_size * 1.2
    (file_size_bytes as f64 / 1_048_576.0) * 1.2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swap_config_default() {
        let config = SwapConfig::default();
        assert!(config.cache_dir.to_string_lossy().contains("huggingface")
            || config.cache_dir.to_string_lossy().contains(".cache"));
    }

    #[test]
    fn test_estimate_vram() {
        // 1 GB file should estimate ~1.2 GB VRAM
        let estimate = estimate_vram_mb(1_073_741_824);
        assert!((estimate - 1228.8).abs() < 1.0);
    }

    #[test]
    fn test_swap_state_serialization() {
        let state = SwapState::Initiating {
            target_model: "qwen2.5-3b".to_string(),
            form_name: "Coder Form".to_string(),
        };
        let json = serde_json::to_string(&state).unwrap();
        assert!(json.contains("Initiating"));
        assert!(json.contains("qwen2.5-3b"));
    }
}
