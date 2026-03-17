//! # System Statistics
//!
//! Queries RAM and (best-effort) VRAM usage via the `sysinfo` crate.
//! Streams DMS metrics (RAM pressure, sparsity savings, device map) to the UI.

use sysinfo::{MemoryRefreshKind, RefreshKind, System};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SystemStats {
    /// Used RAM in megabytes
    pub ram_used_mb:   f64,
    /// Total available RAM in megabytes
    pub ram_total_mb:  f64,
    /// Used VRAM in megabytes (0 if unavailable)
    pub vram_used_mb:  f64,
    /// Total VRAM in megabytes (0 if unavailable)
    pub vram_total_mb: f64,
    /// Estimated KV-cache RAM footprint in megabytes
    pub kv_cache_mb:   f64,
    /// RAM pressure as a percentage (0–100). >80% triggers aggressive pruning.
    pub ram_pressure_pct: f64,
    /// Estimated MB saved by KV-cache sparsification vs. unsparsified baseline.
    pub sparsity_savings_mb: f64,
    /// Number of transformer layers pinned to GPU
    pub gpu_layers: usize,
    /// Number of transformer layers on CPU
    pub cpu_layers: usize,
    /// Whether virtual layer paging is currently active
    pub paging_active: bool,
}

/// Sample current memory usage with DMS metrics.
pub fn sample_stats(
    kv_cache_mb: f64,
    sparsity_savings_mb: f64,
    gpu_layers: usize,
    cpu_layers: usize,
    paging_active: bool,
) -> SystemStats {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
    );
    sys.refresh_memory();

    let used  = sys.used_memory()  as f64 / 1024.0 / 1024.0;
    let total = sys.total_memory() as f64 / 1024.0 / 1024.0;
    let available = sys.available_memory() as f64 / 1024.0 / 1024.0;

    // RAM pressure: how full the system is (0–100%)
    let ram_pressure_pct = if total > 0.0 {
        ((total - available) / total * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    // Best-effort VRAM via nvidia-smi on Windows/Linux.
    let (vram_used, vram_total) = query_vram_mb();

    SystemStats {
        ram_used_mb:   used,
        ram_total_mb:  total,
        vram_used_mb:  vram_used,
        vram_total_mb: vram_total,
        kv_cache_mb,
        ram_pressure_pct,
        sparsity_savings_mb,
        gpu_layers,
        cpu_layers,
        paging_active,
    }
}

/// Try to read VRAM via `nvidia-smi --query-gpu=…` (Windows/Linux NVIDIA).
/// Returns `(used_mb, total_mb)`. Both are 0.0 if the query fails.
fn query_vram_mb() -> (f64, f64) {
    use std::process::Command;
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;

    // On Windows, hide the console window to prevent CMD popup
    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x08000000;

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd.output();

    match out {
        Ok(output) if output.status.success() => {
            let s = String::from_utf8_lossy(&output.stdout);
            let mut parts = s.trim().splitn(2, ',');
            let used  = parts.next().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let total = parts.next().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);
            (used, total)
        }
        _ => (0.0, 0.0),
    }
}
