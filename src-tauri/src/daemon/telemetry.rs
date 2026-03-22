//! # System Telemetry Collector
//!
//! Real-time monitoring of system resources including CPU, GPU, memory, and temperatures.
//! Provides the data foundation for the self-optimization engine.
//!
//! ## Platform Support
//!
//! - **Windows**: WMI for GPU temps, PDH for performance counters
//! - **Linux**: `/sys/class/hwmon` for temps, `/proc` for processes
//! - **macOS**: IOKit for hardware sensors

use std::time::{Duration, Instant};
use serde::{Deserialize, Serialize};
use sysinfo::System;

/// Snapshot of system state at a point in time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    /// Timestamp of the snapshot (Unix epoch millis)
    pub timestamp_ms: u64,
    /// CPU usage percentage (0-100)
    pub cpu_usage_percent: f32,
    /// CPU temperature in Celsius (if available)
    pub cpu_temp_c: Option<f32>,
    /// System RAM used in MB
    pub ram_used_mb: f64,
    /// System RAM total in MB
    pub ram_total_mb: f64,
    /// RAM usage percentage (0-100)
    pub ram_usage_percent: f32,
    /// GPU temperature in Celsius (if available)
    pub gpu_temp_c: Option<f32>,
    /// VRAM used in MB (if GPU present)
    pub vram_used_mb: Option<f64>,
    /// VRAM total in MB (if GPU present)
    pub vram_total_mb: Option<f64>,
    /// VRAM usage percentage (0-100)
    pub vram_usage_percent: Option<f32>,
    /// Number of running processes
    pub process_count: usize,
    /// System load average (1, 5, 15 min) - Unix only
    pub load_average: Option<(f64, f64, f64)>,
    /// Whether the system is under thermal throttling
    pub thermal_throttling: bool,
    /// Memory pressure level (Low, Medium, High, Critical)
    pub memory_pressure: MemoryPressure,
}

/// Memory pressure classification for optimization decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MemoryPressure {
    /// Plenty of memory available
    Low,
    /// Memory usage is moderate
    Medium,
    /// Memory usage is high, consider offloading
    High,
    /// Critical memory pressure, immediate action needed
    Critical,
    #[default]
    Unknown,
}

impl std::fmt::Display for MemoryPressure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryPressure::Low => write!(f, "LOW"),
            MemoryPressure::Medium => write!(f, "MEDIUM"),
            MemoryPressure::High => write!(f, "HIGH"),
            MemoryPressure::Critical => write!(f, "CRITICAL"),
            MemoryPressure::Unknown => write!(f, "UNKNOWN"),
        }
    }
}

/// System telemetry collector with caching for efficiency.
pub struct SystemTelemetry {
    /// sysinfo system handle
    sys: System,
    /// Last refresh timestamp
    last_refresh: Instant,
    /// Refresh interval
    refresh_interval: Duration,
    /// Cached GPU info (NVIDIA-specific)
    nvidia_smi_path: Option<String>,
    /// Historical snapshots for trend analysis
    history: Vec<TelemetrySnapshot>,
    /// Maximum history size
    max_history: usize,
}

impl SystemTelemetry {
    /// Create a new telemetry collector.
    pub fn new() -> Self {
        Self {
            sys: System::new_all(),
            last_refresh: Instant::now(),
            refresh_interval: Duration::from_millis(500),
            nvidia_smi_path: Self::find_nvidia_smi(),
            history: Vec::with_capacity(100),
            max_history: 100,
        }
    }

    /// Set the refresh interval for telemetry updates.
    pub fn with_refresh_interval(mut self, interval: Duration) -> Self {
        self.refresh_interval = interval;
        self
    }

    /// Find nvidia-smi executable path.
    fn find_nvidia_smi() -> Option<String> {
        // Common paths for nvidia-smi on Windows
        let common_paths = [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ];
        
        for path in &common_paths {
            if std::path::Path::new(path).exists() {
                return Some(path.to_string());
            }
        }
        
        // Try to find in PATH
        if let Ok(output) = std::process::Command::new("nvidia-smi")
            .arg("--version")
            .output()
        {
            if output.status.success() {
                return Some("nvidia-smi".to_string());
            }
        }
        
        None
    }

    /// Take a snapshot of current system state.
    pub fn snapshot(&mut self) -> TelemetrySnapshot {
        let now = Instant::now();
        
        // Refresh if enough time has passed
        if now.duration_since(self.last_refresh) >= self.refresh_interval {
            self.sys.refresh_all();
            self.last_refresh = now;
        }

        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        // CPU metrics
        let cpu_usage_percent = self.sys.global_cpu_usage();
        let cpu_temp_c = self.query_cpu_temp();
        
        // RAM metrics
        let ram_total_mb = self.sys.total_memory() as f64 / 1024.0 / 1024.0;
        let ram_used_mb = self.sys.used_memory() as f64 / 1024.0 / 1024.0;
        let ram_usage_percent = (ram_used_mb / ram_total_mb * 100.0) as f32;
        
        // GPU metrics
        let (gpu_temp_c, vram_used_mb, vram_total_mb) = self.query_gpu_metrics();
        let vram_usage_percent = match (vram_used_mb, vram_total_mb) {
            (Some(used), Some(total)) if total > 0.0 => Some((used / total * 100.0) as f32),
            _ => None,
        };

        // Process count
        let process_count = self.sys.processes().len();
        
        // Load average (Unix only)
        #[cfg(unix)]
        let load_average = {
            use std::fs;
            fs::read_to_string("/proc/loadavg")
                .ok()
                .and_then(|s| {
                    let parts: Vec<&str> = s.split_whitespace().take(3).collect();
                    if parts.len() == 3 {
                        Some((
                            parts[0].parse().ok()?,
                            parts[1].parse().ok()?,
                            parts[2].parse().ok()?,
                        ))
                    } else {
                        None
                    }
                })
        };
        #[cfg(not(unix))]
        let load_average = None;

        // Thermal throttling detection
        let thermal_throttling = cpu_temp_c.map_or(false, |t| t > 85.0)
            || gpu_temp_c.map_or(false, |t| t > 83.0);

        // Memory pressure classification
        let memory_pressure = Self::classify_memory_pressure(ram_usage_percent);

        let snapshot = TelemetrySnapshot {
            timestamp_ms,
            cpu_usage_percent,
            cpu_temp_c,
            ram_used_mb,
            ram_total_mb,
            ram_usage_percent,
            gpu_temp_c,
            vram_used_mb,
            vram_total_mb,
            vram_usage_percent,
            process_count,
            load_average,
            thermal_throttling,
            memory_pressure,
        };

        // Store in history
        self.history.push(snapshot.clone());
        if self.history.len() > self.max_history {
            self.history.remove(0);
        }

        snapshot
    }

    /// Classify memory pressure based on usage percentage.
    fn classify_memory_pressure(usage_percent: f32) -> MemoryPressure {
        match usage_percent {
            p if p < 60.0 => MemoryPressure::Low,
            p if p < 75.0 => MemoryPressure::Medium,
            p if p < 90.0 => MemoryPressure::High,
            _ => MemoryPressure::Critical,
        }
    }

    /// Query CPU temperature (platform-specific).
    fn query_cpu_temp(&self) -> Option<f32> {
        #[cfg(target_os = "windows")]
        {
            // On Windows, we'd typically use WMI or a library like `winapi`
            // For now, return None as this requires additional dependencies
            // In production, use `wmi` crate to query MSAcpi_ThermalZoneTemperature
            None
        }
        
        #[cfg(target_os = "linux")]
        {
            // Try to read from hwmon or coretemp
            use std::fs;
            let paths = [
                "/sys/class/hwmon/hwmon0/temp1_input",
                "/sys/class/thermal/thermal_zone0/temp",
            ];
            
            for path in &paths {
                if let Ok(content) = fs::read_to_string(path) {
                    if let Ok(millidegrees) = content.trim().parse::<f32>() {
                        return Some(millidegrees / 1000.0);
                    }
                }
            }
            None
        }
        
        #[cfg(target_os = "macos")]
        {
            // On macOS, use `sysctl` or IOKit
            // Requires additional crate like `os_info` or custom FFI
            None
        }
        
        #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
        None
    }

    /// Query GPU metrics via nvidia-smi (NVIDIA only).
    fn query_gpu_metrics(&self) -> (Option<f32>, Option<f64>, Option<f64>) {
        let nvidia_smi = match &self.nvidia_smi_path {
            Some(path) => path,
            None => return (None, None, None),
        };

        let output = match std::process::Command::new(nvidia_smi)
            .args([
                "--query-gpu=temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            Ok(o) => o,
            Err(_) => return (None, None, None),
        };

        if !output.status.success() {
            return (None, None, None);
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let parts: Vec<&str> = stdout.trim().split(',').collect();
        
        if parts.len() != 3 {
            return (None, None, None);
        }

        let temp = parts[0].trim().parse::<f32>().ok();
        let used_mb = parts[1].trim().parse::<f64>().ok();
        let total_mb = parts[2].trim().parse::<f64>().ok();

        (temp, used_mb, total_mb)
    }

    /// Get historical snapshots for trend analysis.
    pub fn history(&self) -> &[TelemetrySnapshot] {
        &self.history
    }

    /// Calculate average CPU usage over the last N snapshots.
    pub fn avg_cpu_usage(&self, n: usize) -> Option<f32> {
        let n = n.min(self.history.len());
        if n == 0 {
            return None;
        }
        
        let sum: f32 = self.history.iter().rev().take(n)
            .map(|s| s.cpu_usage_percent)
            .sum();
        Some(sum / n as f32)
    }

    /// Calculate average RAM usage over the last N snapshots.
    pub fn avg_ram_usage(&self, n: usize) -> Option<f32> {
        let n = n.min(self.history.len());
        if n == 0 {
            return None;
        }
        
        let sum: f32 = self.history.iter().rev().take(n)
            .map(|s| s.ram_usage_percent)
            .sum();
        Some(sum / n as f32)
    }

    /// Detect if system is under heavy load.
    pub fn is_under_heavy_load(&self) -> bool {
        let recent = self.history.iter().rev().take(5).collect::<Vec<_>>();
        if recent.len() < 3 {
            return false;
        }
        
        let avg_cpu: f32 = recent.iter().map(|s| s.cpu_usage_percent).sum::<f32>() / recent.len() as f32;
        let avg_ram: f32 = recent.iter().map(|s| s.ram_usage_percent).sum::<f32>() / recent.len() as f32;
        
        avg_cpu > 80.0 || avg_ram > 85.0
    }
}

impl Default for SystemTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_telemetry_snapshot() {
        let mut telemetry = SystemTelemetry::new();
        let snapshot = telemetry.snapshot();
        
        assert!(snapshot.ram_total_mb > 0.0);
        assert!(snapshot.ram_usage_percent >= 0.0 && snapshot.ram_usage_percent <= 100.0);
        assert!(snapshot.process_count > 0);
    }

    #[test]
    fn test_memory_pressure_classification() {
        assert_eq!(SystemTelemetry::classify_memory_pressure(30.0), MemoryPressure::Low);
        assert_eq!(SystemTelemetry::classify_memory_pressure(65.0), MemoryPressure::Medium);
        assert_eq!(SystemTelemetry::classify_memory_pressure(80.0), MemoryPressure::High);
        assert_eq!(SystemTelemetry::classify_memory_pressure(95.0), MemoryPressure::Critical);
    }
}
