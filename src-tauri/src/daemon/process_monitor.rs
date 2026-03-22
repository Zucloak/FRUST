//! # Process Monitor
//!
//! Monitors running processes to detect resource-intensive applications.
//! Used by the self-optimization engine to make intelligent decisions about
//! model offloading and resource allocation.

use std::collections::HashMap;
use std::time::{Duration, Instant};
use serde::{Deserialize, Serialize};
use sysinfo::{ProcessStatus, System};

/// Information about a running process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessInfo {
    /// Process ID
    pub pid: u32,
    /// Process name
    pub name: String,
    /// CPU usage percentage
    pub cpu_usage: f32,
    /// Memory usage in MB
    pub memory_mb: f64,
    /// Process category (Game, IDE, Browser, etc.)
    pub category: ProcessCategory,
    /// Whether this is a heavy resource consumer
    pub is_heavy: bool,
    /// Process path (if available)
    pub path: Option<String>,
}

/// Classification of process types for optimization decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProcessCategory {
    /// Video games (high GPU priority)
    Game,
    /// Development environments (moderate priority)
    IDE,
    /// Web browsers (variable priority)
    Browser,
    /// Video conferencing (high CPU priority)
    VideoConference,
    /// Media players (GPU priority)
    MediaPlayer,
    /// Creative software (GPU priority)
    Creative,
    /// System processes
    System,
    /// Background/daemon processes
    Background,
    /// Unknown type
    Unknown,
}

impl std::fmt::Display for ProcessCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProcessCategory::Game => write!(f, "GAME"),
            ProcessCategory::IDE => write!(f, "IDE"),
            ProcessCategory::Browser => write!(f, "BROWSER"),
            ProcessCategory::VideoConference => write!(f, "VIDEO_CONF"),
            ProcessCategory::MediaPlayer => write!(f, "MEDIA_PLAYER"),
            ProcessCategory::Creative => write!(f, "CREATIVE"),
            ProcessCategory::System => write!(f, "SYSTEM"),
            ProcessCategory::Background => write!(f, "BACKGROUND"),
            ProcessCategory::Unknown => write!(f, "UNKNOWN"),
        }
    }
}

/// Process monitor for tracking resource-intensive applications.
pub struct ProcessMonitor {
    /// sysinfo system handle
    sys: System,
    /// Last refresh timestamp
    last_refresh: Instant,
    /// Refresh interval
    refresh_interval: Duration,
    /// Known game executables
    game_processes: Vec<String>,
    /// Known IDE executables
    ide_processes: Vec<String>,
    /// Known browser executables
    browser_processes: Vec<String>,
    /// Known video conferencing apps
    video_conf_processes: Vec<String>,
    /// Known media players
    media_player_processes: Vec<String>,
    /// Known creative software
    creative_processes: Vec<String>,
    /// CPU usage threshold for "heavy" classification
    heavy_cpu_threshold: f32,
    /// Memory usage threshold for "heavy" classification (MB)
    heavy_memory_threshold_mb: f64,
    /// Cached process list
    cached_processes: Vec<ProcessInfo>,
}

impl ProcessMonitor {
    /// Create a new process monitor with default classifications.
    pub fn new() -> Self {
        Self {
            sys: System::new_all(),
            last_refresh: Instant::now(),
            refresh_interval: Duration::from_secs(2),
            game_processes: vec![
                "game".to_string(),
                "steam".to_string(),
                "epicgameslauncher".to_string(),
                "origin".to_string(),
                "uplay".to_string(),
                "battlenet".to_string(),
                "leagueclient".to_string(),
                "valorant".to_string(),
                "csgo".to_string(),
                "dota2".to_string(),
                "minecraft".to_string(),
                "fortnite".to_string(),
                "apex".to_string(),
                "overwatch".to_string(),
                "cyberpunk".to_string(),
                "witcher".to_string(),
                "eldenring".to_string(),
                "hogwarts".to_string(),
                "starfield".to_string(),
                "bg3".to_string(),
                "baldur".to_string(),
            ],
            ide_processes: vec![
                "code".to_string(),
                "vscode".to_string(),
                "cursor".to_string(),
                "idea".to_string(),
                "intellij".to_string(),
                "pycharm".to_string(),
                "clion".to_string(),
                "rider".to_string(),
                "goland".to_string(),
                "webstorm".to_string(),
                "sublime".to_string(),
                "atom".to_string(),
                "notepad++".to_string(),
                "vim".to_string(),
                "nvim".to_string(),
                "emacs".to_string(),
                "zed".to_string(),
            ],
            browser_processes: vec![
                "chrome".to_string(),
                "firefox".to_string(),
                "msedge".to_string(),
                "edge".to_string(),
                "safari".to_string(),
                "opera".to_string(),
                "brave".to_string(),
                "vivaldi".to_string(),
            ],
            video_conf_processes: vec![
                "zoom".to_string(),
                "teams".to_string(),
                "skype".to_string(),
                "discord".to_string(),
                "slack".to_string(),
                "webex".to_string(),
                "meet".to_string(),
                "obs".to_string(),
            ],
            media_player_processes: vec![
                "vlc".to_string(),
                "mpv".to_string(),
                "potplayer".to_string(),
                "mpc".to_string(),
                "itunes".to_string(),
                "spotify".to_string(),
                "music".to_string(),
            ],
            creative_processes: vec![
                "photoshop".to_string(),
                "premiere".to_string(),
                "aftereffects".to_string(),
                "illustrator".to_string(),
                "blender".to_string(),
                "maya".to_string(),
                "3dsmax".to_string(),
                "cinema4d".to_string(),
                "houdini".to_string(),
                "unreal".to_string(),
                "unity".to_string(),
                "davinci".to_string(),
                "lightroom".to_string(),
                "figma".to_string(),
            ],
            heavy_cpu_threshold: 20.0,
            heavy_memory_threshold_mb: 500.0,
            cached_processes: Vec::new(),
        }
    }

    /// Set custom thresholds for heavy process detection.
    pub fn with_thresholds(mut self, cpu: f32, memory_mb: f64) -> Self {
        self.heavy_cpu_threshold = cpu;
        self.heavy_memory_threshold_mb = memory_mb;
        self
    }

    /// Add a custom game process name.
    pub fn add_game_process(&mut self, name: &str) {
        self.game_processes.push(name.to_lowercase());
    }

    /// Refresh the process list.
    pub fn refresh(&mut self) {
        use sysinfo::ProcessesToUpdate;
        let now = Instant::now();
        if now.duration_since(self.last_refresh) >= self.refresh_interval {
            self.sys.refresh_processes(ProcessesToUpdate::All, true);
            self.last_refresh = now;
            self.cached_processes = self.build_process_list();
        }
    }

    /// Force refresh regardless of interval.
    pub fn force_refresh(&mut self) {
        use sysinfo::ProcessesToUpdate;
        self.sys.refresh_processes(ProcessesToUpdate::All, true);
        self.last_refresh = Instant::now();
        self.cached_processes = self.build_process_list();
    }

    /// Build the process list from sysinfo.
    fn build_process_list(&self) -> Vec<ProcessInfo> {
        self.sys
            .processes()
            .iter()
            .filter(|(_, proc)| {
                // Filter out idle processes
                proc.status() != ProcessStatus::Idle && !proc.name().is_empty()
            })
            .map(|(pid, proc)| {
                let name = proc.name().to_string_lossy().to_string();
                let name_lower = name.to_lowercase();
                
                let category = self.classify_process(&name_lower);
                let memory_mb = proc.memory() as f64 / 1024.0 / 1024.0;
                let cpu_usage = proc.cpu_usage();
                let is_heavy = cpu_usage > self.heavy_cpu_threshold 
                    || memory_mb > self.heavy_memory_threshold_mb;
                
                ProcessInfo {
                    pid: pid.as_u32(),
                    name: name.clone(),
                    cpu_usage,
                    memory_mb,
                    category,
                    is_heavy,
                    path: proc.exe().map(|p| p.to_string_lossy().to_string()),
                }
            })
            .filter(|p| p.is_heavy || p.category == ProcessCategory::Game)
            .collect()
    }

    /// Classify a process based on its name.
    fn classify_process(&self, name_lower: &str) -> ProcessCategory {
        // Check each category
        if self.game_processes.iter().any(|g| name_lower.contains(g)) {
            return ProcessCategory::Game;
        }
        if self.ide_processes.iter().any(|i| name_lower.contains(i)) {
            return ProcessCategory::IDE;
        }
        if self.browser_processes.iter().any(|b| name_lower.contains(b)) {
            return ProcessCategory::Browser;
        }
        if self.video_conf_processes.iter().any(|v| name_lower.contains(v)) {
            return ProcessCategory::VideoConference;
        }
        if self.media_player_processes.iter().any(|m| name_lower.contains(m)) {
            return ProcessCategory::MediaPlayer;
        }
        if self.creative_processes.iter().any(|c| name_lower.contains(c)) {
            return ProcessCategory::Creative;
        }
        
        // Check for system processes
        let system_keywords = ["system", "svchost", "services", "lsass", "csrss", "smss", "wininit"];
        if system_keywords.iter().any(|s| name_lower.contains(s)) {
            return ProcessCategory::System;
        }
        
        ProcessCategory::Unknown
    }

    /// Get all heavy processes.
    pub fn get_heavy_processes(&mut self) -> &[ProcessInfo] {
        self.refresh();
        &self.cached_processes
    }

    /// Check if a game is currently running.
    pub fn is_game_running(&mut self) -> bool {
        self.refresh();
        self.cached_processes
            .iter()
            .any(|p| p.category == ProcessCategory::Game)
    }

    /// Check if a video conference is active.
    pub fn is_video_conference_active(&mut self) -> bool {
        self.refresh();
        self.cached_processes
            .iter()
            .any(|p| p.category == ProcessCategory::VideoConference && p.is_heavy)
    }

    /// Get the most resource-intensive process.
    pub fn get_heaviest_process(&mut self) -> Option<ProcessInfo> {
        self.refresh();
        self.cached_processes
            .iter()
            .max_by(|a, b| {
                let a_score = a.cpu_usage + (a.memory_mb / 100.0) as f32;
                let b_score = b.cpu_usage + (b.memory_mb / 100.0) as f32;
                a_score.partial_cmp(&b_score).unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
    }

    /// Get processes by category.
    pub fn get_processes_by_category(&mut self, category: ProcessCategory) -> Vec<ProcessInfo> {
        self.refresh();
        self.cached_processes
            .iter()
            .filter(|p| p.category == category)
            .cloned()
            .collect()
    }

    /// Calculate total resource usage by category.
    pub fn get_category_resource_usage(&mut self, category: ProcessCategory) -> (f32, f64) {
        self.refresh();
        self.cached_processes
            .iter()
            .filter(|p| p.category == category)
            .fold((0.0_f32, 0.0_f64), |(cpu, mem), p| {
                (cpu + p.cpu_usage, mem + p.memory_mb)
            })
    }

    /// Get a summary of all running heavy processes.
    pub fn get_resource_summary(&mut self) -> ResourceSummary {
        self.refresh();
        
        let mut by_category: HashMap<ProcessCategory, (f32, f64)> = HashMap::new();
        
        for proc in &self.cached_processes {
            let entry = by_category.entry(proc.category).or_insert((0.0, 0.0));
            entry.0 += proc.cpu_usage;
            entry.1 += proc.memory_mb;
        }
        
        let total_cpu: f32 = self.cached_processes.iter().map(|p| p.cpu_usage).sum();
        let total_memory: f64 = self.cached_processes.iter().map(|p| p.memory_mb).sum();
        
        let game_running = self.cached_processes
            .iter()
            .any(|p| p.category == ProcessCategory::Game);
        let video_conf_active = self.cached_processes
            .iter()
            .any(|p| p.category == ProcessCategory::VideoConference && p.is_heavy);
        
        ResourceSummary {
            total_cpu_usage: total_cpu,
            total_memory_mb: total_memory,
            heavy_process_count: self.cached_processes.len(),
            game_running,
            video_conference_active: video_conf_active,
            by_category,
        }
    }
}

impl Default for ProcessMonitor {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of system resource usage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceSummary {
    /// Total CPU usage of all heavy processes
    pub total_cpu_usage: f32,
    /// Total memory usage of all heavy processes (MB)
    pub total_memory_mb: f64,
    /// Number of heavy processes
    pub heavy_process_count: usize,
    /// Whether a game is running
    pub game_running: bool,
    /// Whether a video conference is active
    pub video_conference_active: bool,
    /// Resource usage by category (cpu%, memory_mb)
    pub by_category: HashMap<ProcessCategory, (f32, f64)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_process_monitor_creation() {
        let monitor = ProcessMonitor::new();
        assert!(!monitor.game_processes.is_empty());
        assert!(!monitor.ide_processes.is_empty());
    }

    #[test]
    fn test_process_classification() {
        let monitor = ProcessMonitor::new();
        
        assert_eq!(monitor.classify_process("steam"), ProcessCategory::Game);
        assert_eq!(monitor.classify_process("code"), ProcessCategory::IDE);
        assert_eq!(monitor.classify_process("chrome"), ProcessCategory::Browser);
        assert_eq!(monitor.classify_process("zoom"), ProcessCategory::VideoConference);
        assert_eq!(monitor.classify_process("vlc"), ProcessCategory::MediaPlayer);
        assert_eq!(monitor.classify_process("photoshop"), ProcessCategory::Creative);
        assert_eq!(monitor.classify_process("unknown_process"), ProcessCategory::Unknown);
    }
}
