//! # FRUST Daemon Service
//!
//! A persistent background service that provides system-level control and monitoring.
//! Starts on OS boot and manages system resources for optimal AI inference performance.
//!
//! ## Features
//!
//! - **Agentic Daemon**: True AI autonomy - persistent background agent with trigger system
//! - **System Telemetry**: Real-time monitoring of CPU/GPU temps, RAM, VRAM usage
//! - **Self-Optimization**: Automatic model offloading when heavy apps are detected
//! - **Process Monitoring**: Track resource-intensive applications
//! - **mmap-Swap**: Intelligent memory management for model weights
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────┐
//! │                     FRUST DAEMON SERVICE                                 │
//! ├─────────────────────────────────────────────────────────────────────────┤
//! │                                                                         │
//! │  ┌───────────────────────────────────────────────────────────────────┐ │
//! │  │                    AGENTIC DAEMON (AI Autonomy)                    │ │
//! │  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐            │ │
//! │  │  │   Trigger   │───▶│    Agent    │───▶│     CCC     │            │ │
//! │  │  │   Listener  │    │    Loop     │    │   Compiler  │            │ │
//! │  │  └─────────────┘    └─────────────┘    └─────────────┘            │ │
//! │  │  Triggers: Hotkey | Socket | File Watcher | Timer | OS Events    │ │
//! │  └───────────────────────────────────────────────────────────────────┘ │
//! │                                                                         │
//! │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐              │
//! │  │   Telemetry   │  │   Process     │  │    Memory     │              │
//! │  │   Collector   │──│   Monitor     │──│    Manager    │              │
//! │  └───────────────┘  └───────────────┘  └───────────────┘              │
//! │          │                  │                  │                       │
//! │          v                  v                  v                       │
//! │  ┌─────────────────────────────────────────────────────┐              │
//! │  │              Self-Optimization Engine               │              │
//! │  │  • Heavy Game Detection → mmap-swap trigger         │              │
//! │  │  • Thermal Throttling → Reduce inference load       │              │
//! │  │  • Memory Pressure → Unload non-essential models    │              │
//! │  └─────────────────────────────────────────────────────┘              │
//! │                                                                         │
//! └─────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Daemon Mode
//!
//! The Agentic Daemon is the core of FRUST's autonomous operation:
//!
//! - **Persistent**: Runs in background even when UI is closed
//! - **Headless**: Can operate without any UI (system tray or completely hidden)
//! - **Trigger-based**: Wakes up on hotkeys, socket commands, file events, etc.
//! - **JIT-capable**: Can forge and execute native machine code via CCC

pub mod telemetry;
pub mod process_monitor;
pub mod memory_swap;
pub mod optimizer;
pub mod service;
pub mod agentic_daemon;

pub use telemetry::{SystemTelemetry, TelemetrySnapshot};
pub use process_monitor::{ProcessMonitor, ProcessInfo, ProcessCategory};
pub use memory_swap::{MemorySwapManager, SwapDecision, SwapAction};
pub use optimizer::{SelfOptimizer, OptimizationEvent};
pub use service::{DaemonService, DaemonConfig, DaemonState};

// Re-export Agentic Daemon types
pub use agentic_daemon::{
    AgenticDaemon, AgenticDaemonConfig, AgenticDaemonState, AgenticDaemonEvent,
    DaemonTrigger, DaemonStatus, AgentTask, TaskResult,
    TriggerListener, HotkeyListener, SocketListener, FileWatcherListener,
    FileEventType,
};
