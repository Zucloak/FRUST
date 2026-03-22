//! # FRUST Daemon Service
//!
//! A persistent background service that provides system-level control and monitoring.
//! Starts on OS boot and manages system resources for optimal AI inference performance.
//!
//! ## Features
//!
//! - **System Telemetry**: Real-time monitoring of CPU/GPU temps, RAM, VRAM usage
//! - **Self-Optimization**: Automatic model offloading when heavy apps are detected
//! - **Process Monitoring**: Track resource-intensive applications
//! - **mmap-Swap**: Intelligent memory management for model weights
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                     DAEMON SERVICE                          │
//! ├─────────────────────────────────────────────────────────────┤
//! │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
//! │  │   Telemetry   │  │   Process     │  │    Memory     │   │
//! │  │   Collector   │──│   Monitor     │──│    Manager    │   │
//! │  └───────────────┘  └───────────────┘  └───────────────┘   │
//! │          │                  │                  │            │
//! │          v                  v                  v            │
//! │  ┌─────────────────────────────────────────────────────┐   │
//! │  │              Self-Optimization Engine               │   │
//! │  │  • Heavy Game Detection → mmap-swap trigger         │   │
//! │  │  • Thermal Throttling → Reduce inference load       │   │
//! │  │  • Memory Pressure → Unload non-essential models    │   │
//! │  └─────────────────────────────────────────────────────┘   │
//! └─────────────────────────────────────────────────────────────┘
//! ```

pub mod telemetry;
pub mod process_monitor;
pub mod memory_swap;
pub mod optimizer;
pub mod service;

pub use telemetry::{SystemTelemetry, TelemetrySnapshot};
pub use process_monitor::{ProcessMonitor, ProcessInfo, ProcessCategory};
pub use memory_swap::{MemorySwapManager, SwapDecision, SwapAction};
pub use optimizer::{SelfOptimizer, OptimizationEvent};
pub use service::{DaemonService, DaemonConfig, DaemonState};
