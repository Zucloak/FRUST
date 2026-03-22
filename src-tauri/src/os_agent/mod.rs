//! # OS Agent - Agentic Tool Calling Backend
//!
//! OS-level tools for remote AI agent control:
//! - File System Agent: Read, write, list directories
//! - CLI Agent: Execute terminal commands
//! - Vision/Motor Agent: Screen capture, mouse/keyboard control

pub mod tools;
pub mod types;

pub use types::{ToolCall, ToolResponse, ToolError, ToolErrorCode, ToolSchema};
pub use tools::{ToolExecutor, FileSystemAgent, CliAgent, VisionMotorAgent, ToolRegistry};
