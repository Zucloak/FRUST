//! # Tool Types for Open Claw
//!
//! Defines the `ToolCall` and `ToolResponse` structs for parsing
//! LLM JSON requests and formatting responses.

use serde::{Deserialize, Serialize};

/// A tool call request from the LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// The name of the tool to call
    pub name: String,
    /// The arguments for the tool call (JSON object)
    #[serde(default)]
    pub arguments: serde_json::Value,
    /// Optional call ID for correlation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// The response from a tool execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResponse {
    /// The tool call ID this response corresponds to
    pub call_id: Option<String>,
    /// The tool name that was executed
    pub tool_name: String,
    /// Whether the tool call was successful
    pub success: bool,
    /// The result data (can be string, JSON object, etc.)
    #[serde(default)]
    pub result: serde_json::Value,
    /// Error message if not successful
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Error type for tool execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolError {
    pub tool_name: String,
    pub message: String,
    pub code: ToolErrorCode,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ToolErrorCode {
    /// Tool not found
    NotFound,
    /// Invalid arguments
    InvalidArguments,
    /// Permission denied
    PermissionDenied,
    /// Execution failed
    ExecutionFailed,
    /// Timeout
    Timeout,
    /// Resource not found (file, directory, etc.)
    ResourceNotFound,
}

// ============================================================================
// File System Tool Types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileReadArgs {
    pub path: String,
    #[serde(default)]
    pub encoding: Option<String>, // "utf-8", "binary" (base64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileWriteArgs {
    pub path: String,
    pub content: String,
    #[serde(default)]
    pub encoding: Option<String>, // "utf-8", "binary" (base64)
    #[serde(default)]
    pub append: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileDeleteArgs {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectoryListArgs {
    pub path: String,
    #[serde(default)]
    pub recursive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectoryCreateArgs {
    pub path: String,
    #[serde(default)]
    pub recursive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileInfo {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
    pub is_file: bool,
    pub size: u64,
    pub modified: Option<String>,
    pub readonly: bool,
}

// ============================================================================
// CLI Tool Types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliExecuteArgs {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default = "default_timeout")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
}

fn default_timeout() -> u64 {
    30000 // 30 seconds default
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliExecuteResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub success: bool,
    pub timed_out: bool,
}

// ============================================================================
// Vision/Motor Tool Types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenCaptureArgs {
    #[serde(default)]
    pub display_index: Option<usize>,
    #[serde(default)]
    pub format: Option<String>, // "png", "jpeg"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenCaptureResult {
    /// Base64 encoded image data
    pub image_base64: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MouseMoveArgs {
    pub x: i32,
    pub y: i32,
    #[serde(default)]
    pub absolute: bool, // true = absolute position, false = relative
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MouseClickArgs {
    #[serde(default)]
    pub button: MouseButton, // "left", "right", "middle"
    #[serde(default)]
    pub double: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MouseScrollArgs {
    /// Positive = scroll up, negative = scroll down
    pub delta: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardTypeArgs {
    pub text: String,
    #[serde(default)]
    pub delay_ms: Option<u64>, // delay between keystrokes
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardPressArgs {
    pub key: String,
    #[serde(default)]
    pub modifiers: Vec<String>, // "ctrl", "alt", "shift", "meta"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardHotkeyArgs {
    pub keys: Vec<String>, // e.g., ["ctrl", "shift", "s"]
}

// ============================================================================
// Tool Registry
// ============================================================================

/// Available tool names
pub const TOOL_FILE_READ: &str = "file_read";
pub const TOOL_FILE_WRITE: &str = "file_write";
pub const TOOL_FILE_DELETE: &str = "file_delete";
pub const TOOL_DIR_LIST: &str = "directory_list";
pub const TOOL_DIR_CREATE: &str = "directory_create";
pub const TOOL_CLI_EXECUTE: &str = "cli_execute";
pub const TOOL_SCREEN_CAPTURE: &str = "screen_capture";
pub const TOOL_MOUSE_MOVE: &str = "mouse_move";
pub const TOOL_MOUSE_CLICK: &str = "mouse_click";
pub const TOOL_MOUSE_SCROLL: &str = "mouse_scroll";
pub const TOOL_KEYBOARD_TYPE: &str = "keyboard_type";
pub const TOOL_KEYBOARD_PRESS: &str = "keyboard_press";
pub const TOOL_KEYBOARD_HOTKEY: &str = "keyboard_hotkey";

/// List of all available tools
pub const ALL_TOOLS: &[&str] = &[
    TOOL_FILE_READ,
    TOOL_FILE_WRITE,
    TOOL_FILE_DELETE,
    TOOL_DIR_LIST,
    TOOL_DIR_CREATE,
    TOOL_CLI_EXECUTE,
    TOOL_SCREEN_CAPTURE,
    TOOL_MOUSE_MOVE,
    TOOL_MOUSE_CLICK,
    TOOL_MOUSE_SCROLL,
    TOOL_KEYBOARD_TYPE,
    TOOL_KEYBOARD_PRESS,
    TOOL_KEYBOARD_HOTKEY,
];

/// Tool schema for LLM function calling
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value, // JSON Schema
}

impl ToolSchema {
    pub fn all_schemas() -> Vec<ToolSchema> {
        vec![
            // File System Tools
            ToolSchema {
                name: TOOL_FILE_READ.to_string(),
                description: "Read the contents of a file from the file system.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "The absolute path to the file to read"},
                        "encoding": {"type": "string", "enum": ["utf-8", "binary"], "default": "utf-8"}
                    },
                    "required": ["path"]
                }),
            },
            ToolSchema {
                name: TOOL_FILE_WRITE.to_string(),
                description: "Write content to a file on the file system. Can create new files or overwrite existing ones.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "The absolute path to the file to write"},
                        "content": {"type": "string", "description": "The content to write to the file"},
                        "encoding": {"type": "string", "enum": ["utf-8", "binary"], "default": "utf-8"},
                        "append": {"type": "boolean", "default": false, "description": "If true, append to file instead of overwriting"}
                    },
                    "required": ["path", "content"]
                }),
            },
            ToolSchema {
                name: TOOL_FILE_DELETE.to_string(),
                description: "Delete a file from the file system.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "The absolute path to the file to delete"}
                    },
                    "required": ["path"]
                }),
            },
            ToolSchema {
                name: TOOL_DIR_LIST.to_string(),
                description: "List the contents of a directory.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "The absolute path to the directory to list"},
                        "recursive": {"type": "boolean", "default": false, "description": "If true, list recursively"}
                    },
                    "required": ["path"]
                }),
            },
            ToolSchema {
                name: TOOL_DIR_CREATE.to_string(),
                description: "Create a new directory.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "The absolute path of the directory to create"},
                        "recursive": {"type": "boolean", "default": false, "description": "If true, create parent directories as needed"}
                    },
                    "required": ["path"]
                }),
            },
            // CLI Tool
            ToolSchema {
                name: TOOL_CLI_EXECUTE.to_string(),
                description: "Execute a terminal command. Use with caution as this has full system access.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "The command to execute"},
                        "args": {"type": "array", "items": {"type": "string"}, "description": "Command arguments"},
                        "cwd": {"type": "string", "description": "Working directory for the command"},
                        "timeout_ms": {"type": "integer", "default": 30000, "description": "Timeout in milliseconds"},
                        "env": {"type": "object", "description": "Environment variables to set"}
                    },
                    "required": ["command"]
                }),
            },
            // Vision/Motor Tools
            ToolSchema {
                name: TOOL_SCREEN_CAPTURE.to_string(),
                description: "Capture a screenshot of the current screen state.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "display_index": {"type": "integer", "description": "Display index to capture (default: primary)"},
                        "format": {"type": "string", "enum": ["png", "jpeg"], "default": "png"}
                    }
                }),
            },
            ToolSchema {
                name: TOOL_MOUSE_MOVE.to_string(),
                description: "Move the mouse cursor to a position.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer", "description": "X coordinate"},
                        "y": {"type": "integer", "description": "Y coordinate"},
                        "absolute": {"type": "boolean", "default": true, "description": "If true, move to absolute position; if false, move relative to current position"}
                    },
                    "required": ["x", "y"]
                }),
            },
            ToolSchema {
                name: TOOL_MOUSE_CLICK.to_string(),
                description: "Perform a mouse click.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                        "double": {"type": "boolean", "default": false, "description": "If true, perform a double-click"}
                    }
                }),
            },
            ToolSchema {
                name: TOOL_MOUSE_SCROLL.to_string(),
                description: "Scroll the mouse wheel.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "delta": {"type": "integer", "description": "Scroll amount (positive = up, negative = down)"}
                    },
                    "required": ["delta"]
                }),
            },
            ToolSchema {
                name: TOOL_KEYBOARD_TYPE.to_string(),
                description: "Type text using the keyboard.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The text to type"},
                        "delay_ms": {"type": "integer", "description": "Delay between keystrokes in milliseconds"}
                    },
                    "required": ["text"]
                }),
            },
            ToolSchema {
                name: TOOL_KEYBOARD_PRESS.to_string(),
                description: "Press a single key on the keyboard.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "The key to press (e.g., 'Enter', 'Escape', 'a')"},
                        "modifiers": {"type": "array", "items": {"type": "string"}, "description": "Modifier keys (ctrl, alt, shift, meta)"}
                    },
                    "required": ["key"]
                }),
            },
            ToolSchema {
                name: TOOL_KEYBOARD_HOTKEY.to_string(),
                description: "Press a keyboard hotkey combination.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "keys": {"type": "array", "items": {"type": "string"}, "description": "The keys to press together (e.g., ['ctrl', 's'])"}
                    },
                    "required": ["keys"]
                }),
            },
        ]
    }
}
