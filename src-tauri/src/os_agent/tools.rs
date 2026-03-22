//! # Tool Executors for Open Claw
//!
//! Implements the actual OS-level operations for the AI agent:
//! - File System Agent: read, write, delete, list directories
//! - CLI Agent: execute terminal commands
//! - Vision/Motor Agent: screen capture, mouse/keyboard control

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::Result;
use base64::{engine::general_purpose::STANDARD, Engine};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use tracing::info;
use xcap::Monitor;

use super::types::*;

// ============================================================================
// Tool Executor Trait
// ============================================================================

/// Trait for executing tool calls
pub trait ToolExecutor: Send + Sync {
    /// Execute a tool call and return the response
    fn execute(&self, call: ToolCall) -> ToolResponse;
    
    /// Get the schema for this tool
    fn schema(&self) -> ToolSchema;
    
    /// Get the tool name
    fn name(&self) -> &'static str;
}

// ============================================================================
// File System Agent
// ============================================================================

/// Agent for file system operations
pub struct FileSystemAgent {
    /// Allowed base directories (for sandboxing, optional)
    allowed_paths: Option<Vec<String>>,
}

impl FileSystemAgent {
    pub fn new() -> Self {
        Self { allowed_paths: None }
    }
    
    pub fn with_allowed_paths(allowed_paths: Vec<String>) -> Self {
        Self {
            allowed_paths: Some(allowed_paths),
        }
    }
    
    /// Check if a path is allowed (if sandboxing is enabled)
    fn is_path_allowed(&self, path: &str) -> bool {
        if let Some(allowed) = &self.allowed_paths {
            let path = Path::new(path);
            allowed.iter().any(|base| {
                let base_path = Path::new(base);
                path.starts_with(base_path) || path == base_path
            })
        } else {
            true
        }
    }
    
    /// Read a file
    pub fn file_read(&self, args: FileReadArgs) -> Result<String, ToolError> {
        if !self.is_path_allowed(&args.path) {
            return Err(ToolError {
                tool_name: TOOL_FILE_READ.to_string(),
                message: format!("Path '{}' is not in allowed directories", args.path),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let path = Path::new(&args.path);
        if !path.exists() {
            return Err(ToolError {
                tool_name: TOOL_FILE_READ.to_string(),
                message: format!("File '{}' does not exist", args.path),
                code: ToolErrorCode::ResourceNotFound,
            });
        }
        
        let encoding = args.encoding.as_deref().unwrap_or("utf-8");
        
        match encoding {
            "utf-8" => {
                fs::read_to_string(path).map_err(|e| ToolError {
                    tool_name: TOOL_FILE_READ.to_string(),
                    message: format!("Failed to read file: {}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })
            }
            "binary" => {
                let bytes = fs::read(path).map_err(|e| ToolError {
                    tool_name: TOOL_FILE_READ.to_string(),
                    message: format!("Failed to read file: {}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
                Ok(STANDARD.encode(&bytes))
            }
            _ => Err(ToolError {
                tool_name: TOOL_FILE_READ.to_string(),
                message: format!("Unsupported encoding: {}", encoding),
                code: ToolErrorCode::InvalidArguments,
            }),
        }
    }
    
    /// Write to a file
    pub fn file_write(&self, args: FileWriteArgs) -> Result<(), ToolError> {
        if !self.is_path_allowed(&args.path) {
            return Err(ToolError {
                tool_name: TOOL_FILE_WRITE.to_string(),
                message: format!("Path '{}' is not in allowed directories", args.path),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let path = Path::new(&args.path);
        
        // Create parent directories if needed
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| ToolError {
                    tool_name: TOOL_FILE_WRITE.to_string(),
                    message: format!("Failed to create parent directories: {}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
            }
        }
        
        let encoding = args.encoding.as_deref().unwrap_or("utf-8");
        
        match encoding {
            "utf-8" => {
                if args.append {
                    fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .and_then(|mut f| {
                            use std::io::Write;
                            write!(f, "{}", args.content)
                        })
                        .map_err(|e| ToolError {
                            tool_name: TOOL_FILE_WRITE.to_string(),
                            message: format!("Failed to write file: {}", e),
                            code: ToolErrorCode::ExecutionFailed,
                        })
                } else {
                    fs::write(path, &args.content).map_err(|e| ToolError {
                        tool_name: TOOL_FILE_WRITE.to_string(),
                        message: format!("Failed to write file: {}", e),
                        code: ToolErrorCode::ExecutionFailed,
                    })
                }
            }
            "binary" => {
                let bytes = STANDARD
                    .decode(&args.content)
                    .map_err(|e| ToolError {
                        tool_name: TOOL_FILE_WRITE.to_string(),
                        message: format!("Invalid base64 content: {}", e),
                        code: ToolErrorCode::InvalidArguments,
                    })?;
                
                if args.append {
                    fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .and_then(|mut f| {
                            use std::io::Write;
                            f.write_all(&bytes)
                        })
                        .map_err(|e| ToolError {
                            tool_name: TOOL_FILE_WRITE.to_string(),
                            message: format!("Failed to write file: {}", e),
                            code: ToolErrorCode::ExecutionFailed,
                        })
                } else {
                    fs::write(path, &bytes).map_err(|e| ToolError {
                        tool_name: TOOL_FILE_WRITE.to_string(),
                        message: format!("Failed to write file: {}", e),
                        code: ToolErrorCode::ExecutionFailed,
                    })
                }
            }
            _ => Err(ToolError {
                tool_name: TOOL_FILE_WRITE.to_string(),
                message: format!("Unsupported encoding: {}", encoding),
                code: ToolErrorCode::InvalidArguments,
            }),
        }
    }
    
    /// Delete a file
    pub fn file_delete(&self, args: FileDeleteArgs) -> Result<(), ToolError> {
        if !self.is_path_allowed(&args.path) {
            return Err(ToolError {
                tool_name: TOOL_FILE_DELETE.to_string(),
                message: format!("Path '{}' is not in allowed directories", args.path),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let path = Path::new(&args.path);
        
        if path.is_file() {
            fs::remove_file(path).map_err(|e| ToolError {
                tool_name: TOOL_FILE_DELETE.to_string(),
                message: format!("Failed to delete file: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })
        } else if path.is_dir() {
            fs::remove_dir_all(path).map_err(|e| ToolError {
                tool_name: TOOL_FILE_DELETE.to_string(),
                message: format!("Failed to delete directory: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })
        } else {
            Err(ToolError {
                tool_name: TOOL_FILE_DELETE.to_string(),
                message: format!("Path '{}' does not exist", args.path),
                code: ToolErrorCode::ResourceNotFound,
            })
        }
    }
    
    /// List directory contents
    pub fn directory_list(&self, args: DirectoryListArgs) -> Result<Vec<FileInfo>, ToolError> {
        if !self.is_path_allowed(&args.path) {
            return Err(ToolError {
                tool_name: TOOL_DIR_LIST.to_string(),
                message: format!("Path '{}' is not in allowed directories", args.path),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let path = Path::new(&args.path);
        
        if !path.exists() {
            return Err(ToolError {
                tool_name: TOOL_DIR_LIST.to_string(),
                message: format!("Directory '{}' does not exist", args.path),
                code: ToolErrorCode::ResourceNotFound,
            });
        }
        
        if !path.is_dir() {
            return Err(ToolError {
                tool_name: TOOL_DIR_LIST.to_string(),
                message: format!("Path '{}' is not a directory", args.path),
                code: ToolErrorCode::InvalidArguments,
            });
        }
        
        let mut results = Vec::new();
        self.list_dir_recursive(path, args.recursive, &mut results)?;
        
        Ok(results)
    }
    
    fn list_dir_recursive(
        &self,
        dir: &Path,
        recursive: bool,
        results: &mut Vec<FileInfo>,
    ) -> Result<(), ToolError> {
        let entries = fs::read_dir(dir).map_err(|e| ToolError {
            tool_name: TOOL_DIR_LIST.to_string(),
            message: format!("Failed to read directory: {}", e),
            code: ToolErrorCode::ExecutionFailed,
        })?;
        
        for entry in entries {
            let entry = entry.map_err(|e| ToolError {
                tool_name: TOOL_DIR_LIST.to_string(),
                message: format!("Failed to read entry: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })?;
            
            let path = entry.path();
            let metadata = entry.metadata().ok();
            
            let file_info = FileInfo {
                name: entry.file_name().to_string_lossy().to_string(),
                path: path.to_string_lossy().to_string(),
                is_dir: path.is_dir(),
                is_file: path.is_file(),
                size: metadata.as_ref().map(|m| m.len()).unwrap_or(0),
                modified: metadata
                    .as_ref()
                    .and_then(|m| m.modified().ok())
                    .map(|t| {
                        let datetime: chrono::DateTime<chrono::Utc> = t.into();
                        datetime.to_rfc3339()
                    }),
                readonly: metadata
                    .as_ref()
                    .map(|m| m.permissions().readonly())
                    .unwrap_or(false),
            };
            
            results.push(file_info);
            
            if recursive && path.is_dir() {
                self.list_dir_recursive(&path, true, results)?;
            }
        }
        
        Ok(())
    }
    
    /// Create a directory
    pub fn directory_create(&self, args: DirectoryCreateArgs) -> Result<(), ToolError> {
        if !self.is_path_allowed(&args.path) {
            return Err(ToolError {
                tool_name: TOOL_DIR_CREATE.to_string(),
                message: format!("Path '{}' is not in allowed directories", args.path),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let path = Path::new(&args.path);
        
        if args.recursive {
            fs::create_dir_all(path).map_err(|e| ToolError {
                tool_name: TOOL_DIR_CREATE.to_string(),
                message: format!("Failed to create directory: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })
        } else {
            fs::create_dir(path).map_err(|e| ToolError {
                tool_name: TOOL_DIR_CREATE.to_string(),
                message: format!("Failed to create directory: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })
        }
    }
}

impl Default for FileSystemAgent {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// CLI Agent
// ============================================================================

/// Agent for executing CLI commands
pub struct CliAgent {
    /// Default timeout in milliseconds
    default_timeout_ms: u64,
    /// Allowed commands (for sandboxing, optional)
    allowed_commands: Option<Vec<String>>,
}

impl CliAgent {
    pub fn new() -> Self {
        Self {
            default_timeout_ms: 30000,
            allowed_commands: None,
        }
    }
    
    pub fn with_allowed_commands(allowed_commands: Vec<String>) -> Self {
        Self {
            default_timeout_ms: 30000,
            allowed_commands: Some(allowed_commands),
        }
    }
    
    /// Check if a command is allowed
    fn is_command_allowed(&self, command: &str) -> bool {
        if let Some(allowed) = &self.allowed_commands {
            allowed.iter().any(|c| command == c || command.starts_with(&format!("{} ", c)))
        } else {
            true
        }
    }
    
    /// Execute a CLI command
    pub fn execute(&self, args: CliExecuteArgs) -> Result<CliExecuteResult, ToolError> {
        if !self.is_command_allowed(&args.command) {
            return Err(ToolError {
                tool_name: TOOL_CLI_EXECUTE.to_string(),
                message: format!("Command '{}' is not allowed", args.command),
                code: ToolErrorCode::PermissionDenied,
            });
        }
        
        let timeout_ms = if args.timeout_ms > 0 {
            args.timeout_ms
        } else {
            self.default_timeout_ms
        };
        
        info!("Executing command: {} {:?}", args.command, args.args);
        
        // Build the command
        let mut cmd = Command::new(&args.command);
        cmd.args(&args.args);
        
        // Set working directory
        if let Some(cwd) = &args.cwd {
            cmd.current_dir(cwd);
        }
        
        // Set environment variables
        for (key, value) in &args.env {
            cmd.env(key, value);
        }
        
        // Capture stdout and stderr
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        
        // Spawn the process
        let mut child = cmd.spawn().map_err(|e| ToolError {
            tool_name: TOOL_CLI_EXECUTE.to_string(),
            message: format!("Failed to spawn command: {}", e),
            code: ToolErrorCode::ExecutionFailed,
        })?;
        
        // Wait with timeout
        let timeout = Duration::from_millis(timeout_ms);
        let start = std::time::Instant::now();
        
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    // Process finished
                    let stdout = read_stdout_to_string(&mut child.stdout);
                    let stderr = read_stderr_to_string(&mut child.stderr);
                    
                    return Ok(CliExecuteResult {
                        stdout,
                        stderr,
                        exit_code: status.code(),
                        success: status.success(),
                        timed_out: false,
                    });
                }
                Ok(None) => {
                    // Still running, check timeout
                    if start.elapsed() > timeout {
                        // Kill the process
                        let _ = child.kill();
                        let _ = child.wait();
                        
                        let stdout = read_stdout_to_string(&mut child.stdout);
                        let stderr = read_stderr_to_string(&mut child.stderr);
                        
                        return Ok(CliExecuteResult {
                            stdout,
                            stderr,
                            exit_code: None,
                            success: false,
                            timed_out: true,
                        });
                    }
                    // Small sleep to avoid busy-waiting
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    return Err(ToolError {
                        tool_name: TOOL_CLI_EXECUTE.to_string(),
                        message: format!("Failed to wait for command: {}", e),
                        code: ToolErrorCode::ExecutionFailed,
                    });
                }
            }
        }
    }
}

impl Default for CliAgent {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper to read stdout to string
fn read_stdout_to_string(pipe: &mut Option<std::process::ChildStdout>) -> String {
    if let Some(ref mut stdout) = pipe {
        use std::io::Read;
        let mut buf = String::new();
        let _ = stdout.read_to_string(&mut buf);
        buf
    } else {
        String::new()
    }
}

/// Helper to read stderr to string
fn read_stderr_to_string(pipe: &mut Option<std::process::ChildStderr>) -> String {
    if let Some(ref mut stderr) = pipe {
        use std::io::Read;
        let mut buf = String::new();
        let _ = stderr.read_to_string(&mut buf);
        buf
    } else {
        String::new()
    }
}

// ============================================================================
// Vision/Motor Agent
// ============================================================================

/// Agent for screen capture and mouse/keyboard control
pub struct VisionMotorAgent {
    /// Cached enigo instance for input simulation
    enigo: std::sync::Mutex<Option<Enigo>>,
}

impl VisionMotorAgent {
    pub fn new() -> Self {
        Self {
            enigo: std::sync::Mutex::new(None),
        }
    }
    
    fn get_enigo(&self) -> Result<std::sync::MutexGuard<Option<Enigo>>, ToolError> {
        Ok(self.enigo.lock().unwrap())
    }
    
    fn create_enigo() -> Result<Enigo, ToolError> {
        Enigo::new(&Settings::default()).map_err(|e| ToolError {
            tool_name: "enigo".to_string(),
            message: format!("Failed to create Enigo instance: {:?}", e),
            code: ToolErrorCode::ExecutionFailed,
        })
    }
    
    /// Capture the screen
    pub fn screen_capture(&self, args: ScreenCaptureArgs) -> Result<ScreenCaptureResult, ToolError> {
        let monitors = Monitor::all().map_err(|e| ToolError {
            tool_name: TOOL_SCREEN_CAPTURE.to_string(),
            message: format!("Failed to get monitors: {}", e),
            code: ToolErrorCode::ExecutionFailed,
        })?;
        
        let monitor = if let Some(idx) = args.display_index {
            monitors.get(idx).ok_or_else(|| ToolError {
                tool_name: TOOL_SCREEN_CAPTURE.to_string(),
                message: format!("Monitor index {} out of range", idx),
                code: ToolErrorCode::InvalidArguments,
            })?
        } else {
            monitors.first().ok_or_else(|| ToolError {
                tool_name: TOOL_SCREEN_CAPTURE.to_string(),
                message: "No monitors found".to_string(),
                code: ToolErrorCode::ExecutionFailed,
            })?
        };
        
        let image = monitor.capture_image().map_err(|e| ToolError {
            tool_name: TOOL_SCREEN_CAPTURE.to_string(),
            message: format!("Failed to capture screen: {}", e),
            code: ToolErrorCode::ExecutionFailed,
        })?;
        
        let width = image.width();
        let height = image.height();
        
        // Convert to PNG
        let mut png_data = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png_data);
        image
            .write_with_encoder(encoder)
            .map_err(|e| ToolError {
                tool_name: TOOL_SCREEN_CAPTURE.to_string(),
                message: format!("Failed to encode image: {}", e),
                code: ToolErrorCode::ExecutionFailed,
            })?;
        
        let format = args.format.as_deref().unwrap_or("png").to_string();
        let image_base64 = STANDARD.encode(&png_data);
        
        Ok(ScreenCaptureResult {
            image_base64,
            width,
            height,
            format,
        })
    }
    
    /// Move the mouse
    pub fn mouse_move(&self, args: MouseMoveArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        let coord = if args.absolute {
            Coordinate::Abs
        } else {
            Coordinate::Rel
        };
        
        enigo
            .move_mouse(args.x, args.y, coord)
            .map_err(|e| ToolError {
                tool_name: TOOL_MOUSE_MOVE.to_string(),
                message: format!("Failed to move mouse: {:?}", e),
                code: ToolErrorCode::ExecutionFailed,
            })?;
        
        Ok(())
    }
    
    /// Click the mouse
    pub fn mouse_click(&self, args: MouseClickArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        let button = match args.button {
            MouseButton::Left => Button::Left,
            MouseButton::Right => Button::Right,
            MouseButton::Middle => Button::Middle,
        };
        
        if args.double {
            // Double click = two clicks
            enigo
                .button(button, Direction::Click)
                .map_err(|e| ToolError {
                    tool_name: TOOL_MOUSE_CLICK.to_string(),
                    message: format!("Failed to click mouse: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
            std::thread::sleep(Duration::from_millis(50));
            enigo
                .button(button, Direction::Click)
                .map_err(|e| ToolError {
                    tool_name: TOOL_MOUSE_CLICK.to_string(),
                    message: format!("Failed to click mouse: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        } else {
            enigo
                .button(button, Direction::Click)
                .map_err(|e| ToolError {
                    tool_name: TOOL_MOUSE_CLICK.to_string(),
                    message: format!("Failed to click mouse: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        Ok(())
    }
    
    /// Scroll the mouse wheel
    pub fn mouse_scroll(&self, args: MouseScrollArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        // Positive delta = scroll up, negative = scroll down
        let axis = Axis::Vertical;
        let amount = args.delta;
        
        enigo
            .scroll(amount, axis)
            .map_err(|e| ToolError {
                tool_name: TOOL_MOUSE_SCROLL.to_string(),
                message: format!("Failed to scroll: {:?}", e),
                code: ToolErrorCode::ExecutionFailed,
            })?;
        
        Ok(())
    }
    
    /// Type text on the keyboard
    pub fn keyboard_type(&self, args: KeyboardTypeArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        if let Some(delay_ms) = args.delay_ms {
            // Type with delay between keystrokes
            for c in args.text.chars() {
                enigo
                    .text(&c.to_string())
                    .map_err(|e| ToolError {
                        tool_name: TOOL_KEYBOARD_TYPE.to_string(),
                        message: format!("Failed to type text: {:?}", e),
                        code: ToolErrorCode::ExecutionFailed,
                    })?;
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
        } else {
            enigo
                .text(&args.text)
                .map_err(|e| ToolError {
                    tool_name: TOOL_KEYBOARD_TYPE.to_string(),
                    message: format!("Failed to type text: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        Ok(())
    }
    
    /// Press a single key
    pub fn keyboard_press(&self, args: KeyboardPressArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        let key = parse_key(&args.key)?;
        
        // Handle modifiers
        let modifiers: Vec<Key> = args
            .modifiers
            .iter()
            .filter_map(|m| parse_modifier(m))
            .collect();
        
        // Press modifiers
        for modifier in &modifiers {
            enigo
                .key(*modifier, Direction::Press)
                .map_err(|e| ToolError {
                    tool_name: TOOL_KEYBOARD_PRESS.to_string(),
                    message: format!("Failed to press modifier: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        // Press and release the main key
        enigo
            .key(key, Direction::Click)
            .map_err(|e| ToolError {
                tool_name: TOOL_KEYBOARD_PRESS.to_string(),
                message: format!("Failed to press key: {:?}", e),
                code: ToolErrorCode::ExecutionFailed,
            })?;
        
        // Release modifiers
        for modifier in &modifiers {
            enigo
                .key(*modifier, Direction::Release)
                .map_err(|e| ToolError {
                    tool_name: TOOL_KEYBOARD_PRESS.to_string(),
                    message: format!("Failed to release modifier: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        Ok(())
    }
    
    /// Press a keyboard hotkey (multiple keys at once)
    pub fn keyboard_hotkey(&self, args: KeyboardHotkeyArgs) -> Result<(), ToolError> {
        let mut enigo_guard = self.get_enigo()?;
        let enigo = enigo_guard.get_or_insert_with(|| Self::create_enigo().unwrap());
        
        let keys: Vec<Key> = args
            .keys
            .iter()
            .filter_map(|k| parse_key_or_modifier(k))
            .collect();
        
        if keys.is_empty() {
            return Err(ToolError {
                tool_name: TOOL_KEYBOARD_HOTKEY.to_string(),
                message: "No valid keys provided".to_string(),
                code: ToolErrorCode::InvalidArguments,
            });
        }
        
        // Press all keys
        for key in &keys {
            enigo
                .key(*key, Direction::Press)
                .map_err(|e| ToolError {
                    tool_name: TOOL_KEYBOARD_HOTKEY.to_string(),
                    message: format!("Failed to press key: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        // Release all keys (in reverse order)
        for key in keys.iter().rev() {
            enigo
                .key(*key, Direction::Release)
                .map_err(|e| ToolError {
                    tool_name: TOOL_KEYBOARD_HOTKEY.to_string(),
                    message: format!("Failed to release key: {:?}", e),
                    code: ToolErrorCode::ExecutionFailed,
                })?;
        }
        
        Ok(())
    }
}

impl Default for VisionMotorAgent {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse a key name to an enigo Key
fn parse_key(name: &str) -> Result<Key, ToolError> {
    let key = match name.to_lowercase().as_str() {
        // Letters
        "a" => Key::Unicode('a'),
        "b" => Key::Unicode('b'),
        "c" => Key::Unicode('c'),
        "d" => Key::Unicode('d'),
        "e" => Key::Unicode('e'),
        "f" => Key::Unicode('f'),
        "g" => Key::Unicode('g'),
        "h" => Key::Unicode('h'),
        "i" => Key::Unicode('i'),
        "j" => Key::Unicode('j'),
        "k" => Key::Unicode('k'),
        "l" => Key::Unicode('l'),
        "m" => Key::Unicode('m'),
        "n" => Key::Unicode('n'),
        "o" => Key::Unicode('o'),
        "p" => Key::Unicode('p'),
        "q" => Key::Unicode('q'),
        "r" => Key::Unicode('r'),
        "s" => Key::Unicode('s'),
        "t" => Key::Unicode('t'),
        "u" => Key::Unicode('u'),
        "v" => Key::Unicode('v'),
        "w" => Key::Unicode('w'),
        "x" => Key::Unicode('x'),
        "y" => Key::Unicode('y'),
        "z" => Key::Unicode('z'),
        // Numbers
        "0" => Key::Unicode('0'),
        "1" => Key::Unicode('1'),
        "2" => Key::Unicode('2'),
        "3" => Key::Unicode('3'),
        "4" => Key::Unicode('4'),
        "5" => Key::Unicode('5'),
        "6" => Key::Unicode('6'),
        "7" => Key::Unicode('7'),
        "8" => Key::Unicode('8'),
        "9" => Key::Unicode('9'),
        // Special keys
        "enter" | "return" => Key::Return,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "backspace" => Key::Backspace,
        "delete" => Key::Delete,
        "escape" | "esc" => Key::Escape,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" | "page_up" => Key::PageUp,
        "pagedown" | "page_down" => Key::PageDown,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        _ => {
            // Try as a single unicode character
            if name.len() == 1 {
                Key::Unicode(name.chars().next().unwrap())
            } else {
                return Err(ToolError {
                    tool_name: TOOL_KEYBOARD_PRESS.to_string(),
                    message: format!("Unknown key: {}", name),
                    code: ToolErrorCode::InvalidArguments,
                });
            }
        }
    };
    Ok(key)
}

/// Parse a modifier key name
fn parse_modifier(name: &str) -> Option<Key> {
    match name.to_lowercase().as_str() {
        "ctrl" | "control" => Some(Key::Control),
        "alt" => Some(Key::Alt),
        "shift" => Some(Key::Shift),
        "meta" | "win" | "cmd" | "command" => Some(Key::Meta),
        _ => None,
    }
}

/// Parse a key or modifier
fn parse_key_or_modifier(name: &str) -> Option<Key> {
    parse_modifier(name).or_else(|| parse_key(name).ok())
}

// ============================================================================
// Combined Tool Registry
// ============================================================================

/// Registry of all available tools
pub struct ToolRegistry {
    fs_agent: FileSystemAgent,
    cli_agent: CliAgent,
    vision_motor_agent: VisionMotorAgent,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            fs_agent: FileSystemAgent::new(),
            cli_agent: CliAgent::new(),
            vision_motor_agent: VisionMotorAgent::new(),
        }
    }
    
    /// Execute a tool call
    pub fn execute(&self, call: ToolCall) -> ToolResponse {
        let result = match call.name.as_str() {
            // File System Tools
            TOOL_FILE_READ => {
                self.execute_file_read(&call)
            }
            TOOL_FILE_WRITE => {
                self.execute_file_write(&call)
            }
            TOOL_FILE_DELETE => {
                self.execute_file_delete(&call)
            }
            TOOL_DIR_LIST => {
                self.execute_dir_list(&call)
            }
            TOOL_DIR_CREATE => {
                self.execute_dir_create(&call)
            }
            // CLI Tools
            TOOL_CLI_EXECUTE => {
                self.execute_cli(&call)
            }
            // Vision/Motor Tools
            TOOL_SCREEN_CAPTURE => {
                self.execute_screen_capture(&call)
            }
            TOOL_MOUSE_MOVE => {
                self.execute_mouse_move(&call)
            }
            TOOL_MOUSE_CLICK => {
                self.execute_mouse_click(&call)
            }
            TOOL_MOUSE_SCROLL => {
                self.execute_mouse_scroll(&call)
            }
            TOOL_KEYBOARD_TYPE => {
                self.execute_keyboard_type(&call)
            }
            TOOL_KEYBOARD_PRESS => {
                self.execute_keyboard_press(&call)
            }
            TOOL_KEYBOARD_HOTKEY => {
                self.execute_keyboard_hotkey(&call)
            }
            _ => {
                Err(ToolError {
                    tool_name: call.name.clone(),
                    message: format!("Unknown tool: {}", call.name),
                    code: ToolErrorCode::NotFound,
                })
            }
        };
        
        match result {
            Ok(value) => ToolResponse {
                call_id: call.id,
                tool_name: call.name,
                success: true,
                result: value,
                error: None,
            },
            Err(err) => ToolResponse {
                call_id: call.id,
                tool_name: call.name,
                success: false,
                result: serde_json::Value::Null,
                error: Some(err.message),
            },
        }
    }
    
    // File System Tool Implementations
    
    fn execute_file_read(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: FileReadArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_FILE_READ.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        let content = self.fs_agent.file_read(args)?;
        Ok(serde_json::json!({ "content": content }))
    }
    
    fn execute_file_write(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: FileWriteArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_FILE_WRITE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.fs_agent.file_write(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_file_delete(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: FileDeleteArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_FILE_DELETE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.fs_agent.file_delete(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_dir_list(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: DirectoryListArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_DIR_LIST.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        let entries = self.fs_agent.directory_list(args)?;
        Ok(serde_json::to_value(entries).unwrap_or(serde_json::Value::Null))
    }
    
    fn execute_dir_create(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: DirectoryCreateArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_DIR_CREATE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.fs_agent.directory_create(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    // CLI Tool Implementation
    
    fn execute_cli(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: CliExecuteArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_CLI_EXECUTE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        let result = self.cli_agent.execute(args)?;
        Ok(serde_json::to_value(result).unwrap_or(serde_json::Value::Null))
    }
    
    // Vision/Motor Tool Implementations
    
    fn execute_screen_capture(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: ScreenCaptureArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_SCREEN_CAPTURE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        let result = self.vision_motor_agent.screen_capture(args)?;
        Ok(serde_json::to_value(result).unwrap_or(serde_json::Value::Null))
    }
    
    fn execute_mouse_move(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: MouseMoveArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_MOUSE_MOVE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.mouse_move(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_mouse_click(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: MouseClickArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_MOUSE_CLICK.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.mouse_click(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_mouse_scroll(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: MouseScrollArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_MOUSE_SCROLL.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.mouse_scroll(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_keyboard_type(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: KeyboardTypeArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_KEYBOARD_TYPE.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.keyboard_type(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_keyboard_press(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: KeyboardPressArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_KEYBOARD_PRESS.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.keyboard_press(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    fn execute_keyboard_hotkey(&self, call: &ToolCall) -> Result<serde_json::Value, ToolError> {
        let args: KeyboardHotkeyArgs = serde_json::from_value(call.arguments.clone()).map_err(|e| {
            ToolError {
                tool_name: TOOL_KEYBOARD_HOTKEY.to_string(),
                message: format!("Invalid arguments: {}", e),
                code: ToolErrorCode::InvalidArguments,
            }
        })?;
        
        self.vision_motor_agent.keyboard_hotkey(args)?;
        Ok(serde_json::json!({ "success": true }))
    }
    
    /// Get all tool schemas for LLM function calling
    pub fn get_schemas() -> Vec<ToolSchema> {
        ToolSchema::all_schemas()
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;
    
    #[test]
    fn test_file_read_write() {
        let agent = FileSystemAgent::new();
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        let file_path_str = file_path.to_string_lossy().to_string();
        
        // Write
        let write_args = FileWriteArgs {
            path: file_path_str.clone(),
            content: "Hello, World!".to_string(),
            encoding: None,
            append: false,
        };
        agent.file_write(write_args).unwrap();
        
        // Read
        let read_args = FileReadArgs {
            path: file_path_str,
            encoding: None,
        };
        let content = agent.file_read(read_args).unwrap();
        assert_eq!(content, "Hello, World!");
    }
    
    #[test]
    fn test_directory_list() {
        let agent = FileSystemAgent::new();
        let dir = tempdir().unwrap();
        let dir_path = dir.path().to_string_lossy().to_string();
        
        // Create some files
        fs::write(dir.path().join("file1.txt"), "content1").unwrap();
        fs::write(dir.path().join("file2.txt"), "content2").unwrap();
        fs::create_dir(dir.path().join("subdir")).unwrap();
        
        let list_args = DirectoryListArgs {
            path: dir_path,
            recursive: false,
        };
        let entries = agent.directory_list(list_args).unwrap();
        
        assert_eq!(entries.len(), 3);
        assert!(entries.iter().any(|e| e.name == "file1.txt"));
        assert!(entries.iter().any(|e| e.name == "file2.txt"));
        assert!(entries.iter().any(|e| e.name == "subdir" && e.is_dir));
    }
    
    #[test]
    fn test_tool_registry_execute() {
        let registry = ToolRegistry::new();
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        let file_path_str = file_path.to_string_lossy().to_string();
        
        // Write via tool call
        let write_call = ToolCall {
            name: TOOL_FILE_WRITE.to_string(),
            arguments: serde_json::json!({
                "path": file_path_str,
                "content": "Test content"
            }),
            id: Some("test-1".to_string()),
        };
        let response = registry.execute(write_call);
        assert!(response.success);
        
        // Read via tool call
        let read_call = ToolCall {
            name: TOOL_FILE_READ.to_string(),
            arguments: serde_json::json!({
                "path": file_path_str
            }),
            id: Some("test-2".to_string()),
        };
        let response = registry.execute(read_call);
        assert!(response.success);
        assert_eq!(response.result["content"], "Test content");
    }
    
    #[test]
    fn test_unknown_tool() {
        let registry = ToolRegistry::new();
        let call = ToolCall {
            name: "unknown_tool".to_string(),
            arguments: serde_json::json!({}),
            id: None,
        };
        let response = registry.execute(call);
        assert!(!response.success);
        assert!(response.error.unwrap().contains("Unknown tool"));
    }
}
