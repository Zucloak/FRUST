//! CLI Manager - One-click management of AI CLI tools
//!
//! This module provides functionality to install, run, and manage various AI CLI tools
//! such as Claude Code, Gemini CLI (Easy LLM CLI), Open Code CLI, Aider, Continue CLI,
//! and Mentat CLI.

use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use tokio::sync::RwLock;
use serde::{Deserialize, Serialize};

/// Represents a CLI tool that can be managed
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliTool {
    /// Unique identifier for the CLI tool
    pub id: String,
    /// Display name
    pub name: String,
    /// Description of the tool
    pub description: String,
    /// Installation command (e.g., "npm install -g @anthropic-ai/claude-code")
    pub install_command: String,
    /// Command to run the CLI
    pub run_command: String,
    /// Binary name to check for installation (defaults to run_command if not set)
    #[serde(default)]
    pub binary_name: Option<String>,
    /// Arguments to pass when running
    pub default_args: Vec<String>,
    /// Whether the tool requires an API key
    pub requires_api_key: bool,
    /// Environment variable name for API key (if applicable)
    pub api_key_env_var: Option<String>,
    /// Category of the CLI tool
    pub category: CliCategory,
    /// Documentation URL
    pub docs_url: Option<String>,
    /// Whether the tool is installed
    #[serde(default)]
    pub installed: bool,
}

/// Category of CLI tool
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CliCategory {
    /// AI Coding Assistants (Claude Code, Aider, etc.)
    CodingAssistant,
    /// Multi-model/Local LLM support
    LocalLLM,
    /// Code completion/IDE integration
    IDEIntegration,
    /// General purpose AI CLI
    General,
}

/// Status of a running CLI process
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliProcessStatus {
    /// CLI tool ID
    pub cli_id: String,
    /// Whether the process is running
    pub running: bool,
    /// Process ID if running
    pub pid: Option<u32>,
    /// Port the CLI is listening on (if applicable)
    pub port: Option<u16>,
    /// Error message if failed
    pub error: Option<String>,
}

/// Default install path for CLI tools (D: drive)
#[cfg(target_os = "windows")]
const DEFAULT_INSTALL_PATH: &str = "D:\\cli-tools";

/// Default install path for CLI tools (Unix)
#[cfg(not(target_os = "windows"))]
const DEFAULT_INSTALL_PATH: &str = "/opt/cli-tools";

/// State for managing CLI tools
pub struct CliManagerState {
    /// Known CLI tools library
    tools: RwLock<HashMap<String, CliTool>>,
    /// Running processes
    processes: RwLock<HashMap<String, Child>>,
    /// API keys for tools that need them
    api_keys: RwLock<HashMap<String, String>>,
    /// Custom install path (defaults to D: drive on Windows)
    install_path: RwLock<String>,
}

impl CliManagerState {
    /// Create a new CLI manager state with predefined tools
    pub fn new() -> Self {
        let mut tools = HashMap::new();
        
        // Claude Code CLI
        tools.insert("claude-code".to_string(), CliTool {
            id: "claude-code".to_string(),
            name: "Claude Code".to_string(),
            description: "Anthropic's official CLI for Claude AI coding assistant".to_string(),
            install_command: "npm install -g @anthropic-ai/claude-code".to_string(),
            run_command: "claude".to_string(),
            binary_name: None,
            default_args: vec![],
            requires_api_key: true,
            api_key_env_var: Some("ANTHROPIC_API_KEY".to_string()),
            category: CliCategory::CodingAssistant,
            docs_url: Some("https://docs.anthropic.com/claude/docs/claude-code".to_string()),
            installed: false,
        });
        
        // Easy LLM CLI (Gemini CLI fork with local LLM support)
        tools.insert("easy-llm-cli".to_string(), CliTool {
            id: "easy-llm-cli".to_string(),
            name: "Easy LLM CLI".to_string(),
            description: "Fork of Gemini CLI with support for multiple local LLMs".to_string(),
            install_command: "npm install -g easy-llm-cli".to_string(),
            run_command: "easy-llm".to_string(),
            binary_name: Some("easy-llm".to_string()),
            default_args: vec!["--local".to_string()],
            requires_api_key: false,
            api_key_env_var: None,
            category: CliCategory::LocalLLM,
            docs_url: Some("https://github.com/easy-llm/cli".to_string()),
            installed: false,
        });
        
        // Gemini CLI (original)
        tools.insert("gemini-cli".to_string(), CliTool {
            id: "gemini-cli".to_string(),
            name: "Gemini CLI".to_string(),
            description: "Google's official CLI for Gemini AI".to_string(),
            install_command: "npm install -g @anthropic-ai/gemini-cli".to_string(),
            run_command: "gemini".to_string(),
            binary_name: None,
            default_args: vec![],
            requires_api_key: true,
            api_key_env_var: Some("GOOGLE_API_KEY".to_string()),
            category: CliCategory::CodingAssistant,
            docs_url: Some("https://ai.google.dev/gemini-api/docs".to_string()),
            installed: false,
        });
        
        // OpenCode AI CLI (the real one from opencode.ai)
        tools.insert("opencode".to_string(), CliTool {
            id: "opencode".to_string(),
            name: "OpenCode".to_string(),
            description: "Open-source AI coding assistant CLI with multi-model support".to_string(),
            install_command: "npm install -g opencode-ai".to_string(),
            run_command: "opencode".to_string(),
            binary_name: Some("opencode".to_string()),
            default_args: vec![],
            requires_api_key: false,
            api_key_env_var: None,
            category: CliCategory::LocalLLM,
            docs_url: Some("https://opencode.ai".to_string()),
            installed: false,
        });
        
        // Aider CLI
        tools.insert("aider".to_string(), CliTool {
            id: "aider".to_string(),
            name: "Aider".to_string(),
            description: "AI pair programming in your terminal with multiple model support".to_string(),
            install_command: "pip install aider-chat".to_string(),
            run_command: "aider".to_string(),
            binary_name: None,
            default_args: vec![],
            requires_api_key: true,
            api_key_env_var: Some("OPENAI_API_KEY".to_string()),
            category: CliCategory::CodingAssistant,
            docs_url: Some("https://aider.chat/".to_string()),
            installed: false,
        });
        
        // Continue CLI
        tools.insert("continue-cli".to_string(), CliTool {
            id: "continue-cli".to_string(),
            name: "Continue CLI".to_string(),
            description: "Continue.dev's CLI for AI-assisted development".to_string(),
            install_command: "npm install -g @continuedev/cli".to_string(),
            run_command: "continue".to_string(),
            binary_name: None,
            default_args: vec!["server".to_string()],
            requires_api_key: false,
            api_key_env_var: None,
            category: CliCategory::IDEIntegration,
            docs_url: Some("https://continue.dev/docs".to_string()),
            installed: false,
        });
        
        // Mentat CLI
        tools.insert("mentat".to_string(), CliTool {
            id: "mentat".to_string(),
            name: "Mentat".to_string(),
            description: "AI coding assistant that edits your code directly".to_string(),
            install_command: "npm install -g @abanteai/mentat".to_string(),
            run_command: "mentat".to_string(),
            binary_name: None,
            default_args: vec![],
            requires_api_key: true,
            api_key_env_var: Some("OPENAI_API_KEY".to_string()),
            category: CliCategory::CodingAssistant,
            docs_url: Some("https://mentat.ai/".to_string()),
            installed: false,
        });
        
        Self {
            tools: RwLock::new(tools),
            processes: RwLock::new(HashMap::new()),
            api_keys: RwLock::new(HashMap::new()),
            install_path: RwLock::new(DEFAULT_INSTALL_PATH.to_string()),
        }
    }
    
    /// Get all available CLI tools
    pub async fn get_tools(&self) -> Vec<CliTool> {
        let tools = self.tools.read().await;
        tools.values().cloned().collect()
    }
    
    /// Get a specific CLI tool by ID
    pub async fn get_tool(&self, id: &str) -> Option<CliTool> {
        let tools = self.tools.read().await;
        tools.get(id).cloned()
    }
    
    /// Check if a CLI tool is installed
    pub async fn check_installed(&self, id: &str) -> Result<bool, String> {
        let tools = self.tools.read().await;
        let tool = tools.get(id).ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        // Use binary_name if specified, otherwise use run_command
        let binary_name = tool.binary_name.as_ref().unwrap_or(&tool.run_command).clone();
        let run_cmd = tool.run_command.clone();
        
        // On Windows, check multiple locations
        #[cfg(target_os = "windows")]
        let installed = {
            let mut found = false;
            
            // Method 1: Try 'where' command (checks PATH)
            let where_cmd = format!("where {}", binary_name);
            tracing::info!("Checking if CLI '{}' is installed: {}", id, where_cmd);
            
            let check_result = Command::new("cmd")
                .args(["/C", &where_cmd])
                .output();
            
            if let Ok(output) = &check_result {
                if output.status.success() {
                    found = true;
                    tracing::info!(
                        "CLI '{}' found via where command: {}",
                        id,
                        String::from_utf8_lossy(&output.stdout).trim()
                    );
                }
            }
            
            // Method 2: If not found, check npm global prefix
            if !found {
                if let Ok(npm_prefix_output) = Command::new("cmd")
                    .args(["/C", "npm config get prefix"])
                    .output()
                {
                    if npm_prefix_output.status.success() {
                        let npm_prefix = String::from_utf8_lossy(&npm_prefix_output.stdout).trim().to_string();
                        if !npm_prefix.is_empty() && npm_prefix != "undefined" {
                            // Check for .cmd file in npm prefix
                            let cmd_path = format!(r"{}\{}.cmd", npm_prefix, binary_name);
                            tracing::info!("Checking npm prefix path: {}", cmd_path);
                            
                            if std::path::Path::new(&cmd_path).exists() {
                                found = true;
                                tracing::info!("CLI '{}' found at npm prefix: {}", id, cmd_path);
                            }
                        }
                    }
                }
            }
            
            // Method 3: Check common npm global locations
            if !found {
                // Get username from environment
                let username = std::env::var("USERNAME").unwrap_or_default();
                let common_paths = vec![
                    format!(r"D:\cli-tools\{}.cmd", binary_name),
                    format!(r"C:\Users\{}\AppData\Roaming\npm\{}.cmd", username, binary_name),
                    format!(r"C:\Users\{}\AppData\Local\npm\{}.cmd", username, binary_name),
                ];
                
                for path in common_paths {
                    tracing::info!("Checking common path: {}", path);
                    if std::path::Path::new(&path).exists() {
                        found = true;
                        tracing::info!("CLI '{}' found at common path: {}", id, path);
                        break;
                    }
                }
            }
            
            tracing::info!("CLI '{}' installed check result: {}", id, found);
            found
        };
        
        // On Unix-like systems, use 'which' command
        #[cfg(not(target_os = "windows"))]
        let installed = {
            let check_result = Command::new("which")
                .arg(&tool.run_command)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            
            match check_result {
                Ok(status) => status.success(),
                Err(_) => false,
            }
        };
        
        // Update the installed status
        drop(tools);
        let mut tools = self.tools.write().await;
        if let Some(t) = tools.get_mut(id) {
            t.installed = installed;
        }
        
        Ok(installed)
    }
    
    /// Install a CLI tool
    pub async fn install(&self, id: &str) -> Result<String, String> {
        let tool = self.get_tool(id).await.ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        tracing::info!("Installing CLI tool: {} ({})", tool.name, tool.install_command);
        
        // On Windows, we need to run through a shell to resolve PATH properly
        #[cfg(target_os = "windows")]
        let output = {
            Command::new("cmd")
                .args(["/C", &tool.install_command])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .map_err(|e| format!("Failed to run install command: {}", e))?
        };
        
        // On Unix-like systems, use sh -c
        #[cfg(not(target_os = "windows"))]
        let output = {
            let parts: Vec<&str> = tool.install_command.split_whitespace().collect();
            if parts.is_empty() {
                return Err("Invalid install command".to_string());
            }
            Command::new(parts[0])
                .args(&parts[1..])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .map_err(|e| format!("Failed to run install command: {}", e))?
        };
        
        if output.status.success() {
            // Verify installation by checking if binary is now available
            // This also updates the installed status in the tools map
            drop(tool); // Drop the borrowed tool before calling check_installed
            
            // Small delay to allow npm to finish writing
            tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
            
            let is_installed = self.check_installed(id).await?;
            
            if is_installed {
                Ok(format!("Successfully installed {}", id))
            } else {
                // Installation command succeeded but binary not found
                // This can happen with some npm packages that have different binary names
                // Force update the installed status anyway
                let mut tools = self.tools.write().await;
                if let Some(t) = tools.get_mut(id) {
                    t.installed = true;
                }
                Ok(format!("Installation completed for {}. If the tool doesn't work, try restarting the app.", id))
            }
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            tracing::error!("Installation failed for {}: {} {}", id, stderr, stdout);
            Err(format!("Installation failed: {} {}", stderr, stdout))
        }
    }
    
    /// Start a CLI tool
    pub async fn start(&self, id: &str, port: Option<u16>) -> Result<CliProcessStatus, String> {
        let tool = self.get_tool(id).await.ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        // Check if already running
        {
            let processes = self.processes.read().await;
            if processes.contains_key(id) {
                return Ok(CliProcessStatus {
                    cli_id: id.to_string(),
                    running: true,
                    pid: None,
                    port,
                    error: Some("Already running".to_string()),
                });
            }
        }
        
        // Check if installed
        if !self.check_installed(id).await? {
            return Err(format!("{} is not installed. Please install it first.", tool.name));
        }
        
        // Find the actual binary path on Windows
        #[cfg(target_os = "windows")]
        let binary_path = {
            // Get the binary name to look for
            let binary_name = tool.binary_name.as_ref().unwrap_or(&tool.run_command);
            
            // Try to find the binary in PATH using where command
            let where_output = Command::new("where")
                .arg(binary_name)
                .output();
            
            let binary_path = match where_output {
                Ok(output) if output.status.success() => {
                    let path = String::from_utf8_lossy(&output.stdout);
                    let path = path.lines().next().unwrap_or(binary_name).trim().to_string();
                    tracing::info!("Found binary '{}' at: {}", binary_name, path);
                    path
                }
                _ => {
                    // If where fails, try common npm paths
                    let npm_prefix = if let Ok(npm_output) = Command::new("cmd")
                        .args(["/C", "npm config get prefix"])
                        .output()
                    {
                        if npm_output.status.success() {
                            let prefix = String::from_utf8_lossy(&npm_output.stdout).trim().to_string();
                            if !prefix.is_empty() && prefix != "undefined" {
                                Some(std::path::PathBuf::from(prefix))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    
                    let binary_with_ext = format!("{}.cmd", binary_name);
                    let mut found_path = binary_name.to_string();
                    
                    if let Some(prefix) = npm_prefix {
                        let possible_paths = vec![
                            prefix.join(&binary_with_ext),
                            prefix.join(binary_name),
                        ];
                        for p in possible_paths {
                            if p.exists() {
                                found_path = p.to_string_lossy().to_string();
                                tracing::info!("Found binary at: {}", found_path);
                                break;
                            }
                        }
                    }
                    found_path
                }
            };
            binary_path
        };
        
        // Build the full command string
        #[cfg(target_os = "windows")]
        let full_cmd = {
            let mut cmd = binary_path.clone();
            for arg in &tool.default_args {
                cmd.push(' ');
                cmd.push_str(arg);
            }
            if let Some(p) = port {
                cmd.push_str(&format!(" --port {}", p));
            }
            cmd
        };
        
        #[cfg(not(target_os = "windows"))]
        let full_cmd = {
            let mut cmd = tool.run_command.clone();
            for arg in &tool.default_args {
                cmd.push(' ');
                cmd.push_str(arg);
            }
            if let Some(p) = port {
                cmd.push_str(&format!(" --port {}", p));
            }
            cmd
        };
        
        // Set API key if required
        let api_key_value = if tool.requires_api_key {
            let api_keys = self.api_keys.read().await;
            if let Some(key) = api_keys.get(id) {
                Some(key.clone())
            } else if let Some(env_var) = &tool.api_key_env_var {
                // Try to get from environment
                match std::env::var(env_var) {
                    Ok(val) => Some(val),
                    Err(_) => return Err(format!("API key required. Set {} environment variable or configure in settings.", env_var)),
                }
            } else {
                None
            }
        } else {
            None
        };
        
        // On Windows, open CLI in a new visible terminal window
        #[cfg(target_os = "windows")]
        let child = {
            // Use `start` command to open in a new window
            // The first quoted string after 'start' is the window title
            // We need to pass arguments separately to avoid quoting issues
            let window_title = format!("{} CLI", tool.name);
            
            // Use start command: start "Title" cmd /K command
            // Pass each argument separately to Command
            tracing::info!("Starting CLI '{}' with command: {}", tool.name, full_cmd);
            
            let mut cmd = Command::new("cmd");
            cmd.args(["/C", "start", &window_title, "cmd", "/K", &full_cmd]);
            if let Some(ref key) = api_key_value {
                if let Some(env_var) = &tool.api_key_env_var {
                    cmd.env(env_var, key);
                }
            }
            cmd.stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to start {}: {}", tool.name, e))?
        };
        
        // On Unix-like systems, use the command directly
        #[cfg(not(target_os = "windows"))]
        let child = {
            let mut cmd = Command::new(&tool.run_command);
            cmd.args(&tool.default_args);
            if let Some(p) = port {
                cmd.arg("--port").arg(p.to_string());
            }
            if let Some(ref key) = api_key_value {
                if let Some(env_var) = &tool.api_key_env_var {
                    cmd.env(env_var, key);
                }
            }
            cmd.stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to start {}: {}", tool.name, e))?
        };
        
        let pid = child.id();
        
        // Store the process
        {
            let mut processes = self.processes.write().await;
            processes.insert(id.to_string(), child);
        }
        
        tracing::info!("Started CLI tool: {} (PID: {})", tool.name, pid);
        
        Ok(CliProcessStatus {
            cli_id: id.to_string(),
            running: true,
            pid: Some(pid),
            port,
            error: None,
        })
    }
    
    /// Stop a CLI tool and all related processes
    pub async fn stop(&self, id: &str) -> Result<CliProcessStatus, String> {
        let tool = self.get_tool(id).await.ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        // Get the binary name to kill
        let binary_name = tool.binary_name.as_ref().unwrap_or(&tool.run_command).clone();
        let window_title = format!("{} CLI", tool.name);
        
        // Remove from our tracked processes
        let mut processes = self.processes.write().await;
        let _ = processes.remove(id);
        drop(processes); // Release the lock
        
        // On Windows, kill ALL processes with the binary name using taskkill
        // This handles the case where multiple instances were started
        #[cfg(target_os = "windows")]
        {
            // First, kill the CMD window by its exact title
            // The window title is set when we start the CLI: start "Title" cmd /K command
            let cmd_window_kill = Command::new("taskkill")
                .args(["/F", "/FI", &format!("WINDOWTITLE eq {}", window_title)])
                .output();
            
            match &cmd_window_kill {
                Ok(output) => {
                    if output.status.success() {
                        tracing::info!("Killed CMD window '{}' via taskkill", window_title);
                    } else {
                        let stdout = String::from_utf8_lossy(&output.stdout);
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        tracing::debug!("CMD window kill output: {} {}", stdout, stderr);
                    }
                }
                Err(e) => {
                    tracing::warn!("Failed to kill CMD window: {}", e);
                }
            }
            
            // Also try to kill by partial window title match (in case of variations)
            let partial_kill = Command::new("taskkill")
                .args(["/F", "/FI", &format!("WINDOWTITLE eq {}*", tool.name)])
                .output();
            
            if let Ok(output) = &partial_kill {
                if output.status.success() {
                    tracing::debug!("Also killed windows matching '{}*'", tool.name);
                }
            }
            
            // Use taskkill to forcefully terminate all instances of the binary
            let taskkill_output = Command::new("taskkill")
                .args(["/F", "/IM", &format!("{}.exe", binary_name)])
                .output();
            
            match taskkill_output {
                Ok(output) => {
                    if output.status.success() {
                        tracing::info!("Killed all {} processes via taskkill", binary_name);
                    } else {
                        // Process might not exist, which is fine
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        tracing::debug!("taskkill output: {}", stderr);
                    }
                }
                Err(e) => {
                    tracing::warn!("Failed to run taskkill: {}", e);
                }
            }
            
            // Also kill any node.exe processes that might be running the CLI (for npm-based CLIs)
            if binary_name != "node" {
                // Check if this is an npm package by looking for .cmd extension
                let npm_cmd_path = format!("{}\\{}.cmd",
                    std::env::var("APPDATA").unwrap_or_default().replace("\\", "\\\\"),
                    binary_name
                );
                
                // Try to find and kill node processes running this specific CLI
                // Using wmic to find processes by command line
                let wmic_output = Command::new("wmic")
                    .args(["process", "where", &format!("commandline like '%{}%'", binary_name), "delete"])
                    .output();
                
                if let Ok(output) = wmic_output {
                    if output.status.success() {
                        tracing::debug!("Killed node processes for {}", binary_name);
                    }
                }
            }
        }
        
        // On Unix-like systems, kill by process name
        #[cfg(not(target_os = "windows"))]
        {
            let _ = Command::new("pkill")
                .arg(&binary_name)
                .output();
        }
        
        tracing::info!("Stopped CLI tool: {} (and all related processes)", tool.name);
        
        Ok(CliProcessStatus {
            cli_id: id.to_string(),
            running: false,
            pid: None,
            port: None,
            error: None,
        })
    }
    
    /// Get status of a CLI tool
    pub async fn get_status(&self, id: &str) -> Result<CliProcessStatus, String> {
        let _tool = self.get_tool(id).await.ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        let processes = self.processes.read().await;
        
        if let Some(child) = processes.get(id) {
            Ok(CliProcessStatus {
                cli_id: id.to_string(),
                running: true,
                pid: Some(child.id()),
                port: None,
                error: None,
            })
        } else {
            Ok(CliProcessStatus {
                cli_id: id.to_string(),
                running: false,
                pid: None,
                port: None,
                error: None,
            })
        }
    }
    
    /// Get status of all CLI tools
    pub async fn get_all_status(&self) -> Vec<CliProcessStatus> {
        let tools = self.tools.read().await;
        let processes = self.processes.read().await;
        
        tools.keys().map(|id| {
            if let Some(child) = processes.get(id) {
                CliProcessStatus {
                    cli_id: id.clone(),
                    running: true,
                    pid: Some(child.id()),
                    port: None,
                    error: None,
                }
            } else {
                CliProcessStatus {
                    cli_id: id.clone(),
                    running: false,
                    pid: None,
                    port: None,
                    error: None,
                }
            }
        }).collect()
    }
    
    /// Check installed status for all CLI tools
    pub async fn check_all_installed(&self) -> Vec<(String, bool)> {
        let tools = self.tools.read().await;
        let ids: Vec<String> = tools.keys().cloned().collect();
        drop(tools);
        
        let mut results = Vec::new();
        for id in ids {
            // We need to check each one individually since check_installed updates the tool
            if let Ok(installed) = self.check_installed(&id).await {
                results.push((id, installed));
            }
        }
        results
    }
    
    /// Set API key for a CLI tool
    pub async fn set_api_key(&self, id: &str, key: &str) -> Result<(), String> {
        let tool = self.get_tool(id).await.ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        
        if !tool.requires_api_key {
            return Err(format!("{} does not require an API key", tool.name));
        }
        
        let mut api_keys = self.api_keys.write().await;
        api_keys.insert(id.to_string(), key.to_string());
        
        tracing::info!("Set API key for {}", tool.name);
        Ok(())
    }
    
    /// Get API key for a CLI tool (masked)
    pub async fn get_api_key_masked(&self, id: &str) -> Option<String> {
        let api_keys = self.api_keys.read().await;
        api_keys.get(id).map(|k| {
            if k.len() > 8 {
                format!("{}...{}", &k[..4], &k[k.len()-4..])
            } else {
                "****".to_string()
            }
        })
    }
    
    /// Add a custom CLI tool
    pub async fn add_custom_tool(&self, tool: CliTool) -> Result<(), String> {
        let mut tools = self.tools.write().await;
        
        if tools.contains_key(&tool.id) {
            return Err(format!("CLI tool with ID '{}' already exists", tool.id));
        }
        
        tools.insert(tool.id.clone(), tool);
        Ok(())
    }
    
    /// Remove a custom CLI tool
    pub async fn remove_custom_tool(&self, id: &str) -> Result<(), String> {
        let mut tools = self.tools.write().await;
        
        // Don't allow removing predefined tools
        let predefined = vec!["claude-code", "easy-llm-cli", "gemini-cli", "open-code-cli", "aider", "continue-cli", "mentat"];
        if predefined.contains(&id) {
            return Err("Cannot remove predefined CLI tools".to_string());
        }
        
        tools.remove(id).ok_or_else(|| format!("CLI tool '{}' not found", id))?;
        Ok(())
    }
}

impl Default for CliManagerState {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tauri Commands ─────────────────────────────────────────────────────────────

/// Get all available CLI tools
#[tauri::command]
pub async fn cli_get_tools(state: tauri::State<'_, Arc<CliManagerState>>) -> Result<Vec<CliTool>, String> {
    Ok(state.get_tools().await)
}

/// Get a specific CLI tool
#[tauri::command]
pub async fn cli_get_tool(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<Option<CliTool>, String> {
    Ok(state.get_tool(&id).await)
}

/// Check if a CLI tool is installed
#[tauri::command]
pub async fn cli_check_installed(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<bool, String> {
    state.check_installed(&id).await
}

/// Install a CLI tool
#[tauri::command]
pub async fn cli_install(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<String, String> {
    state.install(&id).await
}

/// Start a CLI tool
#[tauri::command]
pub async fn cli_start(
    id: String,
    port: Option<u16>,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<CliProcessStatus, String> {
    state.start(&id, port).await
}

/// Stop a CLI tool
#[tauri::command]
pub async fn cli_stop(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<CliProcessStatus, String> {
    state.stop(&id).await
}

/// Get status of a CLI tool
#[tauri::command]
pub async fn cli_get_status(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<CliProcessStatus, String> {
    state.get_status(&id).await
}

/// Get status of all CLI tools
#[tauri::command]
pub async fn cli_get_all_status(
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<Vec<CliProcessStatus>, String> {
    Ok(state.get_all_status().await)
}

/// Check installed status for all CLI tools
#[tauri::command]
pub async fn cli_check_all_installed(
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<Vec<(String, bool)>, String> {
    Ok(state.check_all_installed().await)
}

/// Set API key for a CLI tool
#[tauri::command]
pub async fn cli_set_api_key(
    id: String,
    key: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<(), String> {
    state.set_api_key(&id, &key).await
}

/// Get masked API key for a CLI tool
#[tauri::command]
pub async fn cli_get_api_key_masked(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<Option<String>, String> {
    Ok(state.get_api_key_masked(&id).await)
}

/// Add a custom CLI tool
#[tauri::command]
pub async fn cli_add_custom_tool(
    tool: CliTool,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<(), String> {
    state.add_custom_tool(tool).await
}

/// Remove a custom CLI tool
#[tauri::command]
pub async fn cli_remove_custom_tool(
    id: String,
    state: tauri::State<'_, Arc<CliManagerState>>,
) -> Result<(), String> {
    state.remove_custom_tool(&id).await
}
