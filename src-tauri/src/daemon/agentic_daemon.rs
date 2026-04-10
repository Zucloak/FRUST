//! # Agentic Daemon - True AI Agent Autonomy
//!
//! A persistent, headless background process that runs the AI agent autonomously.
//! This is the core of FRUST's "Daemon Mode" - the AI operates as a native OS process
//! that can respond to triggers and execute tasks using bare-metal JIT code.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────┐
//! │                     AGENTIC DAEMON (Persistent Background Service)      │
//! ├─────────────────────────────────────────────────────────────────────────┤
//! │                                                                         │
//! │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                 │
//! │  │   Trigger   │───▶│    Agent    │───▶│     CCC     │                 │
//! │  │   Listener  │    │    Loop     │    │   Compiler  │                 │
//! │  └─────────────┘    └─────────────┘    └─────────────┘                 │
//! │         │                  │                  │                         │
//! │         ▼                  ▼                  ▼                         │
//! │  ┌─────────────────────────────────────────────────────────────────┐   │
//! │  │                    EXECUTION SANDBOX                             │   │
//! │  │  • JIT Code Execution with Gas Metering                          │   │
//! │  │  • OS-level operations via os_agent module                       │   │
//! │  │  • File system, process, and network access                      │   │
//! │  └─────────────────────────────────────────────────────────────────┘   │
//! │                                                                         │
//! │  Trigger Sources:                                                       │
//! │  • Global Hotkey (e.g., Ctrl+Shift+Space)                              │
//! │  • Local Socket IPC (Unix socket / Windows named pipe)                 │
//! │  • File Watcher (monitor specific files/directories)                   │
//! │  • Timer/Scheduled tasks                                               │
//! │                                                                         │
//! └─────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Lifecycle
//!
//! 1. **Initialization**: Daemon starts with OS (boot) or on-demand
//! 2. **Dormant State**: Waiting for triggers, minimal resource usage
//! 3. **Active State**: Triggered, reasoning, executing tasks
//! 4. **Sleep**: Return to dormant state after task completion

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use std::thread::{self, JoinHandle};
use std::collections::VecDeque;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use anyhow::Result;
use tokio::sync::{broadcast, mpsc};

use crate::ccc::sandbox::{InMemorySandbox, GAS_EXHAUSTED_SENTINEL};
use crate::daemon::telemetry::SystemTelemetry;
use crate::state::ModelState;
use crate::inference::{GenerateRequest, StreamEvent};
use crate::model::SamplingParams;
use crate::kv_cache::SparsityConfig;

// ============================================================================
// TRIGGER SYSTEM
// ============================================================================

/// Types of triggers that can wake the daemon
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DaemonTrigger {
    /// Global hotkey pressed (key combination identifier)
    Hotkey(String),
    /// Socket command received (command string)
    SocketCommand(String),
    /// File system event (path, event type)
    FileEvent { path: PathBuf, event: FileEventType },
    /// Scheduled timer fired
    Timer { id: String },
    /// Manual wake (from UI or API)
    ManualWake,
    /// OS-level event (process started, network change, etc.)
    OsEvent { event_type: String, details: String },
}

/// File system event types
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FileEventType {
    Created,
    Modified,
    Deleted,
    Renamed,
}

// ============================================================================
// AGENT TASK SYSTEM
// ============================================================================

/// A task for the agent to execute
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTask {
    /// Unique task ID
    pub id: u64,
    /// Task description/instruction from the trigger
    pub instruction: String,
    /// Source of the task
    pub source: DaemonTrigger,
    /// Priority (higher = more urgent)
    pub priority: i32,
    /// Timestamp when task was created
    pub created_at: u64,
    /// Optional context data
    pub context: Option<serde_json::Value>,
}

/// Result of task execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    /// Task ID
    pub task_id: u64,
    /// Whether the task succeeded
    pub success: bool,
    /// Result output
    pub output: String,
    /// JIT code that was generated (if any)
    pub jit_code: Option<String>,
    /// Execution time in microseconds
    pub execution_time_us: u64,
    /// Gas used (for JIT tasks)
    pub gas_used: Option<i64>,
}

// ============================================================================
// DAEMON STATE
// ============================================================================

/// Current state of the daemon
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DaemonStatus {
    /// Daemon is not running
    Stopped,
    /// Daemon is running but dormant (waiting for triggers)
    Dormant,
    /// Daemon is actively processing a task
    Active,
    /// Daemon is in error state
    Error,
}

/// Complete state snapshot of the daemon
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticDaemonState {
    /// Current status
    pub status: DaemonStatus,
    /// Uptime in seconds
    pub uptime_secs: u64,
    /// Number of tasks completed
    pub tasks_completed: u64,
    /// Number of tasks failed
    pub tasks_failed: u64,
    /// Current task being processed (if active)
    pub current_task: Option<AgentTask>,
    /// Last trigger received
    pub last_trigger: Option<DaemonTrigger>,
    /// Last result produced
    pub last_result: Option<TaskResult>,
    /// Queue size
    pub queue_size: usize,
    /// Model ID currently loaded
    pub loaded_model: Option<String>,
}

// ============================================================================
// DAEMON CONFIGURATION
// ============================================================================

/// Configuration for the Agentic Daemon
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticDaemonConfig {
    /// Enable the daemon
    pub enabled: bool,
    /// Run in headless mode (no UI)
    pub headless: bool,
    /// Show system tray icon
    pub system_tray: bool,
    /// Global hotkey to wake daemon (e.g., "ctrl+shift+space")
    pub wake_hotkey: String,
    /// Socket path for IPC (Unix) or named pipe name (Windows)
    pub socket_path: String,
    /// Maximum concurrent tasks
    pub max_concurrent_tasks: usize,
    /// Task timeout in milliseconds
    pub task_timeout_ms: u64,
    /// Default gas limit for JIT execution
    pub default_gas_limit: i64,
    /// Enable file watcher triggers
    pub file_watcher_enabled: bool,
    /// Paths to watch for file events
    pub watch_paths: Vec<PathBuf>,
    /// Dormant state check interval (ms)
    pub dormant_check_interval_ms: u64,
    /// Auto-start on OS boot
    pub auto_start: bool,
}

impl Default for AgenticDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            headless: false,
            system_tray: true,
            wake_hotkey: "ctrl+shift+space".to_string(),
            socket_path: if cfg!(windows) {
                r"\\.\pipe\frust-daemon".to_string()
            } else {
                "/tmp/frust-daemon.sock".to_string()
            },
            max_concurrent_tasks: 4,
            task_timeout_ms: 30_000, // 30 seconds
            default_gas_limit: 10_000_000,
            file_watcher_enabled: false,
            watch_paths: vec![],
            dormant_check_interval_ms: 100,
            auto_start: true,
        }
    }
}

// ============================================================================
// DAEMON EVENTS
// ============================================================================

/// Events emitted by the daemon
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgenticDaemonEvent {
    /// Daemon started
    Started,
    /// Daemon stopped
    Stopped,
    /// Daemon went dormant
    Dormant,
    /// Daemon woke up
    WokeUp { trigger: DaemonTrigger },
    /// Task queued
    TaskQueued { task: AgentTask },
    /// Task started
    TaskStarted { task: AgentTask },
    /// Task completed
    TaskCompleted { result: TaskResult },
    /// Task failed
    TaskFailed { task_id: u64, error: String },
    /// JIT code compiled
    JitCompiled { task_id: u64, code_size: usize },
    /// JIT execution finished
    JitExecuted { task_id: u64, result: i64, gas_used: i64 },
    /// LLM inference completed
    InferenceComplete { task_id: u64, tokens_generated: usize },
    /// Error occurred
    Error { message: String },
    /// Hotkey registered
    HotkeyRegistered { hotkey: String },
    /// Socket connected
    SocketConnected { path: String },
    /// Brain attached (ModelState connected)
    BrainAttached { model_id: Option<String> },
    /// Brain detached (ModelState disconnected)
    BrainDetached,
}

// ============================================================================
// TRIGGER LISTENER TRAIT
// ============================================================================

/// Trait for implementing trigger listeners
pub trait TriggerListener: Send + Sync {
    /// Start listening for triggers
    fn start(&mut self, sender: mpsc::Sender<DaemonTrigger>) -> Result<()>;
    /// Stop listening
    fn stop(&mut self) -> Result<()>;
    /// Get listener name
    fn name(&self) -> &str;
}

// ============================================================================
// AGENTIC DAEMON
// ============================================================================

/// The main Agentic Daemon service
pub struct AgenticDaemon {
    /// Configuration
    config: AgenticDaemonConfig,
    /// Running flag
    running: Arc<AtomicBool>,
    /// Current status
    status: Arc<RwLock<DaemonStatus>>,
    /// Start time
    start_time: Arc<Mutex<Option<Instant>>>,
    /// Task queue
    task_queue: Arc<Mutex<VecDeque<AgentTask>>>,
    /// Task counter
    task_counter: Arc<AtomicU64>,
    /// Tasks completed
    tasks_completed: Arc<AtomicU64>,
    /// Tasks failed
    tasks_failed: Arc<AtomicU64>,
    /// Current task
    current_task: Arc<RwLock<Option<AgentTask>>>,
    /// Last trigger
    last_trigger: Arc<RwLock<Option<DaemonTrigger>>>,
    /// Last result
    last_result: Arc<RwLock<Option<TaskResult>>>,
    /// Event broadcaster
    event_sender: broadcast::Sender<AgenticDaemonEvent>,
    /// Trigger sender
    trigger_sender: mpsc::Sender<DaemonTrigger>,
    /// Trigger receiver
    trigger_receiver: Arc<Mutex<Option<mpsc::Receiver<DaemonTrigger>>>>,
    /// Worker thread handle
    worker_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    /// Loaded model ID
    loaded_model: Arc<RwLock<Option<String>>>,
    /// JIT sandbox
    sandbox: Arc<Mutex<InMemorySandbox>>,
    /// Reference to the model state for LLM inference (the "brain")
    model_state: Option<Arc<ModelState>>,
    /// Cancel flag for inference
    cancel_flag: Arc<AtomicBool>,
}

impl AgenticDaemon {
    /// Create a new Agentic Daemon
    pub fn new(config: AgenticDaemonConfig) -> Self {
        let (event_sender, _) = broadcast::channel(1000);
        let (trigger_sender, trigger_receiver) = mpsc::channel(100);
        
        Self {
            config,
            running: Arc::new(AtomicBool::new(false)),
            status: Arc::new(RwLock::new(DaemonStatus::Stopped)),
            start_time: Arc::new(Mutex::new(None)),
            task_queue: Arc::new(Mutex::new(VecDeque::new())),
            task_counter: Arc::new(AtomicU64::new(0)),
            tasks_completed: Arc::new(AtomicU64::new(0)),
            tasks_failed: Arc::new(AtomicU64::new(0)),
            current_task: Arc::new(RwLock::new(None)),
            last_trigger: Arc::new(RwLock::new(None)),
            last_result: Arc::new(RwLock::new(None)),
            event_sender,
            trigger_sender,
            trigger_receiver: Arc::new(Mutex::new(Some(trigger_receiver))),
            worker_handle: Arc::new(Mutex::new(None)),
            loaded_model: Arc::new(RwLock::new(None)),
            sandbox: Arc::new(Mutex::new(InMemorySandbox::new())),
            model_state: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Attach a model state to enable LLM inference (the "brain")
    pub fn attach_model_state(&mut self, model_state: Arc<ModelState>) {
        let model_id = {
            let guard = model_state.engine.lock().unwrap();
            if let Some(ref engine) = *guard {
                Some(engine.model_id.clone())
            } else {
                None
            }
        };
        self.model_state = Some(model_state);
        self.loaded_model = Arc::new(RwLock::new(model_id.clone()));
        tracing::info!("[AgenticDaemon] Model state attached - LLM brain is now available: {:?}", model_id);
        let _ = self.event_sender.send(AgenticDaemonEvent::BrainAttached { model_id });
    }

    /// Detach the model state (disable LLM inference)
    pub fn detach_model_state(&mut self) {
        self.model_state = None;
        self.loaded_model = Arc::new(RwLock::new(None));
        tracing::info!("[AgenticDaemon] Model state detached - LLM brain disabled");
        let _ = self.event_sender.send(AgenticDaemonEvent::BrainDetached);
    }

    /// Check if LLM brain is available
    pub fn has_brain(&self) -> bool {
        self.model_state.is_some()
    }
    
    /// Start the daemon
    pub fn start(&self) -> Result<()> {
        if self.running.compare_exchange(
            false, true, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Err(anyhow::anyhow!("Daemon is already running"));
        }
        
        tracing::info!("[AgenticDaemon] Starting service...");
        
        // Set status to dormant
        {
            let mut status = self.status.write().unwrap();
            *status = DaemonStatus::Dormant;
        }
        
        // Record start time
        {
            let mut start = self.start_time.lock().unwrap();
            *start = Some(Instant::now());
        }
        
        // Emit started event
        let _ = self.event_sender.send(AgenticDaemonEvent::Started);
        
        // Take the trigger receiver
        let trigger_receiver = {
            let mut rx = self.trigger_receiver.lock().unwrap();
            rx.take()
        };
        
        // Spawn worker thread
        let running = self.running.clone();
        let status = self.status.clone();
        let config = self.config.clone();
        let task_queue = self.task_queue.clone();
        let task_counter = self.task_counter.clone();
        let tasks_completed = self.tasks_completed.clone();
        let tasks_failed = self.tasks_failed.clone();
        let current_task = self.current_task.clone();
        let last_trigger = self.last_trigger.clone();
        let last_result = self.last_result.clone();
        let event_sender = self.event_sender.clone();
        let loaded_model = self.loaded_model.clone();
        let sandbox = self.sandbox.clone();
        let model_state = self.model_state.clone();
        let cancel_flag = self.cancel_flag.clone();
        
        let handle = thread::spawn(move || {
            tracing::info!("[AgenticDaemon] Worker thread started");
            
            let mut trigger_rx = trigger_receiver;
            let mut telemetry = SystemTelemetry::new();
            
            while running.load(Ordering::Relaxed) {
                // Check for triggers (non-blocking)
                let trigger = if let Some(ref mut rx) = trigger_rx {
                    rx.try_recv().ok()
                } else {
                    None
                };
                
                if let Some(trigger) = trigger {
                    // Wake up and process trigger
                    tracing::info!("[AgenticDaemon] Received trigger: {:?}", trigger);
                    
                    // Set status to active
                    {
                        let mut s = status.write().unwrap();
                        *s = DaemonStatus::Active;
                    }
                    
                    // Store last trigger
                    {
                        let mut lt = last_trigger.write().unwrap();
                        *lt = Some(trigger.clone());
                    }
                    
                    // Emit wake event
                    let _ = event_sender.send(AgenticDaemonEvent::WokeUp { trigger: trigger.clone() });
                    
                    // Create task from trigger
                    let task_id = task_counter.fetch_add(1, Ordering::SeqCst);
                    let task = AgentTask {
                        id: task_id,
                        instruction: format!("Process trigger: {:?}", trigger),
                        source: trigger,
                        priority: 0,
                        created_at: std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs(),
                        context: None,
                    };
                    
                    // Queue the task
                    {
                        let mut q = task_queue.lock().unwrap();
                        q.push_back(task.clone());
                    }
                    
                    let _ = event_sender.send(AgenticDaemonEvent::TaskQueued { task: task.clone() });
                    
                    // Process tasks in queue
                    loop {
                        let next_task = {
                            let mut q = task_queue.lock().unwrap();
                            q.pop_front()
                        };
                        
                        match next_task {
                            Some(t) => {
                                // Set current task
                                {
                                    let mut ct = current_task.write().unwrap();
                                    *ct = Some(t.clone());
                                }
                                
                                let _ = event_sender.send(AgenticDaemonEvent::TaskStarted { task: t.clone() });
                                
                                // Execute the task
                                let result = Self::execute_task(
                                    &t,
                                    &config,
                                    &sandbox,
                                    &loaded_model,
                                    &event_sender,
                                    &model_state,
                                    &cancel_flag,
                                );
                                
                                match result {
                                    Ok(res) => {
                                        tasks_completed.fetch_add(1, Ordering::SeqCst);
                                        let _ = event_sender.send(AgenticDaemonEvent::TaskCompleted { result: res.clone() });
                                        
                                        // Store last result
                                        {
                                            let mut lr = last_result.write().unwrap();
                                            *lr = Some(res);
                                        }
                                    }
                                    Err(e) => {
                                        tasks_failed.fetch_add(1, Ordering::SeqCst);
                                        let _ = event_sender.send(AgenticDaemonEvent::TaskFailed {
                                            task_id: t.id,
                                            error: e.to_string(),
                                        });
                                    }
                                }
                                
                                // Clear current task
                                {
                                    let mut ct = current_task.write().unwrap();
                                    *ct = None;
                                }
                            }
                            None => break, // No more tasks
                        }
                    }
                    
                    // Return to dormant state
                    {
                        let mut s = status.write().unwrap();
                        *s = DaemonStatus::Dormant;
                    }
                    
                    let _ = event_sender.send(AgenticDaemonEvent::Dormant);
                }
                
                // Sleep in dormant state
                thread::sleep(Duration::from_millis(config.dormant_check_interval_ms));
            }
            
            tracing::info!("[AgenticDaemon] Worker thread stopped");
        });
        
        // Store handle
        {
            let mut h = self.worker_handle.lock().unwrap();
            *h = Some(handle);
        }
        
        tracing::info!("[AgenticDaemon] Service started successfully");
        Ok(())
    }
    
    /// Stop the daemon
    pub fn stop(&self) -> Result<()> {
        if self.running.compare_exchange(
            true, false, Ordering::SeqCst, Ordering::SeqCst
        ).is_err() {
            return Err(anyhow::anyhow!("Daemon is not running"));
        }
        
        tracing::info!("[AgenticDaemon] Stopping service...");
        
        // Set status to stopped
        {
            let mut status = self.status.write().unwrap();
            *status = DaemonStatus::Stopped;
        }
        
        // Emit stopped event
        let _ = self.event_sender.send(AgenticDaemonEvent::Stopped);
        
        // Wait for worker thread to finish
        let handle = {
            let mut h = self.worker_handle.lock().unwrap();
            h.take()
        };
        
        if let Some(h) = handle {
            let _ = h.join();
        }
        
        tracing::info!("[AgenticDaemon] Service stopped");
        Ok(())
    }
    
    /// Execute a task using the LLM brain
    fn execute_task(
        task: &AgentTask,
        config: &AgenticDaemonConfig,
        sandbox: &Arc<Mutex<InMemorySandbox>>,
        loaded_model: &Arc<RwLock<Option<String>>>,
        event_sender: &broadcast::Sender<AgenticDaemonEvent>,
        model_state: &Option<Arc<ModelState>>,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<TaskResult> {
        let start = Instant::now();
        
        tracing::info!("[AgenticDaemon] Executing task {}: {}", task.id, task.instruction);
        
        // Check if we have a loaded model
        let model_id = {
            let lm = loaded_model.read().unwrap();
            lm.clone()
        };
        
        // Check if we have LLM brain available
        let has_brain = model_state.is_some();
        
        let result = match task.source {
            DaemonTrigger::SocketCommand(ref cmd) if cmd.starts_with("jit:") => {
                // Direct JIT compilation request - execute raw machine code
                let code_hex = cmd.strip_prefix("jit:").unwrap_or("");
                Self::execute_raw_jit(code_hex, config, sandbox, event_sender, task.id)?
            }
            _ => {
                // General task - use LLM brain if available
                if has_brain {
                    if let Some(ref ms) = model_state {
                        match Self::run_llm_inference(task, ms, cancel_flag, event_sender) {
                            Ok(output) => output,
                            Err(e) => {
                                tracing::error!("[AgenticDaemon] LLM inference failed: {}", e);
                                format!("LLM Error: {}", e)
                            }
                        }
                    } else {
                        format!("Task '{}' processed (no brain)", task.instruction)
                    }
                } else {
                    // No brain available - return placeholder
                    format!("Task '{}' queued (model: {:?}, no brain attached)", task.instruction, model_id)
                }
            }
        };
        
        let elapsed = start.elapsed().as_micros() as u64;
        
        Ok(TaskResult {
            task_id: task.id,
            success: true,
            output: result,
            jit_code: None,
            execution_time_us: elapsed,
            gas_used: None,
        })
    }

    /// Run LLM inference for a task (the "brain" of the agent)
    fn run_llm_inference(
        task: &AgentTask,
        model_state: &Arc<ModelState>,
        cancel_flag: &Arc<AtomicBool>,
        event_sender: &broadcast::Sender<AgenticDaemonEvent>,
    ) -> Result<String> {
        use std::sync::mpsc;
        
        tracing::info!("[AgenticDaemon] Running LLM inference for task {}", task.id);
        
        // Check if model is loaded
        if !model_state.is_loaded() {
            return Err(anyhow::anyhow!("No model loaded in ModelState"));
        }
        
        // Build the prompt for the agent
        let system_prompt = r#"You are an autonomous AI agent running in daemon mode. You have access to:
- JIT code compilation and execution via the CCC system
- OS-level operations via the os_agent module
- File system, process, and network access

Analyze the task and respond with either:
1. A direct answer if it's a question/reasoning task
2. A JSON action object if you need to perform an operation

Available actions:
- {"action": "jit_compile", "code": "<hex_machine_code>"} - Execute JIT code
- {"action": "file_read", "path": "<path>"} - Read a file
- {"action": "file_write", "path": "<path>", "content": "<content>"} - Write a file
- {"action": "shell", "command": "<cmd>"} - Execute a shell command (with restrictions)

Respond concisely and action-oriented."#;

        let full_prompt = format!("{}\n\nTask: {}", system_prompt, task.instruction);
        
        // Create generation request
        let request = GenerateRequest {
            prompt: full_prompt,
            max_new_tokens: 512,
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
                repetition_penalty: 1.1,
                presence_penalty: 0.0,
            },
            sparsity: SparsityConfig::default(),
            history: Vec::new(),
            reset_context: true,
            thinking_enabled: false, // Direct response for daemon tasks
            agentic_search_results: None,
            cached_5w1h: None,
            use_custom_sampling: true,
            agentic_mode: false,
            response_prefix: None,
            stop_sequences: Vec::new(),
        };
        
        // Create channel for streaming events
        let (tx, rx) = mpsc::channel::<StreamEvent>();
        
        // Reset cancel flag
        cancel_flag.store(false, Ordering::SeqCst);
        
        // Run inference in blocking context
        let ms = model_state.clone();
        let cf = cancel_flag.clone();
        let req = request.clone();
        
        // Spawn blocking task for inference
        let handle = std::thread::spawn(move || {
            let mut engine_guard = ms.engine.lock().unwrap();
            if let Some(ref mut engine) = *engine_guard {
                let _ = engine.run_generation(&req, &tx, &cf);
            }
        });
        
        // Collect tokens from the stream
        let mut output = String::new();
        for event in rx {
            match event {
                StreamEvent::Token { text } => {
                    output.push_str(&text);
                }
                StreamEvent::Done { .. } => break,
                StreamEvent::Error { message } => {
                    return Err(anyhow::anyhow!("Inference error: {}", message));
                }
                _ => {}
            }
        }
        
        // Wait for inference thread to complete
        let _ = handle.join();
        
        // Emit inference complete event
        let _ = event_sender.send(AgenticDaemonEvent::InferenceComplete {
            task_id: task.id,
            tokens_generated: output.len(),
        });
        
        tracing::info!("[AgenticDaemon] LLM inference complete: {} chars", output.len());
        
        Ok(output)
    }
    
    /// Execute raw JIT machine code (hex-encoded)
    fn execute_raw_jit(
        code_hex: &str,
        config: &AgenticDaemonConfig,
        sandbox: &Arc<Mutex<InMemorySandbox>>,
        event_sender: &broadcast::Sender<AgenticDaemonEvent>,
        task_id: u64,
    ) -> Result<String> {
        // Decode hex to bytes
        let code = hex_decode(code_hex)?;
        let code_size = code.len();
        
        let _ = event_sender.send(AgenticDaemonEvent::JitCompiled {
            task_id,
            code_size,
        });
        
        // Load into sandbox
        {
            let mut sb = sandbox.lock().unwrap();
            sb.load(&code)?;
        }
        
        // Execute
        let result = {
            let sb = sandbox.lock().unwrap();
            sb.execute_direct()?
        };
        
        // Check for gas exhaustion
        if result.return_value == GAS_EXHAUSTED_SENTINEL {
            return Err(anyhow::anyhow!("Gas limit exceeded"));
        }
        
        let _ = event_sender.send(AgenticDaemonEvent::JitExecuted {
            task_id,
            result: result.return_value,
            gas_used: config.default_gas_limit - result.return_value, // Approximate
        });
        
        Ok(format!("JIT execution result: {} (time: {}us)",
            result.return_value, result.execution_time_us))
    }
    
    /// Send a trigger to the daemon
    pub fn send_trigger(&self, trigger: DaemonTrigger) -> Result<()> {
        self.trigger_sender.try_send(trigger)
            .map_err(|e| anyhow::anyhow!("Failed to send trigger: {}", e))
    }
    
    /// Get current daemon state
    pub fn get_state(&self) -> AgenticDaemonState {
        let status = *self.status.read().unwrap();
        let uptime = self.start_time.lock().unwrap()
            .map(|s| s.elapsed().as_secs())
            .unwrap_or(0);
        let current_task = self.current_task.read().unwrap().clone();
        let last_trigger = self.last_trigger.read().unwrap().clone();
        let last_result = self.last_result.read().unwrap().clone();
        let queue_size = self.task_queue.lock().unwrap().len();
        let loaded_model = self.loaded_model.read().unwrap().clone();
        
        AgenticDaemonState {
            status,
            uptime_secs: uptime,
            tasks_completed: self.tasks_completed.load(Ordering::Relaxed),
            tasks_failed: self.tasks_failed.load(Ordering::Relaxed),
            current_task,
            last_trigger,
            last_result,
            queue_size,
            loaded_model,
        }
    }
    
    /// Subscribe to daemon events
    pub fn subscribe(&self) -> broadcast::Receiver<AgenticDaemonEvent> {
        self.event_sender.subscribe()
    }
    
    /// Set the loaded model
    pub fn set_loaded_model(&self, model_id: Option<String>) {
        let mut lm = self.loaded_model.write().unwrap();
        *lm = model_id;
    }
    
    /// Check if daemon is running
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }
    
    /// Get the trigger sender (for external trigger sources)
    pub fn get_trigger_sender(&self) -> mpsc::Sender<DaemonTrigger> {
        self.trigger_sender.clone()
    }
}

impl Default for AgenticDaemon {
    fn default() -> Self {
        Self::new(AgenticDaemonConfig::default())
    }
}

// ============================================================================
// HOTKEY LISTENER (Windows)
// ============================================================================

#[cfg(windows)]
pub struct HotkeyListener {
    hotkey: String,
    sender: Option<mpsc::Sender<DaemonTrigger>>,
}

#[cfg(windows)]
impl HotkeyListener {
    pub fn new(hotkey: String) -> Self {
        Self {
            hotkey,
            sender: None,
        }
    }
}

#[cfg(windows)]
impl TriggerListener for HotkeyListener {
    fn start(&mut self, sender: mpsc::Sender<DaemonTrigger>) -> Result<()> {
        self.sender = Some(sender);
        // Note: Full hotkey implementation would use Windows hooks
        // This is a placeholder for the architecture
        tracing::info!("[HotkeyListener] Registered hotkey: {}", self.hotkey);
        Ok(())
    }
    
    fn stop(&mut self) -> Result<()> {
        self.sender = None;
        Ok(())
    }
    
    fn name(&self) -> &str {
        "hotkey"
    }
}

// ============================================================================
// SOCKET LISTENER
// ============================================================================

pub struct SocketListener {
    socket_path: String,
    sender: Option<mpsc::Sender<DaemonTrigger>>,
}

impl SocketListener {
    pub fn new(socket_path: String) -> Self {
        Self {
            socket_path,
            sender: None,
        }
    }
}

impl TriggerListener for SocketListener {
    fn start(&mut self, sender: mpsc::Sender<DaemonTrigger>) -> Result<()> {
        self.sender = Some(sender);
        // Note: Full socket implementation would use tokio::net
        // This is a placeholder for the architecture
        tracing::info!("[SocketListener] Listening on: {}", self.socket_path);
        Ok(())
    }
    
    fn stop(&mut self) -> Result<()> {
        self.sender = None;
        Ok(())
    }
    
    fn name(&self) -> &str {
        "socket"
    }
}

// ============================================================================
// FILE WATCHER LISTENER
// ============================================================================

pub struct FileWatcherListener {
    watch_paths: Vec<PathBuf>,
    sender: Option<mpsc::Sender<DaemonTrigger>>,
}

impl FileWatcherListener {
    pub fn new(watch_paths: Vec<PathBuf>) -> Self {
        Self {
            watch_paths,
            sender: None,
        }
    }
}

impl TriggerListener for FileWatcherListener {
    fn start(&mut self, sender: mpsc::Sender<DaemonTrigger>) -> Result<()> {
        self.sender = Some(sender);
        // Note: Full file watcher would use notify crate
        tracing::info!("[FileWatcherListener] Watching paths: {:?}", self.watch_paths);
        Ok(())
    }
    
    fn stop(&mut self) -> Result<()> {
        self.sender = None;
        Ok(())
    }
    
    fn name(&self) -> &str {
        "file_watcher"
    }
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// Decode a hex string to bytes
fn hex_decode(hex: &str) -> Result<Vec<u8>> {
    // Remove any whitespace or common prefixes
    let hex = hex.trim().strip_prefix("0x").unwrap_or(hex).replace(" ", "");
    
    if hex.len() % 2 != 0 {
        return Err(anyhow::anyhow!("Hex string must have even length"));
    }
    
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i+2], 16)
                .map_err(|e| anyhow::anyhow!("Invalid hex character: {}", e))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_daemon_creation() {
        let daemon = AgenticDaemon::new(AgenticDaemonConfig::default());
        assert!(!daemon.is_running());
    }
    
    #[test]
    fn test_daemon_state() {
        let daemon = AgenticDaemon::new(AgenticDaemonConfig::default());
        let state = daemon.get_state();
        assert_eq!(state.status, DaemonStatus::Stopped);
        assert_eq!(state.uptime_secs, 0);
    }
    
    #[test]
    fn test_trigger_creation() {
        let trigger = DaemonTrigger::Hotkey("ctrl+shift+space".to_string());
        assert!(matches!(trigger, DaemonTrigger::Hotkey(_)));
    }
    
    #[test]
    fn test_task_creation() {
        let task = AgentTask {
            id: 1,
            instruction: "Test task".to_string(),
            source: DaemonTrigger::ManualWake,
            priority: 0,
            created_at: 0,
            context: None,
        };
        assert_eq!(task.id, 1);
    }
}
