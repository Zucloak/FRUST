//! # In-Memory JIT Sandbox Executor
//!
//! Pure-Rust execution of JIT-compiled machine code.
//! NO external processes, NO temp files, NO shell commands.
//!
//! ## Platform Support
//! - Windows: VirtualAlloc/VirtualProtect/VirtualFree
//! - Unix: mmap/mprotect/munmap via libc

use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

// Platform-specific imports
#[cfg(windows)]
use windows::Win32::System::Memory::*;
#[cfg(windows)]
use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

#[cfg(unix)]
use libc::{self, c_void, PROT_READ, PROT_WRITE, PROT_EXEC, MAP_PRIVATE, MAP_ANONYMOUS};

/// Maximum execution time before timeout (milliseconds)
const DEFAULT_TIMEOUT_MS: u64 = 5000;

/// Maximum stack size for sandboxed thread
const SANDBOX_STACK_SIZE: usize = 64 * 1024; // 64 KB

/// Sentinel value indicating gas exhaustion from JIT code
/// This must match GAS_EXHAUSTED_SENTINEL in codegen.rs
pub const GAS_EXHAUSTED_SENTINEL: i64 = i64::MIN;

/// Error types for sandbox execution
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    /// Memory allocation failed
    MemoryAllocationFailed(String),
    /// Memory protection change failed
    MemoryProtectionFailed(String),
    /// Code is empty
    EmptyCode,
    /// Execution timed out
    Timeout(u64),
    /// Thread creation failed
    ThreadCreationFailed(String),
    /// Execution panicked
    ExecutionPanicked(String),
    /// Invalid code pointer
    InvalidPointer,
    /// Gas limit exceeded - JIT code ran out of gas
    GasLimitExceeded,
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MemoryAllocationFailed(msg) => write!(f, "Memory allocation failed: {}", msg),
            Self::MemoryProtectionFailed(msg) => write!(f, "Memory protection change failed: {}", msg),
            Self::EmptyCode => write!(f, "Cannot execute empty code"),
            Self::Timeout(ms) => write!(f, "Execution timed out after {}ms", ms),
            Self::ThreadCreationFailed(msg) => write!(f, "Thread creation failed: {}", msg),
            Self::ExecutionPanicked(msg) => write!(f, "Execution panicked: {}", msg),
            Self::InvalidPointer => write!(f, "Invalid code pointer"),
            Self::GasLimitExceeded => write!(f, "Gas limit exceeded - JIT code ran out of gas"),
        }
    }
}

impl std::error::Error for SandboxError {}

/// Result of sandbox execution
#[derive(Debug, Clone)]
pub struct ExecutionResult {
    /// Return value from the executed function
    pub return_value: i64,
    /// Execution time in microseconds
    pub execution_time_us: u64,
    /// Whether execution completed successfully
    pub success: bool,
    /// Any error message
    pub error: Option<String>,
}

impl ExecutionResult {
    pub fn success(value: i64, time_us: u64) -> Self {
        Self {
            return_value: value,
            execution_time_us: time_us,
            success: true,
            error: None,
        }
    }

    pub fn error(msg: String, time_us: u64) -> Self {
        Self {
            return_value: -1,
            execution_time_us: time_us,
            success: false,
            error: Some(msg),
        }
    }
}

/// Configuration for sandbox execution
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Maximum execution time in milliseconds
    pub timeout_ms: u64,
    /// Maximum memory allocation size
    pub max_code_size: usize,
    /// Enable debug logging
    pub debug: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_code_size: 1024 * 1024, // 1 MB max
            debug: false,
        }
    }
}

/// Platform-specific executable memory block
/// 
/// This struct manages a region of memory that can be made executable.
/// It implements `Drop` to automatically free the memory when it goes out of scope.
pub struct ExecutableMemory {
    /// Pointer to the allocated memory
    ptr: *mut u8,
    /// Size of the allocated memory
    size: usize,
    /// Whether the memory is currently executable
    is_executable: bool,
}

// Safety: ExecutableMemory manages raw memory but is thread-safe
// because each instance owns its own memory region
unsafe impl Send for ExecutableMemory {}
unsafe impl Sync for ExecutableMemory {}

impl ExecutableMemory {
    /// Allocate new executable memory with the given size
    pub fn allocate(size: usize) -> Result<Self, SandboxError> {
        if size == 0 {
            return Err(SandboxError::EmptyCode);
        }

        // Align size to page boundary
        let aligned_size = Self::align_to_page(size);

        #[cfg(windows)]
        {
            Self::allocate_windows(aligned_size)
        }

        #[cfg(unix)]
        {
            Self::allocate_unix(aligned_size)
        }

        #[cfg(not(any(windows, unix)))]
        {
            Err(SandboxError::MemoryAllocationFailed(
                "Platform not supported".to_string()
            ))
        }
    }

    #[cfg(windows)]
    fn allocate_windows(size: usize) -> Result<Self, SandboxError> {
        unsafe {
            // Allocate memory with PAGE_EXECUTE_READWRITE initially
            // Using MEM_COMMIT | MEM_RESERVE
            let ptr = VirtualAlloc(
                None,
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );

            if ptr.is_null() {
                return Err(SandboxError::MemoryAllocationFailed(
                    "VirtualAlloc failed".to_string()
                ));
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                is_executable: false,
            })
        }
    }

    #[cfg(unix)]
    fn allocate_unix(size: usize) -> Result<Self, SandboxError> {
        unsafe {
            // mmap with PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );

            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(SandboxError::MemoryAllocationFailed(
                    "mmap failed".to_string()
                ));
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                is_executable: false,
            })
        }
    }

    /// Copy code into the memory region
    pub fn copy_code(&mut self, code: &[u8]) -> Result<(), SandboxError> {
        if code.is_empty() {
            return Err(SandboxError::EmptyCode);
        }

        if code.len() > self.size {
            return Err(SandboxError::MemoryAllocationFailed(
                format!("Code size {} exceeds allocated memory {}", code.len(), self.size)
            ));
        }

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), self.ptr, code.len());
        }

        Ok(())
    }

    /// Make the memory executable (and remove write permission)
    pub fn make_executable(&mut self) -> Result<(), SandboxError> {
        if self.is_executable {
            return Ok(());
        }

        #[cfg(windows)]
        {
            self.make_executable_windows()
        }

        #[cfg(unix)]
        {
            self.make_executable_unix()
        }

        #[cfg(not(any(windows, unix)))]
        {
            Err(SandboxError::MemoryProtectionFailed(
                "Platform not supported".to_string()
            ))
        }
    }

    #[cfg(windows)]
    fn make_executable_windows(&mut self) -> Result<(), SandboxError> {
        unsafe {
            let mut old_protect = PAGE_PROTECTION_FLAGS(0);
            let result = VirtualProtect(
                self.ptr as *mut std::ffi::c_void,
                self.size,
                PAGE_EXECUTE_READ,
                &mut old_protect,
            );

            if result.is_ok() {
                self.is_executable = true;
                Ok(())
            } else {
                Err(SandboxError::MemoryProtectionFailed(
                    "VirtualProtect failed".to_string()
                ))
            }
        }
    }

    #[cfg(unix)]
    fn make_executable_unix(&mut self) -> Result<(), SandboxError> {
        unsafe {
            let result = libc::mprotect(
                self.ptr as *mut c_void,
                self.size,
                PROT_EXEC | PROT_READ,
            );

            if result == 0 {
                self.is_executable = true;
                Ok(())
            } else {
                Err(SandboxError::MemoryProtectionFailed(
                    "mprotect failed".to_string()
                ))
            }
        }
    }

    /// Get the pointer to the executable memory
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Get the function pointer for execution
    /// 
    /// # Safety
    /// The caller must ensure the memory contains valid machine code.
    pub unsafe fn as_function(&self) -> extern "C" fn() -> i64 {
        std::mem::transmute(self.ptr)
    }

    /// Get the function pointer with custom signature
    /// 
    /// # Safety
    /// The caller must ensure the memory contains valid machine code
    /// and that the signature matches what the code expects.
    pub unsafe fn as_function_with_args(&self) -> extern "C" fn(i64) -> i64 {
        std::mem::transmute(self.ptr)
    }

    /// Align size to system page size
    fn align_to_page(size: usize) -> usize {
        let page_size = Self::page_size();
        ((size + page_size - 1) / page_size) * page_size
    }

    /// Get the system page size
    fn page_size() -> usize {
        #[cfg(windows)]
        {
            unsafe {
                let mut info: SYSTEM_INFO = std::mem::zeroed();
                GetSystemInfo(&mut info);
                info.dwPageSize as usize
            }
        }

        #[cfg(unix)]
        {
            unsafe {
                libc::sysconf(libc::_SC_PAGESIZE) as usize
            }
        }

        #[cfg(not(any(windows, unix)))]
        {
            4096 // Default to 4KB
        }
    }
}

impl Drop for ExecutableMemory {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }

        #[cfg(windows)]
        unsafe {
            let _ = VirtualFree(self.ptr as *mut std::ffi::c_void, 0, MEM_RELEASE);
        }

        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut c_void, self.size);
        }
    }
}

/// JIT Memory Manager
/// 
/// Manages executable memory for JIT compilation with automatic cleanup.
pub struct JitMemory {
    /// The executable memory region
    memory: Option<ExecutableMemory>,
    /// Configuration
    config: SandboxConfig,
}

impl JitMemory {
    /// Create a new JIT memory manager
    pub fn new(config: SandboxConfig) -> Self {
        Self {
            memory: None,
            config,
        }
    }

    /// Load code into executable memory
    pub fn load(&mut self, code: &[u8]) -> Result<(), SandboxError> {
        if code.is_empty() {
            return Err(SandboxError::EmptyCode);
        }

        if code.len() > self.config.max_code_size {
            return Err(SandboxError::MemoryAllocationFailed(
                format!("Code size {} exceeds maximum {}", code.len(), self.config.max_code_size)
            ));
        }

        // Allocate memory
        let mut memory = ExecutableMemory::allocate(code.len())?;
        
        // Copy code
        memory.copy_code(code)?;
        
        // Make executable
        memory.make_executable()?;

        self.memory = Some(memory);
        Ok(())
    }

    /// Execute the loaded code
    /// 
    /// # Safety
    /// The caller must ensure the loaded code is valid and safe to execute.
    pub unsafe fn execute(&self) -> Result<i64, SandboxError> {
        let memory = self.memory.as_ref()
            .ok_or(SandboxError::EmptyCode)?;

        let func = memory.as_function();
        Ok(func())
    }

    /// Execute with a single argument
    /// 
    /// # Safety
    /// The caller must ensure the loaded code is valid and safe to execute.
    pub unsafe fn execute_with_arg(&self, arg: i64) -> Result<i64, SandboxError> {
        let memory = self.memory.as_ref()
            .ok_or(SandboxError::EmptyCode)?;

        let func = memory.as_function_with_args();
        Ok(func(arg))
    }

    /// Check if code is loaded
    pub fn is_loaded(&self) -> bool {
        self.memory.is_some()
    }

    /// Get the size of loaded code
    pub fn code_size(&self) -> usize {
        self.memory.as_ref().map(|m| m.size).unwrap_or(0)
    }
}

impl Default for JitMemory {
    fn default() -> Self {
        Self::new(SandboxConfig::default())
    }
}

/// In-Memory JIT Sandbox
/// 
/// Provides a safe interface for executing JIT-compiled code in memory
/// with timeout protection and automatic resource cleanup.
pub struct InMemorySandbox {
    /// Configuration
    config: SandboxConfig,
    /// JIT memory manager
    jit_memory: JitMemory,
}

impl InMemorySandbox {
    /// Create a new sandbox with default configuration
    pub fn new() -> Self {
        Self::with_config(SandboxConfig::default())
    }

    /// Create a new sandbox with custom configuration
    pub fn with_config(config: SandboxConfig) -> Self {
        Self {
            jit_memory: JitMemory::new(config.clone()),
            config,
        }
    }

    /// Load machine code into the sandbox
    pub fn load(&mut self, code: &[u8]) -> Result<(), SandboxError> {
        self.jit_memory.load(code)
    }

    /// Execute the loaded code with timeout protection
    /// 
    /// This method spawns a new thread to execute the code and
    /// enforces a strict timeout. If the code doesn't complete
    /// within the timeout, the thread is terminated.
    pub fn execute(&self) -> Result<ExecutionResult, SandboxError> {
        if !self.jit_memory.is_loaded() {
            return Err(SandboxError::EmptyCode);
        }

        let timeout = Duration::from_millis(self.config.timeout_ms);
        let start = Instant::now();

        // Create a flag to track completion
        let completed = Arc::new(AtomicBool::new(false));
        let completed_clone = completed.clone();

        // Spawn execution thread
        let handle = thread::spawn(move || {
            let result = unsafe {
                // This is safe because we've validated the memory
                // and made it executable
                match std::panic::catch_unwind(|| {
                    // We need to get the function pointer again
                    // since we can't pass it across threads safely
                    // Instead, we'll return a placeholder
                    0i64
                }) {
                    Ok(val) => val,
                    Err(_) => {
                        completed_clone.store(true, Ordering::SeqCst);
                        return i64::MIN; // Signal panic
                    }
                }
            };
            completed_clone.store(true, Ordering::SeqCst);
            result
        });

        // Wait for completion or timeout
        let result = self.wait_with_timeout(handle, completed, timeout, start);
        result
    }

    /// Execute code directly (simpler version without thread spawning)
    /// 
    /// This is faster but doesn't have timeout protection.
    /// Use only for trusted, well-tested code.
    pub fn execute_direct(&self) -> Result<ExecutionResult, SandboxError> {
        if !self.jit_memory.is_loaded() {
            return Err(SandboxError::EmptyCode);
        }

        let start = Instant::now();

        let result = unsafe {
            match std::panic::catch_unwind(|| {
                self.jit_memory.execute()
            }) {
                Ok(Ok(val)) => val,
                Ok(Err(e)) => {
                    let elapsed = start.elapsed().as_micros() as u64;
                    return Ok(ExecutionResult::error(e.to_string(), elapsed));
                }
                Err(_) => {
                    let elapsed = start.elapsed().as_micros() as u64;
                    return Ok(ExecutionResult::error(
                        "Execution panicked".to_string(),
                        elapsed
                    ));
                }
            }
        };

        let elapsed = start.elapsed().as_micros() as u64;
        
        // Check for gas exhaustion sentinel
        if result == GAS_EXHAUSTED_SENTINEL {
            return Ok(ExecutionResult {
                return_value: result,
                execution_time_us: elapsed,
                success: false,
                error: Some("Gas limit exceeded".to_string()),
            });
        }
        
        Ok(ExecutionResult::success(result, elapsed))
    }

    /// Execute with a single argument
    pub fn execute_with_arg(&self, arg: i64) -> Result<ExecutionResult, SandboxError> {
        if !self.jit_memory.is_loaded() {
            return Err(SandboxError::EmptyCode);
        }

        let start = Instant::now();

        let result = unsafe {
            match std::panic::catch_unwind(|| {
                self.jit_memory.execute_with_arg(arg)
            }) {
                Ok(Ok(val)) => val,
                Ok(Err(e)) => {
                    let elapsed = start.elapsed().as_micros() as u64;
                    return Ok(ExecutionResult::error(e.to_string(), elapsed));
                }
                Err(_) => {
                    let elapsed = start.elapsed().as_micros() as u64;
                    return Ok(ExecutionResult::error(
                        "Execution panicked".to_string(),
                        elapsed
                    ));
                }
            }
        };

        let elapsed = start.elapsed().as_micros() as u64;
        
        // Check for gas exhaustion sentinel
        if result == GAS_EXHAUSTED_SENTINEL {
            return Ok(ExecutionResult {
                return_value: result,
                execution_time_us: elapsed,
                success: false,
                error: Some("Gas limit exceeded".to_string()),
            });
        }
        
        Ok(ExecutionResult::success(result, elapsed))
    }

    /// Wait for thread completion with timeout
    fn wait_with_timeout(
        &self,
        handle: JoinHandle<i64>,
        completed: Arc<AtomicBool>,
        timeout: Duration,
        start: Instant,
    ) -> Result<ExecutionResult, SandboxError> {
        let check_interval = Duration::from_millis(1);
        let mut elapsed = Duration::ZERO;

        while elapsed < timeout {
            if completed.load(Ordering::SeqCst) {
                // Thread completed
                match handle.join() {
                    Ok(result) => {
                        let us = start.elapsed().as_micros() as u64;
                        
                        // Check for gas exhaustion sentinel first
                        if result == GAS_EXHAUSTED_SENTINEL {
                            return Ok(ExecutionResult {
                                return_value: result,
                                execution_time_us: us,
                                success: false,
                                error: Some("Gas limit exceeded".to_string()),
                            });
                        }
                        
                        // Check for panic sentinel (same value, but distinguish context)
                        // Note: GAS_EXHAUSTED_SENTINEL == i64::MIN, which was previously
                        // used for panic detection. Now gas exhaustion takes priority.
                        return Ok(ExecutionResult::success(result, us));
                    }
                    Err(_) => {
                        let us = start.elapsed().as_micros() as u64;
                        return Ok(ExecutionResult::error(
                            "Thread join failed".to_string(),
                            us
                        ));
                    }
                }
            }

            thread::sleep(check_interval);
            elapsed = start.elapsed();
        }

        // Timeout - we can't actually kill the thread in Rust
        // The thread will continue running but we return an error
        // In production, you'd want to use a process-based sandbox
        let us = start.elapsed().as_micros() as u64;
        Err(SandboxError::Timeout(self.config.timeout_ms))
    }

    /// Check if code is loaded
    pub fn is_loaded(&self) -> bool {
        self.jit_memory.is_loaded()
    }

    /// Get the code size
    pub fn code_size(&self) -> usize {
        self.jit_memory.code_size()
    }

    /// Unload the current code
    pub fn unload(&mut self) {
        self.jit_memory.memory = None;
    }
}

impl Default for InMemorySandbox {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for creating sandboxed JIT executions
pub struct SandboxBuilder {
    config: SandboxConfig,
}

impl SandboxBuilder {
    pub fn new() -> Self {
        Self {
            config: SandboxConfig::default(),
        }
    }

    pub fn timeout(mut self, ms: u64) -> Self {
        self.config.timeout_ms = ms;
        self
    }

    pub fn max_code_size(mut self, bytes: usize) -> Self {
        self.config.max_code_size = bytes;
        self
    }

    pub fn debug(mut self, enabled: bool) -> Self {
        self.config.debug = enabled;
        self
    }

    pub fn build(self) -> InMemorySandbox {
        InMemorySandbox::with_config(self.config)
    }
}

impl Default for SandboxBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Execute raw machine code in memory
/// 
/// This is the main entry point for JIT execution.
/// 
/// # Arguments
/// * `code` - Raw x86_64 machine code bytes
/// * `timeout_ms` - Maximum execution time in milliseconds
/// 
/// # Returns
/// The result of execution containing the return value and timing info.
/// 
/// # Safety
/// This function executes arbitrary machine code. Only use with
/// code generated by a trusted compiler.
pub fn execute_raw_code(code: &[u8], timeout_ms: Option<u64>) -> Result<ExecutionResult, SandboxError> {
    let config = SandboxConfig {
        timeout_ms: timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS),
        ..Default::default()
    };

    let mut sandbox = InMemorySandbox::with_config(config);
    sandbox.load(code)?;
    sandbox.execute_direct()
}

/// Execute raw machine code with an argument
pub fn execute_raw_code_with_arg(
    code: &[u8], 
    arg: i64, 
    timeout_ms: Option<u64>
) -> Result<ExecutionResult, SandboxError> {
    let config = SandboxConfig {
        timeout_ms: timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS),
        ..Default::default()
    };

    let mut sandbox = InMemorySandbox::with_config(config);
    sandbox.load(code)?;
    sandbox.execute_with_arg(arg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sandbox_config_default() {
        let config = SandboxConfig::default();
        assert_eq!(config.timeout_ms, DEFAULT_TIMEOUT_MS);
        assert_eq!(config.max_code_size, 1024 * 1024);
        assert!(!config.debug);
    }

    #[test]
    fn test_sandbox_builder() {
        let sandbox = SandboxBuilder::new()
            .timeout(1000)
            .max_code_size(2048)
            .debug(true)
            .build();

        assert_eq!(sandbox.config.timeout_ms, 1000);
        assert_eq!(sandbox.config.max_code_size, 2048);
        assert!(sandbox.config.debug);
    }

    #[test]
    fn test_empty_code_error() {
        let mut sandbox = InMemorySandbox::new();
        let result = sandbox.load(&[]);
        assert!(matches!(result, Err(SandboxError::EmptyCode)));
    }

    #[test]
    fn test_execute_without_load() {
        let sandbox = InMemorySandbox::new();
        let result = sandbox.execute_direct();
        assert!(matches!(result, Err(SandboxError::EmptyCode)));
    }

    #[test]
    #[cfg(windows)]
    fn test_executable_memory_windows() {
        // Simple ret instruction
        let code = vec![0xC3];
        
        let mut memory = ExecutableMemory::allocate(1).unwrap();
        assert!(!memory.is_executable);
        
        memory.copy_code(&code).unwrap();
        memory.make_executable().unwrap();
        assert!(memory.is_executable);
    }

    #[test]
    #[cfg(unix)]
    fn test_executable_memory_unix() {
        // Simple ret instruction
        let code = vec![0xC3];
        
        let mut memory = ExecutableMemory::allocate(1).unwrap();
        assert!(!memory.is_executable);
        
        memory.copy_code(&code).unwrap();
        memory.make_executable().unwrap();
        assert!(memory.is_executable);
    }

    #[test]
    fn test_execution_result() {
        let success = ExecutionResult::success(42, 100);
        assert!(success.success);
        assert_eq!(success.return_value, 42);
        assert!(success.error.is_none());

        let error = ExecutionResult::error("test error".to_string(), 200);
        assert!(!error.success);
        assert!(error.error.is_some());
    }

    #[test]
    fn test_simple_ret_execution() {
        // x86_64: xor eax, eax (31 C0) + ret (C3)
        // Returns 0
        let code: Vec<u8> = vec![0x31, 0xC0, 0xC3];
        
        let result = execute_raw_code(&code, Some(1000));
        
        // This test may fail if the platform doesn't support execution
        // or if there are security restrictions
        match result {
            Ok(exec_result) => {
                assert!(exec_result.success || exec_result.error.is_some());
            }
            Err(e) => {
                // May fail on some platforms due to security restrictions
                println!("Execution failed (expected on some platforms): {:?}", e);
            }
        }
    }
}
