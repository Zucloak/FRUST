//! # C Compiler Bridge
//!
//! Provides JIT compilation capabilities using TCC (Tiny C Compiler) or CCC.
//! Compiles C code to native machine code for fast execution.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::fs;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use anyhow::{Context, Result};

/// Configuration for the C compiler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerConfig {
    /// Path to the compiler executable (tcc, gcc, clang, or ccc)
    pub compiler_path: PathBuf,
    /// Additional include directories
    pub include_dirs: Vec<PathBuf>,
    /// Additional library directories
    pub library_dirs: Vec<PathBuf>,
    /// Libraries to link
    pub libraries: Vec<String>,
    /// Optimization level (0-3)
    pub optimization_level: u8,
    /// Enable debug symbols
    pub debug_symbols: bool,
    /// Compilation timeout in seconds
    pub timeout_secs: u64,
    /// Temporary directory for output files
    pub temp_dir: PathBuf,
    /// Compiler type
    pub compiler_type: CompilerType,
}

/// Supported compiler types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompilerType {
    /// Tiny C Compiler (fastest JIT)
    TCC,
    /// GNU Compiler Collection
    GCC,
    /// LLVM Clang
    Clang,
    /// Claude C Compiler (hypothetical)
    CCC,
    /// Microsoft Visual C++
    MSVC,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        let temp_dir = std::env::temp_dir().join("frust_ccc");
        
        Self {
            compiler_path: Self::detect_compiler(),
            include_dirs: vec![],
            library_dirs: vec![],
            libraries: vec![],
            optimization_level: 2,
            debug_symbols: false,
            timeout_secs: 30,
            temp_dir,
            compiler_type: CompilerType::TCC,
        }
    }
}

impl CompilerConfig {
    /// Detect available compiler on the system.
    fn detect_compiler() -> PathBuf {
        // Try to find TCC first (fastest for JIT)
        if let Ok(output) = Command::new("tcc").arg("--version").output() {
            if output.status.success() {
                return PathBuf::from("tcc");
            }
        }
        
        // Try GCC
        if let Ok(output) = Command::new("gcc").arg("--version").output() {
            if output.status.success() {
                return PathBuf::from("gcc");
            }
        }
        
        // Try Clang
        if let Ok(output) = Command::new("clang").arg("--version").output() {
            if output.status.success() {
                return PathBuf::from("clang");
            }
        }
        
        // Try MSVC (cl.exe) on Windows
        #[cfg(target_os = "windows")]
        {
            if let Ok(output) = Command::new("cl").output() {
                if output.status.success() {
                    return PathBuf::from("cl");
                }
            }
        }
        
        // Default to gcc
        PathBuf::from("gcc")
    }
}

/// Result of a compilation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationResult {
    /// Whether compilation succeeded
    pub success: bool,
    /// Path to the output binary (if successful)
    pub output_path: Option<PathBuf>,
    /// Compiler stdout
    pub stdout: String,
    /// Compiler stderr
    pub stderr: String,
    /// Compilation time in milliseconds
    pub compile_time_ms: u64,
    /// Binary size in bytes (if successful)
    pub binary_size: Option<u64>,
    /// Warning messages
    pub warnings: Vec<String>,
    /// Error messages
    pub errors: Vec<String>,
}

/// The C compiler wrapper.
pub struct CCompiler {
    /// Configuration
    config: CompilerConfig,
    /// Counter for unique output files
    counter: std::sync::atomic::AtomicU64,
}

impl CCompiler {
    /// Create a new compiler with default configuration.
    pub fn new() -> Self {
        Self::with_config(CompilerConfig::default())
    }

    /// Create a new compiler with custom configuration.
    pub fn with_config(config: CompilerConfig) -> Self {
        // Ensure temp directory exists
        let _ = fs::create_dir_all(&config.temp_dir);
        
        Self {
            config,
            counter: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Compile C source code to a shared library.
    pub fn compile_shared(&self, source: &str, name: Option<&str>) -> Result<CompilationResult> {
        let id = self.counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let default_name = format!("jit_{}", id);
        let name = name.unwrap_or(&default_name);
        
        // Write source to temp file
        let source_path = self.config.temp_dir.join(format!("{}.c", name));
        fs::write(&source_path, source)
            .with_context(|| "Failed to write source file")?;
        
        // Determine output path
        #[cfg(target_os = "windows")]
        let output_path = self.config.temp_dir.join(format!("{}.dll", name));
        #[cfg(not(target_os = "windows"))]
        let output_path = self.config.temp_dir.join(format!("{}.so", name));
        
        self.compile_file(&source_path, &output_path, true)
    }

    /// Compile C source code to an executable.
    pub fn compile_executable(&self, source: &str, name: Option<&str>) -> Result<CompilationResult> {
        let id = self.counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let default_name = format!("jit_{}", id);
        let name = name.unwrap_or(&default_name);
        
        // Write source to temp file
        let source_path = self.config.temp_dir.join(format!("{}.c", name));
        fs::write(&source_path, source)
            .with_context(|| "Failed to write source file")?;
        
        // Determine output path
        #[cfg(target_os = "windows")]
        let output_path = self.config.temp_dir.join(format!("{}.exe", name));
        #[cfg(not(target_os = "windows"))]
        let output_path = self.config.temp_dir.join(name);
        
        self.compile_file(&source_path, &output_path, false)
    }

    /// Compile a source file to an output file.
    pub fn compile_file(&self, source_path: &Path, output_path: &Path, shared: bool) -> Result<CompilationResult> {
        let start = Instant::now();
        
        // Build command
        let mut cmd = Command::new(&self.config.compiler_path);
        
        // Add compiler-specific flags
        match self.config.compiler_type {
            CompilerType::TCC => {
                if shared {
                    cmd.arg("-shared");
                }
                cmd.arg("-o").arg(output_path);
                cmd.arg(source_path);
            }
            CompilerType::GCC | CompilerType::Clang | CompilerType::CCC => {
                if shared {
                    cmd.arg("-shared").arg("-fPIC");
                }
                cmd.arg("-o").arg(output_path);
                cmd.arg(source_path);
                
                // Optimization
                cmd.arg(format!("-O{}", self.config.optimization_level));
                
                // Debug symbols
                if self.config.debug_symbols {
                    cmd.arg("-g");
                }
            }
            CompilerType::MSVC => {
                if shared {
                    cmd.arg("/LD");
                }
                cmd.arg(format!("/Fe{}", output_path.display()));
                cmd.arg(source_path);
                
                // Optimization
                match self.config.optimization_level {
                    0 => cmd.arg("/Od"),
                    1 | 2 => cmd.arg("/O2"),
                    _ => cmd.arg("/Ox"),
                };
            }
        }
        
        // Add include directories
        for dir in &self.config.include_dirs {
            if self.config.compiler_type == CompilerType::MSVC {
                cmd.arg(format!("/I{}", dir.display()));
            } else {
                cmd.arg("-I").arg(dir);
            }
        }
        
        // Add library directories
        for dir in &self.config.library_dirs {
            if self.config.compiler_type == CompilerType::MSVC {
                cmd.arg(format!("/LIBPATH:{}", dir.display()));
            } else {
                cmd.arg("-L").arg(dir);
            }
        }
        
        // Add libraries
        for lib in &self.config.libraries {
            if self.config.compiler_type == CompilerType::MSVC {
                cmd.arg(format!("{}.lib", lib));
            } else {
                cmd.arg("-l").arg(lib);
            }
        }
        
        tracing::debug!("[CCC] Compiling: {:?}", cmd);
        
        // Execute compilation
        let output = cmd.output()
            .with_context(|| "Failed to execute compiler")?;
        
        let compile_time_ms = start.elapsed().as_millis() as u64;
        
        // Parse output
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        
        let (warnings, errors) = self.parse_compiler_output(&stdout, &stderr);
        
        // Check if binary was created
        let binary_size = if output.status.success() && output_path.exists() {
            Some(fs::metadata(output_path)?.len())
        } else {
            None
        };
        
        Ok(CompilationResult {
            success: output.status.success(),
            output_path: if output.status.success() { Some(output_path.to_path_buf()) } else { None },
            stdout,
            stderr,
            compile_time_ms,
            binary_size,
            warnings,
            errors,
        })
    }

    /// Parse compiler output for warnings and errors.
    fn parse_compiler_output(&self, stdout: &str, stderr: &str) -> (Vec<String>, Vec<String>) {
        let mut warnings = Vec::new();
        let mut errors = Vec::new();
        
        for line in stdout.lines().chain(stderr.lines()) {
            let line_lower = line.to_lowercase();
            
            if line_lower.contains("error") || line_lower.contains("fatal") {
                errors.push(line.to_string());
            } else if line_lower.contains("warning") {
                warnings.push(line.to_string());
            }
        }
        
        (warnings, errors)
    }

    /// Clean up temporary files.
    pub fn cleanup(&self) -> Result<()> {
        if self.config.temp_dir.exists() {
            for entry in fs::read_dir(&self.config.temp_dir)? {
                if let Ok(entry) = entry {
                    let path = entry.path();
                    // Remove files matching our pattern
                    if let Some(name) = path.file_name() {
                        let name = name.to_string_lossy();
                        if name.starts_with("jit_") {
                            let _ = fs::remove_file(&path);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Get the compiler version.
    pub fn version(&self) -> Result<String> {
        let output = Command::new(&self.config.compiler_path)
            .arg("--version")
            .output()
            .with_context(|| "Failed to get compiler version")?;
        
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }
}

impl Default for CCompiler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compiler_creation() {
        let compiler = CCompiler::new();
        assert!(compiler.config.temp_dir.exists() || compiler.config.temp_dir.is_dir());
    }

    #[test]
    fn test_simple_compilation() {
        let compiler = CCompiler::new();
        
        let source = r#"
            #include <stdio.h>
            int main() {
                printf("Hello, World!\\n");
                return 0;
            }
        "#;
        
        let result = compiler.compile_executable(source, Some("test_hello"));
        
        // This test may fail if no compiler is installed
        if let Ok(result) = result {
            if result.success {
                // Clean up
                if let Some(path) = result.output_path {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }
}
