//! # CCC Integration Module (Claude C Compiler)
//!
//! JIT compilation and execution bridge for dynamically generated C code.
//! The LLM generates C code, CCC compiles it to machine code, and FRUST
//! executes it in a memory-isolated sandbox.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                    CCC INTEGRATION                          │
//! ├─────────────────────────────────────────────────────────────┤
//! │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
//! │  │   Code        │  │   Compiler    │  │   Sandbox     │   │
//! │  │   Generator   │──│   Bridge      │──│   Executor    │   │
//! │  │   (LLM)       │  │   (CCC/TCC)   │  │   (Isolated)  │   │
//! │  └───────────────┘  └───────────────┘  └───────────────┘   │
//! │          │                  │                  │            │
//! │          v                  v                  v            │
//! │  ┌─────────────────────────────────────────────────────┐   │
//! │  │              Security Layer                         │   │
//! │  │  • Code validation (no unsafe patterns)             │   │
//! │  │  • Resource limits (CPU, memory, time)              │   │
//! │  │  • System call filtering                           │   │
//! │  │  • Network isolation                               │   │
//! │  └─────────────────────────────────────────────────────┘   │
//! └─────────────────────────────────────────────────────────────┘
//! ```

pub mod compiler;
pub mod sandbox;
pub mod validator;
pub mod bridge;
pub mod backend;

pub use compiler::{CCompiler, CompilerConfig, CompilationResult};
pub use sandbox::{
    InMemorySandbox, SandboxConfig, SandboxError, ExecutionResult,
    ExecutableMemory, JitMemory, SandboxBuilder,
    execute_raw_code, execute_raw_code_with_arg,
};
pub use validator::{CodeValidator, ValidationLevel, ValidationError};
pub use bridge::{CCCBridge, BridgeConfig, ToolRequest, ToolResponse};

// Re-export backend types
pub use backend::{
    JitPipeline, IrGraph, Value, Idx, Function, BasicBlock, Instruction, Opcode, Type, Operand,
    SsaBuilder, AstNode, AstDecl, AstStmt, AstExpr,
    OptimizationPass, OptimizationPipeline, DeadCodeElimination, ConstantPropagation,
    LinearScanAllocator, AllocationResult, PhysicalReg, LiveInterval,
    NativeCodeEmitter, NativeCodeGenerator, JitCode,
};
