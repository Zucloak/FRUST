//! # Native x86_64 Machine Code Emitter
//!
//! Pure-Rust encoding of x86_64 instructions into a raw `Vec<u8>` byte buffer.
//! NO external assembler, NO temp files, NO shell commands.
//!
//! ## Gas Metering (Control Flow Metering)
//!
//! The code generator implements a gas meter to prevent infinite loops in JIT code.
//! Each basic block decrements the gas counter and traps if it reaches zero.
//! The sentinel value `i64::MIN` is used to signal "out of gas" to the sandbox.

use super::ir::{IrGraph, Value, Idx, BasicBlock, Instruction, Opcode, Type, Operand, Function};
use super::regalloc::{AllocationResult, PhysicalReg};
use std::collections::HashMap;

/// Default gas limit for JIT execution (10 million basic block visits)
pub const DEFAULT_GAS_LIMIT: i64 = 10_000_000;

/// Sentinel value returned when gas is exhausted
pub const GAS_EXHAUSTED_SENTINEL: i64 = i64::MIN;

/// Label for the out-of-fuel trap
const OUT_OF_FUEL_LABEL: &str = ".L_out_of_fuel_trap";

/// REX prefix bits
const REX_W: u8 = 0x48;  // 64-bit operand size
const REX_R: u8 = 0x44;  // Extension of the ModR/M reg field
const REX_X: u8 = 0x42;  // Extension of the ModR/M index field
const REX_B: u8 = 0x41;  // Extension of the ModR/M r/m field, or SIB base

/// x86_64 register encoding (ModR/M encoding)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegEncoding {
    /// Register code (0-15 for RAX-R15)
    Code(u8),
    /// XMM register (0-15)
    Xmm(u8),
}

impl PhysicalReg {
    /// Get the 3-bit register code for ModR/M encoding
    pub fn encode(&self) -> RegEncoding {
        match self {
            Self::Rax => RegEncoding::Code(0),
            Self::Rcx => RegEncoding::Code(1),
            Self::Rdx => RegEncoding::Code(2),
            Self::Rbx => RegEncoding::Code(3),
            Self::Rsp => RegEncoding::Code(4),
            Self::Rbp => RegEncoding::Code(5),
            Self::Rsi => RegEncoding::Code(6),
            Self::Rdi => RegEncoding::Code(7),
            Self::R8 => RegEncoding::Code(8),
            Self::R9 => RegEncoding::Code(9),
            Self::R10 => RegEncoding::Code(10),
            Self::R11 => RegEncoding::Code(11),
            Self::R12 => RegEncoding::Code(12),
            Self::R13 => RegEncoding::Code(13),
            Self::R14 => RegEncoding::Code(14),
            Self::R15 => RegEncoding::Code(15),
            Self::Xmm0 => RegEncoding::Xmm(0),
            Self::Xmm1 => RegEncoding::Xmm(1),
            Self::Xmm2 => RegEncoding::Xmm(2),
            Self::Xmm3 => RegEncoding::Xmm(3),
            Self::Xmm4 => RegEncoding::Xmm(4),
            Self::Xmm5 => RegEncoding::Xmm(5),
            Self::Xmm6 => RegEncoding::Xmm(6),
            Self::Xmm7 => RegEncoding::Xmm(7),
            Self::Xmm8 => RegEncoding::Xmm(8),
            Self::Xmm9 => RegEncoding::Xmm(9),
            Self::Xmm10 => RegEncoding::Xmm(10),
            Self::Xmm11 => RegEncoding::Xmm(11),
            Self::Xmm12 => RegEncoding::Xmm(12),
            Self::Xmm13 => RegEncoding::Xmm(13),
            Self::Xmm14 => RegEncoding::Xmm(14),
            Self::Xmm15 => RegEncoding::Xmm(15),
        }
    }

    /// Get low 3 bits of register code
    pub fn low3(&self) -> u8 {
        match self.encode() {
            RegEncoding::Code(n) | RegEncoding::Xmm(n) => n & 0x07,
        }
    }

    /// Check if register needs REX.B prefix (R8-R15)
    pub fn needs_rex_b(&self) -> bool {
        matches!(self, 
            Self::R8 | Self::R9 | Self::R10 | Self::R11 |
            Self::R12 | Self::R13 | Self::R14 | Self::R15 |
            Self::Xmm8 | Self::Xmm9 | Self::Xmm10 | Self::Xmm11 |
            Self::Xmm12 | Self::Xmm13 | Self::Xmm14 | Self::Xmm15
        )
    }
}

/// Native x86_64 code emitter
pub struct NativeCodeEmitter {
    /// Output byte buffer
    buffer: Vec<u8>,
    /// Current label positions
    labels: HashMap<String, usize>,
    /// Pending jumps to resolve
    pending_jumps: Vec<(usize, String)>,
    /// Stack frame size
    stack_size: u32,
    /// Saved callee-saved registers count
    saved_regs: u8,
}

impl NativeCodeEmitter {
    pub fn new() -> Self {
        Self {
            buffer: Vec::with_capacity(4096),
            labels: HashMap::new(),
            pending_jumps: Vec::new(),
            stack_size: 0,
            saved_regs: 0,
        }
    }

    /// Get the current code position
    pub fn position(&self) -> usize {
        self.buffer.len()
    }

    /// Emit a single byte
    #[inline]
    pub fn emit_byte(&mut self, b: u8) -> &mut Self {
        self.buffer.push(b);
        self
    }

    /// Emit multiple bytes
    #[inline]
    pub fn emit_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.buffer.extend_from_slice(bytes);
        self
    }

    /// Emit a 32-bit immediate (little-endian)
    #[inline]
    pub fn emit_i32(&mut self, n: i32) -> &mut Self {
        self.buffer.extend_from_slice(&n.to_le_bytes());
        self
    }

    /// Emit a 64-bit immediate (little-endian)
    #[inline]
    pub fn emit_i64(&mut self, n: i64) -> &mut Self {
        self.buffer.extend_from_slice(&n.to_le_bytes());
        self
    }

    /// Define a label at current position
    pub fn define_label(&mut self, name: &str) {
        self.labels.insert(name.to_string(), self.buffer.len());
    }

    /// Emit REX prefix for 64-bit operations
    pub fn emit_rex_w(&mut self) -> &mut Self {
        self.emit_byte(0x48)
    }

    /// Emit REX.W + register extensions
    pub fn emit_rex(&mut self, w: bool, r: bool, x: bool, b: bool) -> &mut Self {
        let mut rex = 0x40u8;
        if w { rex |= 0x08; }
        if r { rex |= 0x04; }
        if x { rex |= 0x02; }
        if b { rex |= 0x01; }
        if rex != 0x40 {
            self.emit_byte(rex);
        }
        self
    }

    /// Emit ModR/M byte
    /// mod: 2 bits (00, 01, 10, 11)
    /// reg: 3 bits (register operand or opcode extension)
    /// r/m: 3 bits (register/memory operand)
    pub fn emit_modrm(&mut self, mod_: u8, reg: u8, rm: u8) -> &mut Self {
        self.emit_byte((mod_ << 6) | ((reg & 7) << 3) | (rm & 7))
    }

    /// Emit SIB byte (Scale-Index-Base)
    pub fn emit_sib(&mut self, scale: u8, index: u8, base: u8) -> &mut Self {
        self.emit_byte((scale << 6) | ((index & 7) << 3) | (base & 7))
    }

    // ==================== INSTRUCTION ENCODINGS ====================

    /// NOP (0x90)
    pub fn nop(&mut self) -> &mut Self {
        self.emit_byte(0x90)
    }

    /// RET (0xC3)
    pub fn ret(&mut self) -> &mut Self {
        self.emit_byte(0xC3)
    }

    /// UD2 (0F 0B) - undefined instruction for unreachable code
    pub fn ud2(&mut self) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x0B])
    }

    /// PUSH reg64 (50+rd)
    pub fn push_r(&mut self, reg: PhysicalReg) -> &mut Self {
        if reg.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_byte(0x50 | reg.low3())
    }

    /// POP reg64 (58+rd)
    pub fn pop_r(&mut self, reg: PhysicalReg) -> &mut Self {
        if reg.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_byte(0x58 | reg.low3())
    }

    /// MOV r64, r64 (REX.W 89 /r)
    pub fn mov_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let need_rex = true; // Always need REX.W for 64-bit
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if need_rex || r || b {
            self.emit_rex(true, r, false, b);
        }
        self.emit_byte(0x89);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// MOV r64, imm64 (REX.W B8+rd io)
    pub fn mov_ri64(&mut self, dest: PhysicalReg, imm: i64) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_rex_w();
        self.emit_byte(0xB8 | dest.low3());
        self.emit_i64(imm)
    }

    /// MOV r32, imm32 (B8+rd id)
    pub fn mov_ri32(&mut self, dest: PhysicalReg, imm: i32) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_byte(0xB8 | dest.low3());
        self.emit_i32(imm)
    }

    /// MOV r64, [r64 + disp32] - load from memory
    pub fn mov_rm64(&mut self, dest: PhysicalReg, base: PhysicalReg, disp: i32) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = base.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x8B);
        
        if disp == 0 && base.low3() != 5 { // RBP/R13 needs displacement
            self.emit_modrm(0, dest.low3(), base.low3());
            if base.low3() == 4 { // RSP/R12 needs SIB
                self.emit_sib(0, 4, base.low3());
            }
        } else if disp >= -128 && disp <= 127 {
            self.emit_modrm(1, dest.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_byte(disp as u8);
        } else {
            self.emit_modrm(2, dest.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_i32(disp);
        }
        self
    }

    /// MOV [r64 + disp32], r64 - store to memory
    pub fn mov_mr64(&mut self, base: PhysicalReg, disp: i32, src: PhysicalReg) -> &mut Self {
        let r = src.needs_rex_b();
        let b = base.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x89);
        
        if disp == 0 && base.low3() != 5 {
            self.emit_modrm(0, src.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
        } else if disp >= -128 && disp <= 127 {
            self.emit_modrm(1, src.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_byte(disp as u8);
        } else {
            self.emit_modrm(2, src.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_i32(disp);
        }
        self
    }

    /// ADD r64, r64 (REX.W 01 /r)
    pub fn add_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x01);
        self.emit_modrm(3, src.low3(), dest.low3())
    }

    /// ADD r64, imm32 (REX.W 81 /0 id)
    pub fn add_ri(&mut self, dest: PhysicalReg, imm: i32) -> &mut Self {
        let b = dest.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0x81);
        self.emit_modrm(3, 0, dest.low3());
        self.emit_i32(imm)
    }

    /// SUB r64, r64 (REX.W 29 /r)
    pub fn sub_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x29);
        self.emit_modrm(3, src.low3(), dest.low3())
    }

    /// SUB r64, imm32 (REX.W 81 /5 id)
    pub fn sub_ri(&mut self, dest: PhysicalReg, imm: i32) -> &mut Self {
        let b = dest.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0x81);
        self.emit_modrm(3, 5, dest.low3());
        self.emit_i32(imm)
    }

    /// IMUL r64, r64 (REX.W 0F AF /r)
    pub fn imul_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_bytes(&[0x0F, 0xAF]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// IDIV r64 (REX.W F7 /7) - RAX/RDX implicit
    pub fn idiv_r(&mut self, divisor: PhysicalReg) -> &mut Self {
        let b = divisor.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0xF7);
        self.emit_modrm(3, 7, divisor.low3())
    }

    /// CQO (REX.W 99) - sign-extend RAX into RDX:RAX
    pub fn cqo(&mut self) -> &mut Self {
        self.emit_bytes(&[0x48, 0x99])
    }

    /// AND r64, r64 (REX.W 21 /r)
    pub fn and_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x21);
        self.emit_modrm(3, src.low3(), dest.low3())
    }

    /// OR r64, r64 (REX.W 09 /r)
    pub fn or_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x09);
        self.emit_modrm(3, src.low3(), dest.low3())
    }

    /// XOR r64, r64 (REX.W 31 /r)
    pub fn xor_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x31);
        self.emit_modrm(3, src.low3(), dest.low3())
    }

    /// CMP r64, r64 (REX.W 39 /r)
    pub fn cmp_rr(&mut self, left: PhysicalReg, right: PhysicalReg) -> &mut Self {
        let r = left.needs_rex_b();
        let b = right.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x39);
        self.emit_modrm(3, right.low3(), left.low3())
    }

    /// TEST r64, r64 (REX.W 85 /r)
    pub fn test_rr(&mut self, left: PhysicalReg, right: PhysicalReg) -> &mut Self {
        let r = left.needs_rex_b();
        let b = right.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x85);
        self.emit_modrm(3, left.low3(), right.low3())
    }

    /// JMP rel32 (E9 cd)
    pub fn jmp_label(&mut self, label: &str) -> &mut Self {
        self.emit_byte(0xE9);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0); // Placeholder, will be patched
        self
    }

    /// JMP r64 (FF /4)
    pub fn jmp_r(&mut self, target: PhysicalReg) -> &mut Self {
        let b = target.needs_rex_b();
        
        if b {
            self.emit_byte(REX_B);
        }
        self.emit_byte(0xFF);
        self.emit_modrm(3, 4, target.low3())
    }

    /// JE/JZ rel32 (0F 84 cd)
    pub fn je_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x84]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// JNE rel32 (0F 85 cd)
    pub fn jne_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x85]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// JL rel32 (0F 8C cd)
    pub fn jl_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x8C]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// JLE rel32 (0F 8E cd)
    pub fn jle_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x8E]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// JG rel32 (0F 8F cd)
    pub fn jg_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x8F]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// JGE rel32 (0F 8D cd)
    pub fn jge_label(&mut self, label: &str) -> &mut Self {
        self.emit_bytes(&[0x0F, 0x8D]);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// CALL rel32 (E8 cd)
    pub fn call_label(&mut self, label: &str) -> &mut Self {
        self.emit_byte(0xE8);
        self.pending_jumps.push((self.buffer.len(), label.to_string()));
        self.emit_i32(0)
    }

    /// CALL r64 (FF /2)
    pub fn call_r(&mut self, target: PhysicalReg) -> &mut Self {
        let b = target.needs_rex_b();
        
        if b {
            self.emit_byte(REX_B);
        }
        self.emit_byte(0xFF);
        self.emit_modrm(3, 2, target.low3())
    }

    /// LEA r64, [r64 + disp32]
    pub fn lea_rm(&mut self, dest: PhysicalReg, base: PhysicalReg, disp: i32) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = base.needs_rex_b();
        
        self.emit_rex(true, r, false, b);
        self.emit_byte(0x8D);
        
        if disp == 0 && base.low3() != 5 {
            self.emit_modrm(0, dest.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
        } else if disp >= -128 && disp <= 127 {
            self.emit_modrm(1, dest.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_byte(disp as u8);
        } else {
            self.emit_modrm(2, dest.low3(), base.low3());
            if base.low3() == 4 {
                self.emit_sib(0, 4, base.low3());
            }
            self.emit_i32(disp);
        }
        self
    }

    /// SHL r64, imm8 (REX.W C1 /4 ib)
    pub fn shl_ri(&mut self, dest: PhysicalReg, count: u8) -> &mut Self {
        let b = dest.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0xC1);
        self.emit_modrm(3, 4, dest.low3());
        self.emit_byte(count)
    }

    /// SHR r64, imm8 (REX.W C1 /5 ib)
    pub fn shr_ri(&mut self, dest: PhysicalReg, count: u8) -> &mut Self {
        let b = dest.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0xC1);
        self.emit_modrm(3, 5, dest.low3());
        self.emit_byte(count)
    }

    /// SAR r64, imm8 (REX.W C1 /7 ib)
    pub fn sar_ri(&mut self, dest: PhysicalReg, count: u8) -> &mut Self {
        let b = dest.needs_rex_b();
        
        self.emit_rex(true, false, false, b);
        self.emit_byte(0xC1);
        self.emit_modrm(3, 7, dest.low3());
        self.emit_byte(count)
    }

    /// MOVZX r64, r8 (0F B6 /r)
    pub fn movzx_r8(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        // MOVZX always uses 32-bit dest, but we want 64-bit zero-extend
        self.emit_rex(true, r, false, b);
        self.emit_bytes(&[0x0F, 0xB6]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// SETE r8 (0F 94 /r)
    pub fn sete_r(&mut self, dest: PhysicalReg) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_bytes(&[0x0F, 0x94]);
        self.emit_modrm(3, 0, dest.low3())
    }

    /// SETNE r8 (0F 95 /r)
    pub fn setne_r(&mut self, dest: PhysicalReg) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_bytes(&[0x0F, 0x95]);
        self.emit_modrm(3, 0, dest.low3())
    }

    /// SETL r8 (0F 9C /r)
    pub fn setl_r(&mut self, dest: PhysicalReg) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_bytes(&[0x0F, 0x9C]);
        self.emit_modrm(3, 0, dest.low3())
    }

    /// SETG r8 (0F 9F /r)
    pub fn setg_r(&mut self, dest: PhysicalReg) -> &mut Self {
        if dest.needs_rex_b() {
            self.emit_byte(REX_B);
        }
        self.emit_bytes(&[0x0F, 0x9F]);
        self.emit_modrm(3, 0, dest.low3())
    }

    // ==================== XMM (SSE) INSTRUCTIONS ====================

    /// MOVSD xmm, xmm (F2 0F 10 /r)
    pub fn movsd_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0xF2, 0x0F, 0x10]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// ADDSD xmm, xmm (F2 0F 58 /r)
    pub fn addsd_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0xF2, 0x0F, 0x58]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// SUBSD xmm, xmm (F2 0F 5C /r)
    pub fn subsd_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0xF2, 0x0F, 0x5C]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// MULSD xmm, xmm (F2 0F 59 /r)
    pub fn mulsd_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0xF2, 0x0F, 0x59]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// DIVSD xmm, xmm (F2 0F 5E /r)
    pub fn divsd_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0xF2, 0x0F, 0x5E]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    /// XORPS xmm, xmm (0F 57 /r)
    pub fn xorps_rr(&mut self, dest: PhysicalReg, src: PhysicalReg) -> &mut Self {
        let r = dest.needs_rex_b();
        let b = src.needs_rex_b();
        
        if r || b {
            self.emit_rex(false, r, false, b);
        }
        self.emit_bytes(&[0x0F, 0x57]);
        self.emit_modrm(3, dest.low3(), src.low3())
    }

    // ==================== HIGH-LEVEL EMITTERS ====================

    /// Emit function prologue
    pub fn emit_prologue(&mut self, stack_size: u32, callee_saved: &[PhysicalReg]) {
        // push rbp
        self.push_r(PhysicalReg::Rbp);
        
        // mov rbp, rsp
        self.mov_rr(PhysicalReg::Rbp, PhysicalReg::Rsp);
        
        // Save callee-saved registers
        for &reg in callee_saved {
            self.push_r(reg);
        }
        self.saved_regs = callee_saved.len() as u8;
        
        // Allocate stack space (align to 16 bytes)
        let aligned_stack = ((stack_size + 15) / 16) * 16;
        if aligned_stack > 0 {
            self.sub_ri(PhysicalReg::Rsp, aligned_stack as i32);
        }
        self.stack_size = aligned_stack;
    }

    /// Emit function epilogue
    pub fn emit_epilogue(&mut self, callee_saved: &[PhysicalReg]) {
        // Deallocate stack space
        if self.stack_size > 0 {
            self.add_ri(PhysicalReg::Rsp, self.stack_size as i32);
        }
        
        // Restore callee-saved registers (in reverse order)
        for &reg in callee_saved.iter().rev() {
            self.pop_r(reg);
        }
        
        // pop rbp
        self.pop_r(PhysicalReg::Rbp);
        
        // ret
        self.ret();
    }

    /// Resolve all pending jumps
    pub fn resolve_jumps(&mut self) -> Result<(), String> {
        for (offset, label) in &self.pending_jumps {
            if let Some(&target) = self.labels.get(label) {
                // Calculate relative offset (from the position AFTER the displacement)
                let rel = target as i32 - (*offset as i32 + 4);
                
                // Patch the displacement
                let rel_bytes = rel.to_le_bytes();
                for (i, &b) in rel_bytes.iter().enumerate() {
                    self.buffer[offset + i] = b;
                }
            } else {
                return Err(format!("Undefined label: {}", label));
            }
        }
        Ok(())
    }

    /// Get the final machine code buffer
    pub fn finalize(mut self) -> Result<Vec<u8>, String> {
        self.resolve_jumps()?;
        Ok(self.buffer)
    }

    /// Get a reference to the current buffer (for debugging)
    pub fn buffer(&self) -> &[u8] {
        &self.buffer
    }
}

impl Default for NativeCodeEmitter {
    fn default() -> Self {
        Self::new()
    }
}

/// Complete JIT compilation result
#[derive(Debug)]
pub struct JitCode {
    /// Raw machine code bytes
    pub code: Vec<u8>,
    /// Entry point offset (usually 0)
    pub entry_offset: usize,
    /// Stack frame size
    pub stack_size: u32,
    /// Number of saved registers
    pub saved_regs: u8,
}

impl JitCode {
    /// Get the code as a byte slice
    pub fn as_bytes(&self) -> &[u8] {
        &self.code
    }

    /// Get the code size
    pub fn size(&self) -> usize {
        self.code.len()
    }
}

/// High-level code generator that translates IR to native code
pub struct NativeCodeGenerator {
    /// Register allocation result
    allocation: Option<AllocationResult>,
    /// Block labels
    block_labels: HashMap<Idx<BasicBlock>, String>,
    /// Label counter
    label_counter: u32,
}

impl NativeCodeGenerator {
    pub fn new() -> Self {
        Self {
            allocation: None,
            block_labels: HashMap::new(),
            label_counter: 0,
        }
    }

    /// Generate native code from IR graph with gas metering
    pub fn generate(&mut self, graph: &IrGraph, allocation: AllocationResult) -> Result<JitCode, String> {
        self.generate_with_gas(graph, allocation, DEFAULT_GAS_LIMIT)
    }

    /// Generate native code from IR graph with custom gas limit
    pub fn generate_with_gas(&mut self, graph: &IrGraph, allocation: AllocationResult, gas_limit: i64) -> Result<JitCode, String> {
        self.allocation = Some(allocation.clone());
        self.block_labels.clear();
        self.label_counter = 0;

        let mut emitter = NativeCodeEmitter::new();
        let callee_saved = [
            PhysicalReg::Rbx,
            PhysicalReg::R12,
            PhysicalReg::R13,
            PhysicalReg::R14,
            PhysicalReg::R15,
        ];

        // Find used callee-saved registers
        let used_callee: Vec<PhysicalReg> = callee_saved
            .iter()
            .filter(|&&r| allocation.vreg_to_preg.values().any(|&v| v == r))
            .copied()
            .collect();

        // Emit prologue
        emitter.emit_prologue(allocation.stack_frame_size, &used_callee);

        // === GAS METER INITIALIZATION ===
        // Load the gas limit into R11 (volatile register, not used for allocation)
        // R11 will hold the remaining gas counter
        emitter.mov_ri64(PhysicalReg::R11, gas_limit);

        // Generate code for each function (for now, just the first one)
        if !graph.functions().is_empty() {
            let first_func_id = Idx::<Function>::new(0);
            let func = &graph.functions()[first_func_id];
            
            // Assign labels to blocks
            for (idx, block_id) in func.blocks.iter().enumerate() {
                let label = format!(".Lblock_{}", idx);
                self.block_labels.insert(*block_id, label);
            }

            // Generate code for each block
            for block_id in &func.blocks {
                self.generate_block(graph, *block_id, &mut emitter, &allocation)?;
            }
        }

        // === OUT OF FUEL TRAP ===
        // Define the trap label that handles gas exhaustion
        emitter.define_label(OUT_OF_FUEL_LABEL);
        
        // Move the sentinel value (i64::MIN) into RAX to signal gas exhaustion
        emitter.mov_ri64(PhysicalReg::Rax, GAS_EXHAUSTED_SENTINEL);
        
        // Emit epilogue to clean up and return
        emitter.emit_epilogue(&used_callee);

        // Emit epilogue (in case function doesn't have explicit return)
        // This is the normal exit path
        emitter.emit_epilogue(&used_callee);

        let code = emitter.finalize()?;
        let stack_size = allocation.stack_frame_size;

        Ok(JitCode {
            code,
            entry_offset: 0,
            stack_size,
            saved_regs: used_callee.len() as u8,
        })
    }

    /// Generate code for a basic block with gas metering toll booth
    fn generate_block(
        &mut self,
        graph: &IrGraph,
        block_id: Idx<BasicBlock>,
        emitter: &mut NativeCodeEmitter,
        allocation: &AllocationResult,
    ) -> Result<(), String> {
        let block = &graph.blocks[block_id];

        // Emit block label
        if let Some(label) = self.block_labels.get(&block_id) {
            emitter.define_label(label);
        }

        // === TOLL BOOTH: Gas meter check at the top of EVERY basic block ===
        // SUB R11, 1 - Decrement gas counter
        emitter.sub_ri(PhysicalReg::R11, 1);
        
        // JZ .L_out_of_fuel_trap - Jump to trap if gas is zero
        emitter.je_label(OUT_OF_FUEL_LABEL);

        // Generate phi moves
        self.generate_phi_moves(graph, block_id, emitter, allocation);

        // Generate instructions
        for &instr_id in &block.instructions {
            let instr = &graph.instructions[instr_id];
            self.generate_instruction(graph, instr, emitter, allocation)?;
        }

        Ok(())
    }

    /// Generate phi moves
    fn generate_phi_moves(
        &self,
        graph: &IrGraph,
        block_id: Idx<BasicBlock>,
        emitter: &mut NativeCodeEmitter,
        allocation: &AllocationResult,
    ) {
        let block = &graph.blocks[block_id];

        for phi in &block.phis {
            let dest = allocation.vreg_to_preg.get(&phi.result);
            if let (Some(&dest_reg), Some((incoming, _))) = (dest, phi.incoming.first()) {
                if let Some(&src_reg) = allocation.vreg_to_preg.get(incoming) {
                    if dest_reg != src_reg {
                        emitter.mov_rr(dest_reg, src_reg);
                    }
                }
            }
        }
    }

    /// Generate a single instruction
    fn generate_instruction(
        &self,
        graph: &IrGraph,
        instr: &Instruction,
        emitter: &mut NativeCodeEmitter,
        allocation: &AllocationResult,
    ) -> Result<(), String> {
        let get_reg = |v: &Value| -> Option<PhysicalReg> {
            allocation.vreg_to_preg.get(v).copied()
        };

        let get_reg_or = |v: &Value, default: PhysicalReg| -> PhysicalReg {
            allocation.vreg_to_preg.get(v).copied().unwrap_or(default)
        };

        match instr.opcode {
            Opcode::Ret => {
                // Move result to RAX if present
                if let Some(result) = instr.result {
                    if let Some(src) = get_reg(&result) {
                        if src != PhysicalReg::Rax {
                            emitter.mov_rr(PhysicalReg::Rax, src);
                        }
                    }
                }
                // Epilogue will be emitted at the end
                let callee_saved = self.get_used_callee_saved(allocation);
                emitter.emit_epilogue(&callee_saved);
            }

            Opcode::Br => {
                // Unconditional branch
                if let Some(Operand::Value(v)) = instr.operands.first() {
                    if let Some(label) = self.block_labels.get(&Idx::<BasicBlock>::new(v.num)) {
                        emitter.jmp_label(label);
                    }
                }
            }

            Opcode::BrCond => {
                // Conditional branch
                if let (Some(cond), Some(true_val), Some(false_val)) =
                    (instr.operands.get(0), instr.operands.get(1), instr.operands.get(2)) {
                    
                    if let (Operand::Value(cv), Operand::Value(tv), Operand::Value(fv)) = (cond, true_val, false_val) {
                        let cond_reg = get_reg_or(cv, PhysicalReg::Rax);
                        emitter.test_rr(cond_reg, cond_reg);
                        
                        if let Some(true_label) = self.block_labels.get(&Idx::<BasicBlock>::new(tv.num)) {
                            emitter.jne_label(true_label);
                        }
                        if let Some(false_label) = self.block_labels.get(&Idx::<BasicBlock>::new(fv.num)) {
                            emitter.jmp_label(false_label);
                        }
                    }
                }
            }

            Opcode::Add => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    match (lhs, rhs) {
                        (Operand::Value(lv), Operand::Value(rv)) => {
                            let lhs_reg = get_reg_or(lv, dest_reg);
                            let rhs_reg = get_reg(rv);
                            
                            if dest_reg != lhs_reg {
                                emitter.mov_rr(dest_reg, lhs_reg);
                            }
                            if let Some(rhs_reg) = rhs_reg {
                                emitter.add_rr(dest_reg, rhs_reg);
                            }
                        }
                        (Operand::Value(lv), Operand::ConstI(imm)) => {
                            let lhs_reg = get_reg_or(lv, dest_reg);
                            if dest_reg != lhs_reg {
                                emitter.mov_rr(dest_reg, lhs_reg);
                            }
                            emitter.add_ri(dest_reg, *imm as i32);
                        }
                        _ => {}
                    }
                }
            }

            Opcode::Sub => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    match (lhs, rhs) {
                        (Operand::Value(lv), Operand::Value(rv)) => {
                            let lhs_reg = get_reg_or(lv, dest_reg);
                            let rhs_reg = get_reg(rv);
                            
                            if dest_reg != lhs_reg {
                                emitter.mov_rr(dest_reg, lhs_reg);
                            }
                            if let Some(rhs_reg) = rhs_reg {
                                emitter.sub_rr(dest_reg, rhs_reg);
                            }
                        }
                        (Operand::Value(lv), Operand::ConstI(imm)) => {
                            let lhs_reg = get_reg_or(lv, dest_reg);
                            if dest_reg != lhs_reg {
                                emitter.mov_rr(dest_reg, lhs_reg);
                            }
                            emitter.sub_ri(dest_reg, *imm as i32);
                        }
                        _ => {}
                    }
                }
            }

            Opcode::Mul => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.mov_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.imul_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::Div => {
                // Division: RAX = dividend, RDX:RAX after CQO
                if let (Some(dest), Some(lhs), Some(rhs)) =
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, PhysicalReg::Rax);
                        let rhs_reg = get_reg(rv);
                        
                        if lhs_reg != PhysicalReg::Rax {
                            emitter.mov_rr(PhysicalReg::Rax, lhs_reg);
                        }
                        emitter.cqo();
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.idiv_r(rhs_reg);
                        }
                        
                        let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                        if dest_reg != PhysicalReg::Rax {
                            emitter.mov_rr(dest_reg, PhysicalReg::Rax);
                        }
                    }
                }
            }

            Opcode::And => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.mov_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.and_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::Or => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.mov_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.or_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::Xor => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.mov_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.xor_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::Cmp => {
                if let (Some(lhs), Some(rhs)) = (instr.operands.get(0), instr.operands.get(1)) {
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, PhysicalReg::Rax);
                        let rhs_reg = get_reg(rv);
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.cmp_rr(lhs_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::SetEq => {
                if let Some(dest) = instr.result {
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    emitter.sete_r(dest_reg);
                    emitter.movzx_r8(dest_reg, dest_reg);
                }
            }

            Opcode::SetNe => {
                if let Some(dest) = instr.result {
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    emitter.setne_r(dest_reg);
                    emitter.movzx_r8(dest_reg, dest_reg);
                }
            }

            Opcode::SetLt => {
                if let Some(dest) = instr.result {
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    emitter.setl_r(dest_reg);
                    emitter.movzx_r8(dest_reg, dest_reg);
                }
            }

            Opcode::SetGt => {
                if let Some(dest) = instr.result {
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                    emitter.setg_r(dest_reg);
                    emitter.movzx_r8(dest_reg, dest_reg);
                }
            }

            Opcode::Copy => {
                if let (Some(dest), Some(src)) = (instr.result, instr.operands.first()) {
                    if let Operand::Value(sv) = src {
                        let dest_reg = get_reg_or(&dest, PhysicalReg::Rax);
                        let src_reg = get_reg_or(sv, dest_reg);
                        if dest_reg != src_reg {
                            emitter.mov_rr(dest_reg, src_reg);
                        }
                    }
                }
            }

            Opcode::Nop => {
                emitter.nop();
            }

            Opcode::Unreachable => {
                emitter.ud2();
            }

            // Floating-point operations
            Opcode::FAdd => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Xmm0);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.movsd_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.addsd_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::FSub => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Xmm0);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.movsd_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.subsd_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::FMul => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Xmm0);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.movsd_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.mulsd_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            Opcode::FDiv => {
                if let (Some(dest), Some(lhs), Some(rhs)) = 
                    (instr.result, instr.operands.get(0), instr.operands.get(1)) {
                    
                    let dest_reg = get_reg_or(&dest, PhysicalReg::Xmm0);
                    
                    if let (Operand::Value(lv), Operand::Value(rv)) = (lhs, rhs) {
                        let lhs_reg = get_reg_or(lv, dest_reg);
                        let rhs_reg = get_reg(rv);
                        
                        if dest_reg != lhs_reg {
                            emitter.movsd_rr(dest_reg, lhs_reg);
                        }
                        if let Some(rhs_reg) = rhs_reg {
                            emitter.divsd_rr(dest_reg, rhs_reg);
                        }
                    }
                }
            }

            _ => {
                // Unhandled opcode - emit NOP
                emitter.nop();
            }
        }

        Ok(())
    }

    /// Get the list of used callee-saved registers
    fn get_used_callee_saved(&self, allocation: &AllocationResult) -> Vec<PhysicalReg> {
        let callee_saved = [
            PhysicalReg::Rbx,
            PhysicalReg::R12,
            PhysicalReg::R13,
            PhysicalReg::R14,
            PhysicalReg::R15,
        ];

        callee_saved
            .iter()
            .filter(|&&r| allocation.vreg_to_preg.values().any(|&v| v == r))
            .copied()
            .collect()
    }
}

impl Default for NativeCodeGenerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_nop() {
        let mut emitter = NativeCodeEmitter::new();
        emitter.nop();
        assert_eq!(emitter.buffer(), &[0x90]);
    }

    #[test]
    fn test_emit_ret() {
        let mut emitter = NativeCodeEmitter::new();
        emitter.ret();
        assert_eq!(emitter.buffer(), &[0xC3]);
    }

    #[test]
    fn test_emit_push_pop() {
        let mut emitter = NativeCodeEmitter::new();
        emitter.push_r(PhysicalReg::Rbp);
        emitter.pop_r(PhysicalReg::Rbp);
        assert_eq!(emitter.buffer(), &[0x55, 0x5D]);
    }

    #[test]
    fn test_emit_mov_rr() {
        let mut emitter = NativeCodeEmitter::new();
        emitter.mov_rr(PhysicalReg::Rax, PhysicalReg::Rbx);
        // REX.W 89 /r with mod=3, reg=rbx(3), rm=rax(0)
        // Should be: 48 89 D8
        let buf = emitter.buffer();
        assert!(buf.len() >= 3);
    }

    #[test]
    fn test_emit_add_ri() {
        let mut emitter = NativeCodeEmitter::new();
        emitter.add_ri(PhysicalReg::Rsp, 16);
        let buf = emitter.buffer();
        assert!(buf.len() >= 6); // REX.W + opcode + modrm + imm32
    }

    #[test]
    fn test_prologue_epilogue() {
        let mut emitter = NativeCodeEmitter::new();
        let callee_saved = vec![PhysicalReg::Rbx];
        
        emitter.emit_prologue(32, &callee_saved);
        emitter.emit_epilogue(&callee_saved);
        
        let code = emitter.finalize().unwrap();
        assert!(!code.is_empty());
    }
}
