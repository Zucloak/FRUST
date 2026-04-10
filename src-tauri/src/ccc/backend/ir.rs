//! # SSA Intermediate Representation
//!
//! Defines the core data structures for the Static Single Assignment (SSA) form
//! intermediate representation. Uses arena allocation for efficient memory management
//! and to avoid borrow checker conflicts with cyclic graph structures.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                    SSA IR STRUCTURE                         │
//! ├─────────────────────────────────────────────────────────────┤
//! │  Function                                                   │
//! │    ├── BasicBlock[] (ordered, with predecessors/successors) │
//! │    │     ├── Instruction[] (SSA form)                       │
//! │    │     │     ├── Opcode (operation)                       │
//! │    │     │     ├── Operand[] (SSA values)                   │
//! │    │     │     └── Result (SSA value produced)              │
//! │    │     └── Phi[] (at block entry for SSA merging)         │
//! │    └── Value[] (all SSA values with types)                  │
//! └─────────────────────────────────────────────────────────────┘
//! ```

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

// ─── Arena Allocation ───────────────────────────────────────────────────────

/// Stable index into an arena.
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Idx<T>(pub u32, #[serde(skip)] pub std::marker::PhantomData<T>);

// Manual implementations to allow Copy/Clone without requiring T: Copy/Clone
impl<T> Clone for Idx<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Idx<T> {}

impl<T> Idx<T> {
    pub fn new(idx: u32) -> Self {
        Self(idx, std::marker::PhantomData)
    }
    
    pub fn get(self) -> u32 {
        self.0
    }
    
    pub fn idx(self) -> u32 {
        self.0
    }
    
    pub fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Arena allocator for a single type.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arena<T> {
    items: Vec<T>,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }
    
    pub fn with_capacity(cap: usize) -> Self {
        Self { items: Vec::with_capacity(cap) }
    }
    
    pub fn alloc(&mut self, item: T) -> Idx<T> {
        let idx = self.items.len() as u32;
        self.items.push(item);
        Idx::new(idx)
    }
    
    pub fn get(&self, idx: Idx<T>) -> &T {
        &self.items[idx.0 as usize]
    }
    
    pub fn get_mut(&mut self, idx: Idx<T>) -> &mut T {
        &mut self.items[idx.0 as usize]
    }
    
    pub fn len(&self) -> usize {
        self.items.len()
    }
    
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    
    pub fn iter(&self) -> impl Iterator<Item = (Idx<T>, &T)> {
        self.items.iter().enumerate().map(|(i, t)| (Idx::new(i as u32), t))
    }
    
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Idx<T>, &mut T)> {
        self.items.iter_mut().enumerate().map(|(i, t)| (Idx::new(i as u32), t))
    }
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> std::ops::Index<Idx<T>> for Arena<T> {
    type Output = T;
    
    fn index(&self, idx: Idx<T>) -> &Self::Output {
        self.get(idx)
    }
}

impl<T> std::ops::IndexMut<Idx<T>> for Arena<T> {
    fn index_mut(&mut self, idx: Idx<T>) -> &mut Self::Output {
        self.get_mut(idx)
    }
}

// ─── Types ──────────────────────────────────────────────────────────────────

/// Primitive types for the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Type {
    Void,
    I1,      // Boolean
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Ptr,     // Generic pointer
    // Simplified array - element type as simple enum (no nested arrays for now)
    Array { elem_ty: SimpleType, size: u32 },
}

/// Simple types that can be array elements (no nesting)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SimpleType {
    Void,
    I1,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Ptr,
}

impl Type {
    pub fn size_bytes(&self) -> u32 {
        match self {
            Type::Void => 0,
            Type::I1 => 1,
            Type::I8 => 1,
            Type::I16 => 2,
            Type::I32 => 4,
            Type::I64 => 8,
            Type::F32 => 4,
            Type::F64 => 8,
            Type::Ptr => 8,
            Type::Array { elem_ty, size } => elem_ty.size_bytes() * size,
        }
    }
    
    pub fn is_integer(&self) -> bool {
        matches!(self, Type::I1 | Type::I8 | Type::I16 | Type::I32 | Type::I64)
    }
    
    pub fn is_float(&self) -> bool {
        matches!(self, Type::F32 | Type::F64)
    }
    
    pub fn is_pointer(&self) -> bool {
        matches!(self, Type::Ptr)
    }
}

impl SimpleType {
    pub fn size_bytes(&self) -> u32 {
        match self {
            SimpleType::Void => 0,
            SimpleType::I1 => 1,
            SimpleType::I8 => 1,
            SimpleType::I16 => 2,
            SimpleType::I32 => 4,
            SimpleType::I64 => 8,
            SimpleType::F32 => 4,
            SimpleType::F64 => 8,
            SimpleType::Ptr => 8,
        }
    }
}

// ─── SSA Values ─────────────────────────────────────────────────────────────

/// An SSA value - a unique identifier for a computed result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Value {
    /// The function this value belongs to.
    pub func: Idx<Function>,
    /// The unique SSA number within the function.
    pub num: u32,
    /// The type of this value.
    pub ty: Type,
}

impl Value {
    pub fn new(func: Idx<Function>, num: u32, ty: Type) -> Self {
        Self { func, num, ty }
    }
}

// ─── Operands ───────────────────────────────────────────────────────────────

/// An operand to an instruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Operand {
    /// An SSA value.
    Value(Value),
    /// A constant integer.
    ConstI(i64),
    /// A constant float (stored as bits for Eq/Hash).
    ConstF(u64), // f64 bits for Eq/Hash compatibility
    /// A constant pointer (address).
    ConstPtr(u64),
    /// Undefined/poison value.
    Undef,
}

impl Operand {
    /// Create a float operand from f64
    pub fn from_f64(val: f64) -> Self {
        Operand::ConstF(val.to_bits())
    }
    
    /// Get f64 value if this is a float constant
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Operand::ConstF(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        }
    }
    
    /// Compare for equality (handles float specially)
    pub fn eq_hash(&self) -> impl std::hash::Hash + '_ {
        self
    }
}

impl std::hash::Hash for Operand {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Operand::Value(v) => v.hash(state),
            Operand::ConstI(n) => n.hash(state),
            Operand::ConstF(bits) => bits.hash(state),
            Operand::ConstPtr(p) => p.hash(state),
            Operand::Undef => {}
        }
    }
}

impl Eq for Operand {}

impl PartialOrd for Operand {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Operand {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        
        // Compare discriminants first (variant type)
        let self_disc = std::mem::discriminant(self);
        let other_disc = std::mem::discriminant(other);
        
        // Use a simple approach: compare the variant indices
        let self_idx = match self {
            Operand::Value(_) => 0,
            Operand::ConstI(_) => 1,
            Operand::ConstF(_) => 2,
            Operand::ConstPtr(_) => 3,
            Operand::Undef => 4,
        };
        let other_idx = match other {
            Operand::Value(_) => 0,
            Operand::ConstI(_) => 1,
            Operand::ConstF(_) => 2,
            Operand::ConstPtr(_) => 3,
            Operand::Undef => 4,
        };
        
        match self_idx.cmp(&other_idx) {
            Ordering::Equal => {},
            ord => return ord,
        }
        
        match (self, other) {
            (Operand::Value(a), Operand::Value(b)) => a.cmp(b),
            (Operand::ConstI(a), Operand::ConstI(b)) => a.cmp(b),
            (Operand::ConstF(a), Operand::ConstF(b)) => a.cmp(b),
            (Operand::ConstPtr(a), Operand::ConstPtr(b)) => a.cmp(b),
            (Operand::Undef, Operand::Undef) => Ordering::Equal,
            _ => Ordering::Equal,
        }
    }
}

impl Operand {
    pub fn ty(&self, value_types: &HashMap<Value, Type>) -> Type {
        match self {
            Operand::Value(v) => v.ty,
            Operand::ConstI(_) => Type::I64,
            Operand::ConstF(_) => Type::F64,
            Operand::ConstPtr(_) => Type::Ptr,
            Operand::Undef => Type::Void,
        }
    }
    
    pub fn as_value(&self) -> Option<Value> {
        match self {
            Operand::Value(v) => Some(*v),
            _ => None,
        }
    }
    
    pub fn as_const_i(&self) -> Option<i64> {
        match self {
            Operand::ConstI(n) => Some(*n),
            _ => None,
        }
    }
    
    pub fn as_const_f(&self) -> Option<f64> {
        self.as_f64()
    }
}

// ─── Opcodes ────────────────────────────────────────────────────────────────

/// All supported operations in the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Opcode {
    // Control flow
    Ret,
    Br,           // Unconditional branch
    BrCond,       // Conditional branch
    Switch,
    Unreachable,
    
    // Arithmetic (binary)
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,          // Arithmetic right shift
    
    // Floating point
    FAdd,
    FSub,
    FMul,
    FDiv,
    FRem,
    
    // Comparison
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    FCmp,         // Float comparison
    Cmp,          // Generic comparison returning comparison result
    
    // Set comparison results
    SetEq,
    SetNe,
    SetLt,
    SetGt,
    SetLe,
    SetGe,
    
    // Memory
    Alloca,
    Load,
    Store,
    GetElementPtr,
    Memcpy,
    Memset,
    Fence,
    
    // Conversion
    Trunc,
    ZExt,         // Zero extend
    SExt,         // Sign extend
    FpToUi,       // Float to unsigned int
    FpToSi,       // Float to signed int
    UiToFp,       // Unsigned int to float
    SiToFp,       // Signed int to float
    PtrToInt,
    IntToPtr,
    BitCast,
    
    // Function calls
    Call,
    Invoke,
    
    // Other
    Phi,
    Select,       // Ternary: select(cond, true_val, false_val)
    Copy,
    Nop,          // No operation
}

impl Opcode {
    pub fn is_terminator(&self) -> bool {
        matches!(self, Opcode::Ret | Opcode::Br | Opcode::BrCond | Opcode::Switch | Opcode::Unreachable)
    }
    
    pub fn is_binary(&self) -> bool {
        matches!(self, 
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Rem |
            Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Shl | Opcode::Shr | Opcode::Sar |
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FRem
        )
    }
    
    pub fn is_comparison(&self) -> bool {
        matches!(self, Opcode::Eq | Opcode::Ne | Opcode::Lt | Opcode::Le | Opcode::Gt | Opcode::Ge | Opcode::FCmp)
    }
    
    pub fn is_memory(&self) -> bool {
        matches!(self, Opcode::Alloca | Opcode::Load | Opcode::Store | Opcode::GetElementPtr | Opcode::Memcpy | Opcode::Memset)
    }
    
    pub fn num_operands(&self) -> usize {
        match self {
            Opcode::Ret => 1,
            Opcode::Br => 0,
            Opcode::BrCond => 3,
            Opcode::Switch => 2,
            Opcode::Unreachable => 0,
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Rem |
            Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Shl | Opcode::Shr | Opcode::Sar |
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FRem => 2,
            Opcode::Eq | Opcode::Ne | Opcode::Lt | Opcode::Le | Opcode::Gt | Opcode::Ge | Opcode::FCmp |
            Opcode::Cmp | Opcode::SetEq | Opcode::SetNe | Opcode::SetLt | Opcode::SetGt |
            Opcode::SetLe | Opcode::SetGe => 2,
            Opcode::Alloca => 1,
            Opcode::Load => 1,
            Opcode::Store => 2,
            Opcode::GetElementPtr => 2, // base + index (variable for arrays)
            Opcode::Memcpy | Opcode::Memset => 3,
            Opcode::Trunc | Opcode::ZExt | Opcode::SExt |
            Opcode::FpToUi | Opcode::FpToSi | Opcode::UiToFp | Opcode::SiToFp |
            Opcode::PtrToInt | Opcode::IntToPtr | Opcode::BitCast => 1,
            Opcode::Call => 0, // Variable
            Opcode::Invoke => 0, // Variable
            Opcode::Phi => 0, // Variable
            Opcode::Select => 3,
            Opcode::Copy => 1,
            Opcode::Nop => 0,
            Opcode::Fence => 0,
        }
    }
}

// ─── Instructions ───────────────────────────────────────────────────────────

/// An instruction in SSA form.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Instruction {
    /// The operation to perform.
    pub opcode: Opcode,
    /// Input operands.
    pub operands: Vec<Operand>,
    /// The SSA value produced (if any).
    pub result: Option<Value>,
    /// Type of the result (if any).
    pub ty: Type,
    /// Source location for debugging.
    pub loc: Option<SourceLoc>,
    /// Use count for DCE.
    pub use_count: u32,
}

impl Instruction {
    pub fn new(opcode: Opcode, operands: Vec<Operand>, result: Option<Value>, ty: Type) -> Self {
        Self {
            opcode,
            operands,
            result,
            ty,
            loc: None,
            use_count: 0,
        }
    }
    
    pub fn with_loc(mut self, loc: SourceLoc) -> Self {
        self.loc = Some(loc);
        self
    }
    
    pub fn produces_value(&self) -> bool {
        self.result.is_some() && self.ty != Type::Void
    }
    
    pub fn uses_value(&self, v: Value) -> bool {
        self.operands.iter().any(|op| op.as_value() == Some(v))
    }
    
    pub fn used_values(&self) -> impl Iterator<Item = Value> + '_ {
        self.operands.iter().filter_map(|op| op.as_value())
    }
}

/// Source location for debugging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceLoc {
    pub file: u32,  // Index into string table
    pub line: u32,
    pub col: u32,
}

// ─── Phi Nodes ──────────────────────────────────────────────────────────────

/// A Phi (Φ) node for SSA value merging at control flow joins.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Phi {
    /// The SSA value produced.
    pub result: Value,
    /// Incoming values, one per predecessor block.
    pub incoming: Vec<(Value, Idx<BasicBlock>)>,
    /// Type of the phi result.
    pub ty: Type,
}

impl Phi {
    pub fn new(result: Value, ty: Type) -> Self {
        Self {
            result,
            incoming: Vec::new(),
            ty,
        }
    }
    
    pub fn add_incoming(&mut self, value: Value, block: Idx<BasicBlock>) {
        self.incoming.push((value, block));
    }
}

// ─── Basic Blocks ───────────────────────────────────────────────────────────

/// A basic block - a sequence of instructions with a single entry and exit.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BasicBlock {
    /// Block label/name.
    pub name: String,
    /// Instructions in this block (excluding phi nodes).
    pub instructions: Vec<Idx<Instruction>>,
    /// Phi nodes at the start of this block.
    pub phis: Vec<Phi>,
    /// Predecessor blocks.
    pub predecessors: Vec<Idx<BasicBlock>>,
    /// Successor blocks.
    pub successors: Vec<Idx<BasicBlock>>,
    /// Dominator (immediate).
    pub dominator: Option<Idx<BasicBlock>>,
    /// Dominance frontier.
    pub dominance_frontier: Vec<Idx<BasicBlock>>,
    /// Dominated blocks.
    pub dominated: Vec<Idx<BasicBlock>>,
    /// Is this the entry block?
    pub is_entry: bool,
    /// Is this an exit block?
    pub is_exit: bool,
}

impl BasicBlock {
    pub fn new(name: String) -> Self {
        Self {
            name,
            instructions: Vec::new(),
            phis: Vec::new(),
            predecessors: Vec::new(),
            successors: Vec::new(),
            dominator: None,
            dominance_frontier: Vec::new(),
            dominated: Vec::new(),
            is_entry: false,
            is_exit: false,
        }
    }
    
    pub fn add_instruction(&mut self, inst: Idx<Instruction>) {
        self.instructions.push(inst);
    }
    
    pub fn add_phi(&mut self, phi: Phi) {
        self.phis.push(phi);
    }
    
    pub fn terminator(&self) -> Option<Idx<Instruction>> {
        self.instructions.last().copied()
    }
    
    pub fn is_sealed(&self) -> bool {
        // A block is sealed when all its predecessors are known
        !self.predecessors.is_empty() || self.is_entry
    }
}

// ─── Functions ──────────────────────────────────────────────────────────────

/// A function in the IR.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Function {
    /// Function name.
    pub name: String,
    /// Return type.
    pub return_type: Type,
    /// Parameter types and names.
    pub params: Vec<(Type, String)>,
    /// Basic blocks.
    pub blocks: Vec<Idx<BasicBlock>>,
    /// Entry block.
    pub entry: Option<Idx<BasicBlock>>,
    /// Next SSA value number.
    pub next_value: u32,
    /// Is this function external (declared but not defined)?
    pub is_external: bool,
    /// Linkage type.
    pub linkage: Linkage,
}

impl Function {
    pub fn new(name: String, return_type: Type, params: Vec<(Type, String)>) -> Self {
        Self {
            name,
            return_type,
            params,
            blocks: Vec::new(),
            entry: None,
            next_value: 0,
            is_external: false,
            linkage: Linkage::External,
        }
    }
    
    pub fn allocate_value(&mut self, ty: Type) -> Value {
        let num = self.next_value;
        self.next_value += 1;
        Value::new(Idx::new(0), num, ty) // Function index set later
    }
}

/// Function linkage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Linkage {
    External,
    Internal,
    Private,
    LinkOnce,
    Weak,
}

// ─── Module ─────────────────────────────────────────────────────────────────

/// A compilation unit containing functions and global data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Module {
    /// Module name.
    pub name: String,
    /// Functions in this module.
    pub functions: Arena<Function>,
    /// Global variables.
    pub globals: Arena<Global>,
    /// String table for debug info.
    pub strings: Vec<String>,
}

impl Module {
    pub fn new(name: String) -> Self {
        Self {
            name,
            functions: Arena::new(),
            globals: Arena::new(),
            strings: Vec::new(),
        }
    }
    
    pub fn add_function(&mut self, func: Function) -> Idx<Function> {
        self.functions.alloc(func)
    }
    
    pub fn add_global(&mut self, global: Global) -> Idx<Global> {
        self.globals.alloc(global)
    }
    
    pub fn add_string(&mut self, s: &str) -> u32 {
        let idx = self.strings.len() as u32;
        self.strings.push(s.to_string());
        idx
    }
}

/// A global variable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Global {
    pub name: String,
    pub ty: Type,
    pub initializer: Option<ConstantValue>,
    pub linkage: Linkage,
    pub is_constant: bool,
}

/// Constant values for initializers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ConstantValue {
    Int(i64),
    Float(f64),
    Ptr(u64),
    Array(Vec<ConstantValue>),
    Struct(Vec<ConstantValue>),
    Zero,
    Undef,
}

// ─── IR Graph ───────────────────────────────────────────────────────────────

/// The complete IR graph with all arenas.
#[derive(Debug, Clone)]
pub struct IrGraph {
    /// The module.
    pub module: Module,
    /// Instruction arena.
    pub instructions: Arena<Instruction>,
    /// Basic block arena.
    pub blocks: Arena<BasicBlock>,
    /// Value types.
    pub value_types: HashMap<Value, Type>,
    /// Use-def chains: value -> instructions that use it.
    pub use_def: HashMap<Value, Vec<Idx<Instruction>>>,
    /// Def-use chains: value -> instruction that defines it.
    pub def_use: HashMap<Value, Idx<Instruction>>,
}

impl IrGraph {
    pub fn new(module_name: String) -> Self {
        Self {
            module: Module::new(module_name),
            instructions: Arena::new(),
            blocks: Arena::new(),
            value_types: HashMap::new(),
            use_def: HashMap::new(),
            def_use: HashMap::new(),
        }
    }
    
    pub fn alloc_instruction(&mut self, inst: Instruction) -> Idx<Instruction> {
        // Update use-def chains
        if let Some(result) = inst.result {
            self.value_types.insert(result, inst.ty);
        }
        
        for operand in &inst.operands {
            if let Some(v) = operand.as_value() {
                self.use_def.entry(v).or_default();
            }
        }
        
        self.instructions.alloc(inst)
    }
    
    pub fn alloc_block(&mut self, block: BasicBlock) -> Idx<BasicBlock> {
        self.blocks.alloc(block)
    }
    
    pub fn add_function(&mut self, func: Function) -> Idx<Function> {
        self.module.add_function(func)
    }
    
    /// Get the functions arena
    pub fn functions(&self) -> &Arena<Function> {
        &self.module.functions
    }
    
    /// Get mutable access to functions arena
    pub fn functions_mut(&mut self) -> &mut Arena<Function> {
        &mut self.module.functions
    }
    
    /// Get the globals arena
    pub fn globals(&self) -> &Arena<Global> {
        &self.module.globals
    }
    
    /// Get mutable access to globals arena
    pub fn globals_mut(&mut self) -> &mut Arena<Global> {
        &mut self.module.globals
    }
    
    /// Add a global variable
    pub fn add_global(&mut self, global: Global) -> Idx<Global> {
        self.module.add_global(global)
    }
    
    /// Compute dominators for all blocks in a function.
    pub fn compute_dominators(&mut self, func: Idx<Function>) {
        let function = &self.module.functions[func];
        let entry = match function.entry {
            Some(e) => e,
            None => return,
        };
        
        // Initialize: entry block dominates itself
        self.blocks[entry].dominator = Some(entry);
        
        // Collect all blocks
        let mut blocks: Vec<Idx<BasicBlock>> = function.blocks.clone();
        
        // Iterate until fixed point
        let mut changed = true;
        while changed {
            changed = false;
            
            for &block in &blocks {
                if block == entry {
                    continue;
                }
                
                // Find common dominator of all predecessors
                let preds: Vec<_> = self.blocks[block]
                    .predecessors
                    .iter()
                    .filter(|&&p| self.blocks[p].dominator.is_some())
                    .copied()
                    .collect();
                
                if preds.is_empty() {
                    continue;
                }
                
                let mut idom = preds[0];
                for &pred in &preds[1..] {
                    idom = self.intersect_dominators(idom, pred);
                }
                
                if self.blocks[block].dominator != Some(idom) {
                    self.blocks[block].dominator = Some(idom);
                    changed = true;
                }
            }
        }
        
        // Build dominator tree children
        for &block in &blocks {
            if let Some(dom) = self.blocks[block].dominator {
                if dom != block {
                    self.blocks[dom].dominated.push(block);
                }
            }
        }
    }
    
    /// Compute dominance frontier for all blocks.
    pub fn compute_dominance_frontier(&mut self, func: Idx<Function>) {
        let function = &self.module.functions[func];
        
        // Collect all blocks and their predecessors first to avoid borrow issues
        let block_data: Vec<(Idx<BasicBlock>, Vec<Idx<BasicBlock>>)> = function.blocks.iter()
            .map(|&block| (block, self.blocks[block].predecessors.clone()))
            .collect();
        
        for (block, predecessors) in block_data {
            if predecessors.len() >= 2 {
                for pred in predecessors {
                    let mut runner = pred;
                    loop {
                        let runner_dom = self.blocks[runner].dominator;
                        if runner_dom == Some(block) {
                            break;
                        }
                        
                        // Add block to runner's dominance frontier
                        if !self.blocks[runner].dominance_frontier.contains(&block) {
                            self.blocks[runner].dominance_frontier.push(block);
                        }
                        
                        runner = match runner_dom {
                            Some(d) => d,
                            None => break,
                        };
                    }
                }
            }
        }
    }
    
    /// Intersect two dominator paths.
    fn intersect_dominators(&self, mut a: Idx<BasicBlock>, mut b: Idx<BasicBlock>) -> Idx<BasicBlock> {
        while a != b {
            while a > b {
                a = match self.blocks[a].dominator {
                    Some(d) => d,
                    None => return a,
                };
            }
            while b > a {
                b = match self.blocks[b].dominator {
                    Some(d) => d,
                    None => return b,
                };
            }
        }
        a
    }
    
    /// Get all uses of a value.
    pub fn get_uses(&self, v: Value) -> Vec<Idx<Instruction>> {
        self.use_def.get(&v).cloned().unwrap_or_default()
    }
    
    /// Update use-def chains after an instruction is added.
    pub fn update_uses(&mut self, inst_idx: Idx<Instruction>) {
        let inst = &self.instructions[inst_idx];
        for operand in &inst.operands {
            if let Some(v) = operand.as_value() {
                self.use_def.entry(v).or_default().push(inst_idx);
            }
        }
    }
}

impl Default for IrGraph {
    fn default() -> Self {
        Self::new("default".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_allocation() {
        let mut arena: Arena<Instruction> = Arena::new();
        
        let inst = Instruction::new(Opcode::Add, vec![], None, Type::I32);
        let idx = arena.alloc(inst);
        
        assert_eq!(idx.get(), 0);
        assert_eq!(arena.len(), 1);
    }

    #[test]
    fn test_basic_block_creation() {
        let block = BasicBlock::new("entry".to_string());
        assert!(block.instructions.is_empty());
        assert!(block.phis.is_empty());
        assert!(block.predecessors.is_empty());
    }

    #[test]
    fn test_function_value_allocation() {
        let mut func = Function::new("test".to_string(), Type::I32, vec![]);
        
        let v1 = func.allocate_value(Type::I32);
        let v2 = func.allocate_value(Type::I64);
        
        assert_eq!(v1.num, 0);
        assert_eq!(v2.num, 1);
    }

    #[test]
    fn test_ir_graph() {
        let mut graph = IrGraph::new("test_module".to_string());
        
        let func = Function::new("main".to_string(), Type::I32, vec![]);
        let func_idx = graph.add_function(func);
        
        let block = BasicBlock::new("entry".to_string());
        let block_idx = graph.alloc_block(block);
        
        assert_eq!(graph.module.functions.len(), 1);
        assert_eq!(graph.blocks.len(), 1);
    }
}
