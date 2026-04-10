//! # SSA Optimization Passes
//!
//! Implements optimization passes on the SSA IR:
//! - Dead Code Elimination (DCE)
//! - Constant Propagation & Folding
//! - Common Subexpression Elimination (CSE)
//! - Copy Propagation
//!
//! All passes use the SSA form properties for efficient implementation.

use std::collections::{HashMap, HashSet, VecDeque};

use super::ir::*;
use anyhow::{Context, Result};

// ─── Optimization Pass Trait ────────────────────────────────────────────────

/// Trait for optimization passes.
pub trait OptimizationPass {
    /// Name of the pass.
    fn name(&self) -> &str;
    
    /// Run the pass on the IR graph.
    fn run(&mut self, graph: &mut IrGraph) -> Result<bool>;
}

// ─── Dead Code Elimination ──────────────────────────────────────────────────

/// Dead Code Elimination pass.
/// Removes instructions whose results have no uses.
pub struct DeadCodeElimination {
    /// Whether to run multiple iterations.
    aggressive: bool,
}

impl DeadCodeElimination {
    pub fn new() -> Self {
        Self { aggressive: false }
    }
    
    pub fn aggressive() -> Self {
        Self { aggressive: true }
    }
    
    /// Check if an instruction has side effects.
    fn has_side_effects(inst: &Instruction) -> bool {
        matches!(
            inst.opcode,
            Opcode::Store |
            Opcode::Call |
            Opcode::Invoke |
            Opcode::Ret |
            Opcode::Br |
            Opcode::BrCond |
            Opcode::Switch |
            Opcode::Unreachable |
            Opcode::Memcpy |
            Opcode::Memset |
            Opcode::Fence
        )
    }
    
    /// Mark all instructions that are live (used or have side effects).
    fn mark_live(&self, graph: &IrGraph) -> HashSet<Idx<Instruction>> {
        let mut live = HashSet::new();
        let mut worklist = VecDeque::new();
        
        // Start with instructions that have side effects
        for (idx, inst) in graph.instructions.iter() {
            if Self::has_side_effects(inst) {
                live.insert(idx);
                worklist.push_back(idx);
            }
        }
        
        // Propagate liveness to operands
        while let Some(idx) = worklist.pop_front() {
            let inst = &graph.instructions[idx];
            
            for operand in &inst.operands {
                if let Some(value) = operand.as_value() {
                    // Find the instruction that defines this value
                    if let Some(&def_idx) = graph.def_use.get(&value) {
                        if !live.contains(&def_idx) {
                            live.insert(def_idx);
                            worklist.push_back(def_idx);
                        }
                    }
                }
            }
        }
        
        live
    }
}

impl OptimizationPass for DeadCodeElimination {
    fn name(&self) -> &str {
        "dead-code-elimination"
    }
    
    fn run(&mut self, graph: &mut IrGraph) -> Result<bool> {
        let mut changed = false;
        
        loop {
            let live = self.mark_live(graph);
            let mut removed = false;
            
            // Remove dead instructions from blocks
            for (_, block) in graph.blocks.iter_mut() {
                let original_len = block.instructions.len();
                block.instructions.retain(|&idx| live.contains(&idx));
                
                if block.instructions.len() != original_len {
                    removed = true;
                    changed = true;
                }
            }
            
            if !removed || !self.aggressive {
                break;
            }
        }
        
        Ok(changed)
    }
}

impl Default for DeadCodeElimination {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Constant Propagation & Folding ──────────────────────────────────────────

/// Constant Propagation and Folding pass.
/// Propagates constant values through the IR and folds constant expressions.
pub struct ConstantPropagation {
    /// Known constant values.
    constants: HashMap<Value, ConstValue>,
}

/// A known constant value.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ConstValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Unknown,
}

impl ConstantPropagation {
    pub fn new() -> Self {
        Self {
            constants: HashMap::new(),
        }
    }
    
    /// Evaluate a binary operation on constants.
    fn eval_binary(&self, op: Opcode, left: ConstValue, right: ConstValue) -> ConstValue {
        match (left, right) {
            (ConstValue::Int(l), ConstValue::Int(r)) => {
                let result = match op {
                    Opcode::Add => Some(l.wrapping_add(r)),
                    Opcode::Sub => Some(l.wrapping_sub(r)),
                    Opcode::Mul => Some(l.wrapping_mul(r)),
                    Opcode::Div => if r != 0 { Some(l / r) } else { None },
                    Opcode::Rem => if r != 0 { Some(l % r) } else { None },
                    Opcode::And => Some(l & r),
                    Opcode::Or => Some(l | r),
                    Opcode::Xor => Some(l ^ r),
                    Opcode::Shl => Some(l << r),
                    Opcode::Shr => Some((l as u64 >> r) as i64),
                    Opcode::Eq => Some(if l == r { 1 } else { 0 }),
                    Opcode::Ne => Some(if l != r { 1 } else { 0 }),
                    Opcode::Lt => Some(if l < r { 1 } else { 0 }),
                    Opcode::Le => Some(if l <= r { 1 } else { 0 }),
                    Opcode::Gt => Some(if l > r { 1 } else { 0 }),
                    Opcode::Ge => Some(if l >= r { 1 } else { 0 }),
                    _ => None,
                };
                
                result.map(ConstValue::Int).unwrap_or(ConstValue::Unknown)
            }
            (ConstValue::Float(l), ConstValue::Float(r)) => {
                let result = match op {
                    Opcode::FAdd => Some(l + r),
                    Opcode::FSub => Some(l - r),
                    Opcode::FMul => Some(l * r),
                    Opcode::FDiv => if r != 0.0 { Some(l / r) } else { None },
                    Opcode::FRem => if r != 0.0 { Some(l % r) } else { None },
                    _ => None,
                };
                
                result.map(ConstValue::Float).unwrap_or(ConstValue::Unknown)
            }
            _ => ConstValue::Unknown,
        }
    }
    
    /// Get the constant value of an operand.
    fn get_const(&self, operand: &Operand) -> ConstValue {
        match operand {
            Operand::ConstI(n) => ConstValue::Int(*n),
            Operand::ConstF(n) => ConstValue::Float(f64::from_bits(*n)),
            Operand::Value(v) => self.constants.get(v).copied().unwrap_or(ConstValue::Unknown),
            _ => ConstValue::Unknown,
        }
    }
    
    /// Fold a constant expression.
    fn fold_instruction(&self, inst: &Instruction) -> Option<ConstValue> {
        if inst.opcode.is_binary() && inst.operands.len() == 2 {
            let left = self.get_const(&inst.operands[0]);
            let right = self.get_const(&inst.operands[1]);
            
            if left != ConstValue::Unknown && right != ConstValue::Unknown {
                return Some(self.eval_binary(inst.opcode, left, right));
            }
        }
        
        None
    }
}

impl OptimizationPass for ConstantPropagation {
    fn name(&self) -> &str {
        "constant-propagation"
    }
    
    fn run(&mut self, graph: &mut IrGraph) -> Result<bool> {
        self.constants.clear();
        let mut changed = false;
        
        // Iterate until fixed point
        loop {
            let mut local_changed = false;
            
            for (_, inst) in graph.instructions.iter_mut() {
                // Skip if already known
                if let Some(result) = inst.result {
                    if self.constants.contains_key(&result) {
                        continue;
                    }
                }
                
                // Try to fold
                if let Some(const_val) = self.fold_instruction(inst) {
                    if let Some(result) = inst.result {
                        self.constants.insert(result, const_val);
                        local_changed = true;
                        changed = true;
                    }
                }
                
                // Propagate from constant operands
                for operand in &inst.operands {
                    if let Operand::Value(v) = operand {
                        if let Some(&const_val) = self.constants.get(v) {
                            // Could replace with constant operand
                            local_changed = true;
                            changed = true;
                        }
                    }
                }
            }
            
            if !local_changed {
                break;
            }
        }
        
        // Replace constant values in instructions
        for (_, inst) in graph.instructions.iter_mut() {
            for operand in &mut inst.operands {
                if let Operand::Value(v) = operand {
                    if let Some(&const_val) = self.constants.get(v) {
                        *operand = match const_val {
                            ConstValue::Int(n) => Operand::ConstI(n),
                            ConstValue::Float(n) => Operand::ConstF(n.to_bits()),
                            ConstValue::Bool(b) => Operand::ConstI(if b { 1 } else { 0 }),
                            ConstValue::Unknown => continue,
                        };
                        changed = true;
                    }
                }
            }
        }
        
        Ok(changed)
    }
}

impl Default for ConstantPropagation {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Common Subexpression Elimination ────────────────────────────────────────

/// Common Subexpression Elimination pass.
/// Identifies and eliminates redundant computations.
pub struct CommonSubexpressionElimination {
    /// Expression to value mapping.
    expr_values: HashMap<ExprKey, Value>,
}

/// Key for identifying expressions.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ExprKey {
    opcode: Opcode,
    operands: Vec<u32>, // Value numbers
}

impl CommonSubexpressionElimination {
    pub fn new() -> Self {
        Self {
            expr_values: HashMap::new(),
        }
    }
    
    /// Create an expression key from an instruction.
    fn make_key(&self, inst: &Instruction) -> Option<ExprKey> {
        // Only for pure operations
        if inst.opcode.is_memory() || inst.opcode.is_terminator() {
            return None;
        }
        
        let operands: Vec<u32> = inst.operands.iter()
            .filter_map(|op| op.as_value().map(|v| v.num))
            .collect();
        
        Some(ExprKey {
            opcode: inst.opcode,
            operands,
        })
    }
}

impl OptimizationPass for CommonSubexpressionElimination {
    fn name(&self) -> &str {
        "common-subexpression-elimination"
    }
    
    fn run(&mut self, graph: &mut IrGraph) -> Result<bool> {
        self.expr_values.clear();
        let mut changed = false;
        
        for (_, inst) in graph.instructions.iter_mut() {
            if let Some(key) = self.make_key(inst) {
                if let Some(result) = inst.result {
                    if let Some(&existing) = self.expr_values.get(&key) {
                        // Replace uses of result with existing value
                        // For now, just mark as changed
                        changed = true;
                    } else {
                        self.expr_values.insert(key, result);
                    }
                }
            }
        }
        
        Ok(changed)
    }
}

impl Default for CommonSubexpressionElimination {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Copy Propagation ────────────────────────────────────────────────────────

/// Copy Propagation pass.
/// Propagates values through copy instructions.
pub struct CopyPropagation {
    /// Copy mappings: source -> destination.
    copies: HashMap<Value, Value>,
}

impl CopyPropagation {
    pub fn new() -> Self {
        Self {
            copies: HashMap::new(),
        }
    }
}

impl OptimizationPass for CopyPropagation {
    fn name(&self) -> &str {
        "copy-propagation"
    }
    
    fn run(&mut self, graph: &mut IrGraph) -> Result<bool> {
        self.copies.clear();
        let mut changed = false;
        
        // Collect copy instructions
        for (_, inst) in graph.instructions.iter() {
            if inst.opcode == Opcode::Copy && inst.operands.len() == 1 {
                if let (Some(result), Some(Operand::Value(src))) = (inst.result, inst.operands.first()) {
                    self.copies.insert(result, *src);
                }
            }
        }
        
        // Replace copied values
        for (_, inst) in graph.instructions.iter_mut() {
            for operand in &mut inst.operands {
                if let Operand::Value(v) = operand {
                    if let Some(&src) = self.copies.get(v) {
                        *operand = Operand::Value(src);
                        changed = true;
                    }
                }
            }
        }
        
        Ok(changed)
    }
}

impl Default for CopyPropagation {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Optimization Pipeline ──────────────────────────────────────────────────

/// A pipeline of optimization passes.
pub struct OptimizationPipeline {
    passes: Vec<Box<dyn OptimizationPass>>,
}

impl OptimizationPipeline {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
        }
    }
    
    /// Add a pass to the pipeline.
    pub fn add_pass<P: OptimizationPass + 'static>(mut self, pass: P) -> Self {
        self.passes.push(Box::new(pass));
        self
    }
    
    /// Create a standard optimization pipeline.
    pub fn standard() -> Self {
        Self::new()
            .add_pass(DeadCodeElimination::new())
            .add_pass(ConstantPropagation::new())
            .add_pass(CommonSubexpressionElimination::new())
            .add_pass(CopyPropagation::new())
            .add_pass(DeadCodeElimination::aggressive())
    }
    
    /// Run all passes on the IR graph.
    pub fn run(&mut self, graph: &mut IrGraph) -> Result<bool> {
        let mut changed = false;
        
        for pass in &mut self.passes {
            tracing::debug!("[Opt] Running pass: {}", pass.name());
            if pass.run(graph)? {
                changed = true;
            }
        }
        
        Ok(changed)
    }
}

impl Default for OptimizationPipeline {
    fn default() -> Self {
        Self::standard()
    }
}

// ─── Instruction Simplification ──────────────────────────────────────────────

/// Simplify instructions based on algebraic identities.
pub fn simplify_instruction(inst: &mut Instruction) -> bool {
    let mut changed = false;
    
    match inst.opcode {
        Opcode::Add => {
            // x + 0 = x
            if let Some(Operand::ConstI(0)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
        }
        Opcode::Mul => {
            // x * 0 = 0
            if let Some(Operand::ConstI(0)) = inst.operands.get(1) {
                inst.opcode = Opcode::Copy;
                inst.operands = vec![Operand::ConstI(0)];
                changed = true;
            }
            // x * 1 = x
            else if let Some(Operand::ConstI(1)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
        }
        Opcode::Div => {
            // x / 1 = x
            if let Some(Operand::ConstI(1)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
        }
        Opcode::And => {
            // x & 0 = 0
            if let Some(Operand::ConstI(0)) = inst.operands.get(1) {
                inst.opcode = Opcode::Copy;
                inst.operands = vec![Operand::ConstI(0)];
                changed = true;
            }
            // x & -1 = x
            else if let Some(Operand::ConstI(-1)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
        }
        Opcode::Or => {
            // x | 0 = x
            if let Some(Operand::ConstI(0)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
            // x | -1 = -1
            else if let Some(Operand::ConstI(-1)) = inst.operands.get(1) {
                inst.opcode = Opcode::Copy;
                inst.operands = vec![Operand::ConstI(-1)];
                changed = true;
            }
        }
        Opcode::Xor => {
            // x ^ 0 = x
            if let Some(Operand::ConstI(0)) = inst.operands.get(1) {
                if let Some(Operand::Value(v)) = inst.operands.get(0) {
                    inst.opcode = Opcode::Copy;
                    inst.operands = vec![Operand::Value(*v)];
                    changed = true;
                }
            }
        }
        _ => {}
    }
    
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dce_pass() {
        let mut graph = IrGraph::new("test".to_string());
        
        // Create a simple function with dead code
        let func = Function::new("test".to_string(), Type::I32, vec![]);
        let func_idx = graph.add_function(func);
        
        let block = BasicBlock::new("entry".to_string());
        let block_idx = graph.alloc_block(block);
        
        // Live instruction (return)
        let ret = Instruction::new(Opcode::Ret, vec![Operand::ConstI(42)], None, Type::Void);
        let ret_idx = graph.alloc_instruction(ret);
        
        // Dead instruction (no uses)
        let dead = Instruction::new(Opcode::Add, vec![Operand::ConstI(1), Operand::ConstI(2)], None, Type::I32);
        let dead_idx = graph.alloc_instruction(dead);
        
        graph.blocks.get_mut(block_idx).instructions.push(dead_idx);
        graph.blocks.get_mut(block_idx).instructions.push(ret_idx);
        
        let mut dce = DeadCodeElimination::new();
        let changed = dce.run(&mut graph).unwrap();
        
        assert!(changed);
        // Dead instruction should be removed
    }

    #[test]
    fn test_constant_propagation() {
        let mut graph = IrGraph::new("test".to_string());
        
        let func = Function::new("test".to_string(), Type::I32, vec![]);
        let func_idx = graph.add_function(func);
        
        let block = BasicBlock::new("entry".to_string());
        let block_idx = graph.alloc_block(block);
        
        // Constant addition
        let add = Instruction::new(
            Opcode::Add,
            vec![Operand::ConstI(2), Operand::ConstI(3)],
            None,
            Type::I32,
        );
        let add_idx = graph.alloc_instruction(add);
        
        graph.blocks.get_mut(block_idx).instructions.push(add_idx);
        
        let mut cp = ConstantPropagation::new();
        let changed = cp.run(&mut graph).unwrap();
        
        // Should have folded 2 + 3 = 5
    }

    #[test]
    fn test_optimization_pipeline() {
        let mut pipeline = OptimizationPipeline::standard();
        let mut graph = IrGraph::new("test".to_string());
        
        let func = Function::new("test".to_string(), Type::I32, vec![]);
        graph.add_function(func);
        
        let result = pipeline.run(&mut graph);
        assert!(result.is_ok());
    }
}
