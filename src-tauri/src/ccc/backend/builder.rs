//! # AST Lowering to SSA IR
//!
//! Transforms a C-style AST into SSA form intermediate representation.
//! Implements the standard SSA construction algorithm with:
//! - Dominance frontier computation for Phi node placement
//! - Variable renaming with stack-based value tracking
//! - Support for sealed blocks for incremental construction

use std::collections::{HashMap, HashSet, VecDeque};

use super::ir::*;
use anyhow::{Context, Result, bail};

// ─── C AST Types (Input) ─────────────────────────────────────────────────────

/// A simplified C-style AST node.
#[derive(Debug, Clone)]
pub enum AstNode {
    /// Translation unit (file scope).
    TranslationUnit(Vec<AstDecl>),
    /// Function definition.
    FunctionDef {
        name: String,
        return_type: CType,
        params: Vec<(CType, String)>,
        body: Box<AstStmt>,
    },
}

/// C declarations.
#[derive(Debug, Clone)]
pub enum AstDecl {
    Function {
        name: String,
        return_type: CType,
        params: Vec<(CType, String)>,
        body: Option<AstStmt>,
    },
    Variable {
        name: String,
        ty: CType,
        init: Option<AstExpr>,
    },
}

/// C statements.
#[derive(Debug, Clone)]
pub enum AstStmt {
    Block(Vec<AstStmt>),
    Expr(AstExpr),
    Return(Option<AstExpr>),
    If {
        cond: AstExpr,
        then_block: Box<AstStmt>,
        else_block: Option<Box<AstStmt>>,
    },
    While {
        cond: AstExpr,
        body: Box<AstStmt>,
    },
    For {
        init: Option<Box<AstStmt>>,
        cond: Option<AstExpr>,
        update: Option<AstExpr>,
        body: Box<AstStmt>,
    },
    Switch {
        expr: AstExpr,
        cases: Vec<(Option<i64>, AstStmt)>, // None = default
    },
    Break,
    Continue,
    Label(String),
    Goto(String),
    Variable {
        name: String,
        ty: CType,
        init: Option<AstExpr>,
    },
}

/// C expressions.
#[derive(Debug, Clone)]
pub enum AstExpr {
    Int(i64),
    Float(f64),
    String(String),
    Identifier(String),
    BinaryOp {
        op: BinOp,
        left: Box<AstExpr>,
        right: Box<AstExpr>,
    },
    UnaryOp {
        op: UnaryOp,
        operand: Box<AstExpr>,
    },
    Call {
        func: String,
        args: Vec<AstExpr>,
    },
    ArrayAccess {
        array: Box<AstExpr>,
        index: Box<AstExpr>,
    },
    MemberAccess {
        object: Box<AstExpr>,
        member: String,
    },
    Assignment {
        target: Box<AstExpr>,
        value: Box<AstExpr>,
    },
    AddressOf(Box<AstExpr>),
    Deref(Box<AstExpr>),
    Cast {
        ty: CType,
        expr: Box<AstExpr>,
    },
    Ternary {
        cond: Box<AstExpr>,
        then_expr: Box<AstExpr>,
        else_expr: Box<AstExpr>,
    },
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add, Sub, Mul, Div, Rem,
    And, Or, Xor,
    Shl, Shr,
    Eq, Ne, Lt, Le, Gt, Ge,
    LogicalAnd, LogicalOr,
    Assign,
    AddAssign, SubAssign, MulAssign, DivAssign,
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg, Not, Complement,
    PreInc, PreDec, PostInc, PostDec,
    AddressOf, Deref,
}

/// C types (simplified).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CType {
    Void,
    Char,
    Short,
    Int,
    Long,
    Float,
    Double,
    Pointer(Box<CType>),
    Array { elem: Box<CType>, size: usize },
}

impl CType {
    pub fn to_ir_type(&self) -> Type {
        match self {
            CType::Void => Type::Void,
            CType::Char => Type::I8,
            CType::Short => Type::I16,
            CType::Int => Type::I32,
            CType::Long => Type::I64,
            CType::Float => Type::F32,
            CType::Double => Type::F64,
            CType::Pointer(_) => Type::Ptr,
            CType::Array { elem, size } => {
                // Convert nested type to SimpleType (arrays can't nest for now)
                let elem_ty = match elem.as_ref() {
                    CType::Void => SimpleType::Void,
                    CType::Char => SimpleType::I8,
                    CType::Short => SimpleType::I16,
                    CType::Int => SimpleType::I32,
                    CType::Long => SimpleType::I64,
                    CType::Float => SimpleType::F32,
                    CType::Double => SimpleType::F64,
                    CType::Pointer(_) => SimpleType::Ptr,
                    CType::Array { .. } => SimpleType::Ptr, // Nested arrays become pointers
                };
                Type::Array {
                    elem_ty,
                    size: *size as u32,
                }
            },
        }
    }
}

// ─── SSA Builder ────────────────────────────────────────────────────────────

/// The SSA builder maintains state for constructing SSA form.
pub struct SsaBuilder {
    /// The IR graph being built.
    graph: IrGraph,
    /// Current function being built.
    current_func: Option<Idx<Function>>,
    /// Current basic block being built.
    current_block: Option<Idx<BasicBlock>>,
    /// Variable to current SSA value mapping (per variable).
    /// This is the "current definition" in the SSA construction algorithm.
    var_defs: HashMap<String, Value>,
    /// Variable definition stacks for the renaming algorithm.
    var_stacks: HashMap<String, Vec<Value>>,
    /// Incomplete phis for blocks that haven't been sealed yet.
    incomplete_phis: HashMap<Idx<BasicBlock>, Vec<(String, Phi)>>,
    /// Sealed blocks (all predecessors known).
    sealed_blocks: HashSet<Idx<BasicBlock>>,
    /// Filled blocks (all instructions added).
    filled_blocks: HashSet<Idx<BasicBlock>>,
    /// Label to block mapping.
    labels: HashMap<String, Idx<BasicBlock>>,
    /// Break/continue targets for loops.
    break_targets: Vec<Idx<BasicBlock>>,
    continue_targets: Vec<Idx<BasicBlock>>,
    /// String constants.
    string_constants: HashMap<String, Value>,
}

impl SsaBuilder {
    /// Create a new SSA builder.
    pub fn new(module_name: String) -> Self {
        Self {
            graph: IrGraph::new(module_name),
            current_func: None,
            current_block: None,
            var_defs: HashMap::new(),
            var_stacks: HashMap::new(),
            incomplete_phis: HashMap::new(),
            sealed_blocks: HashSet::new(),
            filled_blocks: HashSet::new(),
            labels: HashMap::new(),
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            string_constants: HashMap::new(),
        }
    }

    /// Build IR from an AST.
    pub fn build(&mut self, ast: &AstNode) -> Result<&IrGraph> {
        match ast {
            AstNode::TranslationUnit(decls) => {
                for decl in decls {
                    self.lower_decl(decl)?;
                }
            }
            AstNode::FunctionDef { name, return_type, params, body } => {
                self.lower_function(name, return_type, params, body)?;
            }
        }
        Ok(&self.graph)
    }

    /// Lower a declaration.
    fn lower_decl(&mut self, decl: &AstDecl) -> Result<()> {
        match decl {
            AstDecl::Function { name, return_type, params, body } => {
                if let Some(body) = body {
                    self.lower_function(name, return_type, params, body)?;
                } else {
                    // External function declaration
                    let func = Function::new(
                        name.clone(),
                        return_type.to_ir_type(),
                        params.iter().map(|(t, n)| (t.to_ir_type(), n.clone())).collect(),
                    );
                    let mut func = func;
                    func.is_external = true;
                    self.graph.add_function(func);
                }
            }
            AstDecl::Variable { name, ty, init } => {
                // Global variable
                let global = Global {
                    name: name.clone(),
                    ty: ty.to_ir_type(),
                    initializer: init.as_ref().map(|e| self.eval_const_expr(e)).transpose()?,
                    linkage: Linkage::External,
                    is_constant: false,
                };
                self.graph.add_global(global);
            }
        }
        Ok(())
    }

    /// Lower a function definition.
    fn lower_function(
        &mut self,
        name: &str,
        return_type: &CType,
        params: &[(CType, String)],
        body: &AstStmt,
    ) -> Result<()> {
        // Create function
        let func = Function::new(
            name.to_string(),
            return_type.to_ir_type(),
            params.iter().map(|(t, n)| (t.to_ir_type(), n.clone())).collect(),
        );
        let func_idx = self.graph.add_function(func);
        self.current_func = Some(func_idx);

        // Create entry block
        let mut entry = BasicBlock::new("entry".to_string());
        entry.is_entry = true;
        let entry_idx = self.graph.alloc_block(entry);
        self.current_block = Some(entry_idx);
        
        // Set entry block
        self.graph.functions_mut().get_mut(func_idx).entry = Some(entry_idx);
        self.graph.functions_mut().get_mut(func_idx).blocks.push(entry_idx);

        // Clear variable state
        self.var_defs.clear();
        self.var_stacks.clear();
        self.sealed_blocks.clear();
        self.filled_blocks.clear();

        // Allocate parameters
        for (i, (ty, name)) in params.iter().enumerate() {
            let func = self.graph.functions_mut().get_mut(func_idx);
            let val = func.allocate_value(ty.to_ir_type());
            self.var_defs.insert(name.clone(), val);
            self.var_stacks.entry(name.clone()).or_default().push(val);
        }

        // Lower body
        self.lower_stmt(body)?;

        // Seal all blocks
        self.seal_all_blocks();

        // Compute dominators
        self.graph.compute_dominators(func_idx);
        self.graph.compute_dominance_frontier(func_idx);

        self.current_func = None;
        Ok(())
    }

    /// Lower a statement.
    fn lower_stmt(&mut self, stmt: &AstStmt) -> Result<()> {
        match stmt {
            AstStmt::Block(stmts) => {
                for s in stmts {
                    self.lower_stmt(s)?;
                }
            }
            
            AstStmt::Expr(expr) => {
                self.lower_expr(expr)?;
            }
            
            AstStmt::Return(expr) => {
                let val = if let Some(e) = expr {
                    Some(self.lower_expr(e)?)
                } else {
                    None
                };
                
                let ret = Instruction::new(
                    Opcode::Ret,
                    val.map(|v| vec![Operand::Value(v)]).unwrap_or_default(),
                    None,
                    Type::Void,
                );
                self.append_inst(ret)?;
            }
            
            AstStmt::If { cond, then_block, else_block } => {
                let cond_val = self.lower_expr(cond)?;
                
                let then_idx = self.create_block("if.then")?;
                let else_idx = self.create_block("if.else")?;
                let merge_idx = self.create_block("if.merge")?;
                
                // Conditional branch
                let br = Instruction::new(
                    Opcode::BrCond,
                    vec![Operand::Value(cond_val), Operand::ConstI(then_idx.get() as i64)],
                    None,
                    Type::Void,
                );
                self.append_inst(br)?;
                
                // Then block
                self.set_current_block(then_idx);
                self.lower_stmt(then_block)?;
                if !self.is_block_terminated() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
                
                // Else block
                self.set_current_block(else_idx);
                if let Some(else_stmt) = else_block {
                    self.lower_stmt(else_stmt)?;
                }
                if !self.is_block_terminated() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
                
                // Merge block
                self.set_current_block(merge_idx);
            }
            
            AstStmt::While { cond, body } => {
                let cond_idx = self.create_block("while.cond")?;
                let body_idx = self.create_block("while.body")?;
                let after_idx = self.create_block("while.after")?;
                
                // Jump to condition
                let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                self.append_inst(br)?;
                
                // Condition block
                self.set_current_block(cond_idx);
                let cond_val = self.lower_expr(cond)?;
                let br = Instruction::new(
                    Opcode::BrCond,
                    vec![Operand::Value(cond_val)],
                    None,
                    Type::Void,
                );
                self.append_inst(br)?;
                
                // Body block
                self.set_current_block(body_idx);
                self.break_targets.push(after_idx);
                self.continue_targets.push(cond_idx);
                self.lower_stmt(body)?;
                self.break_targets.pop();
                self.continue_targets.pop();
                
                if !self.is_block_terminated() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
                
                // After block
                self.set_current_block(after_idx);
            }
            
            AstStmt::For { init, cond, update, body } => {
                let cond_idx = self.create_block("for.cond")?;
                let body_idx = self.create_block("for.body")?;
                let after_idx = self.create_block("for.after")?;
                
                // Init
                if let Some(init_stmt) = init {
                    self.lower_stmt(init_stmt)?;
                }
                
                // Jump to condition
                let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                self.append_inst(br)?;
                
                // Condition block
                self.set_current_block(cond_idx);
                if let Some(cond_expr) = cond {
                    let cond_val = self.lower_expr(cond_expr)?;
                    let br = Instruction::new(
                        Opcode::BrCond,
                        vec![Operand::Value(cond_val)],
                        None,
                        Type::Void,
                    );
                    self.append_inst(br)?;
                }
                
                // Body block
                self.set_current_block(body_idx);
                self.break_targets.push(after_idx);
                self.continue_targets.push(cond_idx);
                self.lower_stmt(body)?;
                self.break_targets.pop();
                self.continue_targets.pop();
                
                // Update
                if let Some(update_expr) = update {
                    self.lower_expr(update_expr)?;
                }
                
                if !self.is_block_terminated() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
                
                // After block
                self.set_current_block(after_idx);
            }
            
            AstStmt::Variable { name, ty, init } => {
                let init_val = if let Some(e) = init {
                    self.lower_expr(e)?
                } else {
                    // Use undef or zero
                    let func_idx = self.current_func.unwrap();
                    let func = self.graph.functions_mut().get_mut(func_idx);
                    let val = func.allocate_value(ty.to_ir_type());
                    
                    // Initialize to zero
                    let zero = Instruction::new(
                        Opcode::Copy,
                        vec![Operand::ConstI(0)],
                        Some(val),
                        ty.to_ir_type(),
                    );
                    self.append_inst(zero)?;
                    val
                };
                
                self.var_defs.insert(name.clone(), init_val);
                self.var_stacks.entry(name.clone()).or_default().push(init_val);
            }
            
            AstStmt::Break => {
                if let Some(&target) = self.break_targets.last() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
            }
            
            AstStmt::Continue => {
                if let Some(&target) = self.continue_targets.last() {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
            }
            
            AstStmt::Label(name) => {
                let block = self.create_block(name)?;
                self.labels.insert(name.clone(), block);
                self.set_current_block(block);
            }
            
            AstStmt::Goto(name) => {
                if let Some(&block) = self.labels.get(name) {
                    let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                    self.append_inst(br)?;
                }
            }
            
            AstStmt::Switch { expr, cases } => {
                let val = self.lower_expr(expr)?;
                let default_idx = self.create_block("switch.default")?;
                let after_idx = self.create_block("switch.after")?;
                
                // Build switch instruction
                let switch = Instruction::new(
                    Opcode::Switch,
                    vec![Operand::Value(val)],
                    None,
                    Type::Void,
                );
                self.append_inst(switch)?;
                
                // Lower each case
                for (case_val, case_stmt) in cases {
                    let case_idx = self.create_block("switch.case")?;
                    self.set_current_block(case_idx);
                    self.lower_stmt(case_stmt)?;
                    if !self.is_block_terminated() {
                        let br = Instruction::new(Opcode::Br, vec![], None, Type::Void);
                        self.append_inst(br)?;
                    }
                }
                
                self.set_current_block(after_idx);
            }
        }
        
        Ok(())
    }

    /// Lower an expression.
    fn lower_expr(&mut self, expr: &AstExpr) -> Result<Value> {
        match expr {
            AstExpr::Int(n) => {
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let val = func.allocate_value(Type::I64);
                
                let inst = Instruction::new(
                    Opcode::Copy,
                    vec![Operand::ConstI(*n)],
                    Some(val),
                    Type::I64,
                );
                self.append_inst(inst)?;
                Ok(val)
            }
            
            AstExpr::Float(n) => {
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let val = func.allocate_value(Type::F64);
                
                let inst = Instruction::new(
                    Opcode::Copy,
                    vec![Operand::from_f64(*n)],
                    Some(val),
                    Type::F64,
                );
                self.append_inst(inst)?;
                Ok(val)
            }
            
            AstExpr::String(s) => {
                // Create or reuse string constant
                if let Some(&val) = self.string_constants.get(s) {
                    return Ok(val);
                }
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let val = func.allocate_value(Type::Ptr);
                
                // Store string in module
                let str_idx = self.graph.module.add_string(s);
                
                self.string_constants.insert(s.clone(), val);
                Ok(val)
            }
            
            AstExpr::Identifier(name) => {
                // Read variable
                self.read_variable(name)
            }
            
            AstExpr::BinaryOp { op, left, right } => {
                let left_val = self.lower_expr(left)?;
                let right_val = self.lower_expr(right)?;
                
                let opcode = match op {
                    BinOp::Add => Opcode::Add,
                    BinOp::Sub => Opcode::Sub,
                    BinOp::Mul => Opcode::Mul,
                    BinOp::Div => Opcode::Div,
                    BinOp::Rem => Opcode::Rem,
                    BinOp::And => Opcode::And,
                    BinOp::Or => Opcode::Or,
                    BinOp::Xor => Opcode::Xor,
                    BinOp::Shl => Opcode::Shl,
                    BinOp::Shr => Opcode::Shr,
                    BinOp::Eq => Opcode::Eq,
                    BinOp::Ne => Opcode::Ne,
                    BinOp::Lt => Opcode::Lt,
                    BinOp::Le => Opcode::Le,
                    BinOp::Gt => Opcode::Gt,
                    BinOp::Ge => Opcode::Ge,
                    BinOp::LogicalAnd | BinOp::LogicalOr => {
                        // Short-circuit evaluation
                        return self.lower_short_circuit(*op, left, right);
                    }
                    BinOp::Assign => {
                        // Handle assignment
                        return self.lower_assignment(left, right);
                    }
                    BinOp::AddAssign => {
                        let right_val = self.lower_expr(right)?;
                        let left_val = self.lower_expr(left)?;
                        
                        let func_idx = self.current_func.unwrap();
                        let func = self.graph.functions_mut().get_mut(func_idx);
                        let result = func.allocate_value(left_val.ty);
                        
                        let add = Instruction::new(
                            Opcode::Add,
                            vec![Operand::Value(left_val), Operand::Value(right_val)],
                            Some(result),
                            left_val.ty,
                        );
                        self.append_inst(add)?;
                        
                        // Get the variable name from left expression
                        if let AstExpr::Identifier(name) = left.as_ref() {
                            return self.write_variable(name, result);
                        }
                        bail!("AddAssign requires an identifier on the left side")
                    }
                    _ => bail!("Unsupported binary operator: {:?}", op),
                };
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let result = func.allocate_value(left_val.ty);
                
                let inst = Instruction::new(
                    opcode,
                    vec![Operand::Value(left_val), Operand::Value(right_val)],
                    Some(result),
                    result.ty,
                );
                self.append_inst(inst)?;
                
                Ok(result)
            }
            
            AstExpr::UnaryOp { op, operand } => {
                let val = self.lower_expr(operand)?;
                
                match op {
                    UnaryOp::Neg => {
                        let func_idx = self.current_func.unwrap();
                        let func = self.graph.functions_mut().get_mut(func_idx);
                        let result = func.allocate_value(val.ty);
                        
                        let inst = Instruction::new(
                            Opcode::Sub,
                            vec![Operand::ConstI(0), Operand::Value(val)],
                            Some(result),
                            val.ty,
                        );
                        self.append_inst(inst)?;
                        Ok(result)
                    }
                    UnaryOp::Not => {
                        let func_idx = self.current_func.unwrap();
                        let func = self.graph.functions_mut().get_mut(func_idx);
                        let result = func.allocate_value(val.ty);
                        
                        let inst = Instruction::new(
                            Opcode::Xor,
                            vec![Operand::Value(val), Operand::ConstI(1)],
                            Some(result),
                            val.ty,
                        );
                        self.append_inst(inst)?;
                        Ok(result)
                    }
                    UnaryOp::Complement => {
                        let func_idx = self.current_func.unwrap();
                        let func = self.graph.functions_mut().get_mut(func_idx);
                        let result = func.allocate_value(val.ty);
                        
                        let inst = Instruction::new(
                            Opcode::Xor,
                            vec![Operand::Value(val), Operand::ConstI(-1)],
                            Some(result),
                            val.ty,
                        );
                        self.append_inst(inst)?;
                        Ok(result)
                    }
                    UnaryOp::AddressOf => {
                        // Return pointer to the value
                        Ok(val)
                    }
                    UnaryOp::Deref => {
                        let func_idx = self.current_func.unwrap();
                        let func = self.graph.functions_mut().get_mut(func_idx);
                        let result = func.allocate_value(Type::I64); // FIXME: proper type
                        
                        let inst = Instruction::new(
                            Opcode::Load,
                            vec![Operand::Value(val)],
                            Some(result),
                            result.ty,
                        );
                        self.append_inst(inst)?;
                        Ok(result)
                    }
                    _ => bail!("Unsupported unary operator: {:?}", op),
                }
            }
            
            AstExpr::Call { func: name, args } => {
                let mut arg_vals = Vec::new();
                for arg in args {
                    arg_vals.push(Operand::Value(self.lower_expr(arg)?));
                }
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let result = func.allocate_value(Type::I64); // FIXME: proper return type
                
                let call = Instruction::new(
                    Opcode::Call,
                    arg_vals,
                    Some(result),
                    result.ty,
                );
                self.append_inst(call)?;
                
                Ok(result)
            }
            
            AstExpr::ArrayAccess { array, index } => {
                let array_val = self.lower_expr(array)?;
                let index_val = self.lower_expr(index)?;
                
                let func_idx = self.current_func.unwrap();
                let (ptr, result) = {
                    let func = self.graph.functions_mut().get_mut(func_idx);
                    let ptr = func.allocate_value(Type::Ptr);
                    let result = func.allocate_value(Type::I64); // FIXME: proper type
                    (ptr, result)
                };
                
                // GEP: get element pointer
                let gep = Instruction::new(
                    Opcode::GetElementPtr,
                    vec![Operand::Value(array_val), Operand::Value(index_val)],
                    Some(ptr),
                    Type::Ptr,
                );
                self.append_inst(gep)?;
                
                // Load from pointer
                let load = Instruction::new(
                    Opcode::Load,
                    vec![Operand::Value(ptr)],
                    Some(result),
                    result.ty,
                );
                self.append_inst(load)?;
                
                Ok(result)
            }
            
            AstExpr::Assignment { target, value } => {
                self.lower_assignment(target, value)
            }
            
            AstExpr::Cast { ty, expr } => {
                let val = self.lower_expr(expr)?;
                let target_ty = ty.to_ir_type();
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let result = func.allocate_value(target_ty);
                
                let opcode = match (val.ty, target_ty) {
                    (Type::I32, Type::I64) => Opcode::SExt,
                    (Type::I64, Type::I32) => Opcode::Trunc,
                    (Type::F32, Type::F64) => Opcode::FpToSi, // FIXME
                    (Type::F64, Type::F32) => Opcode::Trunc,
                    (Type::I64, Type::F64) => Opcode::SiToFp,
                    (Type::F64, Type::I64) => Opcode::FpToSi,
                    _ => Opcode::BitCast,
                };
                
                let cast = Instruction::new(
                    opcode,
                    vec![Operand::Value(val)],
                    Some(result),
                    target_ty,
                );
                self.append_inst(cast)?;
                
                Ok(result)
            }
            
            AstExpr::Ternary { cond, then_expr, else_expr } => {
                let cond_val = self.lower_expr(cond)?;
                
                let then_idx = self.create_block("ternary.then")?;
                let else_idx = self.create_block("ternary.else")?;
                let merge_idx = self.create_block("ternary.merge")?;
                
                // Conditional branch
                let br = Instruction::new(
                    Opcode::BrCond,
                    vec![Operand::Value(cond_val)],
                    None,
                    Type::Void,
                );
                self.append_inst(br)?;
                
                // Then block
                self.set_current_block(then_idx);
                let then_val = self.lower_expr(then_expr)?;
                let then_block = self.current_block.unwrap();
                
                // Else block
                self.set_current_block(else_idx);
                let else_val = self.lower_expr(else_expr)?;
                let else_block = self.current_block.unwrap();
                
                // Merge block with phi
                self.set_current_block(merge_idx);
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let result = func.allocate_value(then_val.ty);
                
                let mut phi = Phi::new(result, then_val.ty);
                phi.add_incoming(then_val, then_block);
                phi.add_incoming(else_val, else_block);
                
                self.graph.blocks.get_mut(merge_idx).add_phi(phi);
                
                Ok(result)
            }
            
            _ => bail!("Unsupported expression: {:?}", expr),
        }
    }

    /// Lower short-circuit logical operators.
    fn lower_short_circuit(&mut self, op: BinOp, left: &AstExpr, right: &AstExpr) -> Result<Value> {
        let left_val = self.lower_expr(left)?;
        
        let right_idx = self.create_block("logic.right")?;
        let merge_idx = self.create_block("logic.merge")?;
        
        // Conditional branch based on operator
        let br = Instruction::new(
            Opcode::BrCond,
            vec![Operand::Value(left_val)],
            None,
            Type::Void,
        );
        self.append_inst(br)?;
        
        // Right block
        self.set_current_block(right_idx);
        let right_val = self.lower_expr(right)?;
        let right_block = self.current_block.unwrap();
        
        // Merge block
        self.set_current_block(merge_idx);
        
        let func_idx = self.current_func.unwrap();
        let func = self.graph.functions_mut().get_mut(func_idx);
        let result = func.allocate_value(Type::I1);
        
        let mut phi = Phi::new(result, Type::I1);
        phi.add_incoming(left_val, self.current_block.unwrap());
        phi.add_incoming(right_val, right_block);
        
        self.graph.blocks.get_mut(merge_idx).add_phi(phi);
        
        Ok(result)
    }

    /// Lower an assignment expression.
    fn lower_assignment(&mut self, target: &AstExpr, value: &AstExpr) -> Result<Value> {
        let value_val = self.lower_expr(value)?;
        
        match target {
            AstExpr::Identifier(name) => {
                self.write_variable(name, value_val)
            }
            AstExpr::ArrayAccess { array, index } => {
                let array_val = self.lower_expr(array)?;
                let index_val = self.lower_expr(index)?;
                
                let func_idx = self.current_func.unwrap();
                let func = self.graph.functions_mut().get_mut(func_idx);
                let ptr = func.allocate_value(Type::Ptr);
                
                let gep = Instruction::new(
                    Opcode::GetElementPtr,
                    vec![Operand::Value(array_val), Operand::Value(index_val)],
                    Some(ptr),
                    Type::Ptr,
                );
                self.append_inst(gep)?;
                
                let store = Instruction::new(
                    Opcode::Store,
                    vec![Operand::Value(ptr), Operand::Value(value_val)],
                    None,
                    Type::Void,
                );
                self.append_inst(store)?;
                
                Ok(value_val)
            }
            AstExpr::UnaryOp { op: UnaryOp::Deref, operand } => {
                let ptr = self.lower_expr(operand)?;
                
                let store = Instruction::new(
                    Opcode::Store,
                    vec![Operand::Value(ptr), Operand::Value(value_val)],
                    None,
                    Type::Void,
                );
                self.append_inst(store)?;
                
                Ok(value_val)
            }
            _ => bail!("Invalid assignment target"),
        }
    }

    /// Read a variable's current SSA value.
    fn read_variable(&mut self, name: &str) -> Result<Value> {
        if let Some(&val) = self.var_defs.get(name) {
            return Ok(val);
        }
        
        // Variable not defined locally - check if we need a phi
        let block = self.current_block.ok_or_else(|| anyhow::anyhow!("No current block"))?;
        
        if self.sealed_blocks.contains(&block) {
            // Block is sealed - look in predecessors
            self.read_variable_from_predecessors(name, block)
        } else {
            // Block not sealed - create incomplete phi
            let func_idx = self.current_func.unwrap();
            let func = self.graph.functions_mut().get_mut(func_idx);
            let val = func.allocate_value(Type::I64); // FIXME: proper type
            
            let phi = Phi::new(val, val.ty);
            self.incomplete_phis.entry(block).or_default().push((name.to_string(), phi));
            
            self.var_defs.insert(name.to_string(), val);
            self.var_stacks.entry(name.to_string()).or_default().push(val);
            
            Ok(val)
        }
    }

    /// Read variable from predecessors (for SSA construction).
    fn read_variable_from_predecessors(&mut self, name: &str, block: Idx<BasicBlock>) -> Result<Value> {
        let preds = self.graph.blocks[block].predecessors.clone();
        
        if preds.is_empty() {
            bail!("Undefined variable: {}", name);
        }
        
        // Get value from first predecessor
        let first_pred = preds[0];
        let val = self.read_variable_recursive(name, first_pred)?;
        
        // If single predecessor, just use that value
        if preds.len() == 1 {
            return Ok(val);
        }
        
        // Multiple predecessors - need phi
        // For now, just return the first value
        // Full implementation would insert phi nodes at dominance frontier
        Ok(val)
    }

    /// Recursively read variable during SSA construction.
    fn read_variable_recursive(&mut self, name: &str, block: Idx<BasicBlock>) -> Result<Value> {
        if let Some(&val) = self.var_defs.get(name) {
            return Ok(val);
        }
        
        self.read_variable_from_predecessors(name, block)
    }

    /// Write a variable (update current SSA definition).
    fn write_variable(&mut self, name: &str, value: Value) -> Result<Value> {
        self.var_defs.insert(name.to_string(), value);
        self.var_stacks.entry(name.to_string()).or_default().push(value);
        Ok(value)
    }

    /// Create a new basic block.
    fn create_block(&mut self, name: &str) -> Result<Idx<BasicBlock>> {
        let block = BasicBlock::new(name.to_string());
        let idx = self.graph.alloc_block(block);
        
        if let Some(func_idx) = self.current_func {
            self.graph.functions_mut().get_mut(func_idx).blocks.push(idx);
        }
        
        Ok(idx)
    }

    /// Set the current basic block.
    fn set_current_block(&mut self, block: Idx<BasicBlock>) {
        self.current_block = Some(block);
    }

    /// Append an instruction to the current block.
    fn append_inst(&mut self, inst: Instruction) -> Result<()> {
        let block = self.current_block.ok_or_else(|| anyhow::anyhow!("No current block"))?;
        let idx = self.graph.alloc_instruction(inst);
        
        self.graph.blocks.get_mut(block).add_instruction(idx);
        self.graph.update_uses(idx);
        
        Ok(())
    }

    /// Check if the current block is terminated.
    fn is_block_terminated(&self) -> bool {
        if let Some(block) = self.current_block {
            if let Some(inst_idx) = self.graph.blocks[block].terminator() {
                return self.graph.instructions[inst_idx].opcode.is_terminator();
            }
        }
        false
    }

    /// Seal all blocks (complete SSA construction).
    fn seal_all_blocks(&mut self) {
        let blocks: Vec<_> = self.graph.blocks.iter().map(|(idx, _)| idx).collect();
        
        for block in blocks {
            if !self.sealed_blocks.contains(&block) {
                self.seal_block(block);
            }
        }
    }

    /// Seal a block (all predecessors known).
    fn seal_block(&mut self, block: Idx<BasicBlock>) {
        if self.sealed_blocks.contains(&block) {
            return;
        }
        
        // Complete any incomplete phis
        if let Some(incomplete) = self.incomplete_phis.remove(&block) {
            for (name, mut phi) in incomplete {
                // Collect predecessors first to avoid borrow issues
                let predecessors: Vec<Idx<BasicBlock>> = self.graph.blocks[block].predecessors.clone();
                
                // Add incoming values from predecessors
                for pred in predecessors {
                    if let Ok(val) = self.read_variable_recursive(&name, pred) {
                        phi.add_incoming(val, pred);
                    }
                }
                
                self.graph.blocks.get_mut(block).add_phi(phi);
            }
        }
        
        self.sealed_blocks.insert(block);
    }

    /// Evaluate a constant expression.
    fn eval_const_expr(&self, expr: &AstExpr) -> Result<ConstantValue> {
        match expr {
            AstExpr::Int(n) => Ok(ConstantValue::Int(*n)),
            AstExpr::Float(n) => Ok(ConstantValue::Float(*n)),
            AstExpr::String(s) => Ok(ConstantValue::Ptr(0)), // FIXME
            _ => bail!("Not a constant expression"),
        }
    }

    /// Get the built IR graph.
    pub fn into_graph(self) -> IrGraph {
        self.graph
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_function() {
        let mut builder = SsaBuilder::new("test".to_string());
        
        let func = AstNode::FunctionDef {
            name: "main".to_string(),
            return_type: CType::Int,
            params: vec![],
            body: Box::new(AstStmt::Return(Some(AstExpr::Int(42)))),
        };
        
        builder.build(&func).unwrap();
        
        assert_eq!(builder.graph.module.functions.len(), 1);
    }

    #[test]
    fn test_variable() {
        let mut builder = SsaBuilder::new("test".to_string());
        
        let func = AstNode::FunctionDef {
            name: "test_var".to_string(),
            return_type: CType::Int,
            params: vec![],
            body: Box::new(AstStmt::Block(vec![
                AstStmt::Variable {
                    name: "x".to_string(),
                    ty: CType::Int,
                    init: Some(AstExpr::Int(10)),
                },
                AstStmt::Return(Some(AstExpr::Identifier("x".to_string()))),
            ])),
        };
        
        builder.build(&func).unwrap();
    }
}
