//! # Linear Scan Register Allocator
//!
//! Optimized for fast JIT compilation with O(n) complexity where n is the number of live intervals.
//! Maps infinite SSA virtual registers to a finite set of physical registers.

use super::ir::{IrGraph, Value, Idx, BasicBlock, Instruction, Opcode, Type};
use std::collections::{HashMap, BTreeMap, BTreeSet, VecDeque};

/// Physical register representation for x86_64
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PhysicalReg {
    // General purpose 64-bit registers
    Rax,
    Rbx,
    Rcx,
    Rdx,
    Rsi,
    Rdi,
    Rbp,
    Rsp,
    R8,
    R9,
    R10,
    R11,
    R12,
    R13,
    R14,
    R15,
    // XMM registers (floating point / SIMD)
    Xmm0,
    Xmm1,
    Xmm2,
    Xmm3,
    Xmm4,
    Xmm5,
    Xmm6,
    Xmm7,
    Xmm8,
    Xmm9,
    Xmm10,
    Xmm11,
    Xmm12,
    Xmm13,
    Xmm14,
    Xmm15,
}

impl PhysicalReg {
    /// Returns all allocatable general-purpose registers
    pub fn general_purpose() -> Vec<Self> {
        // Exclude RSP (stack pointer) and RBP (frame pointer) from allocation
        vec![
            Self::Rax, Self::Rbx, Self::Rcx, Self::Rdx,
            Self::Rsi, Self::Rdi,
            Self::R8, Self::R9, Self::R10, Self::R11,
            Self::R12, Self::R13, Self::R14, Self::R15,
        ]
    }

    /// Returns all XMM registers for floating-point operations
    pub fn xmm() -> Vec<Self> {
        vec![
            Self::Xmm0, Self::Xmm1, Self::Xmm2, Self::Xmm3,
            Self::Xmm4, Self::Xmm5, Self::Xmm6, Self::Xmm7,
            Self::Xmm8, Self::Xmm9, Self::Xmm10, Self::Xmm11,
            Self::Xmm12, Self::Xmm13, Self::Xmm14, Self::Xmm15,
        ]
    }

    /// Check if this is a general-purpose register
    pub fn is_general_purpose(&self) -> bool {
        matches!(self,
            Self::Rax | Self::Rbx | Self::Rcx | Self::Rdx |
            Self::Rsi | Self::Rdi | Self::Rbp | Self::Rsp |
            Self::R8 | Self::R9 | Self::R10 | Self::R11 |
            Self::R12 | Self::R13 | Self::R14 | Self::R15
        )
    }

    /// Check if this is an XMM register
    pub fn is_xmm(&self) -> bool {
        matches!(self,
            Self::Xmm0 | Self::Xmm1 | Self::Xmm2 | Self::Xmm3 |
            Self::Xmm4 | Self::Xmm5 | Self::Xmm6 | Self::Xmm7 |
            Self::Xmm8 | Self::Xmm9 | Self::Xmm10 | Self::Xmm11 |
            Self::Xmm12 | Self::Xmm13 | Self::Xmm14 | Self::Xmm15
        )
    }

    /// Get the register name as a string
    pub fn name(&self) -> &'static str {
        match self {
            Self::Rax => "rax", Self::Rbx => "rbx", Self::Rcx => "rcx", Self::Rdx => "rdx",
            Self::Rsi => "rsi", Self::Rdi => "rdi", Self::Rbp => "rbp", Self::Rsp => "rsp",
            Self::R8 => "r8", Self::R9 => "r9", Self::R10 => "r10", Self::R11 => "r11",
            Self::R12 => "r12", Self::R13 => "r13", Self::R14 => "r14", Self::R15 => "r15",
            Self::Xmm0 => "xmm0", Self::Xmm1 => "xmm1", Self::Xmm2 => "xmm2", Self::Xmm3 => "xmm3",
            Self::Xmm4 => "xmm4", Self::Xmm5 => "xmm5", Self::Xmm6 => "xmm6", Self::Xmm7 => "xmm7",
            Self::Xmm8 => "xmm8", Self::Xmm9 => "xmm9", Self::Xmm10 => "xmm10", Self::Xmm11 => "xmm11",
            Self::Xmm12 => "xmm12", Self::Xmm13 => "xmm13", Self::Xmm14 => "xmm14", Self::Xmm15 => "xmm15",
        }
    }

    /// Get 32-bit register name
    pub fn name_32bit(&self) -> &'static str {
        match self {
            Self::Rax => "eax", Self::Rbx => "ebx", Self::Rcx => "ecx", Self::Rdx => "edx",
            Self::Rsi => "esi", Self::Rdi => "edi", Self::Rbp => "ebp", Self::Rsp => "esp",
            Self::R8 => "r8d", Self::R9 => "r9d", Self::R10 => "r10d", Self::R11 => "r11d",
            Self::R12 => "r12d", Self::R13 => "r13d", Self::R14 => "r14d", Self::R15 => "r15d",
            _ => self.name(), // XMM registers don't change
        }
    }
}

/// A position in the instruction stream
pub type Position = u32;

/// Represents a live interval for a virtual register
#[derive(Debug, Clone)]
pub struct LiveInterval {
    /// The virtual register (SSA value)
    pub vreg: Value,
    /// Start position (inclusive)
    pub start: Position,
    /// End position (inclusive)
    pub end: Position,
    /// Assigned physical register (None if spilled)
    pub assigned_reg: Option<PhysicalReg>,
    /// Spill slot on the stack (None if in register)
    pub spill_slot: Option<u32>,
    /// Whether this interval is currently active
    pub is_active: bool,
    /// List of use positions for better spilling decisions
    pub use_positions: Vec<Position>,
    /// The type of the value (for register class selection)
    pub ty: Type,
}

impl LiveInterval {
    pub fn new(vreg: Value, start: Position, end: Position, ty: Type) -> Self {
        Self {
            vreg,
            start,
            end,
            assigned_reg: None,
            spill_slot: None,
            is_active: false,
            use_positions: Vec::new(),
            ty,
        }
    }

    /// Add a use position
    pub fn add_use(&mut self, pos: Position) {
        if !self.use_positions.contains(&pos) {
            self.use_positions.push(pos);
            self.use_positions.sort();
        }
    }

    /// Get the next use position after a given position
    pub fn next_use_after(&self, pos: Position) -> Option<Position> {
        self.use_positions.iter().find(|&&p| p > pos).copied()
    }

    /// Check if this interval covers a position
    pub fn covers(&self, pos: Position) -> bool {
        pos >= self.start && pos <= self.end
    }

    /// Check if this interval overlaps with another
    pub fn overlaps(&self, other: &LiveInterval) -> bool {
        self.start <= other.end && other.start <= self.end
    }

    /// Get the length of the interval
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Check if this is a floating-point type
    pub fn is_float(&self) -> bool {
        matches!(self.ty, Type::F32 | Type::F64)
    }
}

impl PartialEq for LiveInterval {
    fn eq(&self, other: &Self) -> bool {
        self.vreg == other.vreg
    }
}

impl Eq for LiveInterval {}

impl PartialOrd for LiveInterval {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LiveInterval {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Sort by start position, then by end position
        self.start
            .cmp(&other.start)
            .then_with(|| self.end.cmp(&other.end))
    }
}

/// Result of register allocation
#[derive(Debug, Clone)]
pub struct AllocationResult {
    /// Mapping from virtual registers to physical registers
    pub vreg_to_preg: HashMap<Value, PhysicalReg>,
    /// Mapping from virtual registers to spill slots
    pub spill_slots: HashMap<Value, u32>,
    /// Total stack frame size needed (in bytes)
    pub stack_frame_size: u32,
    /// Number of spilled registers
    pub spilled_count: u32,
    /// Number of registers successfully allocated
    pub allocated_count: u32,
}

/// A slot in the active list that can be either a register or a spill
#[derive(Debug, Clone)]
enum ActiveSlot {
    Register {
        interval: LiveInterval,
        reg: PhysicalReg,
    },
    Spilled {
        interval: LiveInterval,
    },
}

/// Linear Scan Register Allocator
/// 
/// Optimized for fast JIT compilation with O(n) complexity.
/// Uses heuristics to spill the longest-lived interval when registers are exhausted.
pub struct LinearScanAllocator {
    /// Available general-purpose registers
    gp_regs: Vec<PhysicalReg>,
    /// Available XMM registers
    xmm_regs: Vec<PhysicalReg>,
    /// Current stack slot counter
    next_spill_slot: u32,
    /// Maximum stack frame size
    max_stack_size: u32,
}

impl LinearScanAllocator {
    pub fn new() -> Self {
        Self {
            gp_regs: PhysicalReg::general_purpose(),
            xmm_regs: PhysicalReg::xmm(),
            next_spill_slot: 0,
            max_stack_size: 0,
        }
    }

    /// Main allocation entry point
    pub fn allocate(&mut self, graph: &IrGraph) -> Result<AllocationResult, String> {
        // Reset state
        self.next_spill_slot = 0;
        self.max_stack_size = 0;

        // Step 1: Compute live intervals
        let mut intervals = self.compute_live_intervals(graph)?;

        // Step 2: Sort intervals by start position
        intervals.sort_by_key(|i| i.start);

        // Step 3: Linear scan algorithm
        let mut active: Vec<ActiveSlot> = Vec::new();
        let mut vreg_to_preg: HashMap<Value, PhysicalReg> = HashMap::new();
        let mut spill_slots: HashMap<Value, u32> = HashMap::new();

        for mut interval in intervals {
            // Expire old intervals
            self.expire_old_intervals(&mut active, interval.start, &mut vreg_to_preg);

            // Try to allocate a register
            if let Some(reg) = self.try_allocate_register(&interval) {
                interval.assigned_reg = Some(reg);
                interval.is_active = true;
                vreg_to_preg.insert(interval.vreg.clone(), reg);
                active.push(ActiveSlot::Register { interval: interval.clone(), reg });
            } else {
                // No register available - need to spill
                self.spill_or_evict(&mut interval, &mut active, &mut vreg_to_preg, &mut spill_slots);
            }
        }

        let spilled_count = spill_slots.len() as u32;
        let allocated_count = vreg_to_preg.len() as u32;

        Ok(AllocationResult {
            vreg_to_preg,
            spill_slots,
            stack_frame_size: self.max_stack_size,
            spilled_count,
            allocated_count,
        })
    }

    /// Compute live intervals for all virtual registers
    fn compute_live_intervals(&self, graph: &IrGraph) -> Result<Vec<LiveInterval>, String> {
        let mut intervals: HashMap<Value, LiveInterval> = HashMap::new();
        let mut position: Position = 0;

        // Iterate through all functions and blocks
        for func_idx in 0..graph.functions().len() {
            let func_id = Idx::<super::ir::Function>::new(func_idx as u32);
            let func = &graph.functions()[func_id];

            for &block_idx in &func.blocks {
                let block = &graph.blocks[block_idx];

                // Process phi nodes
                for phi in &block.phis {
                    let vreg = phi.result;
                    let ty = phi.ty.clone();

                    let interval = intervals.entry(vreg).or_insert_with(|| {
                        LiveInterval::new(vreg, position, position, ty)
                    });
                    interval.start = interval.start.min(position);
                    interval.end = interval.end.max(position);
                    interval.add_use(position);
                }

                // Process instructions
                for &instr_id in &block.instructions {
                    let instr = &graph.instructions[instr_id];
                    position += 1;

                    // Process operands (uses)
                    for operand in &instr.operands {
                        if let super::ir::Operand::Value(v) = operand {
                            let ty = graph.value_types.get(v).cloned().unwrap_or(Type::I64);
                            let interval = intervals.entry(*v).or_insert_with(|| {
                                LiveInterval::new(*v, position, position, ty)
                            });
                            interval.end = interval.end.max(position);
                            interval.add_use(position);
                        }
                    }

                    // Process result (definition)
                    if let Some(result) = instr.result {
                        let ty = instr.ty.clone();
                        let interval = intervals.entry(result).or_insert_with(|| {
                            LiveInterval::new(result, position, position, ty)
                        });
                        interval.start = interval.start.min(position);
                        interval.end = interval.end.max(position);
                        interval.add_use(position);
                    }
                }

                position += 1; // Gap between blocks
            }
        }

        Ok(intervals.into_values().collect())
    }

    /// Expire intervals that are no longer active
    fn expire_old_intervals(
        &mut self,
        active: &mut Vec<ActiveSlot>,
        current_pos: Position,
        _vreg_to_preg: &mut HashMap<Value, PhysicalReg>,
    ) {
        // Collect indices to remove first to avoid borrow issues
        let mut to_remove = Vec::new();
        for (i, slot) in active.iter().enumerate() {
            match slot {
                ActiveSlot::Register { interval, .. } => {
                    if interval.end < current_pos {
                        to_remove.push(i);
                    }
                }
                ActiveSlot::Spilled { interval } => {
                    if interval.end < current_pos {
                        to_remove.push(i);
                    }
                }
            }
        }
        // Remove in reverse order to maintain indices
        for i in to_remove.into_iter().rev() {
            active.remove(i);
        }
    }

    /// Try to allocate a register for an interval
    fn try_allocate_register(&self, interval: &LiveInterval) -> Option<PhysicalReg> {
        let regs = if interval.is_float() {
            &self.xmm_regs
        } else {
            &self.gp_regs
        };

        // Find a free register (simplified - in reality we'd track which are in use)
        // For now, just return the first available
        regs.first().copied()
    }

    /// Spill an interval or evict another interval to make room
    fn spill_or_evict(
        &mut self,
        interval: &mut LiveInterval,
        active: &mut Vec<ActiveSlot>,
        vreg_to_preg: &mut HashMap<Value, PhysicalReg>,
        spill_slots: &mut HashMap<Value, u32>,
    ) {
        // Find the best candidate to spill
        // Heuristic: spill the interval with the longest remaining lifetime
        let mut best_candidate: Option<(usize, Position)> = None;

        for (idx, slot) in active.iter().enumerate() {
            if let ActiveSlot::Register { interval: active_interval, .. } = slot {
                // Don't consider already-spilled intervals
                if active_interval.spill_slot.is_some() {
                    continue;
                }

                // Prefer to spill intervals with longer remaining lifetime
                let remaining = active_interval.end.saturating_sub(interval.start);
                
                match &best_candidate {
                    None => best_candidate = Some((idx, remaining)),
                    Some((_, best_remaining)) if remaining > *best_remaining => {
                        best_candidate = Some((idx, remaining));
                    }
                    _ => {}
                }
            }
        }

        match best_candidate {
            Some((idx, _)) => {
                // Evict the best candidate
                let evicted = active.remove(idx);
                if let ActiveSlot::Register { interval: mut evicted_interval, reg } = evicted {
                    // Spill the evicted interval
                    let spill_slot = self.allocate_spill_slot(&evicted_interval.ty);
                    evicted_interval.spill_slot = Some(spill_slot);
                    evicted_interval.assigned_reg = None;
                    spill_slots.insert(evicted_interval.vreg.clone(), spill_slot);
                    vreg_to_preg.remove(&evicted_interval.vreg);

                    // Assign the freed register to the new interval
                    interval.assigned_reg = Some(reg);
                    interval.is_active = true;
                    vreg_to_preg.insert(interval.vreg.clone(), reg);
                    active.push(ActiveSlot::Register {
                        interval: interval.clone(),
                        reg
                    });

                    // Put the evicted interval back as spilled
                    active.push(ActiveSlot::Spilled { interval: evicted_interval });
                }
            }
            None => {
                // No candidate to evict - spill this interval
                let spill_slot = self.allocate_spill_slot(&interval.ty);
                interval.spill_slot = Some(spill_slot);
                interval.assigned_reg = None;
                spill_slots.insert(interval.vreg, spill_slot);
                active.push(ActiveSlot::Spilled { interval: interval.clone() });
            }
        }
    }

    /// Allocate a spill slot on the stack
    fn allocate_spill_slot(&mut self, ty: &Type) -> u32 {
        let slot = self.next_spill_slot;
        let size = ty.size_bytes();
        self.next_spill_slot += 1;
        self.max_stack_size += size;
        slot
    }
}

impl Default for LinearScanAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Register allocator trait for different allocation strategies
pub trait RegisterAllocator {
    /// Perform register allocation on the given IR graph
    fn allocate(&mut self, graph: &IrGraph) -> Result<AllocationResult, String>;
}

impl RegisterAllocator for LinearScanAllocator {
    fn allocate(&mut self, graph: &IrGraph) -> Result<AllocationResult, String> {
        self.allocate(graph)
    }
}

/// Graph-coloring register allocator (more optimal but slower)
/// Reserved for production builds where compile time is less critical
pub struct GraphColoringAllocator {
    /// Number of colors (physical registers) available
    num_gp_regs: usize,
    num_xmm_regs: usize,
    /// Interference graph
    interference: BTreeMap<Value, BTreeSet<Value>>,
    /// Move/coalescing pairs
    move_pairs: Vec<(Value, Value)>,
}

impl GraphColoringAllocator {
    pub fn new() -> Self {
        Self {
            num_gp_regs: PhysicalReg::general_purpose().len(),
            num_xmm_regs: PhysicalReg::xmm().len(),
            interference: BTreeMap::new(),
            move_pairs: Vec::new(),
        }
    }

    /// Build the interference graph
    fn build_interference_graph(&mut self, intervals: &[LiveInterval]) {
        self.interference.clear();

        // Initialize empty sets for all values
        for interval in intervals {
            self.interference.entry(interval.vreg).or_default();
        }

        // Add edges between overlapping intervals
        for i in 0..intervals.len() {
            for j in (i + 1)..intervals.len() {
                if intervals[i].overlaps(&intervals[j]) {
                    // Only add edge if they're in the same register class
                    if intervals[i].is_float() == intervals[j].is_float() {
                        self.interference
                            .get_mut(&intervals[i].vreg)
                            .unwrap()
                            .insert(intervals[j].vreg);
                        self.interference
                            .get_mut(&intervals[j].vreg)
                            .unwrap()
                            .insert(intervals[i].vreg);
                    }
                }
            }
        }
    }

    /// Simplify the graph by removing nodes with degree < k
    fn simplify(&self) -> Option<VecDeque<Value>> {
        let mut stack = VecDeque::new();
        let degree: BTreeMap<Value, usize> = self.interference
            .iter()
            .map(|(v, neighbors)| (v.clone(), neighbors.len()))
            .collect();

        let mut changed = true;
        while changed {
            changed = false;
            for (v, deg) in &degree {
                let k = if self.is_float_value(v) {
                    self.num_xmm_regs
                } else {
                    self.num_gp_regs
                };

                if *deg < k && !stack.contains(v) {
                    stack.push_back(v.clone());
                    changed = true;
                    break;
                }
            }
        }

        if stack.len() == self.interference.len() {
            Some(stack)
        } else {
            None // Graph is not k-colorable without spilling
        }
    }

    /// Check if a value is floating-point (placeholder)
    fn is_float_value(&self, _v: &Value) -> bool {
        // Would need to look up the type from the graph
        false
    }
}

impl RegisterAllocator for GraphColoringAllocator {
    fn allocate(&mut self, graph: &IrGraph) -> Result<AllocationResult, String> {
        // For now, fall back to linear scan
        // Full graph coloring implementation would be more complex
        let mut linear_scan = LinearScanAllocator::new();
        linear_scan.allocate(graph)
    }
}

impl Default for GraphColoringAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Spill code generator
/// Generates load/store instructions for spilled values
pub struct SpillCodeGenerator {
    /// Stack frame offset for each spill slot
    slot_offsets: HashMap<u32, i32>,
    /// Current stack offset
    current_offset: i32,
}

impl SpillCodeGenerator {
    pub fn new() -> Self {
        Self {
            slot_offsets: HashMap::new(),
            current_offset: 0,
        }
    }

    /// Assign stack offsets to spill slots
    pub fn assign_offsets(&mut self, spill_slots: &HashMap<Value, u32>, types: &HashMap<Value, Type>) {
        self.slot_offsets.clear();
        self.current_offset = 0;

        // Group slots by their slot number
        let mut slot_to_value: HashMap<u32, Value> = HashMap::new();
        for (v, &slot) in spill_slots {
            slot_to_value.insert(slot, v.clone());
        }

        // Assign offsets (8-byte aligned)
        for (&slot, v) in &slot_to_value {
            let ty = types.get(v).unwrap_or(&Type::I64);
            let size = ty.size_bytes() as i32;
            let aligned_size = (size + 7) & !7; // 8-byte align

            self.slot_offsets.insert(slot, self.current_offset);
            self.current_offset += aligned_size;
        }
    }

    /// Get the stack offset for a spill slot
    pub fn get_offset(&self, slot: u32) -> Option<i32> {
        self.slot_offsets.get(&slot).copied()
    }

    /// Get the total stack frame size
    pub fn frame_size(&self) -> i32 {
        self.current_offset
    }

    /// Generate a spill (store to stack)
    pub fn generate_spill(&self, reg: PhysicalReg, slot: u32) -> String {
        let offset = self.slot_offsets.get(&slot).unwrap_or(&0);
        format!("    mov [rsp{}], {}", 
            if *offset >= 0 { format!("+{}", offset) } else { format!("{}", offset) },
            reg.name()
        )
    }

    /// Generate a reload (load from stack)
    pub fn generate_reload(&self, reg: PhysicalReg, slot: u32) -> String {
        let offset = self.slot_offsets.get(&slot).unwrap_or(&0);
        format!("    mov {}, [rsp{}]", 
            reg.name(),
            if *offset >= 0 { format!("+{}", offset) } else { format!("{}", offset) }
        )
    }
}

impl Default for SpillCodeGenerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_physical_reg_names() {
        assert_eq!(PhysicalReg::Rax.name(), "rax");
        assert_eq!(PhysicalReg::Rax.name_32bit(), "eax");
        assert_eq!(PhysicalReg::Xmm0.name(), "xmm0");
    }

    #[test]
    fn test_live_interval_overlap() {
        let a = LiveInterval::new(Value { func: Idx::new(0), num: 0, ty: Type::I64 }, 0, 10, Type::I64);
        let b = LiveInterval::new(Value { func: Idx::new(0), num: 1, ty: Type::I64 }, 5, 15, Type::I64);
        let c = LiveInterval::new(Value { func: Idx::new(0), num: 2, ty: Type::I64 }, 20, 30, Type::I64);

        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&c));
        assert!(!b.overlaps(&c));
    }

    #[test]
    fn test_live_interval_covers() {
        let interval = LiveInterval::new(Value { func: Idx::new(0), num: 0, ty: Type::I64 }, 5, 10, Type::I64);

        assert!(!interval.covers(4));
        assert!(interval.covers(5));
        assert!(interval.covers(7));
        assert!(interval.covers(10));
        assert!(!interval.covers(11));
    }

    #[test]
    fn test_spill_code_generator() {
        let mut gen = SpillCodeGenerator::new();
        
        let mut spill_slots = HashMap::new();
        spill_slots.insert(Value { func: Idx::new(0), num: 0, ty: Type::I64 }, 0);
        spill_slots.insert(Value { func: Idx::new(0), num: 1, ty: Type::I64 }, 1);

        let mut types = HashMap::new();
        types.insert(Value { func: Idx::new(0), num: 0, ty: Type::I64 }, Type::I64);
        types.insert(Value { func: Idx::new(0), num: 1, ty: Type::I64 }, Type::F64);

        gen.assign_offsets(&spill_slots, &types);

        assert!(gen.get_offset(0).is_some());
        assert!(gen.get_offset(1).is_some());
        assert!(gen.frame_size() > 0);
    }
}
