// Sparse Pack Kernel - Packs active (non-evicted) tokens into contiguous memory
// This solves Candle's contiguous index requirement by using GPU compute
// to compact sparse KV cache data.
//
// Input: KV cache with active_mask indicating which positions are active
// Output: Packed contiguous buffer with only active tokens

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read> active_mask: array<u32>;  // 1 = active, 0 = evicted
@group(0) @binding(3) var<storage, read> prefix_sum: array<u32>;   // Exclusive prefix sum of active mask
@group(0) @binding(4) var<uniform> params: PackParams;

struct PackParams {
    seq_len: u32,        // Original sequence length
    num_heads: u32,      // Number of attention heads
    head_dim: u32,       // Head dimension
    batch: u32,          // Batch size (usually 1 for inference)
    active_count: u32,   // Number of active tokens after packing
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

// Pack sparse data into contiguous output
// Each work item handles one (head, dim) pair across all sequence positions
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let total_elems = params.batch * params.num_heads * params.head_dim;
    let elem_idx = global_id.x;
    
    if (elem_idx >= total_elems) {
        return;
    }
    
    // Decode element position
    let head = elem_idx / params.head_dim;
    let dim = elem_idx % params.head_dim;
    
    // Process all sequence positions for this (head, dim) pair
    // Copy active positions to packed output
    for (var pos = 0u; pos < params.seq_len; pos++) {
        let is_active = active_mask[pos];
        
        if (is_active == 1u) {
            // Calculate source index in original layout [batch, heads, seq, head_dim]
            let src_idx = head * params.seq_len * params.head_dim 
                        + pos * params.head_dim 
                        + dim;
            
            // Calculate destination index in packed layout
            // prefix_sum[pos] gives the packed position for this token
            let packed_pos = prefix_sum[pos];
            let dst_idx = head * params.active_count * params.head_dim 
                        + packed_pos * params.head_dim 
                        + dim;
            
            output_data[dst_idx] = input_data[src_idx];
        }
    }
}
