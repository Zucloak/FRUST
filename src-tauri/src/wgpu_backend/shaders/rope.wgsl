// Rotary Position Embedding (RoPE) kernel
// Applies rotary position embeddings to query and key tensors
// Based on the RoPE paper: https://arxiv.org/abs/2104.09864

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> cos_cache: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    seq_len: u32,
    head_dim: u32,
    n_heads: u32,
    offset: u32,      // Position offset for continuing sequences
};

fn rotate_half(val1: f32, val2: f32, cos: f32, sin: f32) -> vec2<f32> {
    // RoPE rotation: [cos, -sin; sin, cos] @ [val1, val2]
    return vec2<f32>(
        val1 * cos - val2 * sin,
        val1 * sin + val2 * cos
    );
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    
    // Compute position and dimension indices
    let total_dim = params.n_heads * params.head_dim;
    let pos = idx / total_dim;
    let head_dim_idx = idx % params.head_dim;
    
    if (pos >= params.seq_len) {
        return;
    }
    
    // Only process even dimensions (we handle pairs)
    if (head_dim_idx % 2u != 0u) {
        return;
    }
    
    let half_dim = params.head_dim / 2u;
    let dim_idx = head_dim_idx / 2u;
    
    // Get position with offset
    let pos_with_offset = pos + params.offset;
    
    // Compute frequency (theta^(-2i/d))
    let theta = 10000.0;
    let freq = pow(theta, -2.0 * f32(dim_idx) / f32(params.head_dim));
    
    // Get cos and sin values
    let angle = f32(pos_with_offset) * freq;
    let cos_val = cos(angle);
    let sin_val = sin(angle);
    
    // Get the pair of values to rotate
    let val1 = x[idx];
    let val2 = x[idx + 1u];
    
    // Apply rotation
    let rotated = rotate_half(val1, val2, cos_val, sin_val);
    
    output[idx] = rotated.x;
    output[idx + 1u] = rotated.y;
}
