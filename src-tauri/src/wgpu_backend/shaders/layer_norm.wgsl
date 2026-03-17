// Layer Normalization kernel
// Computes: C[i] = ((A[i] - mean(A)) / sqrt(var(A) + eps)) * weight[i] + bias[i]

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    n: u32,           // Total elements
    hidden_size: u32, // Size of last dimension
    eps: f32,         // Epsilon for numerical stability
    has_bias: u32,    // Whether bias is present
};

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n) {
        return;
    }
    
    // Compute which row we're in
    let row = idx / params.hidden_size;
    let col = idx % params.hidden_size;
    let row_start = row * params.hidden_size;
    
    // Compute mean
    var sum = 0.0;
    for (var i = 0u; i < params.hidden_size; i++) {
        sum += a[row_start + i];
    }
    let mean = sum / f32(params.hidden_size);
    
    // Compute variance
    var sum_sq = 0.0;
    for (var i = 0u; i < params.hidden_size; i++) {
        let diff = a[row_start + i] - mean;
        sum_sq += diff * diff;
    }
    let var = sum_sq / f32(params.hidden_size);
    let std = sqrt(var + params.eps);
    
    // Normalize and scale
    c[idx] = ((a[idx] - mean) / std) * weight[col];
}
