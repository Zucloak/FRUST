// RMS Normalization kernel
// Computes: C[i] = (A[i] / sqrt(mean(A^2) + eps)) * weight[i]

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    n: u32,           // Total elements
    hidden_size: u32, // Size of last dimension
    eps: f32,         // Epsilon for numerical stability
    _pad1: u32,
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
    
    // Compute sum of squares for this row
    var sum_sq = 0.0;
    for (var i = 0u; i < params.hidden_size; i++) {
        let val = a[row_start + i];
        sum_sq += val * val;
    }
    
    // Compute RMS
    let mean_sq = sum_sq / f32(params.hidden_size);
    let rms = sqrt(mean_sq + params.eps);
    
    // Normalize and scale
    c[idx] = (a[idx] / rms) * weight[col];
}
