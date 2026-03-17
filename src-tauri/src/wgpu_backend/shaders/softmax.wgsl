// Softmax kernel with numerical stability
// Computes: C[i] = exp(A[i] - max(A)) / sum(exp(A - max(A)))

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> _unused: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    n: u32,        // Total elements
    dim: u32,      // Dimension to softmax over
    stride: u32,   // Stride for the dimension
    _pad1: u32,
};

var<workgroup> max_val: f32;
var<workgroup> sum_exp: f32;
var<workgroup> temp: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = gid.x;
    let local_idx = lid.x;
    
    // First pass: find max
    if (local_idx == 0u) {
        max_val = -1e30;
    }
    workgroupBarrier();
    
    if (idx < params.n) {
        let val = a[idx];
        atomicMax(&max_val, val);
    }
    workgroupBarrier();
    
    // Second pass: compute exp and sum
    if (local_idx == 0u) {
        sum_exp = 0.0;
    }
    workgroupBarrier();
    
    if (idx < params.n) {
        let exp_val = exp(a[idx] - max_val);
        temp[local_idx] = exp_val;
        atomicAdd(&sum_exp, exp_val);
    }
    workgroupBarrier();
    
    // Third pass: normalize
    if (idx < params.n) {
        c[idx] = temp[local_idx] / sum_exp;
    }
}
