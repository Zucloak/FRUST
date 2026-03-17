// SiLU (Swish) activation kernel
// Computes: C[i] = A[i] * sigmoid(A[i])

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> _unused: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    n: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n) {
        return;
    }
    let x = a[idx];
    c[idx] = x * sigmoid(x);
}
