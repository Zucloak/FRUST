// GELU activation kernel (approximate)
// Computes: C[i] = 0.5 * A[i] * (1 + tanh(sqrt(2/pi) * (A[i] + 0.044715 * A[i]^3)))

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

fn gelu(x: f32) -> f32 {
    let sqrt_2_over_pi = 0.7978845608;
    let coeff = 0.044715;
    let inner = sqrt_2_over_pi * (x + coeff * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n) {
        return;
    }
    c[idx] = gelu(a[idx]);
}
