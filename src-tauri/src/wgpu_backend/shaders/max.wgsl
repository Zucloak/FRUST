// Max reduction kernel
// Computes the maximum value of all elements in a tensor

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> _unused: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    n: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

var<workgroup> shared_data: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let tid = local_id.x;
    let gid = global_id.x;
    
    // Load data to shared memory
    if (gid < params.n) {
        shared_data[tid] = a[gid];
    } else {
        shared_data[tid] = -1e30;  // Very small value for max
    }
    workgroupBarrier();
    
    // Parallel reduction for max
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            shared_data[tid] = max(shared_data[tid], shared_data[tid + stride]);
        }
        workgroupBarrier();
    }
    
    // Write result
    if (tid == 0u) {
        output[workgroup_id.x] = shared_data[0];
    }
}
