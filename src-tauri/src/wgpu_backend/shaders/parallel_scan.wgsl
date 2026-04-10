// ═══════════════════════════════════════════════════════════════════════════════
// Parallel Prefix Scan (Parallel Scan) Compute Shader
// ═══════════════════════════════════════════════════════════════════════════════
//
// Implements Blelloch/work-efficient parallel scan for Gated DeltaNet architecture.
// This enables O(log N) parallel computation of recurrent state updates instead of O(N) sequential.
//
// For Gated DeltaNet, the recurrent state update is:
//   S_t = S_{t-1} × g_t + input_t
//
// This can be computed using a parallel prefix scan with the operator:
//   (state, gate) ⊗ (state', gate') = (state' + gate' × state, gate × gate')
//
// References:
// - Blelloch, G. E. (1990). "Prefix Sums and Their Applications"
// - Mamba's Selective Scan implementation
// - PR #3396 Gated DeltaNet architecture

// Input values to scan (e.g., input_t for Gated DeltaNet)
@group(0) @binding(0) var<storage, read> input: array<f32>;

// Gate/decay values (e.g., g_t for Gated DeltaNet)
@group(0) @binding(1) var<storage, read> gates: array<f32>;

// Output scanned values
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Output cumulative gates (for debugging/verification)
@group(0) @binding(3) var<storage, read_write> gate_output: array<f32>;

// Uniform parameters
@group(0) @binding(4) var<uniform> params: Params;

struct Params {
    n: u32,           // Number of elements to scan
    op_type: u32,     // 0 = sum, 1 = product, 2 = gated_delta (custom)
    block_size: u32,  // Elements per block (must be power of 2)
    _pad1: u32,
};

// Workgroup shared memory for intra-block scan
// Size must be >= block_size * 2 for Blelloch algorithm
var<workgroup> shared_data: array<f32, 2048>;
var<workgroup> shared_gates: array<f32, 2048>;

// ═══════════════════════════════════════════════════════════════════════════════
// Blelloch Scan (Work-Efficient Parallel Prefix Sum)
// ═══════════════════════════════════════════════════════════════════════════════

fn blelloch_upsweep(data: ptr<function, array<f32, 2048>>, n: u32) {
    // Up-sweep (reduce) phase
    var d = 1u;
    while (d < n) {
        let step = d * 2u;
        for (var i = 0u; i < n; i += step) {
            let left = i + d - 1u;
            let right = i + step - 1u;
            if (right < n) {
                (*data)[right] = (*data)[right] + (*data)[left];
            }
        }
        d *= 2u;
    }
}

fn blelloch_downsweep(data: ptr<function, array<f32, 2048>>, n: u32) {
    // Clear the last element
    (*data)[n - 1u] = 0.0;
    
    // Down-sweep phase
    var d = n / 2u;
    while (d > 0u) {
        let step = d * 2u;
        for (var i = 0u; i < n; i += step) {
            let left = i + d - 1u;
            let right = i + step - 1u;
            if (right < n) {
                let temp = (*data)[left];
                (*data)[left] = (*data)[right];
                (*data)[right] = (*data)[right] + temp;
            }
        }
        d /= 2u;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Gated DeltaNet Scan Operator
// ═══════════════════════════════════════════════════════════════════════════════
// 
// For the recurrent state S_t = S_{t-1} × g_t + input_t
// We compute the parallel scan using the monoid:
//   (s1, g1) ⊗ (s2, g2) = (s2 + g2 × s1, g1 × g2)
//
// This allows parallel computation of all states in O(log N) time.

fn gated_delta_combine(
    s1: f32, g1: f32,
    s2: f32, g2: f32
) -> vec2<f32> {
    // Combined state: s2 + g2 × s1
    // Combined gate: g1 × g2
    return vec2<f32>(s2 + g2 * s1, g1 * g2);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main Kernel: Parallel Scan
// ═══════════════════════════════════════════════════════════════════════════════

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let local_idx = lid.x;
    let block_start = wid.x * params.block_size;
    let n = min(params.block_size, params.n - block_start);
    
    // Load data into shared memory
    if (local_idx < n) {
        let global_idx = block_start + local_idx;
        shared_data[local_idx] = input[global_idx];
        shared_gates[local_idx] = gates[global_idx];
    }
    workgroupBarrier();
    
    if (params.op_type == 0u) {
        // ════════════════════════════════════════════════════════════════════════
        // Standard Prefix Sum (exclusive scan)
        // ════════════════════════════════════════════════════════════════════════
        
        // Up-sweep
        var d = 1u;
        while (d < n) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    shared_data[right] = shared_data[right] + shared_data[left];
                }
            }
            d *= 2u;
            workgroupBarrier();
        }
        
        // Clear last element (exclusive scan)
        if (local_idx == 0u) {
            shared_data[n - 1u] = 0.0;
        }
        workgroupBarrier();
        
        // Down-sweep
        d = n / 2u;
        while (d > 0u) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    let temp = shared_data[left];
                    shared_data[left] = shared_data[right];
                    shared_data[right] = shared_data[right] + temp;
                }
            }
            d /= 2u;
            workgroupBarrier();
        }
        
    } else if (params.op_type == 1u) {
        // ════════════════════════════════════════════════════════════════════════
        // Prefix Product (exclusive scan)
        // ════════════════════════════════════════════════════════════════════════
        
        // Up-sweep with multiplication
        var d = 1u;
        while (d < n) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    shared_data[right] = shared_data[right] * shared_data[left];
                }
            }
            d *= 2u;
            workgroupBarrier();
        }
        
        // Clear last element
        if (local_idx == 0u) {
            shared_data[n - 1u] = 1.0;  // Identity for multiplication
        }
        workgroupBarrier();
        
        // Down-sweep
        d = n / 2u;
        while (d > 0u) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    let temp = shared_data[left];
                    shared_data[left] = shared_data[right];
                    shared_data[right] = shared_data[right] * temp;
                }
            }
            d /= 2u;
            workgroupBarrier();
        }
        
    } else if (params.op_type == 2u) {
        // ════════════════════════════════════════════════════════════════════════
        // Gated DeltaNet Scan (custom monoid)
        // ════════════════════════════════════════════════════════════════════════
        // Computes S_t = S_{t-1} × g_t + input_t in parallel
        // Uses the monoid: (s1, g1) ⊗ (s2, g2) = (s2 + g2 × s1, g1 × g2)
        
        // Up-sweep with gated delta operator
        var d = 1u;
        while (d < n) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    // Apply gated delta combine
                    let s_left = shared_data[left];
                    let g_left = shared_gates[left];
                    let s_right = shared_data[right];
                    let g_right = shared_gates[right];
                    
                    shared_data[right] = s_right + g_right * s_left;
                    shared_gates[right] = g_left * g_right;
                }
            }
            d *= 2u;
            workgroupBarrier();
        }
        
        // Clear last element (exclusive scan identity)
        if (local_idx == 0u) {
            shared_data[n - 1u] = 0.0;  // Identity for state
            shared_gates[n - 1u] = 1.0;  // Identity for gate
        }
        workgroupBarrier();
        
        // Down-sweep
        d = n / 2u;
        while (d > 0u) {
            let step = d * 2u;
            for (var i = local_idx * step; i < n; i += 256u * step) {
                let left = i + d - 1u;
                let right = i + step - 1u;
                if (right < n) {
                    let s_left = shared_data[left];
                    let g_left = shared_gates[left];
                    let s_right = shared_data[right];
                    let g_right = shared_gates[right];
                    
                    // Swap and combine
                    shared_data[left] = s_right;
                    shared_gates[left] = g_right;
                    shared_data[right] = s_right + g_right * s_left;
                    shared_gates[right] = g_left * g_right;
                }
            }
            d /= 2u;
            workgroupBarrier();
        }
    }
    
    // Write results back to global memory
    if (local_idx < n) {
        let global_idx = block_start + local_idx;
        output[global_idx] = shared_data[local_idx];
        gate_output[global_idx] = shared_gates[local_idx];
    }
}
