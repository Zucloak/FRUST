// Matrix Multiplication with transposed B kernel (C = A @ B^T)
// A: [M, K], B: [N, K] (transposed), C: [M, N]

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    M: u32,      // Rows in A and C
    K: u32,      // Columns in A, Columns in B (before transpose)
    N: u32,      // Rows in B (before transpose), Columns in C
    _pad1: u32,
};

const TILE_SIZE: u32 = 16u;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let row = global_id.y;
    let col = global_id.x;
    let local_row = local_id.y;
    let local_col = local_id.x;
    
    var sum = 0.0;
    
    let num_tiles = (params.K + TILE_SIZE - 1u) / TILE_SIZE;
    
    for (var t = 0u; t < num_tiles; t++) {
        // Load tile from A
        let a_row = row;
        let a_col = t * TILE_SIZE + local_col;
        if (a_row < params.M && a_col < params.K) {
            tile_a[local_row][local_col] = a[a_row * params.K + a_col];
        } else {
            tile_a[local_row][local_col] = 0.0;
        }
        
        // Load tile from B^T (so we read B column-major)
        let b_row = col;  // Note: col becomes row in transposed B
        let b_col = t * TILE_SIZE + local_row;
        if (b_row < params.N && b_col < params.K) {
            tile_b[local_row][local_col] = b[b_row * params.K + b_col];
        } else {
            tile_b[local_row][local_col] = 0.0;
        }
        
        workgroupBarrier();
        
        // Compute partial sum
        for (var k = 0u; k < TILE_SIZE; k++) {
            sum += tile_a[local_row][k] * tile_b[local_col][k];
        }
        
        workgroupBarrier();
    }
    
    if (row < params.M && col < params.N) {
        c[row * params.N + col] = sum;
    }
}
