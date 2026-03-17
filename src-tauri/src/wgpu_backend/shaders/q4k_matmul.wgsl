// ═══════════════════════════════════════════════════════════════════════════════
// Q4_K Fused Dequantize + MatMul Compute Shader
// ═══════════════════════════════════════════════════════════════════════════════
//
// Performs y = x @ W^T where:
//   - x is F32 input activations [M, K]
//   - W is Q4_K quantized weights stored as raw bytes
//   - y is F32 output [M, N]
//
// Q4_K_M block layout (144 bytes per 256 weights = QK_K):
//   Offset  Size    Field
//   0       2       d     (f16) — super-block scale
//   2       2       dmin  (f16) — super-block minimum
//   4       12      scales (u8×12) — packed 6-bit scales + 4-bit mins for 8 sub-blocks
//   16      128     qs    (u8×128) — 4-bit quantized values, 2 per byte
//   Total: 144 bytes per 256 weights
//
// Dequantization formula for sub-block j, element i:
//   w = d * scale_j * q_ji - dmin * min_j
//
// where scale_j and min_j are extracted from the packed scales array.

// Input activations (F32): [M, K]
@group(0) @binding(0) var<storage, read> input_acts: array<f32>;

// Quantized weight blocks (raw bytes): ceil(N*K/256) blocks × 144 bytes
// Stored as array<u32> for aligned access (144/4 = 36 u32s per block)
@group(0) @binding(1) var<storage, read> weight_blocks: array<u32>;

// Output (F32): [M, N]
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Uniform parameters
@group(0) @binding(3) var<uniform> params: Params;

struct Params {
    M: u32,         // Input rows (batch × seq_len)
    K: u32,         // Input dimension (hidden_size)
    N: u32,         // Output dimension (out_features)
    blocks_per_row: u32,  // = K / QK_K = K / 256
};

const QK_K: u32 = 256u;      // Weights per super-block
const BLOCK_BYTES: u32 = 144u; // Bytes per Q4_K block
const BLOCK_U32S: u32 = 36u;  // u32s per block (144/4)

// ─── Helper: Extract f16 from packed u32 ─────────────────────────────────────

fn f16_to_f32(bits: u32) -> f32 {
    // Decode IEEE 754 half-precision
    let sign = (bits >> 15u) & 1u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x3FFu;

    var result: f32;
    if (exp == 0u) {
        // Subnormal or zero
        result = f32(mant) / 1024.0 * pow(2.0, -14.0);
    } else if (exp == 31u) {
        // Inf or NaN
        result = 65504.0; // clamp to max f16
    } else {
        result = (1.0 + f32(mant) / 1024.0) * pow(2.0, f32(exp) - 15.0);
    }

    if (sign == 1u) {
        return -result;
    }
    return result;
}

// ─── Helper: Extract Q4_K scale and min for sub-block j ──────────────────────
//
// The 12-byte `scales` field packs 8 pairs of (6-bit scale, 6-bit min):
//   - scales[0..7] lower 4 bits: scale_j & 0xF (low 4 bits of scale)
//   - scales[0..7] upper 4 bits: min_j & 0xF   (low 4 bits of min)
//   - scales[8..11]: high 2 bits for scales and mins
//
// Simplified extraction for the 8 sub-blocks:

fn get_scale_and_min(block_base: u32, j: u32) -> vec2<f32> {
    // Each Q4_K block: u32[0] has d+dmin (2×f16), u32[1..3] have scales[12], u32[4..39] have qs
    // scales are at byte offset 4, which is u32 offset 1
    let scales_u32_0 = weight_blocks[block_base + 1u]; // scales[0..3]
    let scales_u32_1 = weight_blocks[block_base + 2u]; // scales[4..7]  
    let scales_u32_2 = weight_blocks[block_base + 3u]; // scales[8..11]

    // Get the byte for sub-block j from the first 8 bytes
    var sc_byte: u32;
    if (j < 4u) {
        sc_byte = (scales_u32_0 >> (j * 8u)) & 0xFFu;
    } else {
        sc_byte = (scales_u32_1 >> ((j - 4u) * 8u)) & 0xFFu;
    }

    let scale_low = sc_byte & 0x3Fu; // lower 6 bits = scale
    let min_low = sc_byte >> 6u;     // upper 2 bits contribute to min

    // Get high bits from scales[8..11]
    let hi_byte_idx = j / 2u;
    var hi_byte: u32;
    if (hi_byte_idx < 4u) {
        hi_byte = (scales_u32_2 >> (hi_byte_idx * 8u)) & 0xFFu;
    } else {
        hi_byte = 0u;
    }

    let hi_shift = (j % 2u) * 4u;
    let scale_hi = (hi_byte >> hi_shift) & 0x03u;
    let min_hi = (hi_byte >> (hi_shift + 2u)) & 0x03u;

    let scale = f32(scale_low | (scale_hi << 6u));
    let min_val = f32((min_low) | (min_hi << 2u));

    return vec2<f32>(scale, min_val);
}

// ─── Helper: Get quantized 4-bit value from qs array ─────────────────────────

fn get_q4_value(block_base: u32, idx: u32) -> u32 {
    // qs starts at byte offset 16 = u32 offset 4
    let qs_u32_idx = block_base + 4u + (idx / 8u);
    let byte_in_u32 = (idx / 2u) % 4u;
    let byte_val = (weight_blocks[qs_u32_idx] >> (byte_in_u32 * 8u)) & 0xFFu;

    // Each byte stores 2 4-bit values: low nibble first
    if ((idx % 2u) == 0u) {
        return byte_val & 0x0Fu;
    } else {
        return (byte_val >> 4u) & 0x0Fu;
    }
}

// ─── Main compute kernel ─────────────────────────────────────────────────────
//
// Each thread computes one element of the output: y[row, col]
// = sum over k: input[row, k] * dequant(W[col, k])

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y; // Output row (batch dimension)
    let col = gid.x; // Output column (output feature)

    if (row >= params.M || col >= params.N) {
        return;
    }

    var dot_sum: f32 = 0.0;

    // Iterate over K in blocks of QK_K (256)
    for (var block_idx = 0u; block_idx < params.blocks_per_row; block_idx++) {
        // Weight block for output neuron `col`, block `block_idx`
        let weight_block_linear = col * params.blocks_per_row + block_idx;
        let block_base = weight_block_linear * BLOCK_U32S;

        // Extract d and dmin from the first u32 (two packed f16s)
        let d_dmin_packed = weight_blocks[block_base];
        let d = f16_to_f32(d_dmin_packed & 0xFFFFu);
        let dmin = f16_to_f32((d_dmin_packed >> 16u) & 0xFFFFu);

        let k_base = block_idx * QK_K;

        // Process 8 sub-blocks of 32 weights each
        for (var j = 0u; j < 8u; j++) {
            let sm = get_scale_and_min(block_base, j);
            let scale = sm.x;
            let min_val = sm.y;

            let sub_k_base = k_base + j * 32u;

            // Dequantize and dot-product 32 weights
            for (var i = 0u; i < 32u; i++) {
                let k = sub_k_base + i;
                if (k >= params.K) { break; }

                let q = f32(get_q4_value(block_base, j * 32u + i));
                let w = d * scale * q - dmin * min_val;

                dot_sum += input_acts[row * params.K + k] * w;
            }
        }
    }

    output[row * params.N + col] = dot_sum;
}
