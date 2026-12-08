#include <metal_stdlib>
using namespace metal;

// ============================================================================
// BF12 (E4M7 = BF8 + M4 Progressive Split) & Exact Cauchy-Schwarz lm_head
// ============================================================================
//
// Weight encoding for a [rows, cols] matrix (`cols % 16 == 0`):
//   - Row-wise `exp_base[r]` in `[1..=240]` covers a 15-exponent window
//     `[exp_base ..= exp_base + 14]` (dynamic range 2^15 = 32,768x per row).
//   - Plane 0 (`bf8`, `[rows, cols]` bytes, 1 byte/weight = 50% of BF16):
//       `bf8_byte = (sign << 7) | (e4 << 3) | (mant >> 4)`
//       where `e4 = 1..=15` encodes `exp = exp_base + e4 - 1`, and
//       `e4 == 0` encodes exact `0.0f` (`bf8_byte == 0u`, `m4_nibble == 0u`).
//   - Plane 1 (`m4`, `[rows, cols / 2]` bytes, 0.5 byte/weight = 25% of BF16):
//       packed little-endian nibbles: low nibble = even col, high nibble = odd col.
//       `m4_nibble = mant & 0x0F`.
//
// Total weight storage = 12.0 bits/weight (75% of BF16) + 1 B/row `exp_base` (+ 2 B/row `cs_radius_f16` on `lm_head`).
//
// Compiled with `-O3 -std=metal3.2 -fno-fast-math` in `build.rs` so IEEE-754
// `isnan()`, `isinf()`, `isfinite()`, `-INFINITY`, and exact smallest-index
// tie-breaking are strictly preserved in the Cauchy-Schwarz screening & refine stages.

constant uint BF12_CS_QUADS_PER_SIMD = 8u;   // 8 quads * 4 rows = 32 rows/simdgroup
constant uint BF12_CS_ROWS_PER_TG = 128u;    // 4 simdgroups * 32 rows = 128 rows/TG

// ============================================================================
// Common bit, unpack & IEEE-754 comparison helpers
// ============================================================================

static inline float bf12_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

static inline float bf12_silu_f32(float g) {
    if (g >= 0.0f) {
        return g / (1.0f + exp(-g));
    } else {
        float e = exp(g);
        return g * (e / (1.0f + e));
    }
}

static inline float bf12_max_no_nan(float a, float b) {
    if (isnan(a)) {
        return b;
    }
    if (isnan(b)) {
        return a;
    }
    return (a > b) ? a : b;
}

// Row exponent bias for exact BF12 reconstruction: `(exp_base - 1) << 23`.
// Note: `e4` (bits 6..3) and `m3` (bits 2..0) in `bf8_byte` are adjacent in the
// exact same relative bit order as IEEE 754 FP32 `(exp[30..23], mant[22..20])`!
// Shifting `(bf8 & 0x7F) << 20` places `e4` at bit 23 and `m3` at bit 20; adding
// `exp_bias` shifts the exponent into `[exp_base ..= exp_base + 14]` in 1 add.
static inline uint bf12_row_exp_bias(uchar exp_base) {
    uint eb = max(uint(exp_base), 1u);
    return (eb - 1u) << 23u;
}

// Row exponent bias for coarse BF8 midpoint reconstruction (`m4 = 7.5 = 0x00078000u`):
// symmetric midpoint over `m4 in [0..15]` halves max error (7.5/16 ULP) and cuts
// Cauchy-Schwarz L2 radius by ~1.91x vs truncation at zero instruction cost!
static inline uint bf12_row_exp_bias_mid(uchar exp_base) {
    uint eb = max(uint(exp_base), 1u);
    return ((eb - 1u) << 23u) | 0x00078000u;
}

// Unpack 4 BF12 weights from 1 `bf8` uint (4 bytes) and low 16 bits of `m4_32` (4 nibbles).
static inline float4 unpack_bf12x4_lo(uint bf8_w, uint m4_32, uint exp_bias) {
    uchar4 b = as_type<uchar4>(bf8_w);
    uint4 bu = uint4(b);
    uint4 m4 = uint4(
        (m4_32 & 0x000Fu) << 16u,
        (m4_32 & 0x00F0u) << 12u,
        (m4_32 & 0x0F00u) << 8u,
        (m4_32 & 0xF000u) << 4u
    );
    uint4 bits = ((bu & 0x80u) << 24u) | (((bu & 0x7Fu) << 20u) + exp_bias) | m4;
    return as_type<float4>(select(uint4(0u), bits, bu != 0u));
}

// Unpack 4 BF12 weights from 1 `bf8` uint (4 bytes) and high 16 bits of `m4_32` (4 nibbles).
static inline float4 unpack_bf12x4_hi(uint bf8_w, uint m4_32, uint exp_bias) {
    uchar4 b = as_type<uchar4>(bf8_w);
    uint4 bu = uint4(b);
    uint4 m4 = uint4(
        m4_32 & 0x000F0000u,
        (m4_32 & 0x00F00000u) >> 4u,
        (m4_32 & 0x0F000000u) >> 8u,
        (m4_32 & 0xF0000000u) >> 12u
    );
    uint4 bits = ((bu & 0x80u) << 24u) | (((bu & 0x7Fu) << 20u) + exp_bias) | m4;
    return as_type<float4>(select(uint4(0u), bits, bu != 0u));
}

// Scalar BF12 unpack for unaligned fallback path.
static inline float unpack_bf12_scalar(uchar bf8_b, uchar m4_b, uint is_odd, uint exp_bias) {
    if (bf8_b == 0u) {
        return 0.0f;
    }
    uint bu = uint(bf8_b);
    uint nib = (is_odd != 0u) ? (uint(m4_b) >> 4u) : (uint(m4_b) & 0x0Fu);
    uint bits = ((bu & 0x80u) << 24u) | (((bu & 0x7Fu) << 20u) + exp_bias) | (nib << 16u);
    return as_type<float>(bits);
}

// Unpack 4 coarse BF8-midpoint weights from 1 `bf8` uint (NO M4 load!).
static inline float4 unpack_bf8x4_mid(uint bf8_w, uint exp_bias_mid) {
    uchar4 b = as_type<uchar4>(bf8_w);
    uint4 bu = uint4(b);
    uint4 bits = ((bu & 0x80u) << 24u) | (((bu & 0x7Fu) << 20u) + exp_bias_mid);
    return as_type<float4>(select(uint4(0u), bits, bu != 0u));
}

// Scalar coarse BF8-midpoint unpack for unaligned fallback path.
static inline float unpack_bf8_mid_scalar(uchar bf8_b, uint exp_bias_mid) {
    if (bf8_b == 0u) {
        return 0.0f;
    }
    uint bu = uint(bf8_b);
    uint bits = ((bu & 0x80u) << 24u) | (((bu & 0x7Fu) << 20u) + exp_bias_mid);
    return as_type<float>(bits);
}

// Strict smallest-index tie-breaking argmax comparator with `0xFFFFFFFFu` empty sentinel.
// Explicitly rejects NaN candidates (both +NaN and -NaN under `-fno-fast-math`).
static inline bool bf12_greedy_better(float a_val, uint a_idx, float b_val, uint b_idx) {
    if (a_idx == 0xFFFFFFFFu || isnan(a_val)) {
        return false;
    }
    if (b_idx == 0xFFFFFFFFu || isnan(b_val)) {
        return true;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

// ============================================================================
// 1. BF12 Decode GEMV (2 rows/simdgroup, 8 rows/TG, uint4 BF8 + uint2 M4)
// ============================================================================

struct Bf12GemvParams {
    uint rows;
    uint cols;
    uint aligned_vec16; // 1 iff cols % 16 == 0, bf8 16B-aligned, m4 8B-aligned, x 16B-aligned
    uint _pad;
};

// Decode BF12 GEMV: `y[rows] = W_bf12[rows, cols] @ x[cols]`.
// Dispatch: `(ceil(rows / 8), 1, 1)` threadgroups of 4 simdgroups (128 threads).
// Each simdgroup computes 2 adjacent rows simultaneously, loading 4 x float4 of `x`
// once into registers and streaming 128-bit `uint4` BF8 + 64-bit `uint2` M4 (16 weights/step).
kernel void gemv_bf12_uint4_2row(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Bf12GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= p.rows) {
        return;
    }
    uint row1 = row0 + 1u;
    bool has_row1 = (row1 < p.rows);

    size_t cols_sz = size_t(p.cols);
    size_t half_cols_sz = cols_sz >> 1ul;
    uint exp_bias0 = bf12_row_exp_bias(exp_base[row0]);

    device const uchar* bf8_0 = bf8 + size_t(row0) * cols_sz;
    device const uchar* m4_0 = m4 + size_t(row0) * half_cols_sz;

    if (p.aligned_vec16 != 0u) {
        uint vec16_cols = p.cols >> 4u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        device const uint4* b0_u4 = reinterpret_cast<device const uint4*>(bf8_0);
        device const uint2* m0_u2 = reinterpret_cast<device const uint2*>(m4_0);

        if (has_row1) {
            uint exp_bias1 = bf12_row_exp_bias(exp_base[row1]);
            device const uint4* b1_u4 = reinterpret_cast<device const uint4*>(bf8_0 + cols_sz);
            device const uint2* m1_u2 = reinterpret_cast<device const uint2*>(m4_0 + half_cols_sz);

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);

            for (uint i = simd_lane; i < vec16_cols; i += 32u) {
                uint x_base = i * 4u;
                float4 xf0 = x_vec[x_base];
                float4 xf1 = x_vec[x_base + 1u];
                float4 xf2 = x_vec[x_base + 2u];
                float4 xf3 = x_vec[x_base + 3u];

                uint4 b0 = b0_u4[i];
                uint2 m0 = m0_u2[i];
                acc0 = fma(unpack_bf12x4_lo(b0.x, m0.x, exp_bias0), xf0, acc0);
                acc0 = fma(unpack_bf12x4_hi(b0.y, m0.x, exp_bias0), xf1, acc0);
                acc0 = fma(unpack_bf12x4_lo(b0.z, m0.y, exp_bias0), xf2, acc0);
                acc0 = fma(unpack_bf12x4_hi(b0.w, m0.y, exp_bias0), xf3, acc0);

                uint4 b1 = b1_u4[i];
                uint2 m1 = m1_u2[i];
                acc1 = fma(unpack_bf12x4_lo(b1.x, m1.x, exp_bias1), xf0, acc1);
                acc1 = fma(unpack_bf12x4_hi(b1.y, m1.x, exp_bias1), xf1, acc1);
                acc1 = fma(unpack_bf12x4_lo(b1.z, m1.y, exp_bias1), xf2, acc1);
                acc1 = fma(unpack_bf12x4_hi(b1.w, m1.y, exp_bias1), xf3, acc1);
            }

            float s0 = simd_sum(bf12_hsum4(acc0));
            float s1 = simd_sum(bf12_hsum4(acc1));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row1] = s1;
            }
        } else {
            float4 acc0 = float4(0.0f);
            for (uint i = simd_lane; i < vec16_cols; i += 32u) {
                uint x_base = i * 4u;
                uint4 b0 = b0_u4[i];
                uint2 m0 = m0_u2[i];
                acc0 = fma(unpack_bf12x4_lo(b0.x, m0.x, exp_bias0), x_vec[x_base], acc0);
                acc0 = fma(unpack_bf12x4_hi(b0.y, m0.x, exp_bias0), x_vec[x_base + 1u], acc0);
                acc0 = fma(unpack_bf12x4_lo(b0.z, m0.y, exp_bias0), x_vec[x_base + 2u], acc0);
                acc0 = fma(unpack_bf12x4_hi(b0.w, m0.y, exp_bias0), x_vec[x_base + 3u], acc0);
            }
            float s0 = simd_sum(bf12_hsum4(acc0));
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
        return;
    }

    // Scalar fallback for unaligned buffer offsets.
    if (has_row1) {
        uint exp_bias1 = bf12_row_exp_bias(exp_base[row1]);
        device const uchar* bf8_1 = bf8_0 + cols_sz;
        device const uchar* m4_1 = m4_0 + half_cols_sz;
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            float xv = x[c];
            uint half_c = c >> 1u;
            uint is_odd = c & 1u;
            s0 = fma(unpack_bf12_scalar(bf8_0[c], m4_0[half_c], is_odd, exp_bias0), xv, s0);
            s1 = fma(unpack_bf12_scalar(bf8_1[c], m4_1[half_c], is_odd, exp_bias1), xv, s1);
        }
        s0 = simd_sum(s0);
        s1 = simd_sum(s1);
        if (simd_lane == 0u) {
            y[row0] = s0;
            y[row1] = s1;
        }
    } else {
        float s0 = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            s0 = fma(unpack_bf12_scalar(bf8_0[c], m4_0[c >> 1u], c & 1u, exp_bias0), x[c], s0);
        }
        s0 = simd_sum(s0);
        if (simd_lane == 0u) {
            y[row0] = s0;
        }
    }
}

// ============================================================================
// 2. Fused Row-Interleaved BF12 Gate+Up+SwiGLU Decode GEMV
// ============================================================================

struct Bf12SwigluParams {
    uint inter_dim;
    uint in_dim;
    uint aligned_vec16;
    uint _pad;
};

// Fused decode MLP projection on row-interleaved BF12 weights `[2 * inter_dim, in_dim]`:
//   row `2 * r`     = `gate_proj[r, :]`
//   row `2 * r + 1` = `up_proj[r, :]`
//   `out[r] = silu(dot(gate_proj[r, :], x)) * dot(up_proj[r, :], x)`
// Dispatch: `(ceil(inter_dim / 4), 1, 1)` threadgroups of 4 simdgroups (128 threads).
kernel void gemv_bf12_swiglu(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Bf12SwigluParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint r = tg_id * 4u + simd_id;
    if (r >= p.inter_dim) {
        return;
    }

    uint gate_row = r * 2u;
    uint up_row = gate_row + 1u;
    size_t in_dim_sz = size_t(p.in_dim);
    size_t half_in_sz = in_dim_sz >> 1ul;

    uint exp_bias_g = bf12_row_exp_bias(exp_base[gate_row]);
    uint exp_bias_u = bf12_row_exp_bias(exp_base[up_row]);

    device const uchar* bf8_g = bf8 + size_t(gate_row) * in_dim_sz;
    device const uchar* bf8_u = bf8_g + in_dim_sz;
    device const uchar* m4_g = m4 + size_t(gate_row) * half_in_sz;
    device const uchar* m4_u = m4_g + half_in_sz;

    float g_lane = 0.0f;
    float u_lane = 0.0f;

    if (p.aligned_vec16 != 0u) {
        uint vec16_cols = p.in_dim >> 4u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        device const uint4* bg_u4 = reinterpret_cast<device const uint4*>(bf8_g);
        device const uint4* bu_u4 = reinterpret_cast<device const uint4*>(bf8_u);
        device const uint2* mg_u2 = reinterpret_cast<device const uint2*>(m4_g);
        device const uint2* mu_u2 = reinterpret_cast<device const uint2*>(m4_u);

        float4 acc_g = float4(0.0f);
        float4 acc_u = float4(0.0f);

        for (uint i = simd_lane; i < vec16_cols; i += 32u) {
            uint x_base = i * 4u;
            float4 xf0 = x_vec[x_base];
            float4 xf1 = x_vec[x_base + 1u];
            float4 xf2 = x_vec[x_base + 2u];
            float4 xf3 = x_vec[x_base + 3u];

            uint4 bg = bg_u4[i];
            uint2 mg = mg_u2[i];
            acc_g = fma(unpack_bf12x4_lo(bg.x, mg.x, exp_bias_g), xf0, acc_g);
            acc_g = fma(unpack_bf12x4_hi(bg.y, mg.x, exp_bias_g), xf1, acc_g);
            acc_g = fma(unpack_bf12x4_lo(bg.z, mg.y, exp_bias_g), xf2, acc_g);
            acc_g = fma(unpack_bf12x4_hi(bg.w, mg.y, exp_bias_g), xf3, acc_g);

            uint4 bu = bu_u4[i];
            uint2 mu = mu_u2[i];
            acc_u = fma(unpack_bf12x4_lo(bu.x, mu.x, exp_bias_u), xf0, acc_u);
            acc_u = fma(unpack_bf12x4_hi(bu.y, mu.x, exp_bias_u), xf1, acc_u);
            acc_u = fma(unpack_bf12x4_lo(bu.z, mu.y, exp_bias_u), xf2, acc_u);
            acc_u = fma(unpack_bf12x4_hi(bu.w, mu.y, exp_bias_u), xf3, acc_u);
        }

        g_lane = bf12_hsum4(acc_g);
        u_lane = bf12_hsum4(acc_u);
    } else {
        for (uint c = simd_lane; c < p.in_dim; c += 32u) {
            float xv = x[c];
            uint half_c = c >> 1u;
            uint is_odd = c & 1u;
            g_lane = fma(unpack_bf12_scalar(bf8_g[c], m4_g[half_c], is_odd, exp_bias_g), xv, g_lane);
            u_lane = fma(unpack_bf12_scalar(bf8_u[c], m4_u[half_c], is_odd, exp_bias_u), xv, u_lane);
        }
    }

    float g = simd_sum(g_lane);
    float u = simd_sum(u_lane);
    if (simd_lane == 0u) {
        out[r] = bf12_silu_f32(g) * u;
    }
}

// ============================================================================
// 3. Stage 1: Exact Cauchy-Schwarz BF8 Screening (`lm_head_bf8_cs_screen`)
// ============================================================================

struct Bf8CsScreenParams {
    uint vocab_size;
    uint hidden_size;
    uint aligned_vec16; // 1 iff hidden_size % 16 == 0, bf8 16B-aligned, x 16B-aligned
    uint _pad;
};

static inline void bf8_cs_record_row(
    float z_hat,
    uint row,
    device float* z_hat_f32,
    device const half* cs_radius_f16,
    thread float& local_l_max,
    thread float& local_u_max
) {
    z_hat_f32[row] = z_hat;
    float rad = float(cs_radius_f16[row]);
    if (isfinite(z_hat) && isfinite(rad)) {
        float lv = z_hat - rad;
        float uv = z_hat + rad;
        if (!isnan(lv) && lv > local_l_max) {
            local_l_max = lv;
        }
        if (isnan(uv)) {
            local_u_max = INFINITY;
        } else if (uv > local_u_max) {
            local_u_max = uv;
        }
    } else {
        // Any non-finite z_hat (including -inf / -NaN / +NaN / +inf) or non-finite radius
        // forces this block into Stage 2 inspection so Stage 3 resolves it exactly.
        local_u_max = INFINITY;
    }
}

// Stage 1 of exact Cauchy-Schwarz lm_head:
//   - Streams ONLY Plane 0 (`bf8`, 1 byte/weight = 50% of BF16, zero M4 traffic!)
//     plus `cs_radius_f16` (2 bytes/row).
//   - Computes coarse midpoint logits `z_hat_v = dot(w_bf8_mid[v], x)` in FP32,
//     processing 4 adjacent rows per inner loop iteration to reuse `x` 4x in registers.
//   - Writes exact FP32 `z_hat_f32[v]` (no FP16 `-inf` underflow or negative-NaN drop!)
//     plus per-block `block_l_max[tg_id]` and `block_u_max[tg_id]` (zero device atomics).
// Dispatch: `(ceil(vocab_size / 128), 1, 1)` threadgroups of 4 simdgroups (128 threads).
kernel void lm_head_bf8_cs_screen(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* exp_base [[buffer(1)]],
    device const half* cs_radius_f16 [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* z_hat_f32 [[buffer(4)]],
    device float* block_l_max [[buffer(5)]],
    device float* block_u_max [[buffer(6)]],
    constant Bf8CsScreenParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tg_base = tg_id * BF12_CS_ROWS_PER_TG;
    size_t hidden_sz = size_t(p.hidden_size);

    float local_l_max = -INFINITY;
    float local_u_max = -INFINITY;

    if (p.aligned_vec16 != 0u) {
        uint vec16_cols = p.hidden_size >> 4u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint quad = 0u; quad < BF12_CS_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            device const uchar* w0 = bf8 + size_t(row0) * hidden_sz;

            if (row0 + 3u < p.vocab_size) {
                uint eb0 = bf12_row_exp_bias_mid(exp_base[row0]);
                uint eb1 = bf12_row_exp_bias_mid(exp_base[row0 + 1u]);
                uint eb2 = bf12_row_exp_bias_mid(exp_base[row0 + 2u]);
                uint eb3 = bf12_row_exp_bias_mid(exp_base[row0 + 3u]);

                device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0);
                device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz);
                device const uint4* w2_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 2ul);
                device const uint4* w3_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 3ul);

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                float4 acc3 = float4(0.0f);

                for (uint i = simd_lane; i < vec16_cols; i += 32u) {
                    uint x_base = i * 4u;
                    float4 xf0 = x_vec[x_base];
                    float4 xf1 = x_vec[x_base + 1u];
                    float4 xf2 = x_vec[x_base + 2u];
                    float4 xf3 = x_vec[x_base + 3u];

                    uint4 b0 = w0_u4[i];
                    acc0 = fma(unpack_bf8x4_mid(b0.x, eb0), xf0, acc0);
                    acc0 = fma(unpack_bf8x4_mid(b0.y, eb0), xf1, acc0);
                    acc0 = fma(unpack_bf8x4_mid(b0.z, eb0), xf2, acc0);
                    acc0 = fma(unpack_bf8x4_mid(b0.w, eb0), xf3, acc0);

                    uint4 b1 = w1_u4[i];
                    acc1 = fma(unpack_bf8x4_mid(b1.x, eb1), xf0, acc1);
                    acc1 = fma(unpack_bf8x4_mid(b1.y, eb1), xf1, acc1);
                    acc1 = fma(unpack_bf8x4_mid(b1.z, eb1), xf2, acc1);
                    acc1 = fma(unpack_bf8x4_mid(b1.w, eb1), xf3, acc1);

                    uint4 b2 = w2_u4[i];
                    acc2 = fma(unpack_bf8x4_mid(b2.x, eb2), xf0, acc2);
                    acc2 = fma(unpack_bf8x4_mid(b2.y, eb2), xf1, acc2);
                    acc2 = fma(unpack_bf8x4_mid(b2.z, eb2), xf2, acc2);
                    acc2 = fma(unpack_bf8x4_mid(b2.w, eb2), xf3, acc2);

                    uint4 b3 = w3_u4[i];
                    acc3 = fma(unpack_bf8x4_mid(b3.x, eb3), xf0, acc3);
                    acc3 = fma(unpack_bf8x4_mid(b3.y, eb3), xf1, acc3);
                    acc3 = fma(unpack_bf8x4_mid(b3.z, eb3), xf2, acc3);
                    acc3 = fma(unpack_bf8x4_mid(b3.w, eb3), xf3, acc3);
                }

                float v0 = simd_sum(bf12_hsum4(acc0));
                float v1 = simd_sum(bf12_hsum4(acc1));
                float v2 = simd_sum(bf12_hsum4(acc2));
                float v3 = simd_sum(bf12_hsum4(acc3));

                if (simd_lane < 4u) {
                    float z_hat = (simd_lane == 0u) ? v0
                                : ((simd_lane == 1u) ? v1
                                : ((simd_lane == 2u) ? v2 : v3));
                    bf8_cs_record_row(
                        z_hat,
                        row0 + simd_lane,
                        z_hat_f32,
                        cs_radius_f16,
                        local_l_max,
                        local_u_max
                    );
                }
            } else {
                uint rem = p.vocab_size - row0;
                for (uint r_off = 0u; r_off < rem; ++r_off) {
                    uint r = row0 + r_off;
                    uint eb = bf12_row_exp_bias_mid(exp_base[r]);
                    device const uint4* wr_u4 =
                        reinterpret_cast<device const uint4*>(w0 + size_t(r_off) * hidden_sz);
                    float4 acc = float4(0.0f);
                    for (uint i = simd_lane; i < vec16_cols; i += 32u) {
                        uint x_base = i * 4u;
                        uint4 b = wr_u4[i];
                        acc = fma(unpack_bf8x4_mid(b.x, eb), x_vec[x_base], acc);
                        acc = fma(unpack_bf8x4_mid(b.y, eb), x_vec[x_base + 1u], acc);
                        acc = fma(unpack_bf8x4_mid(b.z, eb), x_vec[x_base + 2u], acc);
                        acc = fma(unpack_bf8x4_mid(b.w, eb), x_vec[x_base + 3u], acc);
                    }
                    float z_hat = simd_sum(bf12_hsum4(acc));
                    if (simd_lane == 0u) {
                        bf8_cs_record_row(
                            z_hat,
                            r,
                            z_hat_f32,
                            cs_radius_f16,
                            local_l_max,
                            local_u_max
                        );
                    }
                }
            }
        }
    } else {
        // Scalar fallback for unaligned x/bf8 offsets.
        for (uint quad = 0u; quad < BF12_CS_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            uint rem = min(4u, p.vocab_size - row0);
            device const uchar* w0 = bf8 + size_t(row0) * hidden_sz;
            for (uint r_off = 0u; r_off < rem; ++r_off) {
                uint r = row0 + r_off;
                uint eb = bf12_row_exp_bias_mid(exp_base[r]);
                device const uchar* wr = w0 + size_t(r_off) * hidden_sz;
                float acc = 0.0f;
                for (uint c = simd_lane; c < p.hidden_size; c += 32u) {
                    acc = fma(unpack_bf8_mid_scalar(wr[c], eb), x[c], acc);
                }
                float z_hat = simd_sum(acc);
                if (simd_lane == 0u) {
                    bf8_cs_record_row(
                        z_hat,
                        r,
                        z_hat_f32,
                        cs_radius_f16,
                        local_l_max,
                        local_u_max
                    );
                }
            }
        }
    }

    // Reduce lanes 0..3 inside each simdgroup (uniform shuffle across all lanes).
    for (ushort offset = 2u; offset > 0u; offset >>= 1u) {
        float ol = simd_shuffle_down(local_l_max, offset);
        float ou = simd_shuffle_down(local_u_max, offset);
        if (simd_lane < offset) {
            local_l_max = bf12_max_no_nan(local_l_max, ol);
            local_u_max = bf12_max_no_nan(local_u_max, ou);
        }
    }

    threadgroup float sg_l[4];
    threadgroup float sg_u[4];
    if (simd_lane == 0u) {
        sg_l[simd_id] = local_l_max;
        sg_u[simd_id] = local_u_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float tg_l = bf12_max_no_nan(
            bf12_max_no_nan(sg_l[0], sg_l[1]),
            bf12_max_no_nan(sg_l[2], sg_l[3])
        );
        float tg_u = bf12_max_no_nan(
            bf12_max_no_nan(sg_u[0], sg_u[1]),
            bf12_max_no_nan(sg_u[2], sg_u[3])
        );
        block_l_max[tg_id] = tg_l;
        block_u_max[tg_id] = tg_u;
    }
}

// ============================================================================
// 4. Stage 2: Hierarchical Candidate Collection (`lm_head_cs_collect_candidates`)
// ============================================================================

struct CsCollectParams {
    uint vocab_size;
    uint num_blocks;
    uint max_candidates;
    float cutoff_delta; // 0.0f for exact greedy; T * ln(min_p) <= 0.0f for exact min_p
};

// Stage 2 of exact Cauchy-Schwarz lm_head (1 TG of 256 threads):
//   1. Reduces exact `global_L_max = max_b(block_l_max[b])` (stateless & idempotent)
//      and guards `cutoff_delta` against `NaN` / `-inf` (falls back to `-INFINITY` = keep all).
//   2. Scans `block_u_max` in chunks of 256 blocks, skipping >99% of blocks in 1 compare.
//   3. For each hot block with `!isfinite(bu) || bu >= threshold`, inspects all 128 rows in
//      parallel against exact FP32 `z_hat_f32[row] + float(cs_radius_f16[row])` (zero FP16
//      rounding slack needed!) and writes surviving row IDs to `cand_ids[slot]` (guarded by
//      `slot < p.max_candidates`).
//   4. Writes the UNCLAMPED survivor count `total` to `cand_count_out[0]` so Stage 3 detects
//      any `total > p.max_candidates` overflow and falls back to a full-vocab exact BF12 scan!
// Dispatch: `(1, 1, 1)` threadgroup of `(256, 1, 1)` threads.
kernel void lm_head_cs_collect_candidates(
    device const float* z_hat_f32 [[buffer(0)]],
    device const half* cs_radius_f16 [[buffer(1)]],
    device const float* block_l_max [[buffer(2)]],
    device const float* block_u_max [[buffer(3)]],
    device uint* cand_ids [[buffer(4)]],
    device uint* cand_count_out [[buffer(5)]],
    constant CsCollectParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // 1. Reduce exact global_L_max across all blocks (IEEE-754 NaN-safe reduction).
    float l_best = -INFINITY;
    for (uint b = tid; b < p.num_blocks; b += tg_size) {
        float lv = block_l_max[b];
        if (!isnan(lv) && lv > l_best) {
            l_best = lv;
        }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float ol = simd_shuffle_down(l_best, offset);
        if (simd_lane + offset < 32u) {
            l_best = bf12_max_no_nan(l_best, ol);
        }
    }

    threadgroup float sg_max[32];
    threadgroup atomic_uint tg_cand_count;
    threadgroup atomic_uint tg_hot_count;
    threadgroup uint hot_blocks[256];

    if (simd_lane == 0u) {
        sg_max[simd_id] = l_best;
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_cand_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simd = (tg_size + 31u) >> 5u;
    if (simd_id == 0u) {
        float v = (simd_lane < num_simd) ? sg_max[simd_lane] : -INFINITY;
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_down(v, offset);
            if (simd_lane + offset < 32u) {
                v = bf12_max_no_nan(v, ov);
            }
        }
        if (simd_lane == 0u) {
            if (isnan(p.cutoff_delta) || !isfinite(v)) {
                sg_max[0] = -INFINITY;
            } else {
                float thr = v + p.cutoff_delta;
                sg_max[0] = isnan(thr) ? -INFINITY : thr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float threshold = sg_max[0];

    // 2. Two-level hierarchical scan in chunks of 256 blocks (handles arbitrary vocab_size).
    for (uint block_base = 0u; block_base < p.num_blocks; block_base += 256u) {
        if (tid == 0u) {
            atomic_store_explicit(&tg_hot_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint b = block_base + tid;
        if (b < p.num_blocks) {
            float bu = block_u_max[b];
            if (!isfinite(bu) || bu >= threshold) {
                uint hslot = atomic_fetch_add_explicit(&tg_hot_count, 1u, memory_order_relaxed);
                hot_blocks[hslot] = b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint hcount = atomic_load_explicit(&tg_hot_count, memory_order_relaxed);
        // Process 2 hot blocks at once across 256 threads (128 threads/block = 100% coalesced).
        uint half_id = tid >> 7u;      // 0 or 1
        uint local_r = tid & 127u;     // 0..127
        for (uint k = 0u; k < hcount; k += 2u) {
            uint hk = k + half_id;
            if (hk < hcount) {
                uint row = hot_blocks[hk] * BF12_CS_ROWS_PER_TG + local_r;
                if (row < p.vocab_size) {
                    float zf = z_hat_f32[row];
                    float rf = float(cs_radius_f16[row]);
                    bool keep;
                    if (!isfinite(zf) || !isfinite(rf)) {
                        keep = true;
                    } else {
                        float u_val = zf + rf;
                        keep = isnan(u_val) || (u_val >= threshold);
                    }

                    if (keep) {
                        uint slot = atomic_fetch_add_explicit(
                            &tg_cand_count,
                            1u,
                            memory_order_relaxed
                        );
                        if (slot < p.max_candidates) {
                            cand_ids[slot] = row;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        // Store UNCLAMPED total so Stage 3 detects `total > max_candidates` and falls back
        // to scanning all `0..vocab_size` rows (zero possibility of silent truncation!).
        cand_count_out[0] = atomic_load_explicit(&tg_cand_count, memory_order_relaxed);
    }
}

// ============================================================================
// 5. Stage 3a + 3b: Multi-TG Exact M4 Refinement (`lm_head_m4_cs_refine_greedy`
//    + `lm_head_m4_cs_refine_reduce`)
// ============================================================================

struct Bf12RefineParams {
    uint vocab_size;
    uint hidden_size;
    uint max_candidates;
    uint aligned_vec16; // 1 iff hidden_size % 16 == 0, bf8 16B-aligned, m4 8B-aligned, x 16B-aligned
};

struct Bf12RefinePartial {
    float max_logit;
    uint argmax_idx;
};

struct Bf12GreedyResult {
    uint argmax_idx;
    float max_logit;
    uint cand_count;
    uint _pad;
};

// Stage 3a of exact Cauchy-Schwarz lm_head (multi-TG, zero CPU-GPU sync!):
//   - Dispatches `BF12_CS_REFINE_TGS` (32) threadgroups of 256 threads (8 simdgroups/TG = 256
//     concurrent simdgroups across M4 Max cores!) so flat/hard real prompts with 100-5,000
//     survivors refine in <0.02 ms instead of stalling on 1 GPU core.
//   - If `cand_count_buf[0] > p.max_candidates` (candidate list overflow), automatically scans
//     ALL `0..p.vocab_size` rows in exact BF12 so truncation can NEVER return a wrong argmax!
//   - Writes one 8-byte `Bf12RefinePartial` per threadgroup to `partials[tg_id]`.
// Dispatch: `(BF12_CS_REFINE_TGS, 1, 1)` threadgroups of `(BF12_CS_REFINE_THREADS, 1, 1)`.
kernel void lm_head_m4_cs_refine_greedy(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const uint* cand_ids [[buffer(4)]],
    device const uint* cand_count_buf [[buffer(5)]],
    device Bf12RefinePartial* partials [[buffer(6)]],
    constant Bf12RefineParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint grid_tgs [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint num_simd_tg = tg_size >> 5u;
    uint global_sg = tg_id * num_simd_tg + simd_id;
    uint total_sgs = grid_tgs * num_simd_tg;

    uint raw_count = cand_count_buf[0];
    bool overflow = (raw_count > p.max_candidates);
    uint work_count = overflow ? p.vocab_size : raw_count;

    size_t hidden_sz = size_t(p.hidden_size);
    size_t half_hidden_sz = hidden_sz >> 1ul;

    float best_logit = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    if (p.aligned_vec16 != 0u) {
        uint vec16_cols = p.hidden_size >> 4u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint k = global_sg; k < work_count; k += total_sgs) {
            uint row = overflow ? k : cand_ids[k];
            if (row >= p.vocab_size) {
                continue;
            }
            uint eb = bf12_row_exp_bias(exp_base[row]);
            device const uint4* b_u4 =
                reinterpret_cast<device const uint4*>(bf8 + size_t(row) * hidden_sz);
            device const uint2* m_u2 =
                reinterpret_cast<device const uint2*>(m4 + size_t(row) * half_hidden_sz);

            float4 acc = float4(0.0f);
            for (uint i = simd_lane; i < vec16_cols; i += 32u) {
                uint x_base = i * 4u;
                uint4 b = b_u4[i];
                uint2 m = m_u2[i];
                acc = fma(unpack_bf12x4_lo(b.x, m.x, eb), x_vec[x_base], acc);
                acc = fma(unpack_bf12x4_hi(b.y, m.x, eb), x_vec[x_base + 1u], acc);
                acc = fma(unpack_bf12x4_lo(b.z, m.y, eb), x_vec[x_base + 2u], acc);
                acc = fma(unpack_bf12x4_hi(b.w, m.y, eb), x_vec[x_base + 3u], acc);
            }
            float val = simd_sum(bf12_hsum4(acc));
            if (simd_lane == 0u && bf12_greedy_better(val, row, best_logit, best_idx)) {
                best_logit = val;
                best_idx = row;
            }
        }
    } else {
        for (uint k = global_sg; k < work_count; k += total_sgs) {
            uint row = overflow ? k : cand_ids[k];
            if (row >= p.vocab_size) {
                continue;
            }
            uint eb = bf12_row_exp_bias(exp_base[row]);
            device const uchar* b_row = bf8 + size_t(row) * hidden_sz;
            device const uchar* m_row = m4 + size_t(row) * half_hidden_sz;

            float acc = 0.0f;
            for (uint c = simd_lane; c < p.hidden_size; c += 32u) {
                acc = fma(unpack_bf12_scalar(b_row[c], m_row[c >> 1u], c & 1u, eb), x[c], acc);
            }
            float val = simd_sum(acc);
            if (simd_lane == 0u && bf12_greedy_better(val, row, best_logit, best_idx)) {
                best_logit = val;
                best_idx = row;
            }
        }
    }

    threadgroup float sg_logit[32];
    threadgroup uint sg_idx[32];
    if (simd_lane == 0u) {
        sg_logit[simd_id] = best_logit;
        sg_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (simd_lane < num_simd_tg) ? sg_logit[simd_lane] : -INFINITY;
        uint idx = (simd_lane < num_simd_tg) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_down(val, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (simd_lane + offset < 32u && bf12_greedy_better(ov, oi, val, idx)) {
                val = ov;
                idx = oi;
            }
        }
        if (simd_lane == 0u) {
            partials[tg_id].max_logit = val;
            partials[tg_id].argmax_idx = idx;
        }
    }
}

// Stage 3b of exact Cauchy-Schwarz lm_head: 1 simdgroup (32 threads, <1 us!) merges the
// `num_partials` (32) threadgroup winners with strict smallest-index tie-breaking into
// `(result, out_result_off)`. Clamps cleanly to `argmax_idx = 0` if no valid candidate exists.
// Dispatch: `(1, 1, 1)` threadgroup of `(32, 1, 1)` threads.
kernel void lm_head_m4_cs_refine_reduce(
    device const Bf12RefinePartial* partials [[buffer(0)]],
    device const uint* cand_count_buf [[buffer(1)]],
    device Bf12GreedyResult* result [[buffer(2)]],
    constant uint& num_partials [[buffer(3)]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    float val = -INFINITY;
    uint idx = 0xFFFFFFFFu;

    for (uint i = simd_lane; i < num_partials; i += 32u) {
        Bf12RefinePartial pt = partials[i];
        if (bf12_greedy_better(pt.max_logit, pt.argmax_idx, val, idx)) {
            val = pt.max_logit;
            idx = pt.argmax_idx;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_down(val, offset);
        uint oi = simd_shuffle_down(idx, offset);
        if (simd_lane + offset < 32u && bf12_greedy_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }

    if (simd_lane == 0u) {
        result[0].argmax_idx = (idx == 0xFFFFFFFFu) ? 0u : idx;
        result[0].max_logit = (idx == 0xFFFFFFFFu) ? -INFINITY : val;
        result[0].cand_count = cand_count_buf[0];
        result[0]._pad = 0u;
    }
}

// ============================================================================
// 6. BF12 Embedding Gather (`embed_gather_bf12`)
// ============================================================================

struct Bf12EmbedGatherParams {
    uint vocab_size;
    uint hidden_size;
    uint seq_len;
    uint aligned_vec16; // 1 iff hidden_size % 16 == 0, bf8 16B, m4 8B, out 16B aligned
};

// Gather `seq_len` rows of BF12 embeddings `(bf8, m4, exp_base)` into FP32 `out [seq_len, hidden_size]`.
// Out-of-bounds token IDs (`tok >= vocab_size`) zero-fill their output row cleanly.
// Dispatch: `(ceil(ceil(hidden_size / 16) / tg_x), seq_len, 1)` threadgroups of `(tg_x, 1, 1)`.
kernel void embed_gather_bf12(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const uint* token_ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Bf12EmbedGatherParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint tok_idx = gid.y;
    uint c_vec16 = gid.x;
    uint c0 = c_vec16 * 16u;
    if (tok_idx >= p.seq_len || c0 >= p.hidden_size) {
        return;
    }

    size_t hidden_sz = size_t(p.hidden_size);
    device float* out_row = out + size_t(tok_idx) * hidden_sz;
    uint tok = token_ids[tok_idx];

    if (p.aligned_vec16 != 0u) {
        device float4* out4 = reinterpret_cast<device float4*>(out_row);
        uint out_base = c_vec16 * 4u;
        if (tok >= p.vocab_size) {
            out4[out_base] = float4(0.0f);
            out4[out_base + 1u] = float4(0.0f);
            out4[out_base + 2u] = float4(0.0f);
            out4[out_base + 3u] = float4(0.0f);
            return;
        }
        uint eb = bf12_row_exp_bias(exp_base[tok]);
        size_t half_hidden_sz = hidden_sz >> 1ul;
        device const uint4* b_u4 =
            reinterpret_cast<device const uint4*>(bf8 + size_t(tok) * hidden_sz);
        device const uint2* m_u2 =
            reinterpret_cast<device const uint2*>(m4 + size_t(tok) * half_hidden_sz);

        uint4 b = b_u4[c_vec16];
        uint2 m = m_u2[c_vec16];
        out4[out_base] = unpack_bf12x4_lo(b.x, m.x, eb);
        out4[out_base + 1u] = unpack_bf12x4_hi(b.y, m.x, eb);
        out4[out_base + 2u] = unpack_bf12x4_lo(b.z, m.y, eb);
        out4[out_base + 3u] = unpack_bf12x4_hi(b.w, m.y, eb);
        return;
    }

    // Scalar fallback for unaligned buffer offsets.
    uint end = min(c0 + 16u, p.hidden_size);
    if (tok >= p.vocab_size) {
        for (uint c = c0; c < end; ++c) {
            out_row[c] = 0.0f;
        }
        return;
    }
    uint eb = bf12_row_exp_bias(exp_base[tok]);
    size_t half_hidden_sz = hidden_sz >> 1ul;
    device const uchar* b_row = bf8 + size_t(tok) * hidden_sz;
    device const uchar* m_row = m4 + size_t(tok) * half_hidden_sz;
    for (uint c = c0; c < end; ++c) {
        out_row[c] = unpack_bf12_scalar(b_row[c], m_row[c >> 1u], c & 1u, eb);
    }
}

// ============================================================================
// 7. Zero-Spill BF12 Prefill GEMMs (BM=32, BN=32, BK=64, 0 stack `alloca`s)
//    Unpacks BF12 directly into `threadgroup bfloat Bs[32][72]` and executes
//    native Metal 3.2 mixed-precision `f32 * bf16 -> f32` simdgroup MMA!
// ============================================================================

constant uint BF12_GEMM_BM = 32u;
constant uint BF12_GEMM_BN = 32u;
constant uint BF12_GEMM_BK = 64u;
constant uint BF12_GEMM_AS_STRIDE = 68u;  // 64 + 4 floats (272 B = 17 * 16 B)
constant uint BF12_GEMM_BS_STRIDE = 72u;  // 64 + 8 bfloats (144 B = 9 * 16 B)
constant uint BF12_GEMM_OUT_STRIDE = 36u; // 32 + 4 floats (144 B; 32*36*4 == 32*72*2 = 4,608 B)

union Bf12GemmATile {
    float as[BF12_GEMM_BM][BF12_GEMM_AS_STRIDE]; // 8,704 B
    uint4 _align16[1];
};

union Bf12GemmBAndOut32 {
    bfloat bs[BF12_GEMM_BN][BF12_GEMM_BS_STRIDE];       // 4,608 B
    float out_tile[BF12_GEMM_BM][BF12_GEMM_OUT_STRIDE]; // 4,608 B (total TG SRAM = 13.0 KiB!)
    uint4 _align16[1];
};

struct Bf12GemmParams {
    uint rows;
    uint out_dim;
    uint in_dim;
    uint align_flags; // bit 0: x_vec4 (x_off%16==0 && in_dim%4==0)
                      // bit 1: w_vec16 (bf8_off%16==0 && m4_off%8==0 && in_dim%16==0)
};

struct Bf12GemmSplit4Params {
    uint rows;
    uint in_dim;
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint align_flags;
    uint _pad;
};

struct Bf12GemmSwigluParams {
    uint rows;
    uint inter_dim;
    uint in_dim;
    uint align_flags;
};

static inline __attribute__((always_inline)) uint bf12_row_exp_bias16(uchar exp_base) {
    uint eb = max(uint(exp_base), 1u);
    return (eb - 1u) << 7u;
}

// Unpack 4 BF12 weights from 1 `bf8` uint + low 16 bits of `m4_32` into 2 packed uints
// containing 4 little-endian 16-bit BF16 bit patterns (zero FP32 round-trip!).
static inline __attribute__((always_inline)) uint2 unpack_bf12x4_bf16_lo(
    uint bf8_w,
    uint m4_32,
    uint exp_bias16
) {
    uchar4 b = as_type<uchar4>(bf8_w);
    uint4 bu = uint4(b);
    uint4 m4 = uint4(
        m4_32 & 0x000Fu,
        (m4_32 >> 4u) & 0x000Fu,
        (m4_32 >> 8u) & 0x000Fu,
        (m4_32 >> 12u) & 0x000Fu
    );
    uint4 bits = ((bu & 0x80u) << 8u) | (((bu & 0x7Fu) << 4u) + exp_bias16) | m4;
    bits = select(uint4(0u), bits, bu != 0u);
    return uint2(bits.x | (bits.y << 16u), bits.z | (bits.w << 16u));
}

// Unpack 4 BF12 weights from 1 `bf8` uint + high 16 bits of `m4_32` into 2 packed uints
// containing 4 little-endian 16-bit BF16 bit patterns.
static inline __attribute__((always_inline)) uint2 unpack_bf12x4_bf16_hi(
    uint bf8_w,
    uint m4_32,
    uint exp_bias16
) {
    uchar4 b = as_type<uchar4>(bf8_w);
    uint4 bu = uint4(b);
    uint4 m4 = uint4(
        (m4_32 >> 16u) & 0x000Fu,
        (m4_32 >> 20u) & 0x000Fu,
        (m4_32 >> 24u) & 0x000Fu,
        m4_32 >> 28u
    );
    uint4 bits = ((bu & 0x80u) << 8u) | (((bu & 0x7Fu) << 4u) + exp_bias16) | m4;
    bits = select(uint4(0u), bits, bu != 0u);
    return uint2(bits.x | (bits.y << 16u), bits.z | (bits.w << 16u));
}

static inline __attribute__((always_inline)) bfloat unpack_bf12_bf16_scalar(
    uchar bf8_b,
    uchar m4_b,
    uint is_odd,
    uint exp_bias16
) {
    if (bf8_b == 0u) {
        return bfloat(0.0f);
    }
    uint bu = uint(bf8_b);
    uint nib = (is_odd != 0u) ? (uint(m4_b) >> 4u) : (uint(m4_b) & 0x0Fu);
    ushort bits = ushort(((bu & 0x80u) << 8u) | (((bu & 0x7Fu) << 4u) + exp_bias16) | nib);
    return as_type<bfloat>(bits);
}

// Cooperatively load [32, 64] FP32 activation tile into `As[32][68]` (4 float4 chunks/thread).
static inline __attribute__((always_inline)) void bf12_gemm_load_as_tile(
    threadgroup float (&As)[BF12_GEMM_BM][BF12_GEMM_AS_STRIDE],
    device const float* x,
    uint m_base,
    uint k_base,
    uint rows,
    uint in_dim,
    uint align_flags,
    uint tid
) {
    size_t in_dim_sz = size_t(in_dim);
    bool x_vec4 = (align_flags & 1u) != 0u;
    uint lm0 = tid >> 4u;        // 0..7 (steps by +8 per iter)
    uint lk = (tid & 15u) << 2u; // 0, 4, 8, ..., 60

    if (x_vec4 && m_base + BF12_GEMM_BM <= rows && k_base + BF12_GEMM_BK <= in_dim) {
        size_t base_idx = size_t(m_base + lm0) * in_dim_sz + size_t(k_base + lk);
        size_t step8 = 8ul * in_dim_sz;
        float4 v0 = *reinterpret_cast<device const float4*>(x + base_idx);
        float4 v1 = *reinterpret_cast<device const float4*>(x + base_idx + step8);
        float4 v2 = *reinterpret_cast<device const float4*>(x + base_idx + step8 * 2ul);
        float4 v3 = *reinterpret_cast<device const float4*>(x + base_idx + step8 * 3ul);
        *reinterpret_cast<threadgroup float4*>(&As[lm0][lk]) = v0;
        *reinterpret_cast<threadgroup float4*>(&As[lm0 + 8u][lk]) = v1;
        *reinterpret_cast<threadgroup float4*>(&As[lm0 + 16u][lk]) = v2;
        *reinterpret_cast<threadgroup float4*>(&As[lm0 + 24u][lk]) = v3;
        return;
    }

    uint gk = k_base + lk;
    #pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
        uint lm = lm0 + iter * 8u;
        uint gm = m_base + lm;

        float4 v;
        if (gm < rows && gk < in_dim) {
            if (x_vec4) {
                device const float4* x_vec =
                    reinterpret_cast<device const float4*>(x + size_t(gm) * in_dim_sz);
                v = x_vec[gk >> 2u];
            } else {
                device const float* x_row = x + size_t(gm) * in_dim_sz;
                v.x = x_row[gk];
                v.y = (gk + 1u < in_dim) ? x_row[gk + 1u] : 0.0f;
                v.z = (gk + 2u < in_dim) ? x_row[gk + 2u] : 0.0f;
                v.w = (gk + 3u < in_dim) ? x_row[gk + 3u] : 0.0f;
            }
        } else {
            v = float4(0.0f);
        }
        *reinterpret_cast<threadgroup float4*>(&As[lm][lk]) = v;
    }
}

// Cooperatively unpack [32, 64] BF12 weight tile directly into `Bs[32][72]` (`bfloat`):
// 128 threads = 32 rows (`tid >> 2`) x 4 chunks of 16 weights (`(tid & 3) << 4`).
// Exactly ONE `uint4` BF8 load + ONE `uint2` M4 load -> TWO 128-bit `uint4` SRAM stores/thread!
static inline __attribute__((always_inline)) void bf12_gemm_load_bs_tile_bn32(
    threadgroup bfloat (&Bs)[BF12_GEMM_BN][BF12_GEMM_BS_STRIDE],
    device const uchar* bf8,
    device const uchar* m4,
    device const uchar* exp_base,
    uint n_base,
    uint k_base,
    uint total_out,
    uint in_dim,
    uint align_flags,
    uint tid
) {
    uint ln = tid >> 2u;         // 0..31
    uint lk = (tid & 3u) << 4u;  // 0, 16, 32, 48
    uint gn = n_base + ln;
    uint gk = k_base + lk;

    if (gn < total_out && gk < in_dim) {
        size_t in_dim_sz = size_t(in_dim);
        size_t half_in_sz = in_dim_sz >> 1ul;
        uint eb16 = bf12_row_exp_bias16(exp_base[gn]);
        bool w_vec16 = (align_flags & 2u) != 0u;

        if (w_vec16) {
            device const uint4* b_u4 =
                reinterpret_cast<device const uint4*>(bf8 + size_t(gn) * in_dim_sz + size_t(gk));
            device const uint2* m_u2 = reinterpret_cast<device const uint2*>(
                m4 + size_t(gn) * half_in_sz + size_t(gk >> 1u)
            );
            uint4 b = b_u4[0];
            uint2 m = m_u2[0];
            uint2 p0 = unpack_bf12x4_bf16_lo(b.x, m.x, eb16);
            uint2 p1 = unpack_bf12x4_bf16_hi(b.y, m.x, eb16);
            uint2 p2 = unpack_bf12x4_bf16_lo(b.z, m.y, eb16);
            uint2 p3 = unpack_bf12x4_bf16_hi(b.w, m.y, eb16);
            *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk]) = uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk + 8u]) = uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            device const uchar* b_row = bf8 + size_t(gn) * in_dim_sz;
            device const uchar* m_row = m4 + size_t(gn) * half_in_sz;
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) {
                uint c = gk + d;
                Bs[ln][lk + d] = (c < in_dim)
                    ? unpack_bf12_bf16_scalar(b_row[c], m_row[c >> 1u], c & 1u, eb16)
                    : bfloat(0.0f);
            }
        }
    } else {
        *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk]) = uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk + 8u]) = uint4(0u);
    }
}

// Zero-spill mixed-precision MMA step for BM=32, BN=32, BK=64 (4 explicit scalar accumulators).
static inline __attribute__((always_inline)) void bf12_gemm_mma_step_bn32(
    threadgroup const float (&As)[BF12_GEMM_BM][BF12_GEMM_AS_STRIDE],
    threadgroup const bfloat (&Bs)[BF12_GEMM_BN][BF12_GEMM_BS_STRIDE],
    uint sg_m,
    uint sg_n,
    thread simdgroup_float8x8& c00,
    thread simdgroup_float8x8& c01,
    thread simdgroup_float8x8& c10,
    thread simdgroup_float8x8& c11
) {
    uint a_row0 = sg_m * 16u;
    uint a_row1 = a_row0 + 8u;
    uint b_col0 = sg_n * 16u;

    for (uint kk = 0u; kk < BF12_GEMM_BK; kk += 8u) {
        simdgroup_float8x8 a0;
        simdgroup_float8x8 a1;
        simdgroup_bfloat8x8 b0;
        simdgroup_bfloat8x8 b1;

        simdgroup_load(a0, &As[a_row0][kk], BF12_GEMM_AS_STRIDE);
        simdgroup_load(a1, &As[a_row1][kk], BF12_GEMM_AS_STRIDE);
        simdgroup_load(b0, &Bs[b_col0][kk], BF12_GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b1, &Bs[b_col0 + 8u][kk], BF12_GEMM_BS_STRIDE, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

static inline __attribute__((always_inline)) void bf12_gemm_store_direct_bn32(
    device float* dst,
    size_t dst_stride,
    uint gm_base,
    uint gn_base,
    uint sg_m,
    uint sg_n,
    simdgroup_float8x8 c00,
    simdgroup_float8x8 c01,
    simdgroup_float8x8 c10,
    simdgroup_float8x8 c11
) {
    size_t gm0 = size_t(gm_base + sg_m * 16u);
    size_t gm1 = gm0 + 8ul;
    size_t gn0 = size_t(gn_base + sg_n * 16u);

    simdgroup_store(c00, dst + gm0 * dst_stride + gn0, dst_stride);
    simdgroup_store(c01, dst + gm0 * dst_stride + gn0 + 8ul, dst_stride);
    simdgroup_store(c10, dst + gm1 * dst_stride + gn0, dst_stride);
    simdgroup_store(c11, dst + gm1 * dst_stride + gn0 + 8ul, dst_stride);
}

static inline __attribute__((always_inline)) void bf12_gemm_stage_out_bn32(
    threadgroup float (&out_tile)[BF12_GEMM_BM][BF12_GEMM_OUT_STRIDE],
    uint sg_m,
    uint sg_n,
    simdgroup_float8x8 c00,
    simdgroup_float8x8 c01,
    simdgroup_float8x8 c10,
    simdgroup_float8x8 c11
) {
    uint r0 = sg_m * 16u;
    uint r1 = r0 + 8u;
    uint col0 = sg_n * 16u;

    simdgroup_store(c00, &out_tile[r0][col0], BF12_GEMM_OUT_STRIDE);
    simdgroup_store(c01, &out_tile[r0][col0 + 8u], BF12_GEMM_OUT_STRIDE);
    simdgroup_store(c10, &out_tile[r1][col0], BF12_GEMM_OUT_STRIDE);
    simdgroup_store(c11, &out_tile[r1][col0 + 8u], BF12_GEMM_OUT_STRIDE);
}

// Multi-row BF12 prefill GEMM (BM=32, BN=32, BK=64, 0 stack `alloca`s, 13.0 KiB SRAM):
//   Y[r, o] = sum_{k=0..in_dim} X[r, k] * bf12(W[o, k])
// Dispatch: `(ceil(out_dim / 32), ceil(rows / 32), 1)` threadgroups of 128 threads.
kernel void gemm_bf12_f32(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Bf12GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * BF12_GEMM_BM;
    uint n_base = tg_id.x * BF12_GEMM_BN;
    if (m_base >= p.rows || n_base >= p.out_dim) {
        return;
    }

    threadgroup Bf12GemmATile tile_a;
    threadgroup Bf12GemmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += BF12_GEMM_BK) {
        bf12_gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        bf12_gemm_load_bs_tile_bn32(
            tile_b.bs, bf8, m4, exp_base, n_base, k_base, p.out_dim, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bf12_gemm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + BF12_GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t out_dim_sz = size_t(p.out_dim);
    if (m_base + BF12_GEMM_BM <= p.rows && n_base + BF12_GEMM_BN <= p.out_dim) {
        bf12_gemm_store_direct_bn32(y, out_dim_sz, m_base, n_base, sg_m, sg_n, c00, c01, c10, c11);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    bf12_gemm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 31u;
    uint gn = n_base + ln;
    if (gn < p.out_dim) {
        uint lm_start = tid >> 5u;
        for (uint lm = lm_start; lm < BF12_GEMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                y[size_t(gm) * out_dim_sz + size_t(gn)] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// Fused 4-way (or 3-way when `d3 == 0`) stacked BF12 prefill GEMM (BM=32, BN=32, BK=64):
// Projects `X [rows, in_dim]` through stacked BF12 `W [d0+d1+d2+d3, in_dim]` in ONE dispatch
// and routes columns `[0..d0) -> y0`, `[d0..d0+d1) -> y1`, `[..+d2) -> y2`, `[..+d3) -> y3`.
// Any slice with `d_i == 0` is never dereferenced.
// Dispatch: `(ceil((d0+d1+d2+d3) / 32), ceil(rows / 32), 1)` threadgroups of 128 threads.
kernel void gemm_bf12_f32_split4(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device float* y1 [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    constant Bf12GemmSplit4Params& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint end0 = p.d0;
    uint end1 = end0 + p.d1;
    uint end2 = end1 + p.d2;
    uint total_out = end2 + p.d3;

    uint m_base = tg_id.y * BF12_GEMM_BM;
    uint n_base = tg_id.x * BF12_GEMM_BN;
    if (m_base >= p.rows || n_base >= total_out) {
        return;
    }

    threadgroup Bf12GemmATile tile_a;
    threadgroup Bf12GemmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += BF12_GEMM_BK) {
        bf12_gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        bf12_gemm_load_bs_tile_bn32(
            tile_b.bs, bf8, m4, exp_base, n_base, k_base, total_out, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bf12_gemm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + BF12_GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m_base + BF12_GEMM_BM <= p.rows) {
        if (p.d0 > 0u && n_base + BF12_GEMM_BN <= end0) {
            bf12_gemm_store_direct_bn32(
                y0, size_t(p.d0), m_base, n_base, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (p.d1 > 0u && n_base >= end0 && n_base + BF12_GEMM_BN <= end1) {
            bf12_gemm_store_direct_bn32(
                y1, size_t(p.d1), m_base, n_base - end0, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (p.d2 > 0u && n_base >= end1 && n_base + BF12_GEMM_BN <= end2) {
            bf12_gemm_store_direct_bn32(
                y2, size_t(p.d2), m_base, n_base - end1, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (p.d3 > 0u && n_base >= end2 && n_base + BF12_GEMM_BN <= total_out) {
            bf12_gemm_store_direct_bn32(
                y3, size_t(p.d3), m_base, n_base - end2, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    bf12_gemm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 31u;
    uint gn = n_base + ln;
    if (gn < total_out) {
        device float* dst_buf;
        size_t dst_stride;
        size_t dst_col;
        if (gn < end0) {
            dst_buf = y0;
            dst_stride = size_t(p.d0);
            dst_col = size_t(gn);
        } else if (gn < end1) {
            dst_buf = y1;
            dst_stride = size_t(p.d1);
            dst_col = size_t(gn - end0);
        } else if (gn < end2) {
            dst_buf = y2;
            dst_stride = size_t(p.d2);
            dst_col = size_t(gn - end1);
        } else {
            dst_buf = y3;
            dst_stride = size_t(p.d3);
            dst_col = size_t(gn - end2);
        }
        uint lm_start = tid >> 5u;
        for (uint lm = lm_start; lm < BF12_GEMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                dst_buf[size_t(gm) * dst_stride + dst_col] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// Fused prefill Gate+Up+SwiGLU GEMM on row-interleaved BF12 `W [2 * inter_dim, in_dim]`:
//   out[r, o] = silu(dot(W[2*o, :], X[r, :])) * dot(W[2*o + 1, :], X[r, :])
// Uses BM=32, BN_W=32 (= 16 SwiGLU output cols), BK=64, 4 scalar accumulators (`c00..c11`),
// 13.0 KiB SRAM, 0 stack `alloca`s, and zero intermediate `gate_up` DRAM traffic!
// Dispatch: `(ceil(inter_dim / 16), ceil(rows / 32), 1)` threadgroups of 128 threads.
kernel void gemm_bf12_f32_swiglu_interleaved(
    device const uchar* bf8 [[buffer(0)]],
    device const uchar* m4 [[buffer(1)]],
    device const uchar* exp_base [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Bf12GemmSwigluParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * BF12_GEMM_BM;
    uint o_base = tg_id.x * 16u;
    if (m_base >= p.rows || o_base >= p.inter_dim) {
        return;
    }

    uint n_base = o_base * 2u;
    uint total_w_rows = p.inter_dim * 2u;

    threadgroup Bf12GemmATile tile_a;
    threadgroup Bf12GemmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += BF12_GEMM_BK) {
        bf12_gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        bf12_gemm_load_bs_tile_bn32(
            tile_b.bs,
            bf8,
            m4,
            exp_base,
            n_base,
            k_base,
            total_w_rows,
            p.in_dim,
            p.align_flags,
            tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bf12_gemm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + BF12_GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    bf12_gemm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = 8 row-groups x 16 contiguous SwiGLU output columns (64B coalesced stores).
    uint lc = tid & 15u;
    uint go = o_base + lc;
    if (go < p.inter_dim) {
        size_t inter_sz = size_t(p.inter_dim);
        uint lm_start = tid >> 4u;
        #pragma unroll
        for (uint lm = lm_start; lm < BF12_GEMM_BM; lm += 8u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                float2 gu = *reinterpret_cast<threadgroup const float2*>(
                    &tile_b.out_tile[lm][lc * 2u]
                );
                out[size_t(gm) * inter_sz + size_t(go)] = bf12_silu_f32(gu.x) * gu.y;
            }
        }
    }
}
