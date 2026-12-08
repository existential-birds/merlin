#include <metal_stdlib>
using namespace metal;

// MLX 0.32.4 quantized compute kernels:
//   - Affine 4/6/8-bit (g in {32, 64, 128}, scale_dtype in {Bf16, F16, F32})
//   - MXFP8 (8-bit FP8 E4M3FN, g = 32, E8M0 u8 scales)
//   - NVFP4 (4-bit FP4 E2M1, g = 16, FP8 E4M3FN u8 scales)
//
// Compiled with `-O3 -std=metal3.2 -fno-fast-math` for IEEE NaN/Inf/subnormal fidelity.

constant int QFMT_AFFINE4 = 0;
constant int QFMT_AFFINE6 = 1;
constant int QFMT_AFFINE8 = 2;
constant int QFMT_MXFP8 = 3;
constant int QFMT_NVFP4 = 4;

constant uint Q_LM_HEAD_PAIRS_PER_SIMD = 16u;
constant uint Q_LM_HEAD_ROWS_PER_TG = 128u;

constant uint Q_FLASH_GUMBEL_PAIRS_PER_SIMD = 4u;
constant uint Q_FLASH_GUMBEL_ROWS_PER_TG = 32u;

constant uint QMM_BM = 32u;
constant uint QMM_BN32 = 32u;
constant uint QMM_BN64 = 64u;
constant uint QMM_BK = 64u;
constant uint QMM_AS_STRIDE = 68u;
constant uint QMM_BS_STRIDE = 72u;
constant uint QMM_OUT_STRIDE32 = 36u;
constant uint QMM_OUT_STRIDE64 = 68u;

// ============================================================================
// Parameter & Reduction Structs (ABI-matched with mlp_head.metal and quant.rs)
// ============================================================================

struct QuantGemvParams {
    uint rows;
    uint cols;
    uint group_shift;
    uint scale_dtype; // 0 = Bf16, 1 = F16, 2 = F32, 3 = U8
    uint align_flags; // bit 0: x_vec4, bit 1: w_fast, bit 2: sb_aligned
    uint _pad;
};

struct QuantLmHeadParams {
    uint vocab_size;
    uint hidden_size;
    uint group_shift;
    uint scale_dtype;
    uint align_flags;
    float softcap; // <= 0.0f disables final logit softcapping
};

struct QuantFlashGumbelParams {
    uint vocab_size;
    uint hidden_size;
    uint group_shift;
    uint scale_dtype;
    uint align_flags;
    float temperature;
    uint seed_lo;
    uint seed_hi;
    uint step_lo;
    uint step_hi;
    float softcap; // <= 0.0f disables final logit softcapping
    uint _pad;
};

struct QuantEmbedGatherParams {
    uint vocab_size;
    uint hidden_size;
    uint seq_len;
    uint group_shift;
    uint scale_dtype;
    uint align_flags; // bit 0: out_vec4, bit 1: w_fast, bit 2: sb_aligned
};

struct QuantGemmParams {
    uint rows;
    uint out_dim;
    uint in_dim;
    uint group_shift;
    uint scale_dtype;
    uint align_flags; // bit 0: x_vec4, bit 1: w_fast, bit 2: sb_aligned
};

struct QuantGemmSplit4Params {
    uint rows;
    uint in_dim;
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint group_shift;
    uint scale_dtype;
    uint align_flags;
    uint _pad;
};

struct QuantLmHeadBlockStat {
    float max_val;
    float sum_exp;
    uint argmax_idx;
    uint _pad;
};

struct QuantFlashGumbelBlockStat {
    float max_score;
    uint argmax_idx;
};

// ============================================================================
// Common Math, Alignment-Safe Loads, and Bit-Exact Codecs
// ============================================================================

static inline __attribute__((always_inline)) float q_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

static inline __attribute__((always_inline)) float q_silu_f32(float g) {
    if (g >= 0.0f) {
        return g / (1.0f + exp(-g));
    } else {
        float e = exp(g);
        return g * (e / (1.0f + e));
    }
}

static inline __attribute__((always_inline)) uint q_load_u32_unaligned(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline __attribute__((always_inline)) uint2 q_load_u32x2_unaligned(device const uchar* p) {
    return uint2(q_load_u32_unaligned(p), q_load_u32_unaligned(p + 4ul));
}

static inline __attribute__((always_inline)) uint4 q_load_u32x4_unaligned(device const uchar* p) {
    return uint4(
        q_load_u32_unaligned(p),
        q_load_u32_unaligned(p + 4ul),
        q_load_u32_unaligned(p + 8ul),
        q_load_u32_unaligned(p + 12ul)
    );
}

template <bool FAST>
static inline __attribute__((always_inline)) float4 q_load_f4(
    device const float* x,
    uint vec4_idx
) {
    if (FAST) {
        return reinterpret_cast<device const float4*>(x)[vec4_idx];
    }
    uint c = vec4_idx * 4u;
    return float4(x[c], x[c + 1u], x[c + 2u], x[c + 3u]);
}

template <bool FAST>
static inline __attribute__((always_inline)) uint4 q_load_w_u4(
    device const uchar* row,
    uint idx
) {
    if (FAST) {
        return reinterpret_cast<device const uint4*>(row)[idx];
    }
    return q_load_u32x4_unaligned(row + size_t(idx) * 16ul);
}

template <bool FAST>
static inline __attribute__((always_inline)) uint2 q_load_w_u2(
    device const uchar* row,
    uint idx
) {
    if (FAST) {
        return reinterpret_cast<device const uint2*>(row)[idx];
    }
    return q_load_u32x2_unaligned(row + size_t(idx) * 8ul);
}

template <bool FAST>
static inline __attribute__((always_inline)) uint q_load_w_u1(
    device const uchar* row,
    uint idx
) {
    if (FAST) {
        return reinterpret_cast<device const uint*>(row)[idx];
    }
    return q_load_u32_unaligned(row + size_t(idx) * 4ul);
}

// Bit-exact FP8 E4M3FN scalar decode matching merlin_ops::decode_fp8_e4m3fn.
static inline __attribute__((always_inline)) float decode_fp8_e4m3fn_scalar(uchar v) {
    ushort mag = ushort(v & 0x7Fu);
    ushort u = (mag << 7u) | (((mag + 1u) >> 7u) << 14u) | (ushort(v & 0x80u) << 8u);
    return float(as_type<half>(u) * 256.0h);
}

// FP8 E4M3FN scalar decode without the 256x factor (for folding into NVFP4 2^22 factor).
static inline __attribute__((always_inline)) float decode_fp8_e4m3fn_unscaled(uchar v) {
    ushort mag = ushort(v & 0x7Fu);
    ushort u = (mag << 7u) | (((mag + 1u) >> 7u) << 14u) | (ushort(v & 0x80u) << 8u);
    return float(as_type<half>(u));
}

// Bit-exact 4-lane FP8 E4M3FN decode from packed 32-bit word.
static inline __attribute__((always_inline)) float4 decode_fp8_e4m3fn_x4(uint w) {
    ushort4 v = ushort4(as_type<uchar4>(w));
    ushort4 mag = v & ushort4(0x7Fu);
    ushort4 u = (mag << 7u) | (((mag + ushort4(1u)) >> 7u) << 14u) | ((v & ushort4(0x80u)) << 8u);
    return float4(as_type<half4>(u) * half4(256.0h));
}

// Bit-exact E8M0 scale decode: 0 -> 2^-127 (note: Metal FP32 DAZ/FTZ flushes subnormal 2^-127
// to 0.0 on multiply/FMA, matching MLX GPU), 255 -> +inf, else 2^(s - 127).
static inline __attribute__((always_inline)) float decode_e8m0(uchar s) {
    uint bits = (s == 0u) ? 0x00400000u : (uint(s) << 23u);
    return as_type<float>(bits);
}

// Bit-exact 4-lane FP4 E2M1 decode from low 16 bits of `nibs4`.
static inline __attribute__((always_inline)) float4 decode_fp4_e2m1_x4(uint nibs4) {
    ushort4 u = ushort4(
        ushort(((nibs4 & 0x0007u) << 9u) | ((nibs4 & 0x0008u) << 12u)),
        ushort(((nibs4 & 0x0070u) << 5u) | ((nibs4 & 0x0080u) << 8u)),
        ushort(((nibs4 & 0x0700u) << 1u) | ((nibs4 & 0x0800u) << 4u)),
        ushort(((nibs4 & 0x7000u) >> 3u) | (nibs4 & 0x8000u))
    );
    return float4(as_type<half4>(u) * half4(16384.0h));
}

// Unscaled 4-lane FP4 E2M1 decode (values scaled by 2^-14; exact in FP32).
static inline __attribute__((always_inline)) float4 decode_fp4_e2m1_x4_unscaled(uint nibs4) {
    ushort4 u = ushort4(
        ushort(((nibs4 & 0x0007u) << 9u) | ((nibs4 & 0x0008u) << 12u)),
        ushort(((nibs4 & 0x0070u) << 5u) | ((nibs4 & 0x0080u) << 8u)),
        ushort(((nibs4 & 0x0700u) << 1u) | ((nibs4 & 0x0800u) << 4u)),
        ushort(((nibs4 & 0x7000u) >> 3u) | (nibs4 & 0x8000u))
    );
    return float4(as_type<half4>(u));
}

// Load affine scale or bias scalar at logical element index `elem_idx` with compile-time dtype.
template <bool ALIGNED, uint SDTYPE>
static inline __attribute__((always_inline)) float load_affine_sb_t(
    device const uchar* base,
    size_t elem_idx
) {
    if (SDTYPE == 0u) {
        if (ALIGNED) {
            return float(reinterpret_cast<device const bfloat*>(base)[elem_idx]);
        }
        size_t bo = elem_idx * 2ul;
        ushort bits = ushort(base[bo]) | (ushort(base[bo + 1ul]) << 8u);
        return float(as_type<bfloat>(bits));
    } else if (SDTYPE == 1u) {
        if (ALIGNED) {
            return float(reinterpret_cast<device const half*>(base)[elem_idx]);
        }
        size_t bo = elem_idx * 2ul;
        ushort bits = ushort(base[bo]) | (ushort(base[bo + 1ul]) << 8u);
        return float(as_type<half>(bits));
    } else {
        if (ALIGNED) {
            return reinterpret_cast<device const float*>(base)[elem_idx];
        }
        return as_type<float>(q_load_u32_unaligned(base + elem_idx * 4ul));
    }
}

// Runtime-dtype wrapper for non-loop paths (embed_gather, qmm tile loader).
template <bool ALIGNED>
static inline __attribute__((always_inline)) float load_affine_sb(
    device const uchar* base,
    size_t elem_idx,
    uint scale_dtype
) {
    if (scale_dtype == 0u) {
        return load_affine_sb_t<ALIGNED, 0u>(base, elem_idx);
    } else if (scale_dtype == 1u) {
        return load_affine_sb_t<ALIGNED, 1u>(base, elem_idx);
    } else {
        return load_affine_sb_t<ALIGNED, 2u>(base, elem_idx);
    }
}

template <int FMT>
static inline __attribute__((always_inline)) size_t quant_w_row_bytes(uint cols) {
    if (FMT == QFMT_AFFINE4 || FMT == QFMT_NVFP4) {
        return size_t(cols) >> 1ul;
    } else if (FMT == QFMT_AFFINE6) {
        return (size_t(cols) * 3ul) >> 2ul;
    } else {
        return size_t(cols);
    }
}

static inline __attribute__((always_inline)) void q6_x16_dot(
    uint u0,
    uint u1,
    uint u2,
    float4 xf0,
    float4 xf1,
    float4 xf2,
    float4 xf3,
    thread float4& dq
) {
    dq = fma(
        float4(
            float(u0 & 0x3Fu),
            float((u0 >> 6u) & 0x3Fu),
            float((u0 >> 12u) & 0x3Fu),
            float((u0 >> 18u) & 0x3Fu)
        ),
        xf0,
        dq
    );
    dq = fma(
        float4(
            float((u0 >> 24u) & 0x3Fu),
            float(((u0 >> 30u) | (u1 << 2u)) & 0x3Fu),
            float((u1 >> 4u) & 0x3Fu),
            float((u1 >> 10u) & 0x3Fu)
        ),
        xf1,
        dq
    );
    dq = fma(
        float4(
            float((u1 >> 16u) & 0x3Fu),
            float((u1 >> 22u) & 0x3Fu),
            float(((u1 >> 28u) | (u2 << 4u)) & 0x3Fu),
            float((u2 >> 2u) & 0x3Fu)
        ),
        xf2,
        dq
    );
    dq = fma(
        float4(
            float((u2 >> 8u) & 0x3Fu),
            float((u2 >> 14u) & 0x3Fu),
            float((u2 >> 20u) & 0x3Fu),
            float(u2 >> 26u)
        ),
        xf3,
        dq
    );
}

// ============================================================================
// Simdgroup-Cooperative 2-Row and 1-Row Dot Products (All 5 Formats)
// ============================================================================

template <int FMT, bool FAST, uint SDTYPE>
static inline __attribute__((always_inline)) void qdot_2row_typed(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint simd_lane,
    thread float& out0,
    thread float& out1
) {
    size_t w_stride = quant_w_row_bytes<FMT>(cols);
    device const uchar* w0_ptr = w + size_t(row0) * w_stride;
    device const uchar* w1_ptr = w0_ptr + w_stride;

    size_t num_groups = size_t(cols >> group_shift);
    size_t s0_base = size_t(row0) * num_groups;
    size_t s1_base = s0_base + num_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (FMT == QFMT_AFFINE4) {
        constexpr float4 NIB_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        // 16 elements/iter (uint2 = 8B) -> exact 32-lane alignment on 2560 & 4096, low regs.
        uint chunks16 = cols >> 4u;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            uint g = (i << 4u) >> group_shift;
            uint2 p0 = q_load_w_u2<FAST>(w0_ptr, i);
            uint2 p1 = q_load_w_u2<FAST>(w1_ptr, i);
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            float s1 = load_affine_sb_t<FAST, SDTYPE>(scales, s1_base + size_t(g));
            float b1 = load_affine_sb_t<FAST, SDTYPE>(biases, s1_base + size_t(g));

            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
            float sx = q_hsum4((xf0 + xf1) + (xf2 + xf3));

            float4 xs0 = xf0 * NIB_SCALE;
            float4 xs1 = xf1 * NIB_SCALE;
            float4 xs2 = xf2 * NIB_SCALE;
            float4 xs3 = xf3 * NIB_SCALE;

            ushort a0 = ushort(p0.x);
            ushort a1 = ushort(p0.x >> 16u);
            ushort a2 = ushort(p0.y);
            ushort a3 = ushort(p0.y >> 16u);
            float4 dq0 = float4(a0 & 0x000Fu, a0 & 0x00F0u, a0 & 0x0F00u, a0 & 0xF000u) * xs0;
            dq0 = fma(float4(a1 & 0x000Fu, a1 & 0x00F0u, a1 & 0x0F00u, a1 & 0xF000u), xs1, dq0);
            dq0 = fma(float4(a2 & 0x000Fu, a2 & 0x00F0u, a2 & 0x0F00u, a2 & 0xF000u), xs2, dq0);
            dq0 = fma(float4(a3 & 0x000Fu, a3 & 0x00F0u, a3 & 0x0F00u, a3 & 0xF000u), xs3, dq0);
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, sx, acc0));

            ushort c0 = ushort(p1.x);
            ushort c1 = ushort(p1.x >> 16u);
            ushort c2 = ushort(p1.y);
            ushort c3 = ushort(p1.y >> 16u);
            float4 dq1 = float4(c0 & 0x000Fu, c0 & 0x00F0u, c0 & 0x0F00u, c0 & 0xF000u) * xs0;
            dq1 = fma(float4(c1 & 0x000Fu, c1 & 0x00F0u, c1 & 0x0F00u, c1 & 0xF000u), xs1, dq1);
            dq1 = fma(float4(c2 & 0x000Fu, c2 & 0x00F0u, c2 & 0x0F00u, c2 & 0xF000u), xs2, dq1);
            dq1 = fma(float4(c3 & 0x000Fu, c3 & 0x00F0u, c3 & 0x0F00u, c3 & 0xF000u), xs3, dq1);
            acc1 = fma(s1, q_hsum4(dq1), fma(b1, sx, acc1));
        }
    } else if (FMT == QFMT_AFFINE6) {
        uint chunks32 = cols >> 5u;
        for (uint i = simd_lane; i < chunks32; i += 32u) {
            uint g = (i << 5u) >> group_shift;
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            float s1 = load_affine_sb_t<FAST, SDTYPE>(scales, s1_base + size_t(g));
            float b1 = load_affine_sb_t<FAST, SDTYPE>(biases, s1_base + size_t(g));

            uint w_base = i * 3u;
            uint2 a0 = q_load_w_u2<FAST>(w0_ptr, w_base);
            uint2 a1 = q_load_w_u2<FAST>(w0_ptr, w_base + 1u);
            uint2 a2 = q_load_w_u2<FAST>(w0_ptr, w_base + 2u);
            uint2 c0 = q_load_w_u2<FAST>(w1_ptr, w_base);
            uint2 c1 = q_load_w_u2<FAST>(w1_ptr, w_base + 1u);
            uint2 c2 = q_load_w_u2<FAST>(w1_ptr, w_base + 2u);

            uint xb = i * 8u;
            float4 sum_x4 = float4(0.0f);
            float4 dq0 = float4(0.0f);
            float4 dq1 = float4(0.0f);

            {
                float4 xf0 = q_load_f4<FAST>(x, xb);
                float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
                float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
                float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
                sum_x4 += (xf0 + xf1) + (xf2 + xf3);
                q6_x16_dot(a0.x, a0.y, a1.x, xf0, xf1, xf2, xf3, dq0);
                q6_x16_dot(c0.x, c0.y, c1.x, xf0, xf1, xf2, xf3, dq1);
            }
            {
                float4 xf0 = q_load_f4<FAST>(x, xb + 4u);
                float4 xf1 = q_load_f4<FAST>(x, xb + 5u);
                float4 xf2 = q_load_f4<FAST>(x, xb + 6u);
                float4 xf3 = q_load_f4<FAST>(x, xb + 7u);
                sum_x4 += (xf0 + xf1) + (xf2 + xf3);
                q6_x16_dot(a1.y, a2.x, a2.y, xf0, xf1, xf2, xf3, dq0);
                q6_x16_dot(c1.y, c2.x, c2.y, xf0, xf1, xf2, xf3, dq1);
            }

            float sx = q_hsum4(sum_x4);
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, sx, acc0));
            acc1 = fma(s1, q_hsum4(dq1), fma(b1, sx, acc1));
        }
    } else if (FMT == QFMT_AFFINE8) {
        uint chunks16 = cols >> 4u;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            uint g = (i << 4u) >> group_shift;
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            float s1 = load_affine_sb_t<FAST, SDTYPE>(scales, s1_base + size_t(g));
            float b1 = load_affine_sb_t<FAST, SDTYPE>(biases, s1_base + size_t(g));

            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
            float sx = q_hsum4((xf0 + xf1) + (xf2 + xf3));

            uint4 a = q_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = float4(as_type<uchar4>(a.x)) * xf0;
            dq0 = fma(float4(as_type<uchar4>(a.y)), xf1, dq0);
            dq0 = fma(float4(as_type<uchar4>(a.z)), xf2, dq0);
            dq0 = fma(float4(as_type<uchar4>(a.w)), xf3, dq0);
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, sx, acc0));

            uint4 c = q_load_w_u4<FAST>(w1_ptr, i);
            float4 dq1 = float4(as_type<uchar4>(c.x)) * xf0;
            dq1 = fma(float4(as_type<uchar4>(c.y)), xf1, dq1);
            dq1 = fma(float4(as_type<uchar4>(c.z)), xf2, dq1);
            dq1 = fma(float4(as_type<uchar4>(c.w)), xf3, dq1);
            acc1 = fma(s1, q_hsum4(dq1), fma(b1, sx, acc1));
        }
    } else if (FMT == QFMT_MXFP8) {
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        device const uchar* s1_row = scales + s1_base;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            uint g = i >> 1u;
            float s0 = decode_e8m0(s0_row[g]);
            float s1 = decode_e8m0(s1_row[g]);

            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);

            uint4 a = q_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = decode_fp8_e4m3fn_x4(a.x) * xf0;
            dq0 = fma(decode_fp8_e4m3fn_x4(a.y), xf1, dq0);
            dq0 = fma(decode_fp8_e4m3fn_x4(a.z), xf2, dq0);
            dq0 = fma(decode_fp8_e4m3fn_x4(a.w), xf3, dq0);
            acc0 = fma(s0, q_hsum4(dq0), acc0);

            uint4 c = q_load_w_u4<FAST>(w1_ptr, i);
            float4 dq1 = decode_fp8_e4m3fn_x4(c.x) * xf0;
            dq1 = fma(decode_fp8_e4m3fn_x4(c.y), xf1, dq1);
            dq1 = fma(decode_fp8_e4m3fn_x4(c.z), xf2, dq1);
            dq1 = fma(decode_fp8_e4m3fn_x4(c.w), xf3, dq1);
            acc1 = fma(s1, q_hsum4(dq1), acc1);
        }
    } else { // QFMT_NVFP4 (g = 16, 16 elems = uint2)
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        device const uchar* s1_row = scales + s1_base;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            float s0 = decode_fp8_e4m3fn_unscaled(s0_row[i]) * 4194304.0f;
            float s1 = decode_fp8_e4m3fn_unscaled(s1_row[i]) * 4194304.0f;

            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);

            uint2 a = q_load_w_u2<FAST>(w0_ptr, i);
            float4 dq0 = decode_fp4_e2m1_x4_unscaled(a.x) * xf0;
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.x >> 16u), xf1, dq0);
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.y), xf2, dq0);
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.y >> 16u), xf3, dq0);
            acc0 = fma(s0, q_hsum4(dq0), acc0);

            uint2 c = q_load_w_u2<FAST>(w1_ptr, i);
            float4 dq1 = decode_fp4_e2m1_x4_unscaled(c.x) * xf0;
            dq1 = fma(decode_fp4_e2m1_x4_unscaled(c.x >> 16u), xf1, dq1);
            dq1 = fma(decode_fp4_e2m1_x4_unscaled(c.y), xf2, dq1);
            dq1 = fma(decode_fp4_e2m1_x4_unscaled(c.y >> 16u), xf3, dq1);
            acc1 = fma(s1, q_hsum4(dq1), acc1);
        }
    }

    out0 = simd_sum(acc0);
    out1 = simd_sum(acc1);
}

template <int FMT, bool FAST>
static inline __attribute__((always_inline)) void qdot_2row(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint scale_dtype,
    uint simd_lane,
    thread float& out0,
    thread float& out1
) {
    if (FMT == QFMT_MXFP8 || FMT == QFMT_NVFP4) {
        qdot_2row_typed<FMT, FAST, 3u>(
            w, scales, biases, x, row0, cols, group_shift, simd_lane, out0, out1
        );
    } else if (scale_dtype == 0u) {
        qdot_2row_typed<FMT, FAST, 0u>(
            w, scales, biases, x, row0, cols, group_shift, simd_lane, out0, out1
        );
    } else if (scale_dtype == 1u) {
        qdot_2row_typed<FMT, FAST, 1u>(
            w, scales, biases, x, row0, cols, group_shift, simd_lane, out0, out1
        );
    } else {
        qdot_2row_typed<FMT, FAST, 2u>(
            w, scales, biases, x, row0, cols, group_shift, simd_lane, out0, out1
        );
    }
}

template <int FMT, bool FAST, uint SDTYPE>
static inline __attribute__((always_inline)) float qdot_1row_typed(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint simd_lane
) {
    size_t w_stride = quant_w_row_bytes<FMT>(cols);
    device const uchar* w0_ptr = w + size_t(row0) * w_stride;
    size_t num_groups = size_t(cols >> group_shift);
    size_t s0_base = size_t(row0) * num_groups;

    float acc0 = 0.0f;

    if (FMT == QFMT_AFFINE4) {
        constexpr float4 NIB_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        uint chunks16 = cols >> 4u;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            uint g = (i << 4u) >> group_shift;
            uint2 p0 = q_load_w_u2<FAST>(w0_ptr, i);
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));

            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
            float sx = q_hsum4((xf0 + xf1) + (xf2 + xf3));

            ushort a0 = ushort(p0.x);
            ushort a1 = ushort(p0.x >> 16u);
            ushort a2 = ushort(p0.y);
            ushort a3 = ushort(p0.y >> 16u);
            float4 dq0 = float4(a0 & 0x000Fu, a0 & 0x00F0u, a0 & 0x0F00u, a0 & 0xF000u) * (xf0 * NIB_SCALE);
            dq0 = fma(float4(a1 & 0x000Fu, a1 & 0x00F0u, a1 & 0x0F00u, a1 & 0xF000u), xf1 * NIB_SCALE, dq0);
            dq0 = fma(float4(a2 & 0x000Fu, a2 & 0x00F0u, a2 & 0x0F00u, a2 & 0xF000u), xf2 * NIB_SCALE, dq0);
            dq0 = fma(float4(a3 & 0x000Fu, a3 & 0x00F0u, a3 & 0x0F00u, a3 & 0xF000u), xf3 * NIB_SCALE, dq0);
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, sx, acc0));
        }
    } else if (FMT == QFMT_AFFINE6) {
        uint chunks32 = cols >> 5u;
        for (uint i = simd_lane; i < chunks32; i += 32u) {
            uint g = (i << 5u) >> group_shift;
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            uint w_base = i * 3u;
            uint2 a0 = q_load_w_u2<FAST>(w0_ptr, w_base);
            uint2 a1 = q_load_w_u2<FAST>(w0_ptr, w_base + 1u);
            uint2 a2 = q_load_w_u2<FAST>(w0_ptr, w_base + 2u);

            uint xb = i * 8u;
            float4 sum_x4 = float4(0.0f);
            float4 dq0 = float4(0.0f);
            {
                float4 xf0 = q_load_f4<FAST>(x, xb);
                float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
                float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
                float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
                sum_x4 += (xf0 + xf1) + (xf2 + xf3);
                q6_x16_dot(a0.x, a0.y, a1.x, xf0, xf1, xf2, xf3, dq0);
            }
            {
                float4 xf0 = q_load_f4<FAST>(x, xb + 4u);
                float4 xf1 = q_load_f4<FAST>(x, xb + 5u);
                float4 xf2 = q_load_f4<FAST>(x, xb + 6u);
                float4 xf3 = q_load_f4<FAST>(x, xb + 7u);
                sum_x4 += (xf0 + xf1) + (xf2 + xf3);
                q6_x16_dot(a1.y, a2.x, a2.y, xf0, xf1, xf2, xf3, dq0);
            }
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, q_hsum4(sum_x4), acc0));
        }
    } else if (FMT == QFMT_AFFINE8) {
        uint chunks16 = cols >> 4u;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            uint g = (i << 4u) >> group_shift;
            float s0 = load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            uint xb = i * 4u;
            float4 xf0 = q_load_f4<FAST>(x, xb);
            float4 xf1 = q_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = q_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = q_load_f4<FAST>(x, xb + 3u);
            float sx = q_hsum4((xf0 + xf1) + (xf2 + xf3));
            uint4 a = q_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = float4(as_type<uchar4>(a.x)) * xf0;
            dq0 = fma(float4(as_type<uchar4>(a.y)), xf1, dq0);
            dq0 = fma(float4(as_type<uchar4>(a.z)), xf2, dq0);
            dq0 = fma(float4(as_type<uchar4>(a.w)), xf3, dq0);
            acc0 = fma(s0, q_hsum4(dq0), fma(b0, sx, acc0));
        }
    } else if (FMT == QFMT_MXFP8) {
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            float s0 = decode_e8m0(s0_row[i >> 1u]);
            uint xb = i * 4u;
            uint4 a = q_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = decode_fp8_e4m3fn_x4(a.x) * q_load_f4<FAST>(x, xb);
            dq0 = fma(decode_fp8_e4m3fn_x4(a.y), q_load_f4<FAST>(x, xb + 1u), dq0);
            dq0 = fma(decode_fp8_e4m3fn_x4(a.z), q_load_f4<FAST>(x, xb + 2u), dq0);
            dq0 = fma(decode_fp8_e4m3fn_x4(a.w), q_load_f4<FAST>(x, xb + 3u), dq0);
            acc0 = fma(s0, q_hsum4(dq0), acc0);
        }
    } else { // QFMT_NVFP4
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        for (uint i = simd_lane; i < chunks16; i += 32u) {
            float s0 = decode_fp8_e4m3fn_unscaled(s0_row[i]) * 4194304.0f;
            uint xb = i * 4u;
            uint2 a = q_load_w_u2<FAST>(w0_ptr, i);
            float4 dq0 = decode_fp4_e2m1_x4_unscaled(a.x) * q_load_f4<FAST>(x, xb);
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.x >> 16u), q_load_f4<FAST>(x, xb + 1u), dq0);
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.y), q_load_f4<FAST>(x, xb + 2u), dq0);
            dq0 = fma(decode_fp4_e2m1_x4_unscaled(a.y >> 16u), q_load_f4<FAST>(x, xb + 3u), dq0);
            acc0 = fma(s0, q_hsum4(dq0), acc0);
        }
    }

    return simd_sum(acc0);
}

template <int FMT, bool FAST>
static inline __attribute__((always_inline)) float qdot_1row(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint scale_dtype,
    uint simd_lane
) {
    if (FMT == QFMT_MXFP8 || FMT == QFMT_NVFP4) {
        return qdot_1row_typed<FMT, FAST, 3u>(w, scales, biases, x, row0, cols, group_shift, simd_lane);
    } else if (scale_dtype == 0u) {
        return qdot_1row_typed<FMT, FAST, 0u>(w, scales, biases, x, row0, cols, group_shift, simd_lane);
    } else if (scale_dtype == 1u) {
        return qdot_1row_typed<FMT, FAST, 1u>(w, scales, biases, x, row0, cols, group_shift, simd_lane);
    } else {
        return qdot_1row_typed<FMT, FAST, 2u>(w, scales, biases, x, row0, cols, group_shift, simd_lane);
    }
}

// ============================================================================
// 16-Element Dequantizer (Used by embed_gather_quant and qmm* tile loaders)
// ============================================================================

template <int FMT, bool W_FAST, bool SB_ALIGNED>
static inline __attribute__((always_inline)) void dequant_x16(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    uint row,
    uint chunk16,
    uint cols,
    uint group_shift,
    uint scale_dtype,
    thread float4& d0,
    thread float4& d1,
    thread float4& d2,
    thread float4& d3
) {
    size_t w_stride = quant_w_row_bytes<FMT>(cols);
    device const uchar* w_row = w + size_t(row) * w_stride;
    size_t num_groups = size_t(cols >> group_shift);
    size_t s_base = size_t(row) * num_groups;
    uint g = (chunk16 << 4u) >> group_shift;

    if (FMT == QFMT_AFFINE4) {
        float s = load_affine_sb<SB_ALIGNED>(scales, s_base + size_t(g), scale_dtype);
        float b = load_affine_sb<SB_ALIGNED>(biases, s_base + size_t(g), scale_dtype);
        uint2 p = q_load_w_u2<W_FAST>(w_row, chunk16);
        d0 = fma(float4(float(p.x & 0xFu), float((p.x >> 4u) & 0xFu), float((p.x >> 8u) & 0xFu), float((p.x >> 12u) & 0xFu)), s, b);
        d1 = fma(float4(float((p.x >> 16u) & 0xFu), float((p.x >> 20u) & 0xFu), float((p.x >> 24u) & 0xFu), float(p.x >> 28u)), s, b);
        d2 = fma(float4(float(p.y & 0xFu), float((p.y >> 4u) & 0xFu), float((p.y >> 8u) & 0xFu), float((p.y >> 12u) & 0xFu)), s, b);
        d3 = fma(float4(float((p.y >> 16u) & 0xFu), float((p.y >> 20u) & 0xFu), float((p.y >> 24u) & 0xFu), float(p.y >> 28u)), s, b);
    } else if (FMT == QFMT_AFFINE6) {
        float s = load_affine_sb<SB_ALIGNED>(scales, s_base + size_t(g), scale_dtype);
        float b = load_affine_sb<SB_ALIGNED>(biases, s_base + size_t(g), scale_dtype);
        uint w_idx = chunk16 * 3u;
        uint u0 = q_load_w_u1<W_FAST>(w_row, w_idx);
        uint u1 = q_load_w_u1<W_FAST>(w_row, w_idx + 1u);
        uint u2 = q_load_w_u1<W_FAST>(w_row, w_idx + 2u);
        d0 = fma(float4(float(u0 & 0x3Fu), float((u0 >> 6u) & 0x3Fu), float((u0 >> 12u) & 0x3Fu), float((u0 >> 18u) & 0x3Fu)), s, b);
        d1 = fma(float4(float((u0 >> 24u) & 0x3Fu), float(((u0 >> 30u) | (u1 << 2u)) & 0x3Fu), float((u1 >> 4u) & 0x3Fu), float((u1 >> 10u) & 0x3Fu)), s, b);
        d2 = fma(float4(float((u1 >> 16u) & 0x3Fu), float((u1 >> 22u) & 0x3Fu), float(((u1 >> 28u) | (u2 << 4u)) & 0x3Fu), float((u2 >> 2u) & 0x3Fu)), s, b);
        d3 = fma(float4(float((u2 >> 8u) & 0x3Fu), float((u2 >> 14u) & 0x3Fu), float((u2 >> 20u) & 0x3Fu), float(u2 >> 26u)), s, b);
    } else if (FMT == QFMT_AFFINE8) {
        float s = load_affine_sb<SB_ALIGNED>(scales, s_base + size_t(g), scale_dtype);
        float b = load_affine_sb<SB_ALIGNED>(biases, s_base + size_t(g), scale_dtype);
        uint4 p = q_load_w_u4<W_FAST>(w_row, chunk16);
        d0 = fma(float4(as_type<uchar4>(p.x)), s, b);
        d1 = fma(float4(as_type<uchar4>(p.y)), s, b);
        d2 = fma(float4(as_type<uchar4>(p.z)), s, b);
        d3 = fma(float4(as_type<uchar4>(p.w)), s, b);
    } else if (FMT == QFMT_MXFP8) {
        float s = decode_e8m0(scales[s_base + size_t(chunk16 >> 1u)]);
        uint4 p = q_load_w_u4<W_FAST>(w_row, chunk16);
        d0 = decode_fp8_e4m3fn_x4(p.x) * s;
        d1 = decode_fp8_e4m3fn_x4(p.y) * s;
        d2 = decode_fp8_e4m3fn_x4(p.z) * s;
        d3 = decode_fp8_e4m3fn_x4(p.w) * s;
    } else { // QFMT_NVFP4
        float s = decode_fp8_e4m3fn_scalar(scales[s_base + size_t(chunk16)]);
        uint2 p = q_load_w_u2<W_FAST>(w_row, chunk16);
        d0 = decode_fp4_e2m1_x4(p.x) * s;
        d1 = decode_fp4_e2m1_x4(p.x >> 16u) * s;
        d2 = decode_fp4_e2m1_x4(p.y) * s;
        d3 = decode_fp4_e2m1_x4(p.y >> 16u) * s;
    }
}

// ============================================================================
// 1. Decode Quantized GEMV (`qmv_<fmt>`): 2 rows/simdgroup, 8 rows/TG
// ============================================================================

template <int FMT>
kernel void qmv_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant QuantGemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= p.rows) {
        return;
    }
    bool has_row1 = (row0 + 1u < p.rows);
    bool fast = ((p.align_flags & 7u) == 7u);

    if (fast) {
        if (has_row1) {
            float s0, s1;
            qdot_2row<FMT, true>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane, s0, s1
            );
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row0 + 1u] = s1;
            }
        } else {
            float s0 = qdot_1row<FMT, true>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane
            );
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
    } else {
        if (has_row1) {
            float s0, s1;
            qdot_2row<FMT, false>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane, s0, s1
            );
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row0 + 1u] = s1;
            }
        } else {
            float s0 = qdot_1row<FMT, false>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane
            );
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
    }
}

template [[host_name("qmv_affine4")]] kernel void qmv_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_affine6")]] kernel void qmv_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_affine8")]] kernel void qmv_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_mxfp8")]] kernel void qmv_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_nvfp4")]] kernel void qmv_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);

// ============================================================================
// 2. Fused Row-Interleaved SwiGLU Decode GEMV (`qmv_swiglu_<fmt>`)
// ============================================================================

template <int FMT>
kernel void qmv_swiglu_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant QuantGemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint r = tg_id * 4u + simd_id;
    if (r >= p.rows) {
        return;
    }
    uint gate_row = r * 2u;
    bool fast = ((p.align_flags & 7u) == 7u);
    float g, u;
    if (fast) {
        qdot_2row<FMT, true>(
            w, scales, biases, x, gate_row, p.cols, p.group_shift, p.scale_dtype, simd_lane, g, u
        );
    } else {
        qdot_2row<FMT, false>(
            w, scales, biases, x, gate_row, p.cols, p.group_shift, p.scale_dtype, simd_lane, g, u
        );
    }
    if (simd_lane == 0u) {
        out[r] = q_silu_f32(g) * u;
    }
}

template [[host_name("qmv_swiglu_affine4")]] kernel void qmv_swiglu_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_swiglu_affine6")]] kernel void qmv_swiglu_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_swiglu_affine8")]] kernel void qmv_swiglu_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_swiglu_mxfp8")]] kernel void qmv_swiglu_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);
template [[host_name("qmv_swiglu_nvfp4")]] kernel void qmv_swiglu_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemvParams&, uint, uint, uint);

// ============================================================================
// 3. Fused Quantized lm_head Block Stats (Stage 1 -> lm_head_reduce_stats)
// ============================================================================

static inline QuantLmHeadBlockStat q_merge_stat(QuantLmHeadBlockStat a, QuantLmHeadBlockStat b) {
    if (a.sum_exp == 0.0f || isnan(a.max_val)) {
        return b;
    }
    if (b.sum_exp == 0.0f || isnan(b.max_val)) {
        return a;
    }
    QuantLmHeadBlockStat out;
    out._pad = 0u;
    if (a.max_val > b.max_val) {
        out.max_val = a.max_val;
        out.sum_exp = a.sum_exp + b.sum_exp * precise::exp(b.max_val - a.max_val);
        out.argmax_idx = a.argmax_idx;
    } else if (b.max_val > a.max_val) {
        out.max_val = b.max_val;
        out.sum_exp = b.sum_exp + a.sum_exp * precise::exp(a.max_val - b.max_val);
        out.argmax_idx = b.argmax_idx;
    } else {
        out.max_val = a.max_val;
        out.sum_exp = a.sum_exp + b.sum_exp;
        out.argmax_idx = min(a.argmax_idx, b.argmax_idx);
    }
    return out;
}

template <int FMT>
kernel void lm_head_quant_block_stats_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device QuantLmHeadBlockStat* block_stats [[buffer(4)]],
    constant QuantLmHeadParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tg_base = tg_id * Q_LM_HEAD_ROWS_PER_TG;
    bool fast = ((p.align_flags & 7u) == 7u);
    QuantLmHeadBlockStat local_stat = { -INFINITY, 0.0f, 0xFFFFFFFFu, 0u };

    for (uint pair = 0u; pair < Q_LM_HEAD_PAIRS_PER_SIMD; ++pair) {
        uint row0 = tg_base + pair * 8u + simd_id * 2u;
        if (row0 >= p.vocab_size) {
            break;
        }
        if (row0 + 1u < p.vocab_size) {
            float v0, v1;
            if (fast) {
                qdot_2row<FMT, true>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype,
                    simd_lane, v0, v1
                );
            } else {
                qdot_2row<FMT, false>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype,
                    simd_lane, v0, v1
                );
            }
            if (simd_lane < 2u) {
                float val = (simd_lane == 0u) ? v0 : v1;
                if (p.softcap > 0.0f) {
                    val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                }
                if (!isnan(val)) {
                    local_stat = q_merge_stat(
                        local_stat,
                        QuantLmHeadBlockStat { val, 1.0f, row0 + simd_lane, 0u }
                    );
                }
            }
        } else {
            float val = fast
                ? qdot_1row<FMT, true>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype, simd_lane
                )
                : qdot_1row<FMT, false>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype, simd_lane
                );
            if (simd_lane == 0u) {
                if (p.softcap > 0.0f) {
                    val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                }
                if (!isnan(val)) {
                    local_stat = q_merge_stat(
                        local_stat,
                        QuantLmHeadBlockStat { val, 1.0f, row0, 0u }
                    );
                }
            }
        }
    }

    // Merge lane 1 into lane 0 uniformly across all lanes.
    {
        QuantLmHeadBlockStat other;
        other.max_val = simd_shuffle_down(local_stat.max_val, 1u);
        other.sum_exp = simd_shuffle_down(local_stat.sum_exp, 1u);
        other.argmax_idx = simd_shuffle_down(local_stat.argmax_idx, 1u);
        other._pad = 0u;
        if (simd_lane == 0u) {
            local_stat = q_merge_stat(local_stat, other);
        }
    }

    threadgroup QuantLmHeadBlockStat sg_stats[4];
    if (simd_lane == 0u) {
        sg_stats[simd_id] = local_stat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        QuantLmHeadBlockStat merged = sg_stats[0];
        merged = q_merge_stat(merged, sg_stats[1]);
        merged = q_merge_stat(merged, sg_stats[2]);
        merged = q_merge_stat(merged, sg_stats[3]);
        block_stats[tg_id] = merged;
    }
}

template [[host_name("lm_head_quant_block_stats_affine4")]] kernel void lm_head_quant_block_stats_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantLmHeadBlockStat*, constant QuantLmHeadParams&, uint, uint, uint);
template [[host_name("lm_head_quant_block_stats_affine6")]] kernel void lm_head_quant_block_stats_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantLmHeadBlockStat*, constant QuantLmHeadParams&, uint, uint, uint);
template [[host_name("lm_head_quant_block_stats_affine8")]] kernel void lm_head_quant_block_stats_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantLmHeadBlockStat*, constant QuantLmHeadParams&, uint, uint, uint);
template [[host_name("lm_head_quant_block_stats_mxfp8")]] kernel void lm_head_quant_block_stats_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantLmHeadBlockStat*, constant QuantLmHeadParams&, uint, uint, uint);
template [[host_name("lm_head_quant_block_stats_nvfp4")]] kernel void lm_head_quant_block_stats_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantLmHeadBlockStat*, constant QuantLmHeadParams&, uint, uint, uint);

// ============================================================================
// 4. Zero-Logit-Buffer FlashSampling (Stage 1 -> lm_head_flash_gumbel_reduce)
// ============================================================================

static inline uint4 q_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;

    for (uint r = 0u; r < 10u; ++r) {
        uint hi0 = mulhi(ctr.x, M0);
        uint lo0 = ctr.x * M0;
        uint hi1 = mulhi(ctr.z, M1);
        uint lo1 = ctr.z * M1;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

static inline float q_philox_gumbel_f32(
    uint seed_lo,
    uint seed_hi,
    uint step_lo,
    uint step_hi,
    uint row_idx
) {
    uint4 bits = q_philox4x32_10(
        uint4(step_lo, step_hi, row_idx, 0u),
        uint2(seed_lo, seed_hi)
    );
    float v = (float(bits.x) + 0.5f) * 2.3283064365386963e-10f;
    v = min(v, as_type<float>(0x3F7FFFFFu));
    float exp1 = (v < 0.01f)
        ? (v * (1.0f + v * (0.5f + v * (0.33333334f + v * 0.25f))))
        : (-precise::log(1.0f - v));
    return -precise::log(exp1);
}

static inline bool q_gumbel_better(float a_val, uint a_idx, float b_val, uint b_idx) {
    if (a_idx == 0xFFFFFFFFu || isnan(a_val)) {
        return false;
    }
    if (b_idx == 0xFFFFFFFFu || isnan(b_val)) {
        return true;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

static inline void q_flash_update(
    float logit,
    uint row,
    constant QuantFlashGumbelParams& p,
    thread float& best_score,
    thread uint& best_idx
) {
    if (p.softcap > 0.0f) {
        logit = tanh(precise::divide(logit, p.softcap)) * p.softcap;
    }
    float score = logit;
    if (p.temperature > 0.0f) {
        score = precise::divide(logit, p.temperature)
            + q_philox_gumbel_f32(p.seed_lo, p.seed_hi, p.step_lo, p.step_hi, row);
    }
    if (q_gumbel_better(score, row, best_score, best_idx)) {
        best_score = score;
        best_idx = row;
    }
}

template <int FMT>
kernel void lm_head_quant_flash_gumbel_block_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device QuantFlashGumbelBlockStat* block_stats [[buffer(4)]],
    constant QuantFlashGumbelParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tg_base = tg_id * Q_FLASH_GUMBEL_ROWS_PER_TG;
    bool fast = ((p.align_flags & 7u) == 7u);
    float best_score = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint pair = 0u; pair < Q_FLASH_GUMBEL_PAIRS_PER_SIMD; ++pair) {
        uint row0 = tg_base + pair * 8u + simd_id * 2u;
        if (row0 >= p.vocab_size) {
            break;
        }
        if (row0 + 1u < p.vocab_size) {
            float v0, v1;
            if (fast) {
                qdot_2row<FMT, true>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype,
                    simd_lane, v0, v1
                );
            } else {
                qdot_2row<FMT, false>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype,
                    simd_lane, v0, v1
                );
            }
            if (simd_lane < 2u) {
                float val = (simd_lane == 0u) ? v0 : v1;
                q_flash_update(val, row0 + simd_lane, p, best_score, best_idx);
            }
        } else {
            float val = fast
                ? qdot_1row<FMT, true>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype, simd_lane
                )
                : qdot_1row<FMT, false>(
                    w, scales, biases, x, row0, p.hidden_size, p.group_shift, p.scale_dtype, simd_lane
                );
            if (simd_lane == 0u) {
                q_flash_update(val, row0, p, best_score, best_idx);
            }
        }
    }

    // Merge lane 1 into lane 0 uniformly.
    {
        float other_score = simd_shuffle_down(best_score, 1u);
        uint other_idx = simd_shuffle_down(best_idx, 1u);
        if (simd_lane == 0u && q_gumbel_better(other_score, other_idx, best_score, best_idx)) {
            best_score = other_score;
            best_idx = other_idx;
        }
    }

    threadgroup QuantFlashGumbelBlockStat sg_stats[4];
    if (simd_lane == 0u) {
        sg_stats[simd_id] = QuantFlashGumbelBlockStat { best_score, best_idx };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float win_score = sg_stats[0].max_score;
        uint win_idx = sg_stats[0].argmax_idx;
        for (uint s = 1u; s < 4u; ++s) {
            if (q_gumbel_better(sg_stats[s].max_score, sg_stats[s].argmax_idx, win_score, win_idx)) {
                win_score = sg_stats[s].max_score;
                win_idx = sg_stats[s].argmax_idx;
            }
        }
        block_stats[tg_id] = QuantFlashGumbelBlockStat { win_score, win_idx };
    }
}

template [[host_name("lm_head_quant_flash_gumbel_block_affine4")]] kernel void lm_head_quant_flash_gumbel_block_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantFlashGumbelBlockStat*, constant QuantFlashGumbelParams&, uint, uint, uint);
template [[host_name("lm_head_quant_flash_gumbel_block_affine6")]] kernel void lm_head_quant_flash_gumbel_block_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantFlashGumbelBlockStat*, constant QuantFlashGumbelParams&, uint, uint, uint);
template [[host_name("lm_head_quant_flash_gumbel_block_affine8")]] kernel void lm_head_quant_flash_gumbel_block_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantFlashGumbelBlockStat*, constant QuantFlashGumbelParams&, uint, uint, uint);
template [[host_name("lm_head_quant_flash_gumbel_block_mxfp8")]] kernel void lm_head_quant_flash_gumbel_block_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantFlashGumbelBlockStat*, constant QuantFlashGumbelParams&, uint, uint, uint);
template [[host_name("lm_head_quant_flash_gumbel_block_nvfp4")]] kernel void lm_head_quant_flash_gumbel_block_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device QuantFlashGumbelBlockStat*, constant QuantFlashGumbelParams&, uint, uint, uint);

// ============================================================================
// 5. Quantized Embedding Gather (`embed_gather_quant_<fmt>`)
// ============================================================================

template <int FMT>
kernel void embed_gather_quant_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const uint* token_ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant QuantEmbedGatherParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint tok_idx = gid.y;
    uint chunk16 = gid.x;
    uint c0 = chunk16 * 16u;
    if (tok_idx >= p.seq_len || c0 >= p.hidden_size) {
        return;
    }

    size_t hidden_sz = size_t(p.hidden_size);
    device float* out_row = out + size_t(tok_idx) * hidden_sz;
    uint tok = token_ids[tok_idx];
    bool out_vec4 = (p.align_flags & 1u) != 0u;

    if (tok >= p.vocab_size) {
        if (out_vec4) {
            device float4* dst4 = reinterpret_cast<device float4*>(out_row);
            uint b = chunk16 * 4u;
            dst4[b] = float4(0.0f);
            dst4[b + 1u] = float4(0.0f);
            dst4[b + 2u] = float4(0.0f);
            dst4[b + 3u] = float4(0.0f);
        } else {
            for (uint d = 0u; d < 16u; ++d) {
                out_row[c0 + d] = 0.0f;
            }
        }
        return;
    }

    float4 d0, d1, d2, d3;
    if ((p.align_flags & 6u) == 6u) {
        dequant_x16<FMT, true, true>(
            w, scales, biases, tok, chunk16, p.hidden_size, p.group_shift, p.scale_dtype,
            d0, d1, d2, d3
        );
    } else {
        dequant_x16<FMT, false, false>(
            w, scales, biases, tok, chunk16, p.hidden_size, p.group_shift, p.scale_dtype,
            d0, d1, d2, d3
        );
    }

    if (out_vec4) {
        device float4* dst4 = reinterpret_cast<device float4*>(out_row);
        uint b = chunk16 * 4u;
        dst4[b] = d0;
        dst4[b + 1u] = d1;
        dst4[b + 2u] = d2;
        dst4[b + 3u] = d3;
    } else {
        out_row[c0] = d0.x;
        out_row[c0 + 1u] = d0.y;
        out_row[c0 + 2u] = d0.z;
        out_row[c0 + 3u] = d0.w;
        out_row[c0 + 4u] = d1.x;
        out_row[c0 + 5u] = d1.y;
        out_row[c0 + 6u] = d1.z;
        out_row[c0 + 7u] = d1.w;
        out_row[c0 + 8u] = d2.x;
        out_row[c0 + 9u] = d2.y;
        out_row[c0 + 10u] = d2.z;
        out_row[c0 + 11u] = d2.w;
        out_row[c0 + 12u] = d3.x;
        out_row[c0 + 13u] = d3.y;
        out_row[c0 + 14u] = d3.z;
        out_row[c0 + 15u] = d3.w;
    }
}

template [[host_name("embed_gather_quant_affine4")]] kernel void embed_gather_quant_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const uint*,
    device float*, constant QuantEmbedGatherParams&, uint2);
template [[host_name("embed_gather_quant_affine6")]] kernel void embed_gather_quant_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const uint*,
    device float*, constant QuantEmbedGatherParams&, uint2);
template [[host_name("embed_gather_quant_affine8")]] kernel void embed_gather_quant_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const uint*,
    device float*, constant QuantEmbedGatherParams&, uint2);
template [[host_name("embed_gather_quant_mxfp8")]] kernel void embed_gather_quant_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const uint*,
    device float*, constant QuantEmbedGatherParams&, uint2);
template [[host_name("embed_gather_quant_nvfp4")]] kernel void embed_gather_quant_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const uint*,
    device float*, constant QuantEmbedGatherParams&, uint2);

// ============================================================================
// 6. Zero-Spill Prefill Quantized GEMMs (BM=32, BN in {32, 64}, BK=64)
//    Explicit scalar simdgroup_float8x8 accumulators (0 stack allocas).
// ============================================================================

union QmmATile {
    float as[QMM_BM][QMM_AS_STRIDE];
    uint4 _align16[1];
};

union QmmBAndOut32 {
    half bs[QMM_BN32][QMM_BS_STRIDE];
    float out_tile[QMM_BM][QMM_OUT_STRIDE32];
    uint4 _align16[1];
};

union QmmBAndOut64 {
    half bs[QMM_BN64][QMM_BS_STRIDE];
    float out_tile[QMM_BM][QMM_OUT_STRIDE64];
    uint4 _align16[1];
};

static inline __attribute__((always_inline)) void qmm_load_as_tile(
    threadgroup float (&As)[QMM_BM][QMM_AS_STRIDE],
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
    uint lm0 = tid >> 4u;        // 0..7
    uint lk = (tid & 15u) << 2u; // 0, 4, ..., 60

    if (x_vec4 && m_base + QMM_BM <= rows && k_base + QMM_BK <= in_dim) {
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
                v = float4(x_row[gk], x_row[gk + 1u], x_row[gk + 2u], x_row[gk + 3u]);
            }
        } else {
            v = float4(0.0f);
        }
        *reinterpret_cast<threadgroup float4*>(&As[lm][lk]) = v;
    }
}

template <int FMT, uint BN_ROWS>
static inline __attribute__((always_inline)) void qmm_load_bs_tile(
    threadgroup half (&Bs)[BN_ROWS][QMM_BS_STRIDE],
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    uint n_base,
    uint k_base,
    uint total_out,
    uint in_dim,
    uint group_shift,
    uint scale_dtype,
    uint align_flags,
    uint tid
) {
    constexpr uint ITERS = BN_ROWS / 32u; // 1 for BN=32, 2 for BN=64
    uint ln0 = tid >> 2u;        // 0..31
    uint lk = (tid & 3u) << 4u;  // 0, 16, 32, 48
    uint gk = k_base + lk;
    uint chunk16 = gk >> 4u;
    bool w_fast_sb = ((align_flags & 6u) == 6u);

    #pragma unroll
    for (uint iter = 0u; iter < ITERS; ++iter) {
        uint ln = ln0 + iter * 32u;
        uint gn = n_base + ln;
        if (gn < total_out && gk < in_dim) {
            float4 d0, d1, d2, d3;
            if (w_fast_sb) {
                dequant_x16<FMT, true, true>(
                    w, scales, biases, gn, chunk16, in_dim, group_shift, scale_dtype,
                    d0, d1, d2, d3
                );
            } else {
                dequant_x16<FMT, false, false>(
                    w, scales, biases, gn, chunk16, in_dim, group_shift, scale_dtype,
                    d0, d1, d2, d3
                );
            }
            *reinterpret_cast<threadgroup half4*>(&Bs[ln][lk]) = half4(d0);
            *reinterpret_cast<threadgroup half4*>(&Bs[ln][lk + 4u]) = half4(d1);
            *reinterpret_cast<threadgroup half4*>(&Bs[ln][lk + 8u]) = half4(d2);
            *reinterpret_cast<threadgroup half4*>(&Bs[ln][lk + 12u]) = half4(d3);
        } else {
            *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk]) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk + 8u]) = uint4(0u);
        }
    }
}

static inline __attribute__((always_inline)) void qmm_mma_step_bn32(
    threadgroup const float (&As)[QMM_BM][QMM_AS_STRIDE],
    threadgroup const half (&Bs)[QMM_BN32][QMM_BS_STRIDE],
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

    for (uint kk = 0u; kk < QMM_BK; kk += 8u) {
        simdgroup_float8x8 a0;
        simdgroup_float8x8 a1;
        simdgroup_half8x8 b0;
        simdgroup_half8x8 b1;

        simdgroup_load(a0, &As[a_row0][kk], QMM_AS_STRIDE);
        simdgroup_load(a1, &As[a_row1][kk], QMM_AS_STRIDE);
        simdgroup_load(b0, &Bs[b_col0][kk], QMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b1, &Bs[b_col0 + 8u][kk], QMM_BS_STRIDE, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

static inline __attribute__((always_inline)) void qmm_mma_step_bn64(
    threadgroup const float (&As)[QMM_BM][QMM_AS_STRIDE],
    threadgroup const half (&Bs)[QMM_BN64][QMM_BS_STRIDE],
    uint sg_m,
    uint sg_n,
    thread simdgroup_float8x8& c00,
    thread simdgroup_float8x8& c01,
    thread simdgroup_float8x8& c02,
    thread simdgroup_float8x8& c03,
    thread simdgroup_float8x8& c10,
    thread simdgroup_float8x8& c11,
    thread simdgroup_float8x8& c12,
    thread simdgroup_float8x8& c13
) {
    uint a_row0 = sg_m * 16u;
    uint a_row1 = a_row0 + 8u;
    uint b_col0 = sg_n * 32u;

    for (uint kk = 0u; kk < QMM_BK; kk += 8u) {
        simdgroup_float8x8 a0;
        simdgroup_float8x8 a1;
        simdgroup_half8x8 b0;
        simdgroup_half8x8 b1;
        simdgroup_half8x8 b2;
        simdgroup_half8x8 b3;

        simdgroup_load(a0, &As[a_row0][kk], QMM_AS_STRIDE);
        simdgroup_load(a1, &As[a_row1][kk], QMM_AS_STRIDE);

        simdgroup_load(b0, &Bs[b_col0][kk], QMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b1, &Bs[b_col0 + 8u][kk], QMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);

        simdgroup_load(b2, &Bs[b_col0 + 16u][kk], QMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b3, &Bs[b_col0 + 24u][kk], QMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(c02, a0, b2, c02);
        simdgroup_multiply_accumulate(c12, a1, b2, c12);
        simdgroup_multiply_accumulate(c03, a0, b3, c03);
        simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }
}

static inline __attribute__((always_inline)) void qmm_store_direct_bn32(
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

static inline __attribute__((always_inline)) void qmm_store_direct_bn64(
    device float* dst,
    size_t dst_stride,
    uint gm_base,
    uint gn_base,
    uint sg_m,
    uint sg_n,
    simdgroup_float8x8 c00,
    simdgroup_float8x8 c01,
    simdgroup_float8x8 c02,
    simdgroup_float8x8 c03,
    simdgroup_float8x8 c10,
    simdgroup_float8x8 c11,
    simdgroup_float8x8 c12,
    simdgroup_float8x8 c13
) {
    size_t gm0 = size_t(gm_base + sg_m * 16u);
    size_t gm1 = gm0 + 8ul;
    size_t gn0 = size_t(gn_base + sg_n * 32u);

    simdgroup_store(c00, dst + gm0 * dst_stride + gn0, dst_stride);
    simdgroup_store(c01, dst + gm0 * dst_stride + gn0 + 8ul, dst_stride);
    simdgroup_store(c02, dst + gm0 * dst_stride + gn0 + 16ul, dst_stride);
    simdgroup_store(c03, dst + gm0 * dst_stride + gn0 + 24ul, dst_stride);
    simdgroup_store(c10, dst + gm1 * dst_stride + gn0, dst_stride);
    simdgroup_store(c11, dst + gm1 * dst_stride + gn0 + 8ul, dst_stride);
    simdgroup_store(c12, dst + gm1 * dst_stride + gn0 + 16ul, dst_stride);
    simdgroup_store(c13, dst + gm1 * dst_stride + gn0 + 24ul, dst_stride);
}

static inline __attribute__((always_inline)) void qmm_stage_out_bn32(
    threadgroup float (&out_tile)[QMM_BM][QMM_OUT_STRIDE32],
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
    simdgroup_store(c00, &out_tile[r0][col0], QMM_OUT_STRIDE32);
    simdgroup_store(c01, &out_tile[r0][col0 + 8u], QMM_OUT_STRIDE32);
    simdgroup_store(c10, &out_tile[r1][col0], QMM_OUT_STRIDE32);
    simdgroup_store(c11, &out_tile[r1][col0 + 8u], QMM_OUT_STRIDE32);
}

static inline __attribute__((always_inline)) void qmm_stage_out_bn64(
    threadgroup float (&out_tile)[QMM_BM][QMM_OUT_STRIDE64],
    uint sg_m,
    uint sg_n,
    simdgroup_float8x8 c00,
    simdgroup_float8x8 c01,
    simdgroup_float8x8 c02,
    simdgroup_float8x8 c03,
    simdgroup_float8x8 c10,
    simdgroup_float8x8 c11,
    simdgroup_float8x8 c12,
    simdgroup_float8x8 c13
) {
    uint r0 = sg_m * 16u;
    uint r1 = r0 + 8u;
    uint col0 = sg_n * 32u;
    simdgroup_store(c00, &out_tile[r0][col0], QMM_OUT_STRIDE64);
    simdgroup_store(c01, &out_tile[r0][col0 + 8u], QMM_OUT_STRIDE64);
    simdgroup_store(c02, &out_tile[r0][col0 + 16u], QMM_OUT_STRIDE64);
    simdgroup_store(c03, &out_tile[r0][col0 + 24u], QMM_OUT_STRIDE64);
    simdgroup_store(c10, &out_tile[r1][col0], QMM_OUT_STRIDE64);
    simdgroup_store(c11, &out_tile[r1][col0 + 8u], QMM_OUT_STRIDE64);
    simdgroup_store(c12, &out_tile[r1][col0 + 16u], QMM_OUT_STRIDE64);
    simdgroup_store(c13, &out_tile[r1][col0 + 24u], QMM_OUT_STRIDE64);
}

// --- 6a. Standard Prefill QMM (BN=32 and BN=64) ---

template <int FMT>
kernel void qmm_bn32_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant QuantGemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * QMM_BM;
    uint n_base = tg_id.x * QMM_BN32;
    if (m_base >= p.rows || n_base >= p.out_dim) {
        return;
    }

    threadgroup QmmATile tile_a;
    threadgroup QmmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += QMM_BK) {
        qmm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        qmm_load_bs_tile<FMT, QMM_BN32>(
            tile_b.bs, w, scales, biases, n_base, k_base, p.out_dim, p.in_dim,
            p.group_shift, p.scale_dtype, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qmm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + QMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t out_dim_sz = size_t(p.out_dim);
    if (m_base + QMM_BM <= p.rows && n_base + QMM_BN32 <= p.out_dim) {
        qmm_store_direct_bn32(y, out_dim_sz, m_base, n_base, sg_m, sg_n, c00, c01, c10, c11);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 31u;
    uint gn = n_base + ln;
    if (gn < p.out_dim) {
        uint lm_start = tid >> 5u;
        for (uint lm = lm_start; lm < QMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                y[size_t(gm) * out_dim_sz + size_t(gn)] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

template <int FMT>
kernel void qmm_bn64_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant QuantGemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * QMM_BM;
    uint n_base = tg_id.x * QMM_BN64;
    if (m_base >= p.rows || n_base >= p.out_dim) {
        return;
    }

    threadgroup QmmATile tile_a;
    threadgroup QmmBAndOut64 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += QMM_BK) {
        qmm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        qmm_load_bs_tile<FMT, QMM_BN64>(
            tile_b.bs, w, scales, biases, n_base, k_base, p.out_dim, p.in_dim,
            p.group_shift, p.scale_dtype, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qmm_mma_step_bn64(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);

        if (k_base + QMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t out_dim_sz = size_t(p.out_dim);
    if (m_base + QMM_BM <= p.rows && n_base + QMM_BN64 <= p.out_dim) {
        qmm_store_direct_bn64(
            y, out_dim_sz, m_base, n_base, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13
        );
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 63u;
    uint gn = n_base + ln;
    if (gn < p.out_dim) {
        uint lm_start = tid >> 6u;
        for (uint lm = lm_start; lm < QMM_BM; lm += 2u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                y[size_t(gm) * out_dim_sz + size_t(gn)] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

template [[host_name("qmm_bn32_affine4")]] kernel void qmm_bn32_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn32_affine6")]] kernel void qmm_bn32_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn32_affine8")]] kernel void qmm_bn32_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn32_mxfp8")]] kernel void qmm_bn32_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn32_nvfp4")]] kernel void qmm_bn32_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);

template [[host_name("qmm_bn64_affine4")]] kernel void qmm_bn64_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn64_affine6")]] kernel void qmm_bn64_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn64_affine8")]] kernel void qmm_bn64_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn64_mxfp8")]] kernel void qmm_bn64_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_bn64_nvfp4")]] kernel void qmm_bn64_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);

// --- 6b. Fused 4-Way (or 3-Way when d3 == 0) Stacked Split QMM ---

template <int FMT>
kernel void qmm_split4_bn32_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device float* y1 [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    constant QuantGemmSplit4Params& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint end0 = p.d0;
    uint end1 = end0 + p.d1;
    uint end2 = end1 + p.d2;
    uint total_out = end2 + p.d3;

    uint m_base = tg_id.y * QMM_BM;
    uint n_base = tg_id.x * QMM_BN32;
    if (m_base >= p.rows || n_base >= total_out) {
        return;
    }

    threadgroup QmmATile tile_a;
    threadgroup QmmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += QMM_BK) {
        qmm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        qmm_load_bs_tile<FMT, QMM_BN32>(
            tile_b.bs, w, scales, biases, n_base, k_base, total_out, p.in_dim,
            p.group_shift, p.scale_dtype, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qmm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + QMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m_base + QMM_BM <= p.rows) {
        if (p.d0 > 0u && n_base + QMM_BN32 <= end0) {
            qmm_store_direct_bn32(y0, size_t(p.d0), m_base, n_base, sg_m, sg_n, c00, c01, c10, c11);
            return;
        }
        if (p.d1 > 0u && n_base >= end0 && n_base + QMM_BN32 <= end1) {
            qmm_store_direct_bn32(
                y1, size_t(p.d1), m_base, n_base - end0, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (p.d2 > 0u && n_base >= end1 && n_base + QMM_BN32 <= end2) {
            qmm_store_direct_bn32(
                y2, size_t(p.d2), m_base, n_base - end1, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (p.d3 > 0u && n_base >= end2 && n_base + QMM_BN32 <= total_out) {
            qmm_store_direct_bn32(
                y3, size_t(p.d3), m_base, n_base - end2, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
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
        for (uint lm = lm_start; lm < QMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                dst_buf[size_t(gm) * dst_stride + dst_col] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

template <int FMT>
kernel void qmm_split4_bn64_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device float* y1 [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    constant QuantGemmSplit4Params& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint end0 = p.d0;
    uint end1 = end0 + p.d1;
    uint end2 = end1 + p.d2;
    uint total_out = end2 + p.d3;

    uint m_base = tg_id.y * QMM_BM;
    uint n_base = tg_id.x * QMM_BN64;
    if (m_base >= p.rows || n_base >= total_out) {
        return;
    }

    threadgroup QmmATile tile_a;
    threadgroup QmmBAndOut64 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += QMM_BK) {
        qmm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        qmm_load_bs_tile<FMT, QMM_BN64>(
            tile_b.bs, w, scales, biases, n_base, k_base, total_out, p.in_dim,
            p.group_shift, p.scale_dtype, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qmm_mma_step_bn64(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);

        if (k_base + QMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m_base + QMM_BM <= p.rows) {
        if (p.d0 > 0u && n_base + QMM_BN64 <= end0) {
            qmm_store_direct_bn64(
                y0, size_t(p.d0), m_base, n_base, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (p.d1 > 0u && n_base >= end0 && n_base + QMM_BN64 <= end1) {
            qmm_store_direct_bn64(
                y1, size_t(p.d1), m_base, n_base - end0, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (p.d2 > 0u && n_base >= end1 && n_base + QMM_BN64 <= end2) {
            qmm_store_direct_bn64(
                y2, size_t(p.d2), m_base, n_base - end1, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (p.d3 > 0u && n_base >= end2 && n_base + QMM_BN64 <= total_out) {
            qmm_store_direct_bn64(
                y3, size_t(p.d3), m_base, n_base - end2, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 63u;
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
        uint lm_start = tid >> 6u;
        for (uint lm = lm_start; lm < QMM_BM; lm += 2u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                dst_buf[size_t(gm) * dst_stride + dst_col] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

template [[host_name("qmm_split4_bn32_affine4")]] kernel void qmm_split4_bn32_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn32_affine6")]] kernel void qmm_split4_bn32_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn32_affine8")]] kernel void qmm_split4_bn32_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn32_mxfp8")]] kernel void qmm_split4_bn32_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn32_nvfp4")]] kernel void qmm_split4_bn32_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);

template [[host_name("qmm_split4_bn64_affine4")]] kernel void qmm_split4_bn64_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn64_affine6")]] kernel void qmm_split4_bn64_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn64_affine8")]] kernel void qmm_split4_bn64_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn64_mxfp8")]] kernel void qmm_split4_bn64_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);
template [[host_name("qmm_split4_bn64_nvfp4")]] kernel void qmm_split4_bn64_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, device float*, device float*, device float*,
    constant QuantGemmSplit4Params&, uint2, uint, uint);

// --- 6c. Fused Row-Interleaved Gate+Up+SwiGLU Prefill QMM (BM=32, BN_W=64 -> 32 out cols) ---

template <int FMT>
kernel void qmm_swiglu_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant QuantGemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * QMM_BM;
    uint o_base = tg_id.x * 32u;
    if (m_base >= p.rows || o_base >= p.out_dim) {
        return;
    }

    uint n_base = o_base * 2u;
    uint total_w_rows = p.out_dim * 2u;

    threadgroup QmmATile tile_a;
    threadgroup QmmBAndOut64 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += QMM_BK) {
        qmm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        qmm_load_bs_tile<FMT, QMM_BN64>(
            tile_b.bs, w, scales, biases, n_base, k_base, total_w_rows, p.in_dim,
            p.group_shift, p.scale_dtype, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qmm_mma_step_bn64(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);

        if (k_base + QMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lc = tid & 31u;
    uint go = o_base + lc;
    if (go < p.out_dim) {
        size_t inter_sz = size_t(p.out_dim);
        uint lm_base = simd_id * 8u;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint lm = lm_base + r;
            uint gm = m_base + lm;
            if (gm < p.rows) {
                float2 gu = *reinterpret_cast<threadgroup const float2*>(
                    &tile_b.out_tile[lm][lc * 2u]
                );
                out[size_t(gm) * inter_sz + size_t(go)] = q_silu_f32(gu.x) * gu.y;
            }
        }
    }
}

template [[host_name("qmm_swiglu_affine4")]] kernel void qmm_swiglu_kernel<QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_affine6")]] kernel void qmm_swiglu_kernel<QFMT_AFFINE6>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_affine8")]] kernel void qmm_swiglu_kernel<QFMT_AFFINE8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_mxfp8")]] kernel void qmm_swiglu_kernel<QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_nvfp4")]] kernel void qmm_swiglu_kernel<QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device float*, constant QuantGemmParams&, uint2, uint, uint);
