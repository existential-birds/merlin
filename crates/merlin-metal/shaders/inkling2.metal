#include <metal_stdlib>
using namespace metal;

// Inkling-2-Mini Looped-MoE Metal compute kernels:
//   - LoopCore: AttentionResidual (+ fused RMSNorm / RMSNorm0), Bank build & mix,
//     MessageController (down + apply, single & triple), Multi-stream BF16 RMSNorm
//   - Multi-input fused Q/R/Gate/Sink + K[+ksconv] + V[+vsconv] decode GEMV (Affine4 & BF16)
//   - Static & Dynamic ShortConvolution (K=4), fused Head Prep (L2-clip / RMSNorm0 /
//     full log-scaling) + Ring/Linear KV append
//   - Inkling-2 GQA SDPA with banded relative bias, query-dependent zero-V attention sink,
//     sliding-window ring buffer, and fused sigmoid output gate (1-pass + 2-pass FlashDecoding)
//   - RoutedMoeBlock: sigmoid router + bias-assisted deterministic top-K, fused row-interleaved
//     expert gate+up+SoftcappedSwiGLU, and fused weighted down+combine across NVFP4 (+ per-expert
//     weight_scale_2), MXFP8, Affine4, and BF16
//   - Final logit softcap (`tanh(z / cap) * cap`)
//
// Compiled with `-O3 -std=metal3.2 -fno-fast-math` for IEEE NaN/Inf/reduction fidelity;
// softmax/SDPA weights deliberately use hardware `fast::exp2(x * LOG2E)` on `x <= 0` clamped args.
// Audited for 0 stack `alloca` instructions via `xcrun metal -S -emit-llvm`.

constant int INK_QFMT_AFFINE4 = 0;
constant int INK_QFMT_MXFP8 = 3;
constant int INK_QFMT_NVFP4 = 4;

constant uint INK_MAX_RES_STATES = 32u;
constant uint INK_CTL_MAX_RANK = 128u;
constant uint INK_SDPA_NUM_SIMD = 8u;
constant uint INK_SDPA_SPLIT_SIMD = 4u;
constant uint INK_SDPA_O_STRIDE = 260u;
constant uint INK_SDPA_MAX_SPLITS = 32u;
constant uint INK_MOE_TG_EXPERTS = 256u;
constant uint INK_MOE_MAX_TOPK = 32u;
constant float INK_LOG2E = 1.4426950408889634f;

// ============================================================================
// Common Math, Bit-Exact Quantized Codecs, and BF16 Unpack Helpers
// ============================================================================

static inline __attribute__((always_inline)) float ink_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

static inline __attribute__((always_inline)) float ink_fast_exp(float x) {
    return fast::exp2(x * INK_LOG2E);
}

static inline __attribute__((always_inline)) float ink_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return precise::divide(1.0f, 1.0f + precise::exp(-x));
    } else {
        float e = precise::exp(x);
        return precise::divide(e, 1.0f + e);
    }
}

static inline __attribute__((always_inline)) float ink_softcapped_swiglu(
    float gate,
    float up,
    float gate_cap,
    float up_cap
) {
    float g_cap = (gate_cap > 0.0f) ? (tanh(precise::divide(gate, gate_cap)) * gate_cap) : gate;
    float u_cap = (up_cap > 0.0f) ? (tanh(precise::divide(up, up_cap)) * up_cap) : up;
    return g_cap * ink_sigmoid_f32(gate) * u_cap;
}

static inline __attribute__((always_inline)) void ink_unpack_bf16x8(
    uint4 u,
    thread float4& lo,
    thread float4& hi
) {
    lo = as_type<float4>(uint4(
        u.x << 16u,
        u.x & 0xFFFF0000u,
        u.y << 16u,
        u.y & 0xFFFF0000u
    ));
    hi = as_type<float4>(uint4(
        u.z << 16u,
        u.z & 0xFFFF0000u,
        u.w << 16u,
        u.w & 0xFFFF0000u
    ));
}

static inline __attribute__((always_inline)) uint ink_load_u32_unaligned(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline __attribute__((always_inline)) uint2 ink_load_u32x2_unaligned(device const uchar* p) {
    return uint2(ink_load_u32_unaligned(p), ink_load_u32_unaligned(p + 4ul));
}

static inline __attribute__((always_inline)) uint4 ink_load_u32x4_unaligned(device const uchar* p) {
    return uint4(
        ink_load_u32_unaligned(p),
        ink_load_u32_unaligned(p + 4ul),
        ink_load_u32_unaligned(p + 8ul),
        ink_load_u32_unaligned(p + 12ul)
    );
}

template <bool FAST>
static inline __attribute__((always_inline)) float4 ink_load_f4(device const float* x, uint vec4_idx) {
    if (FAST) {
        return reinterpret_cast<device const float4*>(x)[vec4_idx];
    }
    uint c = vec4_idx * 4u;
    return float4(x[c], x[c + 1u], x[c + 2u], x[c + 3u]);
}

template <bool FAST>
static inline __attribute__((always_inline)) uint2 ink_load_w_u2(device const uchar* row, uint idx) {
    if (FAST) {
        return reinterpret_cast<device const uint2*>(row)[idx];
    }
    return ink_load_u32x2_unaligned(row + size_t(idx) * 8ul);
}

template <bool FAST>
static inline __attribute__((always_inline)) uint4 ink_load_w_u4(device const uchar* row, uint idx) {
    if (FAST) {
        return reinterpret_cast<device const uint4*>(row)[idx];
    }
    return ink_load_u32x4_unaligned(row + size_t(idx) * 16ul);
}

static inline __attribute__((always_inline)) float ink_decode_fp8_unscaled(uchar v) {
    ushort mag = ushort(v & 0x7Fu);
    ushort u = (mag << 7u) | (((mag + 1u) >> 7u) << 14u) | (ushort(v & 0x80u) << 8u);
    return float(as_type<half>(u));
}

static inline __attribute__((always_inline)) float4 ink_decode_fp8_x4(uint w) {
    ushort4 v = ushort4(as_type<uchar4>(w));
    ushort4 mag = v & ushort4(0x7Fu);
    ushort4 u = (mag << 7u) | (((mag + ushort4(1u)) >> 7u) << 14u) | ((v & ushort4(0x80u)) << 8u);
    return float4(as_type<half4>(u) * half4(256.0h));
}

static inline __attribute__((always_inline)) float ink_decode_e8m0(uchar s) {
    uint bits = (s == 0u) ? 0x00400000u : (uint(s) << 23u);
    return as_type<float>(bits);
}

static inline __attribute__((always_inline)) float4 ink_decode_fp4_x4_unscaled(uint nibs4) {
    ushort4 u = ushort4(
        ushort(((nibs4 & 0x0007u) << 9u) | ((nibs4 & 0x0008u) << 12u)),
        ushort(((nibs4 & 0x0070u) << 5u) | ((nibs4 & 0x0080u) << 8u)),
        ushort(((nibs4 & 0x0700u) << 1u) | ((nibs4 & 0x0800u) << 4u)),
        ushort(((nibs4 & 0x7000u) >> 3u) | (nibs4 & 0x8000u))
    );
    return float4(as_type<half4>(u));
}

template <bool ALIGNED, uint SDTYPE>
static inline __attribute__((always_inline)) float ink_load_affine_sb_t(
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
        return as_type<float>(ink_load_u32_unaligned(base + elem_idx * 4ul));
    }
}

template <int FMT>
static inline __attribute__((always_inline)) size_t ink_quant_w_row_bytes(uint cols) {
    if (FMT == INK_QFMT_AFFINE4 || FMT == INK_QFMT_NVFP4) {
        return size_t(cols) >> 1ul;
    } else {
        return size_t(cols);
    }
}

// Fast 1-barrier 256-thread (8 simdgroups) sum reduction.
// Safe to call back-to-back only with distinct sg_buf slots (or an intervening barrier).
static inline __attribute__((always_inline)) float ink_tg_sum_256(
    float val,
    uint simd_lane,
    uint simd_id,
    threadgroup float* sg_buf
) {
    float s = simd_sum(val);
    if (simd_lane == 0u) {
        sg_buf[simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return ((sg_buf[0] + sg_buf[1]) + (sg_buf[2] + sg_buf[3]))
         + ((sg_buf[4] + sg_buf[5]) + (sg_buf[6] + sg_buf[7]));
}

// Half-simdgroup (16-lane) reduction without barriers or threadgroup memory.
// Lane 0 (for lanes 0..15) and lane 16 (for lanes 16..31) receive exact sums.
static inline __attribute__((always_inline)) float ink_half16_sum(float v) {
    v += simd_shuffle_down(v, 8u);
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    return v;
}

// Quarter-simdgroup (8-lane) reduction without barriers or threadgroup memory.
// Lanes 0, 8, 16, 24 receive exact sums of their 8-lane subgroup.
static inline __attribute__((always_inline)) float ink_quad8_sum(float v) {
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    return v;
}

// ============================================================================
// Quantized & BF16 2-Row / 1-Row Simdgroup Dot Products
// ============================================================================

// Stride-parameterized 2-row quantized dot product (returns lane-local partial sums).
// LANE_STRIDE = 32 (full simdgroup), 16 (half-simdgroup: 144/16 = 9 exact for D=2304),
// or 8 (quarter-simdgroup: 72/8 = 9 exact for inter=1152, 4 experts in parallel!).
template <int FMT, bool FAST, uint SDTYPE, uint LANE_STRIDE>
static inline __attribute__((always_inline)) void ink_qdot_2row_partial(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint sub_lane,
    thread float& acc0,
    thread float& acc1
) {
    size_t w_stride = ink_quant_w_row_bytes<FMT>(cols);
    device const uchar* w0_ptr = w + size_t(row0) * w_stride;
    device const uchar* w1_ptr = w0_ptr + w_stride;
    size_t num_groups = size_t(cols >> group_shift);
    size_t s0_base = size_t(row0) * num_groups;
    size_t s1_base = s0_base + num_groups;

    acc0 = 0.0f;
    acc1 = 0.0f;

    if (FMT == INK_QFMT_AFFINE4) {
        constexpr float4 NIB_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        uint chunks16 = cols >> 4u;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            uint g = (i << 4u) >> group_shift;
            uint2 p0 = ink_load_w_u2<FAST>(w0_ptr, i);
            uint2 p1 = ink_load_w_u2<FAST>(w1_ptr, i);
            float s0 = ink_load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = ink_load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));
            float s1 = ink_load_affine_sb_t<FAST, SDTYPE>(scales, s1_base + size_t(g));
            float b1 = ink_load_affine_sb_t<FAST, SDTYPE>(biases, s1_base + size_t(g));

            uint xb = i * 4u;
            float4 xf0 = ink_load_f4<FAST>(x, xb);
            float4 xf1 = ink_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = ink_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = ink_load_f4<FAST>(x, xb + 3u);
            float sx = ink_hsum4((xf0 + xf1) + (xf2 + xf3));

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
            acc0 = fma(s0, ink_hsum4(dq0), fma(b0, sx, acc0));

            ushort c0 = ushort(p1.x);
            ushort c1 = ushort(p1.x >> 16u);
            ushort c2 = ushort(p1.y);
            ushort c3 = ushort(p1.y >> 16u);
            float4 dq1 = float4(c0 & 0x000Fu, c0 & 0x00F0u, c0 & 0x0F00u, c0 & 0xF000u) * xs0;
            dq1 = fma(float4(c1 & 0x000Fu, c1 & 0x00F0u, c1 & 0x0F00u, c1 & 0xF000u), xs1, dq1);
            dq1 = fma(float4(c2 & 0x000Fu, c2 & 0x00F0u, c2 & 0x0F00u, c2 & 0xF000u), xs2, dq1);
            dq1 = fma(float4(c3 & 0x000Fu, c3 & 0x00F0u, c3 & 0x0F00u, c3 & 0xF000u), xs3, dq1);
            acc1 = fma(s1, ink_hsum4(dq1), fma(b1, sx, acc1));
        }
    } else if (FMT == INK_QFMT_MXFP8) {
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        device const uchar* s1_row = scales + s1_base;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            uint g = i >> 1u;
            float s0 = ink_decode_e8m0(s0_row[g]);
            float s1 = ink_decode_e8m0(s1_row[g]);

            uint xb = i * 4u;
            float4 xf0 = ink_load_f4<FAST>(x, xb);
            float4 xf1 = ink_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = ink_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = ink_load_f4<FAST>(x, xb + 3u);

            uint4 a = ink_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = ink_decode_fp8_x4(a.x) * xf0;
            dq0 = fma(ink_decode_fp8_x4(a.y), xf1, dq0);
            dq0 = fma(ink_decode_fp8_x4(a.z), xf2, dq0);
            dq0 = fma(ink_decode_fp8_x4(a.w), xf3, dq0);
            acc0 = fma(s0, ink_hsum4(dq0), acc0);

            uint4 c = ink_load_w_u4<FAST>(w1_ptr, i);
            float4 dq1 = ink_decode_fp8_x4(c.x) * xf0;
            dq1 = fma(ink_decode_fp8_x4(c.y), xf1, dq1);
            dq1 = fma(ink_decode_fp8_x4(c.z), xf2, dq1);
            dq1 = fma(ink_decode_fp8_x4(c.w), xf3, dq1);
            acc1 = fma(s1, ink_hsum4(dq1), acc1);
        }
    } else { // INK_QFMT_NVFP4
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        device const uchar* s1_row = scales + s1_base;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            float s0 = ink_decode_fp8_unscaled(s0_row[i]);
            float s1 = ink_decode_fp8_unscaled(s1_row[i]);

            uint xb = i * 4u;
            float4 xf0 = ink_load_f4<FAST>(x, xb);
            float4 xf1 = ink_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = ink_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = ink_load_f4<FAST>(x, xb + 3u);

            uint2 a = ink_load_w_u2<FAST>(w0_ptr, i);
            float4 dq0 = ink_decode_fp4_x4_unscaled(a.x) * xf0;
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.x >> 16u), xf1, dq0);
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.y), xf2, dq0);
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.y >> 16u), xf3, dq0);
            acc0 = fma(s0, ink_hsum4(dq0), acc0);

            uint2 c = ink_load_w_u2<FAST>(w1_ptr, i);
            float4 dq1 = ink_decode_fp4_x4_unscaled(c.x) * xf0;
            dq1 = fma(ink_decode_fp4_x4_unscaled(c.x >> 16u), xf1, dq1);
            dq1 = fma(ink_decode_fp4_x4_unscaled(c.y), xf2, dq1);
            dq1 = fma(ink_decode_fp4_x4_unscaled(c.y >> 16u), xf3, dq1);
            acc1 = fma(s1, ink_hsum4(dq1), acc1);
        }
        acc0 *= 4194304.0f;
        acc1 *= 4194304.0f;
    }
}

template <int FMT, bool FAST, uint LANE_STRIDE>
static inline __attribute__((always_inline)) void ink_qdot_2row_strided(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint scale_dtype,
    uint sub_lane,
    thread float& acc0,
    thread float& acc1
) {
    if (FMT == INK_QFMT_MXFP8 || FMT == INK_QFMT_NVFP4) {
        ink_qdot_2row_partial<FMT, FAST, 3u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane, acc0, acc1
        );
    } else if (scale_dtype == 0u) {
        ink_qdot_2row_partial<FMT, FAST, 0u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane, acc0, acc1
        );
    } else if (scale_dtype == 1u) {
        ink_qdot_2row_partial<FMT, FAST, 1u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane, acc0, acc1
        );
    } else {
        ink_qdot_2row_partial<FMT, FAST, 2u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane, acc0, acc1
        );
    }
}

template <int FMT, bool FAST, uint SDTYPE, uint LANE_STRIDE>
static inline __attribute__((always_inline)) float ink_qdot_1row_partial(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint sub_lane
) {
    size_t w_stride = ink_quant_w_row_bytes<FMT>(cols);
    device const uchar* w0_ptr = w + size_t(row0) * w_stride;
    size_t num_groups = size_t(cols >> group_shift);
    size_t s0_base = size_t(row0) * num_groups;

    float acc0 = 0.0f;

    if (FMT == INK_QFMT_AFFINE4) {
        constexpr float4 NIB_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        uint chunks16 = cols >> 4u;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            uint g = (i << 4u) >> group_shift;
            uint2 p0 = ink_load_w_u2<FAST>(w0_ptr, i);
            float s0 = ink_load_affine_sb_t<FAST, SDTYPE>(scales, s0_base + size_t(g));
            float b0 = ink_load_affine_sb_t<FAST, SDTYPE>(biases, s0_base + size_t(g));

            uint xb = i * 4u;
            float4 xf0 = ink_load_f4<FAST>(x, xb);
            float4 xf1 = ink_load_f4<FAST>(x, xb + 1u);
            float4 xf2 = ink_load_f4<FAST>(x, xb + 2u);
            float4 xf3 = ink_load_f4<FAST>(x, xb + 3u);
            float sx = ink_hsum4((xf0 + xf1) + (xf2 + xf3));

            ushort a0 = ushort(p0.x);
            ushort a1 = ushort(p0.x >> 16u);
            ushort a2 = ushort(p0.y);
            ushort a3 = ushort(p0.y >> 16u);
            float4 dq0 = float4(a0 & 0x000Fu, a0 & 0x00F0u, a0 & 0x0F00u, a0 & 0xF000u) * (xf0 * NIB_SCALE);
            dq0 = fma(float4(a1 & 0x000Fu, a1 & 0x00F0u, a1 & 0x0F00u, a1 & 0xF000u), xf1 * NIB_SCALE, dq0);
            dq0 = fma(float4(a2 & 0x000Fu, a2 & 0x00F0u, a2 & 0x0F00u, a2 & 0xF000u), xf2 * NIB_SCALE, dq0);
            dq0 = fma(float4(a3 & 0x000Fu, a3 & 0x00F0u, a3 & 0x0F00u, a3 & 0xF000u), xf3 * NIB_SCALE, dq0);
            acc0 = fma(s0, ink_hsum4(dq0), fma(b0, sx, acc0));
        }
    } else if (FMT == INK_QFMT_MXFP8) {
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            float s0 = ink_decode_e8m0(s0_row[i >> 1u]);
            uint xb = i * 4u;
            uint4 a = ink_load_w_u4<FAST>(w0_ptr, i);
            float4 dq0 = ink_decode_fp8_x4(a.x) * ink_load_f4<FAST>(x, xb);
            dq0 = fma(ink_decode_fp8_x4(a.y), ink_load_f4<FAST>(x, xb + 1u), dq0);
            dq0 = fma(ink_decode_fp8_x4(a.z), ink_load_f4<FAST>(x, xb + 2u), dq0);
            dq0 = fma(ink_decode_fp8_x4(a.w), ink_load_f4<FAST>(x, xb + 3u), dq0);
            acc0 = fma(s0, ink_hsum4(dq0), acc0);
        }
    } else { // INK_QFMT_NVFP4
        uint chunks16 = cols >> 4u;
        device const uchar* s0_row = scales + s0_base;
        for (uint i = sub_lane; i < chunks16; i += LANE_STRIDE) {
            float s0 = ink_decode_fp8_unscaled(s0_row[i]);
            uint xb = i * 4u;
            uint2 a = ink_load_w_u2<FAST>(w0_ptr, i);
            float4 dq0 = ink_decode_fp4_x4_unscaled(a.x) * ink_load_f4<FAST>(x, xb);
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.x >> 16u), ink_load_f4<FAST>(x, xb + 1u), dq0);
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.y), ink_load_f4<FAST>(x, xb + 2u), dq0);
            dq0 = fma(ink_decode_fp4_x4_unscaled(a.y >> 16u), ink_load_f4<FAST>(x, xb + 3u), dq0);
            acc0 = fma(s0, ink_hsum4(dq0), acc0);
        }
        acc0 *= 4194304.0f;
    }
    return acc0;
}

template <int FMT, bool FAST, uint LANE_STRIDE>
static inline __attribute__((always_inline)) float ink_qdot_1row_strided(
    device const uchar* w,
    device const uchar* scales,
    device const uchar* biases,
    device const float* x,
    uint row0,
    uint cols,
    uint group_shift,
    uint scale_dtype,
    uint sub_lane
) {
    if (FMT == INK_QFMT_MXFP8 || FMT == INK_QFMT_NVFP4) {
        return ink_qdot_1row_partial<FMT, FAST, 3u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane
        );
    } else if (scale_dtype == 0u) {
        return ink_qdot_1row_partial<FMT, FAST, 0u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane
        );
    } else if (scale_dtype == 1u) {
        return ink_qdot_1row_partial<FMT, FAST, 1u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane
        );
    } else {
        return ink_qdot_1row_partial<FMT, FAST, 2u, LANE_STRIDE>(
            w, scales, biases, x, row0, cols, group_shift, sub_lane
        );
    }
}

// Stride-parameterized BF16 2-row dot product (returns lane-local partial sums).
template <uint LANE_STRIDE>
static inline __attribute__((always_inline)) void ink_bf16_dot_2row_partial(
    device const bfloat* w0,
    device const bfloat* w1,
    device const float* x,
    uint cols,
    bool vec8_fast,
    uint sub_lane,
    thread float& acc0,
    thread float& acc1
) {
    if (vec8_fast) {
        uint vec8 = cols >> 3u;
        device const uint4* u0 = reinterpret_cast<device const uint4*>(w0);
        device const uint4* u1 = reinterpret_cast<device const uint4*>(w1);
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint i = sub_lane; i < vec8; i += LANE_STRIDE) {
            float4 xf0 = xv[i * 2u];
            float4 xf1 = xv[i * 2u + 1u];
            float4 lo, hi;
            ink_unpack_bf16x8(u0[i], lo, hi);
            a0 = fma(lo, xf0, a0);
            a0 = fma(hi, xf1, a0);
            ink_unpack_bf16x8(u1[i], lo, hi);
            a1 = fma(lo, xf0, a1);
            a1 = fma(hi, xf1, a1);
        }
        acc0 = ink_hsum4(a0);
        acc1 = ink_hsum4(a1);
    } else {
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint c = sub_lane; c < cols; c += LANE_STRIDE) {
            float xv = x[c];
            a0 = fma(float(w0[c]), xv, a0);
            a1 = fma(float(w1[c]), xv, a1);
        }
        acc0 = a0;
        acc1 = a1;
    }
}

template <uint LANE_STRIDE>
static inline __attribute__((always_inline)) float ink_bf16_dot_1row_partial(
    device const bfloat* w0,
    device const float* x,
    uint cols,
    bool vec8_fast,
    uint sub_lane
) {
    if (vec8_fast) {
        uint vec8 = cols >> 3u;
        device const uint4* u0 = reinterpret_cast<device const uint4*>(w0);
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        float4 a0 = float4(0.0f);
        for (uint i = sub_lane; i < vec8; i += LANE_STRIDE) {
            float4 xf0 = xv[i * 2u];
            float4 xf1 = xv[i * 2u + 1u];
            float4 lo, hi;
            ink_unpack_bf16x8(u0[i], lo, hi);
            a0 = fma(lo, xf0, a0);
            a0 = fma(hi, xf1, a0);
        }
        return ink_hsum4(a0);
    } else {
        float a0 = 0.0f;
        for (uint c = sub_lane; c < cols; c += LANE_STRIDE) {
            a0 = fma(float(w0[c]), x[c], a0);
        }
        return a0;
    }
}

// Inline single-channel static K=4 ShortConvolution epilogue for decode (`seq_len == 1`).
static inline __attribute__((always_inline)) void ink_apply_static_sconv_channel(
    uint c,
    uint channels,
    float xt,
    device const bfloat* sconv_w,
    device const float* residual,
    device float* conv_state,
    device float* out,
    device float* copy_dst,
    uint has_residual,
    uint copy_mode
) {
    size_t ch_sz = size_t(channels);
    size_t cz = size_t(c);
    float s0 = conv_state[cz];
    float s1 = conv_state[ch_sz + cz];
    float s2 = conv_state[2ul * ch_sz + cz];
    float w0 = float(sconv_w[cz * 4ul + 0ul]);
    float w1 = float(sconv_w[cz * 4ul + 1ul]);
    float w2 = float(sconv_w[cz * 4ul + 2ul]);
    float w3 = float(sconv_w[cz * 4ul + 3ul]);
    const float inv_sqrt5 = 0.4472135954999579f;
    float conv = fma(s0, w0, fma(s1, w1, fma(s2, w2, xt * w3)));
    float y = (conv + xt) * inv_sqrt5;
    if (copy_mode == 1u) {
        copy_dst[cz] = residual[cz];
    }
    if (has_residual != 0u) {
        y += residual[cz];
    }
    out[cz] = y;
    if (copy_mode == 2u) {
        copy_dst[cz] = y;
    }
    conv_state[cz] = s1;
    conv_state[ch_sz + cz] = s2;
    conv_state[2ul * ch_sz + cz] = xt;
}

// ============================================================================
// 1. LoopCore: AttentionResidual (+ Fused RMSNorm / RMSNorm0), Bank, Controllers
// ============================================================================

struct Inkling2AttnResParams {
    uint num_blocks;       // B >= 0 (states = blocks[0..B] + partial = B+1)
    uint num_queries;      // 1 or 3
    uint seq_len;          // >= 1
    uint hidden_size;      // D
    uint block_stride;     // elements between blocks (>= seq_len * D)
    float eps;             // 1e-6
    uint normalize_values; // 1 = RMSNorm0 values, 0 = raw values
    uint norm_mode;        // 0 = raw out; 1 = fused RMSNorm(out, norm_w); 2 = raw out + norm0_out
    uint shared_norm_w;    // 1 = all queries share norm_w[0], 0 = per-query norm_w[q]
    uint align_flags;      // bit 0: all F32 offsets/strides 16B aligned & norm_w 8B aligned
};

// Shared AttentionResidual core (3-barrier zero-tg_tmp float4 fast path for D <= 3072).
static inline void ink_do_attn_res_f32(
    device const float* blocks,
    device const float* partial,
    device const float* queries,
    device const bfloat* norm_w,
    device float* out,
    device float* norm0_out,
    uint num_blocks,
    uint q_idx,
    uint t_idx,
    uint seq_len,
    uint hidden_size,
    uint block_stride,
    float eps,
    uint normalize_values,
    uint norm_mode,
    uint shared_norm_w,
    uint align_flags,
    threadgroup float* tg_sq,
    threadgroup float* tg_dot,
    threadgroup float* tg_eff_w,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    uint num_states = min(num_blocks + 1u, INK_MAX_RES_STATES);
    size_t d_sz = size_t(hidden_size);
    device const float* q_ptr = queries + size_t(q_idx) * d_sz;
    device const float* partial_row = partial + size_t(t_idx) * d_sz;
    size_t out_off = (size_t(q_idx) * size_t(seq_len) + size_t(t_idx)) * d_sz;
    device float* out_row = out + out_off;

    float inv_d = precise::divide(1.0f, float(hidden_size));
    float inv_sqrt_d = precise::divide(1.0f, precise::sqrt(float(hidden_size)));
    bool fast_f4 = ((align_flags & 1u) != 0u) && ((hidden_size & 3u) == 0u) && (hidden_size <= 3072u);

    if (fast_f4) {
        uint v4 = hidden_size >> 2u;
        device const float4* q4 = reinterpret_cast<device const float4*>(q_ptr);
        bool a0 = (tid < v4);
        bool a1 = (tid + 256u < v4);
        bool a2 = (tid + 512u < v4);
        float4 qv0 = a0 ? q4[tid] : float4(0.0f);
        float4 qv1 = a1 ? q4[tid + 256u] : float4(0.0f);
        float4 qv2 = a2 ? q4[tid + 512u] : float4(0.0f);

        // Single-pass register-cached path for num_states <= 3 (zero second read of blocks/partial!).
        float4 r0_0 = float4(0.0f), r0_1 = float4(0.0f), r0_2 = float4(0.0f);
        float4 r1_0 = float4(0.0f), r1_1 = float4(0.0f), r1_2 = float4(0.0f);
        float4 r2_0 = float4(0.0f), r2_1 = float4(0.0f), r2_2 = float4(0.0f);
        bool cache_regs = (num_states <= 3u);

        for (uint s = 0u; s < num_states; ++s) {
            device const float* src = (s < num_blocks)
                ? (blocks + size_t(s) * size_t(block_stride) + size_t(t_idx) * d_sz)
                : partial_row;
            device const float4* s4 = reinterpret_cast<device const float4*>(src);
            float4 sv0 = a0 ? s4[tid] : float4(0.0f);
            float4 sv1 = a1 ? s4[tid + 256u] : float4(0.0f);
            float4 sv2 = a2 ? s4[tid + 512u] : float4(0.0f);
            if (cache_regs) {
                if (s == 0u) { r0_0 = sv0; r0_1 = sv1; r0_2 = sv2; }
                else if (s == 1u) { r1_0 = sv0; r1_1 = sv1; r1_2 = sv2; }
                else { r2_0 = sv0; r2_1 = sv1; r2_2 = sv2; }
            }
            float sum_sq = dot(sv0, sv0) + dot(sv1, sv1) + dot(sv2, sv2);
            float dot_q = dot(sv0, qv0) + dot(sv1, qv1) + dot(sv2, qv2);
            float s_sq = simd_sum(sum_sq);
            float s_dq = simd_sum(dot_q);
            if (simd_lane == 0u) {
                tg_sq[s * 8u + simd_id] = s_sq;
                tg_dot[s * 8u + simd_id] = s_dq;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel simdgroup-0 softmax across all num_states <= 32 lanes (replaces serial tid==0 loop).
        if (simd_id == 0u) {
            bool active_s = (simd_lane < num_states);
            float inv_rms_s = 0.0f;
            float lg = -INFINITY;
            if (active_s) {
                uint base = simd_lane * 8u;
                float tot_sq = ((tg_sq[base] + tg_sq[base + 1u]) + (tg_sq[base + 2u] + tg_sq[base + 3u]))
                             + ((tg_sq[base + 4u] + tg_sq[base + 5u]) + (tg_sq[base + 6u] + tg_sq[base + 7u]));
                float tot_dq = ((tg_dot[base] + tg_dot[base + 1u]) + (tg_dot[base + 2u] + tg_dot[base + 3u]))
                             + ((tg_dot[base + 4u] + tg_dot[base + 5u]) + (tg_dot[base + 6u] + tg_dot[base + 7u]));
                inv_rms_s = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
                lg = (tot_dq * inv_rms_s) * inv_sqrt_d;
            }
            float max_l = simd_max(lg);
            float e = active_s ? ink_fast_exp(lg - max_l) : 0.0f;
            float inv_sum = precise::divide(1.0f, simd_sum(e));
            if (active_s) {
                float w_s = e * inv_sum;
                tg_eff_w[simd_lane] = (normalize_values != 0u) ? (w_s * inv_rms_s) : w_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float4 o2 = float4(0.0f);
        if (cache_regs) {
            float w0 = tg_eff_w[0];
            o0 = r0_0 * w0; o1 = r0_1 * w0; o2 = r0_2 * w0;
            if (num_states > 1u) {
                float w1 = tg_eff_w[1];
                o0 = fma(float4(w1), r1_0, o0);
                o1 = fma(float4(w1), r1_1, o1);
                o2 = fma(float4(w1), r1_2, o2);
            }
            if (num_states > 2u) {
                float w2 = tg_eff_w[2];
                o0 = fma(float4(w2), r2_0, o0);
                o1 = fma(float4(w2), r2_1, o1);
                o2 = fma(float4(w2), r2_2, o2);
            }
        } else {
            for (uint s = 0u; s < num_states; ++s) {
                float w_s = tg_eff_w[s];
                device const float* src = (s < num_blocks)
                    ? (blocks + size_t(s) * size_t(block_stride) + size_t(t_idx) * d_sz)
                    : partial_row;
                device const float4* s4 = reinterpret_cast<device const float4*>(src);
                if (a0) o0 = fma(float4(w_s), s4[tid], o0);
                if (a1) o1 = fma(float4(w_s), s4[tid + 256u], o1);
                if (a2) o2 = fma(float4(w_s), s4[tid + 512u], o2);
            }
        }

        device float4* out4 = reinterpret_cast<device float4*>(out_row);
        if (norm_mode == 0u) {
            if (a0) out4[tid] = o0;
            if (a1) out4[tid + 256u] = o1;
            if (a2) out4[tid + 512u] = o2;
        } else {
            if (norm_mode == 2u) {
                if (a0) out4[tid] = o0;
                if (a1) out4[tid + 256u] = o1;
                if (a2) out4[tid + 512u] = o2;
            }
            float out_sq = dot(o0, o0) + dot(o1, o1) + dot(o2, o2);
            float tot_sq = ink_tg_sum_256(out_sq, simd_lane, simd_id, tg_sq);
            float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
            if (norm_mode == 1u) {
                device const bfloat* nw = norm_w + size_t(shared_norm_w != 0u ? 0u : q_idx) * d_sz;
                device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(nw);
                if (a0) out4[tid] = o0 * inv_rms * float4(nw4[tid]);
                if (a1) out4[tid + 256u] = o1 * inv_rms * float4(nw4[tid + 256u]);
                if (a2) out4[tid + 512u] = o2 * inv_rms * float4(nw4[tid + 512u]);
            } else {
                device float4* n0_4 = reinterpret_cast<device float4*>(norm0_out + out_off);
                if (a0) n0_4[tid] = o0 * inv_rms;
                if (a1) n0_4[tid + 256u] = o1 * inv_rms;
                if (a2) n0_4[tid + 512u] = o2 * inv_rms;
            }
        }
        return;
    }

    // General fallback for hidden_size > 3072 or non-multiple-of-4.
    for (uint s = 0u; s < num_states; ++s) {
        device const float* src = (s < num_blocks)
            ? (blocks + size_t(s) * size_t(block_stride) + size_t(t_idx) * d_sz)
            : partial_row;
        float sum_sq = 0.0f;
        float dot_q = 0.0f;
        for (uint d = tid; d < hidden_size; d += 256u) {
            float v = src[d];
            sum_sq = fma(v, v, sum_sq);
            dot_q = fma(v, q_ptr[d], dot_q);
        }
        float s_sq = simd_sum(sum_sq);
        float s_dq = simd_sum(dot_q);
        if (simd_lane == 0u) {
            tg_sq[s * 8u + simd_id] = s_sq;
            tg_dot[s * 8u + simd_id] = s_dq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = -INFINITY;
        for (uint s = 0u; s < num_states; ++s) {
            uint base = s * 8u;
            float tot_sq = ((tg_sq[base] + tg_sq[base + 1u]) + (tg_sq[base + 2u] + tg_sq[base + 3u]))
                         + ((tg_sq[base + 4u] + tg_sq[base + 5u]) + (tg_sq[base + 6u] + tg_sq[base + 7u]));
            float tot_dq = ((tg_dot[base] + tg_dot[base + 1u]) + (tg_dot[base + 2u] + tg_dot[base + 3u]))
                         + ((tg_dot[base + 4u] + tg_dot[base + 5u]) + (tg_dot[base + 6u] + tg_dot[base + 7u]));
            float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
            float lg = (tot_dq * inv_rms) * inv_sqrt_d;
            tg_sq[base] = inv_rms;
            tg_dot[base] = lg;
            max_l = max(max_l, lg);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < num_states; ++s) {
            float e = precise::exp(tg_dot[s * 8u] - max_l);
            tg_eff_w[s] = e;
            sum_e += e;
        }
        float inv_sum = precise::divide(1.0f, sum_e);
        for (uint s = 0u; s < num_states; ++s) {
            float w_s = tg_eff_w[s] * inv_sum;
            tg_eff_w[s] = (normalize_values != 0u) ? (w_s * tg_sq[s * 8u]) : w_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_sq = 0.0f;
    for (uint d = tid; d < hidden_size; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < num_states; ++s) {
            device const float* src = (s < num_blocks)
                ? (blocks + size_t(s) * size_t(block_stride) + size_t(t_idx) * d_sz)
                : partial_row;
            acc = fma(tg_eff_w[s], src[d], acc);
        }
        out_row[d] = acc;
        out_sq = fma(acc, acc, out_sq);
    }
    if (norm_mode == 1u) {
        float tot_sq = ink_tg_sum_256(out_sq, simd_lane, simd_id, tg_sq);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
        device const bfloat* nw = norm_w + size_t(shared_norm_w != 0u ? 0u : q_idx) * d_sz;
        for (uint d = tid; d < hidden_size; d += 256u) {
            out_row[d] = out_row[d] * inv_rms * float(nw[d]);
        }
    } else if (norm_mode == 2u) {
        float tot_sq = ink_tg_sum_256(out_sq, simd_lane, simd_id, tg_sq);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
        device float* n0_row = norm0_out + out_off;
        for (uint d = tid; d < hidden_size; d += 256u) {
            n0_row[d] = out_row[d] * inv_rms;
        }
    }
}

// Shared bank_mix core (3-barrier zero-tg_tmp float4 fast path for D <= 3072).
static inline void ink_do_bank_mix_f32(
    device const float* bank,
    device const float* msg_queries,
    device float* messages,
    device float* norm0_messages,
    uint n_core_in,
    uint m,
    uint t,
    uint seq_len,
    uint hidden_size,
    uint bank_stride,
    float eps,
    uint align_flags,
    threadgroup float* tg_dot,
    threadgroup float* tg_weights,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    uint n_core = min(n_core_in, INK_MAX_RES_STATES);
    size_t d_sz = size_t(hidden_size);
    device const float* q_ptr = msg_queries + size_t(m) * d_sz;
    size_t out_off = (size_t(m) * size_t(seq_len) + size_t(t)) * d_sz;
    device float* msg_row = messages + out_off;
    device float* norm_row = norm0_messages + out_off;

    float inv_d = precise::divide(1.0f, float(hidden_size));
    float inv_sqrt_d = precise::divide(1.0f, precise::sqrt(float(hidden_size)));
    bool fast_f4 = ((align_flags & 1u) != 0u) && ((hidden_size & 3u) == 0u) && (hidden_size <= 3072u);

    if (fast_f4) {
        uint v4 = hidden_size >> 2u;
        device const float4* q4 = reinterpret_cast<device const float4*>(q_ptr);
        bool a0 = (tid < v4);
        bool a1 = (tid + 256u < v4);
        bool a2 = (tid + 512u < v4);
        float4 qv0 = a0 ? q4[tid] : float4(0.0f);
        float4 qv1 = a1 ? q4[tid + 256u] : float4(0.0f);
        float4 qv2 = a2 ? q4[tid + 512u] : float4(0.0f);

        float4 r0_0 = float4(0.0f), r0_1 = float4(0.0f), r0_2 = float4(0.0f);
        float4 r1_0 = float4(0.0f), r1_1 = float4(0.0f), r1_2 = float4(0.0f);
        float4 r2_0 = float4(0.0f), r2_1 = float4(0.0f), r2_2 = float4(0.0f);
        bool cache_regs = (n_core <= 3u);

        for (uint c = 0u; c < n_core; ++c) {
            device const float* b_row = bank + size_t(c) * size_t(bank_stride) + size_t(t) * d_sz;
            device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
            float4 bv0 = a0 ? b4[tid] : float4(0.0f);
            float4 bv1 = a1 ? b4[tid + 256u] : float4(0.0f);
            float4 bv2 = a2 ? b4[tid + 512u] : float4(0.0f);
            if (cache_regs) {
                if (c == 0u) { r0_0 = bv0; r0_1 = bv1; r0_2 = bv2; }
                else if (c == 1u) { r1_0 = bv0; r1_1 = bv1; r1_2 = bv2; }
                else { r2_0 = bv0; r2_1 = bv1; r2_2 = bv2; }
            }
            float s_dq = simd_sum(dot(bv0, qv0) + dot(bv1, qv1) + dot(bv2, qv2));
            if (simd_lane == 0u) {
                tg_dot[c * 8u + simd_id] = s_dq;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            bool active_c = (simd_lane < n_core);
            float lg = -INFINITY;
            if (active_c) {
                uint base = simd_lane * 8u;
                float tot = ((tg_dot[base] + tg_dot[base + 1u]) + (tg_dot[base + 2u] + tg_dot[base + 3u]))
                          + ((tg_dot[base + 4u] + tg_dot[base + 5u]) + (tg_dot[base + 6u] + tg_dot[base + 7u]));
                lg = tot * inv_sqrt_d;
            }
            float max_l = simd_max(lg);
            float e = active_c ? ink_fast_exp(lg - max_l) : 0.0f;
            float inv_sum = precise::divide(1.0f, simd_sum(e));
            if (active_c) {
                tg_weights[simd_lane] = e * inv_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float4 o2 = float4(0.0f);
        if (cache_regs) {
            float w0 = tg_weights[0];
            o0 = r0_0 * w0; o1 = r0_1 * w0; o2 = r0_2 * w0;
            if (n_core > 1u) {
                float w1 = tg_weights[1];
                o0 = fma(float4(w1), r1_0, o0);
                o1 = fma(float4(w1), r1_1, o1);
                o2 = fma(float4(w1), r1_2, o2);
            }
            if (n_core > 2u) {
                float w2 = tg_weights[2];
                o0 = fma(float4(w2), r2_0, o0);
                o1 = fma(float4(w2), r2_1, o1);
                o2 = fma(float4(w2), r2_2, o2);
            }
        } else {
            for (uint c = 0u; c < n_core; ++c) {
                float w_c = tg_weights[c];
                device const float* b_row = bank + size_t(c) * size_t(bank_stride) + size_t(t) * d_sz;
                device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
                if (a0) o0 = fma(float4(w_c), b4[tid], o0);
                if (a1) o1 = fma(float4(w_c), b4[tid + 256u], o1);
                if (a2) o2 = fma(float4(w_c), b4[tid + 512u], o2);
            }
        }

        device float4* msg4 = reinterpret_cast<device float4*>(msg_row);
        device float4* norm4 = reinterpret_cast<device float4*>(norm_row);
        if (a0) msg4[tid] = o0;
        if (a1) msg4[tid + 256u] = o1;
        if (a2) msg4[tid + 512u] = o2;

        float sum_sq = dot(o0, o0) + dot(o1, o1) + dot(o2, o2);
        float tot_sq = ink_tg_sum_256(sum_sq, simd_lane, simd_id, tg_dot);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
        if (a0) norm4[tid] = o0 * inv_rms;
        if (a1) norm4[tid + 256u] = o1 * inv_rms;
        if (a2) norm4[tid + 512u] = o2 * inv_rms;
        return;
    }

    for (uint c = 0u; c < n_core; ++c) {
        device const float* b_row = bank + size_t(c) * size_t(bank_stride) + size_t(t) * d_sz;
        float dot_q = 0.0f;
        for (uint d = tid; d < hidden_size; d += 256u) {
            dot_q = fma(b_row[d], q_ptr[d], dot_q);
        }
        float s_dq = simd_sum(dot_q);
        if (simd_lane == 0u) {
            tg_dot[c * 8u + simd_id] = s_dq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = -INFINITY;
        for (uint c = 0u; c < n_core; ++c) {
            uint base = c * 8u;
            float tot = ((tg_dot[base] + tg_dot[base + 1u]) + (tg_dot[base + 2u] + tg_dot[base + 3u]))
                      + ((tg_dot[base + 4u] + tg_dot[base + 5u]) + (tg_dot[base + 6u] + tg_dot[base + 7u]));
            float lg = tot * inv_sqrt_d;
            tg_dot[base] = lg;
            max_l = max(max_l, lg);
        }
        float sum_e = 0.0f;
        for (uint c = 0u; c < n_core; ++c) {
            float e = precise::exp(tg_dot[c * 8u] - max_l);
            tg_weights[c] = e;
            sum_e += e;
        }
        float inv_sum = precise::divide(1.0f, sum_e);
        for (uint c = 0u; c < n_core; ++c) {
            tg_weights[c] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_sq = 0.0f;
    for (uint d = tid; d < hidden_size; d += 256u) {
        float acc = 0.0f;
        for (uint c = 0u; c < n_core; ++c) {
            device const float* b_row = bank + size_t(c) * size_t(bank_stride) + size_t(t) * d_sz;
            acc = fma(tg_weights[c], b_row[d], acc);
        }
        msg_row[d] = acc;
        sum_sq = fma(acc, acc, sum_sq);
    }
    float tot_sq = ink_tg_sum_256(sum_sq, simd_lane, simd_id, tg_dot);
    float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + eps));
    for (uint d = tid; d < hidden_size; d += 256u) {
        norm_row[d] = msg_row[d] * inv_rms;
    }
}

// Dispatch: groups = (num_queries, seq_len, 1), tg = (256, 1, 1).
kernel void inkling2_attn_res_f32(
    device const float* blocks [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device const bfloat* norm_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* norm0_out [[buffer(5)]],
    constant Inkling2AttnResParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tg_pos.x >= p.num_queries || tg_pos.y >= p.seq_len) {
        return;
    }
    threadgroup float tg_sq[INK_MAX_RES_STATES * 8u];
    threadgroup float tg_dot[INK_MAX_RES_STATES * 8u];
    threadgroup float tg_eff_w[INK_MAX_RES_STATES];
    ink_do_attn_res_f32(
        blocks, partial, queries, norm_w, out, norm0_out,
        p.num_blocks, tg_pos.x, tg_pos.y, p.seq_len, p.hidden_size, p.block_stride,
        p.eps, p.normalize_values, p.norm_mode, p.shared_norm_w, p.align_flags,
        tg_sq, tg_dot, tg_eff_w, tid, simd_lane, simd_id
    );
}

struct Inkling2BankBuildParams {
    uint n_core;
    uint seq_len;
    uint hidden_size;
    uint core_stride;
    float eps;
    uint align_flags; // bit 0: core_states/bank offsets & core_stride 16B aligned
};

// Normalize core_states[c, t, d] -> bank[c, t, d] via weight-free RMSNorm_0.
// Dispatch: groups = (n_core, seq_len, 1), tg = (256, 1, 1).
kernel void inkling2_bank_build_f32(
    device const float* core_states [[buffer(0)]],
    device float* bank [[buffer(1)]],
    constant Inkling2BankBuildParams& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint c = tg_pos.x;
    uint t = tg_pos.y;
    if (c >= p.n_core || t >= p.seq_len) {
        return;
    }
    size_t off = size_t(c) * size_t(p.core_stride) + size_t(t) * size_t(p.hidden_size);
    device const float* src = core_states + off;
    device float* dst = bank + off;

    threadgroup float tg_sg[8];
    float inv_d = precise::divide(1.0f, float(p.hidden_size));
    if (((p.align_flags & 1u) != 0u) && ((p.hidden_size & 3u) == 0u) && (p.hidden_size <= 3072u)) {
        uint v4 = p.hidden_size >> 2u;
        device const float4* s4 = reinterpret_cast<device const float4*>(src);
        device float4* d4 = reinterpret_cast<device float4*>(dst);
        bool a0 = (tid < v4);
        bool a1 = (tid + 256u < v4);
        bool a2 = (tid + 512u < v4);
        float4 sv0 = a0 ? s4[tid] : float4(0.0f);
        float4 sv1 = a1 ? s4[tid + 256u] : float4(0.0f);
        float4 sv2 = a2 ? s4[tid + 512u] : float4(0.0f);
        float tot_sq = ink_tg_sum_256(dot(sv0, sv0) + dot(sv1, sv1) + dot(sv2, sv2), simd_lane, simd_id, tg_sg);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + p.eps));
        if (a0) d4[tid] = sv0 * inv_rms;
        if (a1) d4[tid + 256u] = sv1 * inv_rms;
        if (a2) d4[tid + 512u] = sv2 * inv_rms;
    } else {
        float sum_sq = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float v = src[d];
            sum_sq = fma(v, v, sum_sq);
        }
        float tot_sq = ink_tg_sum_256(sum_sq, simd_lane, simd_id, tg_sg);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + p.eps));
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            dst[d] = src[d] * inv_rms;
        }
    }
}

struct Inkling2BankMixParams {
    uint n_core;
    uint num_messages; // 4
    uint seq_len;
    uint hidden_size;
    uint bank_stride;
    float eps;
    uint align_flags; // bit 0: all F32 offsets & bank_stride 16B aligned
    uint _pad;
};

// Compute messages[m, t, d] and norm0_messages[m, t, d] from pre-normalized bank[c, t, d].
// Dispatch: groups = (num_messages, seq_len, 1), tg = (256, 1, 1).
kernel void inkling2_bank_mix_f32(
    device const float* bank [[buffer(0)]],
    device const float* msg_queries [[buffer(1)]],
    device float* messages [[buffer(2)]],
    device float* norm0_messages [[buffer(3)]],
    constant Inkling2BankMixParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tg_pos.x >= p.num_messages || tg_pos.y >= p.seq_len) {
        return;
    }
    threadgroup float tg_dot[INK_MAX_RES_STATES * 8u];
    threadgroup float tg_weights[INK_MAX_RES_STATES];
    ink_do_bank_mix_f32(
        bank, msg_queries, messages, norm0_messages,
        p.n_core, tg_pos.x, tg_pos.y, p.seq_len, p.hidden_size, p.bank_stride, p.eps, p.align_flags,
        tg_dot, tg_weights, tid, simd_lane, simd_id
    );
}

struct Inkling2BankMixAttnResParams {
    uint n_bank;
    uint num_messages; // 4
    uint num_blocks;
    uint num_queries;  // 1 or 3
    uint seq_len;
    uint hidden_size;
    uint stride_elems;
    float eps;
    uint normalize_values;
    uint norm_mode;
    uint shared_norm_w;
    uint align_flags; // bit 0: bank_mix 16B aligned; bit 1: attn_res 16B/8B aligned
};

// Fused parallel bank_mix + AttentionResidual in ONE dispatch (`groups = (4 + nq, seq_len, 1)`).
// Eliminates 24 dispatches + 24 serial GPU barriers on core passes 1 & 2.
kernel void inkling2_bank_mix_attn_res_f32(
    device const float* bank [[buffer(0)]],
    device const float* msg_queries [[buffer(1)]],
    device float* messages [[buffer(2)]],
    device float* norm0_messages [[buffer(3)]],
    device const float* blocks [[buffer(4)]],
    device const float* partial [[buffer(5)]],
    device const float* attn_queries [[buffer(6)]],
    device const bfloat* norm_w [[buffer(7)]],
    device float* mixed_out [[buffer(8)]],
    device float* norm0_mixed_out [[buffer(9)]],
    constant Inkling2BankMixAttnResParams& p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tg_pos.y >= p.seq_len) {
        return;
    }
    threadgroup float tg_sq[INK_MAX_RES_STATES * 8u];
    threadgroup float tg_dot[INK_MAX_RES_STATES * 8u];
    threadgroup float tg_w[INK_MAX_RES_STATES];
    if (tg_pos.x < p.num_messages) {
        ink_do_bank_mix_f32(
            bank, msg_queries, messages, norm0_messages,
            p.n_bank, tg_pos.x, tg_pos.y, p.seq_len, p.hidden_size, p.stride_elems, p.eps,
            p.align_flags & 1u, tg_dot, tg_w, tid, simd_lane, simd_id
        );
    } else {
        uint q_idx = tg_pos.x - p.num_messages;
        if (q_idx < p.num_queries) {
            ink_do_attn_res_f32(
                blocks, partial, attn_queries, norm_w, mixed_out, norm0_mixed_out,
                p.num_blocks, q_idx, tg_pos.y, p.seq_len, p.hidden_size, p.stride_elems,
                p.eps, p.normalize_values, p.norm_mode, p.shared_norm_w, (p.align_flags >> 1u) & 1u,
                tg_sq, tg_dot, tg_w, tid, simd_lane, simd_id
            );
        }
    }
}

struct Inkling2CtlParams {
    uint num_ctls;          // 1 (mlp) or 3 (attn, k, v)
    uint seq_len;           // >= 1
    uint gate_rank;         // R (e.g. 64 or 16)
    uint hidden_size;       // D (e.g. 2304 or 128)
    uint part_is_broadcast; // 1 = all ctls share part[0, t, :], 0 = per-ctl part[c, t, :]
    uint msg_offset_stream; // 0 for (attn, k, v), 3 for mlp
    uint align_flags;       // bit 0: vec8_fast (D or R multiple of 8 + 16B aligned)
    uint _pad;
};

// High-occupancy MessageController down projection (4-way split-K across 128 threads/TG):
//   ctl_hidden[c, t, r] = dot(norm_part, down_w[c, r, 0..D]) + dot(norm_msg, down_w[c, r, D..2D])
// Dispatch: groups = (gate_rank, num_ctls, seq_len), tg = (128, 1, 1).
kernel void inkling2_ctl_down_bf16(
    device const float* norm_part [[buffer(0)]],
    device const float* norm_msg [[buffer(1)]],
    device const bfloat* down_w [[buffer(2)]],
    device float* ctl_hidden [[buffer(3)]],
    constant Inkling2CtlParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint r = tg_pos.x;
    uint c = tg_pos.y;
    uint t = tg_pos.z;
    if (r >= p.gate_rank || c >= p.num_ctls || t >= p.seq_len) {
        return;
    }

    size_t d_sz = size_t(p.hidden_size);
    uint p_stream = (p.part_is_broadcast != 0u) ? 0u : c;
    uint m_stream = p.msg_offset_stream + c;
    device const float* xp = norm_part + (size_t(p_stream) * size_t(p.seq_len) + size_t(t)) * d_sz;
    device const float* xm = norm_msg + (size_t(m_stream) * size_t(p.seq_len) + size_t(t)) * d_sz;
    device const bfloat* w_row = down_w + (size_t(c) * size_t(p.gate_rank) + size_t(r)) * (2ul * d_sz);

    bool vec8_fast = (p.align_flags & 1u) != 0u;
    float acc = 0.0f;
    if (vec8_fast) {
        uint vec8 = p.hidden_size >> 3u;
        device const uint4* u0 = reinterpret_cast<device const uint4*>(w_row);
        device const uint4* u1 = reinterpret_cast<device const uint4*>(w_row + d_sz);
        device const float4* xp4 = reinterpret_cast<device const float4*>(xp);
        device const float4* xm4 = reinterpret_cast<device const float4*>(xm);
        float4 a = float4(0.0f);
        for (uint i = tid; i < vec8; i += 128u) {
            float4 lo, hi;
            ink_unpack_bf16x8(u0[i], lo, hi);
            a = fma(lo, xp4[i * 2u], a);
            a = fma(hi, xp4[i * 2u + 1u], a);
            ink_unpack_bf16x8(u1[i], lo, hi);
            a = fma(lo, xm4[i * 2u], a);
            a = fma(hi, xm4[i * 2u + 1u], a);
        }
        acc = ink_hsum4(a);
    } else {
        device const bfloat* w_msg = w_row + d_sz;
        for (uint d = tid; d < p.hidden_size; d += 128u) {
            acc = fma(float(w_row[d]), xp[d], acc);
            acc = fma(float(w_msg[d]), xm[d], acc);
        }
    }

    threadgroup float tg_sg[4];
    float s = simd_sum(acc);
    if (simd_lane == 0u) {
        tg_sg[simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ctl_hidden[(size_t(c) * size_t(p.seq_len) + size_t(t)) * size_t(p.gate_rank) + size_t(r)] =
            (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
    }
}

// Coalesced 8-lane-per-channel MessageController apply:
//   8 lanes load 8 * uint4 = 128 bytes contiguously per channel (exact for rank=64!).
// Dispatch: groups = (ceil(hidden_size / 16), num_ctls, seq_len), tg = (128, 1, 1).
kernel void inkling2_ctl_apply_bf16(
    device const float* part [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const float* ctl_hidden [[buffer(2)]],
    device const bfloat* forget_w [[buffer(3)]],
    device const bfloat* gain_w [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Inkling2CtlParams& p [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tg_pos.y;
    uint t = tg_pos.z;
    if (c >= p.num_ctls || t >= p.seq_len) {
        return;
    }

    device const float* h_ptr =
        ctl_hidden + (size_t(c) * size_t(p.seq_len) + size_t(t)) * size_t(p.gate_rank);
    threadgroup float h_s[INK_CTL_MAX_RANK];
    bool use_tg_h = (p.gate_rank <= INK_CTL_MAX_RANK);
    if (use_tg_h) {
        for (uint r = tid; r < p.gate_rank; r += 128u) {
            h_s[r] = h_ptr[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = tid >> 3u;
    uint slane = tid & 7u;
    uint d = tg_pos.x * 16u + sub;
    if (d >= p.hidden_size) {
        return;
    }

    size_t r_sz = size_t(p.gate_rank);
    size_t w_off = (size_t(c) * size_t(p.hidden_size) + size_t(d)) * r_sz;
    device const bfloat* fw = forget_w + w_off;
    device const bfloat* gw = gain_w + w_off;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    if (use_tg_h && ((p.align_flags & 1u) != 0u)) {
        uint vec8 = p.gate_rank >> 3u;
        device const uint4* fw_u4 = reinterpret_cast<device const uint4*>(fw);
        device const uint4* gw_u4 = reinterpret_cast<device const uint4*>(gw);
        float4 fa = float4(0.0f);
        float4 ga = float4(0.0f);
        for (uint i = slane; i < vec8; i += 8u) {
            uint r0 = i * 8u;
            float4 h0 = float4(h_s[r0], h_s[r0 + 1u], h_s[r0 + 2u], h_s[r0 + 3u]);
            float4 h1 = float4(h_s[r0 + 4u], h_s[r0 + 5u], h_s[r0 + 6u], h_s[r0 + 7u]);
            float4 lo, hi;
            ink_unpack_bf16x8(fw_u4[i], lo, hi);
            fa = fma(lo, h0, fa);
            fa = fma(hi, h1, fa);
            ink_unpack_bf16x8(gw_u4[i], lo, hi);
            ga = fma(lo, h0, ga);
            ga = fma(hi, h1, ga);
        }
        f_acc = ink_hsum4(fa);
        g_acc = ink_hsum4(ga);
    } else {
        for (uint r = slane; r < p.gate_rank; r += 8u) {
            float hv = use_tg_h ? h_s[r] : h_ptr[r];
            f_acc = fma(float(fw[r]), hv, f_acc);
            g_acc = fma(float(gw[r]), hv, g_acc);
        }
    }

    f_acc = ink_quad8_sum(f_acc);
    g_acc = ink_quad8_sum(g_acc);

    if (slane == 0u) {
        size_t d_sz = size_t(p.hidden_size);
        uint p_stream = (p.part_is_broadcast != 0u) ? 0u : c;
        uint m_stream = p.msg_offset_stream + c;
        float pv = part[(size_t(p_stream) * size_t(p.seq_len) + size_t(t)) * d_sz + size_t(d)];
        float mv = msg[(size_t(m_stream) * size_t(p.seq_len) + size_t(t)) * d_sz + size_t(d)];
        out[(size_t(c) * size_t(p.seq_len) + size_t(t)) * d_sz + size_t(d)] =
            fma(1.0f - tanh(f_acc), pv, tanh(g_acc) * mv);
    }
}

struct Inkling2RmsNormMultiParams {
    uint num_streams; // 1 or 3
    uint seq_len;
    uint hidden_size;
    float eps;
    uint shared_w;    // 1 = all streams use w[0..D], 0 = stream c uses w[c*D .. (c+1)*D]
    uint align_flags; // bit 0: x/out 16B aligned & w 8B aligned
};

// Standard RMSNorm (NO +1.0 offset) with BF16 weights across 1 or 3 streams (float4 1-barrier fast path).
// Dispatch: groups = (num_streams, seq_len, 1), tg = (256, 1, 1).
kernel void inkling2_rmsnorm_multi_bf16(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Inkling2RmsNormMultiParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tg_pos.x;
    uint t = tg_pos.y;
    if (s >= p.num_streams || t >= p.seq_len) {
        return;
    }
    size_t d_sz = size_t(p.hidden_size);
    size_t row_off = (size_t(s) * size_t(p.seq_len) + size_t(t)) * d_sz;
    device const float* xr = x + row_off;
    device float* yr = out + row_off;
    device const bfloat* wr = w + size_t(p.shared_w != 0u ? 0u : s) * d_sz;

    threadgroup float tg_sg[8];
    float inv_d = precise::divide(1.0f, float(p.hidden_size));
    if (((p.align_flags & 1u) != 0u) && ((p.hidden_size & 3u) == 0u) && (p.hidden_size <= 3072u)) {
        uint v4 = p.hidden_size >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(xr);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wr);
        device float4* y4 = reinterpret_cast<device float4*>(yr);
        bool a0 = (tid < v4);
        bool a1 = (tid + 256u < v4);
        bool a2 = (tid + 512u < v4);
        float4 xv0 = a0 ? x4[tid] : float4(0.0f);
        float4 xv1 = a1 ? x4[tid + 256u] : float4(0.0f);
        float4 xv2 = a2 ? x4[tid + 512u] : float4(0.0f);
        float tot_sq = ink_tg_sum_256(dot(xv0, xv0) + dot(xv1, xv1) + dot(xv2, xv2), simd_lane, simd_id, tg_sg);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + p.eps));
        if (a0) y4[tid] = xv0 * inv_rms * float4(w4[tid]);
        if (a1) y4[tid + 256u] = xv1 * inv_rms * float4(w4[tid + 256u]);
        if (a2) y4[tid + 512u] = xv2 * inv_rms * float4(w4[tid + 512u]);
    } else {
        float sum_sq = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float v = xr[d];
            sum_sq = fma(v, v, sum_sq);
        }
        float tot_sq = ink_tg_sum_256(sum_sq, simd_lane, simd_id, tg_sg);
        float inv_rms = precise::divide(1.0f, precise::sqrt(tot_sq * inv_d + p.eps));
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            yr[d] = xr[d] * inv_rms * float(wr[d]);
        }
    }
}

// ============================================================================
// 2. Multi-Input Decode Attention Projections + Fused O-Proj & ShortConv
// ============================================================================

struct Inkling2Multi3QmvParams {
    uint r0;
    uint r1;
    uint r2;
    uint cols;
    uint tg0;
    uint tg1;
    uint group_shift;
    uint scale_dtype;
    uint align_flags; // bit 0: all x 16B aligned, bit 1: w aligned, bit 2: sb aligned
    uint _pad;
};

// Half-simdgroup (16-lane) single-dispatch decode GEMV across 3 stacked affine-4bit segments:
//   16 rows per 128-thread TG; 144 / 16 = 9 exact iters for hidden=2304.
// Dispatch: groups = (tg0 + tg1 + tg2, 1, 1), tg = (128, 1, 1).
kernel void inkling2_qmv_multi3_affine4(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]],
    device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant Inkling2Multi3QmvParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint seg_start;
    uint seg_end;
    uint local_tg;
    device const float* x;
    if (tg_id < p.tg0) {
        seg_start = 0u;
        seg_end = p.r0;
        local_tg = tg_id;
        x = x0;
    } else if (tg_id < p.tg0 + p.tg1) {
        seg_start = p.r0;
        seg_end = p.r0 + p.r1;
        local_tg = tg_id - p.tg0;
        x = x1;
    } else {
        seg_start = p.r0 + p.r1;
        seg_end = p.r0 + p.r1 + p.r2;
        local_tg = tg_id - p.tg0 - p.tg1;
        x = x2;
    }

    uint half_id = simd_lane >> 4u;
    uint hlane = simd_lane & 15u;
    uint row0 = seg_start + local_tg * 16u + (simd_id * 2u + half_id) * 2u;
    if (row0 >= seg_end) {
        return;
    }
    bool fast = ((p.align_flags & 7u) == 7u);
    if (row0 + 1u < seg_end) {
        float a0, a1;
        if (fast) {
            ink_qdot_2row_strided<INK_QFMT_AFFINE4, true, 16u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, hlane, a0, a1
            );
        } else {
            ink_qdot_2row_strided<INK_QFMT_AFFINE4, false, 16u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, hlane, a0, a1
            );
        }
        float v0 = ink_half16_sum(a0);
        float v1 = ink_half16_sum(a1);
        if (hlane == 0u) {
            y[row0] = v0;
            y[row0 + 1u] = v1;
        }
    } else {
        float a0 = fast
            ? ink_qdot_1row_strided<INK_QFMT_AFFINE4, true, 16u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, hlane
            )
            : ink_qdot_1row_strided<INK_QFMT_AFFINE4, false, 16u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, hlane
            );
        float v0 = ink_half16_sum(a0);
        if (hlane == 0u) {
            y[row0] = v0;
        }
    }
}

// BF16 twin of `inkling2_qmv_multi3_affine4` (16 rows per 128-thread TG).
kernel void inkling2_gemv_multi3_bf16(
    device const bfloat* w [[buffer(0)]],
    device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]],
    device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Inkling2Multi3QmvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint seg_start;
    uint seg_end;
    uint local_tg;
    device const float* x;
    if (tg_id < p.tg0) {
        seg_start = 0u;
        seg_end = p.r0;
        local_tg = tg_id;
        x = x0;
    } else if (tg_id < p.tg0 + p.tg1) {
        seg_start = p.r0;
        seg_end = p.r0 + p.r1;
        local_tg = tg_id - p.tg0;
        x = x1;
    } else {
        seg_start = p.r0 + p.r1;
        seg_end = p.r0 + p.r1 + p.r2;
        local_tg = tg_id - p.tg0 - p.tg1;
        x = x2;
    }

    uint half_id = simd_lane >> 4u;
    uint hlane = simd_lane & 15u;
    uint row0 = seg_start + local_tg * 16u + (simd_id * 2u + half_id) * 2u;
    if (row0 >= seg_end) {
        return;
    }
    bool vec8_fast = (p.align_flags & 1u) != 0u;
    size_t cols_sz = size_t(p.cols);
    device const bfloat* w0 = w + size_t(row0) * cols_sz;
    if (row0 + 1u < seg_end) {
        float a0, a1;
        ink_bf16_dot_2row_partial<16u>(w0, w0 + cols_sz, x, p.cols, vec8_fast, hlane, a0, a1);
        float v0 = ink_half16_sum(a0);
        float v1 = ink_half16_sum(a1);
        if (hlane == 0u) {
            y[row0] = v0;
            y[row0 + 1u] = v1;
        }
    } else {
        float v0 = ink_half16_sum(ink_bf16_dot_1row_partial<16u>(w0, x, p.cols, vec8_fast, hlane));
        if (hlane == 0u) {
            y[row0] = v0;
        }
    }
}

struct Inkling2OProjSconvParams {
    uint rows;         // hidden_size (2304)
    uint cols;         // q_dim (3072)
    uint group_shift;
    uint scale_dtype;
    uint align_flags;
    uint has_residual; // 1 = add residual (non-block-boundary), 0 = block boundary
    uint copy_mode;    // 0 = none, 1 = copy residual -> copy_dst (block boundary)
    uint _pad;
};

// Fused decode o_proj (Affine4, full 32-lane simdgroup: 8 rows/TG -> 288 TGs, zero LSU replay)
// + parallel 2-lane static K=4 attn_sconv + block push.
// Dispatch: groups = (ceil(rows / 8), 1, 1), tg = (128, 1, 1).
kernel void inkling2_o_proj_sconv_affine4(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const bfloat* sconv_w [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    device float* conv_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    device float* copy_dst [[buffer(8)]],
    constant Inkling2OProjSconvParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= p.rows) {
        return;
    }
    bool fast = ((p.align_flags & 7u) == 7u);
    if (row0 + 1u < p.rows) {
        float a0, a1;
        if (fast) {
            ink_qdot_2row_strided<INK_QFMT_AFFINE4, true, 32u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane, a0, a1
            );
        } else {
            ink_qdot_2row_strided<INK_QFMT_AFFINE4, false, 32u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane, a0, a1
            );
        }
        float v0 = simd_sum(a0);
        float v1 = simd_sum(a1);
        if (simd_lane == 0u) {
            ink_apply_static_sconv_channel(
                row0, p.rows, v0, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        } else if (simd_lane == 1u) {
            ink_apply_static_sconv_channel(
                row0 + 1u, p.rows, v1, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        }
    } else {
        float a0 = fast
            ? ink_qdot_1row_strided<INK_QFMT_AFFINE4, true, 32u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane
            )
            : ink_qdot_1row_strided<INK_QFMT_AFFINE4, false, 32u>(
                w, scales, biases, x, row0, p.cols, p.group_shift, p.scale_dtype, simd_lane
            );
        float v0 = simd_sum(a0);
        if (simd_lane == 0u) {
            ink_apply_static_sconv_channel(
                row0, p.rows, v0, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        }
    }
}

// BF16 twin of full 32-lane `inkling2_o_proj_sconv_affine4`.
// Dispatch: groups = (ceil(rows / 8), 1, 1), tg = (128, 1, 1).
kernel void inkling2_o_proj_sconv_bf16(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const bfloat* sconv_w [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* copy_dst [[buffer(6)]],
    constant Inkling2OProjSconvParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= p.rows) {
        return;
    }
    bool vec8_fast = (p.align_flags & 1u) != 0u;
    size_t cols_sz = size_t(p.cols);
    device const bfloat* w0 = w + size_t(row0) * cols_sz;
    if (row0 + 1u < p.rows) {
        float a0, a1;
        ink_bf16_dot_2row_partial<32u>(w0, w0 + cols_sz, x, p.cols, vec8_fast, simd_lane, a0, a1);
        float v0 = simd_sum(a0);
        float v1 = simd_sum(a1);
        if (simd_lane == 0u) {
            ink_apply_static_sconv_channel(
                row0, p.rows, v0, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        } else if (simd_lane == 1u) {
            ink_apply_static_sconv_channel(
                row0 + 1u, p.rows, v1, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        }
    } else {
        float v0 = simd_sum(ink_bf16_dot_1row_partial<32u>(w0, x, p.cols, vec8_fast, simd_lane));
        if (simd_lane == 0u) {
            ink_apply_static_sconv_channel(
                row0, p.rows, v0, sconv_w, residual, conv_state, out, copy_dst, p.has_residual, p.copy_mode
            );
        }
    }
}

// ============================================================================
// 3. ShortConvolution (Static & Dynamic, K=4) + Head Prep & KV Ring Append
// ============================================================================

struct Inkling2ShortConvParams {
    uint seq_len;
    uint channels;
    uint num_heads;    // used only when is_dynamic == 1
    uint head_dim;     // channels / num_heads when is_dynamic == 1
    uint is_dynamic;   // 0 = static ShortConv (/ sqrt(5)), 1 = DynamicShortConv (/ 3.0)
    uint has_residual; // 1 = add residual[t, c]
    uint copy_mode;    // 0 = none, 1 = copy residual_in[t, c] -> copy_dst, 2 = copy out[t, c] -> copy_dst
    uint _pad;
};

// General K=4 causal short convolution (static or dynamic) for seq_len >= 1.
// One thread exclusively owns channel `c` across all `t = 0..seq_len`, keeping
// the 3-tap rolling state in registers (zero allocas, zero races).
// Dispatch: groups = (ceil(channels / 256), 1, 1), tg = (256, 1, 1).
kernel void inkling2_sconv_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],       // static: [C, 4]; dynamic: [4, C]
    device const float* dyn_weights [[buffer(2)]],   // dynamic: [seq_len, num_heads, 4]
    device const float* residual [[buffer(3)]],      // optional [seq_len, C]
    device float* conv_state [[buffer(4)]],          // [3, C] (in-place updated)
    device float* out [[buffer(5)]],                 // [seq_len, C]
    device float* copy_dst [[buffer(6)]],            // optional [seq_len, C]
    constant Inkling2ShortConvParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.channels) {
        return;
    }

    size_t ch_sz = size_t(p.channels);
    float s0 = conv_state[size_t(c)];
    float s1 = conv_state[ch_sz + size_t(c)];
    float s2 = conv_state[2ul * ch_sz + size_t(c)];

    if (p.is_dynamic == 0u) {
        float w0 = float(weight[size_t(c) * 4ul + 0ul]);
        float w1 = float(weight[size_t(c) * 4ul + 1ul]);
        float w2 = float(weight[size_t(c) * 4ul + 2ul]);
        float w3 = float(weight[size_t(c) * 4ul + 3ul]);
        const float inv_sqrt5 = 0.4472135954999579f;

        for (uint t = 0u; t < p.seq_len; ++t) {
            size_t idx = size_t(t) * ch_sz + size_t(c);
            float xt = x[idx];
            float conv = fma(s0, w0, fma(s1, w1, fma(s2, w2, xt * w3)));
            float y = (conv + xt) * inv_sqrt5;
            if (p.copy_mode == 1u) {
                copy_dst[idx] = residual[idx];
            }
            if (p.has_residual != 0u) {
                y += residual[idx];
            }
            out[idx] = y;
            if (p.copy_mode == 2u) {
                copy_dst[idx] = y;
            }
            s0 = s1;
            s1 = s2;
            s2 = xt;
        }
    } else {
        uint h = c / p.head_dim;
        float sw0 = float(weight[0ul * ch_sz + size_t(c)]); // lag 0 = current
        float sw1 = float(weight[1ul * ch_sz + size_t(c)]); // lag 1 = t-1 (s2)
        float sw2 = float(weight[2ul * ch_sz + size_t(c)]); // lag 2 = t-2 (s1)
        float sw3 = float(weight[3ul * ch_sz + size_t(c)]); // lag 3 = t-3 (s0)
        const float inv_3 = 1.0f / 3.0f;

        for (uint t = 0u; t < p.seq_len; ++t) {
            size_t idx = size_t(t) * ch_sz + size_t(c);
            size_t dw_off = (size_t(t) * size_t(p.num_heads) + size_t(h)) * 4ul;
            float xt = x[idx];
            float conv = fma(xt, sw0 + dyn_weights[dw_off],
                         fma(s2, sw1 + dyn_weights[dw_off + 1ul],
                         fma(s1, sw2 + dyn_weights[dw_off + 2ul],
                             s0 * (sw3 + dyn_weights[dw_off + 3ul]))));
            out[idx] = (conv + xt) * inv_3;
            s0 = s1;
            s1 = s2;
            s2 = xt;
        }
    }

    conv_state[size_t(c)] = s0;
    conv_state[ch_sz + size_t(c)] = s1;
    conv_state[2ul * ch_sz + size_t(c)] = s2;
}

struct Inkling2AttnPrepParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint d_rel;
    uint kv_stride;        // ring_cap (sliding) or max_seq (full)
    uint ring_mask;        // ring_cap - 1 (sliding, power-of-2) or 0 (linear full)
    uint is_dynamic;       // 0 = sliding static conv, 1 = full dynamic conv
    uint run_kv_sconv;     // 1 = fuse k/v sconv (decode seq_len==1), 0 = k/v already convolved
    uint k_in_off_elems;   // element offset of k inside qkv_buf
    uint v_in_off_elems;   // element offset of v inside qkv_buf
    uint r_in_off_elems;   // element offset of r inside qkv_buf
    uint kd_in_off_elems;  // element offset of k_sconv_dyn inside qkv_buf (when is_dynamic==1)
    uint vd_in_off_elems;  // element offset of v_sconv_dyn inside qkv_buf (when is_dynamic==1)
    float qk_clip;
    float rel_clip;
    float eps;
    float log_alpha;       // 0.0f for sliding, 0.1f for full
    float log_n_floor;     // >= 1.0f
};

// Fused Head Prep (Q L2-clip+scale+log_scale, R L2-clip+scale, K [sconv+]L2-clip+KV write,
// V [sconv+]RMSNorm0+KV write). Supports head_dim <= 256 with ZERO allocas!
// Dispatch: groups = (n_heads + 2 * n_kv, seq_len, 1), tg = (32, 1, 1).
template <typename KvT>
static inline void inkling2_attn_prep_kv_impl(
    device float* qkv_buf,
    device const bfloat* q_scale,
    device const bfloat* rel_scale,
    device const bfloat* k_conv_w,
    device const bfloat* v_conv_w,
    device float* k_conv_state,
    device float* v_conv_state,
    device KvT* k_cache,
    device KvT* v_cache,
    constant Inkling2AttnPrepParams& p,
    uint2 tg_pos,
    uint lane
) {
    uint g = tg_pos.x;
    uint t = tg_pos.y;
    if (t >= p.seq_len) {
        return;
    }

    uint pos = p.start_pos + t;
    uint hd = p.head_dim;

    if (g < p.n_heads) {
        // --- Q + R head ---
        uint h = g;
        size_t q_off = (size_t(t) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
        device float* q_ptr = qkv_buf + q_off;
        device const bfloat* qs_ptr = q_scale + size_t(h) * size_t(hd);

        // Explicit 8 scalar registers cover head_dim <= 256 (0 stack allocas).
        // Multiply by q_scale BEFORE computing L2 norm and clipping (matching Inkling-2 spec).
        float v0 = (lane < hd) ? (q_ptr[lane] * float(qs_ptr[lane])) : 0.0f;
        float v1 = (lane + 32u < hd) ? (q_ptr[lane + 32u] * float(qs_ptr[lane + 32u])) : 0.0f;
        float v2 = (lane + 64u < hd) ? (q_ptr[lane + 64u] * float(qs_ptr[lane + 64u])) : 0.0f;
        float v3 = (lane + 96u < hd) ? (q_ptr[lane + 96u] * float(qs_ptr[lane + 96u])) : 0.0f;
        float v4 = (lane + 128u < hd) ? (q_ptr[lane + 128u] * float(qs_ptr[lane + 128u])) : 0.0f;
        float v5 = (lane + 160u < hd) ? (q_ptr[lane + 160u] * float(qs_ptr[lane + 160u])) : 0.0f;
        float v6 = (lane + 192u < hd) ? (q_ptr[lane + 192u] * float(qs_ptr[lane + 192u])) : 0.0f;
        float v7 = (lane + 224u < hd) ? (q_ptr[lane + 224u] * float(qs_ptr[lane + 224u])) : 0.0f;

        float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
        if (hd > 128u) {
            sq = fma(v4, v4, fma(v5, v5, fma(v6, v6, fma(v7, v7, sq))));
        }
        float norm = precise::sqrt(simd_sum(sq));
        float clip_factor = (p.qk_clip > 0.0f)
            ? min(1.0f, precise::divide(p.qk_clip, norm + 1e-6f))
            : 1.0f;
        float log_mult = 1.0f;
        if (p.log_alpha > 0.0f) {
            float ratio = max(1.0f, precise::divide(float(pos + 1u), p.log_n_floor));
            log_mult = 1.0f + p.log_alpha * precise::log(ratio);
        }
        float total_q_scale = clip_factor * log_mult;

        if (lane < hd) q_ptr[lane] = v0 * total_q_scale;
        if (lane + 32u < hd) q_ptr[lane + 32u] = v1 * total_q_scale;
        if (lane + 64u < hd) q_ptr[lane + 64u] = v2 * total_q_scale;
        if (lane + 96u < hd) q_ptr[lane + 96u] = v3 * total_q_scale;
        if (hd > 128u) {
            if (lane + 128u < hd) q_ptr[lane + 128u] = v4 * total_q_scale;
            if (lane + 160u < hd) q_ptr[lane + 160u] = v5 * total_q_scale;
            if (lane + 192u < hd) q_ptr[lane + 192u] = v6 * total_q_scale;
            if (lane + 224u < hd) q_ptr[lane + 224u] = v7 * total_q_scale;
        }

        // R head (d_rel typically 16 <= 32). Scale by rel_scale BEFORE L2 clip, then apply full-layer log_mult!
        size_t r_off = size_t(p.r_in_off_elems) + (size_t(t) * size_t(p.n_heads) + size_t(h)) * size_t(p.d_rel);
        device float* r_ptr = qkv_buf + r_off;
        device const bfloat* rs_ptr = rel_scale + size_t(h) * size_t(p.d_rel);
        if (p.d_rel <= 32u) {
            float rv = (lane < p.d_rel) ? (r_ptr[lane] * float(rs_ptr[lane])) : 0.0f;
            float rnorm = precise::sqrt(simd_sum(rv * rv));
            float rclip = (p.rel_clip > 0.0f)
                ? min(1.0f, precise::divide(p.rel_clip, rnorm + 1e-6f))
                : 1.0f;
            if (lane < p.d_rel) {
                r_ptr[lane] = rv * (rclip * log_mult);
            }
        } else {
            float rsq = 0.0f;
            for (uint d = lane; d < p.d_rel; d += 32u) {
                float rv = r_ptr[d] * float(rs_ptr[d]);
                rsq = fma(rv, rv, rsq);
            }
            float rnorm = precise::sqrt(simd_sum(rsq));
            float rclip = (p.rel_clip > 0.0f)
                ? min(1.0f, precise::divide(p.rel_clip, rnorm + 1e-6f))
                : 1.0f;
            float total_r_scale = rclip * log_mult;
            for (uint d = lane; d < p.d_rel; d += 32u) {
                r_ptr[d] = (r_ptr[d] * float(rs_ptr[d])) * total_r_scale;
            }
        }
        return;
    }

    uint slot = (p.ring_mask != 0u) ? (pos & p.ring_mask) : pos;
    uint kv_channels = p.n_kv * hd;
    size_t kv_ch_sz = size_t(kv_channels);

    if (g < p.n_heads + p.n_kv) {
        // --- K head: optional sconv + L2-clip + KV write ---
        uint kv_h = g - p.n_heads;
        size_t k_off = size_t(p.k_in_off_elems) + (size_t(t) * size_t(p.n_kv) + size_t(kv_h)) * size_t(hd);
        device const float* k_src = qkv_buf + k_off;
        uint ch_base = kv_h * hd;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

        if (p.run_kv_sconv != 0u) {
            if (p.is_dynamic == 0u) {
                const float inv_sqrt5 = 0.4472135954999579f;
                #define DO_STATIC_SCONV(D_OFF, OUT_VAR) \
                    if (lane + (D_OFF) < hd) { \
                        uint d = lane + (D_OFF); \
                        size_t c = size_t(ch_base + d); \
                        float xt = k_src[d]; \
                        float s0 = k_conv_state[c]; \
                        float s1 = k_conv_state[kv_ch_sz + c]; \
                        float s2 = k_conv_state[2ul * kv_ch_sz + c]; \
                        float conv = fma(s0, float(k_conv_w[c * 4ul]), \
                                     fma(s1, float(k_conv_w[c * 4ul + 1ul]), \
                                     fma(s2, float(k_conv_w[c * 4ul + 2ul]), \
                                         xt * float(k_conv_w[c * 4ul + 3ul])))); \
                        OUT_VAR = (conv + xt) * inv_sqrt5; \
                        k_conv_state[c] = s1; \
                        k_conv_state[kv_ch_sz + c] = s2; \
                        k_conv_state[2ul * kv_ch_sz + c] = xt; \
                    }
                DO_STATIC_SCONV(0u, v0);
                DO_STATIC_SCONV(32u, v1);
                DO_STATIC_SCONV(64u, v2);
                DO_STATIC_SCONV(96u, v3);
                if (hd > 128u) {
                    DO_STATIC_SCONV(128u, v4);
                    DO_STATIC_SCONV(160u, v5);
                    DO_STATIC_SCONV(192u, v6);
                    DO_STATIC_SCONV(224u, v7);
                }
                #undef DO_STATIC_SCONV
            } else {
                const float inv_3 = 1.0f / 3.0f;
                device const float* dw = qkv_buf + size_t(p.kd_in_off_elems) + size_t(kv_h) * 4ul;
                float d0 = dw[0];
                float d1 = dw[1];
                float d2 = dw[2];
                float d3 = dw[3];
                #define DO_DYN_SCONV(D_OFF, OUT_VAR) \
                    if (lane + (D_OFF) < hd) { \
                        uint d = lane + (D_OFF); \
                        size_t c = size_t(ch_base + d); \
                        float xt = k_src[d]; \
                        float s0 = k_conv_state[c]; \
                        float s1 = k_conv_state[kv_ch_sz + c]; \
                        float s2 = k_conv_state[2ul * kv_ch_sz + c]; \
                        float conv = fma(xt, float(k_conv_w[0ul * kv_ch_sz + c]) + d0, \
                                     fma(s2, float(k_conv_w[1ul * kv_ch_sz + c]) + d1, \
                                     fma(s1, float(k_conv_w[2ul * kv_ch_sz + c]) + d2, \
                                         s0 * (float(k_conv_w[3ul * kv_ch_sz + c]) + d3)))); \
                        OUT_VAR = (conv + xt) * inv_3; \
                        k_conv_state[c] = s1; \
                        k_conv_state[kv_ch_sz + c] = s2; \
                        k_conv_state[2ul * kv_ch_sz + c] = xt; \
                    }
                DO_DYN_SCONV(0u, v0);
                DO_DYN_SCONV(32u, v1);
                DO_DYN_SCONV(64u, v2);
                DO_DYN_SCONV(96u, v3);
                if (hd > 128u) {
                    DO_DYN_SCONV(128u, v4);
                    DO_DYN_SCONV(160u, v5);
                    DO_DYN_SCONV(192u, v6);
                    DO_DYN_SCONV(224u, v7);
                }
                #undef DO_DYN_SCONV
            }
        } else {
            if (lane < hd) v0 = k_src[lane];
            if (lane + 32u < hd) v1 = k_src[lane + 32u];
            if (lane + 64u < hd) v2 = k_src[lane + 64u];
            if (lane + 96u < hd) v3 = k_src[lane + 96u];
            if (hd > 128u) {
                if (lane + 128u < hd) v4 = k_src[lane + 128u];
                if (lane + 160u < hd) v5 = k_src[lane + 160u];
                if (lane + 192u < hd) v6 = k_src[lane + 192u];
                if (lane + 224u < hd) v7 = k_src[lane + 224u];
            }
        }

        float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
        if (hd > 128u) {
            sq = fma(v4, v4, fma(v5, v5, fma(v6, v6, fma(v7, v7, sq))));
        }
        float norm = precise::sqrt(simd_sum(sq));
        float clip_factor = (p.qk_clip > 0.0f)
            ? min(1.0f, precise::divide(p.qk_clip, norm + 1e-6f))
            : 1.0f;

        device KvT* k_dst =
            k_cache + (size_t(kv_h) * size_t(p.kv_stride) + size_t(slot)) * size_t(hd);
        if (lane < hd) k_dst[lane] = KvT(v0 * clip_factor);
        if (lane + 32u < hd) k_dst[lane + 32u] = KvT(v1 * clip_factor);
        if (lane + 64u < hd) k_dst[lane + 64u] = KvT(v2 * clip_factor);
        if (lane + 96u < hd) k_dst[lane + 96u] = KvT(v3 * clip_factor);
        if (hd > 128u) {
            if (lane + 128u < hd) k_dst[lane + 128u] = KvT(v4 * clip_factor);
            if (lane + 160u < hd) k_dst[lane + 160u] = KvT(v5 * clip_factor);
            if (lane + 192u < hd) k_dst[lane + 192u] = KvT(v6 * clip_factor);
            if (lane + 224u < hd) k_dst[lane + 224u] = KvT(v7 * clip_factor);
        }
        return;
    }

    if (g < p.n_heads + 2u * p.n_kv) {
        // --- V head: optional sconv + RMSNorm_0 + KV write ---
        uint kv_h = g - p.n_heads - p.n_kv;
        size_t v_off = size_t(p.v_in_off_elems) + (size_t(t) * size_t(p.n_kv) + size_t(kv_h)) * size_t(hd);
        device const float* v_src = qkv_buf + v_off;
        uint ch_base = kv_h * hd;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

        if (p.run_kv_sconv != 0u) {
            if (p.is_dynamic == 0u) {
                const float inv_sqrt5 = 0.4472135954999579f;
                #define DO_STATIC_VCONV(D_OFF, OUT_VAR) \
                    if (lane + (D_OFF) < hd) { \
                        uint d = lane + (D_OFF); \
                        size_t c = size_t(ch_base + d); \
                        float xt = v_src[d]; \
                        float s0 = v_conv_state[c]; \
                        float s1 = v_conv_state[kv_ch_sz + c]; \
                        float s2 = v_conv_state[2ul * kv_ch_sz + c]; \
                        float conv = fma(s0, float(v_conv_w[c * 4ul]), \
                                     fma(s1, float(v_conv_w[c * 4ul + 1ul]), \
                                     fma(s2, float(v_conv_w[c * 4ul + 2ul]), \
                                         xt * float(v_conv_w[c * 4ul + 3ul])))); \
                        OUT_VAR = (conv + xt) * inv_sqrt5; \
                        v_conv_state[c] = s1; \
                        v_conv_state[kv_ch_sz + c] = s2; \
                        v_conv_state[2ul * kv_ch_sz + c] = xt; \
                    }
                DO_STATIC_VCONV(0u, v0);
                DO_STATIC_VCONV(32u, v1);
                DO_STATIC_VCONV(64u, v2);
                DO_STATIC_VCONV(96u, v3);
                if (hd > 128u) {
                    DO_STATIC_VCONV(128u, v4);
                    DO_STATIC_VCONV(160u, v5);
                    DO_STATIC_VCONV(192u, v6);
                    DO_STATIC_VCONV(224u, v7);
                }
                #undef DO_STATIC_VCONV
            } else {
                const float inv_3 = 1.0f / 3.0f;
                device const float* dw = qkv_buf + size_t(p.vd_in_off_elems) + size_t(kv_h) * 4ul;
                float d0 = dw[0];
                float d1 = dw[1];
                float d2 = dw[2];
                float d3 = dw[3];
                #define DO_DYN_VCONV(D_OFF, OUT_VAR) \
                    if (lane + (D_OFF) < hd) { \
                        uint d = lane + (D_OFF); \
                        size_t c = size_t(ch_base + d); \
                        float xt = v_src[d]; \
                        float s0 = v_conv_state[c]; \
                        float s1 = v_conv_state[kv_ch_sz + c]; \
                        float s2 = v_conv_state[2ul * kv_ch_sz + c]; \
                        float conv = fma(xt, float(v_conv_w[0ul * kv_ch_sz + c]) + d0, \
                                     fma(s2, float(v_conv_w[1ul * kv_ch_sz + c]) + d1, \
                                     fma(s1, float(v_conv_w[2ul * kv_ch_sz + c]) + d2, \
                                         s0 * (float(v_conv_w[3ul * kv_ch_sz + c]) + d3)))); \
                        OUT_VAR = (conv + xt) * inv_3; \
                        v_conv_state[c] = s1; \
                        v_conv_state[kv_ch_sz + c] = s2; \
                        v_conv_state[2ul * kv_ch_sz + c] = xt; \
                    }
                DO_DYN_VCONV(0u, v0);
                DO_DYN_VCONV(32u, v1);
                DO_DYN_VCONV(64u, v2);
                DO_DYN_VCONV(96u, v3);
                if (hd > 128u) {
                    DO_DYN_VCONV(128u, v4);
                    DO_DYN_VCONV(160u, v5);
                    DO_DYN_VCONV(192u, v6);
                    DO_DYN_VCONV(224u, v7);
                }
                #undef DO_DYN_VCONV
            }
        } else {
            if (lane < hd) v0 = v_src[lane];
            if (lane + 32u < hd) v1 = v_src[lane + 32u];
            if (lane + 64u < hd) v2 = v_src[lane + 64u];
            if (lane + 96u < hd) v3 = v_src[lane + 96u];
            if (hd > 128u) {
                if (lane + 128u < hd) v4 = v_src[lane + 128u];
                if (lane + 160u < hd) v5 = v_src[lane + 160u];
                if (lane + 192u < hd) v6 = v_src[lane + 192u];
                if (lane + 224u < hd) v7 = v_src[lane + 224u];
            }
        }

        float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
        if (hd > 128u) {
            sq = fma(v4, v4, fma(v5, v5, fma(v6, v6, fma(v7, v7, sq))));
        }
        float inv_rms = precise::divide(
            1.0f, precise::sqrt(simd_sum(sq) * precise::divide(1.0f, float(hd)) + p.eps)
        );

        device KvT* v_dst =
            v_cache + (size_t(kv_h) * size_t(p.kv_stride) + size_t(slot)) * size_t(hd);
        if (lane < hd) v_dst[lane] = KvT(v0 * inv_rms);
        if (lane + 32u < hd) v_dst[lane + 32u] = KvT(v1 * inv_rms);
        if (lane + 64u < hd) v_dst[lane + 64u] = KvT(v2 * inv_rms);
        if (lane + 96u < hd) v_dst[lane + 96u] = KvT(v3 * inv_rms);
        if (hd > 128u) {
            if (lane + 128u < hd) v_dst[lane + 128u] = KvT(v4 * inv_rms);
            if (lane + 160u < hd) v_dst[lane + 160u] = KvT(v5 * inv_rms);
            if (lane + 192u < hd) v_dst[lane + 192u] = KvT(v6 * inv_rms);
            if (lane + 224u < hd) v_dst[lane + 224u] = KvT(v7 * inv_rms);
        }
    }
}

kernel void inkling2_attn_prep_kv_bf16(
    device float* qkv_buf [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_scale [[buffer(2)]],
    device const bfloat* k_conv_w [[buffer(3)]],
    device const bfloat* v_conv_w [[buffer(4)]],
    device float* k_conv_state [[buffer(5)]],
    device float* v_conv_state [[buffer(6)]],
    device bfloat* k_cache [[buffer(7)]],
    device bfloat* v_cache [[buffer(8)]],
    constant Inkling2AttnPrepParams& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    inkling2_attn_prep_kv_impl<bfloat>(
        qkv_buf, q_scale, rel_scale, k_conv_w, v_conv_w, k_conv_state, v_conv_state,
        k_cache, v_cache, p, tg_pos, lane
    );
}

kernel void inkling2_attn_prep_kv_f32(
    device float* qkv_buf [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_scale [[buffer(2)]],
    device const bfloat* k_conv_w [[buffer(3)]],
    device const bfloat* v_conv_w [[buffer(4)]],
    device float* k_conv_state [[buffer(5)]],
    device float* v_conv_state [[buffer(6)]],
    device float* k_cache [[buffer(7)]],
    device float* v_cache [[buffer(8)]],
    constant Inkling2AttnPrepParams& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    inkling2_attn_prep_kv_impl<float>(
        qkv_buf, q_scale, rel_scale, k_conv_w, v_conv_w, k_conv_state, v_conv_state,
        k_cache, v_cache, p, tg_pos, lane
    );
}

// ============================================================================
// 4. Inkling-2 GQA SDPA + Relative Bias + Zero-V Sink + Sigmoid Output Gate
// ============================================================================

struct Inkling2SdpaParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint sliding_window; // 0 = full causal
    uint kv_stride;      // ring_cap (sliding) or max_seq (full)
    uint ring_mask;      // ring_cap - 1 (sliding) or 0 (full)
    float scale;         // 1 / sqrt(head_dim)
    uint num_splits;     // used by 2-pass FlashDecoding split kernel
    uint align_flags;    // bit 0: k_cache/v_cache offsets aligned to sizeof(KvVec4)
    uint _pad;
};

template <typename KvT, typename KvVec4, uint NUM_SIMD>
static inline __attribute__((always_inline)) void inkling2_sdpa_scan_range(
    device const float* q_vec,
    device const float* r_vec,
    device const bfloat* rel_proj_t, // [rel_extent, d_rel] BF16
    device const KvT* k_head,        // [kv_stride, head_dim]
    device const KvT* v_head,        // [kv_stride, head_dim]
    uint head_dim,
    uint d_rel,
    uint rel_extent,
    uint ring_mask,
    uint q_pos,
    float scale,
    uint align_flags,
    uint k_start,
    uint k_end,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint simd_lane,
    uint simd_id,
    thread float& out_m,
    thread float& out_l
) {
    float m_i = -INFINITY;
    float l_i = 0.0f;

    float r_lane = (simd_lane < d_rel) ? r_vec[simd_lane] : 0.0f;
    bool fast_vec4 = ((align_flags & 1u) != 0u) && ((head_dim & 3u) == 0u) && (head_dim <= 128u) && (d_rel <= 32u);

    if (fast_vec4) {
        uint vec4_dim = head_dim >> 2u;
        bool lane_active = (simd_lane < vec4_dim);
        uint d4 = simd_lane * 4u;
        float4 q_reg = lane_active
            ? float4(q_vec[d4], q_vec[d4 + 1u], q_vec[d4 + 2u], q_vec[d4 + 3u])
            : float4(0.0f);
        float4 o_reg = float4(0.0f);

        device const KvVec4* k_head4 = reinterpret_cast<device const KvVec4*>(k_head);
        device const KvVec4* v_head4 = reinterpret_cast<device const KvVec4*>(v_head);

        for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
            uint slot = (ring_mask != 0u) ? (ki & ring_mask) : ki;
            size_t kv_off = size_t(slot) * size_t(vec4_dim);
            float4 k0 = lane_active ? float4(k_head4[kv_off + simd_lane]) : float4(0.0f);
            float4 v0 = lane_active ? float4(v_head4[kv_off + simd_lane]) : float4(0.0f);

            float qk_r = dot(q_reg, k0) * scale;
            uint dist = q_pos - ki;
            if (dist < rel_extent && simd_lane < d_rel) {
                qk_r = fma(r_lane, float(rel_proj_t[size_t(dist) * size_t(d_rel) + size_t(simd_lane)]), qk_r);
            }
            float score = simd_sum(qk_r);

            if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                o_reg = v0;
            } else if (score > m_i) {
                float alpha = ink_fast_exp(m_i - score);
                l_i = fma(l_i, alpha, 1.0f);
                m_i = score;
                o_reg = fma(o_reg, alpha, v0);
            } else {
                float p_val = ink_fast_exp(score - m_i);
                l_i += p_val;
                o_reg = fma(p_val, v0, o_reg);
            }
        }

        if (simd_lane == 0u) {
            tg_m[simd_id] = m_i;
            tg_l[simd_id] = l_i;
        }
        if (lane_active) {
            threadgroup float* row_o = tg_o + simd_id * INK_SDPA_O_STRIDE + d4;
            row_o[0] = o_reg.x;
            row_o[1] = o_reg.y;
            row_o[2] = o_reg.z;
            row_o[3] = o_reg.w;
        }
    } else {
        // General scalar path covering any head_dim <= 256 and any d_rel (0 stack allocas).
        float q0 = (simd_lane < head_dim) ? q_vec[simd_lane] : 0.0f;
        float q1 = (simd_lane + 32u < head_dim) ? q_vec[simd_lane + 32u] : 0.0f;
        float q2 = (simd_lane + 64u < head_dim) ? q_vec[simd_lane + 64u] : 0.0f;
        float q3 = (simd_lane + 96u < head_dim) ? q_vec[simd_lane + 96u] : 0.0f;
        float q4 = (simd_lane + 128u < head_dim) ? q_vec[simd_lane + 128u] : 0.0f;
        float q5 = (simd_lane + 160u < head_dim) ? q_vec[simd_lane + 160u] : 0.0f;
        float q6 = (simd_lane + 192u < head_dim) ? q_vec[simd_lane + 192u] : 0.0f;
        float q7 = (simd_lane + 224u < head_dim) ? q_vec[simd_lane + 224u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

        for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
            uint slot = (ring_mask != 0u) ? (ki & ring_mask) : ki;
            device const KvT* kr = k_head + size_t(slot) * size_t(head_dim);
            device const KvT* vr = v_head + size_t(slot) * size_t(head_dim);

            float k0 = (simd_lane < head_dim) ? float(kr[simd_lane]) : 0.0f;
            float k1 = (simd_lane + 32u < head_dim) ? float(kr[simd_lane + 32u]) : 0.0f;
            float k2 = (simd_lane + 64u < head_dim) ? float(kr[simd_lane + 64u]) : 0.0f;
            float k3 = (simd_lane + 96u < head_dim) ? float(kr[simd_lane + 96u]) : 0.0f;
            float qk = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));
            if (head_dim > 128u) {
                float k4 = (simd_lane + 128u < head_dim) ? float(kr[simd_lane + 128u]) : 0.0f;
                float k5 = (simd_lane + 160u < head_dim) ? float(kr[simd_lane + 160u]) : 0.0f;
                float k6 = (simd_lane + 192u < head_dim) ? float(kr[simd_lane + 192u]) : 0.0f;
                float k7 = (simd_lane + 224u < head_dim) ? float(kr[simd_lane + 224u]) : 0.0f;
                qk = fma(q4, k4, fma(q5, k5, fma(q6, k6, fma(q7, k7, qk))));
            }
            float qk_r = qk * scale;
            uint dist = q_pos - ki;
            if (dist < rel_extent) {
                device const bfloat* rp = rel_proj_t + size_t(dist) * size_t(d_rel);
                for (uint j = simd_lane; j < d_rel; j += 32u) {
                    qk_r = fma(r_vec[j], float(rp[j]), qk_r);
                }
            }
            float score = simd_sum(qk_r);

            float v0 = (simd_lane < head_dim) ? float(vr[simd_lane]) : 0.0f;
            float v1 = (simd_lane + 32u < head_dim) ? float(vr[simd_lane + 32u]) : 0.0f;
            float v2 = (simd_lane + 64u < head_dim) ? float(vr[simd_lane + 64u]) : 0.0f;
            float v3 = (simd_lane + 96u < head_dim) ? float(vr[simd_lane + 96u]) : 0.0f;
            float v4 = (simd_lane + 128u < head_dim) ? float(vr[simd_lane + 128u]) : 0.0f;
            float v5 = (simd_lane + 160u < head_dim) ? float(vr[simd_lane + 160u]) : 0.0f;
            float v6 = (simd_lane + 192u < head_dim) ? float(vr[simd_lane + 192u]) : 0.0f;
            float v7 = (simd_lane + 224u < head_dim) ? float(vr[simd_lane + 224u]) : 0.0f;

            if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                o0 = v0; o1 = v1; o2 = v2; o3 = v3;
                o4 = v4; o5 = v5; o6 = v6; o7 = v7;
            } else {
                float m_new = max(m_i, score);
                float alpha = precise::exp(m_i - m_new);
                float p_val = precise::exp(score - m_new);
                l_i = fma(l_i, alpha, p_val);
                m_i = m_new;
                o0 = fma(o0, alpha, p_val * v0);
                o1 = fma(o1, alpha, p_val * v1);
                o2 = fma(o2, alpha, p_val * v2);
                o3 = fma(o3, alpha, p_val * v3);
                if (head_dim > 128u) {
                    o4 = fma(o4, alpha, p_val * v4);
                    o5 = fma(o5, alpha, p_val * v5);
                    o6 = fma(o6, alpha, p_val * v6);
                    o7 = fma(o7, alpha, p_val * v7);
                }
            }
        }

        if (simd_lane == 0u) {
            tg_m[simd_id] = m_i;
            tg_l[simd_id] = l_i;
        }
        threadgroup float* row_o = tg_o + simd_id * INK_SDPA_O_STRIDE;
        if (simd_lane < head_dim) row_o[simd_lane] = o0;
        if (simd_lane + 32u < head_dim) row_o[simd_lane + 32u] = o1;
        if (simd_lane + 64u < head_dim) row_o[simd_lane + 64u] = o2;
        if (simd_lane + 96u < head_dim) row_o[simd_lane + 96u] = o3;
        if (head_dim > 128u) {
            if (simd_lane + 128u < head_dim) row_o[simd_lane + 128u] = o4;
            if (simd_lane + 160u < head_dim) row_o[simd_lane + 160u] = o5;
            if (simd_lane + 192u < head_dim) row_o[simd_lane + 192u] = o6;
            if (simd_lane + 224u < head_dim) row_o[simd_lane + 224u] = o7;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel SIMD reduction over NUM_SIMD (<= 8) partial states (1 hardware exp2 vs 8 serial).
    bool valid_s = (simd_lane < NUM_SIMD) && (tg_l[simd_lane] > 0.0f);
    float m_s = valid_s ? tg_m[simd_lane] : -INFINITY;
    float l_s = valid_s ? tg_l[simd_lane] : 0.0f;
    float m_glob = simd_max(m_s);
    float l_glob = simd_sum(valid_s ? (l_s * ink_fast_exp(m_s - m_glob)) : 0.0f);
    out_m = m_glob;
    out_l = l_glob;
}

// 1-Pass SDPA + zero-V attention sink + fused sigmoid(gate) for both decode (seq_len=1) & prefill.
// Uses 8 simdgroups (256 threads) for maximum KV latency hiding + hoisted exp weights.
// Dispatch: groups = (n_heads, seq_len, 1), tg = (256, 1, 1).
template <typename KvT, typename KvVec4>
static inline void inkling2_sdpa_gated_impl(
    device const float* q,
    device const float* r,
    device const float* gate,
    device const float* sink,
    device const bfloat* rel_proj_t,
    device const KvT* k_cache,
    device const KvT* v_cache,
    device float* out,
    constant Inkling2SdpaParams& p,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint2 tg_pos,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    uint h = tg_pos.x;
    uint t = tg_pos.y;
    if (h >= p.n_heads || t >= p.seq_len) {
        return;
    }

    uint q_pos = p.start_pos + t;
    uint k_end = q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;
    uint kv_h = h / (p.n_heads / p.n_kv);

    size_t q_off = (size_t(t) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    size_t r_off = (size_t(t) * size_t(p.n_heads) + size_t(h)) * size_t(p.d_rel);
    size_t kv_base = size_t(kv_h) * size_t(p.kv_stride) * size_t(p.head_dim);

    float m_keys, l_keys;
    inkling2_sdpa_scan_range<KvT, KvVec4, INK_SDPA_NUM_SIMD>(
        q + q_off,
        r + r_off,
        rel_proj_t,
        k_cache + kv_base,
        v_cache + kv_base,
        p.head_dim,
        p.d_rel,
        p.rel_extent,
        p.ring_mask,
        q_pos,
        p.scale,
        p.align_flags,
        k_start,
        k_end,
        tg_m,
        tg_l,
        tg_o,
        simd_lane,
        simd_id,
        m_keys,
        l_keys
    );

    // Merge virtual zero-V attention sink (m_sink = sink[t, h], l_sink = 1.0, O_sink = 0.0).
    float m_sink = sink[size_t(t) * size_t(p.n_heads) + size_t(h)];
    float m_final = (l_keys > 0.0f) ? max(m_keys, m_sink) : m_sink;
    float l_final = ink_fast_exp(m_sink - m_final);
    if (l_keys > 0.0f) {
        l_final += l_keys * ink_fast_exp(m_keys - m_final);
    }
    float inv_l = precise::divide(1.0f, l_final);

    // Compute all 8 per-simdgroup weights in parallel across lanes 0..7 (1 exp2 vs 8 serial!).
    bool valid_w = (simd_lane < 8u) && (tg_l[simd_lane] > 0.0f);
    float w_lane = valid_w ? (ink_fast_exp(tg_m[simd_lane] - m_final) * inv_l) : 0.0f;
    float w0 = simd_shuffle(w_lane, 0u);
    float w1 = simd_shuffle(w_lane, 1u);
    float w2 = simd_shuffle(w_lane, 2u);
    float w3 = simd_shuffle(w_lane, 3u);
    float w4 = simd_shuffle(w_lane, 4u);
    float w5 = simd_shuffle(w_lane, 5u);
    float w6 = simd_shuffle(w_lane, 6u);
    float w7 = simd_shuffle(w_lane, 7u);

    device const float* gate_row = gate + q_off;
    device float* out_row = out + q_off;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = fma(w0, tg_o[0u * INK_SDPA_O_STRIDE + d],
                    fma(w1, tg_o[1u * INK_SDPA_O_STRIDE + d],
                    fma(w2, tg_o[2u * INK_SDPA_O_STRIDE + d],
                    fma(w3, tg_o[3u * INK_SDPA_O_STRIDE + d],
                    fma(w4, tg_o[4u * INK_SDPA_O_STRIDE + d],
                    fma(w5, tg_o[5u * INK_SDPA_O_STRIDE + d],
                    fma(w6, tg_o[6u * INK_SDPA_O_STRIDE + d],
                        w7 * tg_o[7u * INK_SDPA_O_STRIDE + d])))))));
        out_row[d] = acc * ink_sigmoid_f32(gate_row[d]);
    }
}

kernel void inkling2_sdpa_gated_bf16(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const float* sink [[buffer(3)]],
    device const bfloat* rel_proj_t [[buffer(4)]],
    device const bfloat* k_cache [[buffer(5)]],
    device const bfloat* v_cache [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Inkling2SdpaParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[INK_SDPA_NUM_SIMD];
    threadgroup float tg_l[INK_SDPA_NUM_SIMD];
    threadgroup float tg_o[INK_SDPA_NUM_SIMD * INK_SDPA_O_STRIDE];
    inkling2_sdpa_gated_impl<bfloat, bfloat4>(
        q, r, gate, sink, rel_proj_t, k_cache, v_cache, out, p, tg_m, tg_l, tg_o,
        tg_pos, tid, simd_lane, simd_id
    );
}

kernel void inkling2_sdpa_gated_f32(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const float* sink [[buffer(3)]],
    device const bfloat* rel_proj_t [[buffer(4)]],
    device const float* k_cache [[buffer(5)]],
    device const float* v_cache [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Inkling2SdpaParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[INK_SDPA_NUM_SIMD];
    threadgroup float tg_l[INK_SDPA_NUM_SIMD];
    threadgroup float tg_o[INK_SDPA_NUM_SIMD * INK_SDPA_O_STRIDE];
    inkling2_sdpa_gated_impl<float, float4>(
        q, r, gate, sink, rel_proj_t, k_cache, v_cache, out, p, tg_m, tg_l, tg_o,
        tg_pos, tid, simd_lane, simd_id
    );
}

// 2-Pass FlashDecoding Split-KV for long-context decode (seq_len == 1).
// Stage 1 dispatch: groups = (n_heads, num_splits, 1), tg = (128, 1, 1).
template <typename KvT, typename KvVec4>
static inline void inkling2_sdpa_split_impl(
    device const float* q,
    device const float* r,
    device const bfloat* rel_proj_t,
    device const KvT* k_cache,
    device const KvT* v_cache,
    device float* partial_m,
    device float* partial_l,
    device float* partial_o,
    constant Inkling2SdpaParams& p,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint2 tg_pos,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    uint h = tg_pos.x;
    uint sp = tg_pos.y;
    if (h >= p.n_heads || sp >= p.num_splits) {
        return;
    }

    uint q_pos = p.start_pos;
    uint k_end_all = q_pos + 1u;
    uint k_start_all = (p.sliding_window > 0u && k_end_all > p.sliding_window)
        ? (k_end_all - p.sliding_window)
        : 0u;
    uint valid_len = k_end_all - k_start_all;
    uint chunk = (valid_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = min(k_start_all + sp * chunk, k_end_all);
    uint k_end = min(k_start + chunk, k_end_all);

    uint kv_h = h / (p.n_heads / p.n_kv);
    size_t kv_base = size_t(kv_h) * size_t(p.kv_stride) * size_t(p.head_dim);

    float m_sp, l_sp;
    inkling2_sdpa_scan_range<KvT, KvVec4, INK_SDPA_SPLIT_SIMD>(
        q + size_t(h) * size_t(p.head_dim),
        r + size_t(h) * size_t(p.d_rel),
        rel_proj_t,
        k_cache + kv_base,
        v_cache + kv_base,
        p.head_dim,
        p.d_rel,
        p.rel_extent,
        p.ring_mask,
        q_pos,
        p.scale,
        p.align_flags,
        k_start,
        k_end,
        tg_m,
        tg_l,
        tg_o,
        simd_lane,
        simd_id,
        m_sp,
        l_sp
    );

    size_t sp_idx = size_t(h) * size_t(p.num_splits) + size_t(sp);
    if (tid == 0u) {
        partial_m[sp_idx] = m_sp;
        partial_l[sp_idx] = l_sp;
    }
    device float* out_sp = partial_o + sp_idx * size_t(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        if (l_sp > 0.0f) {
            for (uint s = 0u; s < INK_SDPA_SPLIT_SIMD; ++s) {
                if (tg_l[s] > 0.0f) {
                    acc = fma(precise::exp(tg_m[s] - m_sp), tg_o[s * INK_SDPA_O_STRIDE + d], acc);
                }
            }
        }
        out_sp[d] = acc;
    }
}

kernel void inkling2_sdpa_split_bf16(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const bfloat* rel_proj_t [[buffer(2)]],
    device const bfloat* k_cache [[buffer(3)]],
    device const bfloat* v_cache [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    device float* partial_o [[buffer(7)]],
    constant Inkling2SdpaParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[INK_SDPA_SPLIT_SIMD];
    threadgroup float tg_l[INK_SDPA_SPLIT_SIMD];
    threadgroup float tg_o[INK_SDPA_SPLIT_SIMD * INK_SDPA_O_STRIDE];
    inkling2_sdpa_split_impl<bfloat, bfloat4>(
        q, r, rel_proj_t, k_cache, v_cache, partial_m, partial_l, partial_o,
        p, tg_m, tg_l, tg_o, tg_pos, tid, simd_lane, simd_id
    );
}

kernel void inkling2_sdpa_split_f32(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const bfloat* rel_proj_t [[buffer(2)]],
    device const float* k_cache [[buffer(3)]],
    device const float* v_cache [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    device float* partial_o [[buffer(7)]],
    constant Inkling2SdpaParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[INK_SDPA_SPLIT_SIMD];
    threadgroup float tg_l[INK_SDPA_SPLIT_SIMD];
    threadgroup float tg_o[INK_SDPA_SPLIT_SIMD * INK_SDPA_O_STRIDE];
    inkling2_sdpa_split_impl<float, float4>(
        q, r, rel_proj_t, k_cache, v_cache, partial_m, partial_l, partial_o,
        p, tg_m, tg_l, tg_o, tg_pos, tid, simd_lane, simd_id
    );
}

// Stage 2 of 2-pass FlashDecoding: merges num_splits + zero-V attention sink + sigmoid(gate).
// Dispatch: groups = (n_heads, 1, 1), tg = (128, 1, 1).
kernel void inkling2_sdpa_split_reduce_gated_f32(
    device const float* partial_m [[buffer(0)]],
    device const float* partial_l [[buffer(1)]],
    device const float* partial_o [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* sink [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Inkling2SdpaParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id;
    if (h >= p.n_heads) {
        return;
    }

    uint n_sp = min(p.num_splits, INK_SDPA_MAX_SPLITS);
    size_t base_sp = size_t(h) * size_t(p.num_splits);

    threadgroup float tg_m[INK_SDPA_MAX_SPLITS];
    threadgroup float tg_l[INK_SDPA_MAX_SPLITS];
    threadgroup float tg_w[INK_SDPA_MAX_SPLITS];
    threadgroup float tg_inv_l[1];

    if (tid < n_sp) {
        tg_m[tid] = partial_m[base_sp + size_t(tid)];
        tg_l[tid] = partial_l[base_sp + size_t(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float m_final = sink[h];
        for (uint s = 0u; s < n_sp; ++s) {
            if (tg_l[s] > 0.0f) {
                m_final = max(m_final, tg_m[s]);
            }
        }
        float l_final = precise::exp(sink[h] - m_final);
        for (uint s = 0u; s < n_sp; ++s) {
            if (tg_l[s] > 0.0f) {
                float w_s = precise::exp(tg_m[s] - m_final);
                tg_w[s] = w_s;
                l_final += tg_l[s] * w_s;
            } else {
                tg_w[s] = 0.0f;
            }
        }
        tg_inv_l[0] = precise::divide(1.0f, l_final);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = tg_inv_l[0];
    size_t h_off = size_t(h) * size_t(p.head_dim);
    device const float* gate_row = gate + h_off;
    device float* out_row = out + h_off;

    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < n_sp; ++s) {
            float w_s = tg_w[s];
            if (w_s != 0.0f) {
                acc = fma(w_s, partial_o[(base_sp + size_t(s)) * size_t(p.head_dim) + size_t(d)], acc);
            }
        }
        out_row[d] = (acc * inv_l) * ink_sigmoid_f32(gate_row[d]);
    }
}

// ============================================================================
// 5. RoutedMoeBlock: Router + Top-K + Fused Gate/Up SoftcappedSwiGLU + Down/Combine
// ============================================================================

struct Inkling2MoeRouterParams {
    uint seq_len;
    uint num_experts;
    uint hidden_size;
    uint top_k;
    float route_scale;
    uint align_flags; // bit 0: vec8_fast
};

// High-occupancy 4-way split-K sigmoid router GEMV (2 experts per 128-thread TG -> 64 TGs for E=128):
//   scores[t, e] = sigmoid(dot(x[t], gate_weight[e])).
// Dispatch: groups = (ceil(num_experts / 2), seq_len, 1), tg = (128, 1, 1).
kernel void inkling2_moe_router_gemv_bf16(
    device const bfloat* gate_weight [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Inkling2MoeRouterParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint t = tg_pos.y;
    uint e0 = tg_pos.x * 2u;
    if (t >= p.seq_len || e0 >= p.num_experts) {
        return;
    }

    bool vec8_fast = (p.align_flags & 1u) != 0u;
    bool two = (e0 + 1u < p.num_experts);
    size_t d_sz = size_t(p.hidden_size);
    device const float* xt = x + size_t(t) * d_sz;
    device const bfloat* w0 = gate_weight + size_t(e0) * d_sz;
    device float* out_row = scores + size_t(t) * size_t(p.num_experts);

    float p0 = 0.0f;
    float p1 = 0.0f;
    if (two) {
        ink_bf16_dot_2row_partial<128u>(w0, w0 + d_sz, xt, p.hidden_size, vec8_fast, tid, p0, p1);
    } else {
        p0 = ink_bf16_dot_1row_partial<128u>(w0, xt, p.hidden_size, vec8_fast, tid);
    }

    threadgroup float tg_sg0[4];
    threadgroup float tg_sg1[4];
    float s0 = simd_sum(p0);
    float s1 = simd_sum(p1);
    if (simd_lane == 0u) {
        tg_sg0[simd_id] = s0;
        tg_sg1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        out_row[e0] = ink_sigmoid_f32((tg_sg0[0] + tg_sg0[1]) + (tg_sg0[2] + tg_sg0[3]));
        if (two) {
            out_row[e0 + 1u] = ink_sigmoid_f32((tg_sg1[0] + tg_sg1[1]) + (tg_sg1[2] + tg_sg1[3]));
        }
    }
}

static inline bool ink_argmax_better(float a_val, uint a_idx, float b_val, uint b_idx) {
    if (a_idx == 0xFFFFFFFFu || isnan(a_val)) {
        return false;
    }
    if (b_idx == 0xFFFFFFFFu || isnan(b_val)) {
        return true;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

// Zero-barrier, zero-threadgroup-memory 1-simdgroup deterministic top-K for num_experts <= 128!
// Dispatch: groups = (seq_len, 1, 1), tg = (32, 1, 1).
kernel void inkling2_moe_router_topk_fast128_f32(
    device const float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_idx [[buffer(2)]],
    device float* topk_w [[buffer(3)]],
    constant Inkling2MoeRouterParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tg_id;
    if (t >= p.seq_len) {
        return;
    }
    device const float* s_row = scores + size_t(t) * size_t(p.num_experts);
    uint k_cnt = min(p.top_k, INK_MOE_MAX_TOPK);

    uint e0 = lane;
    uint e1 = lane + 32u;
    uint e2 = lane + 64u;
    uint e3 = lane + 96u;
    float s0 = (e0 < p.num_experts) ? s_row[e0] : 0.0f;
    float s1 = (e1 < p.num_experts) ? s_row[e1] : 0.0f;
    float s2 = (e2 < p.num_experts) ? s_row[e2] : 0.0f;
    float s3 = (e3 < p.num_experts) ? s_row[e3] : 0.0f;
    float b0 = (e0 < p.num_experts) ? (s0 + bias[e0]) : -INFINITY;
    float b1 = (e1 < p.num_experts) ? (s1 + bias[e1]) : -INFINITY;
    float b2 = (e2 < p.num_experts) ? (s2 + bias[e2]) : -INFINITY;
    float b3 = (e3 < p.num_experts) ? (s3 + bias[e3]) : -INFINITY;

    uint my_sel_idx = 0u;
    float my_sel_w = 0.0f;
    bool t0 = (e0 >= p.num_experts);
    bool t1 = (e1 >= p.num_experts);
    bool t2 = (e2 >= p.num_experts);
    bool t3 = (e3 >= p.num_experts);

    for (uint k = 0u; k < k_cnt; ++k) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;
        if (!t0 && ink_argmax_better(b0, e0, best_val, best_idx)) {
            best_val = b0; best_idx = e0;
        }
        if (!t1 && ink_argmax_better(b1, e1, best_val, best_idx)) {
            best_val = b1; best_idx = e1;
        }
        if (!t2 && ink_argmax_better(b2, e2, best_val, best_idx)) {
            best_val = b2; best_idx = e2;
        }
        if (!t3 && ink_argmax_better(b3, e3, best_val, best_idx)) {
            best_val = b3; best_idx = e3;
        }

        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_val, off);
            uint oi = simd_shuffle_down(best_idx, off);
            if (ink_argmax_better(ov, oi, best_val, best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }

        uint win_i = simd_shuffle(best_idx, 0u);
        uint fallback_e = !t0 ? e0 : (!t1 ? e1 : (!t2 ? e2 : (!t3 ? e3 : 0xFFFFFFFFu)));
        uint min_untaken = simd_min(fallback_e);
        uint chosen = (win_i != 0xFFFFFFFFu) ? win_i : ((min_untaken != 0xFFFFFFFFu) ? min_untaken : 0u);
        float local_s = (chosen == e0) ? s0 : (chosen == e1) ? s1 : (chosen == e2) ? s2 : s3;
        float chosen_s = simd_shuffle(local_s, ushort(chosen & 31u));

        if (lane == k) {
            my_sel_idx = chosen;
            my_sel_w = chosen_s;
        }
        if (e0 == chosen) { b0 = NAN; t0 = true; }
        if (e1 == chosen) { b1 = NAN; t1 = true; }
        if (e2 == chosen) { b2 = NAN; t2 = true; }
        if (e3 == chosen) { b3 = NAN; t3 = true; }
    }

    float w_sum = simd_sum((lane < k_cnt) ? my_sel_w : 0.0f);
    if (lane < k_cnt) {
        device uint* out_i = topk_idx + size_t(t) * size_t(p.top_k);
        device float* out_w = topk_w + size_t(t) * size_t(p.top_k);
        out_i[lane] = my_sel_idx;
        out_w[lane] = (w_sum > 0.0f)
            ? (precise::divide(my_sel_w, w_sum) * p.route_scale)
            : 0.0f;
    }
}

// Deterministic bias-assisted top-K routing for arbitrary num_experts > 128.
// Dispatch: groups = (seq_len, 1, 1), tg = (128, 1, 1).
kernel void inkling2_moe_router_topk_f32(
    device const float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_idx [[buffer(2)]],
    device float* topk_w [[buffer(3)]],
    constant Inkling2MoeRouterParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint t = tg_id;
    if (t >= p.seq_len) {
        return;
    }
    device const float* s_row = scores + size_t(t) * size_t(p.num_experts);
    uint k_cnt = min(p.top_k, INK_MOE_MAX_TOPK);

    threadgroup float tg_biased[INK_MOE_TG_EXPERTS];
    threadgroup float tg_scores[INK_MOE_TG_EXPERTS];
    threadgroup float tg_sg_val[4];
    threadgroup uint tg_sg_idx[4];
    threadgroup uint tg_sel_idx[INK_MOE_MAX_TOPK];
    threadgroup float tg_sel_w[INK_MOE_MAX_TOPK];

    bool use_tg = (p.num_experts <= INK_MOE_TG_EXPERTS);
    if (use_tg) {
        for (uint e = tid; e < p.num_experts; e += 128u) {
            float sc = s_row[e];
            tg_scores[e] = sc;
            tg_biased[e] = sc + bias[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0u; k < k_cnt; ++k) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;

        for (uint e = tid; e < p.num_experts; e += 128u) {
            float bv;
            if (use_tg) {
                bv = tg_biased[e];
            } else {
                bool picked = false;
                for (uint prev = 0u; prev < k; ++prev) {
                    if (tg_sel_idx[prev] == e) {
                        picked = true;
                    }
                }
                bv = picked ? NAN : (s_row[e] + bias[e]);
            }
            if (ink_argmax_better(bv, e, best_val, best_idx)) {
                best_val = bv;
                best_idx = e;
            }
        }

        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_val, off);
            uint oi = simd_shuffle_down(best_idx, off);
            if (ink_argmax_better(ov, oi, best_val, best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (simd_lane == 0u) {
            tg_sg_val[simd_id] = best_val;
            tg_sg_idx[simd_id] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_v = tg_sg_val[0];
            uint win_i = tg_sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (ink_argmax_better(tg_sg_val[s], tg_sg_idx[s], win_v, win_i)) {
                    win_v = tg_sg_val[s];
                    win_i = tg_sg_idx[s];
                }
            }
            uint chosen = win_i;
            if (chosen == 0xFFFFFFFFu) {
                // All remaining experts are NaN; select lowest unpicked index without duplicates.
                chosen = 0u;
                for (uint cand = 0u; cand < p.num_experts; ++cand) {
                    bool seen = false;
                    for (uint prev = 0u; prev < k; ++prev) {
                        if (tg_sel_idx[prev] == cand) {
                            seen = true;
                        }
                    }
                    if (!seen) {
                        chosen = cand;
                        break;
                    }
                }
            }
            tg_sel_idx[k] = chosen;
            tg_sel_w[k] = use_tg ? tg_scores[chosen] : s_row[chosen];
            if (use_tg) {
                tg_biased[chosen] = NAN;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < k_cnt; ++k) {
            w_sum += tg_sel_w[k];
        }
        device uint* out_i = topk_idx + size_t(t) * size_t(p.top_k);
        device float* out_w = topk_w + size_t(t) * size_t(p.top_k);
        for (uint k = 0u; k < k_cnt; ++k) {
            out_i[k] = tg_sel_idx[k];
            out_w[k] = (w_sum > 0.0f)
                ? (precise::divide(tg_sel_w[k], w_sum) * p.route_scale)
                : 0.0f;
        }
    }
}

struct Inkling2MoeGateUpParams {
    uint seq_len;
    uint top_k;
    uint inter_dim;
    uint in_dim;
    uint group_shift;
    uint scale_dtype;
    uint align_flags;      // bit 0: x_vec4, bit 1: w_fast, bit 2: sb_aligned
    uint has_ws2;          // 1 = multiply gate/up by per-expert ws2_gate[e] / ws2_up[e]
    uint w_exp_stride_u32; // expert byte stride
    uint s_exp_stride_u32; // scales expert byte stride
    uint b_exp_stride_u32; // biases expert byte stride
    float gate_cap;
    float up_cap;
    uint _pad;
};

// Full-simdgroup (32-lane uniform coalesced) fused row-interleaved MoE gate+up + ws2 + SoftcappedSwiGLU.
// 4 inter_dim rows per 128-thread TG -> 2304 TGs on Inkling-2-Mini (zero LSU replay).
// Dispatch: groups = (ceil(inter_dim / 4), top_k, seq_len), tg = (128, 1, 1).
template <int FMT>
kernel void inkling2_moe_qmv_softcapped_swiglu_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* ws2_gate [[buffer(3)]],
    device const float* ws2_up [[buffer(4)]],
    device const float* x [[buffer(5)]],
    device const uint* topk_idx [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Inkling2MoeGateUpParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_pos.x * 4u + simd_id;
    uint k = tg_pos.y;
    uint tok = tg_pos.z;
    if (row >= p.inter_dim || k >= p.top_k || tok >= p.seq_len) {
        return;
    }

    uint slot = tok * p.top_k + k;
    uint e = topk_idx[slot];

    device const uchar* w_e = w + size_t(e) * size_t(p.w_exp_stride_u32);
    device const uchar* s_e = scales + size_t(e) * size_t(p.s_exp_stride_u32);
    device const uchar* b_e = biases + size_t(e) * size_t(p.b_exp_stride_u32);
    device const float* x_tok = x + size_t(tok) * size_t(p.in_dim);

    bool fast = ((p.align_flags & 7u) == 7u);
    float g_acc, u_acc;
    if (fast) {
        ink_qdot_2row_strided<FMT, true, 32u>(
            w_e, s_e, b_e, x_tok, row * 2u, p.in_dim, p.group_shift, p.scale_dtype, simd_lane, g_acc, u_acc
        );
    } else {
        ink_qdot_2row_strided<FMT, false, 32u>(
            w_e, s_e, b_e, x_tok, row * 2u, p.in_dim, p.group_shift, p.scale_dtype, simd_lane, g_acc, u_acc
        );
    }
    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);

    if (simd_lane == 0u) {
        if (p.has_ws2 != 0u) {
            g_val *= ws2_gate[e];
            u_val *= ws2_up[e];
        }
        out[size_t(slot) * size_t(p.inter_dim) + size_t(row)] =
            ink_softcapped_swiglu(g_val, u_val, p.gate_cap, p.up_cap);
    }
}

template [[host_name("inkling2_moe_qmv_softcapped_swiglu_nvfp4")]]
kernel void inkling2_moe_qmv_softcapped_swiglu_kernel<INK_QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const float*, device const uint*, device float*,
    constant Inkling2MoeGateUpParams&, uint3, uint, uint);
template [[host_name("inkling2_moe_qmv_softcapped_swiglu_mxfp8")]]
kernel void inkling2_moe_qmv_softcapped_swiglu_kernel<INK_QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const float*, device const uint*, device float*,
    constant Inkling2MoeGateUpParams&, uint3, uint, uint);
template [[host_name("inkling2_moe_qmv_softcapped_swiglu_affine4")]]
kernel void inkling2_moe_qmv_softcapped_swiglu_kernel<INK_QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const float*, device const uint*, device float*,
    constant Inkling2MoeGateUpParams&, uint3, uint, uint);

// BF16 dense variant of full-simdgroup fused MoE gate+up+SoftcappedSwiGLU.
// Dispatch: groups = (ceil(inter_dim / 4), top_k, seq_len), tg = (128, 1, 1).
kernel void inkling2_moe_qmv_softcapped_swiglu_bf16(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* topk_idx [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Inkling2MoeGateUpParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_pos.x * 4u + simd_id;
    uint k = tg_pos.y;
    uint tok = tg_pos.z;
    if (row >= p.inter_dim || k >= p.top_k || tok >= p.seq_len) {
        return;
    }

    uint slot = tok * p.top_k + k;
    uint e = topk_idx[slot];
    size_t in_sz = size_t(p.in_dim);
    size_t exp_elems = size_t(p.inter_dim) * 2ul * in_sz;
    device const bfloat* w0 = w + size_t(e) * exp_elems + size_t(row) * 2ul * in_sz;
    device const float* x_tok = x + size_t(tok) * in_sz;

    bool vec8_fast = (p.align_flags & 1u) != 0u;
    float g_acc, u_acc;
    ink_bf16_dot_2row_partial<32u>(w0, w0 + in_sz, x_tok, p.in_dim, vec8_fast, simd_lane, g_acc, u_acc);
    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);

    if (simd_lane == 0u) {
        out[size_t(slot) * size_t(p.inter_dim) + size_t(row)] =
            ink_softcapped_swiglu(g_val, u_val, p.gate_cap, p.up_cap);
    }
}

struct Inkling2MoeDownParams {
    uint seq_len;
    uint top_k;
    uint hidden_size;
    uint inter_dim;
    uint group_shift;
    uint scale_dtype;
    uint align_flags;      // bit 0: x_vec4, bit 1: w_fast, bit 2: sb_aligned
    uint has_ws2;          // 1 = multiply by ws2_down[e]
    uint w_exp_stride_u32; // expert byte stride
    uint s_exp_stride_u32; // scales expert byte stride
    uint b_exp_stride_u32; // biases expert byte stride
    uint fuse_sconv;       // 1 = fuse static K=4 mlp_sconv + residual + optional copy (seq_len==1)
    uint copy_mode;        // 0 = none, 2 = copy final y to copy_dst (prelude / bank tail)
    uint _pad;
};

// 8-simdgroup (256-thread) 1-expert-per-simdgroup MoE down_proj + ws2 + combine (+ optional
// decode mlp_sconv): all 8 experts execute simultaneously across the 8 simdgroups of each TG
// (1152 TGs * 8 = 9216 simdgroups matching moe_gate_up, zero LSU replay, 1 TG barrier!).
// Dispatch: groups = (ceil(hidden_size / 2), 1, seq_len), tg = (256, 1, 1).
template <int FMT>
kernel void inkling2_moe_qmv_down_combine_kernel(
    device const uchar* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* ws2_down [[buffer(3)]],
    device const float* expert_act [[buffer(4)]],
    device const uint* topk_idx [[buffer(5)]],
    device const float* topk_w [[buffer(6)]],
    device float* out [[buffer(7)]],
    device const bfloat* sconv_w [[buffer(8)]],
    device const float* residual [[buffer(9)]],
    device float* conv_state [[buffer(10)]],
    device float* copy_dst [[buffer(11)]],
    constant Inkling2MoeDownParams& p [[buffer(12)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_pos.x * 2u;
    uint tok = tg_pos.z;
    if (row0 >= p.hidden_size || tok >= p.seq_len) {
        return;
    }

    bool fast = ((p.align_flags & 7u) == 7u);
    bool two_rows = (row0 + 1u < p.hidden_size);
    float lane_sum0 = 0.0f;
    float lane_sum1 = 0.0f;

    for (uint k = simd_id; k < p.top_k; k += 8u) {
        uint slot = tok * p.top_k + k;
        uint e = topk_idx[slot];
        float alpha = topk_w[slot];
        if (p.has_ws2 != 0u) {
            alpha *= ws2_down[e];
        }
        device const uchar* w_e = w + size_t(e) * size_t(p.w_exp_stride_u32);
        device const uchar* s_e = scales + size_t(e) * size_t(p.s_exp_stride_u32);
        device const uchar* b_e = biases + size_t(e) * size_t(p.b_exp_stride_u32);
        device const float* x_k = expert_act + size_t(slot) * size_t(p.inter_dim);

        if (two_rows) {
            float a0, a1;
            if (fast) {
                ink_qdot_2row_strided<FMT, true, 32u>(
                    w_e, s_e, b_e, x_k, row0, p.inter_dim, p.group_shift, p.scale_dtype, simd_lane, a0, a1
                );
            } else {
                ink_qdot_2row_strided<FMT, false, 32u>(
                    w_e, s_e, b_e, x_k, row0, p.inter_dim, p.group_shift, p.scale_dtype, simd_lane, a0, a1
                );
            }
            lane_sum0 = fma(alpha, a0, lane_sum0);
            lane_sum1 = fma(alpha, a1, lane_sum1);
        } else {
            float a0 = fast
                ? ink_qdot_1row_strided<FMT, true, 32u>(
                    w_e, s_e, b_e, x_k, row0, p.inter_dim, p.group_shift, p.scale_dtype, simd_lane
                )
                : ink_qdot_1row_strided<FMT, false, 32u>(
                    w_e, s_e, b_e, x_k, row0, p.inter_dim, p.group_shift, p.scale_dtype, simd_lane
                );
            lane_sum0 = fma(alpha, a0, lane_sum0);
        }
    }

    threadgroup float tg_sg0[8];
    threadgroup float tg_sg1[8];
    float sg0 = simd_sum(lane_sum0);
    float sg1 = two_rows ? simd_sum(lane_sum1) : 0.0f;
    if (simd_lane == 0u) {
        tg_sg0[simd_id] = sg0;
        tg_sg1[simd_id] = sg1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum0 = ((tg_sg0[0] + tg_sg0[1]) + (tg_sg0[2] + tg_sg0[3]))
                   + ((tg_sg0[4] + tg_sg0[5]) + (tg_sg0[6] + tg_sg0[7]));
        if (p.fuse_sconv != 0u) {
            ink_apply_static_sconv_channel(
                row0, p.hidden_size, sum0, sconv_w, residual, conv_state, out, copy_dst, 1u, p.copy_mode
            );
        } else {
            out[size_t(tok) * size_t(p.hidden_size) + size_t(row0)] = sum0;
        }
    } else if (tid == 1u && two_rows) {
        float sum1 = ((tg_sg1[0] + tg_sg1[1]) + (tg_sg1[2] + tg_sg1[3]))
                   + ((tg_sg1[4] + tg_sg1[5]) + (tg_sg1[6] + tg_sg1[7]));
        if (p.fuse_sconv != 0u) {
            ink_apply_static_sconv_channel(
                row0 + 1u, p.hidden_size, sum1, sconv_w, residual, conv_state, out, copy_dst, 1u, p.copy_mode
            );
        } else {
            out[size_t(tok) * size_t(p.hidden_size) + size_t(row0 + 1u)] = sum1;
        }
    }
}

template [[host_name("inkling2_moe_qmv_down_combine_nvfp4")]]
kernel void inkling2_moe_qmv_down_combine_kernel<INK_QFMT_NVFP4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const uint*, device const float*, device float*,
    device const bfloat*, device const float*, device float*, device float*,
    constant Inkling2MoeDownParams&, uint3, uint, uint, uint);
template [[host_name("inkling2_moe_qmv_down_combine_mxfp8")]]
kernel void inkling2_moe_qmv_down_combine_kernel<INK_QFMT_MXFP8>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const uint*, device const float*, device float*,
    device const bfloat*, device const float*, device float*, device float*,
    constant Inkling2MoeDownParams&, uint3, uint, uint, uint);
template [[host_name("inkling2_moe_qmv_down_combine_affine4")]]
kernel void inkling2_moe_qmv_down_combine_kernel<INK_QFMT_AFFINE4>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const float*, device const uint*, device const float*, device float*,
    device const bfloat*, device const float*, device float*, device float*,
    constant Inkling2MoeDownParams&, uint3, uint, uint, uint);

// BF16 dense variant of 4-simdgroup expert-split MoE down+combine (+ optional decode mlp_sconv).
// Dispatch: groups = (ceil(hidden_size / 2), 1, seq_len), tg = (128, 1, 1).
kernel void inkling2_moe_qmv_down_combine_bf16(
    device const bfloat* w [[buffer(0)]],
    device const float* expert_act [[buffer(1)]],
    device const uint* topk_idx [[buffer(2)]],
    device const float* topk_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const bfloat* sconv_w [[buffer(5)]],
    device const float* residual [[buffer(6)]],
    device float* conv_state [[buffer(7)]],
    device float* copy_dst [[buffer(8)]],
    constant Inkling2MoeDownParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_pos.x * 2u;
    uint tok = tg_pos.z;
    if (row0 >= p.hidden_size || tok >= p.seq_len) {
        return;
    }

    bool vec8_fast = (p.align_flags & 1u) != 0u;
    bool two_rows = (row0 + 1u < p.hidden_size);
    size_t inter_sz = size_t(p.inter_dim);
    size_t exp_elems = size_t(p.hidden_size) * inter_sz;
    float lane_sum0 = 0.0f;
    float lane_sum1 = 0.0f;

    for (uint k = simd_id; k < p.top_k; k += 4u) {
        uint slot = tok * p.top_k + k;
        uint e = topk_idx[slot];
        float alpha = topk_w[slot];
        device const bfloat* w0 = w + size_t(e) * exp_elems + size_t(row0) * inter_sz;
        device const float* x_k = expert_act + size_t(slot) * inter_sz;
        if (two_rows) {
            float a0, a1;
            ink_bf16_dot_2row_partial<32u>(w0, w0 + inter_sz, x_k, p.inter_dim, vec8_fast, simd_lane, a0, a1);
            lane_sum0 = fma(alpha, a0, lane_sum0);
            lane_sum1 = fma(alpha, a1, lane_sum1);
        } else {
            float a0 = ink_bf16_dot_1row_partial<32u>(w0, x_k, p.inter_dim, vec8_fast, simd_lane);
            lane_sum0 = fma(alpha, a0, lane_sum0);
        }
    }

    threadgroup float tg_sg0[4];
    threadgroup float tg_sg1[4];
    float sg0 = simd_sum(lane_sum0);
    float sg1 = two_rows ? simd_sum(lane_sum1) : 0.0f;
    if (simd_lane == 0u) {
        tg_sg0[simd_id] = sg0;
        tg_sg1[simd_id] = sg1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum0 = (tg_sg0[0] + tg_sg0[1]) + (tg_sg0[2] + tg_sg0[3]);
        float sum1 = (tg_sg1[0] + tg_sg1[1]) + (tg_sg1[2] + tg_sg1[3]);
        if (p.fuse_sconv != 0u) {
            ink_apply_static_sconv_channel(
                row0, p.hidden_size, sum0, sconv_w, residual, conv_state, out, copy_dst, 1u, p.copy_mode
            );
            if (two_rows) {
                ink_apply_static_sconv_channel(
                    row0 + 1u, p.hidden_size, sum1, sconv_w, residual, conv_state, out, copy_dst, 1u, p.copy_mode
                );
            }
        } else {
            device float* out_tok = out + size_t(tok) * size_t(p.hidden_size);
            out_tok[row0] = sum0;
            if (two_rows) {
                out_tok[row0 + 1u] = sum1;
            }
        }
    }
}

// ============================================================================
// 6. Final Logit Softcap (for full-logits prefill, KL eval, and min_p sampling)
// ============================================================================

struct Inkling2SoftcapParams {
    uint count;
    float softcap;
};

kernel void inkling2_logit_softcap_inplace_f32(
    device float* logits [[buffer(0)]],
    constant Inkling2SoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count && p.softcap > 0.0f) {
        logits[gid] = tanh(precise::divide(logits[gid], p.softcap)) * p.softcap;
    }
}
