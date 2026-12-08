#include <metal_stdlib>
using namespace metal;

// MLP, embedding gather, BF16 GEMM (prefill), decode BF16 GEMV variants,
// fused residual_add+rmsnorm, fused row-interleaved gate+up+SwiGLU GEMV,
// fused lm_head + logsumexp, and zero-logit-buffer FlashSampling (Gumbel-Max).

// ============================================================================
// Common vector / BF16 bit-unpack / activation helpers
// ============================================================================

static inline float hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// Unpack 8 little-endian BF16 weights from one 128-bit `uint4` load into two `float4` vectors
// using pure integer bit-shifts (no narrow loads or type-conversion stalls).
// Layout in each 32-bit word `u.{x,y,z,w}`:
//   low  16 bits = even BF16 element -> `word << 16u`
//   high 16 bits = odd  BF16 element -> `word & 0xFFFF0000u`
static inline void unpack_bf16x8(uint4 u, thread float4& lo, thread float4& hi) {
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

static inline float silu_f32(float g) {
    if (g >= 0.0f) {
        return g / (1.0f + exp(-g));
    } else {
        float e = exp(g);
        return g * (e / (1.0f + e));
    }
}

// ============================================================================
// 1. Embedding gather (zero-copy mmap BF16 -> FP32)
// ============================================================================

struct EmbedGatherParams {
    uint vocab_size;
    uint hidden_size;
    uint seq_len;
    uint table_byte_rem; // table_offset - (table_offset & ~15)
    uint out_byte_rem;   // out_offset - (out_offset & ~15)
};

// Gather `seq_len` rows of BF16 embeddings into FP32 output.
// Supports arbitrary byte offsets into zero-copy mmap safetensors buffers:
// - Uses vectorized `bfloat4 -> float4` when aligned and full 4-element chunk.
// - Falls back cleanly to 2-byte `bfloat` or unaligned byte loads for tails / odd offsets.
// - Zero-fills `out` if `tok >= p.vocab_size` so stale hidden state is never left behind.
kernel void embed_gather_bf16(
    device const uchar* table_raw [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device uchar* out_raw [[buffer(2)]],
    constant EmbedGatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint tok_idx = gid.y;
    uint c0 = gid.x * 4u;
    if (tok_idx >= p.seq_len || c0 >= p.hidden_size) {
        return;
    }

    size_t out_row_byte_off = size_t(p.out_byte_rem) + size_t(tok_idx) * size_t(p.hidden_size) * 4ul;
    bool full_vec = (c0 + 4u <= p.hidden_size);
    bool dst_aligned16 = ((out_row_byte_off & 15ul) == 0ul);

    uint tok = token_ids[tok_idx];
    if (tok >= p.vocab_size) {
        if (full_vec && dst_aligned16) {
            device float4* dst4 = reinterpret_cast<device float4*>(out_raw + out_row_byte_off);
            dst4[gid.x] = float4(0.0f);
        } else {
            device float* dst = reinterpret_cast<device float*>(out_raw + out_row_byte_off);
            uint end = min(c0 + 4u, p.hidden_size);
            for (uint c = c0; c < end; ++c) {
                dst[c] = 0.0f;
            }
        }
        return;
    }

    size_t row_byte_off = size_t(p.table_byte_rem) + size_t(tok) * size_t(p.hidden_size) * 2ul;
    bool src_aligned8 = ((row_byte_off & 7ul) == 0ul);

    if (full_vec && src_aligned8) {
        device const bfloat4* src4 =
            reinterpret_cast<device const bfloat4*>(table_raw + row_byte_off);
        float4 vals = float4(src4[gid.x]);
        if (dst_aligned16) {
            device float4* dst4 = reinterpret_cast<device float4*>(out_raw + out_row_byte_off);
            dst4[gid.x] = vals;
        } else {
            device float* dst = reinterpret_cast<device float*>(out_raw + out_row_byte_off);
            dst[c0] = vals.x;
            dst[c0 + 1u] = vals.y;
            dst[c0 + 2u] = vals.z;
            dst[c0 + 3u] = vals.w;
        }
        return;
    }

    device float* dst = reinterpret_cast<device float*>(out_raw + out_row_byte_off);
    uint end = min(c0 + 4u, p.hidden_size);

    if ((row_byte_off & 1ul) == 0ul) {
        device const bfloat* src = reinterpret_cast<device const bfloat*>(table_raw + row_byte_off);
        for (uint c = c0; c < end; ++c) {
            dst[c] = float(src[c]);
        }
    } else {
        device const uchar* src_b = table_raw + row_byte_off;
        for (uint c = c0; c < end; ++c) {
            size_t b = size_t(c) * 2ul;
            ushort bits = ushort(src_b[b]) | (ushort(src_b[b + 1ul]) << 8);
            dst[c] = float(as_type<bfloat>(bits));
        }
    }
}

// ============================================================================
// 2. Multi-row BF16 prefill GEMM (zero-spill mixed-precision f32 * bf16 -> f32)
//    + high-occupancy BN=32 variant
//    + fused row-interleaved Gate+Up+SwiGLU prefill GEMM
//    + fused 4-way / 3-way split-output stacked prefill GEMM
// ============================================================================

struct GemmBf16Params {
    uint rows;
    uint out_dim;
    uint in_dim;
    uint align_flags; // bit 0: x_vec4 (x_off%16==0 && in_dim%4==0)
                      // bit 1: w_vec4 (w_off%8==0  && in_dim%4==0)
                      // bit 2: w_vec8 (w_off%16==0 && in_dim%8==0)
};

struct GemmBf16SwigluParams {
    uint rows;
    uint inter;
    uint in_dim;
    uint align_flags;
};

struct GemmBf16Split4Params {
    uint rows;
    uint in_dim;
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint align_flags;
    uint _pad;
};

constant uint GEMM_BM = 32u;
constant uint GEMM_BN = 64u;
constant uint GEMM_BN32 = 32u;
constant uint GEMM_BK = 64u;
constant uint GEMM_AS_STRIDE = 68u;    // 64 + 4 floats (272 B = 17*16 B; avoids 32-way bank conflicts)
constant uint GEMM_BS_STRIDE = 72u;    // 64 + 8 bfloats (144 B = 9*16 B; 36 banks -> zero bank conflicts)
constant uint GEMM_OUT_STRIDE64 = 68u; // 64 + 4 floats (32 * 68 * 4 = 8,704 B <= 64 * 72 * 2 = 9,216 B)
constant uint GEMM_OUT_STRIDE32 = 36u; // 32 + 4 floats (32 * 36 * 4 = 4,608 B == 32 * 72 * 2 = 4,608 B)

// 16-byte-aligned threadgroup storage aliasing BF16 weight tile `bs` with FP32 epilogue `out_tile`.
union GemmBAndOut64 {
    bfloat bs[GEMM_BN][GEMM_BS_STRIDE];           // 9,216 B
    float out_tile[GEMM_BM][GEMM_OUT_STRIDE64];   // 8,704 B
    uint4 _align16[1];
};

union GemmBAndOut32 {
    bfloat bs[GEMM_BN32][GEMM_BS_STRIDE];         // 4,608 B
    float out_tile[GEMM_BM][GEMM_OUT_STRIDE32];   // 4,608 B
    uint4 _align16[1];
};

union GemmATile {
    float as[GEMM_BM][GEMM_AS_STRIDE];            // 8,704 B
    uint4 _align16[1];
};

// Cooperatively load [32, 64] FP32 activation tile into `As[32][68]` (4 float4 chunks / thread).
static inline __attribute__((always_inline)) void gemm_load_as_tile(
    threadgroup float (&As)[GEMM_BM][GEMM_AS_STRIDE],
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
    uint lm0 = tid >> 4u;          // 0..7 (steps by +8 per iter)
    uint lk = (tid & 15u) << 2u;   // 0, 4, 8, ..., 60 (invariant across iters!)

    if (x_vec4 && m_base + GEMM_BM <= rows && k_base + GEMM_BK <= in_dim) {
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

// Cooperatively load [BN_ROWS, 64] BF16 weight tile into `Bs[BN_ROWS][72]`.
// Each 64-BF16 row is 128 B (exact Apple Silicon cache line) loaded as 8x 128-bit `uint4`
// when `w_vec8` holds, with clean `bfloat4` and scalar tail fallbacks.
template <uint BN_ROWS>
static inline __attribute__((always_inline)) void gemm_load_bs_tile(
    threadgroup bfloat (&Bs)[BN_ROWS][GEMM_BS_STRIDE],
    device const bfloat* w,
    uint n_base,
    uint k_base,
    uint total_out,
    uint in_dim,
    uint align_flags,
    uint tid
) {
    constexpr uint ITERS = (BN_ROWS * (GEMM_BK / 8u)) / 128u; // 4 for BN=64, 2 for BN=32
    size_t in_dim_sz = size_t(in_dim);
    bool w_vec8 = (align_flags & 4u) != 0u;
    bool w_vec4 = (align_flags & 2u) != 0u;
    uint ln0 = tid >> 3u;         // 0..15 (steps by +16 per iter)
    uint lk = (tid & 7u) << 3u;   // 0, 8, 16, 24, 32, 40, 48, 56 (invariant across iters!)

    if (w_vec8 && n_base + BN_ROWS <= total_out && k_base + GEMM_BK <= in_dim) {
        size_t base_idx = size_t(n_base + ln0) * in_dim_sz + size_t(k_base + lk);
        size_t step16 = 16ul * in_dim_sz;
        threadgroup bfloat* bs_base = &Bs[0][0] + ln0 * GEMM_BS_STRIDE + lk;
        uint4 u0 = *reinterpret_cast<device const uint4*>(w + base_idx);
        uint4 u1 = *reinterpret_cast<device const uint4*>(w + base_idx + step16);
        if (ITERS == 4u) {
            uint4 u2 = *reinterpret_cast<device const uint4*>(w + base_idx + step16 * 2ul);
            uint4 u3 = *reinterpret_cast<device const uint4*>(w + base_idx + step16 * 3ul);
            *reinterpret_cast<threadgroup uint4*>(bs_base) = u0;
            *reinterpret_cast<threadgroup uint4*>(bs_base + 16u * GEMM_BS_STRIDE) = u1;
            *reinterpret_cast<threadgroup uint4*>(bs_base + 32u * GEMM_BS_STRIDE) = u2;
            *reinterpret_cast<threadgroup uint4*>(bs_base + 48u * GEMM_BS_STRIDE) = u3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(bs_base) = u0;
            *reinterpret_cast<threadgroup uint4*>(bs_base + 16u * GEMM_BS_STRIDE) = u1;
        }
        return;
    }

    uint gk = k_base + lk;
    #pragma unroll
    for (uint iter = 0u; iter < ITERS; ++iter) {
        uint ln = ln0 + iter * 16u;
        uint gn = n_base + ln;

        if (gn < total_out && gk < in_dim) {
            if (w_vec8) {
                device const uint4* w_u4 =
                    reinterpret_cast<device const uint4*>(w + size_t(gn) * in_dim_sz);
                *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk]) = w_u4[gk >> 3u];
            } else if (w_vec4) {
                device const bfloat4* w_v4 =
                    reinterpret_cast<device const bfloat4*>(w + size_t(gn) * in_dim_sz);
                uint v4_idx = gk >> 2u;
                *reinterpret_cast<threadgroup bfloat4*>(&Bs[ln][lk]) = w_v4[v4_idx];
                *reinterpret_cast<threadgroup bfloat4*>(&Bs[ln][lk + 4u]) =
                    (gk + 4u < in_dim) ? w_v4[v4_idx + 1u] : bfloat4(bfloat(0.0f));
            } else {
                device const bfloat* w_row = w + size_t(gn) * in_dim_sz;
                #pragma unroll
                for (uint d = 0u; d < 8u; ++d) {
                    Bs[ln][lk + d] = (gk + d < in_dim) ? w_row[gk + d] : bfloat(0.0f);
                }
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(&Bs[ln][lk]) = uint4(0u);
        }
    }
}

// Unrolled mixed-precision MMA step for BN=64 (8 scalar accumulators -> ZERO stack `alloca`).
static inline __attribute__((always_inline)) void gemm_mma_step_bn64(
    threadgroup const float (&As)[GEMM_BM][GEMM_AS_STRIDE],
    threadgroup const bfloat (&Bs)[GEMM_BN][GEMM_BS_STRIDE],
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

    for (uint kk = 0u; kk < GEMM_BK; kk += 8u) {
        simdgroup_float8x8 a0;
        simdgroup_float8x8 a1;
        simdgroup_bfloat8x8 b0;
        simdgroup_bfloat8x8 b1;
        simdgroup_bfloat8x8 b2;
        simdgroup_bfloat8x8 b3;

        simdgroup_load(a0, &As[a_row0][kk], GEMM_AS_STRIDE);
        simdgroup_load(a1, &As[a_row1][kk], GEMM_AS_STRIDE);

        simdgroup_load(b0, &Bs[b_col0][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b1, &Bs[b_col0 + 8u][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);

        simdgroup_load(b2, &Bs[b_col0 + 16u][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b3, &Bs[b_col0 + 24u][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(c02, a0, b2, c02);
        simdgroup_multiply_accumulate(c12, a1, b2, c12);
        simdgroup_multiply_accumulate(c03, a0, b3, c03);
        simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }
}

// Unrolled mixed-precision MMA step for BN=32 (4 scalar accumulators -> ZERO stack `alloca`).
static inline __attribute__((always_inline)) void gemm_mma_step_bn32(
    threadgroup const float (&As)[GEMM_BM][GEMM_AS_STRIDE],
    threadgroup const bfloat (&Bs)[GEMM_BN32][GEMM_BS_STRIDE],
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

    for (uint kk = 0u; kk < GEMM_BK; kk += 8u) {
        simdgroup_float8x8 a0;
        simdgroup_float8x8 a1;
        simdgroup_bfloat8x8 b0;
        simdgroup_bfloat8x8 b1;

        simdgroup_load(a0, &As[a_row0][kk], GEMM_AS_STRIDE);
        simdgroup_load(a1, &As[a_row1][kk], GEMM_AS_STRIDE);
        simdgroup_load(b0, &Bs[b_col0][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);
        simdgroup_load(b1, &Bs[b_col0 + 8u][kk], GEMM_BS_STRIDE, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

static inline __attribute__((always_inline)) void gemm_store_direct_bn64(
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

static inline __attribute__((always_inline)) void gemm_store_direct_bn32(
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

static inline __attribute__((always_inline)) void gemm_stage_out_bn64(
    threadgroup float (&out_tile)[GEMM_BM][GEMM_OUT_STRIDE64],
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

    simdgroup_store(c00, &out_tile[r0][col0], GEMM_OUT_STRIDE64);
    simdgroup_store(c01, &out_tile[r0][col0 + 8u], GEMM_OUT_STRIDE64);
    simdgroup_store(c02, &out_tile[r0][col0 + 16u], GEMM_OUT_STRIDE64);
    simdgroup_store(c03, &out_tile[r0][col0 + 24u], GEMM_OUT_STRIDE64);
    simdgroup_store(c10, &out_tile[r1][col0], GEMM_OUT_STRIDE64);
    simdgroup_store(c11, &out_tile[r1][col0 + 8u], GEMM_OUT_STRIDE64);
    simdgroup_store(c12, &out_tile[r1][col0 + 16u], GEMM_OUT_STRIDE64);
    simdgroup_store(c13, &out_tile[r1][col0 + 24u], GEMM_OUT_STRIDE64);
}

static inline __attribute__((always_inline)) void gemm_stage_out_bn32(
    threadgroup float (&out_tile)[GEMM_BM][GEMM_OUT_STRIDE32],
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

    simdgroup_store(c00, &out_tile[r0][col0], GEMM_OUT_STRIDE32);
    simdgroup_store(c01, &out_tile[r0][col0 + 8u], GEMM_OUT_STRIDE32);
    simdgroup_store(c10, &out_tile[r1][col0], GEMM_OUT_STRIDE32);
    simdgroup_store(c11, &out_tile[r1][col0 + 8u], GEMM_OUT_STRIDE32);
}

// Multi-row BF16 linear projection for prefill (BM=32, BN=64, BK=64):
//   Y[r, o] = sum_{k=0..in_dim} X[r, k] * float(W[o, k])
// Zero-spill explicit scalar accumulators (c00..c13), exact FP32 `As`, native BF16 `Bs`
// (`simdgroup_bfloat8x8`) with Metal 3.2 mixed-precision `f32 * bf16 -> f32` MMA.
// Dispatch: 4 simdgroups (128 threads, 2x2 simdgroup layout) per 32x64 output tile.
kernel void gemm_bf16_f32(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemmBf16Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * GEMM_BM;
    uint n_base = tg_id.x * GEMM_BN;
    if (m_base >= p.rows || n_base >= p.out_dim) {
        return;
    }

    threadgroup GemmATile tile_a;
    threadgroup GemmBAndOut64 tile_b;

    uint sg_m = simd_id >> 1u; // 0 or 1 -> 16 rows per simdgroup
    uint sg_n = simd_id & 1u;  // 0 or 1 -> 32 cols per simdgroup

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += GEMM_BK) {
        gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        gemm_load_bs_tile<GEMM_BN>(
            tile_b.bs, w, n_base, k_base, p.out_dim, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        gemm_mma_step_bn64(
            tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13
        );

        if (k_base + GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t out_dim_sz = size_t(p.out_dim);

    // Interior tiles: direct simdgroup_store to device memory (zero SRAM epilogue round-trip).
    if (m_base + GEMM_BM <= p.rows && n_base + GEMM_BN <= p.out_dim) {
        gemm_store_direct_bn64(
            y, out_dim_sz, m_base, n_base, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13
        );
        return;
    }

    // Boundary tiles: wait for final Bs reads, stage into aliased `out_tile`, write valid tails.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 63u;
    uint gn = n_base + ln;
    if (gn < p.out_dim) {
        uint lm_start = tid >> 6u;
        for (uint lm = lm_start; lm < GEMM_BM; lm += 2u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                y[size_t(gm) * out_dim_sz + size_t(gn)] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// High-occupancy BF16 prefill GEMM (BM=32, BN=32, BK=64):
// 4 simdgroups (2x2), 16x16 per simdgroup = 4 scalar accumulators (c00, c01, c10, c11),
// Bs[32][72] = 4.6 KiB (total TG SRAM = 13.0 KiB -> 4 resident TGs/core on M4 Max).
// Doubles grid TG count on small M (<= 64) or narrow N (<= 4096, e.g., down_proj / out_proj / o_proj).
kernel void gemm_bf16_f32_bn32(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemmBf16Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * GEMM_BM;
    uint n_base = tg_id.x * GEMM_BN32;
    if (m_base >= p.rows || n_base >= p.out_dim) {
        return;
    }

    threadgroup GemmATile tile_a;
    threadgroup GemmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u; // 0 or 1 -> 16 rows per simdgroup
    uint sg_n = simd_id & 1u;  // 0 or 1 -> 16 cols per simdgroup

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += GEMM_BK) {
        gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        gemm_load_bs_tile<GEMM_BN32>(
            tile_b.bs, w, n_base, k_base, p.out_dim, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        gemm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t out_dim_sz = size_t(p.out_dim);

    if (m_base + GEMM_BM <= p.rows && n_base + GEMM_BN32 <= p.out_dim) {
        gemm_store_direct_bn32(y, out_dim_sz, m_base, n_base, sg_m, sg_n, c00, c01, c10, c11);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ln = tid & 31u;
    uint gn = n_base + ln;
    if (gn < p.out_dim) {
        uint lm_start = tid >> 5u;
        for (uint lm = lm_start; lm < GEMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                y[size_t(gm) * out_dim_sz + size_t(gn)] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// Fused prefill Gate+Up+SwiGLU GEMM on row-interleaved `w_interleaved [2 * inter, in_dim]`:
//   out[r, o] = silu(dot(W[2*o, :], X[r, :])) * dot(W[2*o + 1, :], X[r, :])
// Each threadgroup computes 32 rows x 64 interleaved weight rows (= 32 SwiGLU output cols),
// stages adjacent `(gate, up)` pairs through `tile_b.out_tile`, and writes coalesced SwiGLU
// outputs directly to `out [rows, inter]` — zero intermediate `gate_up` DRAM traffic!
// Dispatch: `(ceil(inter / 32), ceil(rows / 32), 1)` threadgroups of 128 threads.
kernel void gemm_bf16_f32_swiglu_interleaved(
    device const bfloat* w_interleaved [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GemmBf16SwigluParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_base = tg_id.y * GEMM_BM;
    uint o_base = tg_id.x * 32u;
    if (m_base >= p.rows || o_base >= p.inter) {
        return;
    }

    uint n_base = o_base * 2u;
    uint total_w_rows = p.inter * 2u;

    threadgroup GemmATile tile_a;
    threadgroup GemmBAndOut64 tile_b;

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

    for (uint k_base = 0u; k_base < p.in_dim; k_base += GEMM_BK) {
        gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        gemm_load_bs_tile<GEMM_BN>(
            tile_b.bs, w_interleaved, n_base, k_base, total_w_rows, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        gemm_mma_step_bn64(
            tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13
        );

        if (k_base + GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups x 8 rows = 32 rows; 32 lanes = 32 consecutive output columns (128B bursts!).
    uint lc = tid & 31u;
    uint go = o_base + lc;
    if (go < p.inter) {
        size_t inter_sz = size_t(p.inter);
        uint lm_base = simd_id * 8u;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint lm = lm_base + r;
            uint gm = m_base + lm;
            if (gm < p.rows) {
                float2 gu = *reinterpret_cast<threadgroup const float2*>(
                    &tile_b.out_tile[lm][lc * 2u]
                );
                out[size_t(gm) * inter_sz + size_t(go)] = silu_f32(gu.x) * gu.y;
            }
        }
    }
}

// Fused 4-way (or 3-way when `d3 == 0`) stacked prefill GEMM (BM=32, BN=64, BK=64):
// Projects `X [rows, in_dim]` through stacked `W [d0+d1+d2+d3, in_dim]` in ONE dispatch
// and routes columns `[0..d0) -> y0`, `[d0..d0+d1) -> y1`, `[..+d2) -> y2`, `[..+d3) -> y3`.
// Interior tiles falling strictly inside a single slice direct-store via `simdgroup_store`;
// straddling or edge tiles stage through `tile_b.out_tile` with per-column coalesced routing.
// Any slice with `d_i == 0` is never dereferenced.
kernel void gemm_bf16_f32_split4(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    device float* y3 [[buffer(5)]],
    constant GemmBf16Split4Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint end0 = p.d0;
    uint end1 = end0 + p.d1;
    uint end2 = end1 + p.d2;
    uint total_out = end2 + p.d3;

    uint m_base = tg_id.y * GEMM_BM;
    uint n_base = tg_id.x * GEMM_BN;
    if (m_base >= p.rows || n_base >= total_out) {
        return;
    }

    threadgroup GemmATile tile_a;
    threadgroup GemmBAndOut64 tile_b;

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

    for (uint k_base = 0u; k_base < p.in_dim; k_base += GEMM_BK) {
        gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        gemm_load_bs_tile<GEMM_BN>(
            tile_b.bs, w, n_base, k_base, total_out, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        gemm_mma_step_bn64(
            tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13
        );

        if (k_base + GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Fast path: entire 32x64 tile lies cleanly inside a single output slice -> direct store!
    if (m_base + GEMM_BM <= p.rows) {
        if (n_base + GEMM_BN <= end0) {
            gemm_store_direct_bn64(
                y0, size_t(p.d0), m_base, n_base, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (n_base >= end0 && n_base + GEMM_BN <= end1) {
            gemm_store_direct_bn64(
                y1, size_t(p.d1), m_base, n_base - end0, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (n_base >= end1 && n_base + GEMM_BN <= end2) {
            gemm_store_direct_bn64(
                y2, size_t(p.d2), m_base, n_base - end1, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
        if (n_base >= end2 && n_base + GEMM_BN <= total_out) {
            gemm_store_direct_bn64(
                y3, size_t(p.d3), m_base, n_base - end2, sg_m, sg_n,
                c00, c01, c02, c03, c10, c11, c12, c13
            );
            return;
        }
    }

    // Boundary or split-straddling tile: stage through aliased `out_tile` and route per column.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemm_stage_out_bn64(tile_b.out_tile, sg_m, sg_n, c00, c01, c02, c03, c10, c11, c12, c13);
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
        for (uint lm = lm_start; lm < GEMM_BM; lm += 2u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                dst_buf[size_t(gm) * dst_stride + dst_col] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// High-occupancy BN=32 variant of `gemm_bf16_f32_split4` (BM=32, BN=32, BK=64) for narrower
// stacked projections (`total_out <= 4096`).
kernel void gemm_bf16_f32_split4_bn32(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    device float* y3 [[buffer(5)]],
    constant GemmBf16Split4Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint end0 = p.d0;
    uint end1 = end0 + p.d1;
    uint end2 = end1 + p.d2;
    uint total_out = end2 + p.d3;

    uint m_base = tg_id.y * GEMM_BM;
    uint n_base = tg_id.x * GEMM_BN32;
    if (m_base >= p.rows || n_base >= total_out) {
        return;
    }

    threadgroup GemmATile tile_a;
    threadgroup GemmBAndOut32 tile_b;

    uint sg_m = simd_id >> 1u;
    uint sg_n = simd_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += GEMM_BK) {
        gemm_load_as_tile(tile_a.as, x, m_base, k_base, p.rows, p.in_dim, p.align_flags, tid);
        gemm_load_bs_tile<GEMM_BN32>(
            tile_b.bs, w, n_base, k_base, total_out, p.in_dim, p.align_flags, tid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        gemm_mma_step_bn32(tile_a.as, tile_b.bs, sg_m, sg_n, c00, c01, c10, c11);

        if (k_base + GEMM_BK < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m_base + GEMM_BM <= p.rows) {
        if (n_base + GEMM_BN32 <= end0) {
            gemm_store_direct_bn32(y0, size_t(p.d0), m_base, n_base, sg_m, sg_n, c00, c01, c10, c11);
            return;
        }
        if (n_base >= end0 && n_base + GEMM_BN32 <= end1) {
            gemm_store_direct_bn32(
                y1, size_t(p.d1), m_base, n_base - end0, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (n_base >= end1 && n_base + GEMM_BN32 <= end2) {
            gemm_store_direct_bn32(
                y2, size_t(p.d2), m_base, n_base - end1, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
        if (n_base >= end2 && n_base + GEMM_BN32 <= total_out) {
            gemm_store_direct_bn32(
                y3, size_t(p.d3), m_base, n_base - end2, sg_m, sg_n, c00, c01, c10, c11
            );
            return;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemm_stage_out_bn32(tile_b.out_tile, sg_m, sg_n, c00, c01, c10, c11);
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
        for (uint lm = lm_start; lm < GEMM_BM; lm += 4u) {
            uint gm = m_base + lm;
            if (gm < p.rows) {
                dst_buf[size_t(gm) * dst_stride + dst_col] = tile_b.out_tile[lm][ln];
            }
        }
    }
}

// ============================================================================
// 3. Elementwise SwiGLU, residual add, and fused residual_add + RMSNorm
// ============================================================================

struct ElementwiseParams {
    uint count;
    uint aligned16;
};

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElementwiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i0 = gid * 4u;
    if (i0 >= p.count) {
        return;
    }

    if (p.aligned16 != 0u && i0 + 4u <= p.count) {
        device const float4* g4 = reinterpret_cast<device const float4*>(gate);
        device const float4* u4 = reinterpret_cast<device const float4*>(up);
        device float4* o4 = reinterpret_cast<device float4*>(out);
        float4 g = g4[gid];
        float4 u = u4[gid];
        o4[gid] = float4(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y,
            silu_f32(g.z) * u.z,
            silu_f32(g.w) * u.w
        );
    } else {
        uint end = min(i0 + 4u, p.count);
        for (uint i = i0; i < end; ++i) {
            out[i] = silu_f32(gate[i]) * up[i];
        }
    }
}

// Elementwise SwiGLU on row-interleaved pairs `gate_up[2*i] = gate, gate_up[2*i+1] = up`:
// `out[i] = silu(gate_up[2*i]) * gate_up[2*i+1]`. Lets prefill `gemm_bf16_f32` share the
// exact same row-interleaved `gate_up` matrix as decode `gemv_bf16_swiglu`!
kernel void swiglu_interleaved_f32(
    device const float* gate_up [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ElementwiseParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i0 = gid * 4u;
    if (i0 >= p.count) {
        return;
    }

    if (p.aligned16 != 0u && i0 + 4u <= p.count) {
        device const float4* in4 = reinterpret_cast<device const float4*>(gate_up);
        device float4* o4 = reinterpret_cast<device float4*>(out);
        float4 p01 = in4[gid * 2u];
        float4 p23 = in4[gid * 2u + 1u];
        o4[gid] = float4(
            silu_f32(p01.x) * p01.y,
            silu_f32(p01.z) * p01.w,
            silu_f32(p23.x) * p23.y,
            silu_f32(p23.z) * p23.w
        );
    } else {
        uint end = min(i0 + 4u, p.count);
        for (uint i = i0; i < end; ++i) {
            out[i] = silu_f32(gate_up[2u * i]) * gate_up[2u * i + 1u];
        }
    }
}

// In-place residual add: dst[i] += src[i].
kernel void residual_add_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant ElementwiseParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i0 = gid * 4u;
    if (i0 >= p.count) {
        return;
    }

    if (p.aligned16 != 0u && i0 + 4u <= p.count) {
        device float4* d4 = reinterpret_cast<device float4*>(dst);
        device const float4* s4 = reinterpret_cast<device const float4*>(src);
        d4[gid] += s4[gid];
    } else {
        uint end = min(i0 + 4u, p.count);
        for (uint i = i0; i < end; ++i) {
            dst[i] += src[i];
        }
    }
}

struct ResidualAddRmsNormParams {
    uint cols;
    float eps;
    uint add_one;   // 1 for Qwen3.5 zero-centered RMSNorm: scale = (1 + w)
    uint aligned16; // 1 iff all pointers 16B aligned && cols % 4 == 0
};

// Single-pass fused residual add + RMSNorm:
//   h[r, c] += delta[r, c]
//   norm_out[r, c] = h[r, c] * rsqrt(mean(h[r, :]^2) + eps) * (w[c] + (add_one ? 1 : 0))
// Dispatch: (rows, 1, 1) threadgroups of (256, 1, 1) threads.
// Fast path (`cols <= 4096 && aligned16`): caches up to 4 float4 values per thread
// (4 * 4 * 256 = 4096 floats) in registers, writing updated `h` and `norm_out` without
// ever re-reading `h` from DRAM.
kernel void residual_add_rmsnorm_f32(
    device float* h [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* norm_out [[buffer(3)]],
    constant ResidualAddRmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    size_t row_off = size_t(row) * size_t(p.cols);
    threadgroup float partial[32];
    uint num_simd = (tg_size + 31u) / 32u;
    float offset = (p.add_one != 0u) ? 1.0f : 0.0f;

    if (p.aligned16 != 0u && p.cols <= 4096u && tg_size == 256u) {
        uint vec4_cols = p.cols >> 2u;
        device float4* h4 = reinterpret_cast<device float4*>(h + row_off);
        device const float4* d4 = reinterpret_cast<device const float4*>(delta + row_off);
        device const float4* w4 = reinterpret_cast<device const float4*>(w);
        device float4* out4 = reinterpret_cast<device float4*>(norm_out + row_off);

        float4 reg_h[4];
        float4 sq_acc = float4(0.0f);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < vec4_cols) {
                float4 v = h4[idx] + d4[idx];
                h4[idx] = v;
                reg_h[k] = v;
                sq_acc = fma(v, v, sq_acc);
            }
        }

        float sum_sq = simd_sum(hsum4(sq_acc));
        if (simd_lane == 0u) {
            partial[simd_id] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float val = (simd_lane < 8u) ? partial[simd_lane] : 0.0f;
            float total = simd_sum(val);
            if (simd_lane == 0u) {
                partial[0] = rsqrt(total / float(p.cols) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = partial[0];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < vec4_cols) {
                out4[idx] = (reg_h[k] * inv_rms) * (w4[idx] + offset);
            }
        }
        return;
    }

    // General fallback for cols > 4096 or unaligned pointers/tails.
    device float* h_row = h + row_off;
    device const float* d_row = delta + row_off;
    device float* out_row = norm_out + row_off;

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float v = h_row[c] + d_row[c];
        h_row[c] = v;
        sum_sq = fma(v, v, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        partial[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (simd_lane < num_simd) ? partial[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0u) {
            partial[0] = rsqrt(total / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];
    for (uint c = tid; c < p.cols; c += tg_size) {
        out_row[c] = (h_row[c] * inv_rms) * (w[c] + offset);
    }
}

// ============================================================================
// 4. Fused row-interleaved Gate+Up+SwiGLU decode GEMV (zero intermediate DRAM!)
// ============================================================================

struct GemvSwigluParams {
    uint inter_dim;
    uint in_dim;
    uint align_mode; // 2 = uint4 (8 BF16), 1 = bfloat4 (4 BF16), 0 = scalar
    uint _pad;
};

// Fused decode MLP projection:
//   w_interleaved has shape [2 * inter_dim, in_dim] (bf16), where:
//     row 2*r     = gate_proj[r, :]
//     row 2*r + 1 = up_proj[r, :]
//   out[r] = silu(dot(gate_proj[r, :], x)) * dot(up_proj[r, :], x)
// Dispatch: (ceil(inter_dim / 4), 1, 1) threadgroups of 4 simdgroups (128 threads).
// Each simdgroup owns 1 output index `r`, loading `x` ONCE into registers and
// streaming adjacent gate & up rows simultaneously.
kernel void gemv_bf16_swiglu(
    device const bfloat* w_interleaved [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GemvSwigluParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint r = tg_id * 4u + simd_id;
    if (r >= p.inter_dim) {
        return;
    }

    size_t in_dim_sz = size_t(p.in_dim);
    device const bfloat* w_gate = w_interleaved + (size_t(r) * 2ul) * in_dim_sz;
    device const bfloat* w_up = w_gate + in_dim_sz;

    float g_lane = 0.0f;
    float u_lane = 0.0f;

    if (p.align_mode == 2u) {
        uint vec8_cols = p.in_dim >> 3u;
        device const uint4* wg_u4 = reinterpret_cast<device const uint4*>(w_gate);
        device const uint4* wu_u4 = reinterpret_cast<device const uint4*>(w_up);
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        float4 acc_g = float4(0.0f);
        float4 acc_u = float4(0.0f);
        for (uint i = simd_lane; i < vec8_cols; i += 32u) {
            float4 xf0 = x_vec[i * 2u];
            float4 xf1 = x_vec[i * 2u + 1u];
            float4 gl, gh, ul, uh;
            unpack_bf16x8(wg_u4[i], gl, gh);
            unpack_bf16x8(wu_u4[i], ul, uh);
            acc_g = fma(gl, xf0, acc_g);
            acc_g = fma(gh, xf1, acc_g);
            acc_u = fma(ul, xf0, acc_u);
            acc_u = fma(uh, xf1, acc_u);
        }
        g_lane = hsum4(acc_g);
        u_lane = hsum4(acc_u);
    } else if (p.align_mode == 1u) {
        uint vec4_cols = p.in_dim >> 2u;
        device const bfloat4* wg_v4 = reinterpret_cast<device const bfloat4*>(w_gate);
        device const bfloat4* wu_v4 = reinterpret_cast<device const bfloat4*>(w_up);
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        float4 acc_g = float4(0.0f);
        float4 acc_u = float4(0.0f);
        for (uint i = simd_lane; i < vec4_cols; i += 32u) {
            float4 xf = x_vec[i];
            acc_g = fma(float4(wg_v4[i]), xf, acc_g);
            acc_u = fma(float4(wu_v4[i]), xf, acc_u);
        }
        g_lane = hsum4(acc_g);
        u_lane = hsum4(acc_u);
    } else {
        for (uint c = simd_lane; c < p.in_dim; c += 32u) {
            float xv = x[c];
            g_lane = fma(float(w_gate[c]), xv, g_lane);
            u_lane = fma(float(w_up[c]), xv, u_lane);
        }
    }

    float g = simd_sum(g_lane);
    float u = simd_sum(u_lane);
    if (simd_lane == 0u) {
        out[r] = silu_f32(g) * u;
    }
}

// ============================================================================
// 5. Decode BF16 GEMV Hardware Race Variants (B, C, D, + bonus E)
// ============================================================================

struct GemvFastParams {
    uint rows;
    uint cols;
    uint align_mode; // 2 = uint4 (8 BF16), 1 = bfloat4 (4 BF16), 0 = scalar
    uint _pad;
};

// Variant B: 2 output rows per simdgroup (8 rows/TG) using 64-bit `bfloat4` loads.
// Reuses `float4 xf = x_vec[i]` across 2 adjacent rows in registers.
kernel void gemv_bf16_2row(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvFastParams& p [[buffer(3)]],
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
    device const bfloat* w0 = w + size_t(row0) * cols_sz;

    if (p.align_mode >= 1u) {
        uint vec4_cols = p.cols >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        device const bfloat4* w0_v4 = reinterpret_cast<device const bfloat4*>(w0);

        if (has_row1) {
            device const bfloat4* w1_v4 = reinterpret_cast<device const bfloat4*>(w0 + cols_sz);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                float4 xf = x_vec[i];
                acc0 = fma(float4(w0_v4[i]), xf, acc0);
                acc1 = fma(float4(w1_v4[i]), xf, acc1);
            }
            float s0 = simd_sum(hsum4(acc0));
            float s1 = simd_sum(hsum4(acc1));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row1] = s1;
            }
        } else {
            float4 acc0 = float4(0.0f);
            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                acc0 = fma(float4(w0_v4[i]), x_vec[i], acc0);
            }
            float s0 = simd_sum(hsum4(acc0));
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
        return;
    }

    // Scalar fallback for unaligned offsets or non-multiple-of-4 cols.
    if (has_row1) {
        device const bfloat* w1 = w0 + cols_sz;
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            float xv = x[c];
            s0 = fma(float(w0[c]), xv, s0);
            s1 = fma(float(w1[c]), xv, s1);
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
            s0 = fma(float(w0[c]), x[c], s0);
        }
        s0 = simd_sum(s0);
        if (simd_lane == 0u) {
            y[row0] = s0;
        }
    }
}

// Variant C (THE WEIRD ONE!): 2 output rows per simdgroup (8 rows/TG) loading
// 128-bit `uint4` (= 8 BF16 weights!) per instruction and unpacking via integer
// bit-shifts (`u << 16u`, `u & 0xFFFF0000u`) while reusing 2 x float4 of `x`.
// Falls back cleanly to `bfloat4` (align_mode == 1) or scalar (align_mode == 0).
kernel void gemv_bf16_uint4_2row(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvFastParams& p [[buffer(3)]],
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
    device const bfloat* w0 = w + size_t(row0) * cols_sz;

    if (p.align_mode == 2u) {
        uint vec8_cols = p.cols >> 3u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0);

        if (has_row1) {
            device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w0 + cols_sz);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                float4 xf0 = x_vec[i * 2u];
                float4 xf1 = x_vec[i * 2u + 1u];
                float4 w0l, w0h, w1l, w1h;
                unpack_bf16x8(w0_u4[i], w0l, w0h);
                unpack_bf16x8(w1_u4[i], w1l, w1h);
                acc0 = fma(w0l, xf0, acc0);
                acc0 = fma(w0h, xf1, acc0);
                acc1 = fma(w1l, xf0, acc1);
                acc1 = fma(w1h, xf1, acc1);
            }
            float s0 = simd_sum(hsum4(acc0));
            float s1 = simd_sum(hsum4(acc1));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row1] = s1;
            }
        } else {
            float4 acc0 = float4(0.0f);
            for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                float4 xf0 = x_vec[i * 2u];
                float4 xf1 = x_vec[i * 2u + 1u];
                float4 w0l, w0h;
                unpack_bf16x8(w0_u4[i], w0l, w0h);
                acc0 = fma(w0l, xf0, acc0);
                acc0 = fma(w0h, xf1, acc0);
            }
            float s0 = simd_sum(hsum4(acc0));
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
        return;
    }

    if (p.align_mode == 1u) {
        uint vec4_cols = p.cols >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        device const bfloat4* w0_v4 = reinterpret_cast<device const bfloat4*>(w0);
        if (has_row1) {
            device const bfloat4* w1_v4 = reinterpret_cast<device const bfloat4*>(w0 + cols_sz);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                float4 xf = x_vec[i];
                acc0 = fma(float4(w0_v4[i]), xf, acc0);
                acc1 = fma(float4(w1_v4[i]), xf, acc1);
            }
            float s0 = simd_sum(hsum4(acc0));
            float s1 = simd_sum(hsum4(acc1));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row1] = s1;
            }
        } else {
            float4 acc0 = float4(0.0f);
            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                acc0 = fma(float4(w0_v4[i]), x_vec[i], acc0);
            }
            float s0 = simd_sum(hsum4(acc0));
            if (simd_lane == 0u) {
                y[row0] = s0;
            }
        }
        return;
    }

    // Scalar fallback.
    if (has_row1) {
        device const bfloat* w1 = w0 + cols_sz;
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            float xv = x[c];
            s0 = fma(float(w0[c]), xv, s0);
            s1 = fma(float(w1[c]), xv, s1);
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
            s0 = fma(float(w0[c]), x[c], s0);
        }
        s0 = simd_sum(s0);
        if (simd_lane == 0u) {
            y[row0] = s0;
        }
    }
}

// Variant D: 4 output rows per simdgroup (16 rows/TG) using 64-bit `bfloat4` loads,
// reusing `float4 xf = x_vec[i]` 4x in registers.
kernel void gemv_bf16_4row(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvFastParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 16u + simd_id * 4u;
    if (row0 >= p.rows) {
        return;
    }
    size_t cols_sz = size_t(p.cols);
    device const bfloat* w0 = w + size_t(row0) * cols_sz;

    if (p.align_mode >= 1u) {
        uint vec4_cols = p.cols >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        if (row0 + 3u < p.rows) {
            device const bfloat4* w0_v4 = reinterpret_cast<device const bfloat4*>(w0);
            device const bfloat4* w1_v4 = reinterpret_cast<device const bfloat4*>(w0 + cols_sz);
            device const bfloat4* w2_v4 = reinterpret_cast<device const bfloat4*>(w0 + cols_sz * 2ul);
            device const bfloat4* w3_v4 = reinterpret_cast<device const bfloat4*>(w0 + cols_sz * 3ul);

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            float4 acc3 = float4(0.0f);

            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                float4 xf = x_vec[i];
                acc0 = fma(float4(w0_v4[i]), xf, acc0);
                acc1 = fma(float4(w1_v4[i]), xf, acc1);
                acc2 = fma(float4(w2_v4[i]), xf, acc2);
                acc3 = fma(float4(w3_v4[i]), xf, acc3);
            }
            float s0 = simd_sum(hsum4(acc0));
            float s1 = simd_sum(hsum4(acc1));
            float s2 = simd_sum(hsum4(acc2));
            float s3 = simd_sum(hsum4(acc3));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row0 + 1u] = s1;
                y[row0 + 2u] = s2;
                y[row0 + 3u] = s3;
            }
        } else {
            uint rem = p.rows - row0;
            for (uint r_off = 0u; r_off < rem; ++r_off) {
                device const bfloat4* wr_v4 =
                    reinterpret_cast<device const bfloat4*>(w0 + size_t(r_off) * cols_sz);
                float4 acc = float4(0.0f);
                for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                    acc = fma(float4(wr_v4[i]), x_vec[i], acc);
                }
                float s = simd_sum(hsum4(acc));
                if (simd_lane == 0u) {
                    y[row0 + r_off] = s;
                }
            }
        }
        return;
    }

    // Scalar fallback.
    uint rem = min(4u, p.rows - row0);
    for (uint r_off = 0u; r_off < rem; ++r_off) {
        device const bfloat* wr = w0 + size_t(r_off) * cols_sz;
        float s = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            s = fma(float(wr[c]), x[c], s);
        }
        s = simd_sum(s);
        if (simd_lane == 0u) {
            y[row0 + r_off] = s;
        }
    }
}

// Bonus Variant E: 4 output rows per simdgroup (16 rows/TG) using 128-bit `uint4` loads
// + integer bit-shift unpack, reusing 2 x float4 of `x` across 4 rows!
kernel void gemv_bf16_uint4_4row(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvFastParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tg_id * 16u + simd_id * 4u;
    if (row0 >= p.rows) {
        return;
    }
    size_t cols_sz = size_t(p.cols);
    device const bfloat* w0 = w + size_t(row0) * cols_sz;

    if (p.align_mode == 2u) {
        uint vec8_cols = p.cols >> 3u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        if (row0 + 3u < p.rows) {
            device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0);
            device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w0 + cols_sz);
            device const uint4* w2_u4 = reinterpret_cast<device const uint4*>(w0 + cols_sz * 2ul);
            device const uint4* w3_u4 = reinterpret_cast<device const uint4*>(w0 + cols_sz * 3ul);

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            float4 acc3 = float4(0.0f);

            for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                float4 xf0 = x_vec[i * 2u];
                float4 xf1 = x_vec[i * 2u + 1u];
                float4 wl, wh;

                unpack_bf16x8(w0_u4[i], wl, wh);
                acc0 = fma(wl, xf0, acc0);
                acc0 = fma(wh, xf1, acc0);

                unpack_bf16x8(w1_u4[i], wl, wh);
                acc1 = fma(wl, xf0, acc1);
                acc1 = fma(wh, xf1, acc1);

                unpack_bf16x8(w2_u4[i], wl, wh);
                acc2 = fma(wl, xf0, acc2);
                acc2 = fma(wh, xf1, acc2);

                unpack_bf16x8(w3_u4[i], wl, wh);
                acc3 = fma(wl, xf0, acc3);
                acc3 = fma(wh, xf1, acc3);
            }
            float s0 = simd_sum(hsum4(acc0));
            float s1 = simd_sum(hsum4(acc1));
            float s2 = simd_sum(hsum4(acc2));
            float s3 = simd_sum(hsum4(acc3));
            if (simd_lane == 0u) {
                y[row0] = s0;
                y[row0 + 1u] = s1;
                y[row0 + 2u] = s2;
                y[row0 + 3u] = s3;
            }
        } else {
            uint rem = p.rows - row0;
            for (uint r_off = 0u; r_off < rem; ++r_off) {
                device const uint4* wr_u4 =
                    reinterpret_cast<device const uint4*>(w0 + size_t(r_off) * cols_sz);
                float4 acc = float4(0.0f);
                for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                    float4 xf0 = x_vec[i * 2u];
                    float4 xf1 = x_vec[i * 2u + 1u];
                    float4 wl, wh;
                    unpack_bf16x8(wr_u4[i], wl, wh);
                    acc = fma(wl, xf0, acc);
                    acc = fma(wh, xf1, acc);
                }
                float s = simd_sum(hsum4(acc));
                if (simd_lane == 0u) {
                    y[row0 + r_off] = s;
                }
            }
        }
        return;
    }

    if (p.align_mode == 1u) {
        uint vec4_cols = p.cols >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        uint rem = min(4u, p.rows - row0);
        for (uint r_off = 0u; r_off < rem; ++r_off) {
            device const bfloat4* wr_v4 =
                reinterpret_cast<device const bfloat4*>(w0 + size_t(r_off) * cols_sz);
            float4 acc = float4(0.0f);
            for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                acc = fma(float4(wr_v4[i]), x_vec[i], acc);
            }
            float s = simd_sum(hsum4(acc));
            if (simd_lane == 0u) {
                y[row0 + r_off] = s;
            }
        }
        return;
    }

    uint rem = min(4u, p.rows - row0);
    for (uint r_off = 0u; r_off < rem; ++r_off) {
        device const bfloat* wr = w0 + size_t(r_off) * cols_sz;
        float s = 0.0f;
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            s = fma(float(wr[c]), x[c], s);
        }
        s = simd_sum(s);
        if (simd_lane == 0u) {
            y[row0 + r_off] = s;
        }
    }
}

// ============================================================================
// 6. Fused BF16 lm_head + online logsumexp + argmax (2-row x-reuse upgraded)
// ============================================================================

struct LmHeadParams {
    uint vocab_size;
    uint hidden_size;
    uint align_mode; // 2 = uint4/vec8, 1 = bfloat4/vec4, 0 = scalar
    float softcap;   // <= 0.0f disables final logit softcapping
};

struct LmHeadBlockStat {
    float max_val;
    float sum_exp;
    uint argmax_idx;
    uint _pad;
};

struct LmHeadResult {
    uint argmax_idx;
    float max_logit;
    float logsumexp;
    uint _pad;
};

constant uint LM_HEAD_QUADS_PER_SIMD = 8u; // 8 quads * 4 rows = 32 rows per simdgroup
constant uint LM_HEAD_ROWS_PER_TG = 128u;  // 4 simdgroups * 32 rows

// Associative, commutative merge of two online (max, sum_exp, argmax) summaries.
// Tie-breaking on exact max equality ALWAYS prefers the smaller token index.
// Rejects NaN entries cleanly so a NaN logit cannot corrupt finite maxima or argmax.
static inline LmHeadBlockStat merge_stat(LmHeadBlockStat a, LmHeadBlockStat b) {
    if (a.sum_exp == 0.0f || isnan(a.max_val)) {
        return b;
    }
    if (b.sum_exp == 0.0f || isnan(b.max_val)) {
        return a;
    }
    LmHeadBlockStat out;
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

// Stage 1 of fused BF16 lm_head + online logsumexp + argmax (zero logit buffer).
// Processes 4 adjacent rows per inner iteration (reusing `x` 4x in registers) and runs
// online `merge_stat` in parallel across lanes 0..3 of each simdgroup.
// Dispatch: `ceil(vocab_size / 128)` threadgroups, 4 simdgroups (128 threads) per threadgroup.
kernel void lm_head_bf16_block_stats(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device LmHeadBlockStat* block_stats [[buffer(2)]],
    constant LmHeadParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tg_base = tg_id * LM_HEAD_ROWS_PER_TG;
    size_t hidden_sz = size_t(p.hidden_size);
    LmHeadBlockStat local_stat = { -INFINITY, 0.0f, 0xFFFFFFFFu, 0u };

    if (p.align_mode == 2u) {
        uint vec8_cols = p.hidden_size >> 3u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint quad = 0u; quad < LM_HEAD_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;

            if (row0 + 3u < p.vocab_size) {
                device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0);
                device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz);
                device const uint4* w2_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 2ul);
                device const uint4* w3_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 3ul);

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                float4 acc3 = float4(0.0f);
                for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                    float4 xf0 = x_vec[i * 2u];
                    float4 xf1 = x_vec[i * 2u + 1u];
                    float4 wl, wh;

                    unpack_bf16x8(w0_u4[i], wl, wh);
                    acc0 = fma(wl, xf0, acc0);
                    acc0 = fma(wh, xf1, acc0);

                    unpack_bf16x8(w1_u4[i], wl, wh);
                    acc1 = fma(wl, xf0, acc1);
                    acc1 = fma(wh, xf1, acc1);

                    unpack_bf16x8(w2_u4[i], wl, wh);
                    acc2 = fma(wl, xf0, acc2);
                    acc2 = fma(wh, xf1, acc2);

                    unpack_bf16x8(w3_u4[i], wl, wh);
                    acc3 = fma(wl, xf0, acc3);
                    acc3 = fma(wh, xf1, acc3);
                }
                float v0 = simd_sum(hsum4(acc0));
                float v1 = simd_sum(hsum4(acc1));
                float v2 = simd_sum(hsum4(acc2));
                float v3 = simd_sum(hsum4(acc3));
                if (simd_lane < 4u) {
                    float val = (simd_lane == 0u) ? v0
                              : ((simd_lane == 1u) ? v1
                              : ((simd_lane == 2u) ? v2 : v3));
                    if (p.softcap > 0.0f) {
                        val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                    }
                    local_stat = merge_stat(
                        local_stat,
                        LmHeadBlockStat { val, 1.0f, row0 + simd_lane, 0u }
                    );
                }
            } else {
                uint rem = p.vocab_size - row0;
                for (uint r_off = 0u; r_off < rem; ++r_off) {
                    device const uint4* wr_u4 =
                        reinterpret_cast<device const uint4*>(w0 + size_t(r_off) * hidden_sz);
                    float4 acc = float4(0.0f);
                    for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                        float4 xf0 = x_vec[i * 2u];
                        float4 xf1 = x_vec[i * 2u + 1u];
                        float4 wl, wh;
                        unpack_bf16x8(wr_u4[i], wl, wh);
                        acc = fma(wl, xf0, acc);
                        acc = fma(wh, xf1, acc);
                    }
                    float val = simd_sum(hsum4(acc));
                    if (simd_lane == 0u) {
                        if (p.softcap > 0.0f) {
                            val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                        }
                        local_stat = merge_stat(
                            local_stat,
                            LmHeadBlockStat { val, 1.0f, row0 + r_off, 0u }
                        );
                    }
                }
            }
        }
    } else if (p.align_mode == 1u) {
        uint vec4_cols = p.hidden_size >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint quad = 0u; quad < LM_HEAD_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;

            if (row0 + 3u < p.vocab_size) {
                device const bfloat4* w0_v4 = reinterpret_cast<device const bfloat4*>(w0);
                device const bfloat4* w1_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz);
                device const bfloat4* w2_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz * 2ul);
                device const bfloat4* w3_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz * 3ul);

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                float4 acc3 = float4(0.0f);
                for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                    float4 xf = x_vec[i];
                    acc0 = fma(float4(w0_v4[i]), xf, acc0);
                    acc1 = fma(float4(w1_v4[i]), xf, acc1);
                    acc2 = fma(float4(w2_v4[i]), xf, acc2);
                    acc3 = fma(float4(w3_v4[i]), xf, acc3);
                }
                float v0 = simd_sum(hsum4(acc0));
                float v1 = simd_sum(hsum4(acc1));
                float v2 = simd_sum(hsum4(acc2));
                float v3 = simd_sum(hsum4(acc3));
                if (simd_lane < 4u) {
                    float val = (simd_lane == 0u) ? v0
                              : ((simd_lane == 1u) ? v1
                              : ((simd_lane == 2u) ? v2 : v3));
                    if (p.softcap > 0.0f) {
                        val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                    }
                    local_stat = merge_stat(
                        local_stat,
                        LmHeadBlockStat { val, 1.0f, row0 + simd_lane, 0u }
                    );
                }
            } else {
                uint rem = p.vocab_size - row0;
                for (uint r_off = 0u; r_off < rem; ++r_off) {
                    device const bfloat4* wr_v4 =
                        reinterpret_cast<device const bfloat4*>(w0 + size_t(r_off) * hidden_sz);
                    float4 acc = float4(0.0f);
                    for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                        acc = fma(float4(wr_v4[i]), x_vec[i], acc);
                    }
                    float val = simd_sum(hsum4(acc));
                    if (simd_lane == 0u) {
                        if (p.softcap > 0.0f) {
                            val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                        }
                        local_stat = merge_stat(
                            local_stat,
                            LmHeadBlockStat { val, 1.0f, row0 + r_off, 0u }
                        );
                    }
                }
            }
        }
    } else {
        for (uint quad = 0u; quad < LM_HEAD_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            uint rem = min(4u, p.vocab_size - row0);
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;
            for (uint r_off = 0u; r_off < rem; ++r_off) {
                device const bfloat* wr = w0 + size_t(r_off) * hidden_sz;
                float acc = 0.0f;
                for (uint c = simd_lane; c < p.hidden_size; c += 32u) {
                    acc = fma(float(wr[c]), x[c], acc);
                }
                float val = simd_sum(acc);
                if (simd_lane == 0u) {
                    if (p.softcap > 0.0f) {
                        val = tanh(precise::divide(val, p.softcap)) * p.softcap;
                    }
                    local_stat = merge_stat(
                        local_stat,
                        LmHeadBlockStat { val, 1.0f, row0 + r_off, 0u }
                    );
                }
            }
        }
    }

    // Merge lanes 0..3 inside each simdgroup (all lanes execute shuffle uniformly).
    for (ushort offset = 2u; offset > 0u; offset >>= 1u) {
        LmHeadBlockStat other;
        other.max_val = simd_shuffle_down(local_stat.max_val, offset);
        other.sum_exp = simd_shuffle_down(local_stat.sum_exp, offset);
        other.argmax_idx = simd_shuffle_down(local_stat.argmax_idx, offset);
        other._pad = 0u;
        if (simd_lane < offset) {
            local_stat = merge_stat(local_stat, other);
        }
    }

    threadgroup LmHeadBlockStat sg_stats[4];
    if (simd_lane == 0u) {
        sg_stats[simd_id] = local_stat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        LmHeadBlockStat merged = sg_stats[0];
        merged = merge_stat(merged, sg_stats[1]);
        merged = merge_stat(merged, sg_stats[2]);
        merged = merge_stat(merged, sg_stats[3]);
        block_stats[tg_id] = merged;
    }
}

// Stage 2 of fused lm_head: single threadgroup (256 threads) reduces all `num_blocks`
// block summaries into one 16-byte `LmHeadResult { argmax_idx, max_logit, logsumexp }`.
kernel void lm_head_reduce_stats(
    device const LmHeadBlockStat* block_stats [[buffer(0)]],
    device LmHeadResult* result [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    LmHeadBlockStat acc = { -INFINITY, 0.0f, 0xFFFFFFFFu, 0u };
    for (uint i = tid; i < num_blocks; i += tg_size) {
        acc = merge_stat(acc, block_stats[i]);
    }

    // Intra-simdgroup tree reduction.
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        LmHeadBlockStat other;
        other.max_val = simd_shuffle_down(acc.max_val, offset);
        other.sum_exp = simd_shuffle_down(acc.sum_exp, offset);
        other.argmax_idx = simd_shuffle_down(acc.argmax_idx, offset);
        other._pad = 0u;
        if (simd_lane + offset < 32u) {
            acc = merge_stat(acc, other);
        }
    }

    threadgroup LmHeadBlockStat sg_shared[32];
    if (simd_lane == 0u) {
        sg_shared[simd_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simd = (tg_size + 31u) / 32u;
    if (simd_id == 0u) {
        LmHeadBlockStat val = (simd_lane < num_simd)
            ? sg_shared[simd_lane]
            : LmHeadBlockStat { -INFINITY, 0.0f, 0xFFFFFFFFu, 0u };

        for (ushort offset = 16; offset > 0; offset >>= 1) {
            LmHeadBlockStat other;
            other.max_val = simd_shuffle_down(val.max_val, offset);
            other.sum_exp = simd_shuffle_down(val.sum_exp, offset);
            other.argmax_idx = simd_shuffle_down(val.argmax_idx, offset);
            other._pad = 0u;
            if (simd_lane + offset < 32u) {
                val = merge_stat(val, other);
            }
        }

        if (simd_lane == 0u) {
            result[0].argmax_idx = (val.argmax_idx == 0xFFFFFFFFu) ? 0u : val.argmax_idx;
            result[0].max_logit = val.max_val;
            result[0].logsumexp = val.max_val + precise::log(val.sum_exp);
            result[0]._pad = 0u;
        }
    }
}

// ============================================================================
// 7. Zero-Logit-Buffer One-Pass FlashSampling (Gumbel-Max, arXiv:2603.15854)
// ============================================================================

struct FlashGumbelParams {
    uint vocab_size;
    uint hidden_size;
    uint align_mode; // 2 = uint4/vec8, 1 = bfloat4/vec4, 0 = scalar
    float temperature; // <= 0.0f -> exact greedy argmax; > 0.0f -> exact softmax Gumbel-Max
    uint seed_lo;
    uint seed_hi;
    uint step_lo;
    uint step_hi;
    float softcap; // <= 0.0f disables final logit softcapping
    uint _pad;
};

struct FlashGumbelBlockStat {
    float max_score;
    uint argmax_idx;
};

// Standard Salmon et al. (2011) Philox-4x32-10 counter-based PRNG.
static inline uint4 philox4x32_10_flash(uint4 ctr, uint2 key) {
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

// Exact, NaN/Inf-free standard Gumbel(0, 1) sample from Philox-4x32-10:
//   g = -log(-log(1 - v)), where v ~ Uniform(0, 1) derived from 32-bit uniform integer.
// Using 1 - v with a 4-term Taylor expansion for v < 0.01 preserves full 32-bit resolution
// in the critical upper tail (g up to +22.87) while clamping v <= 1 - 2^-24 prevents log(0).
static inline float philox_gumbel_f32(
    uint seed_lo,
    uint seed_hi,
    uint step_lo,
    uint step_hi,
    uint row_idx
) {
    uint4 bits = philox4x32_10_flash(
        uint4(step_lo, step_hi, row_idx, 0u),
        uint2(seed_lo, seed_hi)
    );
    float v = (float(bits.x) + 0.5f) * 2.3283064365386963e-10f; // 2^-32
    v = min(v, as_type<float>(0x3F7FFFFFu)); // <= 1.0f - 2^-24
    float exp1 = (v < 0.01f)
        ? (v * (1.0f + v * (0.5f + v * (0.33333334f + v * 0.25f))))
        : (-precise::log(1.0f - v));
    return -precise::log(exp1);
}

static inline bool gumbel_better(float a_val, uint a_idx, float b_val, uint b_idx) {
    if (a_idx == 0xFFFFFFFFu || isnan(a_val)) {
        return false;
    }
    if (b_idx == 0xFFFFFFFFu || isnan(b_val)) {
        return true;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

static inline void flash_update_candidate(
    float logit,
    uint row,
    constant FlashGumbelParams& p,
    thread float& best_score,
    thread uint& best_idx
) {
    if (p.softcap > 0.0f) {
        logit = tanh(precise::divide(logit, p.softcap)) * p.softcap;
    }
    float score = logit;
    if (p.temperature > 0.0f) {
        score = precise::divide(logit, p.temperature)
            + philox_gumbel_f32(p.seed_lo, p.seed_hi, p.step_lo, p.step_hi, row);
    }
    if (gumbel_better(score, row, best_score, best_idx)) {
        best_score = score;
        best_idx = row;
    }
}

constant uint FLASH_GUMBEL_QUADS_PER_SIMD = 2u; // 2 quads * 4 rows = 8 rows per simdgroup
constant uint FLASH_GUMBEL_ROWS_PER_TG = 32u;   // 4 simdgroups * 8 rows (high core occupancy!)

// Stage 1 of FlashSampling: computes `W_lm_head @ x / T + Gumbel(0, 1)` strictly in registers
// (NEVER writes the 1 MB logits buffer to DRAM!), processes 4 rows per inner iteration reusing `x`,
// evaluates Philox + Gumbel in parallel across lanes 0..3, and emits one 8-byte
// `(max_score, argmax_idx)` summary per 32-row threadgroup (~61 KiB scratch on 248K vocab).
kernel void lm_head_bf16_flash_gumbel_block(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device FlashGumbelBlockStat* block_stats [[buffer(2)]],
    constant FlashGumbelParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint tg_base = tg_id * FLASH_GUMBEL_ROWS_PER_TG;
    size_t hidden_sz = size_t(p.hidden_size);
    float best_score = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    if (p.align_mode == 2u) {
        uint vec8_cols = p.hidden_size >> 3u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint quad = 0u; quad < FLASH_GUMBEL_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;

            if (row0 + 3u < p.vocab_size) {
                device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0);
                device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz);
                device const uint4* w2_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 2ul);
                device const uint4* w3_u4 = reinterpret_cast<device const uint4*>(w0 + hidden_sz * 3ul);

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                float4 acc3 = float4(0.0f);
                for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                    float4 xf0 = x_vec[i * 2u];
                    float4 xf1 = x_vec[i * 2u + 1u];
                    float4 wl, wh;

                    unpack_bf16x8(w0_u4[i], wl, wh);
                    acc0 = fma(wl, xf0, acc0);
                    acc0 = fma(wh, xf1, acc0);

                    unpack_bf16x8(w1_u4[i], wl, wh);
                    acc1 = fma(wl, xf0, acc1);
                    acc1 = fma(wh, xf1, acc1);

                    unpack_bf16x8(w2_u4[i], wl, wh);
                    acc2 = fma(wl, xf0, acc2);
                    acc2 = fma(wh, xf1, acc2);

                    unpack_bf16x8(w3_u4[i], wl, wh);
                    acc3 = fma(wl, xf0, acc3);
                    acc3 = fma(wh, xf1, acc3);
                }
                float v0 = simd_sum(hsum4(acc0));
                float v1 = simd_sum(hsum4(acc1));
                float v2 = simd_sum(hsum4(acc2));
                float v3 = simd_sum(hsum4(acc3));
                if (simd_lane < 4u) {
                    float val = (simd_lane == 0u) ? v0
                              : ((simd_lane == 1u) ? v1
                              : ((simd_lane == 2u) ? v2 : v3));
                    flash_update_candidate(val, row0 + simd_lane, p, best_score, best_idx);
                }
            } else {
                uint rem = p.vocab_size - row0;
                for (uint r_off = 0u; r_off < rem; ++r_off) {
                    device const uint4* wr_u4 =
                        reinterpret_cast<device const uint4*>(w0 + size_t(r_off) * hidden_sz);
                    float4 acc = float4(0.0f);
                    for (uint i = simd_lane; i < vec8_cols; i += 32u) {
                        float4 xf0 = x_vec[i * 2u];
                        float4 xf1 = x_vec[i * 2u + 1u];
                        float4 wl, wh;
                        unpack_bf16x8(wr_u4[i], wl, wh);
                        acc = fma(wl, xf0, acc);
                        acc = fma(wh, xf1, acc);
                    }
                    float val = simd_sum(hsum4(acc));
                    if (simd_lane == 0u) {
                        flash_update_candidate(val, row0 + r_off, p, best_score, best_idx);
                    }
                }
            }
        }
    } else if (p.align_mode == 1u) {
        uint vec4_cols = p.hidden_size >> 2u;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);

        for (uint quad = 0u; quad < FLASH_GUMBEL_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;

            if (row0 + 3u < p.vocab_size) {
                device const bfloat4* w0_v4 = reinterpret_cast<device const bfloat4*>(w0);
                device const bfloat4* w1_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz);
                device const bfloat4* w2_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz * 2ul);
                device const bfloat4* w3_v4 = reinterpret_cast<device const bfloat4*>(w0 + hidden_sz * 3ul);

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                float4 acc3 = float4(0.0f);
                for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                    float4 xf = x_vec[i];
                    acc0 = fma(float4(w0_v4[i]), xf, acc0);
                    acc1 = fma(float4(w1_v4[i]), xf, acc1);
                    acc2 = fma(float4(w2_v4[i]), xf, acc2);
                    acc3 = fma(float4(w3_v4[i]), xf, acc3);
                }
                float v0 = simd_sum(hsum4(acc0));
                float v1 = simd_sum(hsum4(acc1));
                float v2 = simd_sum(hsum4(acc2));
                float v3 = simd_sum(hsum4(acc3));
                if (simd_lane < 4u) {
                    float val = (simd_lane == 0u) ? v0
                              : ((simd_lane == 1u) ? v1
                              : ((simd_lane == 2u) ? v2 : v3));
                    flash_update_candidate(val, row0 + simd_lane, p, best_score, best_idx);
                }
            } else {
                uint rem = p.vocab_size - row0;
                for (uint r_off = 0u; r_off < rem; ++r_off) {
                    device const bfloat4* wr_v4 =
                        reinterpret_cast<device const bfloat4*>(w0 + size_t(r_off) * hidden_sz);
                    float4 acc = float4(0.0f);
                    for (uint i = simd_lane; i < vec4_cols; i += 32u) {
                        acc = fma(float4(wr_v4[i]), x_vec[i], acc);
                    }
                    float val = simd_sum(hsum4(acc));
                    if (simd_lane == 0u) {
                        flash_update_candidate(val, row0 + r_off, p, best_score, best_idx);
                    }
                }
            }
        }
    } else {
        for (uint quad = 0u; quad < FLASH_GUMBEL_QUADS_PER_SIMD; ++quad) {
            uint row0 = tg_base + quad * 16u + simd_id * 4u;
            if (row0 >= p.vocab_size) {
                break;
            }
            uint rem = min(4u, p.vocab_size - row0);
            device const bfloat* w0 = w + size_t(row0) * hidden_sz;
            for (uint r_off = 0u; r_off < rem; ++r_off) {
                device const bfloat* wr = w0 + size_t(r_off) * hidden_sz;
                float acc = 0.0f;
                for (uint c = simd_lane; c < p.hidden_size; c += 32u) {
                    acc = fma(float(wr[c]), x[c], acc);
                }
                float val = simd_sum(acc);
                if (simd_lane == 0u) {
                    flash_update_candidate(val, row0 + r_off, p, best_score, best_idx);
                }
            }
        }
    }

    // Reduce lanes 0..3 inside each simdgroup (uniform shuffle across all lanes).
    for (ushort offset = 2u; offset > 0u; offset >>= 1u) {
        float other_score = simd_shuffle_down(best_score, offset);
        uint other_idx = simd_shuffle_down(best_idx, offset);
        if (simd_lane < offset && gumbel_better(other_score, other_idx, best_score, best_idx)) {
            best_score = other_score;
            best_idx = other_idx;
        }
    }

    threadgroup FlashGumbelBlockStat sg_stats[4];
    if (simd_lane == 0u) {
        sg_stats[simd_id] = FlashGumbelBlockStat { best_score, best_idx };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float win_score = sg_stats[0].max_score;
        uint win_idx = sg_stats[0].argmax_idx;
        for (uint s = 1u; s < 4u; ++s) {
            if (gumbel_better(sg_stats[s].max_score, sg_stats[s].argmax_idx, win_score, win_idx)) {
                win_score = sg_stats[s].max_score;
                win_idx = sg_stats[s].argmax_idx;
            }
        }
        block_stats[tg_id] = FlashGumbelBlockStat { win_score, win_idx };
    }
}

// Stage 2 of FlashSampling: single threadgroup (256 threads) reduces all `num_blocks`
// `(max_score, argmax_idx)` summaries and writes the winning sampled token ID to `out_token[0]`.
kernel void lm_head_flash_gumbel_reduce(
    device const FlashGumbelBlockStat* block_stats [[buffer(0)]],
    device uint* out_token [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    float best_score = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint i = tid; i < num_blocks; i += tg_size) {
        FlashGumbelBlockStat s = block_stats[i];
        if (gumbel_better(s.max_score, s.argmax_idx, best_score, best_idx)) {
            best_score = s.max_score;
            best_idx = s.argmax_idx;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float other_score = simd_shuffle_down(best_score, offset);
        uint other_idx = simd_shuffle_down(best_idx, offset);
        if (simd_lane + offset < 32u && gumbel_better(other_score, other_idx, best_score, best_idx)) {
            best_score = other_score;
            best_idx = other_idx;
        }
    }

    threadgroup float sg_score[32];
    threadgroup uint sg_idx[32];
    if (simd_lane == 0u) {
        sg_score[simd_id] = best_score;
        sg_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simd = (tg_size + 31u) / 32u;
    if (simd_id == 0u) {
        float val = (simd_lane < num_simd) ? sg_score[simd_lane] : -INFINITY;
        uint idx = (simd_lane < num_simd) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float other_val = simd_shuffle_down(val, offset);
            uint other_idx = simd_shuffle_down(idx, offset);
            if (simd_lane + offset < 32u && gumbel_better(other_val, other_idx, val, idx)) {
                val = other_val;
                idx = other_idx;
            }
        }
        if (simd_lane == 0u) {
            out_token[0] = (idx == 0xFFFFFFFFu) ? 0u : idx;
        }
    }
}
