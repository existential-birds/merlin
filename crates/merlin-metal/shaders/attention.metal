#include <metal_stdlib>
using namespace metal;

// Full-attention kernels:
// - Legacy / standalone ops: deinterleave_q_gate_f32, partial_rope_f32,
//   kv_cache_append_{f32,bf16}
// - M1.5 Fused ops: deinterleave_qnorm_rope_f32, knorm_rope_kv_append_{f32,bf16}
// - Vectorized FlashDecoding GQA SDPA (1-pass F32 & BF16 KV + 2-pass Split-KV BF16)
// - Vectorized float4 output sigmoid gating (sigmoid_mul_f32)

// =========================================================================
// Legacy standalone ops (kept intact for API & differential-test parity)
// =========================================================================

struct DeinterleaveQGateParams {
    uint total_heads; // seq_len * num_q_heads
    uint head_dim;
};

// Deinterleave q_proj [seq_len, num_q_heads, 2 * head_dim] into
// q_out [seq_len, num_q_heads, head_dim] and gate_out [seq_len, num_q_heads, head_dim].
kernel void deinterleave_q_gate_f32(
    device const float* q_proj [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* gate_out [[buffer(2)]],
    constant DeinterleaveQGateParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h_idx = gid.y;
    if (d >= p.head_dim || h_idx >= p.total_heads) {
        return;
    }
    size_t src_base = size_t(h_idx) * size_t(2u * p.head_dim);
    size_t dst_base = size_t(h_idx) * size_t(p.head_dim);
    q_out[dst_base + d] = q_proj[src_base + d];
    gate_out[dst_base + d] = q_proj[src_base + p.head_dim + d];
}

struct PartialRopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint start_pos;
    float rope_theta;
};

// In-place half-split partial RoPE on x [seq_len, num_heads, head_dim].
// Rotates dims [0 .. rotary_dim) in pairs (i, i + rotary_dim / 2); leaves
// dims [rotary_dim .. head_dim) untouched.
kernel void partial_rope_f32(
    device float* x [[buffer(0)]],
    constant PartialRopeParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_dim = p.rotary_dim >> 1u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_dim || h >= p.num_heads || t >= p.seq_len) {
        return;
    }

    float inv_freq = (i == 0u)
        ? 1.0f
        : (1.0f / precise::pow(p.rope_theta, float(2u * i) / float(p.rotary_dim)));
    float angle = float(p.start_pos + t) * inv_freq;
    float c = precise::cos(angle);
    float s = precise::sin(angle);

    size_t base = (size_t(t) * size_t(p.num_heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = x[base + i];
    float x1 = x[base + i + half_dim];
    x[base + i] = fma(x0, c, -x1 * s);
    x[base + i + half_dim] = fma(x1, c, x0 * s);
}

struct KvCacheAppendParams {
    uint new_len;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq;
    uint cache_offset;
};

template <typename CacheT>
static inline void kv_cache_append_impl(
    device const float* k_in,
    device const float* v_in,
    device CacheT* k_cache,
    device CacheT* v_cache,
    constant KvCacheAppendParams& p,
    uint3 gid
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.num_kv_heads || t >= p.new_len) {
        return;
    }
    uint dst_t = p.cache_offset + t;
    if (dst_t >= p.max_seq) {
        return;
    }
    size_t src_idx =
        (size_t(t) * size_t(p.num_kv_heads) + size_t(h)) * size_t(p.head_dim) + size_t(d);
    size_t dst_idx =
        (size_t(h) * size_t(p.max_seq) + size_t(dst_t)) * size_t(p.head_dim) + size_t(d);
    k_cache[dst_idx] = CacheT(k_in[src_idx]);
    v_cache[dst_idx] = CacheT(v_in[src_idx]);
}

// Append k_in/v_in [new_len, num_kv_heads, head_dim] (f32) into head-major
// k_cache/v_cache [num_kv_heads, max_seq, head_dim] (f32) starting at cache_offset.
kernel void kv_cache_append_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant KvCacheAppendParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    kv_cache_append_impl<float>(k_in, v_in, k_cache, v_cache, p, gid);
}

// Append k_in/v_in [new_len, num_kv_heads, head_dim] (f32) into head-major
// k_cache/v_cache [num_kv_heads, max_seq, head_dim] (bfloat) starting at cache_offset.
kernel void kv_cache_append_bf16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    constant KvCacheAppendParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    kv_cache_append_impl<bfloat>(k_in, v_in, k_cache, v_cache, p, gid);
}

// =========================================================================
// M1.5 Fused Pre-SDPA Kernels (1 simdgroup = 32 lanes per (t, head),
// zero threadgroup memory, zero threadgroup barriers)
// =========================================================================

// Precomputed on CPU in f64 -> f32 and passed inline via set_bytes:
// - rope_base[i] = ((start_pos * inv_freq[i]) mod 2*pi) in [-pi, pi] (exact 262K+ RoPE)
// - rope_inv[i]  = 1 / theta^(2i / rotary_dim) (only read when seq_len > 1 / t > 0)
constant constexpr uint FUSED_HEAD_CHUNKS = 8u; // 8 * 32 = 256 max head_dim

static inline void rope_pair(
    thread float& x0,
    thread float& x1,
    constant float* rope_base,
    constant float* rope_inv,
    uint pair_i,
    uint t
) {
    float angle = (t == 0u)
        ? rope_base[pair_i]
        : (rope_base[pair_i] + float(t) * rope_inv[pair_i]);
    float cs;
    float sn = precise::sincos(angle, cs);
    float a = x0;
    float b = x1;
    x0 = fma(a, cs, -b * sn);
    x1 = fma(b, cs, a * sn);
}

// In-register RMSNorm + half-split partial RoPE across 1 simdgroup (32 lanes).
// Lane `lane` holds elements d = lane + j * 32 for j in 0..8 (up to head_dim = 256).
// Every access to `reg[0..7]` uses compile-time constant indices so Metal keeps all 8
// floats in hardware registers with ZERO thread-local stack spill.
// Uses threadgroup scratch ONLY for exotic non-32-multiple rotary_dim > 32 (e.g., 48, 96).
static inline void rmsnorm_rope_reg_32(
    thread float (&reg)[FUSED_HEAD_CHUNKS],
    float sum_sq,
    device const float* norm_w,
    constant float* rope_base,
    constant float* rope_inv,
    threadgroup float* tg_fallback,
    uint head_dim,
    uint rotary_dim,
    uint t,
    float eps,
    uint add_one,
    uint lane
) {
    float total_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(total_sq / float(head_dim) + eps);
    float offset = (add_one != 0u) ? 1.0f : 0.0f;

    if (head_dim == 256u) {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            reg[j] = reg[j] * inv_rms * (norm_w[d] + offset);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) {
                reg[j] = reg[j] * inv_rms * (norm_w[d] + offset);
            }
        }
    }

    uint half_dim = rotary_dim >> 1u;
    if (half_dim == 0u) {
        return;
    }

    if (half_dim == 32u) {
        // Qwen3.5 hot path (rotary_dim == 64): q[lane] and q[lane+32] are in reg[0] & reg[1]!
        rope_pair(reg[0], reg[1], rope_base, rope_inv, lane, t);
    } else if (half_dim == 64u) {
        rope_pair(reg[0], reg[2], rope_base, rope_inv, lane, t);
        rope_pair(reg[1], reg[3], rope_base, rope_inv, lane + 32u, t);
    } else if (half_dim == 128u) {
        rope_pair(reg[0], reg[4], rope_base, rope_inv, lane, t);
        rope_pair(reg[1], reg[5], rope_base, rope_inv, lane + 32u, t);
        rope_pair(reg[2], reg[6], rope_base, rope_inv, lane + 64u, t);
        rope_pair(reg[3], reg[7], rope_base, rope_inv, lane + 96u, t);
    } else if (rotary_dim <= 32u) {
        // Tiny oracle fast path (e.g., rotary_dim == 8, 16, 24, 32): all rotary dims in reg[0].
        float x = reg[0];
        bool is_lo = (lane < half_dim);
        bool is_hi = (lane >= half_dim && lane < rotary_dim);
        uint src_lane = is_lo ? ((lane + half_dim) & 31u) : ((lane + 32u - half_dim) & 31u);
        float partner = simd_shuffle(x, src_lane);
        if (is_lo || is_hi) {
            uint pair_i = is_lo ? lane : (lane - half_dim);
            float angle = (t == 0u)
                ? rope_base[pair_i]
                : (rope_base[pair_i] + float(t) * rope_inv[pair_i]);
            float cs;
            float sn = precise::sincos(angle, cs);
            float x0 = is_lo ? x : partner;
            float x1 = is_lo ? partner : x;
            reg[0] = is_lo ? fma(x0, cs, -x1 * sn) : fma(x1, cs, x0 * sn);
        }
    } else {
        // Compact general fallback for non-32-multiple rotary_dim > 32 (e.g., 48, 96, 192).
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < rotary_dim) {
                tg_fallback[d] = reg[j];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < half_dim; i += 32u) {
            float angle = (t == 0u)
                ? rope_base[i]
                : (rope_base[i] + float(t) * rope_inv[i]);
            float cs;
            float sn = precise::sincos(angle, cs);
            float x0 = tg_fallback[i];
            float x1 = tg_fallback[i + half_dim];
            tg_fallback[i] = fma(x0, cs, -x1 * sn);
            tg_fallback[i + half_dim] = fma(x1, cs, x0 * sn);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < rotary_dim) {
                reg[j] = tg_fallback[d];
            }
        }
    }
}

struct DeinterleaveQNormRopeParams {
    uint seq_len;
    uint num_q_heads;
    uint head_dim;
    uint rotary_dim;
    float eps;
    uint add_one;
};

// Fused deinterleave(q_proj -> q, gate) + rmsnorm(q, q_norm_w) + partial_rope(q).
// Replaces 3 separate dispatches and 2 intermediate DRAM round-trips with 1 dispatch.
// Dispatch: groups = (num_q_heads, seq_len, 1), tg = (32, 1, 1).
kernel void deinterleave_qnorm_rope_f32(
    device const float* q_proj [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant DeinterleaveQNormRopeParams& p [[buffer(4)]],
    constant float* rope_base [[buffer(5)]],
    constant float* rope_inv [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_pos.x;
    uint t = tg_pos.y;
    if (h >= p.num_q_heads || t >= p.seq_len) {
        return;
    }

    size_t head_idx = size_t(t) * size_t(p.num_q_heads) + size_t(h);
    device const float* src = q_proj + head_idx * size_t(2u * p.head_dim);
    device const float* gate_src = src + p.head_dim;
    size_t dst_base = head_idx * size_t(p.head_dim);
    device float* q_dst = q_out + dst_base;
    device float* gate_dst = gate_out + dst_base;

    float q_reg[FUSED_HEAD_CHUNKS];
    float sum_sq = 0.0f;
    if (p.head_dim == 256u) {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            float qv = src[d];
            q_reg[j] = qv;
            sum_sq = fma(qv, qv, sum_sq);
            gate_dst[d] = gate_src[d];
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                float qv = src[d];
                q_reg[j] = qv;
                sum_sq = fma(qv, qv, sum_sq);
                gate_dst[d] = gate_src[d];
            } else {
                q_reg[j] = 0.0f;
            }
        }
    }

    threadgroup float tg_fallback[256];
    rmsnorm_rope_reg_32(
        q_reg,
        sum_sq,
        q_norm_w,
        rope_base,
        rope_inv,
        tg_fallback,
        p.head_dim,
        p.rotary_dim,
        t,
        p.eps,
        p.add_one,
        lane
    );

    if (p.head_dim == 256u) {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            q_dst[lane + j * 32u] = q_reg[j];
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                q_dst[d] = q_reg[j];
            }
        }
    }
}

struct KNormRopeKvAppendParams {
    uint seq_len;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint max_seq;
    uint cache_offset;
    float eps;
    uint add_one;
};

template <typename CacheT>
static inline void knorm_rope_kv_append_impl(
    device const float* k_in,
    device const float* v_in,
    device const float* k_norm_w,
    device CacheT* k_cache,
    device CacheT* v_cache,
    constant KNormRopeKvAppendParams& p,
    constant float* rope_base,
    constant float* rope_inv,
    threadgroup float* tg_fallback,
    uint2 tg_pos,
    uint lane
) {
    uint h = tg_pos.x;
    uint t = tg_pos.y;
    if (h >= p.num_kv_heads || t >= p.seq_len) {
        return;
    }
    uint dst_t = p.cache_offset + t;
    if (dst_t >= p.max_seq) {
        return;
    }

    size_t src_base = (size_t(t) * size_t(p.num_kv_heads) + size_t(h)) * size_t(p.head_dim);
    size_t dst_base = (size_t(h) * size_t(p.max_seq) + size_t(dst_t)) * size_t(p.head_dim);
    device const float* k_src = k_in + src_base;
    device const float* v_src = v_in + src_base;
    device CacheT* k_dst = k_cache + dst_base;
    device CacheT* v_dst = v_cache + dst_base;

    float k_reg[FUSED_HEAD_CHUNKS];
    float sum_sq = 0.0f;
    if (p.head_dim == 256u) {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            float kv = k_src[d];
            k_reg[j] = kv;
            sum_sq = fma(kv, kv, sum_sq);
            v_dst[d] = CacheT(v_src[d]);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                float kv = k_src[d];
                k_reg[j] = kv;
                sum_sq = fma(kv, kv, sum_sq);
                v_dst[d] = CacheT(v_src[d]);
            } else {
                k_reg[j] = 0.0f;
            }
        }
    }

    rmsnorm_rope_reg_32(
        k_reg,
        sum_sq,
        k_norm_w,
        rope_base,
        rope_inv,
        tg_fallback,
        p.head_dim,
        p.rotary_dim,
        t,
        p.eps,
        p.add_one,
        lane
    );

    if (p.head_dim == 256u) {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            k_dst[lane + j * 32u] = CacheT(k_reg[j]);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < FUSED_HEAD_CHUNKS; ++j) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                k_dst[d] = CacheT(k_reg[j]);
            }
        }
    }
}

// Fused rmsnorm(k_in, k_norm_w) + partial_rope(k) + head-major KV cache append (F32).
// Dispatch: groups = (num_kv_heads, seq_len, 1), tg = (32, 1, 1).
kernel void knorm_rope_kv_append_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    constant KNormRopeKvAppendParams& p [[buffer(5)]],
    constant float* rope_base [[buffer(6)]],
    constant float* rope_inv [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_fallback[256];
    knorm_rope_kv_append_impl<float>(
        k_in, v_in, k_norm_w, k_cache, v_cache, p, rope_base, rope_inv, tg_fallback, tg_pos, lane
    );
}

// Fused rmsnorm(k_in, k_norm_w) + partial_rope(k) + head-major KV cache append (BF16).
// Dispatch: groups = (num_kv_heads, seq_len, 1), tg = (32, 1, 1).
kernel void knorm_rope_kv_append_bf16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    constant KNormRopeKvAppendParams& p [[buffer(5)]],
    constant float* rope_base [[buffer(6)]],
    constant float* rope_inv [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_fallback[256];
    knorm_rope_kv_append_impl<bfloat>(
        k_in, v_in, k_norm_w, k_cache, v_cache, p, rope_base, rope_inv, tg_fallback, tg_pos, lane
    );
}

// =========================================================================
// Vectorized FlashDecoding GQA SDPA (1-Pass + 2-Pass Split-KV)
// =========================================================================

struct GqaSdpaParams {
    uint q_len;
    uint kv_len;
    uint kv_stride;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint causal_offset;
};

// FlashDecoding online softmax: supports any head_dim in 1..=256 (32, 48, 64, 128, 256, etc.).
// Padded shared output stride (260 % 32 == 4) avoids bank conflicts and preserves 16B alignment.
constant constexpr uint SDPA_NUM_SIMD = 8u;
constant constexpr uint SDPA_SPLIT_NUM_SIMD = 4u;
constant constexpr uint SDPA_MAX_CHUNKS = 8u;
constant constexpr uint SDPA_TG_O_STRIDE = 260u;
constant constexpr uint SDPA_MAX_SPLITS = 32u;

// Core online-softmax scan over keys [k_start, k_end) for one (q_vec, k_head, v_head).
// Writes threadgroup-reduced unnormalized accumulator into `tg_o[0..NUM_SIMD, 0..head_dim)`
// and returns (m_global, l_global) via `out_m_global`, `out_l_global` after syncing `tg_o`.
template <typename KvT, typename KvVec4, uint NUM_SIMD>
static inline void gqa_sdpa_scan_range(
    device const float* q_vec,
    device const KvT* k_head,
    device const KvT* v_head,
    uint head_dim,
    float scale,
    uint k_start,
    uint k_end,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint simd_lane,
    uint simd_id,
    thread float& out_m_global,
    thread float& out_l_global
) {
    bool can_vec4 = ((head_dim & 3u) == 0u)
        && ((reinterpret_cast<ulong>(k_head) & (alignof(KvVec4) - 1ul)) == 0ul)
        && ((reinterpret_cast<ulong>(v_head) & (alignof(KvVec4) - 1ul)) == 0ul);

    // Track emptiness strictly via l_i == 0.0f (no -INFINITY / -FLT_MAX arithmetic under fast-math).
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    if (can_vec4) {
        uint vec4_dim = head_dim >> 2u;
        bool q_aligned = ((reinterpret_cast<ulong>(q_vec) & 15ul) == 0ul);
        device const KvVec4* k_head4 = reinterpret_cast<device const KvVec4*>(k_head);
        device const KvVec4* v_head4 = reinterpret_cast<device const KvVec4*>(v_head);

        float4 q_reg[2];
        float4 o_reg[2];
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint v_idx = simd_lane + j * 32u;
            if (v_idx < vec4_dim) {
                if (q_aligned) {
                    q_reg[j] = reinterpret_cast<device const float4*>(q_vec)[v_idx];
                } else {
                    uint d = v_idx * 4u;
                    q_reg[j] = float4(q_vec[d], q_vec[d + 1u], q_vec[d + 2u], q_vec[d + 3u]);
                }
            } else {
                q_reg[j] = float4(0.0f);
            }
            o_reg[j] = float4(0.0f);
        }

        if (k_start < k_end) {
            if (vec4_dim == 64u) {
                // Zero-branch Qwen3.5 D=256 hot loop: 2 bfloat4/float4 K loads + 2 V loads
                // issued back-to-back so V latency overlaps simd_sum + exp.
                for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
                    size_t kv_off = size_t(ki) * 64ul;
                    device const KvVec4* k_vec4 = k_head4 + kv_off;
                    device const KvVec4* v_vec4 = v_head4 + kv_off;

                    float4 k0 = float4(k_vec4[simd_lane]);
                    float4 k1 = float4(k_vec4[simd_lane + 32u]);
                    float4 v0 = float4(v_vec4[simd_lane]);
                    float4 v1 = float4(v_vec4[simd_lane + 32u]);

                    float dot_acc = dot(q_reg[0], k0) + dot(q_reg[1], k1);
                    float score = simd_sum(dot_acc) * scale;

                    if (l_i == 0.0f) {
                        m_i = score;
                        l_i = 1.0f;
                        o_reg[0] = v0;
                        o_reg[1] = v1;
                    } else {
                        float m_new = max(m_i, score);
                        float alpha = exp(m_i - m_new);
                        float p_val = exp(score - m_new);
                        l_i = fma(l_i, alpha, p_val);
                        m_i = m_new;
                        o_reg[0] = fma(o_reg[0], alpha, p_val * v0);
                        o_reg[1] = fma(o_reg[1], alpha, p_val * v1);
                    }
                }
            } else if (vec4_dim <= 32u) {
                // Single-chunk vec4 hot loop for head_dim in {4, 8, ..., 128}.
                bool lane_active = (simd_lane < vec4_dim);
                for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
                    size_t kv_off = size_t(ki) * size_t(vec4_dim);
                    float4 k0 = lane_active ? float4(k_head4[kv_off + simd_lane]) : float4(0.0f);
                    float4 v0 = lane_active ? float4(v_head4[kv_off + simd_lane]) : float4(0.0f);

                    float score = simd_sum(dot(q_reg[0], k0)) * scale;

                    if (l_i == 0.0f) {
                        m_i = score;
                        l_i = 1.0f;
                        o_reg[0] = v0;
                    } else {
                        float m_new = max(m_i, score);
                        float alpha = exp(m_i - m_new);
                        float p_val = exp(score - m_new);
                        l_i = fma(l_i, alpha, p_val);
                        m_i = m_new;
                        o_reg[0] = fma(o_reg[0], alpha, p_val * v0);
                    }
                }
            } else {
                // General 2-chunk vec4 loop for head_dim % 4 == 0 in 132..=252.
                bool lane1_active = (simd_lane + 32u < vec4_dim);
                for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
                    size_t kv_off = size_t(ki) * size_t(vec4_dim);
                    device const KvVec4* k_vec4 = k_head4 + kv_off;
                    device const KvVec4* v_vec4 = v_head4 + kv_off;

                    float4 k0 = float4(k_vec4[simd_lane]);
                    float4 k1 = lane1_active ? float4(k_vec4[simd_lane + 32u]) : float4(0.0f);
                    float4 v0 = float4(v_vec4[simd_lane]);
                    float4 v1 = lane1_active ? float4(v_vec4[simd_lane + 32u]) : float4(0.0f);

                    float dot_acc = dot(q_reg[0], k0) + dot(q_reg[1], k1);
                    float score = simd_sum(dot_acc) * scale;

                    if (l_i == 0.0f) {
                        m_i = score;
                        l_i = 1.0f;
                        o_reg[0] = v0;
                        o_reg[1] = v1;
                    } else {
                        float m_new = max(m_i, score);
                        float alpha = exp(m_i - m_new);
                        float p_val = exp(score - m_new);
                        l_i = fma(l_i, alpha, p_val);
                        m_i = m_new;
                        o_reg[0] = fma(o_reg[0], alpha, p_val * v0);
                        o_reg[1] = fma(o_reg[1], alpha, p_val * v1);
                    }
                }
            }
        }

        if (simd_lane == 0u) {
            tg_m[simd_id] = m_i;
            tg_l[simd_id] = l_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool has_any = false;
        float m_global = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NUM_SIMD; ++s) {
            if (tg_l[s] > 0.0f) {
                m_global = has_any ? max(m_global, tg_m[s]) : tg_m[s];
                has_any = true;
            }
        }

        // Fast-math-safe guard before every exp(): inactive simdgroups never feed
        // (-FLT_MAX - m_global) into exp() even under speculative if-conversion.
        float l_global = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NUM_SIMD; ++s) {
            float ls = tg_l[s];
            float ms_safe = (ls > 0.0f) ? tg_m[s] : m_global;
            float w_s = (ls > 0.0f) ? exp(ms_safe - m_global) : 0.0f;
            l_global = fma(ls, w_s, l_global);
        }

        float mi_safe = (l_i > 0.0f) ? m_i : m_global;
        float factor = (l_i > 0.0f) ? exp(mi_safe - m_global) : 0.0f;

        threadgroup float4* tg_o4 =
            reinterpret_cast<threadgroup float4*>(tg_o + simd_id * SDPA_TG_O_STRIDE);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint v_idx = simd_lane + j * 32u;
            if (v_idx < vec4_dim) {
                tg_o4[v_idx] = o_reg[j] * factor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        out_m_global = has_any ? m_global : -FLT_MAX;
        out_l_global = l_global;
        return;
    }

    // Scalar fallback for head_dim % 4 != 0 or unaligned KV pointers.
    float q_reg[SDPA_MAX_CHUNKS];
    float o_reg[SDPA_MAX_CHUNKS];
    #pragma unroll
    for (uint j = 0u; j < SDPA_MAX_CHUNKS; ++j) {
        uint d = simd_lane + j * 32u;
        q_reg[j] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[j] = 0.0f;
    }

    if (k_start < k_end) {
        for (uint ki = k_start + simd_id; ki < k_end; ki += NUM_SIMD) {
            size_t kv_off = size_t(ki) * size_t(head_dim);
            device const KvT* k_vec = k_head + kv_off;
            device const KvT* v_vec = v_head + kv_off;

            float dot_acc = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < SDPA_MAX_CHUNKS; ++j) {
                uint d = simd_lane + j * 32u;
                if (d < head_dim) {
                    dot_acc = fma(q_reg[j], float(k_vec[d]), dot_acc);
                }
            }
            float score = simd_sum(dot_acc) * scale;

            if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                #pragma unroll
                for (uint j = 0u; j < SDPA_MAX_CHUNKS; ++j) {
                    uint d = simd_lane + j * 32u;
                    if (d < head_dim) {
                        o_reg[j] = float(v_vec[d]);
                    }
                }
            } else {
                float m_new = max(m_i, score);
                float alpha = exp(m_i - m_new);
                float p_val = exp(score - m_new);
                l_i = fma(l_i, alpha, p_val);
                m_i = m_new;
                #pragma unroll
                for (uint j = 0u; j < SDPA_MAX_CHUNKS; ++j) {
                    uint d = simd_lane + j * 32u;
                    if (d < head_dim) {
                        o_reg[j] = fma(o_reg[j], alpha, p_val * float(v_vec[d]));
                    }
                }
            }
        }
    }

    if (simd_lane == 0u) {
        tg_m[simd_id] = m_i;
        tg_l[simd_id] = l_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool has_any = false;
    float m_global = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SIMD; ++s) {
        if (tg_l[s] > 0.0f) {
            m_global = has_any ? max(m_global, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }

    float l_global = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SIMD; ++s) {
        float ls = tg_l[s];
        float ms_safe = (ls > 0.0f) ? tg_m[s] : m_global;
        float w_s = (ls > 0.0f) ? exp(ms_safe - m_global) : 0.0f;
        l_global = fma(ls, w_s, l_global);
    }

    float mi_safe = (l_i > 0.0f) ? m_i : m_global;
    float factor = (l_i > 0.0f) ? exp(mi_safe - m_global) : 0.0f;
    #pragma unroll
    for (uint j = 0u; j < SDPA_MAX_CHUNKS; ++j) {
        uint d = simd_lane + j * 32u;
        if (d < head_dim) {
            tg_o[simd_id * SDPA_TG_O_STRIDE + d] = o_reg[j] * factor;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    out_m_global = has_any ? m_global : -FLT_MAX;
    out_l_global = l_global;
}

template <typename KvT, typename KvVec4>
static inline void gqa_sdpa_impl(
    device const float* q,
    device const KvT* k_cache,
    device const KvT* v_cache,
    device float* out,
    constant GqaSdpaParams& p,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint2 tg_pos,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    uint qh = tg_pos.x;
    uint q_pos = tg_pos.y;
    if (qh >= p.num_q_heads || q_pos >= p.q_len) {
        return;
    }

    uint gqa_factor = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa_factor;
    uint max_k = (p.causal_offset < p.kv_len)
        ? min(p.causal_offset + q_pos + 1u, p.kv_len)
        : p.kv_len;

    size_t q_base = (size_t(q_pos) * size_t(p.num_q_heads) + size_t(qh)) * size_t(p.head_dim);
    device const float* q_vec = q + q_base;
    device float* out_vec = out + q_base;

    size_t kv_head_base = size_t(kvh) * size_t(p.kv_stride) * size_t(p.head_dim);
    device const KvT* k_head = k_cache + kv_head_base;
    device const KvT* v_head = v_cache + kv_head_base;

    float m_global = -FLT_MAX;
    float l_global = 0.0f;
    gqa_sdpa_scan_range<KvT, KvVec4, SDPA_NUM_SIMD>(
        q_vec,
        k_head,
        v_head,
        p.head_dim,
        p.scale,
        0u,
        max_k,
        tg_m,
        tg_l,
        tg_o,
        simd_lane,
        simd_id,
        m_global,
        l_global
    );

    if (tid < p.head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < SDPA_NUM_SIMD; ++s) {
            acc += tg_o[s * SDPA_TG_O_STRIDE + tid];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        out_vec[tid] = acc * inv_l;
    }
}

kernel void gqa_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GqaSdpaParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[SDPA_NUM_SIMD];
    threadgroup float tg_l[SDPA_NUM_SIMD];
    threadgroup float tg_o[SDPA_NUM_SIMD * SDPA_TG_O_STRIDE];
    gqa_sdpa_impl<float, float4>(
        q, k_cache, v_cache, out, p, tg_m, tg_l, tg_o, tg_pos, tid, simd_lane, simd_id
    );
}

kernel void gqa_sdpa_bf16_kv(
    device const float* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GqaSdpaParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_m[SDPA_NUM_SIMD];
    threadgroup float tg_l[SDPA_NUM_SIMD];
    threadgroup float tg_o[SDPA_NUM_SIMD * SDPA_TG_O_STRIDE];
    gqa_sdpa_impl<bfloat, bfloat4>(
        q, k_cache, v_cache, out, p, tg_m, tg_l, tg_o, tg_pos, tid, simd_lane, simd_id
    );
}

// -------------------------------------------------------------------------
// 2-Pass FlashDecoding (Split-KV) for long-context decode (q_len == 1)
// -------------------------------------------------------------------------

struct GqaSdpaSplitParams {
    uint kv_len;
    uint kv_stride;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint causal_offset;
    uint num_splits;
};

// Pass 1: splits [0, max_k) across `num_splits` partitions along the sequence axis.
// Dispatch: groups = (num_q_heads, num_splits, 1), tg = (SDPA_SPLIT_NUM_SIMD * 32, 1, 1).
// Grouping `qh` along X keeps all GQA heads sharing a KV head co-scheduled on the same
// KV partition for L2/SLC cache-hit amplification.
kernel void gqa_sdpa_bf16_kv_split_p1(
    device const float* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* partial_o [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant GqaSdpaSplitParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint qh = tg_pos.x;
    uint split_id = tg_pos.y;
    if (qh >= p.num_q_heads || split_id >= p.num_splits) {
        return;
    }

    uint gqa_factor = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa_factor;
    uint max_k = (p.causal_offset < p.kv_len)
        ? min(p.causal_offset + 1u, p.kv_len)
        : p.kv_len;

    uint split_len = (max_k + p.num_splits - 1u) / p.num_splits;
    uint k_start = min(split_id * split_len, max_k);
    uint k_end = min(k_start + split_len, max_k);

    device const float* q_vec = q + size_t(qh) * size_t(p.head_dim);
    size_t kv_head_base = size_t(kvh) * size_t(p.kv_stride) * size_t(p.head_dim);
    device const bfloat* k_head = k_cache + kv_head_base;
    device const bfloat* v_head = v_cache + kv_head_base;

    threadgroup float tg_m[SDPA_SPLIT_NUM_SIMD];
    threadgroup float tg_l[SDPA_SPLIT_NUM_SIMD];
    threadgroup float tg_o[SDPA_SPLIT_NUM_SIMD * SDPA_TG_O_STRIDE];

    float m_split = -FLT_MAX;
    float l_split = 0.0f;
    gqa_sdpa_scan_range<bfloat, bfloat4, SDPA_SPLIT_NUM_SIMD>(
        q_vec,
        k_head,
        v_head,
        p.head_dim,
        p.scale,
        k_start,
        k_end,
        tg_m,
        tg_l,
        tg_o,
        simd_lane,
        simd_id,
        m_split,
        l_split
    );

    size_t slot = size_t(qh) * size_t(p.num_splits) + size_t(split_id);
    if (tid == 0u) {
        partial_m[slot] = m_split;
        partial_l[slot] = l_split;
    }
    device float* o_dst = partial_o + slot * size_t(p.head_dim);
    constexpr uint tg_threads = SDPA_SPLIT_NUM_SIMD * 32u;
    for (uint d = tid; d < p.head_dim; d += tg_threads) {
        float acc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < SDPA_SPLIT_NUM_SIMD; ++s) {
            acc += tg_o[s * SDPA_TG_O_STRIDE + d];
        }
        o_dst[d] = acc;
    }
}

// Helper to reduce one Q head's online-softmax state across SDPA_SPLIT_NUM_SIMD simdgroups
// and write (partial_o, partial_m, partial_l) for `(qh, split_id)`.
static inline void flush_split_head_d256(
    float m_i,
    float l_i,
    float4 o0,
    float4 o1,
    uint qh,
    uint split_id,
    uint num_splits,
    device float* partial_o,
    device float* partial_m,
    device float* partial_l,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_o,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    if (simd_lane == 0u) {
        tg_m[simd_id] = m_i;
        tg_l[simd_id] = l_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool has_any = false;
    float m_global = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < SDPA_SPLIT_NUM_SIMD; ++s) {
        if (tg_l[s] > 0.0f) {
            m_global = has_any ? max(m_global, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }

    float l_global = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < SDPA_SPLIT_NUM_SIMD; ++s) {
        float ls = tg_l[s];
        float ms_safe = (ls > 0.0f) ? tg_m[s] : m_global;
        float w_s = (ls > 0.0f) ? exp(ms_safe - m_global) : 0.0f;
        l_global = fma(ls, w_s, l_global);
    }

    float mi_safe = (l_i > 0.0f) ? m_i : m_global;
    float factor = (l_i > 0.0f) ? exp(mi_safe - m_global) : 0.0f;

    threadgroup float4* tg_o4 =
        reinterpret_cast<threadgroup float4*>(tg_o + simd_id * SDPA_TG_O_STRIDE);
    tg_o4[simd_lane] = o0 * factor;
    tg_o4[simd_lane + 32u] = o1 * factor;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t slot = size_t(qh) * size_t(num_splits) + size_t(split_id);
    if (tid == 0u) {
        partial_m[slot] = has_any ? m_global : -FLT_MAX;
        partial_l[slot] = l_global;
    }
    device float* o_dst = partial_o + slot * 256ul;
    constexpr uint tg_threads = SDPA_SPLIT_NUM_SIMD * 32u;
    for (uint d = tid; d < 256u; d += tg_threads) {
        float acc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < SDPA_SPLIT_NUM_SIMD; ++s) {
            acc += tg_o[s * SDPA_TG_O_STRIDE + d];
        }
        o_dst[d] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// GQA-4 grouped Pass 1 specialized for Qwen3.5 (`gqa_factor == 4`, `head_dim == 256`,
// 8B-aligned BF16 KV cache): each threadgroup owns 1 KV head and all 4 Q heads in its group,
// loading each K/V vector from DRAM/SLC ONCE instead of 4x (4x fewer KV reads!).
// Dispatch: groups = (num_kv_heads, num_splits, 1), tg = (SDPA_SPLIT_NUM_SIMD * 32, 1, 1).
kernel void gqa_sdpa_bf16_kv_split_p1_gqa4_d256(
    device const float* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* partial_o [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant GqaSdpaSplitParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint kvh = tg_pos.x;
    uint split_id = tg_pos.y;
    if (kvh >= p.num_kv_heads || split_id >= p.num_splits) {
        return;
    }

    uint max_k = (p.causal_offset < p.kv_len)
        ? min(p.causal_offset + 1u, p.kv_len)
        : p.kv_len;
    uint split_len = (max_k + p.num_splits - 1u) / p.num_splits;
    uint k_start = min(split_id * split_len, max_k);
    uint k_end = min(k_start + split_len, max_k);

    uint qh_base = kvh * 4u;
    bool q_aligned = ((reinterpret_cast<ulong>(q) & 15ul) == 0ul);

    float4 q0_a, q0_b, q1_a, q1_b, q2_a, q2_b, q3_a, q3_b;
    auto load_q = [&](uint g, thread float4& qa, thread float4& qb) {
        device const float* qv = q + size_t(qh_base + g) * 256ul;
        if (q_aligned) {
            device const float4* q4 = reinterpret_cast<device const float4*>(qv);
            qa = q4[simd_lane];
            qb = q4[simd_lane + 32u];
        } else {
            uint d0 = simd_lane * 4u;
            uint d1 = (simd_lane + 32u) * 4u;
            qa = float4(qv[d0], qv[d0 + 1u], qv[d0 + 2u], qv[d0 + 3u]);
            qb = float4(qv[d1], qv[d1 + 1u], qv[d1 + 2u], qv[d1 + 3u]);
        }
    };
    load_q(0u, q0_a, q0_b);
    load_q(1u, q1_a, q1_b);
    load_q(2u, q2_a, q2_b);
    load_q(3u, q3_a, q3_b);

    float4 o0_a = float4(0.0f), o0_b = float4(0.0f);
    float4 o1_a = float4(0.0f), o1_b = float4(0.0f);
    float4 o2_a = float4(0.0f), o2_b = float4(0.0f);
    float4 o3_a = float4(0.0f), o3_b = float4(0.0f);
    float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    size_t kv_head_base4 = size_t(kvh) * size_t(p.kv_stride) * 64ul;
    device const bfloat4* k_head4 = reinterpret_cast<device const bfloat4*>(k_cache) + kv_head_base4;
    device const bfloat4* v_head4 = reinterpret_cast<device const bfloat4*>(v_cache) + kv_head_base4;

    if (k_start < k_end) {
        for (uint ki = k_start + simd_id; ki < k_end; ki += SDPA_SPLIT_NUM_SIMD) {
            size_t kv_off = size_t(ki) * 64ul;
            float4 k0 = float4(k_head4[kv_off + simd_lane]);
            float4 k1 = float4(k_head4[kv_off + simd_lane + 32u]);
            float4 v0 = float4(v_head4[kv_off + simd_lane]);
            float4 v1 = float4(v_head4[kv_off + simd_lane + 32u]);

            float s0 = simd_sum(dot(q0_a, k0) + dot(q0_b, k1)) * p.scale;
            float s1 = simd_sum(dot(q1_a, k0) + dot(q1_b, k1)) * p.scale;
            float s2 = simd_sum(dot(q2_a, k0) + dot(q2_b, k1)) * p.scale;
            float s3 = simd_sum(dot(q3_a, k0) + dot(q3_b, k1)) * p.scale;

            if (l0 == 0.0f) {
                m0 = s0; l0 = 1.0f; o0_a = v0; o0_b = v1;
                m1 = s1; l1 = 1.0f; o1_a = v0; o1_b = v1;
                m2 = s2; l2 = 1.0f; o2_a = v0; o2_b = v1;
                m3 = s3; l3 = 1.0f; o3_a = v0; o3_b = v1;
            } else {
                float mn0 = max(m0, s0);
                float a0 = exp(m0 - mn0);
                float p0 = exp(s0 - mn0);
                l0 = fma(l0, a0, p0);
                m0 = mn0;
                o0_a = fma(o0_a, a0, p0 * v0);
                o0_b = fma(o0_b, a0, p0 * v1);

                float mn1 = max(m1, s1);
                float a1 = exp(m1 - mn1);
                float p1 = exp(s1 - mn1);
                l1 = fma(l1, a1, p1);
                m1 = mn1;
                o1_a = fma(o1_a, a1, p1 * v0);
                o1_b = fma(o1_b, a1, p1 * v1);

                float mn2 = max(m2, s2);
                float a2 = exp(m2 - mn2);
                float p2 = exp(s2 - mn2);
                l2 = fma(l2, a2, p2);
                m2 = mn2;
                o2_a = fma(o2_a, a2, p2 * v0);
                o2_b = fma(o2_b, a2, p2 * v1);

                float mn3 = max(m3, s3);
                float a3 = exp(m3 - mn3);
                float p3 = exp(s3 - mn3);
                l3 = fma(l3, a3, p3);
                m3 = mn3;
                o3_a = fma(o3_a, a3, p3 * v0);
                o3_b = fma(o3_b, a3, p3 * v1);
            }
        }
    }

    threadgroup float tg_m[SDPA_SPLIT_NUM_SIMD];
    threadgroup float tg_l[SDPA_SPLIT_NUM_SIMD];
    threadgroup float tg_o[SDPA_SPLIT_NUM_SIMD * SDPA_TG_O_STRIDE];

    flush_split_head_d256(
        m0, l0, o0_a, o0_b, qh_base + 0u, split_id, p.num_splits,
        partial_o, partial_m, partial_l, tg_m, tg_l, tg_o, tid, simd_lane, simd_id
    );
    flush_split_head_d256(
        m1, l1, o1_a, o1_b, qh_base + 1u, split_id, p.num_splits,
        partial_o, partial_m, partial_l, tg_m, tg_l, tg_o, tid, simd_lane, simd_id
    );
    flush_split_head_d256(
        m2, l2, o2_a, o2_b, qh_base + 2u, split_id, p.num_splits,
        partial_o, partial_m, partial_l, tg_m, tg_l, tg_o, tid, simd_lane, simd_id
    );
    flush_split_head_d256(
        m3, l3, o3_a, o3_b, qh_base + 3u, split_id, p.num_splits,
        partial_o, partial_m, partial_l, tg_m, tg_l, tg_o, tid, simd_lane, simd_id
    );
}

struct GqaSdpaSplitReduceParams {
    uint num_q_heads;
    uint head_dim;
    uint num_splits;
};

// Pass 2: reduces `num_splits` partial (o, m, l) tiles into final `out [num_q_heads, head_dim]`.
// Dispatch: groups = (num_q_heads, 1, 1), tg = (round_up_32(head_dim), 1, 1) (min 32, max 256).
kernel void gqa_sdpa_split_p2(
    device const float* partial_o [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GqaSdpaSplitReduceParams& p [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (qh >= p.num_q_heads) {
        return;
    }

    threadgroup float tg_w[SDPA_MAX_SPLITS];
    threadgroup float tg_inv_l;

    // Simdgroup 0 computes m_global, per-split rescale weights, and 1/l_global in parallel
    // (requires num_splits <= 32 and tg_size >= 32).
    if (tid < 32u) {
        bool active = (tid < p.num_splits);
        size_t slot = size_t(qh) * size_t(p.num_splits) + size_t(tid);
        float m_s = active ? partial_m[slot] : -FLT_MAX;
        float l_s = active ? partial_l[slot] : 0.0f;
        bool valid = active && (l_s > 0.0f);

        float valid_count = simd_sum(valid ? 1.0f : 0.0f);
        float m_global = simd_max(valid ? m_s : -FLT_MAX);
        float m_safe = (valid && valid_count > 0.0f) ? m_s : m_global;
        float diff = (valid && valid_count > 0.0f) ? (m_safe - m_global) : 0.0f;
        float w = (valid && valid_count > 0.0f) ? exp(diff) : 0.0f;
        float l_global = simd_sum(valid ? (l_s * w) : 0.0f);

        if (active) {
            tg_w[tid] = w;
        }
        if (tid == 0u) {
            tg_inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float acc = 0.0f;
        size_t head_base = size_t(qh) * size_t(p.num_splits) * size_t(p.head_dim);
        for (uint s = 0u; s < p.num_splits; ++s) {
            float w = tg_w[s];
            if (w > 0.0f) {
                acc = fma(partial_o[head_base + size_t(s) * size_t(p.head_dim) + tid], w, acc);
            }
        }
        out[size_t(qh) * size_t(p.head_dim) + tid] = acc * tg_inv_l;
    }
}

// =========================================================================
// Vectorized float4 output sigmoid gate
// =========================================================================

struct SigmoidMulParams {
    uint count;
    uint aligned_vec4; // 1 iff x, gate, and out byte offsets are all 16B-aligned
};

static inline float stable_sigmoid(float g) {
    float neg_abs = -abs(g);
    float e = exp(neg_abs);
    return (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

static inline float4 stable_sigmoid4(float4 g) {
    float4 neg_abs = -abs(g);
    float4 e = exp(neg_abs);
    float4 num = select(e, float4(1.0f), g >= 0.0f);
    return num / (float4(1.0f) + e);
}

// Elementwise output sigmoid gate: out[i] = x[i] * sigmoid(gate[i]).
// Each thread processes 4 elements with float4 loads/stores when 16B-aligned.
kernel void sigmoid_mul_f32(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SigmoidMulParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= p.count) {
        return;
    }
    if (p.aligned_vec4 != 0u && base + 4u <= p.count) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device const float4* g4 = reinterpret_cast<device const float4*>(gate);
        device float4* o4 = reinterpret_cast<device float4*>(out);
        o4[gid] = x4[gid] * stable_sigmoid4(g4[gid]);
    } else {
        uint rem = min(4u, p.count - base);
        for (uint k = 0u; k < rem; ++k) {
            uint idx = base + k;
            out[idx] = x[idx] * stable_sigmoid(gate[idx]);
        }
    }
}
