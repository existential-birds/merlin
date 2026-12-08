#include <metal_stdlib>
using namespace metal;

// Gated DeltaNet kernels:
//   1. causal_conv1d_silu_f32
//   2. split_l2_qk_norm_f32
//   3. gated_delta_recurrence_f32
//   4. gated_delta_recurrence_f16_state
//   5. rmsnorm_gated_f32
//   6. gdn_decode_mega_f32_state
//   7. gdn_decode_mega_f16_state

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    } else {
        float e = exp(x);
        return e / (1.0f + e);
    }
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline float softplus_f32(float x) {
    if (x > 0.0f) {
        return x + log(1.0f + exp(-x));
    } else {
        float e = exp(x);
        return (e < 1e-4f) ? (e - 0.5f * e * e) : log(1.0f + e);
    }
}

struct CausalConv1dParams {
    uint seq_len;
    uint conv_dim;
    uint kernel_size;
};

// 1 thread per channel c in [0, conv_dim).
// Maintains rolling window in registers, loops over t in [0, seq_len),
// writes silu(acc) to out[t, c], and writes final window back to conv_state.
// Supports 1 <= kernel_size <= 8.
kernel void causal_conv1d_silu_f32(
    device const float* x [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CausalConv1dParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim || p.seq_len == 0u || p.kernel_size == 0u) {
        return;
    }

    const size_t cd = size_t(p.conv_dim);

    if (p.kernel_size == 4u) {
        const size_t w_base = size_t(c) * 4u;
        const float w0 = weight[w_base + 0u];
        const float w1 = weight[w_base + 1u];
        const float w2 = weight[w_base + 2u];
        const float w3 = weight[w_base + 3u];

        float s0 = conv_state[0u * cd + size_t(c)];
        float s1 = conv_state[1u * cd + size_t(c)];
        float s2 = conv_state[2u * cd + size_t(c)];

        for (uint t = 0u; t < p.seq_len; ++t) {
            const size_t idx = size_t(t) * cd + size_t(c);
            const float x_t = x[idx];
            const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x_t * w3)));
            out[idx] = silu_f32(acc);
            s0 = s1;
            s1 = s2;
            s2 = x_t;
        }

        conv_state[0u * cd + size_t(c)] = s0;
        conv_state[1u * cd + size_t(c)] = s1;
        conv_state[2u * cd + size_t(c)] = s2;
        return;
    }

    const uint state_len = p.kernel_size - 1u;
    const size_t w_base = size_t(c) * size_t(p.kernel_size);
    float w[8];
    float win[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        w[k] = (k < p.kernel_size) ? weight[w_base + size_t(k)] : 0.0f;
        win[k] = (k < state_len) ? conv_state[size_t(k) * cd + size_t(c)] : 0.0f;
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const size_t idx = size_t(t) * cd + size_t(c);
        const float x_t = x[idx];
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k < state_len) {
                acc = fma(win[k], w[k], acc);
            } else if (k == state_len) {
                acc = fma(x_t, w[k], acc);
            }
        }
        out[idx] = silu_f32(acc);

        #pragma unroll
        for (uint k = 0u; k < 7u; ++k) {
            if (k + 1u < state_len) {
                win[k] = win[k + 1u];
            } else if (k + 1u == state_len) {
                win[k] = x_t;
            }
        }
    }

    #pragma unroll
    for (uint k = 0u; k < 7u; ++k) {
        if (k < state_len) {
            conv_state[size_t(k) * cd + size_t(c)] = win[k];
        }
    }
}

struct SplitL2QkNormParams {
    uint seq_len;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    float eps;
};

// Dispatch: 4 simdgroups (128 threads) per threadgroup, 1 simdgroup per (t, h)
// where t in [0, seq_len), h in [0, hk).
// Normalizes q (with dk^-0.5 scale) and k via L2 norm, and cooperatively copies v
// across all hk simdgroups of token t.
kernel void split_l2_qk_norm_f32(
    device const float* conv_out [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant SplitL2QkNormParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint total_rows = p.seq_len * p.hk;
    const uint row_idx = tg_id * 4u + simd_id;
    if (row_idx >= total_rows) {
        return;
    }

    const uint t = row_idx / p.hk;
    const uint h = row_idx - t * p.hk;

    const size_t key_dim = size_t(p.hk) * size_t(p.dk);
    const size_t val_dim = size_t(p.hv) * size_t(p.dv);
    const size_t conv_dim = 2u * key_dim + val_dim;

    device const float* conv_row = conv_out + size_t(t) * conv_dim;
    device const float* q_src = conv_row + size_t(h) * size_t(p.dk);
    device const float* k_src = conv_row + key_dim + size_t(h) * size_t(p.dk);
    device float* q_dst = q + size_t(row_idx) * size_t(p.dk);
    device float* k_dst = k + size_t(row_idx) * size_t(p.dk);

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = simd_lane; d < p.dk; d += 32u) {
        const float qv = q_src[d];
        const float kv = k_src[d];
        q_sq = fma(qv, qv, q_sq);
        k_sq = fma(kv, kv, k_sq);
    }

    q_sq = simd_sum(q_sq);
    k_sq = simd_sum(k_sq);

    const float q_inv = rsqrt(q_sq + p.eps) * rsqrt(float(p.dk));
    const float k_inv = rsqrt(k_sq + p.eps);

    for (uint d = simd_lane; d < p.dk; d += 32u) {
        q_dst[d] = q_src[d] * q_inv;
        k_dst[d] = k_src[d] * k_inv;
    }

    // Cooperatively copy V[t, 0..hv*dv) across the hk simdgroups assigned to token t.
    device const float* v_src = conv_row + 2u * key_dim;
    device float* v_dst = v + size_t(t) * val_dim;
    const size_t stride = size_t(p.hk) * 32u;
    for (size_t d = size_t(h) * 32u + size_t(simd_lane); d < val_dim; d += stride) {
        v_dst[d] = v_src[d];
    }
}

struct GatedDeltaRecurrenceParams {
    uint seq_len;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint vec4_aligned;
};

inline float4 to_state_vec4(float4 x, device float*) {
    return x;
}

inline half4 to_state_vec4(float4 x, device half*) {
    return half4(clamp(x, float4(-65504.0f), float4(65504.0f)));
}

inline float to_state_scalar(float x, device float*) {
    return x;
}

inline half to_state_scalar(float x, device half*) {
    return half(clamp(x, -65504.0f, 65504.0f));
}

template <typename StateT, typename StateVec4, bool UseLogGauge>
inline void gated_delta_recurrence_impl(
    device const float* q,
    device const float* k,
    device const float* v,
    device const float* a,
    device const float* b,
    device const float* a_log,
    device const float* dt_bias,
    device StateT* state,
    device const float* state_scale,
    device float* out,
    constant GatedDeltaRecurrenceParams& p,
    uint2 tg_id,
    uint lane,
    uint sg
) {
    const uint hv_idx = tg_id.y;
    const uint dv_idx = tg_id.x * 4u + sg;
    if (hv_idx >= p.hv || dv_idx >= p.dv || p.seq_len == 0u) {
        return;
    }

    const uint repeat = p.hv / p.hk;
    const uint hk_idx = hv_idx / repeat;

    float neg_exp_a_log = 0.0f;
    float bias = 0.0f;
    float alpha = 1.0f;
    if (lane == 0u) {
        neg_exp_a_log = -exp(a_log[hv_idx]);
        bias = dt_bias[hv_idx];
        if (UseLogGauge) {
            const float raw_a = state_scale[hv_idx];
            alpha = (raw_a >= 0.5f && raw_a <= 1.0f) ? raw_a : 1.0f;
        }
    }
    const float head_alpha = UseLogGauge ? simd_broadcast_first(alpha) : 1.0f;
    const float head_inv_alpha = UseLogGauge ? (1.0f / head_alpha) : 1.0f;

    device StateT* s_row =
        state + (size_t(hv_idx) * size_t(p.dv) + size_t(dv_idx)) * size_t(p.dk);

    if (p.dk == 128u && p.vec4_aligned != 0u) {
        device StateVec4* s_v4 = (device StateVec4*)s_row;
        float4 s = UseLogGauge ? (float4(s_v4[lane]) * head_alpha) : float4(s_v4[lane]);

        for (uint t = 0u; t < p.seq_len; ++t) {
            const size_t qk_base = (size_t(t) * size_t(p.hk) + size_t(hk_idx)) * 128u;
            const size_t hv_slot = size_t(t) * size_t(p.hv) + size_t(hv_idx);
            const size_t v_idx = hv_slot * size_t(p.dv) + size_t(dv_idx);

            float g = 0.0f;
            float beta = 0.0f;
            float v_val = 0.0f;
            if (lane == 0u) {
                const float sp = softplus_f32(a[hv_slot] + bias);
                g = exp(neg_exp_a_log * sp);
                beta = sigmoid_f32(b[hv_slot]);
                v_val = v[v_idx];
            }
            g = simd_broadcast_first(g);
            beta = simd_broadcast_first(beta);
            v_val = simd_broadcast_first(v_val);

            const float4 k4 = ((device const float4*)(k + qk_base))[lane];
            s *= g;

            const float kv_mem = simd_sum(dot(s, k4));
            const float delta = (v_val - kv_mem) * beta;

            s = fma(k4, delta, s);

            const float4 q4 = ((device const float4*)(q + qk_base))[lane];
            const float y = simd_sum(dot(s, q4));

            if (lane == 0u) {
                out[v_idx] = y;
            }
        }

        s_v4[lane] = to_state_vec4(UseLogGauge ? (s * head_inv_alpha) : s, state);
        return;
    }

    float s[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = j * 32u + lane;
        s[j] = (d < p.dk) ? (UseLogGauge ? (float(s_row[d]) * head_alpha) : float(s_row[d])) : 0.0f;
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const size_t qk_base = (size_t(t) * size_t(p.hk) + size_t(hk_idx)) * size_t(p.dk);
        const size_t hv_slot = size_t(t) * size_t(p.hv) + size_t(hv_idx);
        const size_t v_idx = hv_slot * size_t(p.dv) + size_t(dv_idx);

        float g = 0.0f;
        float beta = 0.0f;
        float v_val = 0.0f;
        if (lane == 0u) {
            const float sp = softplus_f32(a[hv_slot] + bias);
            g = exp(neg_exp_a_log * sp);
            beta = sigmoid_f32(b[hv_slot]);
            v_val = v[v_idx];
        }
        g = simd_broadcast_first(g);
        beta = simd_broadcast_first(beta);
        v_val = simd_broadcast_first(v_val);

        float kv_mem = 0.0f;
        float k_reg[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = j * 32u + lane;
            if (d < p.dk) {
                const float kv = k[qk_base + d];
                k_reg[j] = kv;
                s[j] *= g;
                kv_mem = fma(s[j], kv, kv_mem);
            }
        }
        kv_mem = simd_sum(kv_mem);

        const float delta = (v_val - kv_mem) * beta;

        float y = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = j * 32u + lane;
            if (d < p.dk) {
                s[j] = fma(k_reg[j], delta, s[j]);
                y = fma(s[j], q[qk_base + d], y);
            }
        }
        y = simd_sum(y);

        if (lane == 0u) {
            out[v_idx] = y;
        }
    }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = j * 32u + lane;
        if (d < p.dk) {
            s_row[d] = to_state_scalar(UseLogGauge ? (s[j] * head_inv_alpha) : s[j], state);
        }
    }
}

// Layout: 1 simdgroup (32 lanes) per (hv_idx, dv_idx) row of state[hv, dv, 0..dk).
// Dispatch: tg = (128, 1, 1), groups = (ceil(dv / 4), hv, 1).
// Supports 1 <= dk <= 256 and hv % hk == 0.
kernel void gated_delta_recurrence_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant GatedDeltaRecurrenceParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    gated_delta_recurrence_impl<float, float4, false>(
        q, k, v, a, b, a_log, dt_bias, state, nullptr, out, p, tg_id, lane, sg);
}

// Identical layout to gated_delta_recurrence_f32 with FP16 SLC-resident state[hv, dv, dk],
// read-only per-head FP32 log-gauge `state_scale[hv]` (`S_h = alpha_h * S_tilde_h`, race-free
// across threadgroups), and FP32 register accumulation across the entire sequence.
// Dispatch: tg = (128, 1, 1), groups = (ceil(dv / 4), hv, 1).
kernel void gated_delta_recurrence_f16_state(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device half* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant GatedDeltaRecurrenceParams& p [[buffer(9)]],
    device const float* state_scale [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    gated_delta_recurrence_impl<half, half4, true>(
        q, k, v, a, b, a_log, dt_bias, state, state_scale, out, p, tg_id, lane, sg);
}

struct RmsNormGatedParams {
    uint rows;
    uint cols;
    float eps;
};

// Dispatch: 4 simdgroups (128 threads) per threadgroup, 1 simdgroup per row.
// Standard RMSNorm (* w, NO +1.0 offset) gated by silu(z).
kernel void rmsnorm_gated_f32(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsNormGatedParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + sg;
    if (row >= p.rows) {
        return;
    }

    const size_t base = size_t(row) * size_t(p.cols);
    device const float* x_row = x + base;
    device const float* z_row = z + base;
    device float* out_row = out + base;

    float sum_sq = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        const float xv = x_row[c];
        sum_sq = fma(xv, xv, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    const float inv_rms = rsqrt(sum_sq / float(p.cols) + p.eps);
    for (uint c = lane; c < p.cols; c += 32u) {
        const float normed = x_row[c] * inv_rms * w[c];
        out_row[c] = normed * silu_f32(z_row[c]);
    }
}

struct GdnDecodeMegaParams {
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint conv_kernel;
    float eps;
    float qk_eps;
    // Bit 0: state buffer offset is aligned for float4 (16B) / half4 (8B) when dk == 128.
    // Bit 1: conv_w buffer offset is 16B-aligned for float4 loads when conv_kernel == 4.
    uint align_flags;
};

inline float conv1d_step_silu_inplace(
    device const float* mixed_qkv,
    device float* conv_state,
    device const float* conv_w,
    size_t c,
    size_t conv_dim,
    uint conv_kernel,
    bool conv_w_vec4
) {
    const float x_t = mixed_qkv[c];
    if (conv_kernel == 4u) {
        const float s0 = conv_state[0u * conv_dim + c];
        const float s1 = conv_state[1u * conv_dim + c];
        const float s2 = conv_state[2u * conv_dim + c];
        float acc;
        if (conv_w_vec4) {
            const float4 w = ((device const float4*)conv_w)[c];
            acc = fma(s0, w.x, fma(s1, w.y, fma(s2, w.z, x_t * w.w)));
        } else {
            const size_t wb = c * 4u;
            acc = fma(
                s0,
                conv_w[wb + 0u],
                fma(s1, conv_w[wb + 1u], fma(s2, conv_w[wb + 2u], x_t * conv_w[wb + 3u]))
            );
        }
        conv_state[0u * conv_dim + c] = s1;
        conv_state[1u * conv_dim + c] = s2;
        conv_state[2u * conv_dim + c] = x_t;
        return silu_f32(acc);
    }

    const uint state_len = conv_kernel - 1u;
    const size_t wb = c * size_t(conv_kernel);
    float win[8];
    float acc = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        if (k < state_len) {
            win[k] = conv_state[size_t(k) * conv_dim + c];
            acc = fma(win[k], conv_w[wb + size_t(k)], acc);
        } else if (k == state_len) {
            acc = fma(x_t, conv_w[wb + size_t(k)], acc);
        }
    }
    #pragma unroll
    for (uint k = 0u; k < 7u; ++k) {
        if (k + 1u < state_len) {
            conv_state[size_t(k) * conv_dim + c] = win[k + 1u];
        } else if (k + 1u == state_len) {
            conv_state[size_t(k) * conv_dim + c] = x_t;
        }
    }
    return silu_f32(acc);
}

// Single-dispatch 5-in-1 GDN decode mega-op (seq_len == 1):
//   1. Causal conv1d + SiLU with in-place rolling conv_state update
//   2. Split Q/K/V in threadgroup SRAM (zero intermediate global memory writes)
//   3. L2 QK-norm (q scaled by dk^-0.5) + scalar (g, beta) computed once per head
//   4. Gated delta-rule recurrent state update (half4/float4 coalesced, FP32 register math)
//   5. RMSNormGated (standard * w, NO +1.0) directly into out[hv, dv]
//
// Race-free threadgroup mapping:
//   groups = (hk, 1, 1) — each threadgroup exclusively owns one key-head group `hk_idx`
//   and all `repeat = hv / hk` associated value heads. Every Q, K, and V channel in
//   `conv_state` is owned by exactly one threadgroup, eliminating both WAW and WAR hazards
//   under arbitrary GPU threadgroup scheduling (even when hv > hk).
//   For Qwen3.5 (repeat == 2, dk == 128, dv == 128), Phase 1 runs 512-way parallel (1 channel
//   per thread), L2 QK-norm fuses into Phase 3 register loads, and Phase 4 reuses y_sq
//   accumulated during Phase 3 — completing all 5 ops in 2 threadgroup barriers total.
template <bool UseLogGauge>
inline void compute_head_gauge_step(
    uint h,
    uint slot_lane,
    float g,
    float beta,
    device float* state_scale,
    threadgroup float* tg_s_mul,
    threadgroup float* tg_alpha,
    threadgroup float* tg_beta_inv_alpha
) {
    if (UseLogGauge) {
        const float raw_a = state_scale[h];
        const float alpha_prev = (raw_a >= 0.5f && raw_a <= 1.0f) ? raw_a : 1.0f;
        const float prod = alpha_prev * g;
        const bool prod_is_nan = (as_type<uint>(prod) & 0x7FFFFFFFu) > 0x7F800000u;
        const float alpha_raw = prod_is_nan ? prod : min(prod, 1.0f);
        float s_mul;
        float alpha_new;
        float inv_alpha_new;
        if (!prod_is_nan && alpha_raw >= 0.5f) {
            // Slow-decay regime: keep S_tilde untouched by g and track exact decay in FP32 `state_scale[h]`.
            s_mul = 1.0f;
            alpha_new = alpha_raw;
            inv_alpha_new = 1.0f / alpha_raw;
        } else if (!prod_is_nan && alpha_raw >= 0.25f) {
            // Exact power-of-2 FP16 exponent decrement (0 ULP mantissa loss for normals).
            s_mul = 0.5f;
            alpha_new = alpha_raw * 2.0f;
            inv_alpha_new = 1.0f / alpha_new;
        } else {
            // Fast decay or reset: absorb full decay directly and reset gauge to 1.0.
            s_mul = alpha_raw;
            alpha_new = 1.0f;
            inv_alpha_new = 1.0f;
        }
        tg_s_mul[slot_lane] = s_mul;
        tg_alpha[slot_lane] = alpha_new;
        tg_beta_inv_alpha[slot_lane] = beta * inv_alpha_new;
        state_scale[h] = alpha_new;
    } else {
        tg_s_mul[slot_lane] = g;
        tg_alpha[slot_lane] = 1.0f;
        tg_beta_inv_alpha[slot_lane] = beta;
    }
}

template <typename StateT, typename StateVec4, bool UseLogGauge>
inline void gdn_decode_mega_impl(
    device const float* mixed_qkv,
    device const float* z,
    device const float* a,
    device const float* b,
    device float* conv_state,
    device const float* conv_w,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_w,
    device StateT* state,
    device float* state_scale,
    device float* out,
    constant GdnDecodeMegaParams& p,
    threadgroup float4* q_tg_v4,
    threadgroup float4* k_tg_v4,
    threadgroup float* v_tg,
    threadgroup float* y_tg,
    threadgroup float* tg_s_mul,
    threadgroup float* tg_alpha,
    threadgroup float* tg_beta_inv_alpha,
    threadgroup float* tg_qk_sq,
    threadgroup float* tg_y_sq,
    uint hk_idx,
    uint lane,
    uint sg,
    uint tg_size
) {
    if (hk_idx >= p.hk || p.dk == 0u || p.dv == 0u || p.conv_kernel == 0u) {
        return;
    }

    threadgroup float* q_tg = (threadgroup float*)q_tg_v4;
    threadgroup float* k_tg = (threadgroup float*)k_tg_v4;

    const bool state_vec4 = (p.align_flags & 1u) != 0u;
    const bool conv_w_vec4 = (p.align_flags & 2u) != 0u;
    const uint repeat = p.hv / p.hk;
    const uint total_sgs = tg_size >> 5u;
    const uint slots_per_tg = (repeat >= 2u && total_sgs >= 8u) ? 2u : 1u;
    const uint sgs_per_slot = total_sgs / slots_per_tg;
    const uint slot = sg / sgs_per_slot;
    const uint sub_sg = sg - slot * sgs_per_slot;
    const uint slot_off = slot * 256u;

    const size_t key_dim = size_t(p.hk) * size_t(p.dk);
    const size_t val_dim = size_t(p.hv) * size_t(p.dv);
    const size_t conv_dim = 2u * key_dim + val_dim;
    const size_t q_off = size_t(hk_idx) * size_t(p.dk);
    const size_t k_off = key_dim + size_t(hk_idx) * size_t(p.dk);
    const size_t v_base_off = 2u * key_dim;

    // Fast path for Qwen3.5 (dk == 128, dv == 128, repeat == 2, total_sgs >= 16):
    //   - Phase 1: 512 threads (sg 0..15) process Q, K, V0, V1 at 1 channel/thread!
    //   - Phase 2: L2 QK-norm fused into Phase 3 register loads (no extra barrier or SRAM pass)!
    //   - Phase 3: 4x contiguous pipelined half4/float4 state loads + free y_sq accumulation!
    //   - Phase 4: 256 threads (128/head) run RMSNormGated at 1 element/thread!
    if (p.dk == 128u && p.dv == 128u && repeat == 2u && state_vec4 && total_sgs >= 16u) {
        const uint hv0 = hk_idx * 2u;
        const uint hv1 = hv0 + 1u;

        // Phase 1: 1 channel per thread across sg 0..15 (512 channels = Q + K + V0 + V1).
        if (sg < 4u) {
            const uint d = sg * 32u + lane;
            const float qv = conv1d_step_silu_inplace(
                mixed_qkv, conv_state, conv_w, q_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
            q_tg[d] = qv;
            const float sq = simd_sum(qv * qv);
            if (lane == 0u) {
                tg_qk_sq[sg] = sq;
            }
        } else if (sg < 8u) {
            const uint local_sg = sg - 4u;
            const uint d = local_sg * 32u + lane;
            const float kv = conv1d_step_silu_inplace(
                mixed_qkv, conv_state, conv_w, k_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
            k_tg[d] = kv;
            const float sq = simd_sum(kv * kv);
            if (lane == 0u) {
                tg_qk_sq[4u + local_sg] = sq;
            }
        } else if (sg < 12u) {
            const uint d = (sg - 8u) * 32u + lane;
            const size_t v0_off = v_base_off + size_t(hv0) * 128u;
            v_tg[d] = conv1d_step_silu_inplace(
                mixed_qkv, conv_state, conv_w, v0_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
        } else if (sg < 16u) {
            const uint d = (sg - 12u) * 32u + lane;
            const size_t v1_off = v_base_off + size_t(hv1) * 128u;
            v_tg[256u + d] = conv1d_step_silu_inplace(
                mixed_qkv, conv_state, conv_w, v1_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
        }

        // Overlap scalar (g, beta) + per-head log-gauge step on sg 16 (if tg == 1024) or sg 8 (if tg == 512).
        const uint g_sg_fast = (total_sgs > 16u) ? 16u : 8u;
        if (sg == g_sg_fast && lane < 2u) {
            const uint h = hv0 + lane;
            const float sp = softplus_f32(a[h] + dt_bias[h]);
            const float g = exp(-exp(a_log[h]) * sp);
            const float beta = sigmoid_f32(b[h]);
            compute_head_gauge_step<UseLogGauge>(
                h, lane, g, beta, state_scale, tg_s_mul, tg_alpha, tg_beta_inv_alpha);
        }

        // Barrier 1: raw q_tg, k_tg, tg_qk_sq, v_tg[0..1], tg_s_mul, tg_alpha, tg_beta_inv_alpha are ready.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2+3: fuse L2 QK-norm into register loads + 4x pipelined state update.
        const float q_sq = tg_qk_sq[0] + tg_qk_sq[1] + tg_qk_sq[2] + tg_qk_sq[3];
        const float k_sq = tg_qk_sq[4] + tg_qk_sq[5] + tg_qk_sq[6] + tg_qk_sq[7];
        const float q_inv = rsqrt(q_sq + p.qk_eps) * rsqrt(128.0f);
        const float k_inv = rsqrt(k_sq + p.qk_eps);

        const float4 q4 = q_tg_v4[lane] * q_inv;
        const float4 k4 = k_tg_v4[lane] * k_inv;
        const float s_mul = tg_s_mul[slot];
        const float alpha = UseLogGauge ? tg_alpha[slot] : 1.0f;
        const float beta_inv_alpha = tg_beta_inv_alpha[slot];
        const uint hv_idx = hv0 + slot;

        device StateVec4* s_head =
            (device StateVec4*)(state + size_t(hv_idx) * (128u * 128u));

        float sg_y_sq = 0.0f;
        const uint stride4 = sgs_per_slot * 4u;
        for (uint base_dv = sub_sg * 4u; base_dv < 128u; base_dv += stride4) {
            device StateVec4* r0 = s_head + size_t(base_dv + 0u) * 32u;
            device StateVec4* r1 = s_head + size_t(base_dv + 1u) * 32u;
            device StateVec4* r2 = s_head + size_t(base_dv + 2u) * 32u;
            device StateVec4* r3 = s_head + size_t(base_dv + 3u) * 32u;

            float4 s0 = float4(r0[lane]) * s_mul;
            float4 s1 = float4(r1[lane]) * s_mul;
            float4 s2 = float4(r2[lane]) * s_mul;
            float4 s3 = float4(r3[lane]) * s_mul;

            const float v0 = v_tg[slot_off + base_dv + 0u];
            const float v1 = v_tg[slot_off + base_dv + 1u];
            const float v2 = v_tg[slot_off + base_dv + 2u];
            const float v3 = v_tg[slot_off + base_dv + 3u];

            const float kv0 = UseLogGauge ? (simd_sum(dot(s0, k4)) * alpha) : simd_sum(dot(s0, k4));
            const float kv1 = UseLogGauge ? (simd_sum(dot(s1, k4)) * alpha) : simd_sum(dot(s1, k4));
            const float kv2 = UseLogGauge ? (simd_sum(dot(s2, k4)) * alpha) : simd_sum(dot(s2, k4));
            const float kv3 = UseLogGauge ? (simd_sum(dot(s3, k4)) * alpha) : simd_sum(dot(s3, k4));

            s0 = fma(k4, (v0 - kv0) * beta_inv_alpha, s0);
            s1 = fma(k4, (v1 - kv1) * beta_inv_alpha, s1);
            s2 = fma(k4, (v2 - kv2) * beta_inv_alpha, s2);
            s3 = fma(k4, (v3 - kv3) * beta_inv_alpha, s3);

            // Issue all 4 coalesced stores while overlapping dot(s, q4) reductions.
            r0[lane] = to_state_vec4(s0, state);
            r1[lane] = to_state_vec4(s1, state);
            r2[lane] = to_state_vec4(s2, state);
            r3[lane] = to_state_vec4(s3, state);

            const float y0 = UseLogGauge ? (simd_sum(dot(s0, q4)) * alpha) : simd_sum(dot(s0, q4));
            const float y1 = UseLogGauge ? (simd_sum(dot(s1, q4)) * alpha) : simd_sum(dot(s1, q4));
            const float y2 = UseLogGauge ? (simd_sum(dot(s2, q4)) * alpha) : simd_sum(dot(s2, q4));
            const float y3 = UseLogGauge ? (simd_sum(dot(s3, q4)) * alpha) : simd_sum(dot(s3, q4));

            if (lane == 0u) {
                y_tg[slot_off + base_dv + 0u] = y0;
                y_tg[slot_off + base_dv + 1u] = y1;
                y_tg[slot_off + base_dv + 2u] = y2;
                y_tg[slot_off + base_dv + 3u] = y3;
                sg_y_sq = fma(y0, y0, fma(y1, y1, fma(y2, y2, fma(y3, y3, sg_y_sq))));
            }
        }
        if (lane == 0u) {
            tg_y_sq[slot * 16u + sub_sg] = sg_y_sq;
        }

        // Barrier 2: y_tg and tg_y_sq are complete for Phase 4.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: 128 threads per head (1 element/thread, zero loop, zero extra barrier).
        if (sub_sg < 4u) {
            const uint d = sub_sg * 32u + lane;
            float total_sq = 0.0f;
            for (uint s = 0u; s < sgs_per_slot; ++s) {
                total_sq += tg_y_sq[slot * 16u + s];
            }
            const float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + p.eps);
            const size_t out_idx = size_t(hv_idx) * 128u + size_t(d);
            const float normed = y_tg[slot_off + d] * inv_rms * norm_w[d];
            out[out_idx] = normed * silu_f32(z[out_idx]);
        }
        return;
    }

    // General path supporting 1 <= dk <= 256, 1 <= dv <= 256, 1 <= conv_kernel <= 8, any hv % hk == 0.
    // Fused Phase 1+2A: sg 0 computes Q conv1d + SiLU + L2 norm (with dk^-0.5);
    // sg 1 computes K conv1d + SiLU + L2 norm. Both write directly to TG SRAM once per hk_idx.
    if (sg == 0u) {
        if (p.dk == 128u) {
            float q_reg[4];
            float q_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = j * 32u + lane;
                const float qv = conv1d_step_silu_inplace(
                    mixed_qkv, conv_state, conv_w, q_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
                q_reg[j] = qv;
                q_sq = fma(qv, qv, q_sq);
            }
            q_sq = simd_sum(q_sq);
            const float q_inv = rsqrt(q_sq + p.qk_eps) * rsqrt(128.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                q_tg[j * 32u + lane] = q_reg[j] * q_inv;
            }
        } else {
            float q_reg[8];
            float q_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = j * 32u + lane;
                if (d < p.dk) {
                    const float qv = conv1d_step_silu_inplace(
                        mixed_qkv, conv_state, conv_w, q_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
                    q_reg[j] = qv;
                    q_sq = fma(qv, qv, q_sq);
                }
            }
            q_sq = simd_sum(q_sq);
            const float q_inv = rsqrt(q_sq + p.qk_eps) * rsqrt(float(p.dk));
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = j * 32u + lane;
                if (d < p.dk) {
                    q_tg[d] = q_reg[j] * q_inv;
                }
            }
        }
    } else if (sg == 1u) {
        if (p.dk == 128u) {
            float k_reg[4];
            float k_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = j * 32u + lane;
                const float kv = conv1d_step_silu_inplace(
                    mixed_qkv, conv_state, conv_w, k_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
                k_reg[j] = kv;
                k_sq = fma(kv, kv, k_sq);
            }
            k_sq = simd_sum(k_sq);
            const float k_inv = rsqrt(k_sq + p.qk_eps);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                k_tg[j * 32u + lane] = k_reg[j] * k_inv;
            }
        } else {
            float k_reg[8];
            float k_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = j * 32u + lane;
                if (d < p.dk) {
                    const float kv = conv1d_step_silu_inplace(
                        mixed_qkv, conv_state, conv_w, k_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
                    k_reg[j] = kv;
                    k_sq = fma(kv, kv, k_sq);
                }
            }
            k_sq = simd_sum(k_sq);
            const float k_inv = rsqrt(k_sq + p.qk_eps);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = j * 32u + lane;
                if (d < p.dk) {
                    k_tg[d] = k_reg[j] * k_inv;
                }
            }
        }
    }

    const uint g_sg = (slots_per_tg == 2u) ? 4u : 3u;
    for (uint r_base = 0u; r_base < repeat; r_base += slots_per_tg) {
        if (r_base > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 1+2B: V conv1d + SiLU and scalar (g, beta) overlap with sg 0/1 on r_base == 0.
        if (sg == 2u) {
            const uint hv0 = hk_idx * repeat + r_base;
            const size_t v0_off = v_base_off + size_t(hv0) * size_t(p.dv);
            for (uint d = lane; d < p.dv; d += 32u) {
                v_tg[d] = conv1d_step_silu_inplace(
                    mixed_qkv, conv_state, conv_w, v0_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
            }
        } else if (slots_per_tg == 2u && sg == 3u) {
            const uint r1 = r_base + 1u;
            if (r1 < repeat) {
                const uint hv1 = hk_idx * repeat + r1;
                const size_t v1_off = v_base_off + size_t(hv1) * size_t(p.dv);
                for (uint d = lane; d < p.dv; d += 32u) {
                    v_tg[256u + d] = conv1d_step_silu_inplace(
                        mixed_qkv, conv_state, conv_w, v1_off + size_t(d), conv_dim, p.conv_kernel, conv_w_vec4);
                }
            }
        } else if (sg == g_sg && lane < slots_per_tg) {
            const uint r_l = r_base + lane;
            if (r_l < repeat) {
                const uint h = hk_idx * repeat + r_l;
                const float sp = softplus_f32(a[h] + dt_bias[h]);
                const float g = exp(-exp(a_log[h]) * sp);
                const float beta = sigmoid_f32(b[h]);
                compute_head_gauge_step<UseLogGauge>(
                    h, lane, g, beta, state_scale, tg_s_mul, tg_alpha, tg_beta_inv_alpha);
            }
        }

        // Barrier 1: q_tg, k_tg, v_tg[slot], tg_s_mul, tg_alpha, tg_beta_inv_alpha are visible.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r = r_base + slot;
        const bool slot_active = (r < repeat);
        const uint hv_idx = hk_idx * repeat + r;

        // Phase 3: Gated delta-rule recurrent state update.
        if (slot_active) {
            const float s_mul = tg_s_mul[slot];
            const float alpha = UseLogGauge ? tg_alpha[slot] : 1.0f;
            const float beta_inv_alpha = tg_beta_inv_alpha[slot];

            if (p.dk == 128u && state_vec4) {
                const float4 q4 = q_tg_v4[lane];
                const float4 k4 = k_tg_v4[lane];
                device StateVec4* s_head =
                    (device StateVec4*)(state + size_t(hv_idx) * size_t(p.dv) * 128u);

                const uint stride4 = sgs_per_slot * 4u;
                uint base_dv = sub_sg * 4u;
                for (; base_dv + 3u < p.dv; base_dv += stride4) {
                    device StateVec4* r0 = s_head + size_t(base_dv + 0u) * 32u;
                    device StateVec4* r1 = s_head + size_t(base_dv + 1u) * 32u;
                    device StateVec4* r2 = s_head + size_t(base_dv + 2u) * 32u;
                    device StateVec4* r3 = s_head + size_t(base_dv + 3u) * 32u;

                    float4 s0 = float4(r0[lane]) * s_mul;
                    float4 s1 = float4(r1[lane]) * s_mul;
                    float4 s2 = float4(r2[lane]) * s_mul;
                    float4 s3 = float4(r3[lane]) * s_mul;

                    const float v0 = v_tg[slot_off + base_dv + 0u];
                    const float v1 = v_tg[slot_off + base_dv + 1u];
                    const float v2 = v_tg[slot_off + base_dv + 2u];
                    const float v3 = v_tg[slot_off + base_dv + 3u];

                    const float kv0 = UseLogGauge ? (simd_sum(dot(s0, k4)) * alpha) : simd_sum(dot(s0, k4));
                    s0 = fma(k4, (v0 - kv0) * beta_inv_alpha, s0);
                    const float y0 = UseLogGauge ? (simd_sum(dot(s0, q4)) * alpha) : simd_sum(dot(s0, q4));
                    r0[lane] = to_state_vec4(s0, state);

                    const float kv1 = UseLogGauge ? (simd_sum(dot(s1, k4)) * alpha) : simd_sum(dot(s1, k4));
                    s1 = fma(k4, (v1 - kv1) * beta_inv_alpha, s1);
                    const float y1 = UseLogGauge ? (simd_sum(dot(s1, q4)) * alpha) : simd_sum(dot(s1, q4));
                    r1[lane] = to_state_vec4(s1, state);

                    const float kv2 = UseLogGauge ? (simd_sum(dot(s2, k4)) * alpha) : simd_sum(dot(s2, k4));
                    s2 = fma(k4, (v2 - kv2) * beta_inv_alpha, s2);
                    const float y2 = UseLogGauge ? (simd_sum(dot(s2, q4)) * alpha) : simd_sum(dot(s2, q4));
                    r2[lane] = to_state_vec4(s2, state);

                    const float kv3 = UseLogGauge ? (simd_sum(dot(s3, k4)) * alpha) : simd_sum(dot(s3, k4));
                    s3 = fma(k4, (v3 - kv3) * beta_inv_alpha, s3);
                    const float y3 = UseLogGauge ? (simd_sum(dot(s3, q4)) * alpha) : simd_sum(dot(s3, q4));
                    r3[lane] = to_state_vec4(s3, state);

                    if (lane == 0u) {
                        y_tg[slot_off + base_dv + 0u] = y0;
                        y_tg[slot_off + base_dv + 1u] = y1;
                        y_tg[slot_off + base_dv + 2u] = y2;
                        y_tg[slot_off + base_dv + 3u] = y3;
                    }
                }
                for (uint dv_idx = base_dv; dv_idx < p.dv && dv_idx < base_dv + 4u; ++dv_idx) {
                    device StateVec4* s_row = s_head + size_t(dv_idx) * 32u;
                    float4 s = float4(s_row[lane]) * s_mul;

                    const float kv_mem = UseLogGauge ? (simd_sum(dot(s, k4)) * alpha) : simd_sum(dot(s, k4));
                    const float delta = (v_tg[slot_off + dv_idx] - kv_mem) * beta_inv_alpha;

                    s = fma(k4, delta, s);
                    const float y = UseLogGauge ? (simd_sum(dot(s, q4)) * alpha) : simd_sum(dot(s, q4));

                    s_row[lane] = to_state_vec4(s, state);
                    if (lane == 0u) {
                        y_tg[slot_off + dv_idx] = y;
                    }
                }
            } else {
                float q_reg[8];
                float k_reg[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint d = j * 32u + lane;
                    q_reg[j] = (d < p.dk) ? q_tg[d] : 0.0f;
                    k_reg[j] = (d < p.dk) ? k_tg[d] : 0.0f;
                }

                device StateT* s_head = state + size_t(hv_idx) * size_t(p.dv) * size_t(p.dk);
                for (uint dv_idx = sub_sg; dv_idx < p.dv; dv_idx += sgs_per_slot) {
                    device StateT* s_row = s_head + size_t(dv_idx) * size_t(p.dk);
                    float s_reg[8];
                    float kv_mem = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint d = j * 32u + lane;
                        if (d < p.dk) {
                            const float sv = float(s_row[d]) * s_mul;
                            s_reg[j] = sv;
                            kv_mem = fma(sv, k_reg[j], kv_mem);
                        }
                    }
                    kv_mem = UseLogGauge ? (simd_sum(kv_mem) * alpha) : simd_sum(kv_mem);

                    const float delta = (v_tg[slot_off + dv_idx] - kv_mem) * beta_inv_alpha;
                    float y = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint d = j * 32u + lane;
                        if (d < p.dk) {
                            const float s_new = fma(k_reg[j], delta, s_reg[j]);
                            y = fma(s_new, q_reg[j], y);
                            s_row[d] = to_state_scalar(s_new, state);
                        }
                    }
                    y = UseLogGauge ? (simd_sum(y) * alpha) : simd_sum(y);

                    if (lane == 0u) {
                        y_tg[slot_off + dv_idx] = y;
                    }
                }
            }
        }

        // Barrier 2: y_tg[slot][0..dv] is complete for Phase 4 RMSNormGated.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: RMSNormGated directly from y_tg[slot] -> out[hv_idx, 0..dv].
        // Standard * norm_w (NO +1.0 offset), gated by silu(z).
        if (slot_active && sub_sg == 0u) {
            const size_t out_base = size_t(hv_idx) * size_t(p.dv);
            if (p.dv == 128u) {
                float y_reg[4];
                float sum_sq = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = j * 32u + lane;
                    const float yv = y_tg[slot_off + d];
                    y_reg[j] = yv;
                    sum_sq = fma(yv, yv, sum_sq);
                }
                sum_sq = simd_sum(sum_sq);
                const float inv_rms = rsqrt(sum_sq * (1.0f / 128.0f) + p.eps);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = j * 32u + lane;
                    const float normed = y_reg[j] * inv_rms * norm_w[d];
                    out[out_base + size_t(d)] = normed * silu_f32(z[out_base + size_t(d)]);
                }
            } else {
                float y_reg[8];
                float sum_sq = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint d = j * 32u + lane;
                    if (d < p.dv) {
                        const float yv = y_tg[slot_off + d];
                        y_reg[j] = yv;
                        sum_sq = fma(yv, yv, sum_sq);
                    }
                }
                sum_sq = simd_sum(sum_sq);
                const float inv_rms = rsqrt(sum_sq / float(p.dv) + p.eps);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint d = j * 32u + lane;
                    if (d < p.dv) {
                        const float normed = y_reg[j] * inv_rms * norm_w[d];
                        out[out_base + size_t(d)] = normed * silu_f32(z[out_base + size_t(d)]);
                    }
                }
            }
        }
    }
}

kernel void gdn_decode_mega_f32_state(
    device const float* mixed_qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device const float* conv_w [[buffer(5)]],
    device const float* a_log [[buffer(6)]],
    device const float* dt_bias [[buffer(7)]],
    device const float* norm_w [[buffer(8)]],
    device float* state [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant GdnDecodeMegaParams& p [[buffer(11)]],
    uint hk_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float4 q_tg_v4[64];
    threadgroup float4 k_tg_v4[64];
    threadgroup float v_tg[512];
    threadgroup float y_tg[512];
    threadgroup float tg_s_mul[2];
    threadgroup float tg_alpha[2];
    threadgroup float tg_beta_inv_alpha[2];
    threadgroup float tg_qk_sq[8];
    threadgroup float tg_y_sq[32];

    gdn_decode_mega_impl<float, float4, false>(
        mixed_qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, norm_w, state, nullptr, out, p,
        q_tg_v4, k_tg_v4, v_tg, y_tg, tg_s_mul, tg_alpha, tg_beta_inv_alpha, tg_qk_sq, tg_y_sq,
        hk_idx, lane, sg, tg_size
    );
}

kernel void gdn_decode_mega_f16_state(
    device const float* mixed_qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device const float* conv_w [[buffer(5)]],
    device const float* a_log [[buffer(6)]],
    device const float* dt_bias [[buffer(7)]],
    device const float* norm_w [[buffer(8)]],
    device half* state [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant GdnDecodeMegaParams& p [[buffer(11)]],
    device float* state_scale [[buffer(12)]],
    uint hk_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float4 q_tg_v4[64];
    threadgroup float4 k_tg_v4[64];
    threadgroup float v_tg[512];
    threadgroup float y_tg[512];
    threadgroup float tg_s_mul[2];
    threadgroup float tg_alpha[2];
    threadgroup float tg_beta_inv_alpha[2];
    threadgroup float tg_qk_sq[8];
    threadgroup float tg_y_sq[32];

    gdn_decode_mega_impl<half, half4, true>(
        mixed_qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, norm_w, state, state_scale, out, p,
        q_tg_v4, k_tg_v4, v_tg, y_tg, tg_s_mul, tg_alpha, tg_beta_inv_alpha, tg_qk_sq, tg_y_sq,
        hk_idx, lane, sg, tg_size
    );
}
