#include <metal_stdlib>
using namespace metal;

// GPU-side Philox-4x32-10 PRNG + repetition penalty + 2-stage greedy/min_p token sampler.

constant uint SAMPLE_BLOCK_THREADS = 256u;
constant uint SAMPLE_BLOCK_ELEMS = 1024u;

// Standard Salmon et al. (2011) Philox-4x32-10 counter-based PRNG.
// Produces bit-identical outputs to `merlin_ops::cpu_ref::philox4x32_10`.
inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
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

// Uniform f32 derived deterministically from (seed, step) via Philox-4x32-10.
// Bit-identical to `merlin_ops::cpu_ref::philox_uniform_f32`.
inline float philox_uniform_f32(uint seed_lo, uint seed_hi, uint step_lo, uint step_hi) {
    uint4 out = philox4x32_10(uint4(step_lo, step_hi, 0u, 0u), uint2(seed_lo, seed_hi));
    uint mantissa = out.x >> 8u;
    return (float(mantissa) + 0.5f) * (1.0f / 16777216.0f);
}

struct PhiloxPair {
    uint seed_lo;
    uint seed_hi;
    uint step_lo;
    uint step_hi;
};

kernel void philox_uniform_batch(
    device const PhiloxPair* pairs [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        PhiloxPair p = pairs[gid];
        out[gid] = philox_uniform_f32(p.seed_lo, p.seed_hi, p.step_lo, p.step_hi);
    }
}

struct RepPenaltyParams {
    uint vocab_size;
    uint num_recent;
    float penalty;
};

// In-place repetition penalty over deduplicated recent token IDs.
// Caller must pass unique token IDs in `unique_recent_tokens` to avoid write races.
kernel void apply_repetition_penalty_f32(
    device float* logits [[buffer(0)]],
    device const uint* unique_recent_tokens [[buffer(1)]],
    constant RepPenaltyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_recent) {
        return;
    }
    uint tok = unique_recent_tokens[gid];
    if (tok < p.vocab_size) {
        float val = logits[tok];
        logits[tok] = (val > 0.0f) ? precise::divide(val, p.penalty) : (val * p.penalty);
    }
}

// Strict smallest-index tie-breaking argmax comparator with 0xFFFFFFFFu empty sentinel.
// Explicitly rejects NaN candidates so lane ordering never latches a NaN over finite logits.
inline bool argmax_better(float a_val, uint a_idx, float b_val, uint b_idx) {
    if (a_idx == 0xFFFFFFFFu || isnan(a_val)) {
        return false;
    }
    if (b_idx == 0xFFFFFFFFu || isnan(b_val)) {
        return true;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

inline void argmax_reduce_simd(thread float& val, thread uint& idx) {
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float other_val = simd_shuffle_down(val, offset);
        uint other_idx = simd_shuffle_down(idx, offset);
        if (argmax_better(other_val, other_idx, val, idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

inline float min_p_weight(float logit, float global_max, float temperature, float eff_min_p) {
    if (logit == global_max) {
        return (1.0f >= eff_min_p) ? 1.0f : 0.0f;
    }
    float diff = logit - global_max;
    float scaled = precise::divide(diff, temperature);
    if (!(scaled >= -104.0f)) {
        return 0.0f;
    }
    float w = precise::exp(scaled);
    return (w >= eff_min_p) ? w : 0.0f;
}

// Exclusive prefix sum + total across 256 threads (8 simdgroups of 32).
inline void tg_prefix_sum_256(
    float val,
    uint simd_lane,
    uint simd_id,
    threadgroup float* sg_buf,
    thread float& out_excl,
    thread float& out_total
) {
    float lane_excl = simd_prefix_exclusive_sum(val);
    float lane_incl = lane_excl + val;
    if (simd_lane == 31u) {
        sg_buf[simd_id] = lane_incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float sg_val = (simd_lane < 8u) ? sg_buf[simd_lane] : 0.0f;
        float sg_excl = simd_prefix_exclusive_sum(sg_val);
        if (simd_lane < 8u) {
            sg_buf[simd_lane] = sg_excl;
        }
        if (simd_lane == 7u) {
            sg_buf[8] = sg_excl + sg_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    out_excl = sg_buf[simd_id] + lane_excl;
    out_total = sg_buf[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline uint tg_min_u32(
    uint val,
    uint simd_lane,
    uint simd_id,
    threadgroup uint* sg_u32
) {
    uint m = simd_min(val);
    if (simd_lane == 0u) {
        sg_u32[simd_id] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint v = (simd_lane < 8u) ? sg_u32[simd_lane] : 0xFFFFFFFFu;
        uint res = simd_min(v);
        if (simd_lane == 0u) {
            sg_u32[8] = res;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint result = sg_u32[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

inline int tg_max_i32(
    int val,
    uint simd_lane,
    uint simd_id,
    threadgroup int* sg_i32
) {
    int m = simd_max(val);
    if (simd_lane == 0u) {
        sg_i32[simd_id] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        int v = (simd_lane < 8u) ? sg_i32[simd_lane] : -1;
        int res = simd_max(v);
        if (simd_lane == 0u) {
            sg_i32[8] = res;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int result = sg_i32[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Stage 1: partition vocab into contiguous 1024-token blocks and compute
// (block_max[b], block_argmax[b]) with smallest-index tie-breaking.
// Dispatch: (ceil(vocab_size / 1024), 1, 1) threadgroups of (256, 1, 1) threads.
kernel void sample_stage1_max(
    device const float* logits [[buffer(0)]],
    device float* block_max [[buffer(1)]],
    device uint* block_argmax [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint block_start = tg_id * SAMPLE_BLOCK_ELEMS;
    uint block_end = min(block_start + SAMPLE_BLOCK_ELEMS, vocab_size);

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint i = block_start + tid; i < block_end; i += SAMPLE_BLOCK_THREADS) {
        float v = logits[i];
        if (argmax_better(v, i, best_val, best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }

    argmax_reduce_simd(best_val, best_idx);

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    if (simd_lane == 0u) {
        sg_val[simd_id] = best_val;
        sg_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? sg_val[simd_lane] : -INFINITY;
        uint idx = (simd_lane < 8u) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        argmax_reduce_simd(v, idx);
        if (simd_lane == 0u) {
            block_max[tg_id] = v;
            block_argmax[tg_id] = idx;
        }
    }
}

struct Stage2MaxParams {
    uint num_blocks;
    float temperature;
};

// Stage 2: reduce block_max / block_argmax across all blocks into (global_max, global_argmax).
// When temperature <= 0.0f, writes global_argmax directly to out_token[0].
// Dispatch: (1, 1, 1) threadgroup of (256, 1, 1) threads.
kernel void sample_stage2_global_max(
    device const float* block_max [[buffer(0)]],
    device const uint* block_argmax [[buffer(1)]],
    device float* global_max_out [[buffer(2)]],
    device uint* global_argmax_out [[buffer(3)]],
    device uint* out_token [[buffer(4)]],
    constant Stage2MaxParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint b = tid; b < p.num_blocks; b += SAMPLE_BLOCK_THREADS) {
        float v = block_max[b];
        uint idx = block_argmax[b];
        if (argmax_better(v, idx, best_val, best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }

    argmax_reduce_simd(best_val, best_idx);

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    if (simd_lane == 0u) {
        sg_val[simd_id] = best_val;
        sg_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? sg_val[simd_lane] : -INFINITY;
        uint idx = (simd_lane < 8u) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        argmax_reduce_simd(v, idx);
        if (simd_lane == 0u) {
            uint final_idx = (idx == 0xFFFFFFFFu) ? 0u : idx;
            global_max_out[0] = v;
            global_argmax_out[0] = final_idx;
            if (!(p.temperature > 0.0f)) {
                out_token[0] = final_idx;
            }
        }
    }
}

struct Stage3SumParams {
    uint vocab_size;
    float temperature;
    float min_p;
};

// Stage 3: for temperature > 0, compute per-block sum of min_p-surviving weights
// w = exp((logit - global_max) / temperature), zeroing w < min_p.
// Dispatch: (ceil(vocab_size / 1024), 1, 1) threadgroups of (256, 1, 1) threads.
kernel void sample_stage3_min_p_block_sums(
    device const float* logits [[buffer(0)]],
    device const float* global_max_buf [[buffer(1)]],
    device float* block_sum [[buffer(2)]],
    constant Stage3SumParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    float global_max = global_max_buf[0];
    float eff_min_p = max(p.min_p, 0.0f);
    // Logit-space min_p cutoff (FlashSampling insight): skip >99.99% of precise::exp calls!
    bool use_cutoff = (eff_min_p > 0.0f && eff_min_p <= 1.0f);
    float cutoff_margin = max(1e-4f, 1e-4f * max(fabs(global_max), p.temperature));
    float logit_cutoff = use_cutoff
        ? (global_max + p.temperature * precise::log(eff_min_p) - cutoff_margin)
        : -FLT_MAX;
    uint block_start = tg_id * SAMPLE_BLOCK_ELEMS;
    uint block_end = min(block_start + SAMPLE_BLOCK_ELEMS, p.vocab_size);

    float local_sum = 0.0f;
    for (uint i = block_start + tid; i < block_end; i += SAMPLE_BLOCK_THREADS) {
        float l = logits[i];
        if (use_cutoff && l < logit_cutoff) {
            continue;
        }
        local_sum += min_p_weight(l, global_max, p.temperature, eff_min_p);
    }

    local_sum = simd_sum(local_sum);

    threadgroup float sg_sums[8];
    if (simd_lane == 0u) {
        sg_sums[simd_id] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (simd_lane < 8u) ? sg_sums[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0u) {
            block_sum[tg_id] = total;
        }
    }
}

struct Stage4DrawParams {
    uint vocab_size;
    uint num_blocks;
    float temperature;
    float min_p;
    uint seed_lo;
    uint seed_hi;
    uint step_lo;
    uint step_hi;
};

// Stage 4: compute total_sum, draw Philox uniform u, target = u * total_sum,
// locate the unique winning block win_b, then scan win_b's <= 1024 tokens in
// canonical ascending order to write the exact drawn token index to out_token[0].
// Dispatch: (1, 1, 1) threadgroup of (256, 1, 1) threads.
kernel void sample_stage4_min_p_draw(
    device const float* logits [[buffer(0)]],
    device const float* global_max_buf [[buffer(1)]],
    device const uint* global_argmax_buf [[buffer(2)]],
    device const float* block_sum [[buffer(3)]],
    device uint* out_token [[buffer(4)]],
    constant Stage4DrawParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_f32[9];
    threadgroup uint sg_u32[9];
    threadgroup int sg_i32[9];
    threadgroup float shared_f[3]; // [0]: target, [1]: win_prefix, [2]: last_nz_prefix
    threadgroup uint shared_u[2];  // [0]: win_block, [1]: last_nz_block

    // Phase A: sum block_sum across all blocks using 256-wide tiles.
    float total_sum = 0.0f;
    for (uint tile_base = 0u; tile_base < p.num_blocks; tile_base += SAMPLE_BLOCK_THREADS) {
        uint b = tile_base + tid;
        float bs = (b < p.num_blocks) ? block_sum[b] : 0.0f;
        float tile_excl;
        float tile_total;
        tg_prefix_sum_256(bs, simd_lane, simd_id, sg_f32, tile_excl, tile_total);
        total_sum += tile_total;
    }

    if (!(total_sum > 0.0f)) {
        if (tid == 0u) {
            out_token[0] = global_argmax_buf[0];
        }
        return;
    }

    if (tid == 0u) {
        float u = philox_uniform_f32(p.seed_lo, p.seed_hi, p.step_lo, p.step_hi);
        shared_f[0] = u * total_sum;
        shared_f[1] = 0.0f;
        shared_f[2] = 0.0f;
        shared_u[0] = 0xFFFFFFFFu;
        shared_u[1] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float target = shared_f[0];

    // Phase B: find the first block whose cumulative sum crosses target.
    float running_prefix = 0.0f;
    for (uint tile_base = 0u; tile_base < p.num_blocks; tile_base += SAMPLE_BLOCK_THREADS) {
        uint b = tile_base + tid;
        float bs = (b < p.num_blocks) ? block_sum[b] : 0.0f;
        float tile_excl;
        float tile_total;
        tg_prefix_sum_256(bs, simd_lane, simd_id, sg_f32, tile_excl, tile_total);

        float excl = running_prefix + tile_excl;
        float incl = excl + bs;

        uint hit_tid = (b < p.num_blocks && bs > 0.0f && incl >= target) ? tid : 0xFFFFFFFFu;
        uint min_hit = tg_min_u32(hit_tid, simd_lane, simd_id, sg_u32);
        if (min_hit != 0xFFFFFFFFu) {
            if (tid == min_hit) {
                shared_u[0] = b;
                shared_f[1] = excl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }

        int nz_tid = (b < p.num_blocks && bs > 0.0f) ? int(tid) : -1;
        int max_nz = tg_max_i32(nz_tid, simd_lane, simd_id, sg_i32);
        if (max_nz >= 0 && int(tid) == max_nz) {
            shared_u[1] = b;
            shared_f[2] = excl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        running_prefix += tile_total;
    }

    uint win_b = shared_u[0];
    float win_prefix = shared_f[1];
    if (win_b == 0xFFFFFFFFu) {
        win_b = shared_u[1];
        win_prefix = shared_f[2];
    }
    if (win_b == 0xFFFFFFFFu) {
        if (tid == 0u) {
            out_token[0] = global_argmax_buf[0];
        }
        return;
    }

    // Phase C: scan win_b's <= 1024 tokens in canonical ascending order.
    float remaining = max(target - win_prefix, 0.0f);
    float global_max = global_max_buf[0];
    float eff_min_p = max(p.min_p, 0.0f);
    uint block_start = win_b * SAMPLE_BLOCK_ELEMS;
    uint block_end = min(block_start + SAMPLE_BLOCK_ELEMS, p.vocab_size);

    float running_tok = 0.0f;
    uint last_nz_tok = 0xFFFFFFFFu;
    for (uint offset = 0u; offset < SAMPLE_BLOCK_ELEMS; offset += SAMPLE_BLOCK_THREADS) {
        if (block_start + offset >= block_end) {
            break;
        }
        uint tok = block_start + offset + tid;
        float w = (tok < block_end)
            ? min_p_weight(logits[tok], global_max, p.temperature, eff_min_p)
            : 0.0f;

        float tile_excl;
        float tile_total;
        tg_prefix_sum_256(w, simd_lane, simd_id, sg_f32, tile_excl, tile_total);

        float incl = running_tok + tile_excl + w;
        uint hit_tid = (tok < block_end && w > 0.0f && incl >= remaining) ? tid : 0xFFFFFFFFu;
        uint min_hit = tg_min_u32(hit_tid, simd_lane, simd_id, sg_u32);
        if (min_hit != 0xFFFFFFFFu) {
            if (tid == 0u) {
                out_token[0] = block_start + offset + min_hit;
            }
            return;
        }

        int nz_tid = (tok < block_end && w > 0.0f) ? int(tid) : -1;
        int max_nz = tg_max_i32(nz_tid, simd_lane, simd_id, sg_i32);
        if (max_nz >= 0) {
            last_nz_tok = block_start + offset + uint(max_nz);
        }

        running_tok += tile_total;
    }

    if (tid == 0u) {
        out_token[0] = (last_nz_tok != 0xFFFFFFFFu) ? last_nz_tok : global_argmax_buf[0];
    }
}
