#include <metal_stdlib>
using namespace metal;

// Vectorized 16-byte device-to-device copy for Apple Silicon bandwidth probing.
kernel void copy_bandwidth_f4(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& count_f4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count_f4) {
        dst[gid] = src[gid];
    }
}

struct RmsNormParams {
    uint cols;
    float eps;
    uint add_one; // 1 for Qwen3.5 zero-centered RMSNorm: scale = (1 + w)
};

// One threadgroup (256 threads = 8 simdgroups) per row.
// Pads threadgroup partial sums to avoid bank conflicts on Apple Silicon.
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    device const float* x_row = x + size_t(row) * size_t(p.cols);
    device float* out_row = out + size_t(row) * size_t(p.cols);

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float v = x_row[c];
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float partial[32];
    if (simd_lane == 0) {
        partial[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    uint num_simd = (tg_size + 31u) / 32u;
    if (simd_id == 0) {
        float val = (simd_lane < num_simd) ? partial[simd_lane] : 0.0f;
        total = simd_sum(val);
        if (simd_lane == 0) {
            partial[0] = rsqrt(total / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];
    float offset = (p.add_one != 0u) ? 1.0f : 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        out_row[c] = x_row[c] * inv_rms * (w[c] + offset);
    }
}

struct GemvParams {
    uint rows;
    uint cols;
    uint aligned_vec4; // 1 iff w_offset % 8 == 0 && x_offset % 16 == 0 && cols % 4 == 0
};

// Simdgroup-cooperative BF16 matrix-vector multiply: y[row] = dot(W[row, :], x[:]).
// Dispatch: 4 simdgroups (128 threads) per threadgroup, 1 row per simdgroup.
kernel void gemv_bf16(
    device const bfloat* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) {
        return;
    }

    device const bfloat* w_row = w + size_t(row) * size_t(p.cols);
    float acc = 0.0f;

    if (p.aligned_vec4 != 0u) {
        uint vec4_cols = p.cols / 4u;
        device const bfloat4* w_vec = reinterpret_cast<device const bfloat4*>(w_row);
        device const float4* x_vec = reinterpret_cast<device const float4*>(x);
        for (uint i = simd_lane; i < vec4_cols; i += 32u) {
            float4 wf = float4(w_vec[i]);
            float4 xf = x_vec[i];
            acc += dot(wf, xf);
        }
    } else {
        for (uint c = simd_lane; c < p.cols; c += 32u) {
            acc += float(w_row[c]) * x[c];
        }
    }

    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y[row] = acc;
    }
}
