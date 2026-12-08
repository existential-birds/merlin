//! Narrow ~10-op `KernelBackend` contract, pure-Rust `f64`/`f32` `CpuRefBackend`,
//! and hybrid KV + Gated DeltaNet cache state with exact rollback.
//!
//! `KernelBackend` is a **compile-time generic and mathematical verification
//! contract, never a dynamic dispatch wall**. Production Metal execution in
//! `merlin-model` encodes full decode steps into a single `MTLCommandBuffer`
//! and proves numerical refinement against `cpu_ref` / `CpuRefBackend`.

pub mod cache;
pub mod cpu_ref;
pub mod inkling2;
pub mod quant;

use half::bf16;
use thiserror::Error;

pub use cache::{GdnLayerState, HybridCache, HybridCacheSnapshot, KvLayerState};
pub use cpu_ref::{
    SamplingParams, causal_conv1d_silu, deinterleave_q_gate, embed_gather_bf16,
    gated_delta_chunked, gated_delta_recurrence, gqa_sdpa, l2_qk_norm, linear_bf16,
    log_softmax_and_lse, partial_rope_inplace, philox_uniform_f32, philox4x32_10, residual_add,
    rmsnorm, rmsnorm_gated, sample_token, sigmoid_mul, silu_f64, softplus_f64, split_conv_qkv,
    swiglu,
};
pub use inkling2::{
    Inkling2Cache, Inkling2CacheSnapshot, Inkling2VisitCache, attention_residual, bank_mix,
    dynamic_short_conv1d, final_logit_softcap_inplace, inkling2_sdpa, l2_clip_heads,
    message_controller, moe_route_sigmoid_topk, rmsnorm_no_weight, short_conv1d, sigmoid_f64,
    softcapped_swiglu,
};
pub use quant::{
    QuantMode, QuantSpec, ScaleDtype, decode_e8m0, decode_fp4_e2m1, decode_fp8_e4m3fn,
    decode_scale_scalar, dequantize_row_into, embed_gather_quantized_f32,
    embed_gather_quantized_into, linear_quantized_f64, linear_quantized_f64_into,
};

#[derive(Debug, Error)]
pub enum OpsError {
    #[error("shape mismatch: {0}")]
    Shape(String),
    #[error("index out of bounds: {0}")]
    OutOfBounds(String),
    #[error("backend error: {0}")]
    Backend(String),
}

/// Narrow ~10-op mathematical contract implemented by `CpuRefBackend` (0% GPU)
/// and mirrored by Metal kernels.
pub trait KernelBackend {
    type Error: std::error::Error + Send + Sync + 'static;

    /// Gather `token_ids.len()` rows from `[vocab_size, hidden_size]` BF16 embeddings into `f32`.
    fn embed_gather(
        &self,
        table: &[bf16],
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &[u32],
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// RMSNorm over `[rows, cols]`. When `add_one` is true, scale is `(1.0 + w[c])` (Qwen3.5).
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// BF16 linear projection `out[rows, out_dim] = x[rows, in_dim] @ w[out_dim, in_dim]^T`.
    fn linear_bf16(
        &self,
        x: &[f32],
        w: &[bf16],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// Causal depthwise 1D convolution + SiLU, updating rolling `conv_state [kernel-1, conv_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn causal_conv1d_silu(
        &self,
        x: &[f32],
        conv_state: &mut [f32],
        weight: &[f32],
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// L2 normalize `q` (with `dk^-0.5` factor) and `k` in-place.
    fn l2_qk_norm(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        rows_hk: usize,
        dk: usize,
        eps: f32,
    ) -> Result<(), Self::Error>;

    /// Gated DeltaNet recurrence over `seq_len` steps, updating `state [hv, dv, dk]` in-place.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_recurrence(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        state: &mut [f32],
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// Standard (non-offset) RMSNorm multiplied by `silu(z)` over `[rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_gated(
        &self,
        x: &[f32],
        z: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// Partial half-split RoPE in-place over `[seq_len, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn partial_rope_inplace(
        &self,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
    ) -> Result<(), Self::Error>;

    /// Grouped-query causal scaled dot-product attention with head-major KV cache
    /// `[num_kv_heads, kv_stride, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn gqa_sdpa(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error>;

    /// SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), Self::Error>;

    /// Sigmoid output gate: `out[i] = x[i] * sigmoid(gate[i])`.
    fn sigmoid_mul(&self, x: &[f32], gate: &[f32], out: &mut [f32]) -> Result<(), Self::Error>;

    /// Residual addition in-place: `dst[i] += src[i]`.
    fn residual_add(&self, dst: &mut [f32], src: &[f32]) -> Result<(), Self::Error>;

    /// Counter-based Philox-4x32-10 stochastic / greedy token sampler.
    fn philox_sample(
        &self,
        logits: &[f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<u32, Self::Error>;
}

/// Pure-Rust `f64`-accumulated reference backend (0% GPU).
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuRefBackend;

impl KernelBackend for CpuRefBackend {
    type Error = OpsError;

    fn embed_gather(
        &self,
        table: &[bf16],
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &[u32],
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        embed_gather_bf16(table, vocab_size, hidden_size, token_ids, out)
    }

    fn rmsnorm(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        rmsnorm(x, w, rows, cols, eps, add_one, out)
    }

    fn linear_bf16(
        &self,
        x: &[f32],
        w: &[bf16],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        linear_bf16(x, w, rows, out_dim, in_dim, out)
    }

    fn causal_conv1d_silu(
        &self,
        x: &[f32],
        conv_state: &mut [f32],
        weight: &[f32],
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        causal_conv1d_silu(x, conv_state, weight, seq_len, conv_dim, kernel_size, out)
    }

    fn l2_qk_norm(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        rows_hk: usize,
        dk: usize,
        eps: f32,
    ) -> Result<(), Self::Error> {
        l2_qk_norm(q, k, rows_hk, dk, eps)
    }

    fn gated_delta_recurrence(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        state: &mut [f32],
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        gated_delta_recurrence(
            q, k, v, a, b, a_log, dt_bias, state, seq_len, hk, hv, dk, dv, out,
        )
    }

    fn rmsnorm_gated(
        &self,
        x: &[f32],
        z: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        rmsnorm_gated(x, z, w, rows, cols, eps, out)
    }

    fn partial_rope_inplace(
        &self,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
    ) -> Result<(), Self::Error> {
        partial_rope_inplace(
            x, seq_len, num_heads, head_dim, rotary_dim, start_pos, rope_theta,
        )
    }

    fn gqa_sdpa(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        gqa_sdpa(
            q,
            k_cache,
            v_cache,
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
            out,
        )
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), Self::Error> {
        swiglu(gate, up, out)
    }

    fn sigmoid_mul(&self, x: &[f32], gate: &[f32], out: &mut [f32]) -> Result<(), Self::Error> {
        sigmoid_mul(x, gate, out)
    }

    fn residual_add(&self, dst: &mut [f32], src: &[f32]) -> Result<(), Self::Error> {
        residual_add(dst, src)
    }

    fn philox_sample(
        &self,
        logits: &[f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<u32, Self::Error> {
        sample_token(logits, recent_tokens, params)
    }
}
