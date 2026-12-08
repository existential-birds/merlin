//! Native Apple Silicon Metal pipelines for `Inkling-2-Mini` looped MoE (`c1` single-stream):
//! - LoopCore: `AttentionResidual` (+ fused `RMSNorm`/`RMSNorm0`), bank build & mix,
//!   `MessageController` (single & triple), multi-stream BF16 `RMSNorm`
//! - Multi-input fused Q/R/Gate/Sink + K[+ksconv] + V[+vsconv] decode GEMV
//! - Static & dynamic `ShortConvolution` (`K=4`), fused Head Prep + ring/linear KV append
//! - Inkling-2 GQA SDPA with banded relative bias, query-dependent zero-V attention sink,
//!   sliding-window ring buffer, and fused sigmoid output gate (1-pass + 2-pass FlashDecoding)
//! - `RoutedMoeBlock`: sigmoid router + deterministic bias-assisted top-K, fused row-interleaved
//!   expert `gate+up+SoftcappedSwiGLU`, and fused weighted `down+combine` across NVFP4
//!   (with per-expert `weight_scale_2`), MXFP8, Affine4, and BF16
//! - Final logit softcap (`tanh(z / cap) * cap`)

use half::bf16;
use merlin_ops::{QuantMode, QuantSpec, ScaleDtype};

use crate::{ComputeEncoder, ComputePipeline, MetalBuffer, MetalContext, MetalError};

/// Maximum splits supported by the 2-pass FlashDecoding Inkling-2 SDPA kernel.
pub const INKLING2_SDPA_MAX_SPLITS: usize = 32;

/// Minimum active KV length to prefer 2-pass FlashDecoding split-KV on decode (`seq_len == 1`).
pub const INKLING2_SDPA_SPLIT_THRESHOLD: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2AttnResParams {
    num_blocks: u32,
    num_queries: u32,
    seq_len: u32,
    hidden_size: u32,
    block_stride: u32,
    eps: f32,
    normalize_values: u32,
    norm_mode: u32,
    shared_norm_w: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2BankBuildParams {
    n_core: u32,
    seq_len: u32,
    hidden_size: u32,
    core_stride: u32,
    eps: f32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2BankMixParams {
    n_core: u32,
    num_messages: u32,
    seq_len: u32,
    hidden_size: u32,
    bank_stride: u32,
    eps: f32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2BankMixAttnResParams {
    n_bank: u32,
    num_messages: u32,
    num_blocks: u32,
    num_queries: u32,
    seq_len: u32,
    hidden_size: u32,
    stride_elems: u32,
    eps: f32,
    normalize_values: u32,
    norm_mode: u32,
    shared_norm_w: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2OProjSconvParams {
    rows: u32,
    cols: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    has_residual: u32,
    copy_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2CtlParams {
    num_ctls: u32,
    seq_len: u32,
    gate_rank: u32,
    hidden_size: u32,
    part_is_broadcast: u32,
    msg_offset_stream: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2RmsNormMultiParams {
    num_streams: u32,
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
    shared_w: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2Multi3QmvParams {
    r0: u32,
    r1: u32,
    r2: u32,
    cols: u32,
    tg0: u32,
    tg1: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2ShortConvParams {
    seq_len: u32,
    channels: u32,
    num_heads: u32,
    head_dim: u32,
    is_dynamic: u32,
    has_residual: u32,
    copy_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2AttnPrepParams {
    seq_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    d_rel: u32,
    kv_stride: u32,
    ring_mask: u32,
    is_dynamic: u32,
    run_kv_sconv: u32,
    k_in_off_elems: u32,
    v_in_off_elems: u32,
    r_in_off_elems: u32,
    kd_in_off_elems: u32,
    vd_in_off_elems: u32,
    qk_clip: f32,
    rel_clip: f32,
    eps: f32,
    log_alpha: f32,
    log_n_floor: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2SdpaParams {
    seq_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    sliding_window: u32,
    kv_stride: u32,
    ring_mask: u32,
    scale: f32,
    num_splits: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2MoeRouterParams {
    seq_len: u32,
    num_experts: u32,
    hidden_size: u32,
    top_k: u32,
    route_scale: f32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2MoeGateUpParams {
    seq_len: u32,
    top_k: u32,
    inter_dim: u32,
    in_dim: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    has_ws2: u32,
    w_exp_stride_u32: u32,
    s_exp_stride_u32: u32,
    b_exp_stride_u32: u32,
    gate_cap: f32,
    up_cap: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2MoeDownParams {
    seq_len: u32,
    top_k: u32,
    hidden_size: u32,
    inter_dim: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    has_ws2: u32,
    w_exp_stride_u32: u32,
    s_exp_stride_u32: u32,
    b_exp_stride_u32: u32,
    fuse_sconv: u32,
    copy_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Inkling2SoftcapParams {
    count: u32,
    softcap: f32,
}

#[inline]
fn scale_dtype_code(dtype: ScaleDtype) -> u32 {
    match dtype {
        ScaleDtype::Bf16 => 0,
        ScaleDtype::F16 => 1,
        ScaleDtype::F32 => 2,
        ScaleDtype::U8 => 3,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn quant_align_flags(
    spec: QuantSpec,
    w_off: usize,
    w_exp_stride: usize,
    s_off: usize,
    s_exp_stride: usize,
    b_off: usize,
    b_exp_stride: usize,
    x_off: usize,
    x_row_stride_bytes: usize,
) -> u32 {
    let x_vec4 = u32::from(x_off.is_multiple_of(16) && x_row_stride_bytes.is_multiple_of(16));
    let w_align = match (spec.mode, spec.bits) {
        (QuantMode::Mxfp8, 8) => 16,
        _ => 8,
    };
    let w_fast = u32::from(w_off.is_multiple_of(w_align) && w_exp_stride.is_multiple_of(w_align));
    let sb = if spec.has_biases() {
        let sa = spec.scale_dtype.byte_size();
        u32::from(
            s_off.is_multiple_of(sa)
                && s_exp_stride.is_multiple_of(sa)
                && b_off.is_multiple_of(sa)
                && b_exp_stride.is_multiple_of(sa),
        )
    } else {
        1u32
    };
    x_vec4 | (w_fast << 1) | (sb << 2)
}

/// Transpose `rel_proj` from `[d_rel, rel_extent]` (BF16 raw bytes) to `[rel_extent, d_rel]`
/// so each relative distance `dist` is loaded contiguously in SDPA.
pub fn transpose_rel_proj_bf16(
    raw: &[u8],
    d_rel: usize,
    rel_extent: usize,
) -> Result<Vec<u8>, MetalError> {
    let expected = d_rel * rel_extent * 2;
    if raw.len() != expected {
        return Err(MetalError::Shape(format!(
            "rel_proj byte length {} != expected {expected} ([{d_rel}, {rel_extent}] BF16)",
            raw.len()
        )));
    }
    let mut out = vec![0u8; expected];
    for r in 0..d_rel {
        for d in 0..rel_extent {
            let src = (r * rel_extent + d) * 2;
            let dst = (d * d_rel + r) * 2;
            out[dst] = raw[src];
            out[dst + 1] = raw[src + 1];
        }
    }
    Ok(out)
}

/// Row-interleave per-expert quantized `gate` and `up` tensors (`[E, inter_dim, in_dim]`)
/// into `[E, 2 * inter_dim, in_dim]` (`even = gate`, `odd = up`) for
/// `inkling2_moe_qmv_softcapped_swiglu_*`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn interleave_expert_gate_up_quant(
    spec: QuantSpec,
    num_experts: usize,
    inter_dim: usize,
    in_dim: usize,
    gate_w: &[u8],
    gate_s: &[u8],
    gate_b: Option<&[u8]>,
    up_w: &[u8],
    up_s: &[u8],
    up_b: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<u8>, Option<Vec<u8>>), MetalError> {
    spec.validate_for_cols(in_dim)
        .map_err(|e| MetalError::Shape(e.to_string()))?;
    let w_row = spec.weight_row_bytes(in_dim);
    let s_row = spec.scales_row_bytes(in_dim);
    let b_row = spec.biases_row_bytes(in_dim);
    let exp_w = inter_dim * w_row;
    let exp_s = inter_dim * s_row;
    let exp_b = inter_dim * b_row;
    if gate_w.len() != num_experts * exp_w
        || up_w.len() != num_experts * exp_w
        || gate_s.len() != num_experts * exp_s
        || up_s.len() != num_experts * exp_s
    {
        return Err(MetalError::Shape(
            "interleave_expert_gate_up_quant weight/scale byte length mismatch".into(),
        ));
    }

    let mut out_w = vec![0u8; num_experts * 2 * exp_w];
    let mut out_s = vec![0u8; num_experts * 2 * exp_s];
    let mut out_b = if spec.has_biases() {
        let gb = gate_b.ok_or_else(|| MetalError::Shape("missing gate biases".into()))?;
        let ub = up_b.ok_or_else(|| MetalError::Shape("missing up biases".into()))?;
        if gb.len() != num_experts * exp_b || ub.len() != num_experts * exp_b {
            return Err(MetalError::Shape(
                "interleave_expert_gate_up_quant biases byte length mismatch".into(),
            ));
        }
        Some(vec![0u8; num_experts * 2 * exp_b])
    } else {
        None
    };

    for e in 0..num_experts {
        let gw_e = &gate_w[e * exp_w..(e + 1) * exp_w];
        let uw_e = &up_w[e * exp_w..(e + 1) * exp_w];
        let gs_e = &gate_s[e * exp_s..(e + 1) * exp_s];
        let us_e = &up_s[e * exp_s..(e + 1) * exp_s];
        let ow_e = &mut out_w[e * 2 * exp_w..(e + 1) * 2 * exp_w];
        let os_e = &mut out_s[e * 2 * exp_s..(e + 1) * 2 * exp_s];
        for r in 0..inter_dim {
            ow_e[(2 * r) * w_row..(2 * r + 1) * w_row]
                .copy_from_slice(&gw_e[r * w_row..(r + 1) * w_row]);
            ow_e[(2 * r + 1) * w_row..(2 * r + 2) * w_row]
                .copy_from_slice(&uw_e[r * w_row..(r + 1) * w_row]);
            os_e[(2 * r) * s_row..(2 * r + 1) * s_row]
                .copy_from_slice(&gs_e[r * s_row..(r + 1) * s_row]);
            os_e[(2 * r + 1) * s_row..(2 * r + 2) * s_row]
                .copy_from_slice(&us_e[r * s_row..(r + 1) * s_row]);
        }
        if let Some(ob) = out_b.as_mut() {
            let gb_e = &gate_b.unwrap()[e * exp_b..(e + 1) * exp_b];
            let ub_e = &up_b.unwrap()[e * exp_b..(e + 1) * exp_b];
            let ob_e = &mut ob[e * 2 * exp_b..(e + 1) * 2 * exp_b];
            for r in 0..inter_dim {
                ob_e[(2 * r) * b_row..(2 * r + 1) * b_row]
                    .copy_from_slice(&gb_e[r * b_row..(r + 1) * b_row]);
                ob_e[(2 * r + 1) * b_row..(2 * r + 2) * b_row]
                    .copy_from_slice(&ub_e[r * b_row..(r + 1) * b_row]);
            }
        }
    }

    Ok((out_w, out_s, out_b))
}

/// Row-interleave dense BF16 per-expert `gate` and `up` tensors (`[E, inter_dim, in_dim]`)
/// into `[E, 2 * inter_dim, in_dim]` raw BF16 bytes (`even = gate`, `odd = up`).
pub fn interleave_expert_gate_up_bf16(
    num_experts: usize,
    inter_dim: usize,
    in_dim: usize,
    gate_bytes: &[u8],
    up_bytes: &[u8],
) -> Result<Vec<u8>, MetalError> {
    let row_bytes = in_dim * 2;
    let exp_bytes = inter_dim * row_bytes;
    if gate_bytes.len() != num_experts * exp_bytes || up_bytes.len() != num_experts * exp_bytes {
        return Err(MetalError::Shape(
            "interleave_expert_gate_up_bf16 byte length mismatch".into(),
        ));
    }
    let mut out = vec![0u8; num_experts * 2 * exp_bytes];
    for e in 0..num_experts {
        let g_e = &gate_bytes[e * exp_bytes..(e + 1) * exp_bytes];
        let u_e = &up_bytes[e * exp_bytes..(e + 1) * exp_bytes];
        let o_e = &mut out[e * 2 * exp_bytes..(e + 1) * 2 * exp_bytes];
        for r in 0..inter_dim {
            o_e[(2 * r) * row_bytes..(2 * r + 1) * row_bytes]
                .copy_from_slice(&g_e[r * row_bytes..(r + 1) * row_bytes]);
            o_e[(2 * r + 1) * row_bytes..(2 * r + 2) * row_bytes]
                .copy_from_slice(&u_e[r * row_bytes..(r + 1) * row_bytes]);
        }
    }
    Ok(out)
}

/// Compiled Metal compute pipelines for `Inkling-2-Mini`.
pub struct Inkling2Pipelines {
    attn_res_f32: ComputePipeline,
    bank_build_f32: ComputePipeline,
    bank_mix_f32: ComputePipeline,
    bank_mix_attn_res_f32: ComputePipeline,
    ctl_down_bf16: ComputePipeline,
    ctl_apply_bf16: ComputePipeline,
    rmsnorm_multi_bf16: ComputePipeline,
    qmv_multi3_affine4: ComputePipeline,
    gemv_multi3_bf16: ComputePipeline,
    o_proj_sconv_affine4: ComputePipeline,
    o_proj_sconv_bf16: ComputePipeline,
    sconv_f32: ComputePipeline,
    attn_prep_kv_bf16: ComputePipeline,
    attn_prep_kv_f32: ComputePipeline,
    sdpa_gated_bf16: ComputePipeline,
    sdpa_gated_f32: ComputePipeline,
    sdpa_split_bf16: ComputePipeline,
    sdpa_split_f32: ComputePipeline,
    sdpa_split_reduce_gated_f32: ComputePipeline,
    moe_router_gemv_bf16: ComputePipeline,
    moe_router_topk_fast128_f32: ComputePipeline,
    moe_router_topk_f32: ComputePipeline,
    moe_gate_up_nvfp4: ComputePipeline,
    moe_gate_up_mxfp8: ComputePipeline,
    moe_gate_up_affine4: ComputePipeline,
    moe_gate_up_bf16: ComputePipeline,
    moe_down_nvfp4: ComputePipeline,
    moe_down_mxfp8: ComputePipeline,
    moe_down_affine4: ComputePipeline,
    moe_down_bf16: ComputePipeline,
    logit_softcap_inplace_f32: ComputePipeline,
}

impl Inkling2Pipelines {
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            attn_res_f32: ctx.build_pipeline("inkling2_attn_res_f32")?,
            bank_build_f32: ctx.build_pipeline("inkling2_bank_build_f32")?,
            bank_mix_f32: ctx.build_pipeline("inkling2_bank_mix_f32")?,
            bank_mix_attn_res_f32: ctx.build_pipeline("inkling2_bank_mix_attn_res_f32")?,
            ctl_down_bf16: ctx.build_pipeline("inkling2_ctl_down_bf16")?,
            ctl_apply_bf16: ctx.build_pipeline("inkling2_ctl_apply_bf16")?,
            rmsnorm_multi_bf16: ctx.build_pipeline("inkling2_rmsnorm_multi_bf16")?,
            qmv_multi3_affine4: ctx.build_pipeline("inkling2_qmv_multi3_affine4")?,
            gemv_multi3_bf16: ctx.build_pipeline("inkling2_gemv_multi3_bf16")?,
            o_proj_sconv_affine4: ctx.build_pipeline("inkling2_o_proj_sconv_affine4")?,
            o_proj_sconv_bf16: ctx.build_pipeline("inkling2_o_proj_sconv_bf16")?,
            sconv_f32: ctx.build_pipeline("inkling2_sconv_f32")?,
            attn_prep_kv_bf16: ctx.build_pipeline("inkling2_attn_prep_kv_bf16")?,
            attn_prep_kv_f32: ctx.build_pipeline("inkling2_attn_prep_kv_f32")?,
            sdpa_gated_bf16: ctx.build_pipeline("inkling2_sdpa_gated_bf16")?,
            sdpa_gated_f32: ctx.build_pipeline("inkling2_sdpa_gated_f32")?,
            sdpa_split_bf16: ctx.build_pipeline("inkling2_sdpa_split_bf16")?,
            sdpa_split_f32: ctx.build_pipeline("inkling2_sdpa_split_f32")?,
            sdpa_split_reduce_gated_f32: ctx
                .build_pipeline("inkling2_sdpa_split_reduce_gated_f32")?,
            moe_router_gemv_bf16: ctx.build_pipeline("inkling2_moe_router_gemv_bf16")?,
            moe_router_topk_fast128_f32: ctx
                .build_pipeline("inkling2_moe_router_topk_fast128_f32")?,
            moe_router_topk_f32: ctx.build_pipeline("inkling2_moe_router_topk_f32")?,
            moe_gate_up_nvfp4: ctx.build_pipeline("inkling2_moe_qmv_softcapped_swiglu_nvfp4")?,
            moe_gate_up_mxfp8: ctx.build_pipeline("inkling2_moe_qmv_softcapped_swiglu_mxfp8")?,
            moe_gate_up_affine4: ctx
                .build_pipeline("inkling2_moe_qmv_softcapped_swiglu_affine4")?,
            moe_gate_up_bf16: ctx.build_pipeline("inkling2_moe_qmv_softcapped_swiglu_bf16")?,
            moe_down_nvfp4: ctx.build_pipeline("inkling2_moe_qmv_down_combine_nvfp4")?,
            moe_down_mxfp8: ctx.build_pipeline("inkling2_moe_qmv_down_combine_mxfp8")?,
            moe_down_affine4: ctx.build_pipeline("inkling2_moe_qmv_down_combine_affine4")?,
            moe_down_bf16: ctx.build_pipeline("inkling2_moe_qmv_down_combine_bf16")?,
            logit_softcap_inplace_f32: ctx.build_pipeline("inkling2_logit_softcap_inplace_f32")?,
        })
    }

    /// Encode `AttentionResidual` over `blocks[0..num_blocks]` + `partial`:
    /// - `norm_mode = 0`: raw output to `out`
    /// - `norm_mode = 1`: fused `RMSNorm(out, norm_w)` directly to `out`
    /// - `norm_mode = 2`: raw output to `out` AND weight-free `RMSNorm_0(out)` to `norm0_out`
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn_res(
        &self,
        enc: &ComputeEncoder,
        blocks: &MetalBuffer,
        blocks_off: usize,
        partial: &MetalBuffer,
        partial_off: usize,
        queries: &MetalBuffer,
        queries_off: usize,
        norm_w: &MetalBuffer,
        norm_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        norm0_out: &MetalBuffer,
        norm0_out_off: usize,
        num_blocks: usize,
        num_queries: usize,
        seq_len: usize,
        hidden_size: usize,
        block_stride_elems: usize,
        eps: f32,
        normalize_values: bool,
        norm_mode: u32,
        shared_norm_w: bool,
    ) {
        if num_queries == 0 || seq_len == 0 || hidden_size == 0 {
            return;
        }
        let f4_ok = blocks_off.is_multiple_of(16)
            && block_stride_elems.is_multiple_of(4)
            && partial_off.is_multiple_of(16)
            && queries_off.is_multiple_of(16)
            && out_off.is_multiple_of(16)
            && (norm_mode != 1 || norm_w_off.is_multiple_of(8))
            && (norm_mode != 2 || norm0_out_off.is_multiple_of(16));
        let params = Inkling2AttnResParams {
            num_blocks: num_blocks as u32,
            num_queries: num_queries as u32,
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            block_stride: block_stride_elems as u32,
            eps,
            normalize_values: u32::from(normalize_values),
            norm_mode,
            shared_norm_w: u32::from(shared_norm_w),
            align_flags: u32::from(f4_ok),
        };
        enc.set_pipeline(&self.attn_res_f32);
        enc.set_buffer(0, blocks, blocks_off);
        enc.set_buffer(1, partial, partial_off);
        enc.set_buffer(2, queries, queries_off);
        enc.set_buffer(3, norm_w, norm_w_off);
        enc.set_buffer(4, out, out_off);
        enc.set_buffer(5, norm0_out, norm0_out_off);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups((num_queries, seq_len, 1), (256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_bank_build(
        &self,
        enc: &ComputeEncoder,
        core_states: &MetalBuffer,
        core_off: usize,
        bank: &MetalBuffer,
        bank_off: usize,
        n_core: usize,
        seq_len: usize,
        hidden_size: usize,
        core_stride_elems: usize,
        eps: f32,
    ) {
        if n_core == 0 || seq_len == 0 || hidden_size == 0 {
            return;
        }
        let f4_ok = core_off.is_multiple_of(16)
            && bank_off.is_multiple_of(16)
            && core_stride_elems.is_multiple_of(4);
        let params = Inkling2BankBuildParams {
            n_core: n_core as u32,
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            core_stride: core_stride_elems as u32,
            eps,
            align_flags: u32::from(f4_ok),
        };
        enc.set_pipeline(&self.bank_build_f32);
        enc.set_buffer(0, core_states, core_off);
        enc.set_buffer(1, bank, bank_off);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups((n_core, seq_len, 1), (256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_bank_mix(
        &self,
        enc: &ComputeEncoder,
        bank: &MetalBuffer,
        bank_off: usize,
        msg_queries: &MetalBuffer,
        msg_queries_off: usize,
        messages: &MetalBuffer,
        messages_off: usize,
        norm0_messages: &MetalBuffer,
        norm0_messages_off: usize,
        n_core: usize,
        num_messages: usize,
        seq_len: usize,
        hidden_size: usize,
        bank_stride_elems: usize,
        eps: f32,
    ) {
        if n_core == 0 || num_messages == 0 || seq_len == 0 || hidden_size == 0 {
            return;
        }
        let f4_ok = bank_off.is_multiple_of(16)
            && bank_stride_elems.is_multiple_of(4)
            && msg_queries_off.is_multiple_of(16)
            && messages_off.is_multiple_of(16)
            && norm0_messages_off.is_multiple_of(16);
        let params = Inkling2BankMixParams {
            n_core: n_core as u32,
            num_messages: num_messages as u32,
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            bank_stride: bank_stride_elems as u32,
            eps,
            align_flags: u32::from(f4_ok),
            _pad: 0,
        };
        enc.set_pipeline(&self.bank_mix_f32);
        enc.set_buffer(0, bank, bank_off);
        enc.set_buffer(1, msg_queries, msg_queries_off);
        enc.set_buffer(2, messages, messages_off);
        enc.set_buffer(3, norm0_messages, norm0_messages_off);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((num_messages, seq_len, 1), (256, 1, 1));
    }

    /// Fused parallel `bank_mix` + `AttentionResidual` in a single dispatch
    /// (`groups = (num_messages + num_queries, seq_len, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bank_mix_attn_res(
        &self,
        enc: &ComputeEncoder,
        bank: &MetalBuffer,
        bank_off: usize,
        msg_queries: &MetalBuffer,
        msg_queries_off: usize,
        messages: &MetalBuffer,
        messages_off: usize,
        norm0_messages: &MetalBuffer,
        norm0_messages_off: usize,
        blocks: &MetalBuffer,
        blocks_off: usize,
        partial: &MetalBuffer,
        partial_off: usize,
        attn_queries: &MetalBuffer,
        attn_queries_off: usize,
        norm_w: &MetalBuffer,
        norm_w_off: usize,
        mixed_out: &MetalBuffer,
        mixed_out_off: usize,
        norm0_mixed_out: &MetalBuffer,
        norm0_mixed_out_off: usize,
        n_bank: usize,
        num_messages: usize,
        num_blocks: usize,
        num_queries: usize,
        seq_len: usize,
        hidden_size: usize,
        stride_elems: usize,
        eps: f32,
        normalize_values: bool,
        norm_mode: u32,
        shared_norm_w: bool,
    ) {
        if n_bank == 0 || (num_messages + num_queries) == 0 || seq_len == 0 || hidden_size == 0 {
            return;
        }
        let bank_f4_ok = bank_off.is_multiple_of(16)
            && stride_elems.is_multiple_of(4)
            && msg_queries_off.is_multiple_of(16)
            && messages_off.is_multiple_of(16)
            && norm0_messages_off.is_multiple_of(16);
        let attn_f4_ok = blocks_off.is_multiple_of(16)
            && stride_elems.is_multiple_of(4)
            && partial_off.is_multiple_of(16)
            && attn_queries_off.is_multiple_of(16)
            && mixed_out_off.is_multiple_of(16)
            && (norm_mode != 1 || norm_w_off.is_multiple_of(8))
            && (norm_mode != 2 || norm0_mixed_out_off.is_multiple_of(16));
        let params = Inkling2BankMixAttnResParams {
            n_bank: n_bank as u32,
            num_messages: num_messages as u32,
            num_blocks: num_blocks as u32,
            num_queries: num_queries as u32,
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            stride_elems: stride_elems as u32,
            eps,
            normalize_values: u32::from(normalize_values),
            norm_mode,
            shared_norm_w: u32::from(shared_norm_w),
            align_flags: u32::from(bank_f4_ok) | (u32::from(attn_f4_ok) << 1),
        };
        enc.set_pipeline(&self.bank_mix_attn_res_f32);
        enc.set_buffer(0, bank, bank_off);
        enc.set_buffer(1, msg_queries, msg_queries_off);
        enc.set_buffer(2, messages, messages_off);
        enc.set_buffer(3, norm0_messages, norm0_messages_off);
        enc.set_buffer(4, blocks, blocks_off);
        enc.set_buffer(5, partial, partial_off);
        enc.set_buffer(6, attn_queries, attn_queries_off);
        enc.set_buffer(7, norm_w, norm_w_off);
        enc.set_buffer(8, mixed_out, mixed_out_off);
        enc.set_buffer(9, norm0_mixed_out, norm0_mixed_out_off);
        enc.set_bytes(10, &params);
        enc.dispatch_threadgroups((num_messages + num_queries, seq_len, 1), (256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_ctl_down_bf16(
        &self,
        enc: &ComputeEncoder,
        norm_part: &MetalBuffer,
        norm_part_off: usize,
        norm_msg: &MetalBuffer,
        norm_msg_off: usize,
        down_w: &MetalBuffer,
        down_w_off: usize,
        ctl_hidden: &MetalBuffer,
        ctl_hidden_off: usize,
        num_ctls: usize,
        seq_len: usize,
        gate_rank: usize,
        hidden_size: usize,
        part_is_broadcast: bool,
        msg_offset_stream: usize,
    ) {
        if num_ctls == 0 || seq_len == 0 || gate_rank == 0 || hidden_size == 0 {
            return;
        }
        let vec8_fast = hidden_size.is_multiple_of(8)
            && norm_part_off.is_multiple_of(16)
            && norm_msg_off.is_multiple_of(16)
            && down_w_off.is_multiple_of(16);
        let params = Inkling2CtlParams {
            num_ctls: num_ctls as u32,
            seq_len: seq_len as u32,
            gate_rank: gate_rank as u32,
            hidden_size: hidden_size as u32,
            part_is_broadcast: u32::from(part_is_broadcast),
            msg_offset_stream: msg_offset_stream as u32,
            align_flags: u32::from(vec8_fast),
            _pad: 0,
        };
        enc.set_pipeline(&self.ctl_down_bf16);
        enc.set_buffer(0, norm_part, norm_part_off);
        enc.set_buffer(1, norm_msg, norm_msg_off);
        enc.set_buffer(2, down_w, down_w_off);
        enc.set_buffer(3, ctl_hidden, ctl_hidden_off);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((gate_rank, num_ctls, seq_len), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_ctl_apply_bf16(
        &self,
        enc: &ComputeEncoder,
        part: &MetalBuffer,
        part_off: usize,
        msg: &MetalBuffer,
        msg_off: usize,
        ctl_hidden: &MetalBuffer,
        ctl_hidden_off: usize,
        forget_w: &MetalBuffer,
        forget_w_off: usize,
        gain_w: &MetalBuffer,
        gain_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        num_ctls: usize,
        seq_len: usize,
        gate_rank: usize,
        hidden_size: usize,
        part_is_broadcast: bool,
        msg_offset_stream: usize,
    ) {
        if num_ctls == 0 || seq_len == 0 || gate_rank == 0 || hidden_size == 0 {
            return;
        }
        let vec8_fast = gate_rank.is_multiple_of(8)
            && forget_w_off.is_multiple_of(16)
            && gain_w_off.is_multiple_of(16);
        let params = Inkling2CtlParams {
            num_ctls: num_ctls as u32,
            seq_len: seq_len as u32,
            gate_rank: gate_rank as u32,
            hidden_size: hidden_size as u32,
            part_is_broadcast: u32::from(part_is_broadcast),
            msg_offset_stream: msg_offset_stream as u32,
            align_flags: u32::from(vec8_fast),
            _pad: 0,
        };
        enc.set_pipeline(&self.ctl_apply_bf16);
        enc.set_buffer(0, part, part_off);
        enc.set_buffer(1, msg, msg_off);
        enc.set_buffer(2, ctl_hidden, ctl_hidden_off);
        enc.set_buffer(3, forget_w, forget_w_off);
        enc.set_buffer(4, gain_w, gain_w_off);
        enc.set_buffer(5, out, out_off);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups((hidden_size.div_ceil(16), num_ctls, seq_len), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rmsnorm_multi_bf16(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        num_streams: usize,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
        shared_w: bool,
    ) {
        if num_streams == 0 || seq_len == 0 || hidden_size == 0 {
            return;
        }
        let f4_ok =
            x_off.is_multiple_of(16) && out_off.is_multiple_of(16) && w_off.is_multiple_of(8);
        let params = Inkling2RmsNormMultiParams {
            num_streams: num_streams as u32,
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            eps,
            shared_w: u32::from(shared_w),
            align_flags: u32::from(f4_ok),
        };
        enc.set_pipeline(&self.rmsnorm_multi_bf16);
        enc.set_buffer(0, x, x_off);
        enc.set_buffer(1, w, w_off);
        enc.set_buffer(2, out, out_off);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((num_streams, seq_len, 1), (256, 1, 1));
    }

    /// Single-dispatch decode GEMV across 3 stacked affine-4bit segments (`r0`, `r1`, `r2`)
    /// multiplying by `(x0, x1, x2)` respectively.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_multi3_affine4(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: &MetalBuffer,
        biases_off: usize,
        x0: &MetalBuffer,
        x0_off: usize,
        x1: &MetalBuffer,
        x1_off: usize,
        x2: &MetalBuffer,
        x2_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        r0: usize,
        r1: usize,
        r2: usize,
        cols: usize,
    ) {
        debug_assert_eq!(spec.mode, QuantMode::Affine);
        debug_assert_eq!(spec.bits, 4);
        debug_assert!(spec.validate_for_cols(cols).is_ok());
        let tg0 = r0.div_ceil(16);
        let tg1 = r1.div_ceil(16);
        let tg2 = r2.div_ceil(16);
        let total_tg = tg0 + tg1 + tg2;
        if total_tg == 0 || cols == 0 {
            return;
        }
        let x_vec4 = u32::from(
            x0_off.is_multiple_of(16) && x1_off.is_multiple_of(16) && x2_off.is_multiple_of(16),
        );
        let w_fast = u32::from(w_off.is_multiple_of(8));
        let sa = spec.scale_dtype.byte_size();
        let sb = u32::from(scales_off.is_multiple_of(sa) && biases_off.is_multiple_of(sa));
        let params = Inkling2Multi3QmvParams {
            r0: r0 as u32,
            r1: r1 as u32,
            r2: r2 as u32,
            cols: cols as u32,
            tg0: tg0 as u32,
            tg1: tg1 as u32,
            group_shift: spec.group_size.trailing_zeros(),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: x_vec4 | (w_fast << 1) | (sb << 2),
            _pad: 0,
        };
        enc.set_pipeline(&self.qmv_multi3_affine4);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, biases, biases_off);
        enc.set_buffer(3, x0, x0_off);
        enc.set_buffer(4, x1, x1_off);
        enc.set_buffer(5, x2, x2_off);
        enc.set_buffer(6, y, y_off);
        enc.set_bytes(7, &params);
        enc.dispatch_threadgroups((total_tg, 1, 1), (128, 1, 1));
    }

    /// BF16 twin of `encode_qmv_multi3_affine4`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_multi3_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_off: usize,
        x0: &MetalBuffer,
        x0_off: usize,
        x1: &MetalBuffer,
        x1_off: usize,
        x2: &MetalBuffer,
        x2_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        r0: usize,
        r1: usize,
        r2: usize,
        cols: usize,
    ) {
        let tg0 = r0.div_ceil(16);
        let tg1 = r1.div_ceil(16);
        let tg2 = r2.div_ceil(16);
        let total_tg = tg0 + tg1 + tg2;
        if total_tg == 0 || cols == 0 {
            return;
        }
        let vec8_fast = cols.is_multiple_of(8)
            && w_off.is_multiple_of(16)
            && x0_off.is_multiple_of(16)
            && x1_off.is_multiple_of(16)
            && x2_off.is_multiple_of(16);
        let params = Inkling2Multi3QmvParams {
            r0: r0 as u32,
            r1: r1 as u32,
            r2: r2 as u32,
            cols: cols as u32,
            tg0: tg0 as u32,
            tg1: tg1 as u32,
            group_shift: 0,
            scale_dtype: 0,
            align_flags: u32::from(vec8_fast),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_multi3_bf16);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, x0, x0_off);
        enc.set_buffer(2, x1, x1_off);
        enc.set_buffer(3, x2, x2_off);
        enc.set_buffer(4, y, y_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((total_tg, 1, 1), (128, 1, 1));
    }

    /// Fused decode `o_proj` (Affine4) + static `K=4` `attn_sconv` + optional block boundary push.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_o_proj_sconv_affine4(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: &MetalBuffer,
        biases_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        sconv_w: &MetalBuffer,
        sconv_w_off: usize,
        residual: &MetalBuffer,
        residual_off: usize,
        conv_state: &MetalBuffer,
        conv_state_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        copy_dst: &MetalBuffer,
        copy_dst_off: usize,
        rows: usize,
        cols: usize,
        has_residual: bool,
        copy_mode: u32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert_eq!(spec.mode, QuantMode::Affine);
        debug_assert_eq!(spec.bits, 4);
        debug_assert!(spec.validate_for_cols(cols).is_ok());
        let x_vec4 = u32::from(x_off.is_multiple_of(16));
        let w_fast = u32::from(w_off.is_multiple_of(8));
        let sa = spec.scale_dtype.byte_size();
        let sb = u32::from(scales_off.is_multiple_of(sa) && biases_off.is_multiple_of(sa));
        let params = Inkling2OProjSconvParams {
            rows: rows as u32,
            cols: cols as u32,
            group_shift: spec.group_size.trailing_zeros(),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: x_vec4 | (w_fast << 1) | (sb << 2),
            has_residual: u32::from(has_residual),
            copy_mode,
            _pad: 0,
        };
        enc.set_pipeline(&self.o_proj_sconv_affine4);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, biases, biases_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, sconv_w, sconv_w_off);
        enc.set_buffer(5, residual, residual_off);
        enc.set_buffer(6, conv_state, conv_state_off);
        enc.set_buffer(7, out, out_off);
        enc.set_buffer(8, copy_dst, copy_dst_off);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// BF16 twin of `encode_o_proj_sconv_affine4`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_o_proj_sconv_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        sconv_w: &MetalBuffer,
        sconv_w_off: usize,
        residual: &MetalBuffer,
        residual_off: usize,
        conv_state: &MetalBuffer,
        conv_state_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        copy_dst: &MetalBuffer,
        copy_dst_off: usize,
        rows: usize,
        cols: usize,
        has_residual: bool,
        copy_mode: u32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let vec8_fast =
            cols.is_multiple_of(8) && w_off.is_multiple_of(16) && x_off.is_multiple_of(16);
        let params = Inkling2OProjSconvParams {
            rows: rows as u32,
            cols: cols as u32,
            group_shift: 0,
            scale_dtype: 0,
            align_flags: u32::from(vec8_fast),
            has_residual: u32::from(has_residual),
            copy_mode,
            _pad: 0,
        };
        enc.set_pipeline(&self.o_proj_sconv_bf16);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, sconv_w, sconv_w_off);
        enc.set_buffer(3, residual, residual_off);
        enc.set_buffer(4, conv_state, conv_state_off);
        enc.set_buffer(5, out, out_off);
        enc.set_buffer(6, copy_dst, copy_dst_off);
        enc.set_bytes(7, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// Encode static or dynamic `K=4` `ShortConvolution` with optional residual add and
    /// optional fused block/core-state copy (`copy_mode = 0: none, 1: copy residual -> copy_dst,
    /// 2: copy out -> copy_dst`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sconv_f32(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        weight: &MetalBuffer,
        weight_off: usize,
        dyn_weights: &MetalBuffer,
        dyn_weights_off: usize,
        residual: &MetalBuffer,
        residual_off: usize,
        conv_state: &MetalBuffer,
        conv_state_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        copy_dst: &MetalBuffer,
        copy_dst_off: usize,
        seq_len: usize,
        channels: usize,
        num_heads: usize,
        is_dynamic: bool,
        has_residual: bool,
        copy_mode: u32,
    ) {
        if seq_len == 0 || channels == 0 {
            return;
        }
        let head_dim = if is_dynamic && num_heads > 0 {
            channels / num_heads
        } else {
            1
        };
        let params = Inkling2ShortConvParams {
            seq_len: seq_len as u32,
            channels: channels as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            is_dynamic: u32::from(is_dynamic),
            has_residual: u32::from(has_residual),
            copy_mode,
            _pad: 0,
        };
        enc.set_pipeline(&self.sconv_f32);
        enc.set_buffer(0, x, x_off);
        enc.set_buffer(1, weight, weight_off);
        enc.set_buffer(2, dyn_weights, dyn_weights_off);
        enc.set_buffer(3, residual, residual_off);
        enc.set_buffer(4, conv_state, conv_state_off);
        enc.set_buffer(5, out, out_off);
        enc.set_buffer(6, copy_dst, copy_dst_off);
        enc.set_bytes(7, &params);
        enc.dispatch_threadgroups((channels.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Encode fused Head Prep (Q/R L2-clip+scale+log_scale, K [sconv+]L2-clip+KV write,
    /// V [sconv+]RMSNorm0+KV write). Set `run_kv_sconv = true` on `seq_len == 1` decode.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn_prep_kv(
        &self,
        enc: &ComputeEncoder,
        kv_bf16: bool,
        qkv_buf: &MetalBuffer,
        qkv_off: usize,
        q_scale: &MetalBuffer,
        q_scale_off: usize,
        rel_scale: &MetalBuffer,
        rel_scale_off: usize,
        k_conv_w: &MetalBuffer,
        k_conv_w_off: usize,
        v_conv_w: &MetalBuffer,
        v_conv_w_off: usize,
        k_conv_state: &MetalBuffer,
        k_conv_state_off: usize,
        v_conv_state: &MetalBuffer,
        v_conv_state_off: usize,
        k_cache: &MetalBuffer,
        k_cache_off: usize,
        v_cache: &MetalBuffer,
        v_cache_off: usize,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        d_rel: usize,
        kv_stride: usize,
        ring_mask: usize,
        is_dynamic: bool,
        run_kv_sconv: bool,
        k_in_off_elems: usize,
        v_in_off_elems: usize,
        r_in_off_elems: usize,
        kd_in_off_elems: usize,
        vd_in_off_elems: usize,
        qk_clip: f32,
        rel_clip: f32,
        eps: f32,
        log_alpha: f32,
        log_n_floor: f32,
    ) {
        if seq_len == 0 || n_heads == 0 || n_kv == 0 {
            return;
        }
        assert!(
            !run_kv_sconv || seq_len == 1,
            "encode_attn_prep_kv: fused run_kv_sconv requires seq_len == 1 (got {seq_len})"
        );
        let params = Inkling2AttnPrepParams {
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: d_rel as u32,
            kv_stride: kv_stride as u32,
            ring_mask: ring_mask as u32,
            is_dynamic: u32::from(is_dynamic),
            run_kv_sconv: u32::from(run_kv_sconv),
            k_in_off_elems: k_in_off_elems as u32,
            v_in_off_elems: v_in_off_elems as u32,
            r_in_off_elems: r_in_off_elems as u32,
            kd_in_off_elems: kd_in_off_elems as u32,
            vd_in_off_elems: vd_in_off_elems as u32,
            qk_clip,
            rel_clip,
            eps,
            log_alpha,
            log_n_floor,
        };
        enc.set_pipeline(if kv_bf16 {
            &self.attn_prep_kv_bf16
        } else {
            &self.attn_prep_kv_f32
        });
        enc.set_buffer(0, qkv_buf, qkv_off);
        enc.set_buffer(1, q_scale, q_scale_off);
        enc.set_buffer(2, rel_scale, rel_scale_off);
        enc.set_buffer(3, k_conv_w, k_conv_w_off);
        enc.set_buffer(4, v_conv_w, v_conv_w_off);
        enc.set_buffer(5, k_conv_state, k_conv_state_off);
        enc.set_buffer(6, v_conv_state, v_conv_state_off);
        enc.set_buffer(7, k_cache, k_cache_off);
        enc.set_buffer(8, v_cache, v_cache_off);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups((n_heads + 2 * n_kv, seq_len, 1), (32, 1, 1));
    }

    /// Choose optimal FlashDecoding split count for Inkling-2 decode (`seq_len == 1`).
    #[inline]
    pub fn sdpa_split_count(valid_kv_len: usize) -> usize {
        if valid_kv_len <= INKLING2_SDPA_SPLIT_THRESHOLD {
            1
        } else {
            valid_kv_len
                .div_ceil(128)
                .clamp(2, INKLING2_SDPA_MAX_SPLITS)
        }
    }

    /// Encode 1-pass Inkling-2 GQA SDPA + banded relative bias + zero-V sink + sigmoid(gate).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_gated(
        &self,
        enc: &ComputeEncoder,
        kv_bf16: bool,
        q: &MetalBuffer,
        q_off: usize,
        r: &MetalBuffer,
        r_off: usize,
        gate: &MetalBuffer,
        gate_off: usize,
        sink: &MetalBuffer,
        sink_off: usize,
        rel_proj_t: &MetalBuffer,
        rel_proj_t_off: usize,
        k_cache: &MetalBuffer,
        k_cache_off: usize,
        v_cache: &MetalBuffer,
        v_cache_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        d_rel: usize,
        rel_extent: usize,
        sliding_window: usize,
        kv_stride: usize,
        ring_mask: usize,
    ) {
        if seq_len == 0 || n_heads == 0 {
            return;
        }
        let kv_vec4_align = if kv_bf16 { 8 } else { 16 };
        let kv_aligned =
            k_cache_off.is_multiple_of(kv_vec4_align) && v_cache_off.is_multiple_of(kv_vec4_align);
        let params = Inkling2SdpaParams {
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: d_rel as u32,
            rel_extent: rel_extent as u32,
            sliding_window: sliding_window as u32,
            kv_stride: kv_stride as u32,
            ring_mask: ring_mask as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: 1,
            align_flags: u32::from(kv_aligned),
            _pad: 0,
        };
        enc.set_pipeline(if kv_bf16 {
            &self.sdpa_gated_bf16
        } else {
            &self.sdpa_gated_f32
        });
        enc.set_buffer(0, q, q_off);
        enc.set_buffer(1, r, r_off);
        enc.set_buffer(2, gate, gate_off);
        enc.set_buffer(3, sink, sink_off);
        enc.set_buffer(4, rel_proj_t, rel_proj_t_off);
        enc.set_buffer(5, k_cache, k_cache_off);
        enc.set_buffer(6, v_cache, v_cache_off);
        enc.set_buffer(7, out, out_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups((n_heads, seq_len, 1), (256, 1, 1));
    }

    /// Encode 2-pass FlashDecoding Split-KV Inkling-2 SDPA + zero-V sink + sigmoid(gate) for
    /// `seq_len == 1` decode.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_split_gated(
        &self,
        enc: &ComputeEncoder,
        kv_bf16: bool,
        q: &MetalBuffer,
        q_off: usize,
        r: &MetalBuffer,
        r_off: usize,
        gate: &MetalBuffer,
        gate_off: usize,
        sink: &MetalBuffer,
        sink_off: usize,
        rel_proj_t: &MetalBuffer,
        rel_proj_t_off: usize,
        k_cache: &MetalBuffer,
        k_cache_off: usize,
        v_cache: &MetalBuffer,
        v_cache_off: usize,
        partial_m: &MetalBuffer,
        partial_m_off: usize,
        partial_l: &MetalBuffer,
        partial_l_off: usize,
        partial_o: &MetalBuffer,
        partial_o_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        pos: usize,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        d_rel: usize,
        rel_extent: usize,
        sliding_window: usize,
        kv_stride: usize,
        ring_mask: usize,
        num_splits: usize,
    ) {
        let splits = num_splits.clamp(1, INKLING2_SDPA_MAX_SPLITS);
        let kv_vec4_align = if kv_bf16 { 8 } else { 16 };
        let kv_aligned =
            k_cache_off.is_multiple_of(kv_vec4_align) && v_cache_off.is_multiple_of(kv_vec4_align);
        let params = Inkling2SdpaParams {
            seq_len: 1,
            start_pos: pos as u32,
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: d_rel as u32,
            rel_extent: rel_extent as u32,
            sliding_window: sliding_window as u32,
            kv_stride: kv_stride as u32,
            ring_mask: ring_mask as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: splits as u32,
            align_flags: u32::from(kv_aligned),
            _pad: 0,
        };
        enc.set_pipeline(if kv_bf16 {
            &self.sdpa_split_bf16
        } else {
            &self.sdpa_split_f32
        });
        enc.set_buffer(0, q, q_off);
        enc.set_buffer(1, r, r_off);
        enc.set_buffer(2, rel_proj_t, rel_proj_t_off);
        enc.set_buffer(3, k_cache, k_cache_off);
        enc.set_buffer(4, v_cache, v_cache_off);
        enc.set_buffer(5, partial_m, partial_m_off);
        enc.set_buffer(6, partial_l, partial_l_off);
        enc.set_buffer(7, partial_o, partial_o_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups((n_heads, splits, 1), (128, 1, 1));

        enc.set_pipeline(&self.sdpa_split_reduce_gated_f32);
        enc.set_buffer(0, partial_m, partial_m_off);
        enc.set_buffer(1, partial_l, partial_l_off);
        enc.set_buffer(2, partial_o, partial_o_off);
        enc.set_buffer(3, gate, gate_off);
        enc.set_buffer(4, sink, sink_off);
        enc.set_buffer(5, out, out_off);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups((n_heads, 1, 1), (128, 1, 1));
    }

    /// Encode MoE router (`sigmoid(x @ gate_weight^T)` + bias-assisted deterministic top-K).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_route(
        &self,
        enc: &ComputeEncoder,
        gate_weight: &MetalBuffer,
        gate_w_off: usize,
        bias: &MetalBuffer,
        bias_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        scores_scratch: &MetalBuffer,
        scores_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        topk_w: &MetalBuffer,
        topk_w_off: usize,
        seq_len: usize,
        num_experts: usize,
        hidden_size: usize,
        top_k: usize,
        route_scale: f32,
    ) {
        if seq_len == 0 || num_experts == 0 || hidden_size == 0 || top_k == 0 {
            return;
        }
        let vec8_fast = hidden_size.is_multiple_of(8)
            && gate_w_off.is_multiple_of(16)
            && x_off.is_multiple_of(16);
        let params = Inkling2MoeRouterParams {
            seq_len: seq_len as u32,
            num_experts: num_experts as u32,
            hidden_size: hidden_size as u32,
            top_k: top_k as u32,
            route_scale,
            align_flags: u32::from(vec8_fast),
        };
        enc.set_pipeline(&self.moe_router_gemv_bf16);
        enc.set_buffer(0, gate_weight, gate_w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, scores_scratch, scores_off);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((num_experts.div_ceil(2), seq_len, 1), (128, 1, 1));

        if num_experts <= 128 {
            enc.set_pipeline(&self.moe_router_topk_fast128_f32);
            enc.set_buffer(0, scores_scratch, scores_off);
            enc.set_buffer(1, bias, bias_off);
            enc.set_buffer(2, topk_idx, topk_idx_off);
            enc.set_buffer(3, topk_w, topk_w_off);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups((seq_len, 1, 1), (32, 1, 1));
        } else {
            enc.set_pipeline(&self.moe_router_topk_f32);
            enc.set_buffer(0, scores_scratch, scores_off);
            enc.set_buffer(1, bias, bias_off);
            enc.set_buffer(2, topk_idx, topk_idx_off);
            enc.set_buffer(3, topk_w, topk_w_off);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups((seq_len, 1, 1), (128, 1, 1));
        }
    }

    /// Encode fused quantized MoE `gate_up` + optional per-expert `weight_scale_2` +
    /// `SoftcappedSwiGLU` across `NVFP4`, `MXFP8`, or `Affine4`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gate_up_quant(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        ws2_gate: Option<(&MetalBuffer, usize)>,
        ws2_up: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        top_k: usize,
        inter_dim: usize,
        in_dim: usize,
        gate_cap: f32,
        up_cap: f32,
    ) {
        if seq_len == 0 || top_k == 0 || inter_dim == 0 || in_dim == 0 {
            return;
        }
        let w_exp_stride = 2 * inter_dim * spec.weight_row_bytes(in_dim);
        let s_exp_stride = 2 * inter_dim * spec.scales_row_bytes(in_dim);
        let b_exp_stride = 2 * inter_dim * spec.biases_row_bytes(in_dim);
        let (b_buf, b_off) = if spec.has_biases() {
            biases.expect("affine4 MoE gate_up requires biases")
        } else {
            (scales, 0)
        };
        assert_eq!(
            ws2_gate.is_some(),
            ws2_up.is_some(),
            "encode_moe_gate_up_quant: ws2_gate and ws2_up must both be Some or both be None"
        );
        let has_ws2 = ws2_gate.is_some();
        let (wg_buf, wg_off) = ws2_gate.unwrap_or((x, 0));
        let (wu_buf, wu_off) = ws2_up.unwrap_or((x, 0));
        let align_flags = quant_align_flags(
            spec,
            w_off,
            w_exp_stride,
            scales_off,
            s_exp_stride,
            b_off,
            b_exp_stride,
            x_off,
            in_dim * 4,
        );
        let params = Inkling2MoeGateUpParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            inter_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            group_shift: spec.group_size.trailing_zeros(),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags,
            has_ws2: u32::from(has_ws2),
            w_exp_stride_u32: w_exp_stride as u32,
            s_exp_stride_u32: s_exp_stride as u32,
            b_exp_stride_u32: b_exp_stride as u32,
            gate_cap,
            up_cap,
            _pad: 0,
        };
        let pso = match (spec.mode, spec.bits) {
            (QuantMode::Nvfp4, 4) => &self.moe_gate_up_nvfp4,
            (QuantMode::Mxfp8, 8) => &self.moe_gate_up_mxfp8,
            (QuantMode::Affine, 4) => &self.moe_gate_up_affine4,
            _ => panic!("unsupported Inkling-2 MoE quant spec {spec:?}"),
        };
        enc.set_pipeline(pso);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, wg_buf, wg_off);
        enc.set_buffer(4, wu_buf, wu_off);
        enc.set_buffer(5, x, x_off);
        enc.set_buffer(6, topk_idx, topk_idx_off);
        enc.set_buffer(7, out, out_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups((inter_dim.div_ceil(4), top_k, seq_len), (128, 1, 1));
    }

    /// Encode fused dense BF16 MoE `gate_up` + `SoftcappedSwiGLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gate_up_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        top_k: usize,
        inter_dim: usize,
        in_dim: usize,
        gate_cap: f32,
        up_cap: f32,
    ) {
        if seq_len == 0 || top_k == 0 || inter_dim == 0 || in_dim == 0 {
            return;
        }
        let vec8_fast =
            in_dim.is_multiple_of(8) && w_off.is_multiple_of(16) && x_off.is_multiple_of(16);
        let params = Inkling2MoeGateUpParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            inter_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            group_shift: 0,
            scale_dtype: 0,
            align_flags: u32::from(vec8_fast),
            has_ws2: 0,
            w_exp_stride_u32: 0,
            s_exp_stride_u32: 0,
            b_exp_stride_u32: 0,
            gate_cap,
            up_cap,
            _pad: 0,
        };
        enc.set_pipeline(&self.moe_gate_up_bf16);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, topk_idx, topk_idx_off);
        enc.set_buffer(3, out, out_off);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((inter_dim.div_ceil(4), top_k, seq_len), (128, 1, 1));
    }

    /// Encode fused quantized MoE `down_proj` + optional per-expert `weight_scale_2` +
    /// weighted `top_k` combine in a single dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down_combine_quant(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        ws2_down: Option<(&MetalBuffer, usize)>,
        expert_act: &MetalBuffer,
        expert_act_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        topk_w: &MetalBuffer,
        topk_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        top_k: usize,
        hidden_size: usize,
        inter_dim: usize,
    ) {
        if seq_len == 0 || top_k == 0 || hidden_size == 0 || inter_dim == 0 {
            return;
        }
        let w_exp_stride = hidden_size * spec.weight_row_bytes(inter_dim);
        let s_exp_stride = hidden_size * spec.scales_row_bytes(inter_dim);
        let b_exp_stride = hidden_size * spec.biases_row_bytes(inter_dim);
        let (b_buf, b_off) = if spec.has_biases() {
            biases.expect("affine4 MoE down requires biases")
        } else {
            (scales, 0)
        };
        let has_ws2 = ws2_down.is_some();
        let (wd_buf, wd_off) = ws2_down.unwrap_or((expert_act, 0));
        let align_flags = quant_align_flags(
            spec,
            w_off,
            w_exp_stride,
            scales_off,
            s_exp_stride,
            b_off,
            b_exp_stride,
            expert_act_off,
            inter_dim * 4,
        );
        let params = Inkling2MoeDownParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            hidden_size: hidden_size as u32,
            inter_dim: inter_dim as u32,
            group_shift: spec.group_size.trailing_zeros(),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags,
            has_ws2: u32::from(has_ws2),
            w_exp_stride_u32: w_exp_stride as u32,
            s_exp_stride_u32: s_exp_stride as u32,
            b_exp_stride_u32: b_exp_stride as u32,
            fuse_sconv: 0,
            copy_mode: 0,
            _pad: 0,
        };
        let pso = match (spec.mode, spec.bits) {
            (QuantMode::Nvfp4, 4) => &self.moe_down_nvfp4,
            (QuantMode::Mxfp8, 8) => &self.moe_down_mxfp8,
            (QuantMode::Affine, 4) => &self.moe_down_affine4,
            _ => panic!("unsupported Inkling-2 MoE quant spec {spec:?}"),
        };
        enc.set_pipeline(pso);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, wd_buf, wd_off);
        enc.set_buffer(4, expert_act, expert_act_off);
        enc.set_buffer(5, topk_idx, topk_idx_off);
        enc.set_buffer(6, topk_w, topk_w_off);
        enc.set_buffer(7, out, out_off);
        enc.set_buffer(8, scales, 0);
        enc.set_buffer(9, out, out_off);
        enc.set_buffer(10, out, out_off);
        enc.set_buffer(11, out, out_off);
        enc.set_bytes(12, &params);
        enc.dispatch_threadgroups((hidden_size.div_ceil(2), 1, seq_len), (256, 1, 1));
    }

    /// Encode fused decode (`seq_len == 1`) quantized MoE `down_proj` + `weight_scale_2` +
    /// weighted `top_k` combine + static `K=4` `mlp_sconv` + residual + optional copy.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down_combine_sconv_quant(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        ws2_down: Option<(&MetalBuffer, usize)>,
        expert_act: &MetalBuffer,
        expert_act_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        topk_w: &MetalBuffer,
        topk_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        sconv_w: &MetalBuffer,
        sconv_w_off: usize,
        residual: &MetalBuffer,
        residual_off: usize,
        conv_state: &MetalBuffer,
        conv_state_off: usize,
        copy_dst: &MetalBuffer,
        copy_dst_off: usize,
        top_k: usize,
        hidden_size: usize,
        inter_dim: usize,
        copy_mode: u32,
    ) {
        if top_k == 0 || hidden_size == 0 || inter_dim == 0 {
            return;
        }
        let w_exp_stride = hidden_size * spec.weight_row_bytes(inter_dim);
        let s_exp_stride = hidden_size * spec.scales_row_bytes(inter_dim);
        let b_exp_stride = hidden_size * spec.biases_row_bytes(inter_dim);
        let (b_buf, b_off) = if spec.has_biases() {
            biases.expect("affine4 MoE down requires biases")
        } else {
            (scales, 0)
        };
        let has_ws2 = ws2_down.is_some();
        let (wd_buf, wd_off) = ws2_down.unwrap_or((expert_act, 0));
        let align_flags = quant_align_flags(
            spec,
            w_off,
            w_exp_stride,
            scales_off,
            s_exp_stride,
            b_off,
            b_exp_stride,
            expert_act_off,
            inter_dim * 4,
        );
        let params = Inkling2MoeDownParams {
            seq_len: 1,
            top_k: top_k as u32,
            hidden_size: hidden_size as u32,
            inter_dim: inter_dim as u32,
            group_shift: spec.group_size.trailing_zeros(),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags,
            has_ws2: u32::from(has_ws2),
            w_exp_stride_u32: w_exp_stride as u32,
            s_exp_stride_u32: s_exp_stride as u32,
            b_exp_stride_u32: b_exp_stride as u32,
            fuse_sconv: 1,
            copy_mode,
            _pad: 0,
        };
        let pso = match (spec.mode, spec.bits) {
            (QuantMode::Nvfp4, 4) => &self.moe_down_nvfp4,
            (QuantMode::Mxfp8, 8) => &self.moe_down_mxfp8,
            (QuantMode::Affine, 4) => &self.moe_down_affine4,
            _ => panic!("unsupported Inkling-2 MoE quant spec {spec:?}"),
        };
        enc.set_pipeline(pso);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, wd_buf, wd_off);
        enc.set_buffer(4, expert_act, expert_act_off);
        enc.set_buffer(5, topk_idx, topk_idx_off);
        enc.set_buffer(6, topk_w, topk_w_off);
        enc.set_buffer(7, out, out_off);
        enc.set_buffer(8, sconv_w, sconv_w_off);
        enc.set_buffer(9, residual, residual_off);
        enc.set_buffer(10, conv_state, conv_state_off);
        enc.set_buffer(11, copy_dst, copy_dst_off);
        enc.set_bytes(12, &params);
        enc.dispatch_threadgroups((hidden_size.div_ceil(2), 1, 1), (256, 1, 1));
    }

    /// Encode fused dense BF16 MoE `down_proj` + weighted `top_k` combine.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down_combine_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_off: usize,
        expert_act: &MetalBuffer,
        expert_act_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        topk_w: &MetalBuffer,
        topk_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        top_k: usize,
        hidden_size: usize,
        inter_dim: usize,
    ) {
        if seq_len == 0 || top_k == 0 || hidden_size == 0 || inter_dim == 0 {
            return;
        }
        let vec8_fast = inter_dim.is_multiple_of(8)
            && w_off.is_multiple_of(16)
            && expert_act_off.is_multiple_of(16);
        let params = Inkling2MoeDownParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            hidden_size: hidden_size as u32,
            inter_dim: inter_dim as u32,
            group_shift: 0,
            scale_dtype: 0,
            align_flags: u32::from(vec8_fast),
            has_ws2: 0,
            w_exp_stride_u32: 0,
            s_exp_stride_u32: 0,
            b_exp_stride_u32: 0,
            fuse_sconv: 0,
            copy_mode: 0,
            _pad: 0,
        };
        enc.set_pipeline(&self.moe_down_bf16);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, expert_act, expert_act_off);
        enc.set_buffer(2, topk_idx, topk_idx_off);
        enc.set_buffer(3, topk_w, topk_w_off);
        enc.set_buffer(4, out, out_off);
        enc.set_buffer(5, w, 0);
        enc.set_buffer(6, out, out_off);
        enc.set_buffer(7, out, out_off);
        enc.set_buffer(8, out, out_off);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups((hidden_size.div_ceil(2), 1, seq_len), (128, 1, 1));
    }

    /// Encode fused decode (`seq_len == 1`) dense BF16 MoE `down_proj` + weighted `top_k` combine +
    /// static `K=4` `mlp_sconv` + residual + optional copy.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down_combine_sconv_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_off: usize,
        expert_act: &MetalBuffer,
        expert_act_off: usize,
        topk_idx: &MetalBuffer,
        topk_idx_off: usize,
        topk_w: &MetalBuffer,
        topk_w_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        sconv_w: &MetalBuffer,
        sconv_w_off: usize,
        residual: &MetalBuffer,
        residual_off: usize,
        conv_state: &MetalBuffer,
        conv_state_off: usize,
        copy_dst: &MetalBuffer,
        copy_dst_off: usize,
        top_k: usize,
        hidden_size: usize,
        inter_dim: usize,
        copy_mode: u32,
    ) {
        if top_k == 0 || hidden_size == 0 || inter_dim == 0 {
            return;
        }
        let vec8_fast = inter_dim.is_multiple_of(8)
            && w_off.is_multiple_of(16)
            && expert_act_off.is_multiple_of(16);
        let params = Inkling2MoeDownParams {
            seq_len: 1,
            top_k: top_k as u32,
            hidden_size: hidden_size as u32,
            inter_dim: inter_dim as u32,
            group_shift: 0,
            scale_dtype: 0,
            align_flags: u32::from(vec8_fast),
            has_ws2: 0,
            w_exp_stride_u32: 0,
            s_exp_stride_u32: 0,
            b_exp_stride_u32: 0,
            fuse_sconv: 1,
            copy_mode,
            _pad: 0,
        };
        enc.set_pipeline(&self.moe_down_bf16);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, expert_act, expert_act_off);
        enc.set_buffer(2, topk_idx, topk_idx_off);
        enc.set_buffer(3, topk_w, topk_w_off);
        enc.set_buffer(4, out, out_off);
        enc.set_buffer(5, sconv_w, sconv_w_off);
        enc.set_buffer(6, residual, residual_off);
        enc.set_buffer(7, conv_state, conv_state_off);
        enc.set_buffer(8, copy_dst, copy_dst_off);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups((hidden_size.div_ceil(2), 1, 1), (128, 1, 1));
    }

    /// Encode in-place final logit softcapping (`logits[i] = tanh(logits[i] / cap) * cap`).
    pub fn encode_logit_softcap_inplace(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_off: usize,
        count: usize,
        softcap: f32,
    ) {
        if count == 0 || softcap <= 0.0 {
            return;
        }
        let params = Inkling2SoftcapParams {
            count: count as u32,
            softcap,
        };
        enc.set_pipeline(&self.logit_softcap_inplace_f32);
        enc.set_buffer(0, logits, logits_off);
        enc.set_bytes(1, &params);
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1));
    }
}

/// Convert `f32` slice to raw little-endian BF16 bytes (used in tests and small buffers).
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::QuantPipelines;
    use merlin_ops::cpu_ref::{log_softmax_and_lse, rmsnorm};
    use merlin_ops::inkling2::{
        attention_residual, bank_mix, dynamic_short_conv1d, final_logit_softcap_inplace,
        inkling2_sdpa, l2_clip_heads, message_controller, moe_route_sigmoid_topk,
        rmsnorm_no_weight, short_conv1d, softcapped_swiglu,
    };
    use merlin_ops::quant::{decode_e8m0, decode_fp4_e2m1, decode_fp8_e4m3fn, dequantize_row_into};

    fn nearest_fp4_nibble(v: f32) -> u8 {
        let mut best_q = 0u8;
        let mut best_d = f32::INFINITY;
        for q in 0u8..16 {
            let d = (decode_fp4_e2m1(q) - v).abs();
            if d < best_d {
                best_d = d;
                best_q = q;
            }
        }
        best_q
    }

    fn nearest_fp8_byte(v: f32) -> u8 {
        let mut best_b = 0u8;
        let mut best_d = f32::INFINITY;
        for b in 0u8..=255 {
            let dec = decode_fp8_e4m3fn(b);
            if !dec.is_finite() {
                continue;
            }
            let d = (dec - v).abs();
            if d < best_d {
                best_d = d;
                best_b = b;
            }
        }
        best_b
    }

    fn nearest_e8m0_byte(v: f32) -> u8 {
        let target = v.max(1e-6);
        let mut best_b = 1u8;
        let mut best_d = f32::INFINITY;
        for b in 1u8..=254 {
            let dec = decode_e8m0(b);
            let d = (dec - target).abs();
            if d < best_d {
                best_d = d;
                best_b = b;
            }
        }
        best_b
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn bf16_round(vals: &[f32]) -> Vec<f32> {
        vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn pack_quant_matrix(
        rows: usize,
        cols: usize,
        spec: QuantSpec,
        seed: u64,
    ) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>, Vec<f32>) {
        let raw = det_vec(rows * cols, seed, 0.25);
        let groups = spec.groups_per_row(cols);
        let w_row = spec.weight_row_bytes(cols);
        let s_row = spec.scales_row_bytes(cols);
        let b_row = spec.biases_row_bytes(cols);
        let mut w = vec![0u8; rows * w_row];
        let mut s = vec![0u8; rows * s_row];
        let mut b = if spec.has_biases() {
            Some(vec![0u8; rows * b_row])
        } else {
            None
        };
        let mut dequant = vec![0.0f32; rows * cols];

        for r in 0..rows {
            let src_row = &raw[r * cols..(r + 1) * cols];
            match (spec.mode, spec.bits) {
                (QuantMode::Affine, 4) => {
                    let gs = spec.group_size;
                    for g in 0..groups {
                        let chunk = &src_row[g * gs..(g + 1) * gs];
                        let mn = chunk.iter().copied().fold(f32::INFINITY, f32::min);
                        let mx = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sc = ((mx - mn) / 15.0).max(1e-4);
                        let sc_bf = bf16::from_f32(sc);
                        let mn_bf = bf16::from_f32(mn);
                        let s_off = r * s_row + g * 2;
                        s[s_off..s_off + 2].copy_from_slice(&sc_bf.to_le_bytes());
                        b.as_mut().unwrap()[s_off..s_off + 2].copy_from_slice(&mn_bf.to_le_bytes());
                        let sc_v = sc_bf.to_f32();
                        let mn_v = mn_bf.to_f32();
                        for (i, &val) in chunk.iter().enumerate() {
                            let q = (((val - mn_v) / sc_v).round().clamp(0.0, 15.0)) as u8;
                            let col = g * gs + i;
                            let byte_i = r * w_row + (col >> 1);
                            if col & 1 == 0 {
                                w[byte_i] = q;
                            } else {
                                w[byte_i] |= q << 4;
                            }
                        }
                    }
                }
                (QuantMode::Nvfp4, 4) => {
                    let gs = 16;
                    for g in 0..groups {
                        let chunk = &src_row[g * gs..(g + 1) * gs];
                        let amax = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                        let sc_u8 = nearest_fp8_byte((amax / 6.0).max(1e-3));
                        s[r * s_row + g] = sc_u8;
                        let sc_v = decode_fp8_e4m3fn(sc_u8);
                        for (i, &val) in chunk.iter().enumerate() {
                            let q = nearest_fp4_nibble(val / sc_v);
                            let col = g * gs + i;
                            let byte_i = r * w_row + (col >> 1);
                            if col & 1 == 0 {
                                w[byte_i] = q;
                            } else {
                                w[byte_i] |= q << 4;
                            }
                        }
                    }
                }
                (QuantMode::Mxfp8, 8) => {
                    let gs = 32;
                    for g in 0..groups {
                        let chunk = &src_row[g * gs..(g + 1) * gs];
                        let amax = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                        let sc_u8 = nearest_e8m0_byte((amax / 448.0).max(1e-6));
                        s[r * s_row + g] = sc_u8;
                        let sc_v = decode_e8m0(sc_u8);
                        for (i, &val) in chunk.iter().enumerate() {
                            let col = g * gs + i;
                            w[r * w_row + col] = nearest_fp8_byte(val / sc_v);
                        }
                    }
                }
                _ => unreachable!(),
            }
            dequantize_row_into(
                spec,
                &w[r * w_row..(r + 1) * w_row],
                &s[r * s_row..(r + 1) * s_row],
                b.as_deref().map(|bb| &bb[r * b_row..(r + 1) * b_row]),
                cols,
                &mut dequant[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        (w, s, b, dequant)
    }

    #[test]
    fn gpu_attn_res_bank_and_controllers_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();

        // Test misaligned hidden_size = 131 as well as aligned hidden_size = 128!
        for &(hidden, seq_len, num_blocks, num_q, norm_mode, shared_nw) in &[
            (128usize, 1usize, 3usize, 1usize, 0u32, true),
            (128, 3, 2, 3, 1, false),
            (128, 2, 4, 3, 2, true),
            (131, 2, 0, 1, 1, true),
        ] {
            let eps = 1e-6f32;
            let blocks_vec: Vec<Vec<f32>> = (0..num_blocks)
                .map(|b| det_vec(seq_len * hidden, 100 + b as u64, 1.0))
                .collect();
            let block_stride = seq_len * hidden;
            let mut blocks_flat = vec![0.0f32; num_blocks.max(1) * block_stride];
            for (b, bv) in blocks_vec.iter().enumerate() {
                blocks_flat[b * block_stride..(b + 1) * block_stride].copy_from_slice(bv);
            }
            let partial = det_vec(seq_len * hidden, 200, 1.0);
            let queries = det_vec(num_q * hidden, 300, 0.5);
            let nw_count = if shared_nw { 1 } else { num_q };
            let nw_f32 = bf16_round(&det_vec(nw_count * hidden, 400, 1.0));
            let nw_bytes = f32_to_bf16_bytes(&nw_f32);

            let blocks_buf = ctx.buffer_from_slice(&blocks_flat).unwrap();
            let partial_buf = ctx.buffer_from_slice(&partial).unwrap();
            let q_buf = ctx.buffer_from_slice(&queries).unwrap();
            let nw_buf = ctx.buffer_from_bytes(&nw_bytes).unwrap();
            let out_buf = ctx.alloc_shared(num_q * seq_len * hidden * 4).unwrap();
            let n0_buf = ctx.alloc_shared(num_q * seq_len * hidden * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipe.encode_attn_res(
                &enc,
                &blocks_buf,
                0,
                &partial_buf,
                0,
                &q_buf,
                0,
                &nw_buf,
                0,
                &out_buf,
                0,
                &n0_buf,
                0,
                num_blocks,
                num_q,
                seq_len,
                hidden,
                block_stride,
                eps,
                true,
                norm_mode,
                shared_nw,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let mut state_refs: Vec<&[f32]> = blocks_vec.iter().map(|v| v.as_slice()).collect();
            state_refs.push(partial.as_slice());
            let mut cpu_raw = vec![0.0f32; seq_len * num_q * hidden];
            attention_residual(
                &state_refs,
                &queries,
                seq_len,
                num_q,
                hidden,
                true,
                &mut cpu_raw,
            )
            .unwrap();
            let gpu_out = out_buf.as_slice::<f32>();

            for q in 0..num_q {
                let mut expected_q = vec![0.0f32; seq_len * hidden];
                for t in 0..seq_len {
                    let src = &cpu_raw[(t * num_q + q) * hidden..(t * num_q + q + 1) * hidden];
                    expected_q[t * hidden..(t + 1) * hidden].copy_from_slice(src);
                }
                let got_q = &gpu_out[q * seq_len * hidden..(q + 1) * seq_len * hidden];
                if norm_mode == 1 {
                    let nw_q = if shared_nw {
                        &nw_f32[..hidden]
                    } else {
                        &nw_f32[q * hidden..(q + 1) * hidden]
                    };
                    let mut expected_norm = vec![0.0f32; seq_len * hidden];
                    rmsnorm(
                        &expected_q,
                        nw_q,
                        seq_len,
                        hidden,
                        eps,
                        false,
                        &mut expected_norm,
                    )
                    .unwrap();
                    let err = max_abs_diff(got_q, &expected_norm);
                    assert!(err < 1e-4, "attn_res norm_mode=1 err={err}");
                } else {
                    let err = max_abs_diff(got_q, &expected_q);
                    assert!(err < 1e-4, "attn_res norm_mode={norm_mode} err={err}");
                    if norm_mode == 2 {
                        let mut expected_n0 = vec![0.0f32; seq_len * hidden];
                        rmsnorm_no_weight(&expected_q, seq_len, hidden, eps, &mut expected_n0)
                            .unwrap();
                        let got_n0 = &n0_buf.as_slice::<f32>()
                            [q * seq_len * hidden..(q + 1) * seq_len * hidden];
                        let n0_err = max_abs_diff(got_n0, &expected_n0);
                        assert!(n0_err < 1e-4, "attn_res norm_mode=2 norm0 err={n0_err}");
                    }
                }
            }
        }

        // Test bank_build + bank_mix + triple controllers + rmsnorm_multi
        let n_core = 4usize;
        let seq_len = 3usize;
        let hidden = 128usize;
        let rank = 16usize;
        let eps = 1e-6f32;

        let core_states = det_vec(n_core * seq_len * hidden, 500, 1.0);
        let msg_queries = det_vec(4 * hidden, 501, 0.5);
        let parts = det_vec(3 * seq_len * hidden, 502, 1.0);
        let down_w_f32 = bf16_round(&det_vec(3 * rank * 2 * hidden, 503, 0.1));
        let forget_w_f32 = bf16_round(&det_vec(3 * hidden * rank, 504, 0.1));
        let gain_w_f32 = bf16_round(&det_vec(3 * hidden * rank, 505, 0.1));
        let ln_w_f32 = bf16_round(&det_vec(3 * hidden, 506, 1.0));
        let down_w_bf16: Vec<bf16> = down_w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let forget_w_bf16: Vec<bf16> = forget_w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let gain_w_bf16: Vec<bf16> = gain_w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let core_buf = ctx.buffer_from_slice(&core_states).unwrap();
        let bank_buf = ctx.alloc_shared(core_states.len() * 4).unwrap();
        let mq_buf = ctx.buffer_from_slice(&msg_queries).unwrap();
        let msg_buf = ctx.alloc_shared(4 * seq_len * hidden * 4).unwrap();
        let nmsg_buf = ctx.alloc_shared(4 * seq_len * hidden * 4).unwrap();
        let part_buf = ctx.buffer_from_slice(&parts).unwrap();
        let mut npart_cpu = vec![0.0f32; 3 * seq_len * hidden];
        for c in 0..3 {
            rmsnorm_no_weight(
                &parts[c * seq_len * hidden..(c + 1) * seq_len * hidden],
                seq_len,
                hidden,
                eps,
                &mut npart_cpu[c * seq_len * hidden..(c + 1) * seq_len * hidden],
            )
            .unwrap();
        }
        let npart_buf = ctx.buffer_from_slice(&npart_cpu).unwrap();
        let down_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&down_w_f32))
            .unwrap();
        let forget_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&forget_w_f32))
            .unwrap();
        let gain_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&gain_w_f32))
            .unwrap();
        let ln_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&ln_w_f32))
            .unwrap();
        let ctl_h_buf = ctx.alloc_shared(3 * seq_len * rank * 4).unwrap();
        let ctl_out_buf = ctx.alloc_shared(3 * seq_len * hidden * 4).unwrap();
        let norm_out_buf = ctx.alloc_shared(3 * seq_len * hidden * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_bank_build(
            &enc,
            &core_buf,
            0,
            &bank_buf,
            0,
            n_core,
            seq_len,
            hidden,
            seq_len * hidden,
            eps,
        );
        pipe.encode_bank_mix(
            &enc,
            &bank_buf,
            0,
            &mq_buf,
            0,
            &msg_buf,
            0,
            &nmsg_buf,
            0,
            n_core,
            4,
            seq_len,
            hidden,
            seq_len * hidden,
            eps,
        );
        pipe.encode_ctl_down_bf16(
            &enc, &npart_buf, 0, &nmsg_buf, 0, &down_buf, 0, &ctl_h_buf, 0, 3, seq_len, rank,
            hidden, false, 0,
        );
        pipe.encode_ctl_apply_bf16(
            &enc,
            &part_buf,
            0,
            &msg_buf,
            0,
            &ctl_h_buf,
            0,
            &forget_buf,
            0,
            &gain_buf,
            0,
            &ctl_out_buf,
            0,
            3,
            seq_len,
            rank,
            hidden,
            false,
            0,
        );
        pipe.encode_rmsnorm_multi_bf16(
            &enc,
            &ctl_out_buf,
            0,
            &ln_buf,
            0,
            &norm_out_buf,
            0,
            3,
            seq_len,
            hidden,
            eps,
            false,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // CPU f64 reference (bank_mix expects [seq_len, n_core, hidden])
        let mut cpu_bank_ts = vec![0.0f32; seq_len * n_core * hidden];
        for c in 0..n_core {
            let mut norm_c = vec![0.0f32; seq_len * hidden];
            rmsnorm_no_weight(
                &core_states[c * seq_len * hidden..(c + 1) * seq_len * hidden],
                seq_len,
                hidden,
                eps,
                &mut norm_c,
            )
            .unwrap();
            for t in 0..seq_len {
                cpu_bank_ts[(t * n_core + c) * hidden..(t * n_core + c + 1) * hidden]
                    .copy_from_slice(&norm_c[t * hidden..(t + 1) * hidden]);
            }
        }
        let mut cpu_msgs = vec![0.0f32; seq_len * 4 * hidden];
        bank_mix(
            &cpu_bank_ts,
            &msg_queries,
            seq_len,
            n_core,
            4,
            hidden,
            &mut cpu_msgs,
        )
        .unwrap();
        let gpu_msgs = msg_buf.as_slice::<f32>();
        let gpu_norm_out = norm_out_buf.as_slice::<f32>();

        for c in 0..3 {
            let mut msg_c = vec![0.0f32; seq_len * hidden];
            for t in 0..seq_len {
                msg_c[t * hidden..(t + 1) * hidden]
                    .copy_from_slice(&cpu_msgs[(t * 4 + c) * hidden..(t * 4 + c + 1) * hidden]);
            }
            let err_m = max_abs_diff(
                &gpu_msgs[c * seq_len * hidden..(c + 1) * seq_len * hidden],
                &msg_c,
            );
            assert!(err_m < 1e-4, "bank_mix msg[{c}] err={err_m}");

            let part_c = &parts[c * seq_len * hidden..(c + 1) * seq_len * hidden];
            let dw_c = &down_w_bf16[c * rank * 2 * hidden..(c + 1) * rank * 2 * hidden];
            let fw_c = &forget_w_bf16[c * hidden * rank..(c + 1) * hidden * rank];
            let gw_c = &gain_w_bf16[c * hidden * rank..(c + 1) * hidden * rank];
            let mut cpu_ctl = vec![0.0f32; seq_len * hidden];
            message_controller(
                part_c,
                &msg_c,
                dw_c,
                fw_c,
                gw_c,
                seq_len,
                hidden,
                rank,
                eps,
                &mut cpu_ctl,
            )
            .unwrap();
            let mut cpu_ln = vec![0.0f32; seq_len * hidden];
            rmsnorm(
                &cpu_ctl,
                &ln_w_f32[c * hidden..(c + 1) * hidden],
                seq_len,
                hidden,
                eps,
                false,
                &mut cpu_ln,
            )
            .unwrap();
            let err_ln = max_abs_diff(
                &gpu_norm_out[c * seq_len * hidden..(c + 1) * seq_len * hidden],
                &cpu_ln,
            );
            assert!(err_ln < 1e-4, "ctl+rmsnorm stream[{c}] err={err_ln}");
        }
    }

    #[test]
    fn gpu_qmv_multi3_affine4_and_bf16_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();

        // Include odd segment boundaries (r0=37, r1=19, r2=23) to verify zero cross-segment bleed!
        let (r0, r1, r2, cols) = (37usize, 19usize, 23usize, 128usize);
        let total = r0 + r1 + r2;
        let x0 = det_vec(cols, 601, 1.0);
        let x1 = det_vec(cols, 602, 1.0);
        let x2 = det_vec(cols, 603, 1.0);
        let x0_buf = ctx.buffer_from_slice(&x0).unwrap();
        let x1_buf = ctx.buffer_from_slice(&x1).unwrap();
        let x2_buf = ctx.buffer_from_slice(&x2).unwrap();

        let spec = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let (w_bytes, s_bytes, b_bytes, deq) = pack_quant_matrix(total, cols, spec, 604);
        let w_buf = ctx.buffer_from_bytes(&w_bytes).unwrap();
        let s_buf = ctx.buffer_from_bytes(&s_bytes).unwrap();
        let b_buf = ctx.buffer_from_bytes(b_bytes.as_ref().unwrap()).unwrap();
        let y_buf = ctx.alloc_shared(total * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_qmv_multi3_affine4(
            &enc, spec, &w_buf, 0, &s_buf, 0, &b_buf, 0, &x0_buf, 0, &x1_buf, 0, &x2_buf, 0,
            &y_buf, 0, r0, r1, r2, cols,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_y = vec![0.0f32; total];
        for r in 0..total {
            let x = if r < r0 {
                &x0
            } else if r < r0 + r1 {
                &x1
            } else {
                &x2
            };
            let dot: f64 = (0..cols)
                .map(|c| deq[r * cols + c] as f64 * x[c] as f64)
                .sum();
            cpu_y[r] = dot as f32;
        }
        let err_q = max_abs_diff(y_buf.as_slice::<f32>(), &cpu_y);
        assert!(err_q < 1e-4, "qmv_multi3_affine4 err={err_q}");

        // BF16 twin
        let w_bf16 = bf16_round(&det_vec(total * cols, 605, 0.25));
        let wb_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&w_bf16)).unwrap();
        let yb_buf = ctx.alloc_shared(total * 4).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_gemv_multi3_bf16(
            &enc, &wb_buf, 0, &x0_buf, 0, &x1_buf, 0, &x2_buf, 0, &yb_buf, 0, r0, r1, r2, cols,
        );
        enc.end();
        batch.commit_and_wait().unwrap();
        for r in 0..total {
            let x = if r < r0 {
                &x0
            } else if r < r0 + r1 {
                &x1
            } else {
                &x2
            };
            let dot: f64 = (0..cols)
                .map(|c| w_bf16[r * cols + c] as f64 * x[c] as f64)
                .sum();
            cpu_y[r] = dot as f32;
        }
        let err_b = max_abs_diff(yb_buf.as_slice::<f32>(), &cpu_y);
        assert!(err_b < 1e-4, "gemv_multi3_bf16 err={err_b}");
    }

    #[test]
    fn gpu_sconv_prep_and_sdpa_ring_and_split_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();

        // 1. Static + Dynamic ShortConvolution prefill vs CPU f64
        let seq_len = 6usize;
        let channels = 128usize;
        let n_kv = 2usize;
        let head_dim = 64usize;
        let x = det_vec(seq_len * channels, 701, 1.0);
        let res = det_vec(seq_len * channels, 702, 1.0);
        let static_w = bf16_round(&det_vec(channels * 4, 703, 0.2));
        let dyn_static_w = bf16_round(&det_vec(4 * channels, 704, 0.2));
        let dyn_w = det_vec(seq_len * n_kv * 4, 705, 0.2);

        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let res_buf = ctx.buffer_from_slice(&res).unwrap();
        let sw_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&static_w))
            .unwrap();
        let dsw_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&dyn_static_w))
            .unwrap();
        let dw_buf = ctx.buffer_from_slice(&dyn_w).unwrap();
        let state_s_buf = ctx.alloc_shared(3 * channels * 4).unwrap();
        let state_d_buf = ctx.alloc_shared(3 * channels * 4).unwrap();
        let out_s_buf = ctx.alloc_shared(seq_len * channels * 4).unwrap();
        let copy_s_buf = ctx.alloc_shared(seq_len * channels * 4).unwrap();
        let out_d_buf = ctx.alloc_shared(seq_len * channels * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_sconv_f32(
            &enc,
            &x_buf,
            0,
            &sw_buf,
            0,
            &dw_buf,
            0,
            &res_buf,
            0,
            &state_s_buf,
            0,
            &out_s_buf,
            0,
            &copy_s_buf,
            0,
            seq_len,
            channels,
            1,
            false,
            true,
            1,
        );
        pipe.encode_sconv_f32(
            &enc,
            &x_buf,
            0,
            &dsw_buf,
            0,
            &dw_buf,
            0,
            &res_buf,
            0,
            &state_d_buf,
            0,
            &out_d_buf,
            0,
            &copy_s_buf,
            0,
            seq_len,
            channels,
            n_kv,
            true,
            false,
            0,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_state_s = vec![0.0f32; 3 * channels];
        let mut cpu_s = vec![0.0f32; seq_len * channels];
        short_conv1d(
            &x,
            &mut cpu_state_s,
            &static_w,
            Some(&res),
            seq_len,
            channels,
            4,
            &mut cpu_s,
        )
        .unwrap();
        assert!(max_abs_diff(out_s_buf.as_slice::<f32>(), &cpu_s) < 1e-5);
        assert!(max_abs_diff(state_s_buf.as_slice::<f32>(), &cpu_state_s) < 1e-6);
        assert!(max_abs_diff(copy_s_buf.as_slice::<f32>(), &res) == 0.0);

        let mut cpu_state_d = vec![0.0f32; 3 * channels];
        let mut cpu_d = vec![0.0f32; seq_len * channels];
        dynamic_short_conv1d(
            &x,
            &dyn_w,
            &mut cpu_state_d,
            &dyn_static_w,
            seq_len,
            n_kv,
            head_dim,
            4,
            &mut cpu_d,
        )
        .unwrap();
        assert!(max_abs_diff(out_d_buf.as_slice::<f32>(), &cpu_d) < 1e-5);
        assert!(max_abs_diff(state_d_buf.as_slice::<f32>(), &cpu_state_d) < 1e-6);

        // 2. Sliding ring-buffer wraparound + Full attention SDPA (1-pass vs 2-pass Split vs CPU f64)
        for &(is_sliding, kv_len, sliding_window, ring_cap, rel_extent, num_splits) in &[
            (true, 11usize, 4usize, 8usize, 4usize, 1usize), // ring wraps past 8!
            (false, 12usize, 0usize, 16usize, 6usize, 4usize), // full causal + 2-pass FlashDecoding split!
        ] {
            let n_heads = 6usize;
            let n_kv = 2usize;
            let hd = 64usize;
            let d_rel = 16usize;
            let eps = 1e-6f32;
            let qk_clip = 4.0f32;
            let rel_clip = 2.0f32;
            let log_alpha = if is_sliding { 0.0f32 } else { 0.1f32 };
            let log_n_floor = 4.0f32;

            let q_scale = bf16_round(&det_vec(n_heads * hd, 710, 1.0));
            let rel_scale = bf16_round(&det_vec(n_heads * d_rel, 711, 1.0));
            let rel_proj = bf16_round(&det_vec(d_rel * rel_extent, 712, 0.25));
            let rel_proj_t_bytes =
                transpose_rel_proj_bf16(&f32_to_bf16_bytes(&rel_proj), d_rel, rel_extent).unwrap();
            let k_cw = bf16_round(&det_vec(n_kv * hd * 4, 713, 0.2));
            let v_cw = bf16_round(&det_vec(n_kv * hd * 4, 714, 0.2));

            let qs_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&q_scale)).unwrap();
            let rs_buf = ctx
                .buffer_from_bytes(&f32_to_bf16_bytes(&rel_scale))
                .unwrap();
            let rpt_buf = ctx.buffer_from_bytes(&rel_proj_t_bytes).unwrap();
            let kcw_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&k_cw)).unwrap();
            let vcw_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&v_cw)).unwrap();
            let kcs_buf = ctx.alloc_shared(3 * n_kv * hd * 4).unwrap();
            let vcs_buf = ctx.alloc_shared(3 * n_kv * hd * 4).unwrap();

            let kv_stride = ring_cap;
            let ring_mask = if is_sliding { ring_cap - 1 } else { 0 };
            let k_cache_buf = ctx.alloc_shared(n_kv * kv_stride * hd * 4).unwrap();
            let v_cache_buf = ctx.alloc_shared(n_kv * kv_stride * hd * 4).unwrap();

            let mut cpu_k_cache = vec![0.0f32; n_kv * 32 * hd];
            let mut cpu_v_cache = vec![0.0f32; n_kv * 32 * hd];
            let mut cpu_ks = vec![0.0f32; 3 * n_kv * hd];
            let mut cpu_vs = vec![0.0f32; 3 * n_kv * hd];

            let q_dim = n_heads * hd;
            let r_dim = n_heads * d_rel;
            let kv_dim = n_kv * hd;
            let total_qkv = q_dim + r_dim + q_dim + n_heads + kv_dim + kv_dim;
            let out_1pass_buf = ctx.alloc_shared(q_dim * 4).unwrap();
            let out_split_buf = ctx.alloc_shared(q_dim * 4).unwrap();
            let pm_buf = ctx
                .alloc_shared(n_heads * INKLING2_SDPA_MAX_SPLITS * 4)
                .unwrap();
            let pl_buf = ctx
                .alloc_shared(n_heads * INKLING2_SDPA_MAX_SPLITS * 4)
                .unwrap();
            let po_buf = ctx
                .alloc_shared(n_heads * INKLING2_SDPA_MAX_SPLITS * hd * 4)
                .unwrap();

            for pos in 0..kv_len {
                let mut qkv = det_vec(total_qkv, 800 + pos as u64, 1.5);
                let qkv_buf = ctx.buffer_from_slice(&qkv).unwrap();
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipe.encode_attn_prep_kv(
                    &enc,
                    false,
                    &qkv_buf,
                    0,
                    &qs_buf,
                    0,
                    &rs_buf,
                    0,
                    &kcw_buf,
                    0,
                    &vcw_buf,
                    0,
                    &kcs_buf,
                    0,
                    &vcs_buf,
                    0,
                    &k_cache_buf,
                    0,
                    &v_cache_buf,
                    0,
                    1,
                    pos,
                    n_heads,
                    n_kv,
                    hd,
                    d_rel,
                    kv_stride,
                    ring_mask,
                    false,
                    true,
                    q_dim + r_dim + q_dim + n_heads,
                    q_dim + r_dim + q_dim + n_heads + kv_dim,
                    q_dim,
                    0,
                    0,
                    qk_clip,
                    rel_clip,
                    eps,
                    log_alpha,
                    log_n_floor,
                );
                let gate_off = (q_dim + r_dim) * 4;
                let sink_off = (q_dim + r_dim + q_dim) * 4;
                pipe.encode_sdpa_gated(
                    &enc,
                    false,
                    &qkv_buf,
                    0,
                    &qkv_buf,
                    q_dim * 4,
                    &qkv_buf,
                    gate_off,
                    &qkv_buf,
                    sink_off,
                    &rpt_buf,
                    0,
                    &k_cache_buf,
                    0,
                    &v_cache_buf,
                    0,
                    &out_1pass_buf,
                    0,
                    1,
                    pos,
                    n_heads,
                    n_kv,
                    hd,
                    d_rel,
                    rel_extent,
                    sliding_window,
                    kv_stride,
                    ring_mask,
                );
                if num_splits > 1 {
                    pipe.encode_sdpa_split_gated(
                        &enc,
                        false,
                        &qkv_buf,
                        0,
                        &qkv_buf,
                        q_dim * 4,
                        &qkv_buf,
                        gate_off,
                        &qkv_buf,
                        sink_off,
                        &rpt_buf,
                        0,
                        &k_cache_buf,
                        0,
                        &v_cache_buf,
                        0,
                        &pm_buf,
                        0,
                        &pl_buf,
                        0,
                        &po_buf,
                        0,
                        &out_split_buf,
                        0,
                        pos,
                        n_heads,
                        n_kv,
                        hd,
                        d_rel,
                        rel_extent,
                        sliding_window,
                        kv_stride,
                        ring_mask,
                        num_splits,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap();

                // CPU f64 step
                let mut q_c = vec![0.0f32; q_dim];
                l2_clip_heads(
                    &qkv[0..q_dim],
                    Some(&q_scale),
                    1,
                    n_heads,
                    hd,
                    qk_clip,
                    &mut q_c,
                )
                .unwrap();
                let log_m = if is_sliding {
                    1.0f32
                } else {
                    1.0 + log_alpha * (((pos + 1) as f32 / log_n_floor).max(1.0)).ln()
                };
                for v in &mut q_c {
                    *v *= log_m;
                }
                let mut r_c = vec![0.0f32; r_dim];
                l2_clip_heads(
                    &qkv[q_dim..q_dim + r_dim],
                    Some(&rel_scale),
                    1,
                    n_heads,
                    d_rel,
                    rel_clip,
                    &mut r_c,
                )
                .unwrap();
                for v in &mut r_c {
                    *v *= log_m;
                }
                let gate_c = &qkv[q_dim + r_dim..q_dim + r_dim + q_dim];
                let sink_c = &qkv[q_dim + r_dim + q_dim..q_dim + r_dim + q_dim + n_heads];
                let k_raw =
                    &qkv[q_dim + r_dim + q_dim + n_heads..q_dim + r_dim + q_dim + n_heads + kv_dim];
                let v_raw = &qkv[q_dim + r_dim + q_dim + n_heads + kv_dim..];
                let mut k_conv = vec![0.0f32; kv_dim];
                short_conv1d(k_raw, &mut cpu_ks, &k_cw, None, 1, kv_dim, 4, &mut k_conv).unwrap();
                let mut k_c = vec![0.0f32; kv_dim];
                l2_clip_heads(&k_conv, None, 1, n_kv, hd, qk_clip, &mut k_c).unwrap();
                let mut v_conv = vec![0.0f32; kv_dim];
                short_conv1d(v_raw, &mut cpu_vs, &v_cw, None, 1, kv_dim, 4, &mut v_conv).unwrap();
                let mut v_c = vec![0.0f32; kv_dim];
                rmsnorm_no_weight(&v_conv, n_kv, hd, eps, &mut v_c).unwrap();
                for h in 0..n_kv {
                    let dst = (h * 32 + pos) * hd;
                    cpu_k_cache[dst..dst + hd].copy_from_slice(&k_c[h * hd..(h + 1) * hd]);
                    cpu_v_cache[dst..dst + hd].copy_from_slice(&v_c[h * hd..(h + 1) * hd]);
                }
                let mut cpu_out = vec![0.0f32; q_dim];
                inkling2_sdpa(
                    &q_c,
                    &cpu_k_cache,
                    &cpu_v_cache,
                    &r_c,
                    &rel_proj,
                    sink_c,
                    1,
                    pos + 1,
                    32,
                    n_heads,
                    n_kv,
                    hd,
                    d_rel,
                    rel_extent,
                    sliding_window,
                    1.0f32 / (hd as f32).sqrt(),
                    pos,
                    &mut cpu_out,
                )
                .unwrap();
                for i in 0..q_dim {
                    let g = gate_c[i] as f64;
                    let sig = 1.0 / (1.0 + (-g).exp());
                    cpu_out[i] = (cpu_out[i] as f64 * sig) as f32;
                }
                let err1 = max_abs_diff(out_1pass_buf.as_slice::<f32>(), &cpu_out);
                assert!(
                    err1 < 1e-4,
                    "sdpa 1-pass sliding={is_sliding} pos={pos} err={err1}"
                );
                if num_splits > 1 {
                    let err2 = max_abs_diff(out_split_buf.as_slice::<f32>(), &cpu_out);
                    assert!(err2 < 1e-4, "sdpa split pos={pos} err={err2}");
                }
                qkv.clear();
            }
        }
    }

    #[test]
    fn gpu_moe_router_and_fused_experts_all_formats_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();

        // 1. Router tie-breaking + NaN immunity + unbiased route_scale
        let num_experts = 128usize;
        let top_k = 8usize;
        let hidden = 128usize;
        let seq_len = 2usize;
        let route_scale = 8.0f32;
        let gate_w = bf16_round(&det_vec(num_experts * hidden, 901, 0.2));
        let bias = det_vec(num_experts, 902, 0.1);
        let x = det_vec(seq_len * hidden, 903, 1.0);

        let gw_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&gate_w)).unwrap();
        let bias_buf = ctx.buffer_from_slice(&bias).unwrap();
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let scores_buf = ctx.alloc_shared(seq_len * num_experts * 4).unwrap();
        let idx_buf = ctx.alloc_shared(seq_len * top_k * 4).unwrap();
        let w_buf = ctx.alloc_shared(seq_len * top_k * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_moe_route(
            &enc,
            &gw_buf,
            0,
            &bias_buf,
            0,
            &x_buf,
            0,
            &scores_buf,
            0,
            &idx_buf,
            0,
            &w_buf,
            0,
            seq_len,
            num_experts,
            hidden,
            top_k,
            route_scale,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let gate_w_bf16: Vec<bf16> = gate_w.iter().map(|&v| bf16::from_f32(v)).collect();
        let mut cpu_idx = vec![0u32; seq_len * top_k];
        let mut cpu_w = vec![0.0f32; seq_len * top_k];
        moe_route_sigmoid_topk(
            &x,
            &gate_w_bf16,
            &bias,
            seq_len,
            hidden,
            num_experts,
            top_k,
            route_scale,
            &mut cpu_idx,
            &mut cpu_w,
        )
        .unwrap();
        assert_eq!(idx_buf.as_slice::<u32>(), cpu_idx.as_slice());
        assert!(max_abs_diff(w_buf.as_slice::<f32>(), &cpu_w) < 1e-5);

        // 2. Exact tie-breaking on identical biased scores + NaN rejection in topk kernel
        let mut tie_scores = vec![0.5f32; 16];
        tie_scores[0] = f32::NAN;
        tie_scores[3] = 0.75;
        tie_scores[7] = 0.75;
        tie_scores[11] = 0.75;
        let tie_bias = vec![0.0f32; 16];
        let ts_buf = ctx.buffer_from_slice(&tie_scores).unwrap();
        let tb_buf = ctx.buffer_from_slice(&tie_bias).unwrap();
        let ti_buf = ctx.alloc_shared(2 * 4).unwrap();
        let tw_buf = ctx.alloc_shared(2 * 4).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        let p = Inkling2MoeRouterParams {
            seq_len: 1,
            num_experts: 16,
            hidden_size: 16,
            top_k: 2,
            route_scale: 2.0,
            align_flags: 0,
        };
        enc.set_pipeline(&pipe.moe_router_topk_f32);
        enc.set_buffer(0, &ts_buf, 0);
        enc.set_buffer(1, &tb_buf, 0);
        enc.set_buffer(2, &ti_buf, 0);
        enc.set_buffer(3, &tw_buf, 0);
        enc.set_bytes(4, &p);
        enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1));
        enc.end();
        batch.commit_and_wait().unwrap();
        assert_eq!(ti_buf.as_slice::<u32>(), &[3u32, 7u32]);

        // 3. Fused gate+up+SoftcappedSwiGLU + fused down_combine across NVFP4 (+ ws2), MXFP8, Affine4, BF16!
        let n_exp = 8usize;
        let k_sel = 2usize;
        let seq = 2usize;
        let in_dim = 128usize;
        let inter_dim = 64usize;
        let out_dim = 129usize; // odd out_dim tests 1-row tail path!
        let x_m = det_vec(seq * in_dim, 910, 1.0);
        let topk_i: Vec<u32> = vec![5, 2, 0, 7];
        let topk_wt: Vec<f32> = vec![4.8, 3.2, 5.1, 2.9];
        let xm_buf = ctx.buffer_from_slice(&x_m).unwrap();
        let ti_buf = ctx.buffer_from_slice(&topk_i).unwrap();
        let tw_buf = ctx.buffer_from_slice(&topk_wt).unwrap();
        let act_buf = ctx.alloc_shared(seq * k_sel * inter_dim * 4).unwrap();
        let out_buf = ctx.alloc_shared(seq * out_dim * 4).unwrap();

        let quant_cases = [
            (
                QuantSpec {
                    mode: QuantMode::Nvfp4,
                    bits: 4,
                    group_size: 16,
                    scale_dtype: ScaleDtype::U8,
                },
                true,
            ),
            (
                QuantSpec {
                    mode: QuantMode::Mxfp8,
                    bits: 8,
                    group_size: 32,
                    scale_dtype: ScaleDtype::U8,
                },
                false,
            ),
            (
                QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 4,
                    group_size: 64,
                    scale_dtype: ScaleDtype::Bf16,
                },
                false,
            ),
        ];

        for (spec, use_ws2) in quant_cases {
            let (gw, gs, gb, g_deq) = pack_quant_matrix(n_exp * inter_dim, in_dim, spec, 920);
            let (uw, us, ub, u_deq) = pack_quant_matrix(n_exp * inter_dim, in_dim, spec, 921);
            let (dw, ds, db, d_deq) = pack_quant_matrix(n_exp * out_dim, inter_dim, spec, 922);
            let (gu_w, gu_s, gu_b) = interleave_expert_gate_up_quant(
                spec,
                n_exp,
                inter_dim,
                in_dim,
                &gw,
                &gs,
                gb.as_deref(),
                &uw,
                &us,
                ub.as_deref(),
            )
            .unwrap();
            let ws2_g = vec![0.85f32, 1.15, 0.72, 1.33, 0.91, 1.07, 0.64, 1.28];
            let ws2_u = vec![1.05f32, 0.88, 1.21, 0.79, 1.12, 0.93, 1.31, 0.67];
            let ws2_d = vec![0.95f32, 1.18, 0.83, 1.09, 0.74, 1.24, 0.89, 1.11];

            let gu_w_buf = ctx.buffer_from_bytes(&gu_w).unwrap();
            let gu_s_buf = ctx.buffer_from_bytes(&gu_s).unwrap();
            let gu_b_buf = gu_b.as_ref().map(|b| ctx.buffer_from_bytes(b).unwrap());
            let d_w_buf = ctx.buffer_from_bytes(&dw).unwrap();
            let d_s_buf = ctx.buffer_from_bytes(&ds).unwrap();
            let d_b_buf = db.as_ref().map(|b| ctx.buffer_from_bytes(b).unwrap());
            let ws2g_buf = ctx.buffer_from_slice(&ws2_g).unwrap();
            let ws2u_buf = ctx.buffer_from_slice(&ws2_u).unwrap();
            let ws2d_buf = ctx.buffer_from_slice(&ws2_d).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipe.encode_moe_gate_up_quant(
                &enc,
                spec,
                &gu_w_buf,
                0,
                &gu_s_buf,
                0,
                gu_b_buf.as_ref().map(|b| (b, 0)),
                use_ws2.then_some((&ws2g_buf, 0)),
                use_ws2.then_some((&ws2u_buf, 0)),
                &xm_buf,
                0,
                &ti_buf,
                0,
                &act_buf,
                0,
                seq,
                k_sel,
                inter_dim,
                in_dim,
                4.0,
                25.0,
            );
            pipe.encode_moe_down_combine_quant(
                &enc,
                spec,
                &d_w_buf,
                0,
                &d_s_buf,
                0,
                d_b_buf.as_ref().map(|b| (b, 0)),
                use_ws2.then_some((&ws2d_buf, 0)),
                &act_buf,
                0,
                &ti_buf,
                0,
                &tw_buf,
                0,
                &out_buf,
                0,
                seq,
                k_sel,
                out_dim,
                inter_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            // CPU f64 reference
            let mut cpu_out = vec![0.0f32; seq * out_dim];
            for tok in 0..seq {
                let xt = &x_m[tok * in_dim..(tok + 1) * in_dim];
                let mut acc = vec![0.0f64; out_dim];
                for k in 0..k_sel {
                    let e = topk_i[tok * k_sel + k] as usize;
                    let rw = topk_wt[tok * k_sel + k] as f64;
                    let mut gate = vec![0.0f32; inter_dim];
                    let mut up = vec![0.0f32; inter_dim];
                    for r in 0..inter_dim {
                        let g_off = (e * inter_dim + r) * in_dim;
                        let gd: f64 = (0..in_dim)
                            .map(|c| g_deq[g_off + c] as f64 * xt[c] as f64)
                            .sum();
                        let ud: f64 = (0..in_dim)
                            .map(|c| u_deq[g_off + c] as f64 * xt[c] as f64)
                            .sum();
                        gate[r] = (gd * if use_ws2 { ws2_g[e] as f64 } else { 1.0 }) as f32;
                        up[r] = (ud * if use_ws2 { ws2_u[e] as f64 } else { 1.0 }) as f32;
                    }
                    let mut act = vec![0.0f32; inter_dim];
                    softcapped_swiglu(&up, &gate, 4.0, 25.0, &mut act).unwrap();
                    let d_scale = rw * if use_ws2 { ws2_d[e] as f64 } else { 1.0 };
                    for (r, acc_r) in acc.iter_mut().enumerate() {
                        let d_off = (e * out_dim + r) * inter_dim;
                        let dd: f64 = (0..inter_dim)
                            .map(|c| d_deq[d_off + c] as f64 * act[c] as f64)
                            .sum();
                        *acc_r += d_scale * dd;
                    }
                }
                for r in 0..out_dim {
                    cpu_out[tok * out_dim + r] = acc[r] as f32;
                }
            }
            let err = max_abs_diff(out_buf.as_slice::<f32>(), &cpu_out);
            assert!(err < 1e-3, "MoE spec={spec:?} ws2={use_ws2} err={err}");
        }

        // 4. Dense BF16 MoE gate_up + down_combine
        let g_bf = bf16_round(&det_vec(n_exp * inter_dim * in_dim, 930, 0.2));
        let u_bf = bf16_round(&det_vec(n_exp * inter_dim * in_dim, 931, 0.2));
        let d_bf = bf16_round(&det_vec(n_exp * out_dim * inter_dim, 932, 0.2));
        let gu_bf_bytes = interleave_expert_gate_up_bf16(
            n_exp,
            inter_dim,
            in_dim,
            &f32_to_bf16_bytes(&g_bf),
            &f32_to_bf16_bytes(&u_bf),
        )
        .unwrap();
        let gu_bf_buf = ctx.buffer_from_bytes(&gu_bf_bytes).unwrap();
        let d_bf_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&d_bf)).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_moe_gate_up_bf16(
            &enc, &gu_bf_buf, 0, &xm_buf, 0, &ti_buf, 0, &act_buf, 0, seq, k_sel, inter_dim,
            in_dim, 4.0, 25.0,
        );
        pipe.encode_moe_down_combine_bf16(
            &enc, &d_bf_buf, 0, &act_buf, 0, &ti_buf, 0, &tw_buf, 0, &out_buf, 0, seq, k_sel,
            out_dim, inter_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_out = vec![0.0f32; seq * out_dim];
        for tok in 0..seq {
            let xt = &x_m[tok * in_dim..(tok + 1) * in_dim];
            let mut acc = vec![0.0f64; out_dim];
            for k in 0..k_sel {
                let e = topk_i[tok * k_sel + k] as usize;
                let rw = topk_wt[tok * k_sel + k] as f64;
                let mut gate = vec![0.0f32; inter_dim];
                let mut up = vec![0.0f32; inter_dim];
                for r in 0..inter_dim {
                    let g_off = (e * inter_dim + r) * in_dim;
                    gate[r] = (0..in_dim)
                        .map(|c| g_bf[g_off + c] as f64 * xt[c] as f64)
                        .sum::<f64>() as f32;
                    up[r] = (0..in_dim)
                        .map(|c| u_bf[g_off + c] as f64 * xt[c] as f64)
                        .sum::<f64>() as f32;
                }
                let mut act = vec![0.0f32; inter_dim];
                softcapped_swiglu(&up, &gate, 4.0, 25.0, &mut act).unwrap();
                for (r, acc_r) in acc.iter_mut().enumerate() {
                    let d_off = (e * out_dim + r) * inter_dim;
                    let dd: f64 = (0..inter_dim)
                        .map(|c| d_bf[d_off + c] as f64 * act[c] as f64)
                        .sum();
                    *acc_r += rw * dd;
                }
            }
            for r in 0..out_dim {
                cpu_out[tok * out_dim + r] = acc[r] as f32;
            }
        }
        let err_bf = max_abs_diff(out_buf.as_slice::<f32>(), &cpu_out);
        assert!(err_bf < 1e-3, "MoE BF16 err={err_bf}");
    }

    #[test]
    fn gpu_logit_softcap_and_softcapped_quant_lm_head_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();
        let qpipe = QuantPipelines::new(&ctx).unwrap();

        let vocab = 273usize;
        let hidden = 128usize;
        let softcap = 30.0f32;
        let spec = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let (w, s, b, deq) = pack_quant_matrix(vocab, hidden, spec, 950);
        let x = det_vec(hidden, 951, 3.0);

        let w_buf = ctx.buffer_from_bytes(&w).unwrap();
        let s_buf = ctx.buffer_from_bytes(&s).unwrap();
        let b_buf = ctx.buffer_from_bytes(b.as_ref().unwrap()).unwrap();
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let logits_buf = ctx.alloc_shared(vocab * 4).unwrap();
        let stats_buf = ctx
            .alloc_shared(QuantPipelines::lm_head_scratch_bytes(vocab))
            .unwrap();
        let res_buf = ctx.alloc_shared(16).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        qpipe.encode_qmv(
            &enc,
            spec,
            &w_buf,
            0,
            &s_buf,
            0,
            Some((&b_buf, 0)),
            &x_buf,
            0,
            &logits_buf,
            0,
            vocab,
            hidden,
        );
        pipe.encode_logit_softcap_inplace(&enc, &logits_buf, 0, vocab, softcap);
        qpipe.encode_lm_head_quant_softcap(
            &enc,
            spec,
            &w_buf,
            0,
            &s_buf,
            0,
            Some((&b_buf, 0)),
            &x_buf,
            0,
            &stats_buf,
            0,
            &res_buf,
            0,
            vocab,
            hidden,
            softcap,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_logits = vec![0.0f32; vocab];
        for r in 0..vocab {
            let dot: f64 = (0..hidden)
                .map(|c| deq[r * hidden + c] as f64 * x[c] as f64)
                .sum();
            cpu_logits[r] = dot as f32;
        }
        final_logit_softcap_inplace(&mut cpu_logits, softcap);

        let err = max_abs_diff(logits_buf.as_slice::<f32>(), &cpu_logits);
        assert!(err < 1e-4, "logit_softcap err={err}");

        let (cpu_lse, _) = log_softmax_and_lse(&cpu_logits).unwrap();
        let (cpu_arg, cpu_max) =
            cpu_logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bm), (i, &v)| {
                    if v > bm { (i, v) } else { (bi, bm) }
                });
        let res = res_buf.as_slice::<crate::mlp_head::LmHeadResult>()[0];
        assert_eq!(res.argmax_idx as usize, cpu_arg);
        assert!((res.max_logit - cpu_max).abs() < 1e-4);
        assert!((res.logsumexp as f64 - cpu_lse).abs() < 1e-4);

        // Also test softcapped FlashSampling (both T=0 greedy and T=0.6 stochastic)
        let fg_stats = ctx
            .alloc_shared(QuantPipelines::flash_gumbel_scratch_bytes(vocab))
            .unwrap();
        let tok_out = ctx.alloc_shared(8).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        qpipe.encode_lm_head_quant_flash_gumbel_softcap(
            &enc,
            spec,
            &w_buf,
            0,
            &s_buf,
            0,
            Some((&b_buf, 0)),
            &x_buf,
            0,
            &fg_stats,
            0,
            &tok_out,
            0,
            vocab,
            hidden,
            0.0,
            42,
            0,
            softcap,
        );
        qpipe.encode_lm_head_quant_flash_gumbel_softcap(
            &enc,
            spec,
            &w_buf,
            0,
            &s_buf,
            0,
            Some((&b_buf, 0)),
            &x_buf,
            0,
            &fg_stats,
            0,
            &tok_out,
            4,
            vocab,
            hidden,
            0.6,
            42,
            7,
            softcap,
        );
        enc.end();
        batch.commit_and_wait().unwrap();
        let toks = tok_out.as_slice::<u32>();
        assert_eq!(toks[0] as usize, cpu_arg);
        let mut best_score = f32::NEG_INFINITY;
        let mut cpu_gumbel = 0u32;
        for (r, &l) in cpu_logits.iter().enumerate() {
            let bits = merlin_ops::cpu_ref::philox4x32_10([7, 0, r as u32, 0], [42, 0]);
            let v =
                (((bits[0] as f32) + 0.5) * 2.328_306_4e-10_f32).min(f32::from_bits(0x3F7F_FFFF));
            let exp1 = if v < 0.01 {
                v * (1.0 + v * (0.5 + v * (0.33333334 + v * 0.25)))
            } else {
                -(1.0 - v).ln()
            };
            let g = -exp1.ln();
            let score = l / 0.6 + g;
            if score > best_score {
                best_score = score;
                cpu_gumbel = r as u32;
            }
        }
        assert_eq!(toks[1], cpu_gumbel);
    }

    #[test]
    fn gpu_fused_decode_kernels_match_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();

        // 1. Fused parallel bank_mix + attn_res (norm_mode=2) vs CPU f64
        let n_bank = 2usize;
        let num_blocks = 3usize;
        let num_queries = 3usize;
        let hidden = 256usize;
        let eps = 1e-6f32;
        let bank_raw = det_vec(n_bank * hidden, 810, 0.8);
        let msg_q = det_vec(4 * hidden, 811, 0.5);
        let blocks_raw = det_vec(num_blocks * hidden, 812, 0.7);
        let partial_raw = det_vec(hidden, 813, 0.7);
        let attn_q = det_vec(num_queries * hidden, 814, 0.5);
        let ln_w_f32 = bf16_round(&det_vec(num_queries * hidden, 815, 1.0));

        let bank_buf = ctx.buffer_from_slice(&bank_raw).unwrap();
        let mq_buf = ctx.buffer_from_slice(&msg_q).unwrap();
        let msg_out = ctx.alloc_shared(4 * hidden * 4).unwrap();
        let nmsg_out = ctx.alloc_shared(4 * hidden * 4).unwrap();
        let blk_buf = ctx.buffer_from_slice(&blocks_raw).unwrap();
        let part_buf = ctx.buffer_from_slice(&partial_raw).unwrap();
        let aq_buf = ctx.buffer_from_slice(&attn_q).unwrap();
        let ln_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&ln_w_f32))
            .unwrap();
        let mix_out = ctx.alloc_shared(num_queries * hidden * 4).unwrap();
        let nmix_out = ctx.alloc_shared(num_queries * hidden * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_bank_mix_attn_res(
            &enc,
            &bank_buf,
            0,
            &mq_buf,
            0,
            &msg_out,
            0,
            &nmsg_out,
            0,
            &blk_buf,
            0,
            &part_buf,
            0,
            &aq_buf,
            0,
            &ln_buf,
            0,
            &mix_out,
            0,
            &nmix_out,
            0,
            n_bank,
            4,
            num_blocks,
            num_queries,
            1,
            hidden,
            hidden,
            eps,
            true,
            2,
            false,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_bank_t = vec![0.0f32; n_bank * hidden];
        for s in 0..n_bank {
            cpu_bank_t[s * hidden..(s + 1) * hidden]
                .copy_from_slice(&bank_raw[s * hidden..(s + 1) * hidden]);
        }
        let mut cpu_msgs = vec![0.0f32; 4 * hidden];
        bank_mix(&cpu_bank_t, &msg_q, 1, n_bank, 4, hidden, &mut cpu_msgs).unwrap();
        let mut cpu_nmsgs = vec![0.0f32; 4 * hidden];
        rmsnorm_no_weight(&cpu_msgs, 4, hidden, eps, &mut cpu_nmsgs).unwrap();
        assert!(max_abs_diff(msg_out.as_slice::<f32>(), &cpu_msgs) < 1e-4);
        assert!(max_abs_diff(nmsg_out.as_slice::<f32>(), &cpu_nmsgs) < 1e-4);

        let mut refs: Vec<&[f32]> = (0..num_blocks)
            .map(|b| &blocks_raw[b * hidden..(b + 1) * hidden])
            .collect();
        refs.push(&partial_raw);
        let mut cpu_ar = vec![0.0f32; num_queries * hidden];
        attention_residual(&refs, &attn_q, 1, num_queries, hidden, true, &mut cpu_ar).unwrap();
        let mut cpu_nar = vec![0.0f32; num_queries * hidden];
        rmsnorm_no_weight(&cpu_ar, num_queries, hidden, eps, &mut cpu_nar).unwrap();
        assert!(max_abs_diff(mix_out.as_slice::<f32>(), &cpu_ar) < 1e-4);
        assert!(max_abs_diff(nmix_out.as_slice::<f32>(), &cpu_nar) < 1e-4);

        // 2. Fused decode o_proj + attn_sconv (Affine4 & BF16, both block-boundary and non-boundary)
        let rows = 130usize; // non-multiple of 16 to cover tail!
        let cols = 192usize;
        let x_o = det_vec(cols, 820, 0.7);
        let res_o = det_vec(rows, 821, 0.5);
        let sc_w_f32 = bf16_round(&det_vec(rows * 4, 822, 0.4));
        let sc_state_init = det_vec(3 * rows, 823, 0.6);

        let affine4 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let (ow_b, os_b, ob_b, ow_deq) = pack_quant_matrix(rows, cols, affine4, 824);
        let ow_buf = ctx.buffer_from_bytes(&ow_b).unwrap();
        let os_buf = ctx.buffer_from_bytes(&os_b).unwrap();
        let ob_buf = ctx.buffer_from_bytes(&ob_b.unwrap()).unwrap();
        let xo_buf = ctx.buffer_from_slice(&x_o).unwrap();
        let reso_buf = ctx.buffer_from_slice(&res_o).unwrap();
        let scw_buf = ctx
            .buffer_from_bytes(&f32_to_bf16_bytes(&sc_w_f32))
            .unwrap();

        for is_boundary in [false, true] {
            let st_buf = ctx.buffer_from_slice(&sc_state_init).unwrap();
            let out_buf = ctx.alloc_shared(rows * 4).unwrap();
            let copy_buf = ctx.alloc_shared(rows * 4).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipe.encode_o_proj_sconv_affine4(
                &enc,
                affine4,
                &ow_buf,
                0,
                &os_buf,
                0,
                &ob_buf,
                0,
                &xo_buf,
                0,
                &scw_buf,
                0,
                &reso_buf,
                0,
                &st_buf,
                0,
                &out_buf,
                0,
                &copy_buf,
                0,
                rows,
                cols,
                !is_boundary,
                u32::from(is_boundary),
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let mut proj_cpu = vec![0.0f32; rows];
            for r in 0..rows {
                let d: f64 = (0..cols)
                    .map(|c| ow_deq[r * cols + c] as f64 * x_o[c] as f64)
                    .sum();
                proj_cpu[r] = d as f32;
            }
            let mut st_cpu = sc_state_init.clone();
            let mut out_cpu = vec![0.0f32; rows];
            short_conv1d(
                &proj_cpu,
                &mut st_cpu,
                &sc_w_f32,
                if is_boundary { None } else { Some(&res_o) },
                1,
                rows,
                4,
                &mut out_cpu,
            )
            .unwrap();
            assert!(max_abs_diff(out_buf.as_slice::<f32>(), &out_cpu) < 1e-4);
            assert!(max_abs_diff(st_buf.as_slice::<f32>(), &st_cpu) < 1e-5);
            if is_boundary {
                assert!(max_abs_diff(copy_buf.as_slice::<f32>(), &res_o) < 1e-6);
            }
        }

        // 3. Zero-barrier 1-simdgroup router top-K at full E=128, top_k=8 with intentional ties!
        let n_exp = 128usize;
        let top_k = 8usize;
        let hidden_r = 256usize;
        let mut gw_r = bf16_round(&det_vec(n_exp * hidden_r, 830, 0.2));
        // Force an exact tie between expert 5 and expert 77!
        let row5 = gw_r[5 * hidden_r..6 * hidden_r].to_vec();
        gw_r[77 * hidden_r..78 * hidden_r].copy_from_slice(&row5);
        let mut bias_r = det_vec(n_exp, 831, 0.1);
        bias_r[77] = bias_r[5];
        let x_r = det_vec(hidden_r, 832, 0.5);

        let gw_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&gw_r)).unwrap();
        let b_buf = ctx.buffer_from_slice(&bias_r).unwrap();
        let xr_buf = ctx.buffer_from_slice(&x_r).unwrap();
        let sc_buf = ctx.alloc_shared(n_exp * 4).unwrap();
        let idx_buf = ctx.alloc_shared(top_k * 4).unwrap();
        let w_buf = ctx.alloc_shared(top_k * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_moe_route(
            &enc, &gw_buf, 0, &b_buf, 0, &xr_buf, 0, &sc_buf, 0, &idx_buf, 0, &w_buf, 0, 1, n_exp,
            hidden_r, top_k, 8.0,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let gw_r_bf16: Vec<bf16> = gw_r.iter().map(|&v| bf16::from_f32(v)).collect();
        let mut cpu_idx = vec![0u32; top_k];
        let mut cpu_w = vec![0.0f32; top_k];
        moe_route_sigmoid_topk(
            &x_r,
            &gw_r_bf16,
            &bias_r,
            1,
            hidden_r,
            n_exp,
            top_k,
            8.0,
            &mut cpu_idx,
            &mut cpu_w,
        )
        .unwrap();
        assert_eq!(idx_buf.as_slice::<u32>(), cpu_idx.as_slice());
        assert!(max_abs_diff(w_buf.as_slice::<f32>(), &cpu_w) < 1e-4);

        // 4. 8-simdgroup-parallel MoE down+combine + fused mlp_sconv (NVFP4 with ws2)
        let n_e = 12usize;
        let k_sel = 8usize;
        let hid_m = 130usize;
        let inter_m = 128usize; // exact 8-lane multiple
        let act_m = det_vec(k_sel * inter_m, 840, 0.5);
        let idx_m: Vec<u32> = vec![11, 2, 7, 0, 9, 4, 6, 3];
        let w_m = vec![1.2f32, 0.9, 1.1, 0.8, 1.3, 0.7, 1.0, 1.0];
        let ws2_m = det_vec(n_e, 841, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>();
        let res_m = det_vec(hid_m, 842, 0.4);
        let scw_m = bf16_round(&det_vec(hid_m * 4, 843, 0.3));
        let scst_m = det_vec(3 * hid_m, 844, 0.5);

        let nvfp4 = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };
        let (dw_b, ds_b, _, dw_deq) = pack_quant_matrix(n_e * hid_m, inter_m, nvfp4, 845);
        let dw_buf = ctx.buffer_from_bytes(&dw_b).unwrap();
        let ds_buf = ctx.buffer_from_bytes(&ds_b).unwrap();
        let ws2_buf = ctx.buffer_from_slice(&ws2_m).unwrap();
        let act_buf = ctx.buffer_from_slice(&act_m).unwrap();
        let tidx_buf = ctx.buffer_from_slice(&idx_m).unwrap();
        let tw_buf = ctx.buffer_from_slice(&w_m).unwrap();
        let resm_buf = ctx.buffer_from_slice(&res_m).unwrap();
        let scwm_buf = ctx.buffer_from_bytes(&f32_to_bf16_bytes(&scw_m)).unwrap();
        let scstm_buf = ctx.buffer_from_slice(&scst_m).unwrap();
        let outm_buf = ctx.alloc_shared(hid_m * 4).unwrap();
        let copym_buf = ctx.alloc_shared(hid_m * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipe.encode_moe_down_combine_sconv_quant(
            &enc,
            nvfp4,
            &dw_buf,
            0,
            &ds_buf,
            0,
            None,
            Some((&ws2_buf, 0)),
            &act_buf,
            0,
            &tidx_buf,
            0,
            &tw_buf,
            0,
            &outm_buf,
            0,
            &scwm_buf,
            0,
            &resm_buf,
            0,
            &scstm_buf,
            0,
            &copym_buf,
            0,
            k_sel,
            hid_m,
            inter_m,
            2,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut down_cpu = vec![0.0f32; hid_m];
        for (r, dst) in down_cpu.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for k in 0..k_sel {
                let e = idx_m[k] as usize;
                let row_off = (e * hid_m + r) * inter_m;
                let dot: f64 = (0..inter_m)
                    .map(|c| dw_deq[row_off + c] as f64 * act_m[k * inter_m + c] as f64)
                    .sum();
                acc += (w_m[k] as f64) * (ws2_m[e] as f64) * dot;
            }
            *dst = acc as f32;
        }
        let mut st_cpu = scst_m.clone();
        let mut out_cpu = vec![0.0f32; hid_m];
        short_conv1d(
            &down_cpu,
            &mut st_cpu,
            &scw_m,
            Some(&res_m),
            1,
            hid_m,
            4,
            &mut out_cpu,
        )
        .unwrap();
        assert!(max_abs_diff(outm_buf.as_slice::<f32>(), &out_cpu) < 1e-3);
        assert!(max_abs_diff(copym_buf.as_slice::<f32>(), &out_cpu) < 1e-3);
        assert!(max_abs_diff(scstm_buf.as_slice::<f32>(), &st_cpu) < 1e-4);

        // 5. Unaligned buffer offsets (`align_flags == 0` scalar fallback) for attn_res,
        //    bank_build, bank_mix, and rmsnorm_multi_bf16 vs CPU f64
        {
            let h = 64usize;
            let pad = 1usize; // 4B offset -> NOT 16B aligned!
            let mut blk_padded = vec![0.0f32; pad + 2 * h];
            let blk0 = det_vec(h, 850, 0.7);
            let blk1 = det_vec(h, 851, 0.7);
            blk_padded[pad..pad + h].copy_from_slice(&blk0);
            blk_padded[pad + h..pad + 2 * h].copy_from_slice(&blk1);
            let mut part_padded = vec![0.0f32; pad + h];
            let part0 = det_vec(h, 852, 0.7);
            part_padded[pad..pad + h].copy_from_slice(&part0);
            let mut q_padded = vec![0.0f32; pad + h];
            let q0 = det_vec(h, 853, 0.5);
            q_padded[pad..pad + h].copy_from_slice(&q0);
            let mut nw_padded = vec![0.0f32; 1 + h]; // 2B offset -> NOT 8B aligned!
            let nw0 = bf16_round(&det_vec(h, 854, 1.0));
            nw_padded[1..1 + h].copy_from_slice(&nw0);

            let b_buf = ctx.buffer_from_slice(&blk_padded).unwrap();
            let p_buf = ctx.buffer_from_slice(&part_padded).unwrap();
            let q_buf = ctx.buffer_from_slice(&q_padded).unwrap();
            let nw_buf = ctx
                .buffer_from_bytes(&f32_to_bf16_bytes(&nw_padded))
                .unwrap();
            let out_u = ctx.alloc_shared((pad + h) * 4).unwrap();
            let n0_u = ctx.alloc_shared((pad + h) * 4).unwrap();
            let bank_u = ctx.alloc_shared((pad + 2 * h) * 4).unwrap();
            let msg_u = ctx.alloc_shared((pad + h) * 4).unwrap();
            let nmsg_u = ctx.alloc_shared((pad + h) * 4).unwrap();
            let rms_u = ctx.alloc_shared((pad + h) * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipe.encode_attn_res(
                &enc, &b_buf, 4, &p_buf, 4, &q_buf, 4, &nw_buf, 2, &out_u, 4, &n0_u, 4, 2, 1, 1, h,
                h, eps, true, 1, true,
            );
            pipe.encode_bank_build(&enc, &b_buf, 4, &bank_u, 4, 2, 1, h, h, eps);
            pipe.encode_bank_mix(
                &enc, &bank_u, 4, &q_buf, 4, &msg_u, 4, &nmsg_u, 4, 2, 1, 1, h, h, eps,
            );
            pipe.encode_rmsnorm_multi_bf16(
                &enc, &p_buf, 4, &nw_buf, 2, &rms_u, 4, 1, 1, h, eps, true,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let mut ar_cpu = vec![0.0f32; h];
            attention_residual(&[&blk0, &blk1, &part0], &q0, 1, 1, h, true, &mut ar_cpu).unwrap();
            let mut ar_norm_cpu = vec![0.0f32; h];
            rmsnorm(&ar_cpu, &nw0, 1, h, eps, false, &mut ar_norm_cpu).unwrap();
            assert!(max_abs_diff(&out_u.as_slice::<f32>()[1..1 + h], &ar_norm_cpu) < 1e-4);

            let mut b0_n = vec![0.0f32; h];
            let mut b1_n = vec![0.0f32; h];
            rmsnorm_no_weight(&blk0, 1, h, eps, &mut b0_n).unwrap();
            rmsnorm_no_weight(&blk1, 1, h, eps, &mut b1_n).unwrap();
            let mut bank_cat = Vec::with_capacity(2 * h);
            bank_cat.extend_from_slice(&b0_n);
            bank_cat.extend_from_slice(&b1_n);
            let mut msg_cpu = vec![0.0f32; h];
            bank_mix(&bank_cat, &q0, 1, 2, 1, h, &mut msg_cpu).unwrap();
            assert!(max_abs_diff(&msg_u.as_slice::<f32>()[1..1 + h], &msg_cpu) < 1e-4);

            let mut rms_cpu = vec![0.0f32; h];
            rmsnorm(&part0, &nw0, 1, h, eps, false, &mut rms_cpu).unwrap();
            assert!(max_abs_diff(&rms_u.as_slice::<f32>()[1..1 + h], &rms_cpu) < 1e-4);
        }

        // 6. Router top-K duplicate-index immunity on -INFINITY / NaN scores (both fast128 & general)
        {
            let mut bad_scores = vec![f32::NEG_INFINITY; 16];
            bad_scores[2] = 0.6;
            bad_scores[5] = f32::NAN;
            bad_scores[9] = f32::NEG_INFINITY;
            let zero_bias = vec![0.0f32; 16];
            let bs_buf = ctx.buffer_from_slice(&bad_scores).unwrap();
            let zb_buf = ctx.buffer_from_slice(&zero_bias).unwrap();
            let p = Inkling2MoeRouterParams {
                seq_len: 1,
                num_experts: 16,
                hidden_size: 16,
                top_k: 4,
                route_scale: 4.0,
                align_flags: 0,
            };
            for (pso, tg) in [
                (&pipe.moe_router_topk_fast128_f32, 32usize),
                (&pipe.moe_router_topk_f32, 128usize),
            ] {
                let ti = ctx.alloc_shared(4 * 4).unwrap();
                let tw = ctx.alloc_shared(4 * 4).unwrap();
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                enc.set_pipeline(pso);
                enc.set_buffer(0, &bs_buf, 0);
                enc.set_buffer(1, &zb_buf, 0);
                enc.set_buffer(2, &ti, 0);
                enc.set_buffer(3, &tw, 0);
                enc.set_bytes(4, &p);
                enc.dispatch_threadgroups((1, 1, 1), (tg, 1, 1));
                enc.end();
                batch.commit_and_wait().unwrap();
                let got = ti.as_slice::<u32>();
                assert_eq!(got[0], 2, "finite winner must be picked first");
                let mut seen = std::collections::HashSet::new();
                for &idx in got {
                    assert!(idx < 16, "expert index out of range: {idx}");
                    assert!(seen.insert(idx), "duplicate expert index {idx} in {got:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "Hardware M4 Max kernel breakdown benchmark for Inkling-2-Mini-4bit"]
    fn bench_inkling2_kernel_breakdown() {
        use crate::quant::QuantPipelines;

        let ctx = MetalContext::new().expect("Metal device required");
        let pipe = Inkling2Pipelines::new(&ctx).unwrap();
        let qpipe = QuantPipelines::new(&ctx).unwrap();

        #[derive(Clone, Copy)]
        enum FillKind {
            RawNibbles,
            Fp8OrE8m0,
            Bf16Finite,
            F32Small,
        }

        // Fill StorageModePrivate buffers with incompressible SplitMix64 high-entropy bytes
        // (defeats Apple Silicon hardware zero-page compression and keeps values strictly finite).
        let alloc_private_filled = |len_bytes: usize, seed: u64, kind: FillKind| -> MetalBuffer {
            let tile_bytes = len_bytes.clamp(4096, 16 * 1024 * 1024);
            let mut tile = vec![0u8; tile_bytes];
            let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut next_u64 = || -> u64 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            match kind {
                FillKind::RawNibbles => {
                    for chunk in tile.as_chunks_mut::<8>().0 {
                        *chunk = next_u64().to_le_bytes();
                    }
                }
                FillKind::Fp8OrE8m0 => {
                    for chunk in tile.as_chunks_mut::<8>().0 {
                        // Clear top bit of exponent/mantissa combo so neither FP8 NaN (0x7F/0xFF)
                        // nor E8M0 NaN (0xFF) or zero-underflow occurs.
                        let v = (next_u64() & 0x3F3F_3F3F_3F3F_3F3F) | 0x2020_2020_2020_2020;
                        *chunk = v.to_le_bytes();
                    }
                }
                FillKind::Bf16Finite => {
                    for pair in tile.as_chunks_mut::<2>().0 {
                        let r = next_u64();
                        pair[0] = (r & 0xFF) as u8;
                        // BF16 high byte: sign bit varied, exponent in 0x7A..0x7E (~0.03..0.5)
                        pair[1] = (((r >> 8) as u8) & 0x83) | 0x3C;
                    }
                }
                FillKind::F32Small => {
                    for slot in tile.as_chunks_mut::<4>().0 {
                        let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                        let val = (u * 2.0 - 1.0) * 0.25;
                        *slot = val.to_le_bytes();
                    }
                }
            }
            let src = ctx.buffer_from_bytes(&tile).unwrap();
            let dst = ctx.alloc_private(len_bytes).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let mut off = 0usize;
            while off < len_bytes {
                let n = (len_bytes - off).min(tile_bytes);
                batch.blit_copy(&src, 0, &dst, off, n).unwrap();
                off += n;
            }
            batch.commit_and_wait().unwrap();
            dst
        };

        let hidden = 2304usize;
        let inter = 1152usize;
        let n_experts = 128usize;
        let top_k = 8usize;
        let n_heads = 24usize;
        let n_kv = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let rank = 64usize;
        let vocab = 200058usize;
        let eps = 1e-6f32;
        let slc_cold_bytes = 200usize * 1024 * 1024; // >= 4x M4 Max 48 MiB SLC

        let nvfp4 = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };
        let mxfp8 = QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 32,
            scale_dtype: ScaleDtype::U8,
        };
        let affine4 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };

        // Cold-DRAM rings (>= 200 MiB per ring) filled with incompressible SplitMix64 bytes.
        let nv_gu_w_one = n_experts * 2 * inter * nvfp4.weight_row_bytes(hidden);
        let nv_gu_s_one = n_experts * 2 * inter * nvfp4.scales_row_bytes(hidden);
        let nv_gu_copies = slc_cold_bytes.div_ceil(nv_gu_w_one + nv_gu_s_one).max(2);
        let nv_gu_w = alloc_private_filled(nv_gu_copies * nv_gu_w_one, 101, FillKind::RawNibbles);
        let nv_gu_s = alloc_private_filled(nv_gu_copies * nv_gu_s_one, 102, FillKind::Fp8OrE8m0);

        let nv_dn_w_one = n_experts * hidden * nvfp4.weight_row_bytes(inter);
        let nv_dn_s_one = n_experts * hidden * nvfp4.scales_row_bytes(inter);
        let nv_dn_copies = slc_cold_bytes.div_ceil(nv_dn_w_one + nv_dn_s_one).max(3);
        let nv_dn_w = alloc_private_filled(nv_dn_copies * nv_dn_w_one, 103, FillKind::RawNibbles);
        let nv_dn_s = alloc_private_filled(nv_dn_copies * nv_dn_s_one, 104, FillKind::Fp8OrE8m0);

        let mx_gu_w_one = n_experts * 2 * inter * mxfp8.weight_row_bytes(hidden);
        let mx_gu_s_one = n_experts * 2 * inter * mxfp8.scales_row_bytes(hidden);
        let mx_gu_w = alloc_private_filled(mx_gu_w_one, 105, FillKind::Fp8OrE8m0);
        let mx_gu_s = alloc_private_filled(mx_gu_s_one, 106, FillKind::Fp8OrE8m0);

        let mx_dn_w_one = n_experts * hidden * mxfp8.weight_row_bytes(inter);
        let mx_dn_s_one = n_experts * hidden * mxfp8.scales_row_bytes(inter);
        let mx_dn_copies = slc_cold_bytes.div_ceil(mx_dn_w_one + mx_dn_s_one).max(2);
        let mx_dn_w = alloc_private_filled(mx_dn_copies * mx_dn_w_one, 107, FillKind::Fp8OrE8m0);
        let mx_dn_s = alloc_private_filled(mx_dn_copies * mx_dn_s_one, 108, FillKind::Fp8OrE8m0);
        let ws2_buf = ctx.buffer_from_slice(&vec![0.5f32; n_experts]).unwrap();

        let qkv_rows = 3072 + 384 + 3072 + 24 + 1024 + 1024;
        let qkv_w_one = qkv_rows * affine4.weight_row_bytes(hidden);
        let qkv_s_one = qkv_rows * affine4.scales_row_bytes(hidden);
        let qkv_b_one = qkv_rows * affine4.biases_row_bytes(hidden);
        let n_qkv_copies = slc_cold_bytes.div_ceil(qkv_w_one + qkv_s_one + qkv_b_one);
        let qkv_w = alloc_private_filled(n_qkv_copies * qkv_w_one, 109, FillKind::RawNibbles);
        let qkv_s = alloc_private_filled(n_qkv_copies * qkv_s_one, 110, FillKind::Bf16Finite);
        let qkv_b = alloc_private_filled(n_qkv_copies * qkv_b_one, 111, FillKind::Bf16Finite);

        let o_w_one = hidden * affine4.weight_row_bytes(3072);
        let o_s_one = hidden * affine4.scales_row_bytes(3072);
        let o_b_one = hidden * affine4.biases_row_bytes(3072);
        let n_o_copies = slc_cold_bytes.div_ceil(o_w_one + o_s_one + o_b_one);
        let o_w = alloc_private_filled(n_o_copies * o_w_one, 112, FillKind::RawNibbles);
        let o_s = alloc_private_filled(n_o_copies * o_s_one, 113, FillKind::Bf16Finite);
        let o_b = alloc_private_filled(n_o_copies * o_b_one, 114, FillKind::Bf16Finite);

        let lm_w = alloc_private_filled(
            vocab * affine4.weight_row_bytes(hidden),
            115,
            FillKind::RawNibbles,
        );
        let lm_s = alloc_private_filled(
            vocab * affine4.scales_row_bytes(hidden),
            116,
            FillKind::Bf16Finite,
        );
        let lm_b = alloc_private_filled(
            vocab * affine4.biases_row_bytes(hidden),
            117,
            FillKind::Bf16Finite,
        );
        let lm_scratch = ctx
            .alloc_private(QuantPipelines::lm_head_scratch_bytes(vocab))
            .unwrap();
        let lm_out = ctx.alloc_shared(64).unwrap();

        let ctl3_down_one = 3 * rank * 2 * hidden * 2;
        let ctl3_fg_one = 3 * hidden * rank * 2;
        let n_ctl_copies = slc_cold_bytes.div_ceil(ctl3_down_one + 2 * ctl3_fg_one);
        let ctl3_down =
            alloc_private_filled(n_ctl_copies * ctl3_down_one, 118, FillKind::Bf16Finite);
        let ctl3_f = alloc_private_filled(n_ctl_copies * ctl3_fg_one, 119, FillKind::Bf16Finite);
        let ctl3_g = alloc_private_filled(n_ctl_copies * ctl3_fg_one, 120, FillKind::Bf16Finite);

        let router_w_one = n_experts * hidden * 2;
        let n_router_copies = slc_cold_bytes.div_ceil(router_w_one);
        let router_w =
            alloc_private_filled(n_router_copies * router_w_one, 121, FillKind::Bf16Finite);
        let router_bias = ctx
            .buffer_from_slice(&det_vec(n_experts, 122, 0.1))
            .unwrap();

        // Activations & caches (filled with non-zero finite values so outputs are live & verifiable)
        let x_buf = alloc_private_filled(4 * hidden * 4, 123, FillKind::F32Small);
        let blocks_buf = alloc_private_filled(6 * hidden * 4, 124, FillKind::F32Small);
        let bank_buf = alloc_private_filled(2 * hidden * 4, 125, FillKind::F32Small);
        let mq_buf = alloc_private_filled(4 * hidden * 4, 126, FillKind::F32Small);
        let msg_buf = alloc_private_filled(4 * hidden * 4, 127, FillKind::F32Small);
        let nmsg_buf = alloc_private_filled(4 * hidden * 4, 128, FillKind::F32Small);
        let mixed_buf = alloc_private_filled(3 * hidden * 4, 129, FillKind::F32Small);
        let nmixed_buf = alloc_private_filled(3 * hidden * 4, 130, FillKind::F32Small);
        let ctl_h_buf = alloc_private_filled(3 * rank * 4, 131, FillKind::F32Small);
        let ctl_out_buf = alloc_private_filled(3 * hidden * 4, 132, FillKind::F32Small);
        let ln_w = alloc_private_filled(3 * hidden * 2, 133, FillKind::Bf16Finite);
        let qkv_out = alloc_private_filled(16384 * 4, 134, FillKind::F32Small);
        let attn_out = alloc_private_filled(3072 * 4, 135, FillKind::F32Small);
        let o_out = ctx.alloc_shared(hidden * 4).unwrap();
        let conv_w = alloc_private_filled(hidden * 4 * 2, 136, FillKind::Bf16Finite);
        let conv_st = alloc_private_filled(3 * hidden * 4, 137, FillKind::F32Small);
        let q_scale = alloc_private_filled(3072 * 2, 138, FillKind::Bf16Finite);
        let rel_scale = alloc_private_filled(384 * 2, 139, FillKind::Bf16Finite);
        let rel_proj_t = alloc_private_filled(rel_extent * d_rel * 2, 140, FillKind::Bf16Finite);
        let k_cache = alloc_private_filled(n_kv * 2048 * hd * 2, 141, FillKind::Bf16Finite);
        let v_cache = alloc_private_filled(n_kv * 2048 * hd * 2, 142, FillKind::Bf16Finite);
        let scores_buf = alloc_private_filled(n_experts * 4, 143, FillKind::F32Small);
        let topk_w_buf = ctx.buffer_from_slice(&vec![1.0f32; 48 * top_k]).unwrap();
        let mut topk_idx_host = vec![0u32; 48 * top_k];
        for v in 0..48 {
            for k in 0..top_k {
                topk_idx_host[v * top_k + k] = ((v * 11 + k * 17) % n_experts) as u32;
            }
        }
        let topk_idx_buf = ctx.buffer_from_slice(&topk_idx_host).unwrap();
        let moe_act = alloc_private_filled(top_k * inter * 4, 144, FillKind::F32Small);

        let time_op = |name: &str,
                       count: usize,
                       total_bytes: u64,
                       f: &dyn Fn(&ComputeEncoder, usize)| {
            // Warmup 2 rounds
            for _ in 0..2 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for i in 0..count {
                    f(&enc, i);
                }
                enc.end();
                batch.commit_and_wait().unwrap();
            }
            let mut times = Vec::with_capacity(9);
            for _ in 0..9 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for i in 0..count {
                    f(&enc, i);
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                times.push(t.gpu_ms);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med_ms = times[times.len() / 2];
            let per_us = (med_ms * 1000.0) / count as f64;
            let gbs = if total_bytes > 0 {
                (total_bytes as f64 / 1e9) / (med_ms / 1e3)
            } else {
                0.0
            };
            println!(
                "  {name:<28} x{count:<3}  total={med_ms:6.3} ms  each={per_us:6.1} us  bw={gbs:5.1} GB/s  ({:.1} MB)",
                total_bytes as f64 / 1e6
            );
            med_ms
        };

        println!(
            "\n=== Inkling-2-Mini-4bit M4 Max Kernel Breakdown (1 decode token, cold SplitMix64 DRAM >= 200 MiB) ==="
        );
        let mut sum_ms = 0.0;
        let mut sum_bytes = 0u64;

        let nv_gu_bytes = 44u64
            * (top_k
                * 2
                * inter
                * (nvfp4.weight_row_bytes(hidden) + nvfp4.scales_row_bytes(hidden)))
                as u64;
        sum_bytes += nv_gu_bytes;
        sum_ms += time_op("moe_gate_up_nvfp4", 44, nv_gu_bytes, &|enc, i| {
            let slot = i % nv_gu_copies;
            pipe.encode_moe_gate_up_quant(
                enc,
                nvfp4,
                &nv_gu_w,
                slot * nv_gu_w_one,
                &nv_gu_s,
                slot * nv_gu_s_one,
                None,
                Some((&ws2_buf, 0)),
                Some((&ws2_buf, 0)),
                &x_buf,
                0,
                &topk_idx_buf,
                i * top_k * 4,
                &moe_act,
                0,
                1,
                top_k,
                inter,
                hidden,
                4.0,
                25.0,
            );
        });

        let nv_dn_bytes = 44u64
            * (top_k * hidden * (nvfp4.weight_row_bytes(inter) + nvfp4.scales_row_bytes(inter)))
                as u64;
        sum_bytes += nv_dn_bytes;
        sum_ms += time_op("moe_down_sconv_nvfp4", 44, nv_dn_bytes, &|enc, i| {
            let slot = i % nv_dn_copies;
            pipe.encode_moe_down_combine_sconv_quant(
                enc,
                nvfp4,
                &nv_dn_w,
                slot * nv_dn_w_one,
                &nv_dn_s,
                slot * nv_dn_s_one,
                None,
                Some((&ws2_buf, 0)),
                &moe_act,
                0,
                &topk_idx_buf,
                i * top_k * 4,
                &topk_w_buf,
                i * top_k * 4,
                &o_out,
                0,
                &conv_w,
                0,
                &x_buf,
                0,
                &conv_st,
                0,
                &blocks_buf,
                0,
                top_k,
                hidden,
                inter,
                0,
            );
        });

        let mx_gu_bytes = 4u64
            * (top_k
                * 2
                * inter
                * (mxfp8.weight_row_bytes(hidden) + mxfp8.scales_row_bytes(hidden)))
                as u64;
        sum_bytes += mx_gu_bytes;
        sum_ms += time_op("moe_gate_up_mxfp8", 4, mx_gu_bytes, &|enc, i| {
            pipe.encode_moe_gate_up_quant(
                enc,
                mxfp8,
                &mx_gu_w,
                0,
                &mx_gu_s,
                0,
                None,
                None,
                None,
                &x_buf,
                0,
                &topk_idx_buf,
                i * top_k * 4,
                &moe_act,
                0,
                1,
                top_k,
                inter,
                hidden,
                4.0,
                25.0,
            );
        });

        let mx_dn_bytes = 4u64
            * (top_k * hidden * (mxfp8.weight_row_bytes(inter) + mxfp8.scales_row_bytes(inter)))
                as u64;
        sum_bytes += mx_dn_bytes;
        sum_ms += time_op("moe_down_sconv_mxfp8", 4, mx_dn_bytes, &|enc, i| {
            let slot = i % mx_dn_copies;
            pipe.encode_moe_down_combine_sconv_quant(
                enc,
                mxfp8,
                &mx_dn_w,
                slot * mx_dn_w_one,
                &mx_dn_s,
                slot * mx_dn_s_one,
                None,
                None,
                &moe_act,
                0,
                &topk_idx_buf,
                i * top_k * 4,
                &topk_w_buf,
                i * top_k * 4,
                &o_out,
                0,
                &conv_w,
                0,
                &x_buf,
                0,
                &conv_st,
                0,
                &blocks_buf,
                0,
                top_k,
                hidden,
                inter,
                0,
            );
        });

        let qkv_bytes = 48u64 * (qkv_w_one + qkv_s_one + qkv_b_one) as u64;
        sum_bytes += qkv_bytes;
        sum_ms += time_op("qmv_multi3_affine4", 48, qkv_bytes, &|enc, i| {
            let slot = i % n_qkv_copies;
            pipe.encode_qmv_multi3_affine4(
                enc,
                affine4,
                &qkv_w,
                slot * qkv_w_one,
                &qkv_s,
                slot * qkv_s_one,
                &qkv_b,
                slot * qkv_b_one,
                &x_buf,
                0,
                &x_buf,
                hidden * 4,
                &x_buf,
                2 * hidden * 4,
                &qkv_out,
                0,
                3072 + 384 + 3072 + 24,
                1024,
                1024,
                hidden,
            );
        });

        let o_bytes = 48u64 * (o_w_one + o_s_one + o_b_one) as u64;
        sum_bytes += o_bytes;
        sum_ms += time_op("o_proj_sconv_affine4", 48, o_bytes, &|enc, i| {
            let slot = i % n_o_copies;
            pipe.encode_o_proj_sconv_affine4(
                enc,
                affine4,
                &o_w,
                slot * o_w_one,
                &o_s,
                slot * o_s_one,
                &o_b,
                slot * o_b_one,
                &attn_out,
                0,
                &conv_w,
                0,
                &x_buf,
                0,
                &conv_st,
                0,
                &o_out,
                0,
                &blocks_buf,
                0,
                hidden,
                3072,
                true,
                0,
            );
        });

        let lm_bytes = (vocab
            * (affine4.weight_row_bytes(hidden)
                + affine4.scales_row_bytes(hidden)
                + affine4.biases_row_bytes(hidden))) as u64;
        sum_bytes += lm_bytes;
        sum_ms += time_op("lm_head_quant_softcap", 1, lm_bytes, &|enc, _| {
            qpipe.encode_lm_head_quant_softcap(
                enc,
                affine4,
                &lm_w,
                0,
                &lm_s,
                0,
                Some((&lm_b, 0)),
                &x_buf,
                0,
                &lm_scratch,
                0,
                &lm_out,
                0,
                vocab,
                hidden,
                30.0,
            );
        });

        let ctl3_bytes = 24u64 * (ctl3_down_one + 2 * ctl3_fg_one) as u64;
        sum_bytes += ctl3_bytes;
        sum_ms += time_op("ctl3_down+apply+rms3", 24, ctl3_bytes, &|enc, i| {
            let slot = i % n_ctl_copies;
            pipe.encode_ctl_down_bf16(
                enc,
                &nmixed_buf,
                0,
                &nmsg_buf,
                0,
                &ctl3_down,
                slot * ctl3_down_one,
                &ctl_h_buf,
                0,
                3,
                1,
                rank,
                hidden,
                false,
                0,
            );
            pipe.encode_ctl_apply_bf16(
                enc,
                &mixed_buf,
                0,
                &msg_buf,
                0,
                &ctl_h_buf,
                0,
                &ctl3_f,
                slot * ctl3_fg_one,
                &ctl3_g,
                slot * ctl3_fg_one,
                &ctl_out_buf,
                0,
                3,
                1,
                rank,
                hidden,
                false,
                0,
            );
            pipe.encode_rmsnorm_multi_bf16(
                enc,
                &ctl_out_buf,
                0,
                &ln_w,
                0,
                &x_buf,
                0,
                3,
                1,
                hidden,
                eps,
                false,
            );
        });

        let ctl1_bytes = 24u64 * ((ctl3_down_one + 2 * ctl3_fg_one) / 3) as u64;
        sum_bytes += ctl1_bytes;
        sum_ms += time_op("ctl1_down+apply+rms1", 24, ctl1_bytes, &|enc, i| {
            let slot = i % n_ctl_copies;
            pipe.encode_ctl_down_bf16(
                enc,
                &nmixed_buf,
                0,
                &nmsg_buf,
                0,
                &ctl3_down,
                slot * ctl3_down_one,
                &ctl_h_buf,
                0,
                1,
                1,
                rank,
                hidden,
                true,
                3,
            );
            pipe.encode_ctl_apply_bf16(
                enc,
                &mixed_buf,
                0,
                &msg_buf,
                0,
                &ctl_h_buf,
                0,
                &ctl3_f,
                slot * ctl3_fg_one,
                &ctl3_g,
                slot * ctl3_fg_one,
                &ctl_out_buf,
                0,
                1,
                1,
                rank,
                hidden,
                true,
                3,
            );
            pipe.encode_rmsnorm_multi_bf16(
                enc,
                &ctl_out_buf,
                0,
                &ln_w,
                0,
                &x_buf,
                0,
                1,
                1,
                hidden,
                eps,
                true,
            );
        });

        let router_bytes = 48u64 * router_w_one as u64;
        sum_bytes += router_bytes;
        sum_ms += time_op("moe_router_gemv+topk", 48, router_bytes, &|enc, i| {
            let slot = i % n_router_copies;
            pipe.encode_moe_route(
                enc,
                &router_w,
                slot * router_w_one,
                &router_bias,
                0,
                &x_buf,
                0,
                &scores_buf,
                0,
                &topk_idx_buf,
                0,
                &topk_w_buf,
                0,
                1,
                n_experts,
                hidden,
                top_k,
                8.0,
            );
        });

        sum_ms += time_op("attn_res (72 standalone)", 72, 0, &|enc, _| {
            pipe.encode_attn_res(
                enc,
                &blocks_buf,
                0,
                &x_buf,
                0,
                &mq_buf,
                0,
                &ln_w,
                0,
                &mixed_buf,
                0,
                &nmixed_buf,
                0,
                2,
                1,
                1,
                hidden,
                hidden,
                eps,
                true,
                1,
                true,
            );
        });

        sum_ms += time_op("bank_mix_attn_res (24)", 24, 0, &|enc, _| {
            pipe.encode_bank_mix_attn_res(
                enc,
                &bank_buf,
                0,
                &mq_buf,
                0,
                &msg_buf,
                0,
                &nmsg_buf,
                0,
                &blocks_buf,
                0,
                &x_buf,
                0,
                &mq_buf,
                0,
                &ln_w,
                0,
                &mixed_buf,
                0,
                &nmixed_buf,
                0,
                2,
                4,
                2,
                3,
                1,
                hidden,
                hidden,
                eps,
                true,
                2,
                false,
            );
        });

        sum_ms += time_op("attn_prep_kv_bf16", 48, 0, &|enc, _| {
            pipe.encode_attn_prep_kv(
                enc, true, &qkv_out, 0, &q_scale, 0, &rel_scale, 0, &conv_w, 0, &conv_w, 0,
                &conv_st, 0, &conv_st, 0, &k_cache, 0, &v_cache, 0, 1, 64, n_heads, n_kv, hd,
                d_rel, 2048, 2047, false, true, 6552, 7576, 3072, 0, 0, 22.627, 8.0, eps, 0.0,
                8192.0,
            );
        });

        sum_ms += time_op("sdpa_gated_bf16 (ctx=96)", 48, 0, &|enc, _| {
            pipe.encode_sdpa_gated(
                enc,
                true,
                &qkv_out,
                0,
                &qkv_out,
                3072 * 4,
                &qkv_out,
                3456 * 4,
                &qkv_out,
                6528 * 4,
                &rel_proj_t,
                0,
                &k_cache,
                0,
                &v_cache,
                0,
                &attn_out,
                0,
                1,
                95,
                n_heads,
                n_kv,
                hd,
                d_rel,
                rel_extent,
                1024,
                2048,
                2047,
            );
        });

        // Verify live non-zero finite outputs so the GPU work cannot be dead-code eliminated.
        let lm_res = lm_out.as_slice::<crate::mlp_head::LmHeadResult>()[0];
        let o_sum: f64 = o_out
            .as_slice::<f32>()
            .iter()
            .map(|&v| (v as f64).abs())
            .sum();
        assert!(lm_res.max_logit.is_finite() && lm_res.logsumexp.is_finite());
        assert!(
            o_sum.is_finite() && o_sum > 0.0,
            "o_out checksum must be finite non-zero"
        );

        println!(
            "  ------------------------------------------------------------------------------\n  SUM = {sum_ms:.3} ms/tok ({:.1} tok/s), accounted bytes = {:.3} GB ({:.1} GB/s), o_sum={o_sum:.3e}, lm_arg={}",
            1000.0 / sum_ms,
            sum_bytes as f64 / 1e9,
            (sum_bytes as f64 / 1e9) / (sum_ms / 1e3),
            lm_res.argmax_idx
        );
    }
}
