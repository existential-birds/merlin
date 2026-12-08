//! MLP, embedding gather, BF16 GEMM (prefill), decode BF16 GEMV variants,
//! fused residual_add+RMSNorm, fused row-interleaved gate+up+SwiGLU GEMV,
//! fused lm_head + logsumexp, and zero-logit-buffer FlashSampling (Gumbel-Max).

use half::bf16;

use crate::{ComputeEncoder, ComputePipeline, GpuTiming, MetalBuffer, MetalContext, MetalError};

/// Output row tile height (M-dimension) per threadgroup in `gemm_bf16_f32*`.
pub const GEMM_BM: usize = 32;

/// Output column tile width (N-dimension) per threadgroup in `gemm_bf16_f32` (`BN=64`).
pub const GEMM_BN: usize = 64;

/// High-occupancy output column tile width (N-dimension) per threadgroup in `gemm_bf16_f32_bn32`.
pub const GEMM_BN32: usize = 32;

/// Inner K-tile depth per threadgroup iteration in `gemm_bf16_f32*` (64 BF16 = 128 B cache line).
pub const GEMM_BK: usize = 64;

/// Number of vocabulary rows processed per threadgroup in `lm_head_bf16_block_stats`.
pub const LM_HEAD_ROWS_PER_TG: usize = 128;

/// Number of vocabulary rows processed per threadgroup in `lm_head_bf16_flash_gumbel_block`.
pub const FLASH_GUMBEL_ROWS_PER_TG: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedGatherParams {
    vocab_size: u32,
    hidden_size: u32,
    seq_len: u32,
    table_byte_rem: u32,
    out_byte_rem: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBf16Params {
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBf16SwigluParams {
    rows: u32,
    inter: u32,
    in_dim: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBf16Split4Params {
    rows: u32,
    in_dim: u32,
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElementwiseParams {
    count: u32,
    aligned16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResidualAddRmsNormParams {
    cols: u32,
    eps: f32,
    add_one: u32,
    aligned16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvSwigluParams {
    inter_dim: u32,
    in_dim: u32,
    align_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvFastParams {
    rows: u32,
    cols: u32,
    align_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LmHeadParams {
    vocab_size: u32,
    hidden_size: u32,
    align_mode: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlashGumbelParams {
    vocab_size: u32,
    hidden_size: u32,
    align_mode: u32,
    temperature: f32,
    seed_lo: u32,
    seed_hi: u32,
    step_lo: u32,
    step_hi: u32,
    softcap: f32,
    _pad: u32,
}

/// Per-threadgroup online summary emitted by `lm_head_bf16_block_stats` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LmHeadBlockStat {
    pub max_val: f32,
    pub sum_exp: f32,
    pub argmax_idx: u32,
    pub _pad: u32,
}

/// Final fused `lm_head` reduction output emitted by `lm_head_reduce_stats` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LmHeadResult {
    pub argmax_idx: u32,
    pub max_logit: f32,
    pub logsumexp: f32,
    pub _pad: u32,
}

/// Per-threadgroup `(max_score, argmax_idx)` summary emitted by
/// `lm_head_bf16_flash_gumbel_block` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlashGumbelBlockStat {
    pub max_score: f32,
    pub argmax_idx: u32,
}

/// Interleave `gate_proj [inter_dim, in_dim]` and `up_proj [inter_dim, in_dim]`
/// row-by-row into `[2 * inter_dim, in_dim]` where row `2*r` is `gate[r, :]`
/// and row `2*r + 1` is `up[r, :]`, for `encode_gemv_bf16_swiglu`.
pub fn interleave_gate_up_bf16(
    gate: &[bf16],
    up: &[bf16],
    inter_dim: usize,
    in_dim: usize,
) -> Result<Vec<bf16>, MetalError> {
    let expected = inter_dim
        .checked_mul(in_dim)
        .ok_or_else(|| MetalError::Shape("interleave_gate_up_bf16 size overflow".into()))?;
    if gate.len() != expected || up.len() != expected {
        return Err(MetalError::Shape(format!(
            "interleave_gate_up_bf16 shape mismatch: gate={}, up={}, inter={inter_dim}, in={in_dim}",
            gate.len(),
            up.len()
        )));
    }
    let mut out = vec![bf16::ZERO; expected * 2];
    for r in 0..inter_dim {
        let src_start = r * in_dim;
        let dst_gate = (2 * r) * in_dim;
        let dst_up = dst_gate + in_dim;
        out[dst_gate..dst_gate + in_dim].copy_from_slice(&gate[src_start..src_start + in_dim]);
        out[dst_up..dst_up + in_dim].copy_from_slice(&up[src_start..src_start + in_dim]);
    }
    Ok(out)
}

#[inline]
fn gemm_align_flags(w_offset: usize, x_offset: usize, in_dim: usize) -> u32 {
    let x_vec4 = u32::from(x_offset.is_multiple_of(16) && in_dim.is_multiple_of(4));
    let w_vec4 = u32::from(w_offset.is_multiple_of(8) && in_dim.is_multiple_of(4));
    let w_vec8 = u32::from(w_offset.is_multiple_of(16) && in_dim.is_multiple_of(8));
    x_vec4 | (w_vec4 << 1) | (w_vec8 << 2)
}

#[inline]
fn gemv_align_mode(w_offset: usize, x_offset: usize, cols: usize, allow_vec8: bool) -> u32 {
    if allow_vec8
        && w_offset.is_multiple_of(16)
        && x_offset.is_multiple_of(16)
        && cols.is_multiple_of(8)
    {
        2
    } else if w_offset.is_multiple_of(8) && x_offset.is_multiple_of(16) && cols.is_multiple_of(4) {
        1
    } else {
        0
    }
}

/// Compiled Metal compute pipelines for embedding gather, BF16 prefill GEMM,
/// decode BF16 GEMV variants, SwiGLU, residual add, fused residual_add+RMSNorm,
/// fused row-interleaved gate+up+SwiGLU GEMV, fused `lm_head` + online `logsumexp`,
/// and zero-logit-buffer FlashSampling (Gumbel-Max).
pub struct MlpHeadPipelines {
    embed_gather_bf16_pso: ComputePipeline,
    gemm_bf16_f32_pso: ComputePipeline,
    gemm_bf16_f32_bn32_pso: ComputePipeline,
    gemm_bf16_f32_swiglu_interleaved_pso: ComputePipeline,
    gemm_bf16_f32_split4_pso: ComputePipeline,
    gemm_bf16_f32_split4_bn32_pso: ComputePipeline,
    swiglu_f32_pso: ComputePipeline,
    swiglu_interleaved_f32_pso: ComputePipeline,
    residual_add_f32_pso: ComputePipeline,
    residual_add_rmsnorm_f32_pso: ComputePipeline,
    gemv_bf16_swiglu_pso: ComputePipeline,
    gemv_bf16_2row_pso: ComputePipeline,
    gemv_bf16_uint4_2row_pso: ComputePipeline,
    gemv_bf16_4row_pso: ComputePipeline,
    gemv_bf16_uint4_4row_pso: ComputePipeline,
    lm_head_bf16_block_stats_pso: ComputePipeline,
    lm_head_reduce_stats_pso: ComputePipeline,
    lm_head_flash_gumbel_block_pso: ComputePipeline,
    lm_head_flash_gumbel_reduce_pso: ComputePipeline,
}

impl MlpHeadPipelines {
    /// Compile all MLP, embedding, GEMM, decode GEMV, and fused `lm_head` pipelines
    /// from the embedded metallib.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            embed_gather_bf16_pso: ctx.build_pipeline("embed_gather_bf16")?,
            gemm_bf16_f32_pso: ctx.build_pipeline("gemm_bf16_f32")?,
            gemm_bf16_f32_bn32_pso: ctx.build_pipeline("gemm_bf16_f32_bn32")?,
            gemm_bf16_f32_swiglu_interleaved_pso: ctx
                .build_pipeline("gemm_bf16_f32_swiglu_interleaved")?,
            gemm_bf16_f32_split4_pso: ctx.build_pipeline("gemm_bf16_f32_split4")?,
            gemm_bf16_f32_split4_bn32_pso: ctx.build_pipeline("gemm_bf16_f32_split4_bn32")?,
            swiglu_f32_pso: ctx.build_pipeline("swiglu_f32")?,
            swiglu_interleaved_f32_pso: ctx.build_pipeline("swiglu_interleaved_f32")?,
            residual_add_f32_pso: ctx.build_pipeline("residual_add_f32")?,
            residual_add_rmsnorm_f32_pso: ctx.build_pipeline("residual_add_rmsnorm_f32")?,
            gemv_bf16_swiglu_pso: ctx.build_pipeline("gemv_bf16_swiglu")?,
            gemv_bf16_2row_pso: ctx.build_pipeline("gemv_bf16_2row")?,
            gemv_bf16_uint4_2row_pso: ctx.build_pipeline("gemv_bf16_uint4_2row")?,
            gemv_bf16_4row_pso: ctx.build_pipeline("gemv_bf16_4row")?,
            gemv_bf16_uint4_4row_pso: ctx.build_pipeline("gemv_bf16_uint4_4row")?,
            lm_head_bf16_block_stats_pso: ctx.build_pipeline("lm_head_bf16_block_stats")?,
            lm_head_reduce_stats_pso: ctx.build_pipeline("lm_head_reduce_stats")?,
            lm_head_flash_gumbel_block_pso: ctx
                .build_pipeline("lm_head_bf16_flash_gumbel_block")?,
            lm_head_flash_gumbel_reduce_pso: ctx.build_pipeline("lm_head_flash_gumbel_reduce")?,
        })
    }

    /// Number of `LmHeadBlockStat` scratch entries required for `vocab_size`.
    #[inline]
    pub fn lm_head_scratch_blocks(vocab_size: usize) -> usize {
        vocab_size.div_ceil(LM_HEAD_ROWS_PER_TG)
    }

    /// Scratch buffer size in bytes required for `encode_lm_head_fused_argmax_lse`.
    #[inline]
    pub fn lm_head_scratch_bytes(vocab_size: usize) -> usize {
        Self::lm_head_scratch_blocks(vocab_size) * std::mem::size_of::<LmHeadBlockStat>()
    }

    /// Number of `FlashGumbelBlockStat` scratch entries required for `vocab_size`.
    #[inline]
    pub fn flash_gumbel_scratch_blocks(vocab_size: usize) -> usize {
        vocab_size.div_ceil(FLASH_GUMBEL_ROWS_PER_TG)
    }

    /// Scratch buffer size in bytes required for `encode_lm_head_flash_gumbel_sample`.
    /// For `vocab_size = 248320`, this is only `~61 KiB` (vs `~1 MiB` for materialized logits).
    #[inline]
    pub fn flash_gumbel_scratch_bytes(vocab_size: usize) -> usize {
        Self::flash_gumbel_scratch_blocks(vocab_size) * std::mem::size_of::<FlashGumbelBlockStat>()
    }

    /// Zero-allocation encode of `embed_gather_bf16`.
    ///
    /// Supports arbitrary byte offsets `table_offset` into zero-copy `mmap` safetensors buffers.
    /// `out_offset` and `token_ids_offset` must be 4-byte aligned.
    /// Out-of-range token IDs (`tok >= vocab_size`) zero-fill their output row.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_gather_bf16(
        &self,
        enc: &ComputeEncoder,
        table: &MetalBuffer,
        table_offset: usize,
        token_ids: &MetalBuffer,
        token_ids_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
    ) {
        if vocab_size == 0 || hidden_size == 0 || seq_len == 0 {
            return;
        }
        debug_assert!(
            token_ids_offset.is_multiple_of(4),
            "embed_gather token_ids_offset must be 4-byte aligned"
        );
        debug_assert!(
            out_offset.is_multiple_of(4),
            "embed_gather out_offset must be 4-byte aligned"
        );

        let table_base = table_offset & !15usize;
        let table_byte_rem = (table_offset - table_base) as u32;
        let out_base = out_offset & !15usize;
        let out_byte_rem = (out_offset - out_base) as u32;

        let params = EmbedGatherParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            seq_len: seq_len as u32,
            table_byte_rem,
            out_byte_rem,
        };

        let vec_chunks = hidden_size.div_ceil(4);
        let tg_x = vec_chunks.min(256);
        let groups_x = vec_chunks.div_ceil(tg_x);

        enc.set_pipeline(&self.embed_gather_bf16_pso);
        enc.set_buffer(0, table, table_base);
        enc.set_buffer(1, token_ids, token_ids_offset);
        enc.set_buffer(2, out, out_base);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((groups_x, seq_len, 1), (tg_x, 1, 1));
    }

    /// Zero-allocation encode of `gemm_bf16_f32` (`BM=32, BN=64, BK=64`, zero-spill mixed-precision
    /// `f32 * bf16 -> f32` MMA): `Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32_bn64(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            w_offset.is_multiple_of(2),
            "gemm_bf16_f32 w_offset must be 2-byte aligned"
        );
        debug_assert!(
            x_offset.is_multiple_of(4),
            "gemm_bf16_f32 x_offset must be 4-byte aligned"
        );
        debug_assert!(
            y_offset.is_multiple_of(4),
            "gemm_bf16_f32 y_offset must be 4-byte aligned"
        );

        let params = GemmBf16Params {
            rows: rows as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            align_flags: gemm_align_flags(w_offset, x_offset, in_dim),
        };

        enc.set_pipeline(&self.gemm_bf16_f32_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups(
            (out_dim.div_ceil(GEMM_BN), rows.div_ceil(GEMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Zero-allocation encode of high-occupancy `gemm_bf16_f32_bn32` (`BM=32, BN=32, BK=64`,
    /// 4 scalar accumulators, 4.6 KiB `Bs`): doubles grid TGs on small `rows` or narrow `out_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32_bn32(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            w_offset.is_multiple_of(2),
            "gemm_bf16_f32_bn32 w_offset must be 2-byte aligned"
        );
        debug_assert!(
            x_offset.is_multiple_of(4),
            "gemm_bf16_f32_bn32 x_offset must be 4-byte aligned"
        );
        debug_assert!(
            y_offset.is_multiple_of(4),
            "gemm_bf16_f32_bn32 y_offset must be 4-byte aligned"
        );

        let params = GemmBf16Params {
            rows: rows as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            align_flags: gemm_align_flags(w_offset, x_offset, in_dim),
        };

        enc.set_pipeline(&self.gemm_bf16_f32_bn32_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups(
            (out_dim.div_ceil(GEMM_BN32), rows.div_ceil(GEMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Zero-allocation encode of multi-row BF16 linear projection:
    /// `Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T`.
    ///
    /// Automatically selects high-occupancy `gemm_bf16_f32_bn32` (`BN=32`) when
    /// `rows <= 64 || out_dim <= 4096` and zero-spill `gemm_bf16_f32` (`BN=64`) otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows <= 64 || out_dim <= 4096 {
            self.encode_gemm_bf16_f32_bn32(
                enc, w, w_offset, x, x_offset, y, y_offset, rows, out_dim, in_dim,
            );
        } else {
            self.encode_gemm_bf16_f32_bn64(
                enc, w, w_offset, x, x_offset, y, y_offset, rows, out_dim, in_dim,
            );
        }
    }

    /// Zero-allocation encode of fused prefill Gate+Up+SwiGLU GEMM on row-interleaved
    /// `w_interleaved [2 * inter, in_dim]`:
    /// `out[r, o] = silu(dot(W[2*o, :], X[r, :])) * dot(W[2*o + 1, :], X[r, :])`.
    ///
    /// Eliminates both the intermediate `gate_up` DRAM buffer and the separate SwiGLU dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_swiglu_interleaved(
        &self,
        enc: &ComputeEncoder,
        w_interleaved: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        rows: usize,
        inter: usize,
        in_dim: usize,
    ) {
        if rows == 0 || inter == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            w_off.is_multiple_of(2),
            "gemm_bf16_f32_swiglu_interleaved w_off must be 2-byte aligned"
        );
        debug_assert!(
            x_off.is_multiple_of(4),
            "gemm_bf16_f32_swiglu_interleaved x_off must be 4-byte aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "gemm_bf16_f32_swiglu_interleaved out_off must be 4-byte aligned"
        );

        let params = GemmBf16SwigluParams {
            rows: rows as u32,
            inter: inter as u32,
            in_dim: in_dim as u32,
            align_flags: gemm_align_flags(w_off, x_off, in_dim),
        };

        enc.set_pipeline(&self.gemm_bf16_f32_swiglu_interleaved_pso);
        enc.set_buffer(0, w_interleaved, w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, out, out_off);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((inter.div_ceil(32), rows.div_ceil(GEMM_BM), 1), (128, 1, 1));
    }

    /// Explicit `BN=64` encoder for `gemm_bf16_f32_split4`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32_split4_bn64(
        &self,
        enc: &ComputeEncoder,
        w_stacked: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        y0: &MetalBuffer,
        y0_off: usize,
        d0: usize,
        y1: &MetalBuffer,
        y1_off: usize,
        d1: usize,
        y2: &MetalBuffer,
        y2_off: usize,
        d2: usize,
        y3: &MetalBuffer,
        y3_off: usize,
        d3: usize,
        rows: usize,
        in_dim: usize,
    ) {
        let total_out = d0 + d1 + d2 + d3;
        if rows == 0 || in_dim == 0 || total_out == 0 {
            return;
        }
        debug_assert!(w_off.is_multiple_of(2), "split4 w_off must be 2B aligned");
        debug_assert!(x_off.is_multiple_of(4), "split4 x_off must be 4B aligned");
        debug_assert!(
            d0 == 0 || y0_off.is_multiple_of(4),
            "split4 y0_off must be 4B aligned"
        );
        debug_assert!(
            d1 == 0 || y1_off.is_multiple_of(4),
            "split4 y1_off must be 4B aligned"
        );
        debug_assert!(
            d2 == 0 || y2_off.is_multiple_of(4),
            "split4 y2_off must be 4B aligned"
        );
        debug_assert!(
            d3 == 0 || y3_off.is_multiple_of(4),
            "split4 y3_off must be 4B aligned"
        );

        let params = GemmBf16Split4Params {
            rows: rows as u32,
            in_dim: in_dim as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
            d3: d3 as u32,
            align_flags: gemm_align_flags(w_off, x_off, in_dim),
            _pad: 0,
        };

        enc.set_pipeline(&self.gemm_bf16_f32_split4_pso);
        enc.set_buffer(0, w_stacked, w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, y0, y0_off);
        enc.set_buffer(3, y1, y1_off);
        enc.set_buffer(4, y2, y2_off);
        enc.set_buffer(5, y3, y3_off);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups(
            (total_out.div_ceil(GEMM_BN), rows.div_ceil(GEMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Explicit `BN=32` encoder for `gemm_bf16_f32_split4_bn32`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32_split4_bn32(
        &self,
        enc: &ComputeEncoder,
        w_stacked: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        y0: &MetalBuffer,
        y0_off: usize,
        d0: usize,
        y1: &MetalBuffer,
        y1_off: usize,
        d1: usize,
        y2: &MetalBuffer,
        y2_off: usize,
        d2: usize,
        y3: &MetalBuffer,
        y3_off: usize,
        d3: usize,
        rows: usize,
        in_dim: usize,
    ) {
        let total_out = d0 + d1 + d2 + d3;
        if rows == 0 || in_dim == 0 || total_out == 0 {
            return;
        }
        debug_assert!(w_off.is_multiple_of(2), "split4 w_off must be 2B aligned");
        debug_assert!(x_off.is_multiple_of(4), "split4 x_off must be 4B aligned");
        debug_assert!(
            d0 == 0 || y0_off.is_multiple_of(4),
            "split4 y0_off must be 4B aligned"
        );
        debug_assert!(
            d1 == 0 || y1_off.is_multiple_of(4),
            "split4 y1_off must be 4B aligned"
        );
        debug_assert!(
            d2 == 0 || y2_off.is_multiple_of(4),
            "split4 y2_off must be 4B aligned"
        );
        debug_assert!(
            d3 == 0 || y3_off.is_multiple_of(4),
            "split4 y3_off must be 4B aligned"
        );

        let params = GemmBf16Split4Params {
            rows: rows as u32,
            in_dim: in_dim as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
            d3: d3 as u32,
            align_flags: gemm_align_flags(w_off, x_off, in_dim),
            _pad: 0,
        };

        enc.set_pipeline(&self.gemm_bf16_f32_split4_bn32_pso);
        enc.set_buffer(0, w_stacked, w_off);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, y0, y0_off);
        enc.set_buffer(3, y1, y1_off);
        enc.set_buffer(4, y2, y2_off);
        enc.set_buffer(5, y3, y3_off);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups(
            (total_out.div_ceil(GEMM_BN32), rows.div_ceil(GEMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Zero-allocation encode of fused 4-way (or 3-way when `d3 == 0`) stacked prefill GEMM:
    /// projects `X [rows, in_dim]` through `w_stacked [d0+d1+d2+d3, in_dim]` in ONE dispatch and
    /// routes columns directly to `y0 [rows, d0]`, `y1 [rows, d1]`, `y2 [rows, d2]`, `y3 [rows, d3]`.
    ///
    /// When `d3 == 0` (e.g., 3-way `qkv_proj`), `y3` is never accessed and callers may pass any
    /// valid dummy buffer. Automatically picks `BN=32` when `total_out <= 4096` and `BN=64` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf16_f32_split4(
        &self,
        enc: &ComputeEncoder,
        w_stacked: &MetalBuffer,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        y0: &MetalBuffer,
        y0_off: usize,
        d0: usize,
        y1: &MetalBuffer,
        y1_off: usize,
        d1: usize,
        y2: &MetalBuffer,
        y2_off: usize,
        d2: usize,
        y3: &MetalBuffer,
        y3_off: usize,
        d3: usize,
        rows: usize,
        in_dim: usize,
    ) {
        let total_out = d0 + d1 + d2 + d3;
        if total_out <= 4096 {
            self.encode_gemm_bf16_f32_split4_bn32(
                enc, w_stacked, w_off, x, x_off, y0, y0_off, d0, y1, y1_off, d1, y2, y2_off, d2,
                y3, y3_off, d3, rows, in_dim,
            );
        } else {
            self.encode_gemm_bf16_f32_split4_bn64(
                enc, w_stacked, w_off, x, x_off, y0, y0_off, d0, y1, y1_off, d1, y2, y2_off, d2,
                y3, y3_off, d3, rows, in_dim,
            );
        }
    }

    /// Variant B: 2 output rows per simdgroup (8 rows/TG) using `bfloat4` loads.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_2row(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(w_offset.is_multiple_of(2), "w_offset must be 2B aligned");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(y_offset.is_multiple_of(4), "y_offset must be 4B aligned");

        let params = GemvFastParams {
            rows: rows as u32,
            cols: cols as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, cols, false),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf16_2row_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// Variant C: 2 output rows per simdgroup (8 rows/TG) loading 128-bit `uint4` (8 BF16 weights)
    /// per instruction and unpacking via integer bit-shifts. Falls back cleanly for unaligned/odd cols.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_uint4_2row(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(w_offset.is_multiple_of(2), "w_offset must be 2B aligned");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(y_offset.is_multiple_of(4), "y_offset must be 4B aligned");

        let params = GemvFastParams {
            rows: rows as u32,
            cols: cols as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, cols, true),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf16_uint4_2row_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// Variant D: 4 output rows per simdgroup (16 rows/TG) using `bfloat4` loads.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_4row(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(w_offset.is_multiple_of(2), "w_offset must be 2B aligned");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(y_offset.is_multiple_of(4), "y_offset must be 4B aligned");

        let params = GemvFastParams {
            rows: rows as u32,
            cols: cols as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, cols, false),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf16_4row_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows.div_ceil(16), 1, 1), (128, 1, 1));
    }

    /// Bonus Variant E: 4 output rows per simdgroup (16 rows/TG) using 128-bit `uint4` loads
    /// and integer bit-shift BF16 unpacking.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_uint4_4row(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(w_offset.is_multiple_of(2), "w_offset must be 2B aligned");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(y_offset.is_multiple_of(4), "y_offset must be 4B aligned");

        let params = GemvFastParams {
            rows: rows as u32,
            cols: cols as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, cols, true),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf16_uint4_4row_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows.div_ceil(16), 1, 1), (128, 1, 1));
    }

    /// Zero-allocation encode of the empirically fastest decode BF16 GEMV variant on M4 Max:
    /// `gemv_bf16_uint4_2row` (2 rows/simdgroup, 128-bit `uint4` loads with integer bit-shift
    /// BF16 unpacking, winning `[9216,2560]` at ~492 GB/s, `[12288,4096]` at ~500-504 GB/s,
    /// and matching peak ~492 GB/s on `[248320,2560]`). Cleanly falls back to `bfloat4` (vec4)
    /// and scalar inside the kernel for unaligned offsets or odd column counts.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_fast(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        self.encode_gemv_bf16_uint4_2row(enc, w, w_offset, x, x_offset, y, y_offset, rows, cols);
    }

    /// Zero-allocation encode of BF16 linear projection that dispatches the fastest verified
    /// decode GEMV variant when `rows == 1` and `gemm_bf16_f32` when `rows > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear_bf16(
        &self,
        _ctx: &MetalContext,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        if rows == 1 {
            self.encode_gemv_bf16_fast(enc, w, w_offset, x, x_offset, y, y_offset, out_dim, in_dim);
        } else {
            self.encode_gemm_bf16_f32(
                enc, w, w_offset, x, x_offset, y, y_offset, rows, out_dim, in_dim,
            );
        }
    }

    /// Zero-allocation encode of `swiglu_f32`: `out[i] = silu(gate[i]) * up[i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_swiglu_f32(
        &self,
        enc: &ComputeEncoder,
        gate: &MetalBuffer,
        gate_offset: usize,
        up: &MetalBuffer,
        up_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let aligned16 = u32::from(
            gate_offset.is_multiple_of(16)
                && up_offset.is_multiple_of(16)
                && out_offset.is_multiple_of(16),
        );
        let params = ElementwiseParams {
            count: count as u32,
            aligned16,
        };
        let chunks = count.div_ceil(4);
        let max_tg = if chunks <= 2048 { 64 } else { 256 };
        let tg = chunks.min(max_tg);
        let groups = chunks.div_ceil(tg);

        enc.set_pipeline(&self.swiglu_f32_pso);
        enc.set_buffer(0, gate, gate_offset);
        enc.set_buffer(1, up, up_offset);
        enc.set_buffer(2, out, out_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((groups, 1, 1), (tg, 1, 1));
    }

    /// Zero-allocation encode of `swiglu_interleaved_f32`:
    /// `out[i] = silu(gate_up[2*i]) * gate_up[2*i + 1]` for `count` outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_swiglu_interleaved_f32(
        &self,
        enc: &ComputeEncoder,
        gate_up: &MetalBuffer,
        gate_up_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let aligned16 =
            u32::from(gate_up_offset.is_multiple_of(16) && out_offset.is_multiple_of(16));
        let params = ElementwiseParams {
            count: count as u32,
            aligned16,
        };
        let chunks = count.div_ceil(4);
        let max_tg = if chunks <= 2048 { 64 } else { 256 };
        let tg = chunks.min(max_tg);
        let groups = chunks.div_ceil(tg);

        enc.set_pipeline(&self.swiglu_interleaved_f32_pso);
        enc.set_buffer(0, gate_up, gate_up_offset);
        enc.set_buffer(1, out, out_offset);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups((groups, 1, 1), (tg, 1, 1));
    }

    /// Zero-allocation encode of in-place `residual_add_f32`: `dst[i] += src[i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_residual_add_f32(
        &self,
        enc: &ComputeEncoder,
        dst: &MetalBuffer,
        dst_offset: usize,
        src: &MetalBuffer,
        src_offset: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let aligned16 = u32::from(dst_offset.is_multiple_of(16) && src_offset.is_multiple_of(16));
        let params = ElementwiseParams {
            count: count as u32,
            aligned16,
        };
        let chunks = count.div_ceil(4);
        let max_tg = if chunks <= 2048 { 64 } else { 256 };
        let tg = chunks.min(max_tg);
        let groups = chunks.div_ceil(tg);

        enc.set_pipeline(&self.residual_add_f32_pso);
        enc.set_buffer(0, dst, dst_offset);
        enc.set_buffer(1, src, src_offset);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups((groups, 1, 1), (tg, 1, 1));
    }

    /// Zero-allocation encode of fused single-pass `residual_add_rmsnorm_f32`:
    /// `h[r, c] += delta[r, c]; norm_out[r, c] = rmsnorm(h[r, :], w[:], eps, add_one)`.
    ///
    /// Keeps `h` in registers for `cols <= 4096` (16B aligned) to avoid re-reading `h` from DRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_residual_add_rmsnorm_f32(
        &self,
        enc: &ComputeEncoder,
        h: &MetalBuffer,
        h_offset: usize,
        delta: &MetalBuffer,
        delta_offset: usize,
        w: &MetalBuffer,
        w_offset: usize,
        norm_out: &MetalBuffer,
        norm_out_offset: usize,
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let aligned16 = u32::from(
            h_offset.is_multiple_of(16)
                && delta_offset.is_multiple_of(16)
                && w_offset.is_multiple_of(16)
                && norm_out_offset.is_multiple_of(16)
                && cols.is_multiple_of(4),
        );
        let params = ResidualAddRmsNormParams {
            cols: cols as u32,
            eps,
            add_one: u32::from(add_one),
            aligned16,
        };
        enc.set_pipeline(&self.residual_add_rmsnorm_f32_pso);
        enc.set_buffer(0, h, h_offset);
        enc.set_buffer(1, delta, delta_offset);
        enc.set_buffer(2, w, w_offset);
        enc.set_buffer(3, norm_out, norm_out_offset);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
    }

    /// Zero-allocation encode of fused row-interleaved decode Gate+Up+SwiGLU GEMV:
    /// `w_interleaved [2 * inter_dim, in_dim]` (row `2*r` = gate, row `2*r+1` = up),
    /// `x [in_dim]` -> `out [inter_dim] = silu(W_gate @ x) * (W_up @ x)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16_swiglu(
        &self,
        enc: &ComputeEncoder,
        w_interleaved: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        inter_dim: usize,
        in_dim: usize,
    ) {
        if inter_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(w_offset.is_multiple_of(2), "w_offset must be 2B aligned");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(
            out_offset.is_multiple_of(4),
            "out_offset must be 4B aligned"
        );

        let params = GemvSwigluParams {
            inter_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, in_dim, true),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf16_swiglu_pso);
        enc.set_buffer(0, w_interleaved, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, out, out_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((inter_dim.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Stage 1 of fused `lm_head`: computes per-threadgroup `(max_val, sum_exp, argmax_idx)`
    /// into `block_stats` (requiring `Self::lm_head_scratch_blocks(vocab_size)` entries).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_bf16_block_stats(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        self.encode_lm_head_bf16_block_stats_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            block_stats,
            block_stats_offset,
            vocab_size,
            hidden_size,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_bf16_block_stats_softcap(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        softcap: f32,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        let align_mode = gemv_align_mode(w_offset, x_offset, hidden_size, true);
        let params = LmHeadParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            align_mode,
            softcap,
        };
        let num_blocks = Self::lm_head_scratch_blocks(vocab_size);

        enc.set_pipeline(&self.lm_head_bf16_block_stats_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, block_stats, block_stats_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (128, 1, 1));
    }

    /// Stage 2 of fused `lm_head`: reduces `num_blocks` `LmHeadBlockStat` entries into a single
    /// 16-byte `LmHeadResult { argmax_idx, max_logit, logsumexp }`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_reduce_stats(
        &self,
        enc: &ComputeEncoder,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        result: &MetalBuffer,
        result_offset: usize,
        num_blocks: usize,
    ) {
        if num_blocks == 0 {
            return;
        }
        let n_blocks = num_blocks as u32;
        enc.set_pipeline(&self.lm_head_reduce_stats_pso);
        enc.set_buffer(0, block_stats, block_stats_offset);
        enc.set_buffer(1, result, result_offset);
        enc.set_bytes(2, &n_blocks);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Zero-allocation encode of the complete fused BF16 `lm_head` + online `logsumexp` + `argmax`
    /// without materializing a vocabulary-sized logit buffer.
    ///
    /// `scratch_stats` must have at least `Self::lm_head_scratch_bytes(vocab_size)` bytes available
    /// from `scratch_stats_offset`. `result` must have at least 16 bytes (`size_of::<LmHeadResult>()`)
    /// available from `result_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_fused_argmax_lse(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_offset: usize,
        result: &MetalBuffer,
        result_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        self.encode_lm_head_fused_argmax_lse_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            scratch_stats,
            scratch_stats_offset,
            result,
            result_offset,
            vocab_size,
            hidden_size,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_fused_argmax_lse_softcap(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_offset: usize,
        result: &MetalBuffer,
        result_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        softcap: f32,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        let num_blocks = Self::lm_head_scratch_blocks(vocab_size);
        self.encode_lm_head_bf16_block_stats_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            scratch_stats,
            scratch_stats_offset,
            vocab_size,
            hidden_size,
            softcap,
        );
        self.encode_lm_head_reduce_stats(
            enc,
            scratch_stats,
            scratch_stats_offset,
            result,
            result_offset,
            num_blocks,
        );
    }

    /// Stage 1 of zero-logit-buffer FlashSampling (Gumbel-Max, arXiv:2603.15854):
    /// computes `W_lm_head @ x / temperature + Gumbel(0, 1)` in registers per vocab row
    /// and writes one 8-byte `FlashGumbelBlockStat` per 32-row threadgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_flash_gumbel_block(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) {
        self.encode_lm_head_flash_gumbel_block_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            block_stats,
            block_stats_offset,
            vocab_size,
            hidden_size,
            temperature,
            seed,
            step,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_flash_gumbel_block_softcap(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
        softcap: f32,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        let params = FlashGumbelParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            align_mode: gemv_align_mode(w_offset, x_offset, hidden_size, true),
            temperature,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            step_lo: step as u32,
            step_hi: (step >> 32) as u32,
            softcap,
            _pad: 0,
        };
        let num_blocks = Self::flash_gumbel_scratch_blocks(vocab_size);
        enc.set_pipeline(&self.lm_head_flash_gumbel_block_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, block_stats, block_stats_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (128, 1, 1));
    }

    /// Stage 2 of FlashSampling: 1-TG reduction of `FlashGumbelBlockStat` entries -> `out_token[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_flash_gumbel_reduce(
        &self,
        enc: &ComputeEncoder,
        block_stats: &MetalBuffer,
        block_stats_offset: usize,
        out_token: &MetalBuffer,
        out_token_offset: usize,
        num_blocks: usize,
    ) {
        if num_blocks == 0 {
            return;
        }
        let n_blocks = num_blocks as u32;
        enc.set_pipeline(&self.lm_head_flash_gumbel_reduce_pso);
        enc.set_buffer(0, block_stats, block_stats_offset);
        enc.set_buffer(1, out_token, out_token_offset);
        enc.set_bytes(2, &n_blocks);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Zero-allocation encode of one-pass FlashSampling (`lm_head` + exact Philox Gumbel-Max
    /// without ever writing the vocabulary-sized logits buffer to DRAM).
    ///
    /// - When `temperature <= 0.0`, performs exact smallest-index greedy argmax.
    /// - When `temperature > 0.0`, draws an exact softmax sample `p_i ∝ exp(l_i / temperature)`
    ///   using deterministic Philox-4x32-10 Gumbel noise in registers.
    /// - `scratch_stats` requires `Self::flash_gumbel_scratch_bytes(vocab_size)` bytes.
    /// - `out_token` requires 4 bytes (`u32`) at `out_token_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_flash_gumbel_sample(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_offset: usize,
        out_token: &MetalBuffer,
        out_token_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) {
        self.encode_lm_head_flash_gumbel_sample_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            scratch_stats,
            scratch_stats_offset,
            out_token,
            out_token_offset,
            vocab_size,
            hidden_size,
            temperature,
            seed,
            step,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_flash_gumbel_sample_softcap(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_offset: usize,
        out_token: &MetalBuffer,
        out_token_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
        softcap: f32,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        let num_blocks = Self::flash_gumbel_scratch_blocks(vocab_size);
        self.encode_lm_head_flash_gumbel_block_softcap(
            enc,
            w,
            w_offset,
            x,
            x_offset,
            scratch_stats,
            scratch_stats_offset,
            vocab_size,
            hidden_size,
            temperature,
            seed,
            step,
            softcap,
        );
        self.encode_lm_head_flash_gumbel_reduce(
            enc,
            scratch_stats,
            scratch_stats_offset,
            out_token,
            out_token_offset,
            num_blocks,
        );
    }

    // ========================================================================
    // Standalone convenience runners
    // ========================================================================

    /// Standalone convenience runner for `embed_gather_bf16`.
    pub fn embed_gather_bf16(
        &self,
        ctx: &MetalContext,
        table: &[bf16],
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &[u32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if vocab_size == 0 || hidden_size == 0 || table.len() != vocab_size * hidden_size {
            return Err(MetalError::Shape(format!(
                "embed_gather_bf16 shape mismatch: table={}, vocab={}, hidden={}",
                table.len(),
                vocab_size,
                hidden_size
            )));
        }
        for &tok in token_ids {
            if tok as usize >= vocab_size {
                return Err(MetalError::Shape(format!(
                    "embed_gather_bf16 token id {tok} >= vocab_size {vocab_size}"
                )));
            }
        }
        if token_ids.is_empty() {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let table_buf = ctx.buffer_from_slice(table)?;
        let ids_buf = ctx.buffer_from_slice(token_ids)?;
        let out_buf =
            ctx.alloc_shared(token_ids.len() * hidden_size * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_embed_gather_bf16(
            &enc,
            &table_buf,
            0,
            &ids_buf,
            0,
            &out_buf,
            0,
            vocab_size,
            hidden_size,
            token_ids.len(),
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for `embed_gather_bf16` starting at an arbitrary `byte_offset`
    /// inside raw `table_bytes` (e.g., mimicking zero-copy `mmap` safetensors byte offsets).
    pub fn embed_gather_bf16_at_offset(
        &self,
        ctx: &MetalContext,
        table_bytes: &[u8],
        byte_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &[u32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        let needed_bytes = vocab_size
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| MetalError::Shape("embed_gather_bf16 byte size overflow".into()))?;
        if vocab_size == 0
            || hidden_size == 0
            || byte_offset.saturating_add(needed_bytes) > table_bytes.len()
        {
            return Err(MetalError::Shape(format!(
                "embed_gather_bf16_at_offset out of bounds: bytes={}, offset={}, needed={}",
                table_bytes.len(),
                byte_offset,
                needed_bytes
            )));
        }
        for &tok in token_ids {
            if tok as usize >= vocab_size {
                return Err(MetalError::Shape(format!(
                    "embed_gather_bf16 token id {tok} >= vocab_size {vocab_size}"
                )));
            }
        }
        if token_ids.is_empty() {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let table_buf = ctx.buffer_from_bytes(table_bytes)?;
        let ids_buf = ctx.buffer_from_slice(token_ids)?;
        let out_buf =
            ctx.alloc_shared(token_ids.len() * hidden_size * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_embed_gather_bf16(
            &enc,
            &table_buf,
            byte_offset,
            &ids_buf,
            0,
            &out_buf,
            0,
            vocab_size,
            hidden_size,
            token_ids.len(),
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner executing `gemm_bf16_f32` directly (for any `rows >= 1`).
    pub fn gemm_bf16_f32(
        &self,
        ctx: &MetalContext,
        w_bf16: &[bf16],
        x: &[f32],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0
            || out_dim == 0
            || in_dim == 0
            || w_bf16.len() != out_dim * in_dim
            || x.len() != rows * in_dim
        {
            return Err(MetalError::Shape(format!(
                "gemm_bf16_f32 shape mismatch: w={}, x={}, rows={}, out_dim={}, in_dim={}",
                w_bf16.len(),
                x.len(),
                rows,
                out_dim,
                in_dim
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_bf16)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let y_buf = ctx.alloc_shared(rows * out_dim * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemm_bf16_f32(&enc, &w_buf, 0, &x_buf, 0, &y_buf, 0, rows, out_dim, in_dim);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((y_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner executing fused `gemm_bf16_f32_swiglu_interleaved`.
    pub fn gemm_bf16_swiglu_interleaved(
        &self,
        ctx: &MetalContext,
        w_interleaved: &[bf16],
        x: &[f32],
        rows: usize,
        inter: usize,
        in_dim: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0
            || inter == 0
            || in_dim == 0
            || w_interleaved.len() != 2 * inter * in_dim
            || x.len() != rows * in_dim
        {
            return Err(MetalError::Shape(format!(
                "gemm_bf16_swiglu_interleaved shape mismatch: w={}, x={}, rows={rows}, inter={inter}, in_dim={in_dim}",
                w_interleaved.len(),
                x.len()
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_interleaved)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let out_buf = ctx.alloc_shared(rows * inter * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemm_bf16_swiglu_interleaved(
            &enc, &w_buf, 0, &x_buf, 0, &out_buf, 0, rows, inter, in_dim,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner executing fused `gemm_bf16_f32_split4`
    /// (supports 3-way split when `d3 == 0`, returning an empty `Vec` for any zero-width slice).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_f32_split4(
        &self,
        ctx: &MetalContext,
        w_stacked: &[bf16],
        x: &[f32],
        d0: usize,
        d1: usize,
        d2: usize,
        d3: usize,
        rows: usize,
        in_dim: usize,
    ) -> Result<([Vec<f32>; 4], GpuTiming), MetalError> {
        let total_out = d0 + d1 + d2 + d3;
        if rows == 0
            || in_dim == 0
            || total_out == 0
            || w_stacked.len() != total_out * in_dim
            || x.len() != rows * in_dim
        {
            return Err(MetalError::Shape(format!(
                "gemm_bf16_f32_split4 shape mismatch: w={}, x={}, d=({d0},{d1},{d2},{d3}), rows={rows}, in_dim={in_dim}",
                w_stacked.len(),
                x.len()
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_stacked)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let alloc_out = |d: usize| -> Result<MetalBuffer, MetalError> {
            ctx.alloc_shared((rows * d).max(1) * std::mem::size_of::<f32>())
        };
        let y0_buf = alloc_out(d0)?;
        let y1_buf = alloc_out(d1)?;
        let y2_buf = alloc_out(d2)?;
        let y3_buf = alloc_out(d3)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemm_bf16_f32_split4(
            &enc, &w_buf, 0, &x_buf, 0, &y0_buf, 0, d0, &y1_buf, 0, d1, &y2_buf, 0, d2, &y3_buf, 0,
            d3, rows, in_dim,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;

        let read_out = |buf: &MetalBuffer, d: usize| -> Vec<f32> {
            if d == 0 {
                Vec::new()
            } else {
                buf.as_slice::<f32>()[..rows * d].to_vec()
            }
        };
        Ok((
            [
                read_out(&y0_buf, d0),
                read_out(&y1_buf, d1),
                read_out(&y2_buf, d2),
                read_out(&y3_buf, d3),
            ],
            timing,
        ))
    }

    /// Standalone convenience runner executing `encode_gemv_bf16_fast`.
    pub fn gemv_bf16_fast(
        &self,
        ctx: &MetalContext,
        w_bf16: &[bf16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0 || cols == 0 || w_bf16.len() != rows * cols || x.len() != cols {
            return Err(MetalError::Shape(format!(
                "gemv_bf16_fast shape mismatch: w={}, x={}, rows={rows}, cols={cols}",
                w_bf16.len(),
                x.len()
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_bf16)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let y_buf = ctx.alloc_shared(rows * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemv_bf16_fast(&enc, &w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((y_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner executing `encode_linear_bf16`
    /// (`encode_gemv_bf16_fast` when `rows == 1`, `gemm_bf16_f32` when `rows > 1`).
    pub fn linear_bf16(
        &self,
        ctx: &MetalContext,
        w_bf16: &[bf16],
        x: &[f32],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0
            || out_dim == 0
            || in_dim == 0
            || w_bf16.len() != out_dim * in_dim
            || x.len() != rows * in_dim
        {
            return Err(MetalError::Shape(format!(
                "linear_bf16 shape mismatch: w={}, x={}, rows={}, out_dim={}, in_dim={}",
                w_bf16.len(),
                x.len(),
                rows,
                out_dim,
                in_dim
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_bf16)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let y_buf = ctx.alloc_shared(rows * out_dim * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_linear_bf16(
            ctx, &enc, &w_buf, 0, &x_buf, 0, &y_buf, 0, rows, out_dim, in_dim,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((y_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for `swiglu_f32`.
    pub fn swiglu_f32(
        &self,
        ctx: &MetalContext,
        gate: &[f32],
        up: &[f32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if gate.len() != up.len() {
            return Err(MetalError::Shape(format!(
                "swiglu_f32 length mismatch: gate={}, up={}",
                gate.len(),
                up.len()
            )));
        }
        if gate.is_empty() {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let gate_buf = ctx.buffer_from_slice(gate)?;
        let up_buf = ctx.buffer_from_slice(up)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(gate))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_swiglu_f32(&enc, &gate_buf, 0, &up_buf, 0, &out_buf, 0, gate.len());
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for in-place `residual_add_f32`.
    pub fn residual_add_f32(
        &self,
        ctx: &MetalContext,
        dst: &mut [f32],
        src: &[f32],
    ) -> Result<GpuTiming, MetalError> {
        if dst.len() != src.len() {
            return Err(MetalError::Shape(format!(
                "residual_add_f32 length mismatch: dst={}, src={}",
                dst.len(),
                src.len()
            )));
        }
        if dst.is_empty() {
            return Ok(GpuTiming {
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }

        let dst_buf = ctx.buffer_from_slice(dst)?;
        let src_buf = ctx.buffer_from_slice(src)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_residual_add_f32(&enc, &dst_buf, 0, &src_buf, 0, dst.len());
        enc.end();
        let timing = batch.commit_and_wait()?;
        dst.copy_from_slice(dst_buf.as_slice::<f32>());
        Ok(timing)
    }

    /// Standalone convenience runner for fused `residual_add_rmsnorm_f32`:
    /// updates `h` in place (`h += delta`) and returns `(norm_out, timing)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm_f32(
        &self,
        ctx: &MetalContext,
        h: &mut [f32],
        delta: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0
            || cols == 0
            || h.len() != rows * cols
            || delta.len() != h.len()
            || w.len() != cols
        {
            return Err(MetalError::Shape(format!(
                "residual_add_rmsnorm_f32 shape mismatch: h={}, delta={}, w={}, rows={rows}, cols={cols}",
                h.len(),
                delta.len(),
                w.len()
            )));
        }

        let h_buf = ctx.buffer_from_slice(h)?;
        let delta_buf = ctx.buffer_from_slice(delta)?;
        let w_buf = ctx.buffer_from_slice(w)?;
        let norm_buf = ctx.alloc_shared(std::mem::size_of_val(h))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_residual_add_rmsnorm_f32(
            &enc, &h_buf, 0, &delta_buf, 0, &w_buf, 0, &norm_buf, 0, rows, cols, eps, add_one,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        h.copy_from_slice(h_buf.as_slice::<f32>());
        Ok((norm_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for fused row-interleaved `gemv_bf16_swiglu`.
    pub fn gemv_bf16_swiglu(
        &self,
        ctx: &MetalContext,
        w_interleaved: &[bf16],
        x: &[f32],
        inter_dim: usize,
        in_dim: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if inter_dim == 0
            || in_dim == 0
            || w_interleaved.len() != 2 * inter_dim * in_dim
            || x.len() != in_dim
        {
            return Err(MetalError::Shape(format!(
                "gemv_bf16_swiglu shape mismatch: w={}, x={}, inter={inter_dim}, in={in_dim}",
                w_interleaved.len(),
                x.len()
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_interleaved)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let out_buf = ctx.alloc_shared(inter_dim * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemv_bf16_swiglu(&enc, &w_buf, 0, &x_buf, 0, &out_buf, 0, inter_dim, in_dim);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for fused BF16 `lm_head` + online `logsumexp` + `argmax`.
    pub fn lm_head_bf16_fused_argmax_lse(
        &self,
        ctx: &MetalContext,
        w_bf16: &[bf16],
        x: &[f32],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<(LmHeadResult, GpuTiming), MetalError> {
        if vocab_size == 0
            || hidden_size == 0
            || w_bf16.len() != vocab_size * hidden_size
            || x.len() != hidden_size
        {
            return Err(MetalError::Shape(format!(
                "lm_head_bf16_fused_argmax_lse shape mismatch: w={}, x={}, vocab={}, hidden={}",
                w_bf16.len(),
                x.len(),
                vocab_size,
                hidden_size
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_bf16)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let scratch_buf = ctx.alloc_private(Self::lm_head_scratch_bytes(vocab_size))?;
        let result_buf = ctx.alloc_shared(std::mem::size_of::<LmHeadResult>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_lm_head_fused_argmax_lse(
            &enc,
            &w_buf,
            0,
            &x_buf,
            0,
            &scratch_buf,
            0,
            &result_buf,
            0,
            vocab_size,
            hidden_size,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        let result = result_buf.as_slice::<LmHeadResult>()[0];
        Ok((result, timing))
    }

    /// Standalone convenience runner for zero-logit-buffer one-pass FlashSampling (Gumbel-Max).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_bf16_flash_gumbel_sample(
        &self,
        ctx: &MetalContext,
        w_bf16: &[bf16],
        x: &[f32],
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) -> Result<(u32, GpuTiming), MetalError> {
        if vocab_size == 0
            || hidden_size == 0
            || w_bf16.len() != vocab_size * hidden_size
            || x.len() != hidden_size
        {
            return Err(MetalError::Shape(format!(
                "lm_head_bf16_flash_gumbel_sample shape mismatch: w={}, x={}, vocab={vocab_size}, hidden={hidden_size}",
                w_bf16.len(),
                x.len()
            )));
        }

        let w_buf = ctx.buffer_from_slice(w_bf16)?;
        let x_buf = ctx.buffer_from_slice(x)?;
        let scratch_buf = ctx.alloc_private(Self::flash_gumbel_scratch_bytes(vocab_size))?;
        let out_buf = ctx.alloc_shared(std::mem::size_of::<u32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_lm_head_flash_gumbel_sample(
            &enc,
            &w_buf,
            0,
            &x_buf,
            0,
            &scratch_buf,
            0,
            &out_buf,
            0,
            vocab_size,
            hidden_size,
            temperature,
            seed,
            step,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<u32>()[0], timing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::{SamplePipelines, SamplerScratch};
    use merlin_ops::cpu_ref;

    fn make_bf16_weights(len: usize, seed: usize) -> Vec<bf16> {
        (0..len)
            .map(|i| {
                let v = (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0) * 0.015;
                bf16::from_f32(v)
            })
            .collect()
    }

    fn make_f32_vec(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = (i.wrapping_add(seed * 13)) as f32;
                (x * 0.23).sin() * 1.4 + (x * 0.07).cos() * 0.6
            })
            .collect()
    }

    fn bf16_slice_to_le_bytes(src: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() * 2);
        for &v in src {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out
    }

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Fill a `StorageModeShared` buffer with incompressible, high-entropy non-NaN BF16 weights
    /// (random sign, exponent in `[0x3B..0x3E]`, random 7-bit mantissa) so Apple Silicon hardware
    /// DRAM compression cannot inflate measured bandwidth.
    fn fill_incompressible_bf16(buf: &mut MetalBuffer, seed: u64) {
        let mut rng = seed;
        for chunk in buf.as_mut_slice::<u64>().iter_mut() {
            rng = splitmix64(rng);
            let mut packed = 0u64;
            for lane in 0..4 {
                let bits = ((rng >> (lane * 16)) as u16) & 0x807F;
                let exp = 0x3B80u16.wrapping_add((((rng >> (lane * 16 + 7)) as u16) & 0x07) << 7);
                packed |= ((bits | exp) as u64) << (lane * 16);
            }
            *chunk = packed;
        }
    }

    fn median_f64(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    }

    fn philox4x32_10_cpu(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
        const M0: u32 = 0xD251_1F53;
        const M1: u32 = 0xCD9E_8D57;
        const W0: u32 = 0x9E37_79B9;
        const W1: u32 = 0xBB67_AE85;
        for _ in 0..10 {
            let p0 = (ctr[0] as u64).wrapping_mul(M0 as u64);
            let p1 = (ctr[2] as u64).wrapping_mul(M1 as u64);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
        ctr
    }

    fn cpu_philox_gumbel_f64(seed: u64, step: u64, row_idx: u32) -> f64 {
        let bits = philox4x32_10_cpu(
            [step as u32, (step >> 32) as u32, row_idx, 0],
            [seed as u32, (seed >> 32) as u32],
        );
        let mut v = ((bits[0] as f32) + 0.5f32) * 2.328_306_4e-10_f32;
        v = v.min(f32::from_bits(0x3F7F_FFFF));
        let v64 = v as f64;
        let exp1 = -(-v64).ln_1p();
        -exp1.ln()
    }

    fn cpu_flash_gumbel_sample(
        w: &[bf16],
        x: &[f32],
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) -> u32 {
        let mut logits = vec![0.0f32; vocab_size];
        cpu_ref::linear_bf16(x, w, 1, vocab_size, hidden_size, &mut logits).unwrap();
        let mut best_score = f64::NEG_INFINITY;
        let mut best_idx = 0u32;
        for (row, &l) in logits.iter().enumerate() {
            let score = if temperature > 0.0 {
                (l as f64) / (temperature as f64) + cpu_philox_gumbel_f64(seed, step, row as u32)
            } else {
                l as f64
            };
            if score > best_score {
                best_score = score;
                best_idx = row as u32;
            }
        }
        best_idx
    }

    #[test]
    fn embed_gather_bf16_matches_cpu_ref_aligned_tails_and_arbitrary_byte_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for (vocab_size, hidden_size, token_ids) in [
            (64usize, 256usize, vec![0u32, 7, 63, 12, 0, 31]),
            (37usize, 131usize, vec![0u32, 1, 2, 19, 36]),
            (19usize, 3usize, vec![18u32, 0, 5]),
        ] {
            let table = make_bf16_weights(vocab_size * hidden_size, vocab_size + hidden_size);
            let mut cpu = vec![0.0f32; token_ids.len() * hidden_size];
            cpu_ref::embed_gather_bf16(&table, vocab_size, hidden_size, &token_ids, &mut cpu)
                .unwrap();

            // Direct slice path (offset 0).
            let (gpu, _) = pipes
                .embed_gather_bf16(&ctx, &table, vocab_size, hidden_size, &token_ids)
                .expect("embed_gather_bf16 failed");
            assert_eq!(
                gpu, cpu,
                "embed_gather_bf16 mismatch for vocab={vocab_size}, hidden={hidden_size}"
            );

            // Arbitrary byte offsets into a padded mmap-like byte buffer (aligned, 2B, 4B, and odd!).
            let raw_table = bf16_slice_to_le_bytes(&table);
            for byte_offset in [0usize, 1, 2, 3, 4, 5, 6, 7, 17, 24, 38] {
                let mut padded = vec![0xA5u8; byte_offset + raw_table.len() + 19];
                padded[byte_offset..byte_offset + raw_table.len()].copy_from_slice(&raw_table);

                let (gpu_off, _) = pipes
                    .embed_gather_bf16_at_offset(
                        &ctx,
                        &padded,
                        byte_offset,
                        vocab_size,
                        hidden_size,
                        &token_ids,
                    )
                    .expect("embed_gather_bf16_at_offset failed");
                assert_eq!(
                    gpu_off, cpu,
                    "embed_gather offset={byte_offset} mismatch for vocab={vocab_size}, hidden={hidden_size}"
                );
            }
        }

        // Also verify non-16B-aligned `out_offset` and non-zero `token_ids_offset`.
        let vocab_size = 16usize;
        let hidden_size = 64usize;
        let table = make_bf16_weights(vocab_size * hidden_size, 99);
        let ids_padded = vec![999u32, 3, 15, 0];
        let token_ids = &ids_padded[1..];
        let mut cpu = vec![0.0f32; token_ids.len() * hidden_size];
        cpu_ref::embed_gather_bf16(&table, vocab_size, hidden_size, token_ids, &mut cpu).unwrap();

        let table_buf = ctx.buffer_from_slice(&table).unwrap();
        let ids_buf = ctx.buffer_from_slice(&ids_padded).unwrap();
        let out_buf = ctx.alloc_shared((1 + cpu.len()) * 4).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_embed_gather_bf16(
            &enc,
            &table_buf,
            0,
            &ids_buf,
            4, // skip sentinel token at index 0
            &out_buf,
            4, // 4-byte aligned, non-16B aligned
            vocab_size,
            hidden_size,
            token_ids.len(),
        );
        enc.end();
        batch.commit_and_wait().unwrap();
        assert_eq!(&out_buf.as_slice::<f32>()[1..1 + cpu.len()], cpu.as_slice());
    }

    #[test]
    fn embed_gather_bf16_zero_fills_oob_tokens_without_stale_data() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for (vocab_size, hidden_size, out_offset_elems) in
            [(16usize, 64usize, 0usize), (16usize, 131usize, 1usize)]
        {
            let table = make_bf16_weights(vocab_size * hidden_size, 77);
            let token_ids = [3u32, 16, 999_999, 15];
            let seq_len = token_ids.len();

            let table_buf = ctx.buffer_from_slice(&table).unwrap();
            let ids_buf = ctx.buffer_from_slice(&token_ids).unwrap();
            let sentinel = vec![42.5f32; out_offset_elems + seq_len * hidden_size];
            let out_buf = ctx.buffer_from_slice(&sentinel).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_embed_gather_bf16(
                &enc,
                &table_buf,
                0,
                &ids_buf,
                0,
                &out_buf,
                out_offset_elems * 4,
                vocab_size,
                hidden_size,
                seq_len,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let out = &out_buf.as_slice::<f32>()[out_offset_elems..];
            // Valid rows match table; OOB rows (indices 1 and 2) are strictly zero-filled.
            let mut expected_row0 = vec![0.0f32; hidden_size];
            cpu_ref::embed_gather_bf16(&table, vocab_size, hidden_size, &[3], &mut expected_row0)
                .unwrap();
            let mut expected_row3 = vec![0.0f32; hidden_size];
            cpu_ref::embed_gather_bf16(&table, vocab_size, hidden_size, &[15], &mut expected_row3)
                .unwrap();

            assert_eq!(&out[0..hidden_size], expected_row0.as_slice());
            assert!(
                out[hidden_size..2 * hidden_size].iter().all(|&v| v == 0.0),
                "OOB token row 1 left stale data"
            );
            assert!(
                out[2 * hidden_size..3 * hidden_size]
                    .iter()
                    .all(|&v| v == 0.0),
                "OOB token row 2 left stale data"
            );
            assert_eq!(
                &out[3 * hidden_size..4 * hidden_size],
                expected_row3.as_slice()
            );
        }
    }

    #[test]
    fn gemm_bf16_f32_and_linear_bf16_match_cpu_ref_across_rows_and_tail_cols() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let cases = [
            // Tail cols (131) across rows = 1, 5, 29
            (1usize, 67usize, 131usize),
            (5usize, 67usize, 131usize),
            (29usize, 67usize, 131usize),
            // Aligned vec4 across rows = 1, 5, 8, 16, 29
            (1usize, 128usize, 256usize),
            (5usize, 128usize, 256usize),
            (8usize, 128usize, 256usize),
            (16usize, 128usize, 256usize),
            (29usize, 128usize, 256usize),
            // Interior full tiles (exercises direct simdgroup_store fast path!)
            (32usize, 64usize, 64usize),
            (64usize, 128usize, 256usize),
            // Non-multiple-of-4 out_dim with aligned in_dim
            (17usize, 73usize, 512usize),
            // Tile-boundary +1 in M (32+1), N (64+1), K (32+1) — tile (0,0) is interior with odd out_dim=65!
            (33usize, 65usize, 33usize),
            (5usize, 7usize, 3usize),
        ];

        for (rows, out_dim, in_dim) in cases {
            let w = make_bf16_weights(out_dim * in_dim, rows + out_dim + in_dim);
            let x = make_f32_vec(rows * in_dim, rows * 7 + in_dim);
            let mut cpu = vec![0.0f32; rows * out_dim];
            cpu_ref::linear_bf16(&x, &w, rows, out_dim, in_dim, &mut cpu).unwrap();

            // Direct gemm_bf16_f32 kernel (even when rows == 1).
            let (gpu_gemm, _) = pipes
                .gemm_bf16_f32(&ctx, &w, &x, rows, out_dim, in_dim)
                .expect("gemm_bf16_f32 failed");
            let max_err_gemm = gpu_gemm
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_gemm < 1e-3,
                "gemm_bf16_f32 ({rows}x{out_dim}x{in_dim}) max_err={max_err_gemm}"
            );

            // Auto-dispatching linear_bf16 (gemv_bf16_fast for rows == 1, gemm_bf16_f32 for rows > 1).
            let (gpu_lin, _) = pipes
                .linear_bf16(&ctx, &w, &x, rows, out_dim, in_dim)
                .expect("linear_bf16 failed");
            let max_err_lin = gpu_lin
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_lin < 1e-3,
                "linear_bf16 ({rows}x{out_dim}x{in_dim}) max_err={max_err_lin}"
            );
        }

        // Verify non-16B-aligned offsets in encode_gemm_bf16_f32 for BOTH boundary and interior tiles.
        for (rows, out_dim, in_dim) in [(10usize, 19usize, 64usize), (32usize, 64usize, 64usize)] {
            let w = make_bf16_weights(out_dim * in_dim, 41 + rows);
            let x = make_f32_vec(rows * in_dim, 43 + out_dim);
            let mut cpu = vec![0.0f32; rows * out_dim];
            cpu_ref::linear_bf16(&x, &w, rows, out_dim, in_dim, &mut cpu).unwrap();

            let mut w_pad = vec![bf16::from_f32(0.0); 1]; // 2-byte prefix (unaligned for bfloat4)
            w_pad.extend_from_slice(&w);
            let mut x_pad = vec![0.0f32; 1]; // 4-byte prefix (unaligned for float4)
            x_pad.extend_from_slice(&x);

            let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
            let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let y_buf = ctx.alloc_shared((1 + cpu.len()) * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes
                .encode_gemm_bf16_f32(&enc, &w_buf, 2, &x_buf, 4, &y_buf, 4, rows, out_dim, in_dim);
            enc.end();
            batch.commit_and_wait().unwrap();

            let max_err = y_buf.as_slice::<f32>()[1..1 + cpu.len()]
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "offset gemm_bf16_f32 ({rows}x{out_dim}x{in_dim}) max_err={max_err}"
            );
        }
    }

    fn cpu_dot_bf16_f64(w_row: &[bf16], x_row: &[f32]) -> f64 {
        w_row
            .iter()
            .zip(x_row.iter())
            .map(|(&w, &x)| (w.to_f32() as f64) * (x as f64))
            .sum()
    }

    fn cpu_silu_f64(g: f64) -> f64 {
        if g >= 0.0 {
            g / (1.0 + (-g).exp())
        } else {
            let e = g.exp();
            g * (e / (1.0 + e))
        }
    }

    #[test]
    fn gemm_bf16_f32_zero_spill_bn32_and_bn64_match_cpu_ref_tails_and_qwen35_shapes() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        // 1. Exhaustive CPU f64 parity on BOTH BN=32 and BN=64 kernels plus auto-dispatch
        //    across non-multiple-of-32/64 tails, w_vec4 (in_dim % 8 == 4), and interior tiles.
        let cases = [
            (1usize, 1usize, 1usize),
            (3usize, 31usize, 63usize),
            (7usize, 37usize, 133usize),  // odd M, N, K (scalar fallback)
            (32usize, 32usize, 64usize),  // exact 1x1 BN32 interior, BN64 boundary
            (32usize, 64usize, 64usize),  // exact interior for both BN32 and BN64
            (33usize, 33usize, 65usize),  // BM+1, BN32+1, BK+1
            (33usize, 65usize, 133usize), // BM+1, BN64+1, 2*BK+5
            (65usize, 129usize, 132usize), // w_vec4 path (in_dim % 4 == 0, % 8 == 4)
            (17usize, 73usize, 512usize), // aligned K, odd M & N
        ];

        for (rows, out_dim, in_dim) in cases {
            let w = make_bf16_weights(out_dim * in_dim, rows * 5 + out_dim * 3 + in_dim);
            let x = make_f32_vec(rows * in_dim, rows * 11 + out_dim + in_dim);
            let mut cpu = vec![0.0f32; rows * out_dim];
            cpu_ref::linear_bf16(&x, &w, rows, out_dim, in_dim, &mut cpu).unwrap();

            let w_buf = ctx.buffer_from_slice(&w).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let y_bn32 = ctx.alloc_shared(rows * out_dim * 4).unwrap();
            let y_bn64 = ctx.alloc_shared(rows * out_dim * 4).unwrap();
            let y_auto = ctx.alloc_shared(rows * out_dim * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemm_bf16_f32_bn32(
                &enc, &w_buf, 0, &x_buf, 0, &y_bn32, 0, rows, out_dim, in_dim,
            );
            pipes.encode_gemm_bf16_f32_bn64(
                &enc, &w_buf, 0, &x_buf, 0, &y_bn64, 0, rows, out_dim, in_dim,
            );
            pipes.encode_gemm_bf16_f32(
                &enc, &w_buf, 0, &x_buf, 0, &y_auto, 0, rows, out_dim, in_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            for (label, gpu) in [
                ("bn32", y_bn32.as_slice::<f32>()),
                ("bn64", y_bn64.as_slice::<f32>()),
                ("auto", y_auto.as_slice::<f32>()),
            ] {
                let max_err = gpu
                    .iter()
                    .zip(cpu.iter())
                    .map(|(&g, &c)| {
                        assert!(g.is_finite(), "non-finite {label} output");
                        (g - c).abs()
                    })
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-3,
                    "gemm_bf16_f32 ({label}) ({rows}x{out_dim}x{in_dim}) max_err={max_err}"
                );
            }
        }

        // 2. Unaligned buffer offsets (w_off=2 scalar, w_off=8 vec4, x_off=4, y_off=4) on BOTH
        //    BN=32 and BN=64 paths across interior and boundary tiles.
        for (rows, out_dim, in_dim) in [(7usize, 37usize, 133usize), (32usize, 64usize, 128usize)] {
            let w = make_bf16_weights(out_dim * in_dim, 91 + rows);
            let x = make_f32_vec(rows * in_dim, 97 + out_dim);
            let mut cpu = vec![0.0f32; rows * out_dim];
            cpu_ref::linear_bf16(&x, &w, rows, out_dim, in_dim, &mut cpu).unwrap();

            for (w_pad_elems, x_pad_elems) in [(4usize, 0usize), (1usize, 1usize)] {
                let mut w_pad = vec![bf16::ZERO; w_pad_elems];
                w_pad.extend_from_slice(&w);
                let mut x_pad = vec![0.0f32; x_pad_elems];
                x_pad.extend_from_slice(&x);

                let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
                let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
                let y32_buf = ctx
                    .buffer_from_slice(&vec![-77.0f32; 1 + cpu.len()])
                    .unwrap();
                let y64_buf = ctx
                    .buffer_from_slice(&vec![-77.0f32; 1 + cpu.len()])
                    .unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_gemm_bf16_f32_bn32(
                    &enc,
                    &w_buf,
                    w_pad_elems * 2,
                    &x_buf,
                    x_pad_elems * 4,
                    &y32_buf,
                    4,
                    rows,
                    out_dim,
                    in_dim,
                );
                pipes.encode_gemm_bf16_f32_bn64(
                    &enc,
                    &w_buf,
                    w_pad_elems * 2,
                    &x_buf,
                    x_pad_elems * 4,
                    &y64_buf,
                    4,
                    rows,
                    out_dim,
                    in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                for (label, buf) in [("bn32", &y32_buf), ("bn64", &y64_buf)] {
                    let s = buf.as_slice::<f32>();
                    assert_eq!(s[0], -77.0, "{label} clobbered prefix sentinel");
                    let max_err = s[1..1 + cpu.len()]
                        .iter()
                        .zip(cpu.iter())
                        .map(|(&g, &c)| (g - c).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 1e-3,
                        "offset {label} ({rows}x{out_dim}x{in_dim}, w_pad={w_pad_elems}, x_pad={x_pad_elems}) max_err={max_err}"
                    );
                }
            }
        }

        // 3. Full Qwen3.5-4B `down_proj` shape (32 x 2560 x 9216, auto -> BN=32 = 80 TGs)
        //    and large-M/N shape (65 x 4160 x 128, auto -> BN=64), verified on real GPU with
        //    incompressible SplitMix64 weights against exact CPU f64 dot products.
        for &(rows, out_dim, in_dim, seed) in &[
            (32usize, 2560usize, 9216usize, 0xBEEF_4B01_u64),
            (65usize, 4160usize, 128usize, 0xBEEF_4B02_u64),
        ] {
            let mut w_buf = ctx.alloc_shared(out_dim * in_dim * 2).unwrap();
            fill_incompressible_bf16(&mut w_buf, seed);
            let x: Vec<f32> = make_f32_vec(rows * in_dim, rows + out_dim)
                .into_iter()
                .map(|v| v * 0.05)
                .collect();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let y_auto = ctx.alloc_shared(rows * out_dim * 4).unwrap();
            let y_alt = ctx.alloc_shared(rows * out_dim * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemm_bf16_f32(
                &enc, &w_buf, 0, &x_buf, 0, &y_auto, 0, rows, out_dim, in_dim,
            );
            // Cross-check against the opposite BN kernel across every single element!
            if rows <= 64 || out_dim <= 4096 {
                pipes.encode_gemm_bf16_f32_bn64(
                    &enc, &w_buf, 0, &x_buf, 0, &y_alt, 0, rows, out_dim, in_dim,
                );
            } else {
                pipes.encode_gemm_bf16_f32_bn32(
                    &enc, &w_buf, 0, &x_buf, 0, &y_alt, 0, rows, out_dim, in_dim,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap();

            let ga = y_auto.as_slice::<f32>();
            let gb = y_alt.as_slice::<f32>();
            let max_ab = ga
                .iter()
                .zip(gb.iter())
                .map(|(&a, &b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_ab < 1e-4,
                "BN32 vs BN64 mismatch on ({rows}x{out_dim}x{in_dim}): max_diff={max_ab}"
            );

            // Spot-check exact CPU f64 dot products across all rows and every N-tile boundary.
            let w_slice = w_buf.as_slice::<bf16>();
            let sample_rows: Vec<usize> = (0..rows)
                .step_by((rows / 8).max(1))
                .chain([rows - 1])
                .collect();
            let sample_cols: Vec<usize> = (0..out_dim).step_by(31).chain([out_dim - 1]).collect();
            let mut max_rel_err = 0.0f64;
            for &r in &sample_rows {
                let x_row = &x[r * in_dim..(r + 1) * in_dim];
                for &o in &sample_cols {
                    let w_row = &w_slice[o * in_dim..(o + 1) * in_dim];
                    let cpu_val = cpu_dot_bf16_f64(w_row, x_row);
                    let gpu_val = ga[r * out_dim + o] as f64;
                    let rel = (gpu_val - cpu_val).abs() / cpu_val.abs().max(1.0);
                    max_rel_err = max_rel_err.max(rel);
                }
            }
            assert!(
                max_rel_err < 1e-3,
                "Qwen3.5 GEMM ({rows}x{out_dim}x{in_dim}) CPU f64 max_rel_err={max_rel_err}"
            );
        }
    }

    #[test]
    fn gemm_bf16_swiglu_interleaved_matches_cpu_ref_including_tails_extremes_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        // 1. Exhaustive CPU f64 parity across odd/tail/aligned shapes.
        let cases = [
            (1usize, 1usize, 3usize),
            (7usize, 37usize, 133usize), // odd M, inter, K (scalar fallback)
            (32usize, 32usize, 64usize), // exact 1x1 tile
            (32usize, 64usize, 128usize), // exact 1x2 tiles
            (33usize, 65usize, 132usize), // BM+1, inter tail, w_vec4 path
            (17usize, 131usize, 197usize), // odd K across multiple BK=64 iterations
            (65usize, 97usize, 256usize), // multi-M-tile + odd inter
        ];

        for (rows, inter, in_dim) in cases {
            let gate_w = make_bf16_weights(inter * in_dim, rows * 3 + inter + in_dim);
            let up_w = make_bf16_weights(inter * in_dim, rows * 7 + inter * 2 + in_dim + 5);
            let x = make_f32_vec(rows * in_dim, rows * 13 + inter + in_dim);

            let mut cpu_gate = vec![0.0f32; rows * inter];
            let mut cpu_up = vec![0.0f32; rows * inter];
            let mut cpu_out = vec![0.0f32; rows * inter];
            cpu_ref::linear_bf16(&x, &gate_w, rows, inter, in_dim, &mut cpu_gate).unwrap();
            cpu_ref::linear_bf16(&x, &up_w, rows, inter, in_dim, &mut cpu_up).unwrap();
            cpu_ref::swiglu(&cpu_gate, &cpu_up, &mut cpu_out).unwrap();

            let interleaved = interleave_gate_up_bf16(&gate_w, &up_w, inter, in_dim).unwrap();
            let (gpu_out, _) = pipes
                .gemm_bf16_swiglu_interleaved(&ctx, &interleaved, &x, rows, inter, in_dim)
                .expect("gemm_bf16_swiglu_interleaved failed");

            let max_rel_err = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(&g, &c)| {
                    assert!(
                        g.is_finite(),
                        "non-finite gemm_bf16_swiglu_interleaved: {g}"
                    );
                    (g - c).abs() / c.abs().max(1.0)
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_rel_err < 1e-3,
                "gemm_bf16_swiglu_interleaved ({rows}x{inter}x{in_dim}) max_rel_err={max_rel_err}"
            );
        }

        // 2. Extreme gate activations (exp overflow/underflow safety) and unaligned buffer offsets.
        let (rows, inter, in_dim) = (5usize, 5usize, 64usize);
        let mut gate_w = vec![bf16::ZERO; inter * in_dim];
        let mut up_w = vec![bf16::ZERO; inter * in_dim];
        for (o, &target) in [-100.0f32, -25.0, 0.0, 25.0, 100.0].iter().enumerate() {
            gate_w[o * in_dim] = bf16::from_f32(target);
            up_w[o * in_dim] = bf16::from_f32(2.0);
        }
        let mut x = vec![0.0f32; rows * in_dim];
        for r in 0..rows {
            x[r * in_dim] = 1.0 + (r as f32) * 0.25;
        }

        let mut cpu_gate = vec![0.0f32; rows * inter];
        let mut cpu_up = vec![0.0f32; rows * inter];
        let mut cpu_out = vec![0.0f32; rows * inter];
        cpu_ref::linear_bf16(&x, &gate_w, rows, inter, in_dim, &mut cpu_gate).unwrap();
        cpu_ref::linear_bf16(&x, &up_w, rows, inter, in_dim, &mut cpu_up).unwrap();
        cpu_ref::swiglu(&cpu_gate, &cpu_up, &mut cpu_out).unwrap();

        let interleaved = interleave_gate_up_bf16(&gate_w, &up_w, inter, in_dim).unwrap();
        for (w_pad_elems, x_pad_elems) in [(0usize, 0usize), (4, 0), (1, 1)] {
            let mut w_pad = vec![bf16::ZERO; w_pad_elems];
            w_pad.extend_from_slice(&interleaved);
            let mut x_pad = vec![0.0f32; x_pad_elems];
            x_pad.extend_from_slice(&x);

            let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
            let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let out_buf = ctx
                .buffer_from_slice(&vec![-55.0f32; 1 + rows * inter])
                .unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemm_bf16_swiglu_interleaved(
                &enc,
                &w_buf,
                w_pad_elems * 2,
                &x_buf,
                x_pad_elems * 4,
                &out_buf,
                4,
                rows,
                inter,
                in_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let out = out_buf.as_slice::<f32>();
            assert_eq!(
                out[0], -55.0,
                "swiglu_interleaved clobbered prefix sentinel"
            );
            for (&g, &c) in out[1..1 + rows * inter].iter().zip(cpu_out.iter()) {
                assert!(g.is_finite());
                assert!(
                    (g - c).abs() / c.abs().max(1.0) < 1e-5,
                    "extreme swiglu_interleaved mismatch (w_pad={w_pad_elems}, x_pad={x_pad_elems}): g={g}, c={c}"
                );
            }
        }

        // 3. Full Qwen3.5-4B MLP gate+up shape (32 x 9216 x 2560, 288 TGs) on real GPU.
        let (rows, inter, in_dim) = (32usize, 9216usize, 2560usize);
        let mut w_buf = ctx.alloc_shared(2 * inter * in_dim * 2).unwrap();
        fill_incompressible_bf16(&mut w_buf, 0x51C0_4B00_u64);
        let x: Vec<f32> = make_f32_vec(rows * in_dim, 409)
            .into_iter()
            .map(|v| v * 0.05)
            .collect();
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let out_buf = ctx.alloc_shared(rows * inter * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_gemm_bf16_swiglu_interleaved(
            &enc, &w_buf, 0, &x_buf, 0, &out_buf, 0, rows, inter, in_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let gpu = out_buf.as_slice::<f32>();
        assert!(gpu.iter().all(|v| v.is_finite()));

        let w_slice = w_buf.as_slice::<bf16>();
        let sample_rows = [0usize, 1, 15, 16, 31];
        let sample_cols: Vec<usize> = (0..inter).step_by(97).chain([inter - 1]).collect();
        let mut max_rel_err = 0.0f64;
        for &r in &sample_rows {
            let x_row = &x[r * in_dim..(r + 1) * in_dim];
            for &o in &sample_cols {
                let g_w = &w_slice[(2 * o) * in_dim..(2 * o + 1) * in_dim];
                let u_w = &w_slice[(2 * o + 1) * in_dim..(2 * o + 2) * in_dim];
                let g_val = cpu_dot_bf16_f64(g_w, x_row);
                let u_val = cpu_dot_bf16_f64(u_w, x_row);
                let cpu_val = cpu_silu_f64(g_val) * u_val;
                let gpu_val = gpu[r * inter + o] as f64;
                let rel = (gpu_val - cpu_val).abs() / cpu_val.abs().max(1.0);
                max_rel_err = max_rel_err.max(rel);
            }
        }
        assert!(
            max_rel_err < 1e-3,
            "Qwen3.5 swiglu_interleaved ({rows}x{inter}x{in_dim}) max_rel_err={max_rel_err}"
        );
    }

    #[test]
    fn gemm_bf16_f32_split4_matches_cpu_ref_4way_3way_cross_tile_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        // 1. Exhaustive CPU f64 parity on BOTH BN=32 and BN=64 split4 kernels + auto-dispatch:
        //    4-way aligned, 4-way non-aligned crossing tile boundaries, 3-way (d3 == 0),
        //    all-4-in-one-tile, and zero-width leading/middle slices.
        let cases: &[(usize, usize, [usize; 4])] = &[
            // 4-way GDN-like aligned splits
            (32, 256, [128, 64, 32, 32]),
            (33, 133, [128, 64, 32, 32]),
            // 4-way non-aligned splits straddling both BN=32 and BN=64 tile boundaries
            (7, 133, [19, 23, 37, 11]),
            (32, 132, [1, 1, 1, 1]),
            (35, 192, [63, 65, 31, 33]),
            (64, 128, [70, 50, 40, 30]),
            // 3-way QKV-like splits (`d3 == 0`)
            (32, 256, [128, 64, 64, 0]),
            (13, 133, [50, 30, 17, 0]),
            // Zero-width leading and middle slices
            (32, 64, [0, 45, 0, 19]),
        ];

        for &(rows, in_dim, dims) in cases {
            let [d0, d1, d2, d3] = dims;
            let total_out = d0 + d1 + d2 + d3;
            let w = make_bf16_weights(total_out * in_dim, rows * 17 + total_out + in_dim);
            let x = make_f32_vec(rows * in_dim, rows * 19 + total_out * 3 + in_dim);

            let mut cpu_full = vec![0.0f32; rows * total_out];
            cpu_ref::linear_bf16(&x, &w, rows, total_out, in_dim, &mut cpu_full).unwrap();

            let slice_expected = |start_col: usize, width: usize| -> Vec<f32> {
                let mut out = Vec::with_capacity(rows * width);
                for r in 0..rows {
                    let row_base = r * total_out + start_col;
                    out.extend_from_slice(&cpu_full[row_base..row_base + width]);
                }
                out
            };
            let expected = [
                slice_expected(0, d0),
                slice_expected(d0, d1),
                slice_expected(d0 + d1, d2),
                slice_expected(d0 + d1 + d2, d3),
            ];

            let w_buf = ctx.buffer_from_slice(&w).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();

            for mode in ["bn32", "bn64", "auto"] {
                let sentinel = 1234.5f32;
                let make_out = |d: usize| -> MetalBuffer {
                    let n = (rows * d).max(4);
                    ctx.buffer_from_slice(&vec![sentinel; n]).unwrap()
                };
                let y0_buf = make_out(d0);
                let y1_buf = make_out(d1);
                let y2_buf = make_out(d2);
                let y3_buf = make_out(d3);

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                match mode {
                    "bn32" => pipes.encode_gemm_bf16_f32_split4_bn32(
                        &enc, &w_buf, 0, &x_buf, 0, &y0_buf, 0, d0, &y1_buf, 0, d1, &y2_buf, 0, d2,
                        &y3_buf, 0, d3, rows, in_dim,
                    ),
                    "bn64" => pipes.encode_gemm_bf16_f32_split4_bn64(
                        &enc, &w_buf, 0, &x_buf, 0, &y0_buf, 0, d0, &y1_buf, 0, d1, &y2_buf, 0, d2,
                        &y3_buf, 0, d3, rows, in_dim,
                    ),
                    _ => pipes.encode_gemm_bf16_f32_split4(
                        &enc, &w_buf, 0, &x_buf, 0, &y0_buf, 0, d0, &y1_buf, 0, d1, &y2_buf, 0, d2,
                        &y3_buf, 0, d3, rows, in_dim,
                    ),
                }
                enc.end();
                batch.commit_and_wait().unwrap();

                let bufs = [&y0_buf, &y1_buf, &y2_buf, &y3_buf];
                for (s_idx, (&d, (buf, exp))) in dims
                    .iter()
                    .zip(bufs.iter().zip(expected.iter()))
                    .enumerate()
                {
                    let got = buf.as_slice::<f32>();
                    if d == 0 {
                        // Zero-width slice must NEVER be written!
                        assert!(
                            got.iter().all(|&v| v == sentinel),
                            "split4 ({mode}) clobbered zero-width slice y{s_idx} for dims={dims:?}"
                        );
                    } else {
                        let max_err = got[..rows * d]
                            .iter()
                            .zip(exp.iter())
                            .map(|(&g, &c)| {
                                assert!(g.is_finite());
                                (g - c).abs()
                            })
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err < 1e-3,
                            "split4 ({mode}) slice y{s_idx} (rows={rows}, in_dim={in_dim}, dims={dims:?}) max_err={max_err}"
                        );
                    }
                }
            }

            // Also verify convenience runner & aliasing `y0` as dummy buffer for `y3` when `d3 == 0`.
            if d3 == 0 {
                let (outs, _) = pipes
                    .gemm_bf16_f32_split4(&ctx, &w, &x, d0, d1, d2, 0, rows, in_dim)
                    .expect("gemm_bf16_f32_split4 runner failed");
                assert!(outs[3].is_empty());
                for (s_idx, (out, exp)) in outs[..3].iter().zip(expected[..3].iter()).enumerate() {
                    let max_err = out
                        .iter()
                        .zip(exp.iter())
                        .map(|(&g, &c)| (g - c).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 1e-3,
                        "split4 runner y{s_idx} (dims={dims:?}) max_err={max_err}"
                    );
                }

                // Alias `y0_buf` as dummy `y3`!
                let y0_buf = ctx.alloc_shared((rows * d0).max(4) * 4).unwrap();
                let y1_buf = ctx.alloc_shared((rows * d1).max(4) * 4).unwrap();
                let y2_buf = ctx.alloc_shared((rows * d2).max(4) * 4).unwrap();
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_gemm_bf16_f32_split4(
                    &enc, &w_buf, 0, &x_buf, 0, &y0_buf, 0, d0, &y1_buf, 0, d1, &y2_buf, 0, d2,
                    &y0_buf, 0, 0, rows, in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();
                let max_err0 = y0_buf.as_slice::<f32>()[..rows * d0]
                    .iter()
                    .zip(expected[0].iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err0 < 1e-3, "split3 aliased dummy y3 corrupted y0");
            }
        }

        // 2. Unaligned byte offsets across w, x, and y0..y3.
        let (rows, in_dim) = (11usize, 133usize);
        let dims = [19usize, 23, 37, 11];
        let total_out: usize = dims.iter().sum();
        let w = make_bf16_weights(total_out * in_dim, 701);
        let x = make_f32_vec(rows * in_dim, 709);
        let mut cpu_full = vec![0.0f32; rows * total_out];
        cpu_ref::linear_bf16(&x, &w, rows, total_out, in_dim, &mut cpu_full).unwrap();

        let mut w_pad = vec![bf16::ZERO; 1];
        w_pad.extend_from_slice(&w);
        let mut x_pad = vec![0.0f32; 1];
        x_pad.extend_from_slice(&x);
        let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
        let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();

        let y_pads = [1usize, 2, 3, 1];
        let y_bufs: Vec<MetalBuffer> = dims
            .iter()
            .zip(y_pads.iter())
            .map(|(&d, &pad)| {
                ctx.buffer_from_slice(&vec![-88.0f32; pad + rows * d])
                    .unwrap()
            })
            .collect();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_gemm_bf16_f32_split4(
            &enc,
            &w_buf,
            2,
            &x_buf,
            4,
            &y_bufs[0],
            y_pads[0] * 4,
            dims[0],
            &y_bufs[1],
            y_pads[1] * 4,
            dims[1],
            &y_bufs[2],
            y_pads[2] * 4,
            dims[2],
            &y_bufs[3],
            y_pads[3] * 4,
            dims[3],
            rows,
            in_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut col_off = 0usize;
        for (s_idx, (&d, (&pad, y_buf))) in dims
            .iter()
            .zip(y_pads.iter().zip(y_bufs.iter()))
            .enumerate()
        {
            let got = y_buf.as_slice::<f32>();
            assert!(
                got[..pad].iter().all(|&v| v == -88.0),
                "split4 offset clobbered prefix of y{s_idx}"
            );
            for r in 0..rows {
                for c in 0..d {
                    let g = got[pad + r * d + c];
                    let exp = cpu_full[r * total_out + col_off + c];
                    assert!(
                        (g - exp).abs() < 1e-3,
                        "split4 offset y{s_idx}[{r},{c}] mismatch: g={g}, exp={exp}"
                    );
                }
            }
            col_off += d;
        }

        // 3. Real Qwen3.5-4B stacked projections on GPU (`BN=64` auto-dispatch):
        //    - GDN `in_proj_qkvzab`: (rows=32, in_dim=2560, d=(8192, 4096, 32, 32))
        //      (192 direct interior tiles for y0/y1 + 1 straddling tile for y2/y3!)
        //    - Full Attention `qkv_proj`: (rows=32, in_dim=2560, d=(8192, 1024, 1024, 0))
        for &(label, dims, seed) in &[
            (
                "qwen35_gdn_in_proj_qkvzab",
                [8192usize, 4096, 32, 32],
                0x9D40_0001_u64,
            ),
            (
                "qwen35_attn_qkv_proj",
                [8192usize, 1024, 1024, 0],
                0x9D40_0002_u64,
            ),
        ] {
            let (rows, in_dim) = (32usize, 2560usize);
            let total_out: usize = dims.iter().sum();
            let mut w_buf = ctx.alloc_shared(total_out * in_dim * 2).unwrap();
            fill_incompressible_bf16(&mut w_buf, seed);
            let x: Vec<f32> = make_f32_vec(rows * in_dim, total_out)
                .into_iter()
                .map(|v| v * 0.05)
                .collect();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();

            let sentinel = -999.0f32;
            let y_bufs: Vec<MetalBuffer> = dims
                .iter()
                .map(|&d| {
                    if d == 0 {
                        ctx.buffer_from_slice(&[sentinel; 16]).unwrap()
                    } else {
                        ctx.alloc_shared(rows * d * 4).unwrap()
                    }
                })
                .collect();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemm_bf16_f32_split4(
                &enc, &w_buf, 0, &x_buf, 0, &y_bufs[0], 0, dims[0], &y_bufs[1], 0, dims[1],
                &y_bufs[2], 0, dims[2], &y_bufs[3], 0, dims[3], rows, in_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let w_slice = w_buf.as_slice::<bf16>();
            let sample_rows = [0usize, 1, 15, 16, 31];
            let mut col_off = 0usize;
            for (s_idx, (&d, y_buf)) in dims.iter().zip(y_bufs.iter()).enumerate() {
                let got = y_buf.as_slice::<f32>();
                if d == 0 {
                    assert!(
                        got.iter().all(|&v| v == sentinel),
                        "{label}: zero-width y{s_idx} was modified"
                    );
                    continue;
                }
                assert!(got.iter().all(|v| v.is_finite()));
                // Check ALL columns for small slices (e.g. a/b d=32), strided for large slices.
                let step = if d <= 64 { 1 } else { 199 };
                let sample_cols: Vec<usize> = (0..d).step_by(step).chain([d - 1]).collect();
                let mut max_rel_err = 0.0f64;
                for &r in &sample_rows {
                    let x_row = &x[r * in_dim..(r + 1) * in_dim];
                    for &c in &sample_cols {
                        let w_row = &w_slice[(col_off + c) * in_dim..(col_off + c + 1) * in_dim];
                        let cpu_val = cpu_dot_bf16_f64(w_row, x_row);
                        let gpu_val = got[r * d + c] as f64;
                        let rel = (gpu_val - cpu_val).abs() / cpu_val.abs().max(1.0);
                        max_rel_err = max_rel_err.max(rel);
                    }
                }
                assert!(
                    max_rel_err < 1e-3,
                    "{label} slice y{s_idx} (d={d}) max_rel_err={max_rel_err}"
                );
                col_off += d;
            }
        }
    }

    #[test]
    fn swiglu_f32_matches_cpu_ref_including_tails_extremes_and_inplace() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for count in [1usize, 3, 4, 131, 4096, 12288] {
            let mut gate = make_f32_vec(count, count + 1);
            let up = make_f32_vec(count, count + 7);
            // Inject extreme gate magnitudes to verify exp overflow stability.
            if count >= 5 {
                gate[0] = -100.0;
                gate[1] = -25.0;
                gate[2] = 0.0;
                gate[3] = 25.0;
                gate[4] = 100.0;
            }

            let mut cpu = vec![0.0f32; count];
            cpu_ref::swiglu(&gate, &up, &mut cpu).unwrap();

            let (gpu, _) = pipes
                .swiglu_f32(&ctx, &gate, &up)
                .expect("swiglu_f32 failed");
            let max_err = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| {
                    assert!(g.is_finite(), "non-finite swiglu output: {g}");
                    (g - c).abs() / c.abs().max(1.0)
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "swiglu_f32 count={count} max_rel_err={max_err}"
            );
        }

        // Verify in-place aliasing (`out == gate`) with non-16B offset.
        let count = 131usize;
        let gate = make_f32_vec(count, 55);
        let up = make_f32_vec(count, 59);
        let mut cpu = vec![0.0f32; count];
        cpu_ref::swiglu(&gate, &up, &mut cpu).unwrap();

        let mut gate_pad = vec![0.0f32; 1];
        gate_pad.extend_from_slice(&gate);
        let mut up_pad = vec![0.0f32; 1];
        up_pad.extend_from_slice(&up);
        let gate_buf = ctx.buffer_from_slice(&gate_pad).unwrap();
        let up_buf = ctx.buffer_from_slice(&up_pad).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_swiglu_f32(&enc, &gate_buf, 4, &up_buf, 4, &gate_buf, 4, count);
        enc.end();
        batch.commit_and_wait().unwrap();

        let max_err = gate_buf.as_slice::<f32>()[1..1 + count]
            .iter()
            .zip(cpu.iter())
            .map(|(&g, &c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "in-place offset swiglu max_err={max_err}");
    }

    #[test]
    fn residual_add_f32_matches_cpu_ref_including_tails_and_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for count in [1usize, 3, 4, 131, 4096, 12291] {
            let dst_init = make_f32_vec(count, count + 3);
            let src = make_f32_vec(count, count + 11);

            let mut cpu = dst_init.clone();
            cpu_ref::residual_add(&mut cpu, &src).unwrap();

            let mut gpu = dst_init;
            pipes
                .residual_add_f32(&ctx, &mut gpu, &src)
                .expect("residual_add_f32 failed");
            assert_eq!(gpu, cpu, "residual_add_f32 mismatch for count={count}");
        }

        // Verify non-16B-aligned offset (4 bytes).
        let count = 131usize;
        let dst_init = make_f32_vec(count, 101);
        let src = make_f32_vec(count, 103);
        let mut cpu = dst_init.clone();
        cpu_ref::residual_add(&mut cpu, &src).unwrap();

        let mut dst_pad = vec![42.0f32; 1];
        dst_pad.extend_from_slice(&dst_init);
        let mut src_pad = vec![-99.0f32; 1];
        src_pad.extend_from_slice(&src);

        let dst_buf = ctx.buffer_from_slice(&dst_pad).unwrap();
        let src_buf = ctx.buffer_from_slice(&src_pad).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_residual_add_f32(&enc, &dst_buf, 4, &src_buf, 4, count);
        enc.end();
        batch.commit_and_wait().unwrap();

        assert_eq!(dst_buf.as_slice::<f32>()[0], 42.0);
        assert_eq!(&dst_buf.as_slice::<f32>()[1..1 + count], cpu.as_slice());
    }

    #[test]
    fn residual_add_rmsnorm_f32_matches_cpu_ref_fast_and_fallback_paths() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let cases = [
            // Register-cached fast path (cols <= 4096, cols % 4 == 0)
            (1usize, 4usize, false),
            (1usize, 256usize, true),
            (5usize, 2560usize, false),
            (1usize, 4096usize, true),
            (3usize, 4096usize, false),
            // General fallback path (unaligned cols or cols > 4096)
            (2usize, 131usize, true),
            (1usize, 4097usize, false),
            (2usize, 5120usize, true),
        ];

        for (rows, cols, add_one) in cases {
            let h_init = make_f32_vec(rows * cols, rows + cols);
            let delta = make_f32_vec(rows * cols, rows * 3 + cols + 5);
            let w = make_f32_vec(cols, cols + 17);
            let eps = 1e-6f32;

            let mut cpu_h = h_init.clone();
            cpu_ref::residual_add(&mut cpu_h, &delta).unwrap();
            let mut cpu_norm = vec![0.0f32; rows * cols];
            cpu_ref::rmsnorm(&cpu_h, &w, rows, cols, eps, add_one, &mut cpu_norm).unwrap();

            let mut gpu_h = h_init;
            let (gpu_norm, _) = pipes
                .residual_add_rmsnorm_f32(&ctx, &mut gpu_h, &delta, &w, rows, cols, eps, add_one)
                .expect("residual_add_rmsnorm_f32 failed");

            assert_eq!(
                gpu_h, cpu_h,
                "residual_add_rmsnorm h mismatch ({rows}x{cols}, add_one={add_one})"
            );
            let max_err = gpu_norm
                .iter()
                .zip(cpu_norm.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "residual_add_rmsnorm norm mismatch ({rows}x{cols}, add_one={add_one}): max_err={max_err}"
            );
        }

        // Unaligned 4-byte offsets fallback verification.
        let (rows, cols) = (2usize, 256usize);
        let h_init = make_f32_vec(rows * cols, 211);
        let delta = make_f32_vec(rows * cols, 223);
        let w = make_f32_vec(cols, 227);
        let mut cpu_h = h_init.clone();
        cpu_ref::residual_add(&mut cpu_h, &delta).unwrap();
        let mut cpu_norm = vec![0.0f32; rows * cols];
        cpu_ref::rmsnorm(&cpu_h, &w, rows, cols, 1e-6, true, &mut cpu_norm).unwrap();

        let mut h_pad = vec![99.0f32; 1];
        h_pad.extend_from_slice(&h_init);
        let mut d_pad = vec![-77.0f32; 1];
        d_pad.extend_from_slice(&delta);
        let mut w_pad = vec![0.0f32; 1];
        w_pad.extend_from_slice(&w);
        let h_buf = ctx.buffer_from_slice(&h_pad).unwrap();
        let d_buf = ctx.buffer_from_slice(&d_pad).unwrap();
        let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
        let out_buf = ctx.alloc_shared((1 + cpu_norm.len()) * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_residual_add_rmsnorm_f32(
            &enc, &h_buf, 4, &d_buf, 4, &w_buf, 4, &out_buf, 4, rows, cols, 1e-6, true,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        assert_eq!(h_buf.as_slice::<f32>()[0], 99.0);
        assert_eq!(
            &h_buf.as_slice::<f32>()[1..1 + cpu_h.len()],
            cpu_h.as_slice()
        );
        let max_err = out_buf.as_slice::<f32>()[1..1 + cpu_norm.len()]
            .iter()
            .zip(cpu_norm.iter())
            .map(|(&g, &c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "offset residual_add_rmsnorm max_err={max_err}"
        );
    }

    #[test]
    fn gemv_bf16_swiglu_matches_cpu_ref_across_align_modes_and_extremes() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let cases = [
            // align_mode == 2 (uint4 / vec8)
            (1usize, 8usize),
            (17usize, 256usize),
            (128usize, 2560usize),
            (385usize, 512usize),
            // align_mode == 1 (bfloat4 / vec4, cols % 8 != 0)
            (19usize, 12usize),
            (33usize, 260usize),
            // align_mode == 0 (scalar fallback)
            (13usize, 131usize),
            (7usize, 3usize),
        ];

        for (inter_dim, in_dim) in cases {
            let gate_w = make_bf16_weights(inter_dim * in_dim, inter_dim + in_dim);
            let up_w = make_bf16_weights(inter_dim * in_dim, inter_dim * 3 + in_dim + 7);
            let x = make_f32_vec(in_dim, inter_dim * 5 + in_dim);

            let mut cpu_gate = vec![0.0f32; inter_dim];
            let mut cpu_up = vec![0.0f32; inter_dim];
            let mut cpu_out = vec![0.0f32; inter_dim];
            cpu_ref::linear_bf16(&x, &gate_w, 1, inter_dim, in_dim, &mut cpu_gate).unwrap();
            cpu_ref::linear_bf16(&x, &up_w, 1, inter_dim, in_dim, &mut cpu_up).unwrap();
            cpu_ref::swiglu(&cpu_gate, &cpu_up, &mut cpu_out).unwrap();

            let interleaved = interleave_gate_up_bf16(&gate_w, &up_w, inter_dim, in_dim).unwrap();
            let (gpu_out, _) = pipes
                .gemv_bf16_swiglu(&ctx, &interleaved, &x, inter_dim, in_dim)
                .expect("gemv_bf16_swiglu failed");

            let max_rel_err = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(&g, &c)| {
                    assert!(g.is_finite(), "non-finite gemv_bf16_swiglu output: {g}");
                    (g - c).abs() / c.abs().max(1.0)
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_rel_err < 1e-3,
                "gemv_bf16_swiglu ({inter_dim}x{in_dim}) max_rel_err={max_rel_err}"
            );
        }

        // Verify extreme positive/negative gate activations (silu overflow safety) and non-16B offsets.
        let (inter_dim, in_dim) = (5usize, 64usize);
        let mut gate_w = vec![bf16::ZERO; inter_dim * in_dim];
        let mut up_w = vec![bf16::from_f32(0.5); inter_dim * in_dim];
        for (r, &target) in [-100.0f32, -25.0, 0.0, 25.0, 100.0].iter().enumerate() {
            gate_w[r * in_dim] = bf16::from_f32(target);
            up_w[r * in_dim] = bf16::from_f32(2.0);
        }
        let mut x = vec![0.0f32; in_dim];
        x[0] = 1.0;

        let mut cpu_gate = vec![0.0f32; inter_dim];
        let mut cpu_up = vec![0.0f32; inter_dim];
        let mut cpu_out = vec![0.0f32; inter_dim];
        cpu_ref::linear_bf16(&x, &gate_w, 1, inter_dim, in_dim, &mut cpu_gate).unwrap();
        cpu_ref::linear_bf16(&x, &up_w, 1, inter_dim, in_dim, &mut cpu_up).unwrap();
        cpu_ref::swiglu(&cpu_gate, &cpu_up, &mut cpu_out).unwrap();

        let interleaved = interleave_gate_up_bf16(&gate_w, &up_w, inter_dim, in_dim).unwrap();
        for (w_pad_elems, x_pad_elems) in [(0usize, 0usize), (4, 0), (1, 1)] {
            let mut w_pad = vec![bf16::ZERO; w_pad_elems];
            w_pad.extend_from_slice(&interleaved);
            let mut x_pad = vec![0.0f32; x_pad_elems];
            x_pad.extend_from_slice(&x);
            let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
            let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let out_buf = ctx.alloc_shared(inter_dim * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemv_bf16_swiglu(
                &enc,
                &w_buf,
                w_pad_elems * 2,
                &x_buf,
                x_pad_elems * 4,
                &out_buf,
                0,
                inter_dim,
                in_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            for (&g, &c) in out_buf.as_slice::<f32>().iter().zip(cpu_out.iter()) {
                assert!(g.is_finite());
                assert!(
                    (g - c).abs() / c.abs().max(1.0) < 1e-5,
                    "extreme swiglu mismatch (w_pad={w_pad_elems}, x_pad={x_pad_elems}): g={g}, c={c}"
                );
            }
        }
    }

    #[test]
    fn decode_gemv_variants_match_cpu_ref_and_uint4_unpack_is_bit_exact() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let cases = [
            // vec8 aligned (rows odd, mod-4 tail, exact multiples)
            (1usize, 8usize),
            (3usize, 64usize),
            (5usize, 2560usize),
            (17usize, 512usize),
            (129usize, 1024usize),
            // vec4 aligned, not vec8
            (15usize, 12usize),
            (23usize, 260usize),
            // scalar tail
            (13usize, 131usize),
            (7usize, 3usize),
        ];

        for (rows, cols) in cases {
            let w = make_bf16_weights(rows * cols, rows * 11 + cols);
            let x = make_f32_vec(cols, rows * 13 + cols);
            let mut cpu = vec![0.0f32; rows];
            cpu_ref::linear_bf16(&x, &w, 1, rows, cols, &mut cpu).unwrap();

            let w_buf = ctx.buffer_from_slice(&w).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();

            let run_variant = |name: &str, encode: &dyn Fn(&ComputeEncoder, &MetalBuffer)| {
                let y_buf = ctx.alloc_shared(rows * 4).unwrap();
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                encode(&enc, &y_buf);
                enc.end();
                batch.commit_and_wait().unwrap();
                let max_err = y_buf
                    .as_slice::<f32>()
                    .iter()
                    .zip(cpu.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1e-3, "{name} ({rows}x{cols}) max_err={max_err}");
            };

            run_variant("gemv_bf16_2row", &|enc, y| {
                pipes.encode_gemv_bf16_2row(enc, &w_buf, 0, &x_buf, 0, y, 0, rows, cols);
            });
            run_variant("gemv_bf16_uint4_2row", &|enc, y| {
                pipes.encode_gemv_bf16_uint4_2row(enc, &w_buf, 0, &x_buf, 0, y, 0, rows, cols);
            });
            run_variant("gemv_bf16_4row", &|enc, y| {
                pipes.encode_gemv_bf16_4row(enc, &w_buf, 0, &x_buf, 0, y, 0, rows, cols);
            });
            run_variant("gemv_bf16_uint4_4row", &|enc, y| {
                pipes.encode_gemv_bf16_uint4_4row(enc, &w_buf, 0, &x_buf, 0, y, 0, rows, cols);
            });
            run_variant("gemv_bf16_fast", &|enc, y| {
                pipes.encode_gemv_bf16_fast(enc, &w_buf, 0, &x_buf, 0, y, 0, rows, cols);
            });
        }

        // Verify unaligned byte offsets (`w_offset = 2, 8`, `x_offset = 4`) on uint4 variants.
        let (rows, cols) = (19usize, 64usize);
        let w = make_bf16_weights(rows * cols, 501);
        let x = make_f32_vec(cols, 503);
        let mut cpu = vec![0.0f32; rows];
        cpu_ref::linear_bf16(&x, &w, 1, rows, cols, &mut cpu).unwrap();
        for (w_pad_elems, x_pad_elems) in [(4usize, 0usize), (1, 0), (0, 1)] {
            let mut w_pad = vec![bf16::ZERO; w_pad_elems];
            w_pad.extend_from_slice(&w);
            let mut x_pad = vec![0.0f32; x_pad_elems];
            x_pad.extend_from_slice(&x);
            let w_buf = ctx.buffer_from_slice(&w_pad).unwrap();
            let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let y_buf = ctx.alloc_shared(rows * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemv_bf16_uint4_2row(
                &enc,
                &w_buf,
                w_pad_elems * 2,
                &x_buf,
                x_pad_elems * 4,
                &y_buf,
                0,
                rows,
                cols,
            );
            enc.end();
            batch.commit_and_wait().unwrap();
            let max_err = y_buf
                .as_slice::<f32>()
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "offset uint4_2row (w_pad={w_pad_elems}, x_pad={x_pad_elems}) max_err={max_err}"
            );
        }

        // Exhaustive bit-exactness test for `unpack_bf16x8` across ALL 65,280 finite BF16 bit
        // patterns (65,024 normal values + 256 zero/subnormal values) across every lane 0..8 of a
        // 128-bit `uint4`. Normal values must match `half::bf16::to_f32()` bit-for-bit; subnormals
        // (`< 2^-126`) flush to zero in Apple GPU FP32 FMA and must match native `core::gemv_bf16`
        // bit-for-bit.
        let mut finite_bf16 = Vec::with_capacity(65_280);
        for bits in 0u16..=u16::MAX {
            if (bits & 0x7F80) != 0x7F80 {
                finite_bf16.push(bf16::from_bits(bits));
            }
        }
        assert_eq!(finite_bf16.len(), 65_280);
        let test_rows = finite_bf16.len() / 8; // 8,160 rows x 8 cols (exact multiple of 8!)
        let w_buf = ctx.buffer_from_slice(&finite_bf16).unwrap();
        let y_uint4 = ctx.alloc_shared(test_rows * 4).unwrap();
        let y_native = ctx.alloc_shared(test_rows * 4).unwrap();

        for lane in 0..8usize {
            let mut x_one_hot = [0.0f32; 8];
            x_one_hot[lane] = 1.0;
            let x_buf = ctx.buffer_from_slice(&x_one_hot).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes
                .encode_gemv_bf16_uint4_2row(&enc, &w_buf, 0, &x_buf, 0, &y_uint4, 0, test_rows, 8);
            ctx.encode_gemv_bf16(&enc, &w_buf, 0, &x_buf, 0, &y_native, 0, test_rows, 8);
            enc.end();
            batch.commit_and_wait().unwrap();

            let gpu = y_uint4.as_slice::<f32>();
            let native = y_native.as_slice::<f32>();
            for r in 0..test_rows {
                let raw = finite_bf16[r * 8 + lane];
                let bits = raw.to_bits();
                let exp = bits & 0x7F80;
                if exp == 0 {
                    // Zero or subnormal (< 2^-126): Apple GPU FP32 ALU flushes subnormals to 0.
                    assert_eq!(
                        gpu[r].to_bits(),
                        native[r].to_bits(),
                        "uint4 vs native bfloat4 mismatch on zero/subnormal row={r} lane={lane} bits={bits:#06x}"
                    );
                } else {
                    let expected = raw.to_f32();
                    assert_eq!(
                        gpu[r].to_bits(),
                        expected.to_bits(),
                        "uint4 bf16 bit-unpack mismatch at row={r} lane={lane} bits={bits:#06x}: gpu={:#010x} != expected={:#010x}",
                        gpu[r].to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn lm_head_bf16_fused_argmax_lse_matches_cpu_ref_including_4099x256_and_tails() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for (vocab_size, hidden_size) in [
            (1usize, 16usize),
            (3usize, 131usize),
            (17usize, 12usize),
            (127usize, 64usize),
            (128usize, 64usize),
            (129usize, 64usize),
            (513usize, 131usize),
            (4099usize, 256usize),
        ] {
            let w = make_bf16_weights(vocab_size * hidden_size, vocab_size + hidden_size);
            let x = make_f32_vec(hidden_size, vocab_size * 3 + 5);

            let mut cpu_logits = vec![0.0f32; vocab_size];
            cpu_ref::linear_bf16(&x, &w, 1, vocab_size, hidden_size, &mut cpu_logits).unwrap();
            let (cpu_lse, _) = cpu_ref::log_softmax_and_lse(&cpu_logits).unwrap();
            let cpu_argmax =
                cpu_ref::sample_token(&cpu_logits, &[], &cpu_ref::SamplingParams::default())
                    .unwrap();
            let cpu_max = cpu_logits[cpu_argmax as usize];

            let (gpu, _) = pipes
                .lm_head_bf16_fused_argmax_lse(&ctx, &w, &x, vocab_size, hidden_size)
                .expect("lm_head_bf16_fused_argmax_lse failed");

            assert_eq!(
                gpu.argmax_idx, cpu_argmax,
                "argmax mismatch for vocab={vocab_size}, hidden={hidden_size}: gpu={gpu:?}, cpu_argmax={cpu_argmax}, cpu_max={cpu_max}"
            );
            assert!(
                (gpu.max_logit - cpu_max).abs() < 1e-3,
                "max_logit mismatch for vocab={vocab_size}, hidden={hidden_size}: gpu={}, cpu={}",
                gpu.max_logit,
                cpu_max
            );
            assert!(
                (gpu.logsumexp as f64 - cpu_lse).abs() < 1e-3,
                "logsumexp mismatch for vocab={vocab_size}, hidden={hidden_size}: gpu={}, cpu={}",
                gpu.logsumexp,
                cpu_lse
            );
        }

        // All-negative logits test (ensuring `-INFINITY` init and rescaling handle negative peaks).
        let (vocab_size, hidden_size) = (517usize, 64usize);
        let w: Vec<bf16> = (0..vocab_size * hidden_size)
            .map(|i| bf16::from_f32(-0.2 - ((i % 29) as f32) * 0.01))
            .collect();
        let x = vec![1.0f32; hidden_size];
        let mut cpu_logits = vec![0.0f32; vocab_size];
        cpu_ref::linear_bf16(&x, &w, 1, vocab_size, hidden_size, &mut cpu_logits).unwrap();
        assert!(cpu_logits.iter().all(|&v| v < -10.0));
        let (cpu_lse, _) = cpu_ref::log_softmax_and_lse(&cpu_logits).unwrap();
        let cpu_argmax =
            cpu_ref::sample_token(&cpu_logits, &[], &cpu_ref::SamplingParams::default()).unwrap();

        let (gpu, _) = pipes
            .lm_head_bf16_fused_argmax_lse(&ctx, &w, &x, vocab_size, hidden_size)
            .unwrap();
        assert_eq!(gpu.argmax_idx, cpu_argmax);
        assert!(
            (gpu.logsumexp as f64 - cpu_lse).abs() < 1e-3,
            "all-negative logsumexp mismatch: gpu={}, cpu={}",
            gpu.logsumexp,
            cpu_lse
        );
    }

    #[test]
    fn lm_head_bf16_fused_exact_tie_breaking_prefers_smallest_index() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let vocab_size = 4099usize;
        let hidden_size = 256usize;
        let x = vec![1.0f32; hidden_size];

        // Helper that places identical peak rows (dot = 16.0) at `tied_indices` and smaller rows elsewhere.
        let run_tie_case = |tied_indices: &[usize]| {
            let mut w = vec![bf16::from_f32(-0.01); vocab_size * hidden_size];
            for &row in tied_indices {
                // Exact power-of-two BF16 weights so dot product is bit-exact across CPU and GPU.
                for c in 0..32 {
                    w[row * hidden_size + c] = bf16::from_f32(0.5);
                }
                for c in 32..hidden_size {
                    w[row * hidden_size + c] = bf16::from_f32(0.0);
                }
            }

            let mut cpu_logits = vec![0.0f32; vocab_size];
            cpu_ref::linear_bf16(&x, &w, 1, vocab_size, hidden_size, &mut cpu_logits).unwrap();
            let (cpu_lse, _) = cpu_ref::log_softmax_and_lse(&cpu_logits).unwrap();
            let cpu_argmax =
                cpu_ref::sample_token(&cpu_logits, &[], &cpu_ref::SamplingParams::default())
                    .unwrap();

            let (gpu, _) = pipes
                .lm_head_bf16_fused_argmax_lse(&ctx, &w, &x, vocab_size, hidden_size)
                .unwrap();

            let expected_idx = *tied_indices.iter().min().unwrap() as u32;
            assert_eq!(cpu_argmax, expected_idx);
            assert_eq!(
                gpu.argmax_idx, expected_idx,
                "tie-breaking failed for tied_indices={tied_indices:?}: got {}",
                gpu.argmax_idx
            );
            assert!(
                (gpu.max_logit - 16.0).abs() < 1e-5,
                "max_logit mismatch: {}",
                gpu.max_logit
            );
            assert!(
                (gpu.logsumexp as f64 - cpu_lse).abs() < 1e-3,
                "tie logsumexp mismatch: gpu={}, cpu={}",
                gpu.logsumexp,
                cpu_lse
            );
        };

        // 1. Tie within the same simdgroup.
        run_tie_case(&[12, 20, 44]);
        // 2. Tie across different simdgroups inside the same threadgroup.
        run_tie_case(&[3, 1, 2, 0]);
        run_tie_case(&[3, 1, 2]);
        // 3. Tie across different threadgroups spanning the full 4099-row vocab.
        run_tie_case(&[4098, 2048, 130, 512]);
        // 4. Unique maximum at the very last vocabulary index.
        run_tie_case(&[vocab_size - 1]);

        // 5. All rows completely identical -> argmax must be 0, logsumexp = val + ln(vocab_size).
        let w_all_equal = vec![bf16::from_f32(0.015625); vocab_size * hidden_size];
        let mut cpu_logits = vec![0.0f32; vocab_size];
        cpu_ref::linear_bf16(
            &x,
            &w_all_equal,
            1,
            vocab_size,
            hidden_size,
            &mut cpu_logits,
        )
        .unwrap();
        let (cpu_lse, _) = cpu_ref::log_softmax_and_lse(&cpu_logits).unwrap();
        let (gpu, _) = pipes
            .lm_head_bf16_fused_argmax_lse(&ctx, &w_all_equal, &x, vocab_size, hidden_size)
            .unwrap();
        assert_eq!(gpu.argmax_idx, 0);
        assert!(
            (gpu.logsumexp as f64 - cpu_lse).abs() < 1e-3,
            "all-equal logsumexp mismatch: gpu={}, cpu={}",
            gpu.logsumexp,
            cpu_lse
        );
    }

    #[test]
    fn lm_head_bf16_fused_all_nan_clamps_sentinel_argmax_to_zero() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        for vocab_size in [1usize, 37, 257] {
            let hidden_size = 64usize;
            let w = make_bf16_weights(vocab_size * hidden_size, vocab_size + 11);
            let x = vec![f32::NAN; hidden_size];
            let (gpu, _) = pipes
                .lm_head_bf16_fused_argmax_lse(&ctx, &w, &x, vocab_size, hidden_size)
                .expect("lm_head_bf16_fused_argmax_lse failed on all-NaN input");
            assert_eq!(
                gpu.argmax_idx, 0,
                "all-NaN lm_head_reduce_stats must clamp sentinel 0xFFFFFFFF -> 0 (vocab={vocab_size})"
            );
        }
    }

    #[test]
    fn lm_head_flash_gumbel_matches_cpu_ref_and_statistical_softmax() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        // 1. Deterministic CPU-ref parity across align modes (0, 1, 2), vocab tails, and T=0 / T>0.
        for (vocab_size, hidden_size) in [
            (1usize, 8usize),
            (3usize, 131usize),
            (19usize, 12usize),
            (127usize, 64usize),
            (129usize, 64usize),
            (4099usize, 256usize),
        ] {
            let w = make_bf16_weights(vocab_size * hidden_size, vocab_size + hidden_size + 7);
            let x = make_f32_vec(hidden_size, vocab_size * 5 + 11);

            for &(temp, seed, step) in &[
                (0.0f32, 0u64, 0u64),
                (0.7f32, 42u64, 0u64),
                (1.0f32, 0xDEAD_BEEF_CAFE_BABEu64, 17u64),
                (1.4f32, 999u64, 3u64),
            ] {
                let cpu =
                    cpu_flash_gumbel_sample(&w, &x, vocab_size, hidden_size, temp, seed, step);
                let (gpu, _) = pipes
                    .lm_head_bf16_flash_gumbel_sample(
                        &ctx,
                        &w,
                        &x,
                        vocab_size,
                        hidden_size,
                        temp,
                        seed,
                        step,
                    )
                    .expect("lm_head_bf16_flash_gumbel_sample failed");
                assert_eq!(
                    gpu, cpu,
                    "flash_gumbel mismatch (vocab={vocab_size}, hidden={hidden_size}, T={temp}, seed={seed:#x}, step={step}): gpu={gpu} != cpu={cpu}"
                );
            }
        }

        // 2. Statistical verification: 2,000 seeds on a 16-token toy vocab must match exact
        //    softmax p_k = exp(l_k / T) / Z within 3 sigma (chi-square and per-token z-scores).
        let vocab_size = 16usize;
        let hidden_size = 64usize;
        let temperature = 0.85f32;
        let num_trials = 2_000usize;

        // Exact power-of-two BF16 weights on col 0 so logits are exact known values spanning [-0.5, 2.5].
        let target_logits: [f32; 16] = [
            2.50, 2.00, 1.75, 1.50, 1.25, 1.00, 0.75, 0.50, 0.25, 0.00, -0.25, 0.50, 1.00, 1.50,
            0.00, -0.50,
        ];
        let mut w = vec![bf16::ZERO; vocab_size * hidden_size];
        for (r, &l) in target_logits.iter().enumerate() {
            w[r * hidden_size] = bf16::from_f32(l);
        }
        let mut x = vec![0.0f32; hidden_size];
        x[0] = 1.0;

        let max_l = target_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let unnorm: Vec<f64> = target_logits
            .iter()
            .map(|&l| (((l as f64) - max_l) / (temperature as f64)).exp())
            .collect();
        let z: f64 = unnorm.iter().sum();
        let probs: Vec<f64> = unnorm.iter().map(|&u| u / z).collect();

        let w_buf = ctx.buffer_from_slice(&w).unwrap();
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let scratch = ctx
            .alloc_private(MlpHeadPipelines::flash_gumbel_scratch_bytes(vocab_size))
            .unwrap();
        let out_tokens = ctx.alloc_shared(num_trials * 4).unwrap();

        // Encode all 2,000 independent seeds in ONE serial Metal command buffer!
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        for s in 0..num_trials {
            pipes.encode_lm_head_flash_gumbel_sample(
                &enc,
                &w_buf,
                0,
                &x_buf,
                0,
                &scratch,
                0,
                &out_tokens,
                s * 4,
                vocab_size,
                hidden_size,
                temperature,
                0x1337_0000_0000_0000u64 + (s as u64),
                7,
            );
        }
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut counts = [0usize; 16];
        for &tok in out_tokens.as_slice::<u32>() {
            assert!(
                (tok as usize) < vocab_size,
                "FlashSampling emitted out-of-range token {tok}"
            );
            counts[tok as usize] += 1;
        }

        let mut chi2 = 0.0f64;
        let mut max_z = 0.0f64;
        for k in 0..vocab_size {
            let expected = (num_trials as f64) * probs[k];
            let obs = counts[k] as f64;
            let diff = obs - expected;
            chi2 += (diff * diff) / expected;
            let sd = ((num_trials as f64) * probs[k] * (1.0 - probs[k])).sqrt();
            let z_score = diff.abs() / sd;
            max_z = max_z.max(z_score);
        }
        // df = 15: mean = 15.0, std = sqrt(30) ≈ 5.477, mean + 3*std ≈ 31.43.
        assert!(
            chi2 < 31.43,
            "FlashSampling chi-square failed 3-sigma check: chi2={chi2:.3} (df=15), max_z={max_z:.3}, counts={counts:?}"
        );
        assert!(
            max_z < 3.0,
            "FlashSampling per-token z-score exceeded 3 sigma: max_z={max_z:.3}, chi2={chi2:.3}, counts={counts:?}"
        );
    }

    #[test]
    fn single_command_buffer_chains_embed_mlp_residual_and_fused_lm_head() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        let vocab_size = 521usize;
        let hidden = 128usize;
        let inter = 384usize;

        let scale_bf16 = |len: usize, seed: usize, scale: f32| -> Vec<bf16> {
            (0..len)
                .map(|i| {
                    let v =
                        (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0) * scale;
                    bf16::from_f32(v)
                })
                .collect()
        };

        let embed_w = scale_bf16(vocab_size * hidden, 1, 0.02);
        let norm_w: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32 * 0.13).cos()) * 0.15)
            .collect();
        let gate_w = scale_bf16(inter * hidden, 2, 0.004);
        let up_w = scale_bf16(inter * hidden, 3, 0.004);
        let down_w = scale_bf16(hidden * inter, 4, 0.003);
        let lm_w = scale_bf16(vocab_size * hidden, 5, 0.01);

        let embed_buf = ctx.buffer_from_slice(&embed_w).unwrap();
        let norm_w_buf = ctx.upload_private(&norm_w).unwrap();
        let gate_w_buf = ctx.upload_private(&gate_w).unwrap();
        let up_w_buf = ctx.upload_private(&up_w).unwrap();
        let down_w_buf = ctx.upload_private(&down_w).unwrap();
        let lm_w_buf = ctx.upload_private(&lm_w).unwrap();

        for token_ids in [vec![17u32], vec![5u32, 42, 520, 0, 128, 311, 77, 9, 255]] {
            let seq_len = token_ids.len();
            let ids_buf = ctx.buffer_from_slice(&token_ids).unwrap();
            let h_buf = ctx.alloc_private(seq_len * hidden * 4).unwrap();
            let norm_buf = ctx.alloc_private(seq_len * hidden * 4).unwrap();
            let gate_buf = ctx.alloc_private(seq_len * inter * 4).unwrap();
            let up_buf = ctx.alloc_private(seq_len * inter * 4).unwrap();
            let swiglu_buf = ctx.alloc_private(seq_len * inter * 4).unwrap();
            let down_buf = ctx.alloc_private(seq_len * hidden * 4).unwrap();
            let lm_scratch = ctx
                .alloc_private(MlpHeadPipelines::lm_head_scratch_bytes(vocab_size))
                .unwrap();
            let lm_result = ctx
                .alloc_shared(std::mem::size_of::<LmHeadResult>())
                .unwrap();

            // Encode the full block into ONE serial Metal command buffer.
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_embed_gather_bf16(
                &enc, &embed_buf, 0, &ids_buf, 0, &h_buf, 0, vocab_size, hidden, seq_len,
            );
            ctx.encode_rmsnorm_f32(
                &enc,
                &h_buf,
                0,
                &norm_w_buf,
                0,
                &norm_buf,
                0,
                seq_len,
                hidden,
                1e-6,
                true,
            );
            pipes.encode_linear_bf16(
                &ctx,
                &enc,
                &gate_w_buf,
                0,
                &norm_buf,
                0,
                &gate_buf,
                0,
                seq_len,
                inter,
                hidden,
            );
            pipes.encode_linear_bf16(
                &ctx, &enc, &up_w_buf, 0, &norm_buf, 0, &up_buf, 0, seq_len, inter, hidden,
            );
            pipes.encode_swiglu_f32(
                &enc,
                &gate_buf,
                0,
                &up_buf,
                0,
                &swiglu_buf,
                0,
                seq_len * inter,
            );
            pipes.encode_linear_bf16(
                &ctx,
                &enc,
                &down_w_buf,
                0,
                &swiglu_buf,
                0,
                &down_buf,
                0,
                seq_len,
                hidden,
                inter,
            );
            pipes.encode_residual_add_f32(&enc, &h_buf, 0, &down_buf, 0, seq_len * hidden);
            // Run fused lm_head on the final token's hidden vector using byte offset!
            let last_tok_offset = (seq_len - 1) * hidden * std::mem::size_of::<f32>();
            pipes.encode_lm_head_fused_argmax_lse(
                &enc,
                &lm_w_buf,
                0,
                &h_buf,
                last_tok_offset,
                &lm_scratch,
                0,
                &lm_result,
                0,
                vocab_size,
                hidden,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            // CPU f64 reference
            let mut h = vec![0.0f32; seq_len * hidden];
            cpu_ref::embed_gather_bf16(&embed_w, vocab_size, hidden, &token_ids, &mut h).unwrap();
            let mut h_norm = vec![0.0f32; seq_len * hidden];
            cpu_ref::rmsnorm(&h, &norm_w, seq_len, hidden, 1e-6, true, &mut h_norm).unwrap();
            let mut gate = vec![0.0f32; seq_len * inter];
            let mut up = vec![0.0f32; seq_len * inter];
            let mut sw = vec![0.0f32; seq_len * inter];
            let mut down = vec![0.0f32; seq_len * hidden];
            cpu_ref::linear_bf16(&h_norm, &gate_w, seq_len, inter, hidden, &mut gate).unwrap();
            cpu_ref::linear_bf16(&h_norm, &up_w, seq_len, inter, hidden, &mut up).unwrap();
            cpu_ref::swiglu(&gate, &up, &mut sw).unwrap();
            cpu_ref::linear_bf16(&sw, &down_w, seq_len, hidden, inter, &mut down).unwrap();
            cpu_ref::residual_add(&mut h, &down).unwrap();

            let last_h = &h[(seq_len - 1) * hidden..seq_len * hidden];
            let mut logits = vec![0.0f32; vocab_size];
            cpu_ref::linear_bf16(last_h, &lm_w, 1, vocab_size, hidden, &mut logits).unwrap();
            let (cpu_lse, _) = cpu_ref::log_softmax_and_lse(&logits).unwrap();
            let cpu_argmax =
                cpu_ref::sample_token(&logits, &[], &cpu_ref::SamplingParams::default()).unwrap();

            let gpu_res = lm_result.as_slice::<LmHeadResult>()[0];
            assert_eq!(
                gpu_res.argmax_idx, cpu_argmax,
                "chained block seq_len={seq_len} argmax mismatch"
            );
            assert!(
                (gpu_res.logsumexp as f64 - cpu_lse).abs() < 1e-3,
                "chained block seq_len={seq_len} logsumexp mismatch: gpu={}, cpu={}",
                gpu_res.logsumexp,
                cpu_lse
            );
        }
    }

    #[test]
    #[ignore = "GPU throughput microbenchmark on Qwen3.5-9B dimensions"]
    fn bench_fused_lm_head_and_prefill_gemm_gpu_timing() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");

        // 1. Fused lm_head on full Qwen3.5-9B vocabulary (248320 x 4096, 2.034 GB incompressible weights).
        let vocab = 248_320usize;
        let hidden = 4096usize;
        let mut w_lm = ctx.alloc_shared(vocab * hidden * 2).unwrap();
        let mut x_lm = ctx.alloc_shared(hidden * 4).unwrap();
        let scratch = ctx
            .alloc_private(MlpHeadPipelines::lm_head_scratch_bytes(vocab))
            .unwrap();
        let result = ctx
            .alloc_shared(std::mem::size_of::<LmHeadResult>())
            .unwrap();

        fill_incompressible_bf16(&mut w_lm, 0xA1B2_C3D4_E5F6_0718);
        for (i, v) in x_lm.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i % 17) as f32 - 8.0) * 0.01;
        }

        let run_lm = || {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_lm_head_fused_argmax_lse(
                &enc, &w_lm, 0, &x_lm, 0, &scratch, 0, &result, 0, vocab, hidden,
            );
            enc.end();
            batch.commit_and_wait().unwrap()
        };
        let _ = run_lm();
        let mut times = Vec::new();
        for _ in 0..7 {
            times.push(run_lm().gpu_ms);
        }
        let med_ms = median_f64(times);
        let bytes = (vocab * hidden * 2 + hidden * 4) as f64;
        let gb_s = bytes / (med_ms * 1e6);
        let foot_gib =
            crate::current_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0_f64.powi(3));
        eprintln!(
            "fused lm_head ({vocab}x{hidden}): median_gpu={med_ms:.3} ms, {gb_s:.1} GB/s, phys_footprint={foot_gib:.2} GiB"
        );

        // 2. Prefill GEMM on Qwen3.5 MLP gate_proj (12288 x 4096) for rows = 1, 8, 32, 64, 128.
        let out_dim = 12_288usize;
        let in_dim = 4096usize;
        let mut w_mlp = ctx.alloc_shared(out_dim * in_dim * 2).unwrap();
        fill_incompressible_bf16(&mut w_mlp, 0xCAFE_BABE_1234_5678);
        for rows in [1usize, 8, 32, 64, 128] {
            let mut x_buf = ctx.alloc_shared(rows * in_dim * 4).unwrap();
            for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i % 19) as f32 - 9.0) * 0.01;
            }
            let y_buf = ctx.alloc_shared(rows * out_dim * 4).unwrap();
            let run_lin = || {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_linear_bf16(
                    &ctx, &enc, &w_mlp, 0, &x_buf, 0, &y_buf, 0, rows, out_dim, in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap()
            };
            let _ = run_lin();
            let mut ts = Vec::new();
            for _ in 0..7 {
                ts.push(run_lin().gpu_ms);
            }
            let m_ms = median_f64(ts);
            let flops = 2.0 * (rows as f64) * (out_dim as f64) * (in_dim as f64);
            let tflops = flops / (m_ms * 1e9);
            let w_bytes = (out_dim * in_dim * 2 + rows * in_dim * 4 + rows * out_dim * 4) as f64;
            let eff_gb_s = w_bytes / (m_ms * 1e6);
            eprintln!(
                "linear_bf16 (rows={rows:3}, {out_dim}x{in_dim}): median_gpu={m_ms:.3} ms, {eff_gb_s:.1} GB/s, {tflops:.2} TFLOPS"
            );
        }
    }

    #[test]
    #[ignore = "M1.5 Research Lab hardware race: GEMV variants, SwiGLU/RMSNorm fusion, and FlashSampling"]
    fn bench_m15_gemv_fusion_and_flash_sampling() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines::new failed");
        let sample_pipes = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        let info = ctx.device_info();
        let copy_bw = ctx
            .bench_copy_bandwidth(256 * 1024 * 1024, 7)
            .expect("copy bandwidth probe failed");
        eprintln!("\n=== M1.5 Wild GEMV & Fusion Lab on {} ===", info.name);
        eprintln!(
            "Baseline copy_bandwidth_f4 (512 MiB moved): {:.3} ms | {:.1} GB/s",
            copy_bw.median_gpu_ms, copy_bw.median_gb_s
        );

        // Helper to time a single-dispatch or batched GPU operation (warmup + 11 runs, median GPU ms).
        let measure_ms = |iters: usize, f: &dyn Fn() -> GpuTiming| -> f64 {
            for _ in 0..3 {
                let _ = f();
            }
            let mut ts = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = f();
                ts.push(if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms });
            }
            median_f64(ts)
        };

        // --------------------------------------------------------------------
        // 1. Decode BF16 GEMV Hardware Race (Cold-SLC Ring + Batched Command Buffer + Round-Robin)
        //    Rotates through >= 256 MB of distinct high-entropy SplitMix64 weight matrices
        //    inside ONE MTLCommandBuffer per measurement so:
        //      - M4 Max's 48 MB SLC is completely defeated (true cold-DRAM reads, like 32 layers)
        //      - GPU stays at 100% boost duty cycle (no inter-dispatch DVFS downclocking!)
        //      - Round-robin interleaving cancels any thermal drift across variants A..E.
        // --------------------------------------------------------------------
        eprintln!(
            "\n--- 1. Decode BF16 GEMV Variant Race (Cold-SLC Ring >= 256 MB, SplitMix64 Weights) ---"
        );
        for &(rows, cols, ring_count, batch_reps) in &[
            (9_216usize, 2_560usize, 6usize, 18usize), // 6 * 47.2 MB = 283 MB ring
            (12_288usize, 4_096usize, 3usize, 12usize), // 3 * 100.7 MB = 302 MB ring
            (248_320usize, 2_560usize, 1usize, 3usize), // 1.27 GB >> 48 MB SLC
        ] {
            let mut w_ring = Vec::with_capacity(ring_count);
            for k in 0..ring_count {
                let mut w_buf = ctx.alloc_shared(rows * cols * 2).unwrap();
                fill_incompressible_bf16(
                    &mut w_buf,
                    0xD1B5_4A32_D192_ED03u64
                        ^ ((rows as u64) << 16)
                        ^ ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                w_ring.push(w_buf);
            }
            let mut x_buf = ctx.alloc_shared(cols * 4).unwrap();
            let y_buf = ctx.alloc_shared(rows * 4).unwrap();
            for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i % 23) as f32 - 11.0) * 0.01;
            }

            let bytes_per_call = (rows * cols * 2 + cols * 4 + rows * 4) as f64;
            eprintln!(
                "\nShape [{rows} x {cols}] ({:.2} MB/mat, {ring_count}x ring = {:.0} MB, {batch_reps} calls/batch):",
                (rows * cols * 2) as f64 / 1e6,
                (ring_count * rows * cols * 2) as f64 / 1e6,
            );

            let variant_names = [
                "A: core::gemv_bf16 (1row, bfloat4)",
                "B: gemv_bf16_2row (2row, bfloat4)",
                "C: gemv_bf16_uint4_2row (2row, 128b uint4)",
                "D: gemv_bf16_4row (4row, bfloat4)",
                "E: gemv_bf16_uint4_4row (4row, 128b uint4)",
            ];

            let run_variant_batch = |v_idx: usize| -> f64 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for rep in 0..batch_reps {
                    let w_buf = &w_ring[rep % ring_count];
                    match v_idx {
                        0 => ctx.encode_gemv_bf16(&enc, w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols),
                        1 => pipes.encode_gemv_bf16_2row(
                            &enc, w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols,
                        ),
                        2 => pipes.encode_gemv_bf16_uint4_2row(
                            &enc, w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols,
                        ),
                        3 => pipes.encode_gemv_bf16_4row(
                            &enc, w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols,
                        ),
                        4 => pipes.encode_gemv_bf16_uint4_4row(
                            &enc, w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols,
                        ),
                        _ => unreachable!(),
                    }
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                (if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms }) / (batch_reps as f64)
            };

            // Warmup all variants once.
            for v_idx in 0..variant_names.len() {
                let _ = run_variant_batch(v_idx);
            }
            // Interleaved round-robin trials.
            let num_rounds = 7usize;
            let mut samples = vec![Vec::with_capacity(num_rounds); variant_names.len()];
            for _ in 0..num_rounds {
                for (v_idx, slot) in samples.iter_mut().enumerate() {
                    slot.push(run_variant_batch(v_idx));
                }
            }

            for (name, ts) in variant_names.iter().zip(samples) {
                let med_ms = median_f64(ts);
                let gb_s = bytes_per_call / (med_ms * 1e6);
                let pct = 100.0 * gb_s / copy_bw.median_gb_s;
                eprintln!("  {name:<44} {med_ms:7.4} ms | {gb_s:6.1} GB/s ({pct:5.1}% copy)");
            }
        }

        // --------------------------------------------------------------------
        // 2. Fused residual_add_rmsnorm_f32 vs unfused (64 calls = 32 layers/tok)
        // --------------------------------------------------------------------
        eprintln!(
            "\n--- 2. Fused residual_add_rmsnorm_f32 vs Unfused (64 dispatches = 32 layers) ---"
        );
        for &cols in &[2_560usize, 4_096usize] {
            let h_buf = ctx.alloc_private(cols * 4).unwrap();
            let d_buf = ctx.alloc_private(cols * 4).unwrap();
            let w_buf = ctx.alloc_private(cols * 4).unwrap();
            let out_buf = ctx.alloc_private(cols * 4).unwrap();
            let batch_init = ctx.begin_batch().unwrap();
            batch_init.blit_fill(&h_buf, 0, cols * 4, 0x3C).unwrap();
            batch_init.blit_fill(&d_buf, 0, cols * 4, 0x3B).unwrap();
            batch_init.blit_fill(&w_buf, 0, cols * 4, 0x3F).unwrap();
            batch_init.commit_and_wait().unwrap();

            let unfused_ms = measure_ms(15, &|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for _ in 0..64 {
                    pipes.encode_residual_add_f32(&enc, &h_buf, 0, &d_buf, 0, cols);
                    ctx.encode_rmsnorm_f32(
                        &enc, &h_buf, 0, &w_buf, 0, &out_buf, 0, 1, cols, 1e-6, true,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            });
            let fused_ms = measure_ms(15, &|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for _ in 0..64 {
                    pipes.encode_residual_add_rmsnorm_f32(
                        &enc, &h_buf, 0, &d_buf, 0, &w_buf, 0, &out_buf, 0, 1, cols, 1e-6, true,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            });
            eprintln!(
                "  cols={cols:4} (64x/tok): unfused={unfused_ms:.4} ms -> fused={fused_ms:.4} ms ({:.2}x speedup, saves {:.3} ms/tok)",
                unfused_ms / fused_ms,
                unfused_ms - fused_ms
            );
        }

        // --------------------------------------------------------------------
        // 3. Fused gemv_bf16_swiglu vs Unfused Gate+Up GEMV + SwiGLU (Cold-SLC Ring)
        // --------------------------------------------------------------------
        eprintln!(
            "\n--- 3. Fused gemv_bf16_swiglu vs Unfused Gate+Up GEMV + swiglu_f32 (Cold-SLC Ring) ---"
        );
        for &(inter_dim, in_dim, ring_count, batch_reps) in &[
            (9_216usize, 2_560usize, 3usize, 12usize), // 3 * 94.4 MB = 283 MB
            (12_288usize, 4_096usize, 2usize, 8usize), // 2 * 201.3 MB = 403 MB
        ] {
            let mut w_ring = Vec::with_capacity(ring_count);
            for k in 0..ring_count {
                let mut w_buf = ctx.alloc_shared(2 * inter_dim * in_dim * 2).unwrap();
                fill_incompressible_bf16(
                    &mut w_buf,
                    0xFEED_FACE_0102_0304u64
                        ^ ((inter_dim as u64) << 12)
                        ^ ((k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );
                w_ring.push(w_buf);
            }
            let mut x_buf = ctx.alloc_shared(in_dim * 4).unwrap();
            let gate_up_buf = ctx.alloc_private(2 * inter_dim * 4).unwrap();
            let out_buf = ctx.alloc_private(inter_dim * 4).unwrap();
            for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i % 19) as f32 - 9.0) * 0.01;
            }
            let bytes = (2 * inter_dim * in_dim * 2 + in_dim * 4 + inter_dim * 4) as f64;

            let run_mlp = |mode: usize| -> f64 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for rep in 0..batch_reps {
                    let w_buf = &w_ring[rep % ring_count];
                    match mode {
                        0 => {
                            ctx.encode_gemv_bf16(
                                &enc,
                                w_buf,
                                0,
                                &x_buf,
                                0,
                                &gate_up_buf,
                                0,
                                2 * inter_dim,
                                in_dim,
                            );
                            pipes.encode_swiglu_f32(
                                &enc,
                                &gate_up_buf,
                                0,
                                &gate_up_buf,
                                inter_dim * 4,
                                &out_buf,
                                0,
                                inter_dim,
                            );
                        }
                        1 => {
                            pipes.encode_gemv_bf16_fast(
                                &enc,
                                w_buf,
                                0,
                                &x_buf,
                                0,
                                &gate_up_buf,
                                0,
                                2 * inter_dim,
                                in_dim,
                            );
                            pipes.encode_swiglu_f32(
                                &enc,
                                &gate_up_buf,
                                0,
                                &gate_up_buf,
                                inter_dim * 4,
                                &out_buf,
                                0,
                                inter_dim,
                            );
                        }
                        2 => {
                            pipes.encode_gemv_bf16_swiglu(
                                &enc, w_buf, 0, &x_buf, 0, &out_buf, 0, inter_dim, in_dim,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                (if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms }) / (batch_reps as f64)
            };

            for m in 0..3 {
                let _ = run_mlp(m);
            }
            let mut ts = [Vec::new(), Vec::new(), Vec::new()];
            for _ in 0..7 {
                for (m, slot) in ts.iter_mut().enumerate() {
                    slot.push(run_mlp(m));
                }
            }
            let unfused_base_ms = median_f64(ts[0].clone());
            let unfused_fast_ms = median_f64(ts[1].clone());
            let fused_ms = median_f64(ts[2].clone());

            eprintln!(
                "  MLP [2*{inter_dim} x {in_dim}] ({:.1} MB/mat, {ring_count}x ring = {:.0} MB):",
                (2 * inter_dim * in_dim * 2) as f64 / 1e6,
                (ring_count * 2 * inter_dim * in_dim * 2) as f64 / 1e6,
            );
            eprintln!(
                "    unfused (core::gemv + swiglu): {unfused_base_ms:.4} ms | {:.1} GB/s",
                bytes / (unfused_base_ms * 1e6)
            );
            eprintln!(
                "    unfused (fast_gemv  + swiglu): {unfused_fast_ms:.4} ms | {:.1} GB/s",
                bytes / (unfused_fast_ms * 1e6)
            );
            eprintln!(
                "    FUSED gemv_bf16_swiglu:        {fused_ms:.4} ms | {:.1} GB/s ({:.2}x vs baseline)",
                bytes / (fused_ms * 1e6),
                unfused_base_ms / fused_ms
            );
        }

        // --------------------------------------------------------------------
        // 4. FlashSampling vs Full GEMV + 4-Stage Sample on 248320 x 2560 (Round-Robin)
        // --------------------------------------------------------------------
        eprintln!(
            "\n--- 4. Zero-Logit-Buffer FlashSampling vs GEMV + 4-Stage Sample (248320 x 2560) ---"
        );
        let vocab = 248_320usize;
        let hidden = 2_560usize;
        let mut w_lm = ctx.alloc_shared(vocab * hidden * 2).unwrap();
        let mut x_lm = ctx.alloc_shared(hidden * 4).unwrap();
        let logits_buf = ctx.alloc_private(vocab * 4).unwrap();
        let lse_scratch = ctx
            .alloc_private(MlpHeadPipelines::lm_head_scratch_bytes(vocab))
            .unwrap();
        let lse_result = ctx
            .alloc_shared(std::mem::size_of::<LmHeadResult>())
            .unwrap();
        let flash_scratch = ctx
            .alloc_private(MlpHeadPipelines::flash_gumbel_scratch_bytes(vocab))
            .unwrap();
        let out_tok = ctx.alloc_shared(4).unwrap();
        let sampler_scratch = SamplerScratch::new(&ctx, vocab).unwrap();

        fill_incompressible_bf16(&mut w_lm, 0x1234_5678_9ABC_DEF0);
        for (i, v) in x_lm.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.01;
        }
        let sample_params = cpu_ref::SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: 42,
            step: 1,
        };
        let lm_bytes = (vocab * hidden * 2 + hidden * 4) as f64;
        let lm_reps = 3usize;

        let run_lm_mode = |mode: usize| -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..lm_reps {
                match mode {
                    0 => {
                        ctx.encode_gemv_bf16(
                            &enc,
                            &w_lm,
                            0,
                            &x_lm,
                            0,
                            &logits_buf,
                            0,
                            vocab,
                            hidden,
                        );
                        sample_pipes
                            .encode_sample(
                                &enc,
                                &logits_buf,
                                0,
                                vocab,
                                &sample_params,
                                &sampler_scratch,
                                &out_tok,
                                0,
                            )
                            .unwrap();
                    }
                    1 => {
                        pipes.encode_gemv_bf16_fast(
                            &enc,
                            &w_lm,
                            0,
                            &x_lm,
                            0,
                            &logits_buf,
                            0,
                            vocab,
                            hidden,
                        );
                        sample_pipes
                            .encode_sample(
                                &enc,
                                &logits_buf,
                                0,
                                vocab,
                                &sample_params,
                                &sampler_scratch,
                                &out_tok,
                                0,
                            )
                            .unwrap();
                    }
                    2 => {
                        pipes.encode_lm_head_fused_argmax_lse(
                            &enc,
                            &w_lm,
                            0,
                            &x_lm,
                            0,
                            &lse_scratch,
                            0,
                            &lse_result,
                            0,
                            vocab,
                            hidden,
                        );
                    }
                    3 => {
                        pipes.encode_lm_head_flash_gumbel_sample(
                            &enc,
                            &w_lm,
                            0,
                            &x_lm,
                            0,
                            &flash_scratch,
                            0,
                            &out_tok,
                            0,
                            vocab,
                            hidden,
                            0.8,
                            42,
                            1,
                        );
                    }
                    _ => unreachable!(),
                }
            }
            enc.end();
            let t = batch.commit_and_wait().unwrap();
            (if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms }) / (lm_reps as f64)
        };

        for m in 0..4 {
            let _ = run_lm_mode(m);
        }
        let mut lm_ts = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..7 {
            for (m, slot) in lm_ts.iter_mut().enumerate() {
                slot.push(run_lm_mode(m));
            }
        }
        let base_gemv_4stage_ms = median_f64(lm_ts[0].clone());
        let fast_gemv_4stage_ms = median_f64(lm_ts[1].clone());
        let fused_lse_ms = median_f64(lm_ts[2].clone());
        let flash_gumbel_ms = median_f64(lm_ts[3].clone());

        let foot_gib =
            crate::current_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0_f64.powi(3));
        eprintln!(
            "  core::gemv_bf16 + 4-stage sample (1MB logits): {base_gemv_4stage_ms:.4} ms | {:.1} GB/s",
            lm_bytes / (base_gemv_4stage_ms * 1e6)
        );
        eprintln!(
            "  fast_gemv       + 4-stage sample (1MB logits): {fast_gemv_4stage_ms:.4} ms | {:.1} GB/s",
            lm_bytes / (fast_gemv_4stage_ms * 1e6)
        );
        eprintln!(
            "  fused lm_head argmax+lse (0 logit buf):        {fused_lse_ms:.4} ms | {:.1} GB/s",
            lm_bytes / (fused_lse_ms * 1e6)
        );
        eprintln!(
            "  FLASH SAMPLING Gumbel-Max (T=0.8, 0 logit):    {flash_gumbel_ms:.4} ms | {:.1} GB/s ({:.2}x vs base+4stage, saves {:.3} ms/tok)",
            lm_bytes / (flash_gumbel_ms * 1e6),
            base_gemv_4stage_ms / flash_gumbel_ms,
            base_gemv_4stage_ms - flash_gumbel_ms
        );
        eprintln!("  Peak phys_footprint: {foot_gib:.2} GiB\n");
    }
}
