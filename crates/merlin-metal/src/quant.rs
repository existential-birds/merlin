//! MLX 0.32.4 quantized compute pipelines (`affine` 4/6/8-bit, `mxfp8`, `nvfp4`):
//! decode GEMV (`qmv`), fused SwiGLU GEMV (`qmv_swiglu`), zero-logit-buffer fused
//! greedy+LSE and FlashSampling `lm_head`, quantized embedding gather, and zero-spill
//! prefill quantized GEMMs (`qmm`, `qmm_split4`, `qmm_swiglu`).

use merlin_ops::{QuantMode, QuantSpec, ScaleDtype};

pub use crate::mlp_head::{FlashGumbelBlockStat, LmHeadBlockStat, LmHeadResult};
use crate::{ComputeEncoder, ComputePipeline, MetalBuffer, MetalContext, MetalError};

/// Vocabulary rows per threadgroup in `lm_head_quant_block_stats_*`.
pub const QUANT_LM_HEAD_ROWS_PER_TG: usize = 128;

/// Vocabulary rows per threadgroup in `lm_head_quant_flash_gumbel_block_*`.
pub const QUANT_FLASH_GUMBEL_ROWS_PER_TG: usize = 32;

/// Output row tile height (`M`) per threadgroup in `qmm*`.
pub const QMM_BM: usize = 32;

/// High-occupancy output column tile width (`N`) in `qmm_bn32*`.
pub const QMM_BN32: usize = 32;

/// Wide output column tile width (`N`) in `qmm_bn64*`.
pub const QMM_BN64: usize = 64;

/// Inner K-tile depth in `qmm*`.
pub const QMM_BK: usize = 64;

const FORMAT_NAMES: [&str; 5] = ["affine4", "affine6", "affine8", "mxfp8", "nvfp4"];

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantGemvParams {
    rows: u32,
    cols: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantLmHeadParams {
    vocab_size: u32,
    hidden_size: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantFlashGumbelParams {
    vocab_size: u32,
    hidden_size: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    temperature: f32,
    seed_lo: u32,
    seed_hi: u32,
    step_lo: u32,
    step_hi: u32,
    softcap: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantEmbedGatherParams {
    vocab_size: u32,
    hidden_size: u32,
    seq_len: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantGemmParams {
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantGemmSplit4Params {
    rows: u32,
    in_dim: u32,
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    group_shift: u32,
    scale_dtype: u32,
    align_flags: u32,
    _pad: u32,
}

#[inline]
fn format_index(spec: QuantSpec) -> usize {
    match (spec.mode, spec.bits) {
        (QuantMode::Affine, 4) => 0,
        (QuantMode::Affine, 6) => 1,
        (QuantMode::Affine, 8) => 2,
        (QuantMode::Mxfp8, 8) => 3,
        (QuantMode::Nvfp4, 4) => 4,
        _ => panic!("unsupported QuantSpec {spec:?}"),
    }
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
fn group_shift(spec: QuantSpec) -> u32 {
    debug_assert!(spec.group_size.is_power_of_two());
    spec.group_size.trailing_zeros()
}

#[inline]
fn resolve_biases<'a>(
    spec: QuantSpec,
    scales: &'a MetalBuffer,
    biases: Option<(&'a MetalBuffer, usize)>,
) -> (&'a MetalBuffer, usize) {
    if spec.has_biases() {
        biases.expect("affine quantization requires biases buffer")
    } else {
        (scales, 0)
    }
}

#[inline]
fn sb_is_aligned(spec: QuantSpec, scales_off: usize, biases_off: usize) -> bool {
    if !spec.has_biases() {
        return true;
    }
    let align = spec.scale_dtype.byte_size();
    scales_off.is_multiple_of(align) && biases_off.is_multiple_of(align)
}

#[inline]
fn qmv_w_fast_align(spec: QuantSpec) -> usize {
    match (spec.mode, spec.bits) {
        (QuantMode::Affine, 8) | (QuantMode::Mxfp8, 8) => 16,
        (QuantMode::Affine, 4) | (QuantMode::Affine, 6) | (QuantMode::Nvfp4, 4) => 8,
        _ => 16,
    }
}

#[inline]
fn dequant16_w_fast_align(spec: QuantSpec) -> usize {
    match (spec.mode, spec.bits) {
        (QuantMode::Affine, 8) | (QuantMode::Mxfp8, 8) => 16,
        (QuantMode::Affine, 4) | (QuantMode::Nvfp4, 4) => 8,
        (QuantMode::Affine, 6) => 4,
        _ => 16,
    }
}

#[inline]
fn qmv_align_flags(
    spec: QuantSpec,
    w_off: usize,
    scales_off: usize,
    biases_off: usize,
    x_off: usize,
) -> u32 {
    let x_vec4 = u32::from(x_off.is_multiple_of(16));
    let w_fast = u32::from(w_off.is_multiple_of(qmv_w_fast_align(spec)));
    let sb = u32::from(sb_is_aligned(spec, scales_off, biases_off));
    x_vec4 | (w_fast << 1) | (sb << 2)
}

#[inline]
fn dequant16_align_flags(
    spec: QuantSpec,
    w_off: usize,
    scales_off: usize,
    biases_off: usize,
    vec4_buf_off: usize,
) -> u32 {
    let vec4 = u32::from(vec4_buf_off.is_multiple_of(16));
    let w_fast = u32::from(w_off.is_multiple_of(dequant16_w_fast_align(spec)));
    let sb = u32::from(sb_is_aligned(spec, scales_off, biases_off));
    vec4 | (w_fast << 1) | (sb << 2)
}

fn build_format_pipelines(
    ctx: &MetalContext,
    prefix: &str,
) -> Result<[ComputePipeline; 5], MetalError> {
    let mut out = Vec::with_capacity(5);
    for fmt in FORMAT_NAMES {
        out.push(ctx.build_pipeline(&format!("{prefix}_{fmt}"))?);
    }
    Ok(out
        .try_into()
        .unwrap_or_else(|_| unreachable!("exact 5 pipelines")))
}

/// Row-interleaved quantized gate/up byte arrays (`even = gate`, `odd = up`).
pub struct InterleavedQuantBytes {
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Option<Vec<u8>>,
}

/// Row-interleave quantized `gate` and `up` tensors (`[inter_dim, in_dim]`) into
/// `[2 * inter_dim, in_dim]` (`even = gate`, `odd = up`) for `qmv_swiglu` / `qmm_swiglu`.
#[allow(clippy::too_many_arguments)]
pub fn interleave_gate_up_quant(
    spec: QuantSpec,
    inter_dim: usize,
    in_dim: usize,
    gate_w: &[u8],
    gate_s: &[u8],
    gate_b: Option<&[u8]>,
    up_w: &[u8],
    up_s: &[u8],
    up_b: Option<&[u8]>,
) -> Result<InterleavedQuantBytes, MetalError> {
    spec.validate_for_cols(in_dim)
        .map_err(|e| MetalError::Shape(e.to_string()))?;
    let w_row = spec.weight_row_bytes(in_dim);
    let s_row = spec.scales_row_bytes(in_dim);
    let b_row = spec.biases_row_bytes(in_dim);

    if gate_w.len() != inter_dim * w_row
        || up_w.len() != inter_dim * w_row
        || gate_s.len() != inter_dim * s_row
        || up_s.len() != inter_dim * s_row
    {
        return Err(MetalError::Shape(
            "interleave_gate_up_quant weight/scale length mismatch".into(),
        ));
    }

    let mut out_w = vec![0u8; inter_dim * 2 * w_row];
    let mut out_s = vec![0u8; inter_dim * 2 * s_row];
    let mut out_b = if spec.has_biases() {
        let gb = gate_b.ok_or_else(|| MetalError::Shape("missing gate biases".into()))?;
        let ub = up_b.ok_or_else(|| MetalError::Shape("missing up biases".into()))?;
        if gb.len() != inter_dim * b_row || ub.len() != inter_dim * b_row {
            return Err(MetalError::Shape(
                "interleave_gate_up_quant biases length mismatch".into(),
            ));
        }
        Some(vec![0u8; inter_dim * 2 * b_row])
    } else {
        None
    };

    for r in 0..inter_dim {
        out_w[(2 * r) * w_row..(2 * r + 1) * w_row]
            .copy_from_slice(&gate_w[r * w_row..(r + 1) * w_row]);
        out_w[(2 * r + 1) * w_row..(2 * r + 2) * w_row]
            .copy_from_slice(&up_w[r * w_row..(r + 1) * w_row]);

        out_s[(2 * r) * s_row..(2 * r + 1) * s_row]
            .copy_from_slice(&gate_s[r * s_row..(r + 1) * s_row]);
        out_s[(2 * r + 1) * s_row..(2 * r + 2) * s_row]
            .copy_from_slice(&up_s[r * s_row..(r + 1) * s_row]);

        if let (Some(dst_b), Some(gb), Some(ub)) = (out_b.as_mut(), gate_b, up_b) {
            dst_b[(2 * r) * b_row..(2 * r + 1) * b_row]
                .copy_from_slice(&gb[r * b_row..(r + 1) * b_row]);
            dst_b[(2 * r + 1) * b_row..(2 * r + 2) * b_row]
                .copy_from_slice(&ub[r * b_row..(r + 1) * b_row]);
        }
    }
    Ok(InterleavedQuantBytes {
        weights: out_w,
        scales: out_s,
        biases: out_b,
    })
}

/// Compiled Metal compute pipelines for all 5 MLX 0.32.4 quantized formats.
pub struct QuantPipelines {
    qmv: [ComputePipeline; 5],
    qmv_swiglu: [ComputePipeline; 5],
    lm_head_block_stats: [ComputePipeline; 5],
    lm_head_reduce_stats: ComputePipeline,
    lm_head_flash_gumbel_block: [ComputePipeline; 5],
    lm_head_flash_gumbel_reduce: ComputePipeline,
    embed_gather: [ComputePipeline; 5],
    qmm_bn32: [ComputePipeline; 5],
    qmm_bn64: [ComputePipeline; 5],
    qmm_split4_bn32: [ComputePipeline; 5],
    qmm_split4_bn64: [ComputePipeline; 5],
    qmm_swiglu: [ComputePipeline; 5],
}

impl QuantPipelines {
    /// Compile all quantized compute pipelines from the embedded metallib.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            qmv: build_format_pipelines(ctx, "qmv")?,
            qmv_swiglu: build_format_pipelines(ctx, "qmv_swiglu")?,
            lm_head_block_stats: build_format_pipelines(ctx, "lm_head_quant_block_stats")?,
            lm_head_reduce_stats: ctx.build_pipeline("lm_head_reduce_stats")?,
            lm_head_flash_gumbel_block: build_format_pipelines(
                ctx,
                "lm_head_quant_flash_gumbel_block",
            )?,
            lm_head_flash_gumbel_reduce: ctx.build_pipeline("lm_head_flash_gumbel_reduce")?,
            embed_gather: build_format_pipelines(ctx, "embed_gather_quant")?,
            qmm_bn32: build_format_pipelines(ctx, "qmm_bn32")?,
            qmm_bn64: build_format_pipelines(ctx, "qmm_bn64")?,
            qmm_split4_bn32: build_format_pipelines(ctx, "qmm_split4_bn32")?,
            qmm_split4_bn64: build_format_pipelines(ctx, "qmm_split4_bn64")?,
            qmm_swiglu: build_format_pipelines(ctx, "qmm_swiglu")?,
        })
    }

    /// Number of `LmHeadBlockStat` scratch entries required for `vocab_size`.
    #[inline]
    pub fn lm_head_scratch_blocks(vocab_size: usize) -> usize {
        vocab_size.div_ceil(QUANT_LM_HEAD_ROWS_PER_TG)
    }

    /// Scratch buffer size in bytes required for `encode_lm_head_quant_greedy`.
    #[inline]
    pub fn lm_head_scratch_bytes(vocab_size: usize) -> usize {
        Self::lm_head_scratch_blocks(vocab_size) * std::mem::size_of::<LmHeadBlockStat>()
    }

    /// Number of `FlashGumbelBlockStat` scratch entries required for `vocab_size`.
    #[inline]
    pub fn flash_gumbel_scratch_blocks(vocab_size: usize) -> usize {
        vocab_size.div_ceil(QUANT_FLASH_GUMBEL_ROWS_PER_TG)
    }

    /// Scratch buffer size in bytes required for `encode_lm_head_quant_flash_gumbel`.
    #[inline]
    pub fn flash_gumbel_scratch_bytes(vocab_size: usize) -> usize {
        Self::flash_gumbel_scratch_blocks(vocab_size) * std::mem::size_of::<FlashGumbelBlockStat>()
    }

    /// Decode GEMV (`M = 1`): `y[rows] = W_q[rows, cols] @ x[cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(cols).is_ok());
        debug_assert!(x_off.is_multiple_of(4), "qmv x_off must be 4B aligned");
        debug_assert!(y_off.is_multiple_of(4), "qmv y_off must be 4B aligned");

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemvParams {
            rows: rows as u32,
            cols: cols as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: qmv_align_flags(spec, w_off, scales_off, b_off, x_off),
            _pad: 0,
        };

        enc.set_pipeline(&self.qmv[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y, y_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// Fused row-interleaved SwiGLU decode GEMV (`M = 1`):
    /// `W_q[2 * inter_dim, in_dim]` (`even = gate`, `odd = up`) -> `out[inter_dim] = silu(gate) * up`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_swiglu(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        inter_dim: usize,
        in_dim: usize,
    ) {
        if inter_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(
            x_off.is_multiple_of(4),
            "qmv_swiglu x_off must be 4B aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "qmv_swiglu out_off must be 4B aligned"
        );

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemvParams {
            rows: inter_dim as u32,
            cols: in_dim as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: qmv_align_flags(spec, w_off, scales_off, b_off, x_off),
            _pad: 0,
        };

        enc.set_pipeline(&self.qmv_swiglu[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, out, out_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((inter_dim.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Zero-logit-buffer fused greedy + LSE quantized `lm_head` writing `LmHeadResult` at `out_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_quant_greedy(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        self.encode_lm_head_quant_softcap(
            enc,
            spec,
            w,
            w_off,
            scales,
            scales_off,
            biases,
            x,
            x_off,
            scratch_stats,
            scratch_stats_off,
            out,
            out_off,
            vocab_size,
            hidden_size,
            0.0,
        );
    }

    /// Zero-logit-buffer fused quantized `lm_head` + online LSE + greedy argmax with optional
    /// final logit softcap (`softcap > 0.0 => tanh(z / softcap) * softcap`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_quant_softcap(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        vocab_size: usize,
        hidden_size: usize,
        softcap: f32,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(hidden_size).is_ok());
        debug_assert!(x_off.is_multiple_of(4), "lm_head x_off must be 4B aligned");
        debug_assert!(
            scratch_stats_off.is_multiple_of(4),
            "lm_head scratch_stats_off must be 4B aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "lm_head out_off must be 4B aligned"
        );

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let num_blocks = Self::lm_head_scratch_blocks(vocab_size);
        let params = QuantLmHeadParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: qmv_align_flags(spec, w_off, scales_off, b_off, x_off),
            softcap,
        };

        enc.set_pipeline(&self.lm_head_block_stats[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, scratch_stats, scratch_stats_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (128, 1, 1));

        let n_blocks = num_blocks as u32;
        enc.set_pipeline(&self.lm_head_reduce_stats);
        enc.set_buffer(0, scratch_stats, scratch_stats_off);
        enc.set_buffer(1, out, out_off);
        enc.set_bytes(2, &n_blocks);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Zero-logit-buffer one-pass FlashSampling (Gumbel-Max) on quantized `lm_head`,
    /// writing the sampled `u32` token directly to `out_tokens` at `out_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_quant_flash_gumbel(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_off: usize,
        out_tokens: &MetalBuffer,
        out_off: usize,
        vocab_size: usize,
        hidden_size: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) {
        self.encode_lm_head_quant_flash_gumbel_softcap(
            enc,
            spec,
            w,
            w_off,
            scales,
            scales_off,
            biases,
            x,
            x_off,
            scratch_stats,
            scratch_stats_off,
            out_tokens,
            out_off,
            vocab_size,
            hidden_size,
            temperature,
            seed,
            step,
            0.0,
        );
    }

    /// Zero-logit-buffer FlashSampling on quantized `lm_head` with optional final logit softcap.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_quant_flash_gumbel_softcap(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        scratch_stats: &MetalBuffer,
        scratch_stats_off: usize,
        out_tokens: &MetalBuffer,
        out_off: usize,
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
        debug_assert!(spec.validate_for_cols(hidden_size).is_ok());
        debug_assert!(
            x_off.is_multiple_of(4),
            "flash_gumbel x_off must be 4B aligned"
        );
        debug_assert!(
            scratch_stats_off.is_multiple_of(4),
            "flash_gumbel scratch_stats_off must be 4B aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "flash_gumbel out_off must be 4B aligned"
        );

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let num_blocks = Self::flash_gumbel_scratch_blocks(vocab_size);
        let params = QuantFlashGumbelParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: qmv_align_flags(spec, w_off, scales_off, b_off, x_off),
            temperature,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            step_lo: step as u32,
            step_hi: (step >> 32) as u32,
            softcap,
            _pad: 0,
        };

        enc.set_pipeline(&self.lm_head_flash_gumbel_block[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, scratch_stats, scratch_stats_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (128, 1, 1));

        let n_blocks = num_blocks as u32;
        enc.set_pipeline(&self.lm_head_flash_gumbel_reduce);
        enc.set_buffer(0, scratch_stats, scratch_stats_off);
        enc.set_buffer(1, out_tokens, out_off);
        enc.set_bytes(2, &n_blocks);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Quantized embedding gather: `out[seq_len, hidden_size]` from `token_ids[seq_len]`.
    /// Out-of-range token IDs (`tok >= vocab_size`) zero-fill their output row safely.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_gather_quant(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        token_ids: &MetalBuffer,
        tok_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
    ) {
        if vocab_size == 0 || hidden_size == 0 || seq_len == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(hidden_size).is_ok());
        debug_assert!(
            tok_off.is_multiple_of(4),
            "embed_gather_quant tok_off must be 4B aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "embed_gather_quant out_off must be 4B aligned"
        );

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantEmbedGatherParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            seq_len: seq_len as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, out_off),
        };

        let chunks16 = hidden_size / 16;
        let tg_x = chunks16.min(256);
        let groups_x = chunks16.div_ceil(tg_x);

        enc.set_pipeline(&self.embed_gather[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, token_ids, tok_off);
        enc.set_buffer(4, out, out_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((groups_x, seq_len, 1), (tg_x, 1, 1));
    }

    /// Explicit `BN=32` prefill quantized GEMM (`seq_len >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_bn32(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(x_off.is_multiple_of(4), "qmm x_off must be 4B aligned");
        debug_assert!(y_off.is_multiple_of(4), "qmm y_off must be 4B aligned");

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemmParams {
            rows: rows as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, x_off),
        };

        enc.set_pipeline(&self.qmm_bn32[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y, y_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(
            (out_dim.div_ceil(QMM_BN32), rows.div_ceil(QMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Explicit `BN=64` prefill quantized GEMM (`seq_len >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_bn64(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(x_off.is_multiple_of(4), "qmm x_off must be 4B aligned");
        debug_assert!(y_off.is_multiple_of(4), "qmm y_off must be 4B aligned");

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemmParams {
            rows: rows as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, x_off),
        };

        enc.set_pipeline(&self.qmm_bn64[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y, y_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(
            (out_dim.div_ceil(QMM_BN64), rows.div_ceil(QMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Prefill quantized GEMM (`seq_len >= 1`): `Y[rows, out_dim] = X[rows, in_dim] @ W_q^T`.
    /// Selects `BN=32` for small `rows` or narrow `out_dim`, and `BN=64` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows <= 64 || out_dim <= 4096 {
            self.encode_qmm_bn32(
                enc, spec, w, w_off, scales, scales_off, biases, x, x_off, y, y_off, rows, out_dim,
                in_dim,
            );
        } else {
            self.encode_qmm_bn64(
                enc, spec, w, w_off, scales, scales_off, biases, x, x_off, y, y_off, rows, out_dim,
                in_dim,
            );
        }
    }

    /// Explicit `BN=32` fused 4-way (or 3-way when `d3 == 0`) stacked prefill quantized GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_split4_bn32(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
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
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(
            x_off.is_multiple_of(4),
            "qmm_split4 x_off must be 4B aligned"
        );
        debug_assert!(d0 == 0 || y0_off.is_multiple_of(4));
        debug_assert!(d1 == 0 || y1_off.is_multiple_of(4));
        debug_assert!(d2 == 0 || y2_off.is_multiple_of(4));
        debug_assert!(d3 == 0 || y3_off.is_multiple_of(4));

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemmSplit4Params {
            rows: rows as u32,
            in_dim: in_dim as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
            d3: d3 as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, x_off),
            _pad: 0,
        };

        enc.set_pipeline(&self.qmm_split4_bn32[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y0, y0_off);
        enc.set_buffer(5, y1, y1_off);
        enc.set_buffer(6, y2, y2_off);
        enc.set_buffer(7, y3, y3_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups(
            (total_out.div_ceil(QMM_BN32), rows.div_ceil(QMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Explicit `BN=64` fused 4-way (or 3-way when `d3 == 0`) stacked prefill quantized GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_split4_bn64(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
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
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(
            x_off.is_multiple_of(4),
            "qmm_split4 x_off must be 4B aligned"
        );
        debug_assert!(d0 == 0 || y0_off.is_multiple_of(4));
        debug_assert!(d1 == 0 || y1_off.is_multiple_of(4));
        debug_assert!(d2 == 0 || y2_off.is_multiple_of(4));
        debug_assert!(d3 == 0 || y3_off.is_multiple_of(4));

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemmSplit4Params {
            rows: rows as u32,
            in_dim: in_dim as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
            d3: d3 as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, x_off),
            _pad: 0,
        };

        enc.set_pipeline(&self.qmm_split4_bn64[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y0, y0_off);
        enc.set_buffer(5, y1, y1_off);
        enc.set_buffer(6, y2, y2_off);
        enc.set_buffer(7, y3, y3_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups(
            (total_out.div_ceil(QMM_BN64), rows.div_ceil(QMM_BM), 1),
            (128, 1, 1),
        );
    }

    /// Fused 4-way (or 3-way when `d3 == 0`) stacked prefill quantized GEMM.
    /// Any slice with `d_i == 0` is never dereferenced.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_split4(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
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
            self.encode_qmm_split4_bn32(
                enc, spec, w, w_off, scales, scales_off, biases, x, x_off, y0, y0_off, d0, y1,
                y1_off, d1, y2, y2_off, d2, y3, y3_off, d3, rows, in_dim,
            );
        } else {
            self.encode_qmm_split4_bn64(
                enc, spec, w, w_off, scales, scales_off, biases, x, x_off, y0, y0_off, d0, y1,
                y1_off, d1, y2, y2_off, d2, y3, y3_off, d3, rows, in_dim,
            );
        }
    }

    /// Fused row-interleaved Gate+Up+SwiGLU prefill quantized GEMM (`seq_len >= 1`).
    /// Reads `W_q[2 * inter_dim, in_dim]` (`even = gate`, `odd = up`) and writes
    /// `out[rows, inter_dim] = silu(gate) * up` directly with zero intermediate DRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmm_swiglu(
        &self,
        enc: &ComputeEncoder,
        spec: QuantSpec,
        w: &MetalBuffer,
        w_off: usize,
        scales: &MetalBuffer,
        scales_off: usize,
        biases: Option<(&MetalBuffer, usize)>,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        rows: usize,
        inter_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || inter_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(spec.validate_for_cols(in_dim).is_ok());
        debug_assert!(
            x_off.is_multiple_of(4),
            "qmm_swiglu x_off must be 4B aligned"
        );
        debug_assert!(
            out_off.is_multiple_of(4),
            "qmm_swiglu out_off must be 4B aligned"
        );

        let (b_buf, b_off) = resolve_biases(spec, scales, biases);
        let params = QuantGemmParams {
            rows: rows as u32,
            out_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            group_shift: group_shift(spec),
            scale_dtype: scale_dtype_code(spec.scale_dtype),
            align_flags: dequant16_align_flags(spec, w_off, scales_off, b_off, x_off),
        };

        enc.set_pipeline(&self.qmm_swiglu[format_index(spec)]);
        enc.set_buffer(0, w, w_off);
        enc.set_buffer(1, scales, scales_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, out, out_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(
            (inter_dim.div_ceil(32), rows.div_ceil(QMM_BM), 1),
            (128, 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use merlin_ops::{
        decode_e8m0, decode_fp4_e2m1, decode_fp8_e4m3fn, embed_gather_quantized_f32,
        linear_quantized_f64, philox4x32_10, silu_f64,
    };

    #[inline]
    fn sm64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn gen_x(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = sm64(s);
                let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                (u - 0.5) * 2.0
            })
            .collect()
    }

    struct SynthQuant {
        w: Vec<u8>,
        scales: Vec<u8>,
        biases: Option<Vec<u8>>,
    }

    impl SynthQuant {
        fn generate(spec: QuantSpec, rows: usize, cols: usize, seed: u64) -> Self {
            spec.validate_for_cols(cols).unwrap();
            let w_bytes = rows * spec.weight_row_bytes(cols);
            let s_bytes = rows * spec.scales_row_bytes(cols);
            let num_groups_total = rows * spec.groups_per_row(cols);

            let mut rng = seed;
            let mut w = vec![0u8; w_bytes];
            for chunk in w.chunks_mut(8) {
                rng = sm64(rng);
                let bytes = rng.to_le_bytes();
                for (dst, &b) in chunk.iter_mut().zip(bytes.iter()) {
                    // For MXFP8 keep weight bytes finite (avoid 0x7F / 0xFF NaN in standard tests).
                    *dst = if spec.mode == QuantMode::Mxfp8 && (b & 0x7F) == 0x7F {
                        b ^ 0x01
                    } else {
                        b
                    };
                }
            }

            let (scales, biases) = match spec.mode {
                QuantMode::Affine => {
                    let mut s_vec = Vec::with_capacity(s_bytes);
                    let mut b_vec = Vec::with_capacity(s_bytes);
                    let denom = ((1u32 << spec.bits) - 1) as f32;
                    for idx in 0..num_groups_total {
                        rng = sm64(rng);
                        let u0 = ((rng & 0xFFFF) as f32) / 65535.0;
                        let u1 = (((rng >> 16) & 0xFFFF) as f32) / 65535.0;
                        // Include negative scales on ~1/3 of groups to exercise negative affine scales.
                        let sign = if idx % 3 == 0 { -1.0f32 } else { 1.0f32 };
                        let sc = sign * (0.01 + u0 * 0.15) / (denom / 15.0);
                        let bi = (u1 - 0.5) * 0.4;
                        match spec.scale_dtype {
                            ScaleDtype::Bf16 => {
                                s_vec.extend_from_slice(&bf16::from_f32(sc).to_le_bytes());
                                b_vec.extend_from_slice(&bf16::from_f32(bi).to_le_bytes());
                            }
                            ScaleDtype::F16 => {
                                s_vec.extend_from_slice(&f16::from_f32(sc).to_le_bytes());
                                b_vec.extend_from_slice(&f16::from_f32(bi).to_le_bytes());
                            }
                            ScaleDtype::F32 => {
                                s_vec.extend_from_slice(&sc.to_le_bytes());
                                b_vec.extend_from_slice(&bi.to_le_bytes());
                            }
                            ScaleDtype::U8 => unreachable!(),
                        }
                    }
                    (s_vec, Some(b_vec))
                }
                QuantMode::Mxfp8 => {
                    // E8M0 exponents in [115..=126] (2^-12 .. 2^-1) -> realistic finite weights.
                    let mut s_vec = Vec::with_capacity(num_groups_total);
                    for _ in 0..num_groups_total {
                        rng = sm64(rng);
                        s_vec.push(115u8 + (rng as u8 % 12));
                    }
                    (s_vec, None)
                }
                QuantMode::Nvfp4 => {
                    // Finite FP8 E4M3FN scales (both positive and negative, modest range [2^-5 .. 1.0]).
                    let mut s_vec = Vec::with_capacity(num_groups_total);
                    for _ in 0..num_groups_total {
                        rng = sm64(rng);
                        let sign = ((rng >> 7) as u8) & 0x80;
                        let exp = 2u8 + ((rng as u8) % 6); // 2..7 -> 2^-5 .. 1.0
                        let mant = ((rng >> 8) as u8) & 0x07;
                        s_vec.push(sign | (exp << 3) | mant);
                    }
                    (s_vec, None)
                }
            };

            Self { w, scales, biases }
        }

        fn upload_into_slab(
            &self,
            ctx: &MetalContext,
            w_off: usize,
            s_pad: usize,
            b_pad: usize,
        ) -> (MetalBuffer, usize, usize, Option<usize>) {
            let s_off = w_off + self.w.len() + s_pad;
            let b_off = self
                .biases
                .as_ref()
                .map(|_| s_off + self.scales.len() + b_pad);
            let total = match (&self.biases, b_off) {
                (Some(b), Some(bo)) => bo + b.len() + 64,
                _ => s_off + self.scales.len() + 64,
            };
            let mut slab = vec![0xA5u8; total];
            slab[w_off..w_off + self.w.len()].copy_from_slice(&self.w);
            slab[s_off..s_off + self.scales.len()].copy_from_slice(&self.scales);
            if let (Some(b), Some(bo)) = (&self.biases, b_off) {
                slab[bo..bo + b.len()].copy_from_slice(b);
            }
            let buf = ctx.buffer_from_bytes(&slab).unwrap();
            (buf, w_off, s_off, b_off)
        }
    }

    fn all_test_specs() -> Vec<QuantSpec> {
        let mut specs = Vec::new();
        for bits in [4u8, 6, 8] {
            for group_size in [32usize, 64, 128] {
                for scale_dtype in [ScaleDtype::Bf16, ScaleDtype::F16, ScaleDtype::F32] {
                    specs.push(QuantSpec {
                        mode: QuantMode::Affine,
                        bits,
                        group_size,
                        scale_dtype,
                    });
                }
            }
        }
        specs.push(QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 32,
            scale_dtype: ScaleDtype::U8,
        });
        specs.push(QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        });
        specs
    }

    fn representative_5_specs() -> [QuantSpec; 5] {
        [
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 4,
                group_size: 64,
                scale_dtype: ScaleDtype::Bf16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 6,
                group_size: 64,
                scale_dtype: ScaleDtype::F16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::F32,
            },
            QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            },
            QuantSpec {
                mode: QuantMode::Nvfp4,
                bits: 4,
                group_size: 16,
                scale_dtype: ScaleDtype::U8,
            },
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_quantized_f16w_f64(
        x: &[f32],
        rows: usize,
        cols: usize,
        seq_len: usize,
        spec: QuantSpec,
        w_le: &[u8],
        scales_le: &[u8],
        biases_le: Option<&[u8]>,
    ) -> Vec<f32> {
        let w_row_b = spec.weight_row_bytes(cols);
        let s_row_b = spec.scales_row_bytes(cols);
        let b_row_b = spec.biases_row_bytes(cols);
        let mut row_f32 = vec![0.0f32; cols];
        let mut out = vec![0.0f32; seq_len * rows];
        for r in 0..rows {
            merlin_ops::dequantize_row_into(
                spec,
                &w_le[r * w_row_b..(r + 1) * w_row_b],
                &scales_le[r * s_row_b..(r + 1) * s_row_b],
                biases_le.map(|b| &b[r * b_row_b..(r + 1) * b_row_b]),
                cols,
                &mut row_f32,
            )
            .unwrap();
            for t in 0..seq_len {
                let x_row = &x[t * cols..(t + 1) * cols];
                let mut acc = 0.0f64;
                for (&xv, &wv) in x_row.iter().zip(row_f32.iter()) {
                    acc += f64::from(xv) * f64::from(f16::from_f32(wv).to_f32());
                }
                out[t * rows + r] = acc as f32;
            }
        }
        out
    }

    fn assert_close(got: &[f32], expected: &[f32], abs_tol: f32, rel_tol: f32, ctx_label: &str) {
        assert_eq!(got.len(), expected.len(), "{ctx_label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                g.is_finite() == e.is_finite(),
                "{ctx_label}[{i}]: finiteness mismatch got={g} expected={e}"
            );
            let diff = (g - e).abs();
            let tol = abs_tol + rel_tol * e.abs();
            if diff > max_abs {
                max_abs = diff;
                worst_idx = i;
            }
            assert!(
                diff <= tol,
                "{ctx_label}[{i}]: got={g} expected={e} diff={diff} > tol={tol}"
            );
        }
        let _ = (max_abs, worst_idx);
    }

    fn cpu_philox_gumbel_f32(seed: u64, step: u64, row_idx: u32) -> f32 {
        let bits = philox4x32_10(
            [step as u32, (step >> 32) as u32, row_idx, 0],
            [seed as u32, (seed >> 32) as u32],
        );
        let mut v = ((bits[0] as f32) + 0.5f32) * 2.328_306_4e-10_f32;
        v = v.min(f32::from_bits(0x3F7F_FFFF));
        let exp1 = if v < 0.01f32 {
            v * (1.0f32 + v * (0.5f32 + v * (0.333_333_34_f32 + v * 0.25f32)))
        } else {
            -(1.0f32 - v).ln()
        };
        -exp1.ln()
    }

    fn median_f64(mut vals: Vec<f64>) -> f64 {
        vals.sort_by(|a, b| a.total_cmp(b));
        let n = vals.len();
        if n % 2 == 1 {
            vals[n / 2]
        } else {
            0.5 * (vals[n / 2 - 1] + vals[n / 2])
        }
    }

    #[test]
    fn gpu_codecs_bit_exact_fp8_e8m0_fp4() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        // 1. All 256 FP8 E4M3FN weight values via MXFP8 embed_gather with E8M0 scale = 127 (1.0).
        {
            let spec = QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            };
            let w: Vec<u8> = (0u8..=255).collect();
            let s = vec![127u8; 256 / 32];
            let w_buf = ctx.buffer_from_bytes(&w).unwrap();
            let s_buf = ctx.buffer_from_bytes(&s).unwrap();
            let tok_buf = ctx.buffer_from_slice(&[0u32]).unwrap();
            let out_buf = ctx.alloc_shared(256 * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_embed_gather_quant(
                &enc, spec, &w_buf, 0, &s_buf, 0, None, &tok_buf, 0, &out_buf, 0, 1, 256, 1,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let got = out_buf.as_slice::<f32>();
            for v in 0u8..=255 {
                let exp = decode_fp8_e4m3fn(v);
                let g = got[v as usize];
                if exp.is_nan() {
                    assert!(g.is_nan(), "FP8 0x{v:02X}: expected NaN, got {g}");
                } else {
                    assert_eq!(
                        g.to_bits(),
                        exp.to_bits(),
                        "FP8 0x{v:02X}: got {g} (0x{:08X}), expected {exp} (0x{:08X})",
                        g.to_bits(),
                        exp.to_bits()
                    );
                }
            }
        }

        // 2. All 256 E8M0 scale values via MXFP8 embed_gather with FP8 weight = 1.0 (0x38).
        {
            let spec = QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            };
            let hidden = 256 * 32;
            let w = vec![0x38u8; hidden]; // 1.0 in FP8 E4M3FN
            let s: Vec<u8> = (0u8..=255).collect();
            let w_buf = ctx.buffer_from_bytes(&w).unwrap();
            let s_buf = ctx.buffer_from_bytes(&s).unwrap();
            let tok_buf = ctx.buffer_from_slice(&[0u32]).unwrap();
            let out_buf = ctx.alloc_shared(hidden * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_embed_gather_quant(
                &enc, spec, &w_buf, 0, &s_buf, 0, None, &tok_buf, 0, &out_buf, 0, 1, hidden, 1,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let got = out_buf.as_slice::<f32>();
            for sc in 0u8..=255 {
                let exp = decode_e8m0(sc);
                let g = got[sc as usize * 32];
                if sc == 0 {
                    // 2^-127 is an FP32 subnormal; Apple Silicon FP32 multiply is FTZ.
                    assert!(
                        g == 0.0 || g.to_bits() == exp.to_bits(),
                        "E8M0 0x00: unexpected {g} (0x{:08X})",
                        g.to_bits()
                    );
                } else {
                    assert_eq!(
                        g.to_bits(),
                        exp.to_bits(),
                        "E8M0 0x{sc:02X}: got {g} (0x{:08X}), expected {exp} (0x{:08X})",
                        g.to_bits(),
                        exp.to_bits()
                    );
                }
            }
        }

        // 3. All 16 FP4 E2M1 nibbles via NVFP4 embed_gather with FP8 scale = 1.0 (0x38).
        {
            let spec = QuantSpec {
                mode: QuantMode::Nvfp4,
                bits: 4,
                group_size: 16,
                scale_dtype: ScaleDtype::U8,
            };
            let mut w = Vec::with_capacity(8);
            for pair in 0u8..8 {
                let lo = pair * 2;
                let hi = lo + 1;
                w.push(lo | (hi << 4));
            }
            let s = vec![0x38u8; 1]; // 1.0 in FP8 E4M3FN
            let w_buf = ctx.buffer_from_bytes(&w).unwrap();
            let s_buf = ctx.buffer_from_bytes(&s).unwrap();
            let tok_buf = ctx.buffer_from_slice(&[0u32]).unwrap();
            let out_buf = ctx.alloc_shared(16 * 4).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_embed_gather_quant(
                &enc, spec, &w_buf, 0, &s_buf, 0, None, &tok_buf, 0, &out_buf, 0, 1, 16, 1,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let got = out_buf.as_slice::<f32>();
            for q in 0u8..16 {
                let exp = decode_fp4_e2m1(q);
                let g = got[q as usize];
                assert_eq!(
                    g.to_bits(),
                    exp.to_bits(),
                    "FP4 0x{q:X}: got {g} (0x{:08X}), expected {exp} (0x{:08X})",
                    g.to_bits(),
                    exp.to_bits()
                );
            }
        }
    }

    #[test]
    fn gpu_qmv_all_specs_and_offsets_vs_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        // Exhaustively sweep all 29 (mode, bits, group_size, scale_dtype) specs including negative scales!
        for (idx, spec) in all_test_specs().into_iter().enumerate() {
            let rows = 19; // odd row count to exercise 1-row tail
            let cols = 256;
            let synth = SynthQuant::generate(spec, rows, cols, 0x1000 + idx as u64);
            let x = gen_x(cols, 0x2000 + idx as u64);
            let expected = linear_quantized_f64(
                &x,
                rows,
                cols,
                1,
                spec,
                &synth.w,
                &synth.scales,
                synth.biases.as_deref(),
            )
            .unwrap();

            // Test BOTH aligned slab offsets and unaligned non-zero byte offsets!
            for (w_off, s_pad, b_pad, x_pad_f32, y_pad_f32) in [(32, 16, 16, 4, 4), (3, 5, 7, 1, 1)]
            {
                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, w_off, s_pad, b_pad);
                let mut x_padded = vec![99.0f32; x_pad_f32 + cols + 4];
                x_padded[x_pad_f32..x_pad_f32 + cols].copy_from_slice(&x);
                let x_buf = ctx.buffer_from_slice(&x_padded).unwrap();
                let y_buf = ctx.alloc_shared((y_pad_f32 + rows + 4) * 4).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_qmv(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &x_buf,
                    x_pad_f32 * 4,
                    &y_buf,
                    y_pad_f32 * 4,
                    rows,
                    cols,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got = &y_buf.as_slice::<f32>()[y_pad_f32..y_pad_f32 + rows];
                assert_close(
                    got,
                    &expected,
                    5e-4,
                    5e-5,
                    &format!("qmv {spec} w_off={w_off}"),
                );
            }
        }

        // Sweep realistic LLM column counts (128, 256, 2560, 4096) across all 5 formats!
        for (f_idx, spec) in representative_5_specs().into_iter().enumerate() {
            for cols in [128usize, 256, 2560, 4096] {
                let rows = 11;
                let synth =
                    SynthQuant::generate(spec, rows, cols, 0x3000 + (f_idx * 100 + cols) as u64);
                let x = gen_x(cols, 0x4000 + cols as u64);
                let expected = linear_quantized_f64(
                    &x,
                    rows,
                    cols,
                    1,
                    spec,
                    &synth.w,
                    &synth.scales,
                    synth.biases.as_deref(),
                )
                .unwrap();

                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 64, 32, 32);
                let x_buf = ctx.buffer_from_slice(&x).unwrap();
                let y_buf = ctx.alloc_shared(rows * 4).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_qmv(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &x_buf,
                    0,
                    &y_buf,
                    0,
                    rows,
                    cols,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                assert_close(
                    y_buf.as_slice::<f32>(),
                    &expected,
                    2e-3,
                    1e-4,
                    &format!("qmv_dims {spec} cols={cols}"),
                );
            }
        }
    }

    #[test]
    fn gpu_qmv_swiglu_all_formats_vs_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let inter = 29; // odd inter_dim
            let in_dim = 256;
            let gate = SynthQuant::generate(spec, inter, in_dim, 0x5000 + idx as u64);
            let up = SynthQuant::generate(spec, inter, in_dim, 0x6000 + idx as u64);
            let x = gen_x(in_dim, 0x7000 + idx as u64);

            let g_ref = linear_quantized_f64(
                &x,
                inter,
                in_dim,
                1,
                spec,
                &gate.w,
                &gate.scales,
                gate.biases.as_deref(),
            )
            .unwrap();
            let u_ref = linear_quantized_f64(
                &x,
                inter,
                in_dim,
                1,
                spec,
                &up.w,
                &up.scales,
                up.biases.as_deref(),
            )
            .unwrap();
            let expected: Vec<f32> = g_ref
                .iter()
                .zip(u_ref.iter())
                .map(|(&g, &u)| (silu_f64(f64::from(g)) * f64::from(u)) as f32)
                .collect();

            let interleaved_bytes = interleave_gate_up_quant(
                spec,
                inter,
                in_dim,
                &gate.w,
                &gate.scales,
                gate.biases.as_deref(),
                &up.w,
                &up.scales,
                up.biases.as_deref(),
            )
            .unwrap();
            let interleaved = SynthQuant {
                w: interleaved_bytes.weights,
                scales: interleaved_bytes.scales,
                biases: interleaved_bytes.biases,
            };

            for (w_off, s_pad, b_pad) in [(64, 32, 32), (5, 3, 7)] {
                let (slab, wo, so, bo) = interleaved.upload_into_slab(&ctx, w_off, s_pad, b_pad);
                let x_buf = ctx.buffer_from_slice(&x).unwrap();
                let out_buf = ctx.alloc_shared((inter + 4) * 4).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_qmv_swiglu(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &x_buf,
                    0,
                    &out_buf,
                    8,
                    inter,
                    in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got = &out_buf.as_slice::<f32>()[2..2 + inter];
                assert_close(
                    got,
                    &expected,
                    1e-3,
                    2e-4,
                    &format!("qmv_swiglu {spec} w_off={w_off}"),
                );
            }
        }
    }

    #[test]
    fn gpu_lm_head_quant_greedy_and_nan_inf_edge_cases() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        // 1. All 5 formats vs CPU f64 argmax, max_logit, logsumexp, plus GPU-indirect embed_gather chain!
        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let vocab = 317; // crosses multiple 128-row TGs with odd tail
            let hidden = 128;
            let synth = SynthQuant::generate(spec, vocab, hidden, 0x8000 + idx as u64);
            let x = gen_x(hidden, 0x9000 + idx as u64);
            let logits = linear_quantized_f64(
                &x,
                vocab,
                hidden,
                1,
                spec,
                &synth.w,
                &synth.scales,
                synth.biases.as_deref(),
            )
            .unwrap();

            let mut exp_max = f64::NEG_INFINITY;
            let mut exp_arg = 0u32;
            for (r, &l) in logits.iter().enumerate() {
                let lf = f64::from(l);
                if lf > exp_max {
                    exp_max = lf;
                    exp_arg = r as u32;
                }
            }
            let sum_exp: f64 = logits.iter().map(|&l| (f64::from(l) - exp_max).exp()).sum();
            let exp_lse = (exp_max + sum_exp.ln()) as f32;

            let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 48, 16, 16);
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let scratch = ctx
                .alloc_private(QuantPipelines::lm_head_scratch_bytes(vocab) + 64)
                .unwrap();
            let result_buf = ctx
                .alloc_shared(std::mem::size_of::<LmHeadResult>() * 3)
                .unwrap();
            let embed_out = ctx.alloc_shared(hidden * 4).unwrap();

            let out_off = std::mem::size_of::<LmHeadResult>();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_lm_head_quant_greedy(
                &enc,
                spec,
                &slab,
                wo,
                &slab,
                so,
                bo.map(|off| (&slab, off)),
                &x_buf,
                0,
                &scratch,
                16,
                &result_buf,
                out_off,
                vocab,
                hidden,
            );
            // Chain GPU-indirect embed_gather directly reading argmax_idx at `out_off`!
            qp.encode_embed_gather_quant(
                &enc,
                spec,
                &slab,
                wo,
                &slab,
                so,
                bo.map(|off| (&slab, off)),
                &result_buf,
                out_off,
                &embed_out,
                0,
                vocab,
                hidden,
                1,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let res = result_buf.as_slice::<LmHeadResult>()[1];
            assert_eq!(res.argmax_idx, exp_arg, "lm_head greedy {spec} argmax");
            assert!(
                (res.max_logit - exp_max as f32).abs() < 1e-3,
                "lm_head greedy {spec} max_logit: got={} exp={}",
                res.max_logit,
                exp_max
            );
            assert!(
                (res.logsumexp - exp_lse).abs() < 2e-3,
                "lm_head greedy {spec} lse: got={} exp={exp_lse}",
                res.logsumexp
            );

            let exp_embed = embed_gather_quantized_f32(
                &[exp_arg],
                vocab,
                hidden,
                spec,
                &synth.w,
                &synth.scales,
                synth.biases.as_deref(),
            )
            .unwrap();
            assert_close(
                embed_out.as_slice::<f32>(),
                &exp_embed,
                1e-6,
                1e-6,
                &format!("chained embed_gather {spec}"),
            );
        }

        // 2. Exact tie-breaking (smallest index wins), NaN rejection, and -inf handling!
        {
            let spec = QuantSpec {
                mode: QuantMode::Affine,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::F32,
            };
            let vocab = 260;
            let hidden = 32;
            // All weights q = 1, x = 1.0 -> logit[r] = 32 * (scale[r] + bias[r]).
            let w = vec![1u8; vocab * hidden];
            let mut scales_f32 = vec![0.0f32; vocab];
            let mut biases_f32 = vec![-1.0f32; vocab];
            // Row 5 -> NaN (must be rejected!), row 17 -> +2.0 (tie winner!), row 145 -> +2.0 (tie loser),
            // row 200 -> -inf (must not beat finite rows).
            biases_f32[5] = f32::NAN;
            biases_f32[17] = 2.0;
            biases_f32[145] = 2.0;
            biases_f32[200] = f32::NEG_INFINITY;
            scales_f32[5] = f32::NAN;

            let s_bytes: Vec<u8> = scales_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x = vec![1.0f32; hidden];

            let w_buf = ctx.buffer_from_bytes(&w).unwrap();
            let s_buf = ctx.buffer_from_bytes(&s_bytes).unwrap();
            let b_buf = ctx.buffer_from_bytes(&b_bytes).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let scratch = ctx
                .alloc_private(QuantPipelines::lm_head_scratch_bytes(vocab))
                .unwrap();
            let res_buf = ctx
                .alloc_shared(std::mem::size_of::<LmHeadResult>())
                .unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_lm_head_quant_greedy(
                &enc,
                spec,
                &w_buf,
                0,
                &s_buf,
                0,
                Some((&b_buf, 0)),
                &x_buf,
                0,
                &scratch,
                0,
                &res_buf,
                0,
                vocab,
                hidden,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let res = res_buf.as_slice::<LmHeadResult>()[0];
            assert_eq!(
                res.argmax_idx, 17,
                "smallest index must win ties and reject NaN"
            );
            assert!((res.max_logit - 64.0).abs() < 1e-4);
            assert!(res.logsumexp.is_finite());

            // Also test all -inf + NaN -> smallest non-NaN row (row 1) wins!
            let mut b_neg = vec![f32::NEG_INFINITY; vocab];
            b_neg[0] = f32::NAN;
            let b_neg_bytes: Vec<u8> = b_neg.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_neg_buf = ctx.buffer_from_bytes(&b_neg_bytes).unwrap();
            let s_zero_bytes = vec![0u8; vocab * 4];
            let s_zero_buf = ctx.buffer_from_bytes(&s_zero_bytes).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_lm_head_quant_greedy(
                &enc,
                spec,
                &w_buf,
                0,
                &s_zero_buf,
                0,
                Some((&b_neg_buf, 0)),
                &x_buf,
                0,
                &scratch,
                0,
                &res_buf,
                0,
                vocab,
                hidden,
            );
            enc.end();
            batch.commit_and_wait().unwrap();
            let res_neg = res_buf.as_slice::<LmHeadResult>()[0];
            assert_eq!(res_neg.argmax_idx, 1, "first non-NaN -inf row must win");
            assert_eq!(res_neg.max_logit, f32::NEG_INFINITY);
        }

        // 3. MXFP8 NaN byte (0x7F) rejection in lm_head_quant_greedy!
        {
            let spec = QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            };
            let vocab = 70;
            let hidden = 32;
            let mut w = vec![0x30u8; vocab * hidden]; // 0.5
            w[0] = 0x7F; // NaN in row 0
            w[41 * hidden..42 * hidden].fill(0x40); // 2.0 in row 41
            let s = vec![127u8; vocab];
            let x = vec![1.0f32; hidden];

            let w_buf = ctx.buffer_from_bytes(&w).unwrap();
            let s_buf = ctx.buffer_from_bytes(&s).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let scratch = ctx
                .alloc_private(QuantPipelines::lm_head_scratch_bytes(vocab))
                .unwrap();
            let res_buf = ctx
                .alloc_shared(std::mem::size_of::<LmHeadResult>())
                .unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            qp.encode_lm_head_quant_greedy(
                &enc, spec, &w_buf, 0, &s_buf, 0, None, &x_buf, 0, &scratch, 0, &res_buf, 0, vocab,
                hidden,
            );
            enc.end();
            batch.commit_and_wait().unwrap();
            let res = res_buf.as_slice::<LmHeadResult>()[0];
            assert_eq!(res.argmax_idx, 41, "MXFP8 0x7F NaN row must be rejected");
        }
    }

    #[test]
    fn gpu_lm_head_quant_flash_gumbel_all_formats_vs_cpu_philox() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let vocab = 149; // crosses 5 32-row TGs with odd tail
            let hidden = 128;
            let synth = SynthQuant::generate(spec, vocab, hidden, 0xA000 + idx as u64);
            let x = gen_x(hidden, 0xB000 + idx as u64);
            let logits = linear_quantized_f64(
                &x,
                vocab,
                hidden,
                1,
                spec,
                &synth.w,
                &synth.scales,
                synth.biases.as_deref(),
            )
            .unwrap();

            let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 32, 16, 16);
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let scratch = ctx
                .alloc_private(QuantPipelines::flash_gumbel_scratch_bytes(vocab) + 32)
                .unwrap();
            let tok_ring = ctx.alloc_shared(8 * 4).unwrap();

            for (slot, (temp, seed, step)) in [
                (0.0f32, 0x1234_5678_9ABC_DEF0u64, 0u64),
                (0.8f32, 0xDEAD_BEEF_CAFE_BABEu64, 7u64),
                (1.5f32, 0x0102_0304_0506_0708u64, 42u64),
            ]
            .into_iter()
            .enumerate()
            {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_idx = 0u32;
                for (r, &l) in logits.iter().enumerate() {
                    let score = if temp > 0.0 {
                        l / temp + cpu_philox_gumbel_f32(seed, step, r as u32)
                    } else {
                        l
                    };
                    if score > best_score {
                        best_score = score;
                        best_idx = r as u32;
                    }
                }

                let out_off = (slot + 1) * 4;
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_lm_head_quant_flash_gumbel(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &x_buf,
                    0,
                    &scratch,
                    8,
                    &tok_ring,
                    out_off,
                    vocab,
                    hidden,
                    temp,
                    seed,
                    step,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got_tok = tok_ring.as_slice::<u32>()[slot + 1];
                assert_eq!(
                    got_tok, best_idx,
                    "flash_gumbel {spec} T={temp} step={step}: got={got_tok} exp={best_idx}"
                );
            }
        }
    }

    #[test]
    fn gpu_embed_gather_quant_all_formats_offsets_and_oob() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let vocab = 37;
            let hidden = 128;
            let synth = SynthQuant::generate(spec, vocab, hidden, 0xC000 + idx as u64);
            let valid_ids = [0u32, 13, 36, 5];
            let expected_valid = embed_gather_quantized_f32(
                &valid_ids,
                vocab,
                hidden,
                spec,
                &synth.w,
                &synth.scales,
                synth.biases.as_deref(),
            )
            .unwrap();

            // Include an OOB token ID (999) sandwiched between valid IDs; must zero-fill!
            let mut tok_padded = vec![777u32; 7];
            tok_padded[1] = valid_ids[0];
            tok_padded[2] = 999; // OOB
            tok_padded[3] = valid_ids[1];
            tok_padded[4] = valid_ids[2];
            tok_padded[5] = vocab as u32; // exact boundary OOB
            tok_padded[6] = valid_ids[3];
            let seq_len = 6;

            for (w_off, s_pad, b_pad, out_pad_f32) in [(32, 16, 16, 4), (3, 5, 7, 1)] {
                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, w_off, s_pad, b_pad);
                let tok_buf = ctx.buffer_from_slice(&tok_padded).unwrap();
                let mut out_init = vec![123.456f32; out_pad_f32 + seq_len * hidden + 4];
                let out_buf = ctx.buffer_from_slice(&out_init).unwrap();
                let _ = &mut out_init;

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_embed_gather_quant(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &tok_buf,
                    4, // tok_off = 4 bytes -> starts at tok_padded[1]
                    &out_buf,
                    out_pad_f32 * 4,
                    vocab,
                    hidden,
                    seq_len,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got = &out_buf.as_slice::<f32>()[out_pad_f32..out_pad_f32 + seq_len * hidden];
                assert_close(
                    &got[0..hidden],
                    &expected_valid[0..hidden],
                    1e-6,
                    1e-6,
                    &format!("embed {spec} row0 w_off={w_off}"),
                );
                assert!(
                    got[hidden..2 * hidden].iter().all(|&v| v == 0.0),
                    "embed {spec} OOB row 1 must be zero-filled"
                );
                assert_close(
                    &got[2 * hidden..3 * hidden],
                    &expected_valid[hidden..2 * hidden],
                    1e-6,
                    1e-6,
                    &format!("embed {spec} row2"),
                );
                assert_close(
                    &got[3 * hidden..4 * hidden],
                    &expected_valid[2 * hidden..3 * hidden],
                    1e-6,
                    1e-6,
                    &format!("embed {spec} row3"),
                );
                assert!(
                    got[4 * hidden..5 * hidden].iter().all(|&v| v == 0.0),
                    "embed {spec} boundary OOB row 4 must be zero-filled"
                );
                assert_close(
                    &got[5 * hidden..6 * hidden],
                    &expected_valid[3 * hidden..4 * hidden],
                    1e-6,
                    1e-6,
                    &format!("embed {spec} row5"),
                );
            }
        }
    }

    #[test]
    fn gpu_qmm_all_formats_seq_lens_and_tiles_vs_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let out_dim = 73; // crosses BN=32 and BN=64 tiles with odd tail
            let in_dim = match spec.group_size {
                16 => 80,  // non-multiple of BK=64
                32 => 96,  // non-multiple of BK=64
                64 => 192, // multiple of 64 (3 * BK)
                _ => 256,
            };
            let synth = SynthQuant::generate(spec, out_dim, in_dim, 0xD000 + idx as u64);

            for &seq_len in &[1usize, 7, 32, 65] {
                let x = gen_x(seq_len * in_dim, 0xE000 + (idx * 100 + seq_len) as u64);
                let expected = linear_quantized_f64(
                    &x,
                    out_dim,
                    in_dim,
                    seq_len,
                    spec,
                    &synth.w,
                    &synth.scales,
                    synth.biases.as_deref(),
                )
                .unwrap();
                let expected_f16w = linear_quantized_f16w_f64(
                    &x,
                    out_dim,
                    in_dim,
                    seq_len,
                    spec,
                    &synth.w,
                    &synth.scales,
                    synth.biases.as_deref(),
                );

                let (w_off, s_pad, b_pad, x_pad) = if seq_len == 7 {
                    (3, 5, 7, 1) // unaligned offsets
                } else {
                    (32, 16, 16, 4) // aligned offsets
                };
                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, w_off, s_pad, b_pad);
                let mut x_buf_host = vec![0.0f32; x_pad + x.len() + 4];
                x_buf_host[x_pad..x_pad + x.len()].copy_from_slice(&x);
                let x_buf = ctx.buffer_from_slice(&x_buf_host).unwrap();

                // Test BOTH BN=32 and BN=64 paths!
                for use_bn64 in [false, true] {
                    let y_pad = 3;
                    let y_buf = ctx
                        .alloc_shared((y_pad + seq_len * out_dim + 4) * 4)
                        .unwrap();
                    let batch = ctx.begin_batch().unwrap();
                    let enc = batch.compute_encoder().unwrap();
                    if use_bn64 {
                        qp.encode_qmm_bn64(
                            &enc,
                            spec,
                            &slab,
                            wo,
                            &slab,
                            so,
                            bo.map(|off| (&slab, off)),
                            &x_buf,
                            x_pad * 4,
                            &y_buf,
                            y_pad * 4,
                            seq_len,
                            out_dim,
                            in_dim,
                        );
                    } else {
                        qp.encode_qmm_bn32(
                            &enc,
                            spec,
                            &slab,
                            wo,
                            &slab,
                            so,
                            bo.map(|off| (&slab, off)),
                            &x_buf,
                            x_pad * 4,
                            &y_buf,
                            y_pad * 4,
                            seq_len,
                            out_dim,
                            in_dim,
                        );
                    }
                    enc.end();
                    batch.commit_and_wait().unwrap();

                    let got = &y_buf.as_slice::<f32>()[y_pad..y_pad + seq_len * out_dim];
                    // Tight check against FP16-rounded weight tile (proves exact MMA + zero bugs).
                    assert_close(
                        got,
                        &expected_f16w,
                        2e-4,
                        5e-5,
                        &format!("qmm_f16w bn64={use_bn64} {spec} seq={seq_len}"),
                    );
                    // End-to-end check against full f32-dequantized f64 reference.
                    assert_close(
                        got,
                        &expected,
                        1.5e-2,
                        5e-3,
                        &format!("qmm bn64={use_bn64} {spec} seq={seq_len}"),
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_qmm_split4_and_d3_zero_vs_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let in_dim = 128;
            // Test both 4-way split (straddling tile boundaries) and 3-way split (d3 == 0)!
            for (d0, d1, d2, d3) in [(35usize, 19, 41, 13), (33, 29, 37, 0)] {
                let total_out = d0 + d1 + d2 + d3;
                let synth = SynthQuant::generate(
                    spec,
                    total_out,
                    in_dim,
                    0xF000 + (idx * 10 + usize::from(d3 == 0)) as u64,
                );
                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 64, 16, 16);

                for &seq_len in &[1usize, 7, 32, 65] {
                    let x = gen_x(seq_len * in_dim, 0xF500 + seq_len as u64);
                    let full_ref = linear_quantized_f64(
                        &x,
                        total_out,
                        in_dim,
                        seq_len,
                        spec,
                        &synth.w,
                        &synth.scales,
                        synth.biases.as_deref(),
                    )
                    .unwrap();

                    let x_buf = ctx.buffer_from_slice(&x).unwrap();
                    for use_bn64 in [false, true] {
                        let y0 = ctx.alloc_shared((seq_len * d0 + 4) * 4).unwrap();
                        let y1 = ctx.alloc_shared((seq_len * d1 + 4) * 4).unwrap();
                        let y2 = ctx.alloc_shared((seq_len * d2 + 4) * 4).unwrap();
                        let canary = [0xDEAD_BEEFu32; 4];
                        let y3 = if d3 > 0 {
                            ctx.alloc_shared((seq_len * d3 + 4) * 4).unwrap()
                        } else {
                            ctx.buffer_from_slice(&canary).unwrap()
                        };

                        let batch = ctx.begin_batch().unwrap();
                        let enc = batch.compute_encoder().unwrap();
                        if use_bn64 {
                            qp.encode_qmm_split4_bn64(
                                &enc,
                                spec,
                                &slab,
                                wo,
                                &slab,
                                so,
                                bo.map(|off| (&slab, off)),
                                &x_buf,
                                0,
                                &y0,
                                8,
                                d0,
                                &y1,
                                4,
                                d1,
                                &y2,
                                12,
                                d2,
                                &y3,
                                0,
                                d3,
                                seq_len,
                                in_dim,
                            );
                        } else {
                            qp.encode_qmm_split4_bn32(
                                &enc,
                                spec,
                                &slab,
                                wo,
                                &slab,
                                so,
                                bo.map(|off| (&slab, off)),
                                &x_buf,
                                0,
                                &y0,
                                8,
                                d0,
                                &y1,
                                4,
                                d1,
                                &y2,
                                12,
                                d2,
                                &y3,
                                0,
                                d3,
                                seq_len,
                                in_dim,
                            );
                        }
                        enc.end();
                        batch.commit_and_wait().unwrap();

                        let y0_got = &y0.as_slice::<f32>()[2..2 + seq_len * d0];
                        let y1_got = &y1.as_slice::<f32>()[1..1 + seq_len * d1];
                        let y2_got = &y2.as_slice::<f32>()[3..3 + seq_len * d2];
                        let mut exp0 = Vec::with_capacity(seq_len * d0);
                        let mut exp1 = Vec::with_capacity(seq_len * d1);
                        let mut exp2 = Vec::with_capacity(seq_len * d2);
                        let mut exp3 = Vec::with_capacity(seq_len * d3);
                        for r in 0..seq_len {
                            let row = &full_ref[r * total_out..(r + 1) * total_out];
                            exp0.extend_from_slice(&row[0..d0]);
                            exp1.extend_from_slice(&row[d0..d0 + d1]);
                            exp2.extend_from_slice(&row[d0 + d1..d0 + d1 + d2]);
                            exp3.extend_from_slice(&row[d0 + d1 + d2..total_out]);
                        }
                        assert_close(
                            y0_got,
                            &exp0,
                            1.5e-2,
                            5e-3,
                            &format!("split4 y0 bn64={use_bn64} {spec} seq={seq_len}"),
                        );
                        assert_close(
                            y1_got,
                            &exp1,
                            1.5e-2,
                            5e-3,
                            &format!("split4 y1 bn64={use_bn64} {spec} seq={seq_len}"),
                        );
                        assert_close(
                            y2_got,
                            &exp2,
                            1.5e-2,
                            5e-3,
                            &format!("split4 y2 bn64={use_bn64} {spec} seq={seq_len}"),
                        );
                        if d3 > 0 {
                            let y3_got = &y3.as_slice::<f32>()[..seq_len * d3];
                            assert_close(
                                y3_got,
                                &exp3,
                                1.5e-2,
                                5e-3,
                                &format!("split4 y3 bn64={use_bn64} {spec} seq={seq_len}"),
                            );
                        } else {
                            assert_eq!(
                                y3.as_slice::<u32>(),
                                &canary,
                                "d3 == 0 must never touch y3"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_qmm_swiglu_all_formats_vs_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();

        for (idx, spec) in representative_5_specs().into_iter().enumerate() {
            let inter = 41; // crosses 32-col SwiGLU tile with odd tail
            let in_dim = 128;
            let gate = SynthQuant::generate(spec, inter, in_dim, 0x11000 + idx as u64);
            let up = SynthQuant::generate(spec, inter, in_dim, 0x12000 + idx as u64);
            let interleaved_bytes = interleave_gate_up_quant(
                spec,
                inter,
                in_dim,
                &gate.w,
                &gate.scales,
                gate.biases.as_deref(),
                &up.w,
                &up.scales,
                up.biases.as_deref(),
            )
            .unwrap();
            let interleaved = SynthQuant {
                w: interleaved_bytes.weights,
                scales: interleaved_bytes.scales,
                biases: interleaved_bytes.biases,
            };
            let (slab, wo, so, bo) = interleaved.upload_into_slab(&ctx, 32, 16, 16);

            for &seq_len in &[1usize, 7, 32, 65] {
                let x = gen_x(seq_len * in_dim, 0x13000 + seq_len as u64);
                let g_ref = linear_quantized_f64(
                    &x,
                    inter,
                    in_dim,
                    seq_len,
                    spec,
                    &gate.w,
                    &gate.scales,
                    gate.biases.as_deref(),
                )
                .unwrap();
                let u_ref = linear_quantized_f64(
                    &x,
                    inter,
                    in_dim,
                    seq_len,
                    spec,
                    &up.w,
                    &up.scales,
                    up.biases.as_deref(),
                )
                .unwrap();
                let expected: Vec<f32> = g_ref
                    .iter()
                    .zip(u_ref.iter())
                    .map(|(&g, &u)| (silu_f64(f64::from(g)) * f64::from(u)) as f32)
                    .collect();

                let x_buf = ctx.buffer_from_slice(&x).unwrap();
                let out_pad = 2;
                let out_buf = ctx
                    .alloc_shared((out_pad + seq_len * inter + 4) * 4)
                    .unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                qp.encode_qmm_swiglu(
                    &enc,
                    spec,
                    &slab,
                    wo,
                    &slab,
                    so,
                    bo.map(|off| (&slab, off)),
                    &x_buf,
                    0,
                    &out_buf,
                    out_pad * 4,
                    seq_len,
                    inter,
                    in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got = &out_buf.as_slice::<f32>()[out_pad..out_pad + seq_len * inter];
                assert_close(
                    got,
                    &expected,
                    2.0e-2,
                    8e-3,
                    &format!("qmm_swiglu {spec} seq={seq_len}"),
                );
            }
        }
    }

    #[test]
    #[ignore = "M4 Max cold-SLC (>= 200 MiB) bandwidth benchmark"]
    fn bench_quant_m4_max() {
        let ctx = MetalContext::new().expect("Metal device required");
        let qp = QuantPipelines::new(&ctx).unwrap();
        let info = ctx.device_info();
        let copy_bw = ctx.bench_copy_bandwidth(256 * 1024 * 1024, 5).unwrap();

        eprintln!("\n======================================================================");
        eprintln!("Merlin M2 Quantized Kernel Benchmark ({})", info.name);
        eprintln!(
            "Anchor: copy_bandwidth_f4 (256 MiB x 2) = {:.1} GB/s ({:.3} ms GPU)",
            copy_bw.median_gb_s, copy_bw.median_gpu_ms
        );
        eprintln!("======================================================================");

        let bench_specs = [
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 4,
                group_size: 64,
                scale_dtype: ScaleDtype::Bf16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 6,
                group_size: 64,
                scale_dtype: ScaleDtype::Bf16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 8,
                group_size: 64,
                scale_dtype: ScaleDtype::Bf16,
            },
            QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            },
            QuantSpec {
                mode: QuantMode::Nvfp4,
                bits: 4,
                group_size: 16,
                scale_dtype: ScaleDtype::U8,
            },
        ];

        // 1. Cold-SLC (>= 256 MiB ring) Decode QMV [12288 x 4096] across all 5 formats.
        let rows = 12_288usize;
        let cols = 4_096usize;
        let bf16_bytes = (rows * cols * 2 + cols * 4 + rows * 4) as f64;
        let x = gen_x(cols, 0xCAFE_BABE_1234_5678);
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let y_buf = ctx.alloc_shared(rows * 4).unwrap();

        eprintln!(
            "\n--- 1. Decode QMV [{rows} x {cols}] (Cold-SLC Ring >= 256 MiB, SplitMix64) ---"
        );
        for (idx, &spec) in bench_specs.iter().enumerate() {
            let w_bytes = rows * spec.weight_row_bytes(cols);
            let s_bytes = rows * spec.scales_row_bytes(cols);
            let b_bytes = rows * spec.biases_row_bytes(cols);
            let mat_bytes = w_bytes + s_bytes + b_bytes;
            let ring_count = (256 * 1024 * 1024usize).div_ceil(mat_bytes).max(2);

            let mut ring_bufs = Vec::with_capacity(ring_count);
            for r in 0..ring_count {
                let synth =
                    SynthQuant::generate(spec, rows, cols, 0x20000 + (idx * 100 + r) as u64);
                let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 0, 64, 64);
                ring_bufs.push((slab, wo, so, bo));
            }

            let batch_reps = ring_count * 2;
            let run_once = || -> (f64, f64) {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for rep in 0..batch_reps {
                    let (slab, wo, so, bo) = &ring_bufs[rep % ring_count];
                    qp.encode_qmv(
                        &enc,
                        spec,
                        slab,
                        *wo,
                        slab,
                        *so,
                        bo.map(|off| (slab, off)),
                        &x_buf,
                        0,
                        &y_buf,
                        0,
                        rows,
                        cols,
                    );
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                (gpu / batch_reps as f64, t.wall_ms / batch_reps as f64)
            };

            let _ = run_once();
            let mut gpu_samples = Vec::new();
            let mut wall_samples = Vec::new();
            for _ in 0..9 {
                let (g, w) = run_once();
                gpu_samples.push(g);
                wall_samples.push(w);
            }
            let gpu_ms = median_f64(gpu_samples);
            let wall_ms = median_f64(wall_samples);

            // Live CPU checksum prevents DCE.
            let checksum: f64 = y_buf
                .as_slice::<f32>()
                .iter()
                .map(|&v| {
                    assert!(v.is_finite(), "non-finite output in {spec} bench");
                    f64::from(v)
                })
                .sum();
            assert!(checksum.abs() > 1e-6, "unexpected zero checksum for {spec}");

            let phys_bytes = (mat_bytes + cols * 4 + rows * 4) as f64;
            let phys_gbs = phys_bytes / (gpu_ms * 1e6);
            let equiv_gbs = bf16_bytes / (gpu_ms * 1e6);
            eprintln!(
                "  {:<22} ring={} ({:.0} MiB) | {:.4} ms GPU ({:.4} ms wall) | phys {:5.1} GB/s | BF16-equiv {:6.1} GB/s | chk={:.2}",
                spec.short_name(),
                ring_count,
                (ring_count * mat_bytes) as f64 / (1024.0 * 1024.0),
                gpu_ms,
                wall_ms,
                phys_gbs,
                equiv_gbs,
                checksum
            );
            drop(ring_bufs);
        }

        // 2. Cold-SLC Fused lm_head_quant_greedy [248320 x 2560] for Affine-4bit g64 bf16 & NVFP4.
        let vocab = 248_320usize;
        let hidden = 2_560usize;
        let lm_bf16_bytes = (vocab * hidden * 2 + hidden * 4) as f64;
        let x_lm = gen_x(hidden, 0xFACE_B00C_1234_5678);
        let x_lm_buf = ctx.buffer_from_slice(&x_lm).unwrap();
        let lm_scratch = ctx
            .alloc_private(QuantPipelines::lm_head_scratch_bytes(vocab))
            .unwrap();
        let lm_res = ctx
            .alloc_shared(std::mem::size_of::<LmHeadResult>())
            .unwrap();

        eprintln!(
            "\n--- 2. Fused lm_head_quant_greedy [{vocab} x {hidden}] (Cold-SLC >= 256 MiB) ---"
        );
        for &spec in &[
            bench_specs[0],
            bench_specs[2],
            bench_specs[3],
            bench_specs[4],
        ] {
            let mat_bytes = vocab
                * (spec.weight_row_bytes(hidden)
                    + spec.scales_row_bytes(hidden)
                    + spec.biases_row_bytes(hidden));
            let synth = SynthQuant::generate(spec, vocab, hidden, 0x40000 + spec.bits as u64);
            let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 0, 64, 64);

            let run_lm = || -> (f64, f64) {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for _ in 0..3 {
                    qp.encode_lm_head_quant_greedy(
                        &enc,
                        spec,
                        &slab,
                        wo,
                        &slab,
                        so,
                        bo.map(|off| (&slab, off)),
                        &x_lm_buf,
                        0,
                        &lm_scratch,
                        0,
                        &lm_res,
                        0,
                        vocab,
                        hidden,
                    );
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                (gpu / 3.0, t.wall_ms / 3.0)
            };

            let _ = run_lm();
            let mut gs = Vec::new();
            let mut ws = Vec::new();
            for _ in 0..7 {
                let (g, w) = run_lm();
                gs.push(g);
                ws.push(w);
            }
            let gpu_ms = median_f64(gs);
            let wall_ms = median_f64(ws);
            let res = lm_res.as_slice::<LmHeadResult>()[0];
            assert!(res.argmax_idx < vocab as u32 && res.max_logit.is_finite());

            let phys_gbs = (mat_bytes + hidden * 4) as f64 / (gpu_ms * 1e6);
            let equiv_gbs = lm_bf16_bytes / (gpu_ms * 1e6);
            eprintln!(
                "  {:<22} ({:.0} MiB) | {:.4} ms GPU ({:.4} ms wall) | phys {:5.1} GB/s | BF16-equiv {:6.1} GB/s | argmax={}",
                spec.short_name(),
                mat_bytes as f64 / (1024.0 * 1024.0),
                gpu_ms,
                wall_ms,
                phys_gbs,
                equiv_gbs,
                res.argmax_idx
            );
        }

        // 3. Prefill QMM [seq=64, out=12288, in=4096] TFLOPS across all 5 formats.
        let seq = 64usize;
        let x_pf = gen_x(seq * cols, 0x5555_AAAA_1111_2222);
        let x_pf_buf = ctx.buffer_from_slice(&x_pf).unwrap();
        let y_pf_buf = ctx.alloc_shared(seq * rows * 4).unwrap();
        let flops = 2.0 * (seq as f64) * (rows as f64) * (cols as f64);

        eprintln!("\n--- 3. Prefill QMM [seq={seq}, out={rows}, in={cols}] (0-alloca MMA) ---");
        for (idx, &spec) in bench_specs.iter().enumerate() {
            let synth = SynthQuant::generate(spec, rows, cols, 0x60000 + idx as u64);
            let (slab, wo, so, bo) = synth.upload_into_slab(&ctx, 0, 64, 64);

            let run_pf = || -> (f64, f64) {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for _ in 0..5 {
                    qp.encode_qmm(
                        &enc,
                        spec,
                        &slab,
                        wo,
                        &slab,
                        so,
                        bo.map(|off| (&slab, off)),
                        &x_pf_buf,
                        0,
                        &y_pf_buf,
                        0,
                        seq,
                        rows,
                        cols,
                    );
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                (gpu / 5.0, t.wall_ms / 5.0)
            };

            let _ = run_pf();
            let mut gs = Vec::new();
            let mut ws = Vec::new();
            for _ in 0..7 {
                let (g, w) = run_pf();
                gs.push(g);
                ws.push(w);
            }
            let gpu_ms = median_f64(gs);
            let wall_ms = median_f64(ws);
            let chk: f64 = y_pf_buf
                .as_slice::<f32>()
                .iter()
                .take(1024)
                .map(|&v| f64::from(v))
                .sum();
            assert!(chk.is_finite() && chk.abs() > 1e-6);

            let tflops = flops / (gpu_ms * 1e9);
            eprintln!(
                "  {:<22} | {:.4} ms GPU ({:.4} ms wall) | {:5.2} TFLOPS | chk={:.2}",
                spec.short_name(),
                gpu_ms,
                wall_ms,
                tflops,
                chk
            );
        }

        let peak_gib =
            crate::peak_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0_f64.powi(3));
        eprintln!("\nLifetime peak phys_footprint: {peak_gib:.2} GiB");
        eprintln!("======================================================================\n");
    }
}
