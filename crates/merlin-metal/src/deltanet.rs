//! Gated DeltaNet Metal kernels (causal conv1d + SiLU, split L2 QK-norm,
//! gated delta-rule recurrence in FP32/FP16 state, RMSNormGated, and
//! single-dispatch 5-in-1 GDN decode mega-ops).

use half::f16;

use crate::{ComputeEncoder, ComputePipeline, GpuTiming, MetalBuffer, MetalContext, MetalError};

/// Maximum `kernel_size` supported by `causal_conv1d_silu_f32` and GDN decode mega-ops.
pub const MAX_CONV_KERNEL: usize = 8;

/// Maximum `dk` supported by `gated_delta_recurrence_*` and GDN decode mega-ops.
pub const MAX_GDN_DK: usize = 256;

/// Maximum `dv` supported by single-dispatch GDN decode mega-ops (`v_tg` / `y_tg` SRAM).
pub const MAX_GDN_MEGA_DV: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CausalConv1dParams {
    seq_len: u32,
    conv_dim: u32,
    kernel_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SplitL2QkNormParams {
    seq_len: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GatedDeltaRecurrenceParams {
    seq_len: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    vec4_aligned: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RmsNormGatedParams {
    rows: u32,
    cols: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GdnDecodeMegaParams {
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    conv_kernel: u32,
    eps: f32,
    qk_eps: f32,
    align_flags: u32,
}

/// Host output returned by [`DeltanetPipelines::split_l2_qk_norm_f32`].
#[derive(Debug, Clone)]
pub struct SplitQkvOutput {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Compiled Metal compute pipelines for Gated DeltaNet layers.
///
/// Exposes both zero-allocation `encode_*` methods (taking `&ComputeEncoder` and
/// `(&MetalBuffer, usize)` byte offsets for single-command-buffer 32-layer execution)
/// and standalone host-slice runners for differential verification against `merlin_ops::cpu_ref`.
pub struct DeltanetPipelines {
    causal_conv1d_silu_pso: ComputePipeline,
    split_l2_qk_norm_pso: ComputePipeline,
    gated_delta_recurrence_pso: ComputePipeline,
    gated_delta_recurrence_f16_state_pso: ComputePipeline,
    rmsnorm_gated_pso: ComputePipeline,
    gdn_decode_mega_f32_state_pso: ComputePipeline,
    gdn_decode_mega_f16_state_pso: ComputePipeline,
}

impl DeltanetPipelines {
    /// Build all Gated DeltaNet Metal compute pipelines from `ctx`'s embedded metallib.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            causal_conv1d_silu_pso: ctx.build_pipeline("causal_conv1d_silu_f32")?,
            split_l2_qk_norm_pso: ctx.build_pipeline("split_l2_qk_norm_f32")?,
            gated_delta_recurrence_pso: ctx.build_pipeline("gated_delta_recurrence_f32")?,
            gated_delta_recurrence_f16_state_pso: ctx
                .build_pipeline("gated_delta_recurrence_f16_state")?,
            rmsnorm_gated_pso: ctx.build_pipeline("rmsnorm_gated_f32")?,
            gdn_decode_mega_f32_state_pso: ctx.build_pipeline("gdn_decode_mega_f32_state")?,
            gdn_decode_mega_f16_state_pso: ctx.build_pipeline("gdn_decode_mega_f16_state")?,
        })
    }

    /// Encode `causal_conv1d_silu_f32` into an active compute encoder (zero allocation, no commit).
    ///
    /// - `x`: `[seq_len, conv_dim]` (`f32`)
    /// - `conv_state`: `[kernel_size - 1, conv_dim]` (`f32`, updated in-place)
    /// - `weight`: `[conv_dim, kernel_size]` (`f32`, contiguous `[c * kernel_size + k]`)
    /// - `out`: `[seq_len, conv_dim]` (`f32`)
    ///
    /// Supports `1 <= kernel_size <= 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_causal_conv1d_silu(
        &self,
        enc: &ComputeEncoder,
        x: (&MetalBuffer, usize),
        conv_state: (&MetalBuffer, usize),
        weight: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) {
        assert!(
            (1..=MAX_CONV_KERNEL).contains(&kernel_size),
            "causal_conv1d_silu kernel_size={kernel_size} must be in 1..={MAX_CONV_KERNEL}"
        );
        if seq_len == 0 || conv_dim == 0 {
            return;
        }
        let params = CausalConv1dParams {
            seq_len: seq_len as u32,
            conv_dim: conv_dim as u32,
            kernel_size: kernel_size as u32,
        };
        enc.set_pipeline(&self.causal_conv1d_silu_pso);
        enc.set_buffer(0, x.0, x.1);
        enc.set_buffer(1, conv_state.0, conv_state.1);
        enc.set_buffer(2, weight.0, weight.1);
        enc.set_buffer(3, out.0, out.1);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((conv_dim.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Encode `split_l2_qk_norm_f32` into an active compute encoder (zero allocation, no commit).
    ///
    /// Splits `conv_out [seq_len, 2 * hk * dk + hv * dv]` (`f32`) into:
    /// - `q`: `[seq_len, hk, dk]` (`f32`), L2-normalized and scaled by `dk^-0.5`
    /// - `k`: `[seq_len, hk, dk]` (`f32`), L2-normalized
    /// - `v`: `[seq_len, hv, dv]` (`f32`), copied contiguously from offset `2 * hk * dk`
    #[allow(clippy::too_many_arguments)]
    pub fn encode_split_l2_qk_norm(
        &self,
        enc: &ComputeEncoder,
        conv_out: (&MetalBuffer, usize),
        q: (&MetalBuffer, usize),
        k: (&MetalBuffer, usize),
        v: (&MetalBuffer, usize),
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        eps: f32,
    ) {
        if seq_len == 0 || hk == 0 || dk == 0 {
            return;
        }
        let params = SplitL2QkNormParams {
            seq_len: seq_len as u32,
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            eps,
        };
        let total_rows = seq_len * hk;
        enc.set_pipeline(&self.split_l2_qk_norm_pso);
        enc.set_buffer(0, conv_out.0, conv_out.1);
        enc.set_buffer(1, q.0, q.1);
        enc.set_buffer(2, k.0, k.1);
        enc.set_buffer(3, v.0, v.1);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((total_rows.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Encode `gated_delta_recurrence_f32` into an active compute encoder (zero allocation, no commit).
    ///
    /// - `q`: `[seq_len, hk, dk]` (`f32`)
    /// - `k`: `[seq_len, hk, dk]` (`f32`)
    /// - `v`: `[seq_len, hv, dv]` (`f32`)
    /// - `a`: `[seq_len, hv]` (`f32`)
    /// - `b`: `[seq_len, hv]` (`f32`)
    /// - `a_log`: `[hv]` (`f32`)
    /// - `dt_bias`: `[hv]` (`f32`)
    /// - `state`: `[hv, dv, dk]` (`f32`, updated in-place)
    /// - `out`: `[seq_len, hv, dv]` (`f32`)
    ///
    /// Supports `1 <= dk <= 256` and `hv % hk == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_recurrence(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k: (&MetalBuffer, usize),
        v: (&MetalBuffer, usize),
        a: (&MetalBuffer, usize),
        b: (&MetalBuffer, usize),
        a_log: (&MetalBuffer, usize),
        dt_bias: (&MetalBuffer, usize),
        state: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
    ) {
        assert!(
            (1..=MAX_GDN_DK).contains(&dk),
            "gated_delta_recurrence dk={dk} must be in 1..={MAX_GDN_DK}"
        );
        assert!(
            hk > 0 && hv > 0 && hv.is_multiple_of(hk),
            "gated_delta_recurrence requires hk > 0, hv > 0, hv % hk == 0 (got hk={hk}, hv={hv})"
        );
        if seq_len == 0 || dv == 0 {
            return;
        }
        let vec4_aligned = u32::from(
            dk == 128
                && q.1.is_multiple_of(16)
                && k.1.is_multiple_of(16)
                && state.1.is_multiple_of(16),
        );
        let params = GatedDeltaRecurrenceParams {
            seq_len: seq_len as u32,
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            vec4_aligned,
        };
        enc.set_pipeline(&self.gated_delta_recurrence_pso);
        enc.set_buffer(0, q.0, q.1);
        enc.set_buffer(1, k.0, k.1);
        enc.set_buffer(2, v.0, v.1);
        enc.set_buffer(3, a.0, a.1);
        enc.set_buffer(4, b.0, b.1);
        enc.set_buffer(5, a_log.0, a_log.1);
        enc.set_buffer(6, dt_bias.0, dt_bias.1);
        enc.set_buffer(7, state.0, state.1);
        enc.set_buffer(8, out.0, out.1);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups((dv.div_ceil(4), hv, 1), (128, 1, 1));
    }

    /// Encode `gated_delta_recurrence_f16_state` into an active compute encoder
    /// (zero allocation, no commit).
    ///
    /// Identical layout to [`Self::encode_gated_delta_recurrence`], except `state`
    /// is stored in `half` (`f16`, `[hv, dv, dk]`, `25.2 MB` across 24 Qwen3.5 layers
    /// to stay resident inside M4 Max's `48 MB` SLC) paired with a read-only per-head
    /// FP32 log-gauge `state_scale[hv]` (`S_h = alpha_h * S_tilde_h`, `alpha_h in [0.5, 1.0]`),
    /// while all recurrence arithmetic accumulates in `f32` registers across the entire sequence.
    ///
    /// Supports `1 <= dk <= 256` and `hv % hk == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_recurrence_f16_state(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k: (&MetalBuffer, usize),
        v: (&MetalBuffer, usize),
        a: (&MetalBuffer, usize),
        b: (&MetalBuffer, usize),
        a_log: (&MetalBuffer, usize),
        dt_bias: (&MetalBuffer, usize),
        state: (&MetalBuffer, usize),
        state_scale: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
    ) {
        assert!(
            (1..=MAX_GDN_DK).contains(&dk),
            "gated_delta_recurrence_f16_state dk={dk} must be in 1..={MAX_GDN_DK}"
        );
        assert!(
            hk > 0 && hv > 0 && hv.is_multiple_of(hk),
            "gated_delta_recurrence_f16_state requires hk > 0, hv > 0, hv % hk == 0 (got hk={hk}, hv={hv})"
        );
        if seq_len == 0 || dv == 0 {
            return;
        }
        let vec4_aligned = u32::from(
            dk == 128
                && q.1.is_multiple_of(16)
                && k.1.is_multiple_of(16)
                && state.1.is_multiple_of(8),
        );
        let params = GatedDeltaRecurrenceParams {
            seq_len: seq_len as u32,
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            vec4_aligned,
        };
        enc.set_pipeline(&self.gated_delta_recurrence_f16_state_pso);
        enc.set_buffer(0, q.0, q.1);
        enc.set_buffer(1, k.0, k.1);
        enc.set_buffer(2, v.0, v.1);
        enc.set_buffer(3, a.0, a.1);
        enc.set_buffer(4, b.0, b.1);
        enc.set_buffer(5, a_log.0, a_log.1);
        enc.set_buffer(6, dt_bias.0, dt_bias.1);
        enc.set_buffer(7, state.0, state.1);
        enc.set_buffer(8, out.0, out.1);
        enc.set_bytes(9, &params);
        enc.set_buffer(10, state_scale.0, state_scale.1);
        enc.dispatch_threadgroups((dv.div_ceil(4), hv, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_decode_mega_common(
        &self,
        enc: &ComputeEncoder,
        pso: &ComputePipeline,
        state_vec4_align_bytes: usize,
        mixed_qkv: (&MetalBuffer, usize),
        z: (&MetalBuffer, usize),
        a: (&MetalBuffer, usize),
        b: (&MetalBuffer, usize),
        conv_state: (&MetalBuffer, usize),
        conv_w: (&MetalBuffer, usize),
        a_log: (&MetalBuffer, usize),
        dt_bias: (&MetalBuffer, usize),
        norm_w: (&MetalBuffer, usize),
        state: (&MetalBuffer, usize),
        state_scale: Option<(&MetalBuffer, usize)>,
        out: (&MetalBuffer, usize),
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        eps: f32,
        qk_eps: f32,
    ) {
        assert!(
            (1..=MAX_CONV_KERNEL).contains(&conv_kernel),
            "gdn_decode_mega conv_kernel={conv_kernel} must be in 1..={MAX_CONV_KERNEL}"
        );
        assert!(
            (1..=MAX_GDN_DK).contains(&dk),
            "gdn_decode_mega dk={dk} must be in 1..={MAX_GDN_DK}"
        );
        assert!(
            (1..=MAX_GDN_MEGA_DV).contains(&dv),
            "gdn_decode_mega dv={dv} must be in 1..={MAX_GDN_MEGA_DV}"
        );
        assert!(
            hk > 0 && hv > 0 && hv.is_multiple_of(hk),
            "gdn_decode_mega requires hk > 0, hv > 0, hv % hk == 0 (got hk={hk}, hv={hv})"
        );
        let state_vec4_aligned =
            u32::from(dk == 128 && state.1.is_multiple_of(state_vec4_align_bytes));
        let conv_w_vec4_aligned = u32::from(conv_kernel == 4 && conv_w.1.is_multiple_of(16));
        let align_flags = state_vec4_aligned | (conv_w_vec4_aligned << 1);
        let params = GdnDecodeMegaParams {
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            conv_kernel: conv_kernel as u32,
            eps,
            qk_eps,
            align_flags,
        };
        let repeat = hv / hk;
        let max_tg = pso.max_threads_per_threadgroup().max(64);
        let max_total_sgs = (max_tg / 32).max(2);
        let slots_per_tg = if repeat >= 2 && max_total_sgs >= 8 {
            2
        } else {
            1
        };
        // Saturate per-core SIMD slots (8 simdgroups/slot = 512 threads for repeat>=2,
        // enabling 512-way Phase 1 + 4x pipelined Phase 3 with zero idle simdgroups).
        let desired_sgs_per_slot = if dv >= 32 { 8 } else { 4 };
        let max_sgs_per_slot = (max_total_sgs / slots_per_tg).max(2);
        let sgs_per_slot = desired_sgs_per_slot.min(max_sgs_per_slot);
        let tg_threads = slots_per_tg * sgs_per_slot * 32;

        enc.set_pipeline(pso);
        enc.set_buffer(0, mixed_qkv.0, mixed_qkv.1);
        enc.set_buffer(1, z.0, z.1);
        enc.set_buffer(2, a.0, a.1);
        enc.set_buffer(3, b.0, b.1);
        enc.set_buffer(4, conv_state.0, conv_state.1);
        enc.set_buffer(5, conv_w.0, conv_w.1);
        enc.set_buffer(6, a_log.0, a_log.1);
        enc.set_buffer(7, dt_bias.0, dt_bias.1);
        enc.set_buffer(8, norm_w.0, norm_w.1);
        enc.set_buffer(9, state.0, state.1);
        enc.set_buffer(10, out.0, out.1);
        enc.set_bytes(11, &params);
        if let Some((scale_buf, scale_off)) = state_scale {
            enc.set_buffer(12, scale_buf, scale_off);
        }
        enc.dispatch_threadgroups((hk, 1, 1), (tg_threads, 1, 1));
    }

    /// Encode the single-dispatch 5-in-1 GDN decode mega-op (`seq_len == 1`) with `f32` recurrent state.
    ///
    /// Fuses: `causal_conv1d_silu` (updating `conv_state` in-place, race-free) + `split_qkv` +
    /// `l2_qk_norm` + `gated_delta_recurrence` (updating `state` in-place) + `rmsnorm_gated`
    /// (`* norm_w`, NO `+1.0` offset) into one dispatch with zero intermediate global memory traffic.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_decode_mega_f32_state(
        &self,
        enc: &ComputeEncoder,
        mixed_qkv: (&MetalBuffer, usize),
        z: (&MetalBuffer, usize),
        a: (&MetalBuffer, usize),
        b: (&MetalBuffer, usize),
        conv_state: (&MetalBuffer, usize),
        conv_w: (&MetalBuffer, usize),
        a_log: (&MetalBuffer, usize),
        dt_bias: (&MetalBuffer, usize),
        norm_w: (&MetalBuffer, usize),
        state: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        eps: f32,
        qk_eps: f32,
    ) {
        self.encode_gdn_decode_mega_common(
            enc,
            &self.gdn_decode_mega_f32_state_pso,
            16,
            mixed_qkv,
            z,
            a,
            b,
            conv_state,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            state,
            None,
            out,
            hk,
            hv,
            dk,
            dv,
            conv_kernel,
            eps,
            qk_eps,
        );
    }

    /// Encode the single-dispatch 5-in-1 GDN decode mega-op (`seq_len == 1`) with `f16` SLC-resident
    /// recurrent state (`25.2 MB < 48 MB` M4 Max SLC across 24 Qwen3.5 layers) and per-head FP32
    /// log-gauge `state_scale[hv]` (`S_h = alpha_h * S_tilde_h`, `alpha_h in [0.5, 1.0]`, `3.0 KiB`
    /// total across 24 layers) to eliminate long-context FP16 decay-freeze on slow-tail heads.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_decode_mega_f16_state(
        &self,
        enc: &ComputeEncoder,
        mixed_qkv: (&MetalBuffer, usize),
        z: (&MetalBuffer, usize),
        a: (&MetalBuffer, usize),
        b: (&MetalBuffer, usize),
        conv_state: (&MetalBuffer, usize),
        conv_w: (&MetalBuffer, usize),
        a_log: (&MetalBuffer, usize),
        dt_bias: (&MetalBuffer, usize),
        norm_w: (&MetalBuffer, usize),
        state: (&MetalBuffer, usize),
        state_scale: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        eps: f32,
        qk_eps: f32,
    ) {
        self.encode_gdn_decode_mega_common(
            enc,
            &self.gdn_decode_mega_f16_state_pso,
            8,
            mixed_qkv,
            z,
            a,
            b,
            conv_state,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            state,
            Some(state_scale),
            out,
            hk,
            hv,
            dk,
            dv,
            conv_kernel,
            eps,
            qk_eps,
        );
    }

    /// Encode `rmsnorm_gated_f32` into an active compute encoder (zero allocation, no commit).
    ///
    /// Computes `(x * inv_rms * w) * silu(z)` using standard `* w` (no `+1.0` offset).
    /// - `x`: `[rows, cols]` (`f32`)
    /// - `z`: `[rows, cols]` (`f32`)
    /// - `w`: `[cols]` (`f32`)
    /// - `out`: `[rows, cols]` (`f32`)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rmsnorm_gated(
        &self,
        enc: &ComputeEncoder,
        x: (&MetalBuffer, usize),
        z: (&MetalBuffer, usize),
        w: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let params = RmsNormGatedParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
        };
        enc.set_pipeline(&self.rmsnorm_gated_pso);
        enc.set_buffer(0, x.0, x.1);
        enc.set_buffer(1, z.0, z.1);
        enc.set_buffer(2, w.0, w.1);
        enc.set_buffer(3, out.0, out.1);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Standalone GPU runner for `causal_conv1d_silu_f32`, updating `conv_state` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        conv_state: &mut [f32],
        weight: &[f32],
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if kernel_size == 0
            || kernel_size > MAX_CONV_KERNEL
            || conv_dim == 0
            || x.len() != seq_len * conv_dim
            || conv_state.len() != (kernel_size - 1) * conv_dim
            || weight.len() != conv_dim * kernel_size
        {
            return Err(MetalError::Shape(format!(
                "causal_conv1d_silu shape mismatch: x={}, state={}, weight={}, seq_len={}, conv_dim={}, kernel_size={}",
                x.len(),
                conv_state.len(),
                weight.len(),
                seq_len,
                conv_dim,
                kernel_size
            )));
        }
        if seq_len == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let x_buf = ctx.buffer_from_slice(x)?;
        let state_buf = ctx.buffer_from_slice(conv_state)?;
        let weight_buf = ctx.buffer_from_slice(weight)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(x))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_causal_conv1d_silu(
            &enc,
            (&x_buf, 0),
            (&state_buf, 0),
            (&weight_buf, 0),
            (&out_buf, 0),
            seq_len,
            conv_dim,
            kernel_size,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        if !conv_state.is_empty() {
            conv_state.copy_from_slice(state_buf.as_slice::<f32>());
        }
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `split_l2_qk_norm_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_l2_qk_norm_f32(
        &self,
        ctx: &MetalContext,
        conv_out: &[f32],
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        eps: f32,
    ) -> Result<(SplitQkvOutput, GpuTiming), MetalError> {
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;
        if hk == 0 || hv == 0 || dk == 0 || dv == 0 || conv_out.len() != seq_len * conv_dim {
            return Err(MetalError::Shape(format!(
                "split_l2_qk_norm shape mismatch: conv_out={}, seq_len={}, hk={}, hv={}, dk={}, dv={}",
                conv_out.len(),
                seq_len,
                hk,
                hv,
                dk,
                dv
            )));
        }
        if seq_len == 0 {
            return Ok((
                SplitQkvOutput {
                    q: Vec::new(),
                    k: Vec::new(),
                    v: Vec::new(),
                },
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let conv_buf = ctx.buffer_from_slice(conv_out)?;
        let q_buf = ctx.alloc_shared(seq_len * key_dim * std::mem::size_of::<f32>())?;
        let k_buf = ctx.alloc_shared(seq_len * key_dim * std::mem::size_of::<f32>())?;
        let v_buf = ctx.alloc_shared(seq_len * val_dim * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_split_l2_qk_norm(
            &enc,
            (&conv_buf, 0),
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            seq_len,
            hk,
            hv,
            dk,
            dv,
            eps,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((
            SplitQkvOutput {
                q: q_buf.as_slice::<f32>().to_vec(),
                k: k_buf.as_slice::<f32>().to_vec(),
                v: v_buf.as_slice::<f32>().to_vec(),
            },
            timing,
        ))
    }

    /// Standalone GPU runner for `gated_delta_recurrence_f32`, updating `state` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrence_f32(
        &self,
        ctx: &MetalContext,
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
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if hk == 0
            || hv == 0
            || dk == 0
            || dk > MAX_GDN_DK
            || dv == 0
            || !hv.is_multiple_of(hk)
            || q.len() != seq_len * hk * dk
            || k.len() != seq_len * hk * dk
            || v.len() != seq_len * hv * dv
            || a.len() != seq_len * hv
            || b.len() != seq_len * hv
            || a_log.len() != hv
            || dt_bias.len() != hv
            || state.len() != hv * dv * dk
        {
            return Err(MetalError::Shape(format!(
                "gated_delta_recurrence shape mismatch: seq_len={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}"
            )));
        }
        if seq_len == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k)?;
        let v_buf = ctx.buffer_from_slice(v)?;
        let a_buf = ctx.buffer_from_slice(a)?;
        let b_buf = ctx.buffer_from_slice(b)?;
        let a_log_buf = ctx.buffer_from_slice(a_log)?;
        let dt_bias_buf = ctx.buffer_from_slice(dt_bias)?;
        let state_buf = ctx.buffer_from_slice(state)?;
        let out_buf = ctx.alloc_shared(seq_len * hv * dv * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gated_delta_recurrence(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&state_buf, 0),
            (&out_buf, 0),
            seq_len,
            hk,
            hv,
            dk,
            dv,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        state.copy_from_slice(state_buf.as_slice::<f32>());
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `rmsnorm_gated_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gated_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        z: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if rows == 0
            || cols == 0
            || x.len() != rows * cols
            || z.len() != rows * cols
            || w.len() != cols
        {
            return Err(MetalError::Shape(format!(
                "rmsnorm_gated shape mismatch: x={}, z={}, w={}, rows={}, cols={}",
                x.len(),
                z.len(),
                w.len(),
                rows,
                cols
            )));
        }

        let x_buf = ctx.buffer_from_slice(x)?;
        let z_buf = ctx.buffer_from_slice(z)?;
        let w_buf = ctx.buffer_from_slice(w)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(x))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_rmsnorm_gated(
            &enc,
            (&x_buf, 0),
            (&z_buf, 0),
            (&w_buf, 0),
            (&out_buf, 0),
            rows,
            cols,
            eps,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `gated_delta_recurrence_f16_state`, updating FP16 `state` in-place
    /// under per-head read-only FP32 log-gauge `state_scale[hv]` (`S_h = alpha_h * S_tilde_h`).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrence_f16_state(
        &self,
        ctx: &MetalContext,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        state: &mut [f16],
        state_scale: &[f32],
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if hk == 0
            || hv == 0
            || dk == 0
            || dk > MAX_GDN_DK
            || dv == 0
            || !hv.is_multiple_of(hk)
            || q.len() != seq_len * hk * dk
            || k.len() != seq_len * hk * dk
            || v.len() != seq_len * hv * dv
            || a.len() != seq_len * hv
            || b.len() != seq_len * hv
            || a_log.len() != hv
            || dt_bias.len() != hv
            || state.len() != hv * dv * dk
            || state_scale.len() != hv
        {
            return Err(MetalError::Shape(format!(
                "gated_delta_recurrence_f16_state shape mismatch: seq_len={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}"
            )));
        }
        if seq_len == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k)?;
        let v_buf = ctx.buffer_from_slice(v)?;
        let a_buf = ctx.buffer_from_slice(a)?;
        let b_buf = ctx.buffer_from_slice(b)?;
        let a_log_buf = ctx.buffer_from_slice(a_log)?;
        let dt_bias_buf = ctx.buffer_from_slice(dt_bias)?;
        let state_buf = ctx.buffer_from_slice(state)?;
        let scale_buf = ctx.buffer_from_slice(state_scale)?;
        let out_buf = ctx.alloc_shared(seq_len * hv * dv * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gated_delta_recurrence_f16_state(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&state_buf, 0),
            (&scale_buf, 0),
            (&out_buf, 0),
            seq_len,
            hk,
            hv,
            dk,
            dv,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        state.copy_from_slice(state_buf.as_slice::<f16>());
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `gdn_decode_mega_f32_state` (`seq_len == 1`),
    /// updating `conv_state` and `state` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mega_f32_state(
        &self,
        ctx: &MetalContext,
        mixed_qkv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        conv_state: &mut [f32],
        conv_w: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        norm_w: &[f32],
        state: &mut [f32],
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        eps: f32,
        qk_eps: f32,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        let conv_dim = 2 * hk * dk + hv * dv;
        if hk == 0
            || hv == 0
            || dk == 0
            || dk > MAX_GDN_DK
            || dv == 0
            || dv > MAX_GDN_MEGA_DV
            || conv_kernel == 0
            || conv_kernel > MAX_CONV_KERNEL
            || !hv.is_multiple_of(hk)
            || mixed_qkv.len() != conv_dim
            || z.len() != hv * dv
            || a.len() != hv
            || b.len() != hv
            || conv_state.len() != (conv_kernel - 1) * conv_dim
            || conv_w.len() != conv_dim * conv_kernel
            || a_log.len() != hv
            || dt_bias.len() != hv
            || norm_w.len() != dv
            || state.len() != hv * dv * dk
        {
            return Err(MetalError::Shape(format!(
                "gdn_decode_mega_f32_state shape mismatch: hk={hk}, hv={hv}, dk={dk}, dv={dv}, K={conv_kernel}"
            )));
        }

        let mixed_buf = ctx.buffer_from_slice(mixed_qkv)?;
        let z_buf = ctx.buffer_from_slice(z)?;
        let a_buf = ctx.buffer_from_slice(a)?;
        let b_buf = ctx.buffer_from_slice(b)?;
        let conv_state_buf = ctx.buffer_from_slice(conv_state)?;
        let conv_w_buf = ctx.buffer_from_slice(conv_w)?;
        let a_log_buf = ctx.buffer_from_slice(a_log)?;
        let dt_bias_buf = ctx.buffer_from_slice(dt_bias)?;
        let norm_w_buf = ctx.buffer_from_slice(norm_w)?;
        let state_buf = ctx.buffer_from_slice(state)?;
        let out_buf = ctx.alloc_shared(hv * dv * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gdn_decode_mega_f32_state(
            &enc,
            (&mixed_buf, 0),
            (&z_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&conv_state_buf, 0),
            (&conv_w_buf, 0),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&norm_w_buf, 0),
            (&state_buf, 0),
            (&out_buf, 0),
            hk,
            hv,
            dk,
            dv,
            conv_kernel,
            eps,
            qk_eps,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        if !conv_state.is_empty() {
            conv_state.copy_from_slice(conv_state_buf.as_slice::<f32>());
        }
        state.copy_from_slice(state_buf.as_slice::<f32>());
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `gdn_decode_mega_f16_state` (`seq_len == 1`),
    /// updating `conv_state` (`f32`), `state` (`f16`), and per-head log-gauge `state_scale` (`f32`) in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mega_f16_state(
        &self,
        ctx: &MetalContext,
        mixed_qkv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        conv_state: &mut [f32],
        conv_w: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        norm_w: &[f32],
        state: &mut [f16],
        state_scale: &mut [f32],
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        eps: f32,
        qk_eps: f32,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        let conv_dim = 2 * hk * dk + hv * dv;
        if hk == 0
            || hv == 0
            || dk == 0
            || dk > MAX_GDN_DK
            || dv == 0
            || dv > MAX_GDN_MEGA_DV
            || conv_kernel == 0
            || conv_kernel > MAX_CONV_KERNEL
            || !hv.is_multiple_of(hk)
            || mixed_qkv.len() != conv_dim
            || z.len() != hv * dv
            || a.len() != hv
            || b.len() != hv
            || conv_state.len() != (conv_kernel - 1) * conv_dim
            || conv_w.len() != conv_dim * conv_kernel
            || a_log.len() != hv
            || dt_bias.len() != hv
            || norm_w.len() != dv
            || state.len() != hv * dv * dk
            || state_scale.len() != hv
        {
            return Err(MetalError::Shape(format!(
                "gdn_decode_mega_f16_state shape mismatch: hk={hk}, hv={hv}, dk={dk}, dv={dv}, K={conv_kernel}"
            )));
        }

        let mixed_buf = ctx.buffer_from_slice(mixed_qkv)?;
        let z_buf = ctx.buffer_from_slice(z)?;
        let a_buf = ctx.buffer_from_slice(a)?;
        let b_buf = ctx.buffer_from_slice(b)?;
        let conv_state_buf = ctx.buffer_from_slice(conv_state)?;
        let conv_w_buf = ctx.buffer_from_slice(conv_w)?;
        let a_log_buf = ctx.buffer_from_slice(a_log)?;
        let dt_bias_buf = ctx.buffer_from_slice(dt_bias)?;
        let norm_w_buf = ctx.buffer_from_slice(norm_w)?;
        let state_buf = ctx.buffer_from_slice(state)?;
        let scale_buf = ctx.buffer_from_slice(state_scale)?;
        let out_buf = ctx.alloc_shared(hv * dv * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gdn_decode_mega_f16_state(
            &enc,
            (&mixed_buf, 0),
            (&z_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&conv_state_buf, 0),
            (&conv_w_buf, 0),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&norm_w_buf, 0),
            (&state_buf, 0),
            (&scale_buf, 0),
            (&out_buf, 0),
            hk,
            hv,
            dk,
            dv,
            conv_kernel,
            eps,
            qk_eps,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        if !conv_state.is_empty() {
            conv_state.copy_from_slice(conv_state_buf.as_slice::<f32>());
        }
        state.copy_from_slice(state_buf.as_slice::<f16>());
        state_scale.copy_from_slice(scale_buf.as_slice::<f32>());
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use merlin_ops::cpu_ref;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                // SplitMix64 deterministic pseudo-random in [-scale, scale].
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "slice lengths differ");
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite value: {x} vs {y}"
                );
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn causal_conv1d_silu_matches_cpu_ref_tiny_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shapes (hk=2, hv=4, dk=16, dv=16 -> conv_dim = 128)
            (1usize, 128usize, 4usize),
            (7, 128, 4),
            // Non-4 kernel sizes and non-power-of-two conv_dim
            (5, 131, 1),
            (5, 131, 3),
            (6, 131, 8),
            // Real Qwen3.5 shapes (hk=16, hv=32, dk=128, dv=128 -> conv_dim = 8192)
            (1, 8192, 4),
            (8, 8192, 4),
        ];

        for (idx, &(seq_len, conv_dim, kernel_size)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 1) * 1009;
            let x = det_vec(seq_len * conv_dim, seed, 1.5);
            let init_state = det_vec((kernel_size - 1) * conv_dim, seed + 1, 1.2);
            let weight = det_vec(conv_dim * kernel_size, seed + 2, 0.6);

            let mut cpu_state = init_state.clone();
            let mut cpu_out = vec![0.0f32; x.len()];
            cpu_ref::causal_conv1d_silu(
                &x,
                &mut cpu_state,
                &weight,
                seq_len,
                conv_dim,
                kernel_size,
                &mut cpu_out,
            )
            .unwrap();

            let mut gpu_state = init_state.clone();
            let (gpu_out, _) = pipes
                .causal_conv1d_silu_f32(
                    &ctx,
                    &x,
                    &mut gpu_state,
                    &weight,
                    seq_len,
                    conv_dim,
                    kernel_size,
                )
                .expect("causal_conv1d_silu_f32 failed");

            let out_err = max_abs_err(&gpu_out, &cpu_out);
            let state_err = max_abs_err(&gpu_state, &cpu_state);
            assert!(
                out_err < 1e-4,
                "causal_conv1d_silu out mismatch (seq={seq_len}, dim={conv_dim}, k={kernel_size}): max_err={out_err}"
            );
            assert!(
                state_err < 1e-6,
                "causal_conv1d_silu state mismatch (seq={seq_len}, dim={conv_dim}, k={kernel_size}): max_err={state_err}"
            );
        }
    }

    #[test]
    fn causal_conv1d_silu_prefill_matches_token_by_token_decode() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let seq_len = 8;
        let conv_dim = 8192;
        let kernel_size = 4;
        let x = det_vec(seq_len * conv_dim, 4242, 1.5);
        let init_state = det_vec((kernel_size - 1) * conv_dim, 4243, 1.0);
        let weight = det_vec(conv_dim * kernel_size, 4244, 0.5);

        let mut prefill_state = init_state.clone();
        let (prefill_out, _) = pipes
            .causal_conv1d_silu_f32(
                &ctx,
                &x,
                &mut prefill_state,
                &weight,
                seq_len,
                conv_dim,
                kernel_size,
            )
            .unwrap();

        let mut step_state = init_state;
        let mut step_out = Vec::with_capacity(x.len());
        for t in 0..seq_len {
            let (tok_out, _) = pipes
                .causal_conv1d_silu_f32(
                    &ctx,
                    &x[t * conv_dim..(t + 1) * conv_dim],
                    &mut step_state,
                    &weight,
                    1,
                    conv_dim,
                    kernel_size,
                )
                .unwrap();
            step_out.extend_from_slice(&tok_out);
        }

        assert!(max_abs_err(&prefill_out, &step_out) < 1e-6);
        assert!(max_abs_err(&prefill_state, &step_state) == 0.0);
    }

    #[test]
    fn split_l2_qk_norm_matches_cpu_ref_tiny_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shapes
            (1usize, 2usize, 4usize, 16usize, 16usize),
            (7, 2, 4, 16, 16),
            // Odd non-SIMD-multiple shapes
            (5, 3, 6, 37, 19),
            // Real Qwen3.5 shapes (conv_dim = 8192)
            (1, 16, 32, 128, 128),
            (8, 16, 32, 128, 128),
        ];
        let eps = 1e-6f32;

        for (idx, &(seq_len, hk, hv, dk, dv)) in cases.iter().enumerate() {
            let conv_dim = 2 * hk * dk + hv * dv;
            let conv_out = det_vec(seq_len * conv_dim, (idx as u64 + 10) * 313, 2.0);

            let mut cpu_q = vec![0.0f32; seq_len * hk * dk];
            let mut cpu_k = vec![0.0f32; seq_len * hk * dk];
            let mut cpu_v = vec![0.0f32; seq_len * hv * dv];
            cpu_ref::split_conv_qkv(
                &conv_out, seq_len, hk, hv, dk, dv, &mut cpu_q, &mut cpu_k, &mut cpu_v,
            )
            .unwrap();
            cpu_ref::l2_qk_norm(&mut cpu_q, &mut cpu_k, seq_len * hk, dk, eps).unwrap();

            let (gpu, _) = pipes
                .split_l2_qk_norm_f32(&ctx, &conv_out, seq_len, hk, hv, dk, dv, eps)
                .expect("split_l2_qk_norm_f32 failed");

            let q_err = max_abs_err(&gpu.q, &cpu_q);
            let k_err = max_abs_err(&gpu.k, &cpu_k);
            let v_err = max_abs_err(&gpu.v, &cpu_v);
            assert!(
                q_err < 1e-5,
                "split_l2_qk_norm q mismatch (seq={seq_len}, hk={hk}, dk={dk}): max_err={q_err}"
            );
            assert!(
                k_err < 1e-5,
                "split_l2_qk_norm k mismatch (seq={seq_len}, hk={hk}, dk={dk}): max_err={k_err}"
            );
            assert_eq!(
                v_err, 0.0,
                "split_l2_qk_norm v copy must be exact (seq={seq_len}, hv={hv}, dv={dv}): max_err={v_err}"
            );
        }
    }

    #[test]
    fn gated_delta_recurrence_matches_cpu_ref_tiny_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shapes
            (1usize, 2usize, 4usize, 16usize, 16usize),
            (7, 2, 4, 16, 16),
            // Non-power-of-two dk/dv and dk=256 upper bound
            (5, 2, 6, 48, 19),
            (3, 1, 2, 256, 8),
            // Real Qwen3.5 shapes
            (1, 16, 32, 128, 128),
            (8, 16, 32, 128, 128),
        ];

        for (idx, &(seq_len, hk, hv, dk, dv)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 20) * 7919;
            let mut q = det_vec(seq_len * hk * dk, seed, 1.0);
            let mut k = det_vec(seq_len * hk * dk, seed + 1, 1.0);
            // Match real GDN input distribution: L2-normalized q (with dk^-0.5) and k.
            cpu_ref::l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6).unwrap();

            let v = det_vec(seq_len * hv * dv, seed + 2, 1.0);
            let a = det_vec(seq_len * hv, seed + 3, 2.0);
            let b = det_vec(seq_len * hv, seed + 4, 2.5);
            let a_log = det_vec(hv, seed + 5, 1.5);
            let dt_bias = det_vec(hv, seed + 6, 1.5);
            let init_state = det_vec(hv * dv * dk, seed + 7, 0.2);

            let mut cpu_state = init_state.clone();
            let mut cpu_out = vec![0.0f32; seq_len * hv * dv];
            cpu_ref::gated_delta_recurrence(
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut cpu_state,
                seq_len,
                hk,
                hv,
                dk,
                dv,
                &mut cpu_out,
            )
            .unwrap();

            let mut gpu_state = init_state;
            let (gpu_out, _) = pipes
                .gated_delta_recurrence_f32(
                    &ctx,
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &a_log,
                    &dt_bias,
                    &mut gpu_state,
                    seq_len,
                    hk,
                    hv,
                    dk,
                    dv,
                )
                .expect("gated_delta_recurrence_f32 failed");

            let out_err = max_abs_err(&gpu_out, &cpu_out);
            let state_err = max_abs_err(&gpu_state, &cpu_state);
            assert!(
                out_err < 1e-4,
                "gated_delta_recurrence out mismatch (seq={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}): max_err={out_err}"
            );
            assert!(
                state_err < 1e-4,
                "gated_delta_recurrence state mismatch (seq={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}): max_err={state_err}"
            );
        }
    }

    #[test]
    fn gated_delta_recurrence_extreme_gate_stability() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let (seq_len, hk, hv, dk, dv) = (4, 2, 4, 128, 16);
        let mut q = det_vec(seq_len * hk * dk, 9001, 1.0);
        let mut k = det_vec(seq_len * hk * dk, 9002, 1.0);
        cpu_ref::l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6).unwrap();
        let v = det_vec(seq_len * hv * dv, 9003, 1.0);
        // Exercise extreme negative and positive softplus / sigmoid arguments.
        let a = vec![
            -50.0, 50.0, -15.0, 0.0, 100.0, -100.0, 12.0, -0.001, -30.0, 30.0, -25.0, 25.0, 0.0,
            -80.0, 80.0, -5.0,
        ];
        let b = vec![
            -60.0, 60.0, 0.0, -10.0, 10.0, -100.0, 100.0, 0.5, -0.5, -20.0, 20.0, -40.0, 40.0,
            -1.0, 1.0, 0.0,
        ];
        let a_log = vec![-2.0, 0.5, 1.0, -4.0];
        let dt_bias = vec![0.0, -10.0, 10.0, -5.0];
        let init_state = det_vec(hv * dv * dk, 9004, 0.25);

        let mut cpu_state = init_state.clone();
        let mut cpu_out = vec![0.0f32; seq_len * hv * dv];
        cpu_ref::gated_delta_recurrence(
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &mut cpu_state,
            seq_len,
            hk,
            hv,
            dk,
            dv,
            &mut cpu_out,
        )
        .unwrap();

        let mut gpu_state = init_state;
        let (gpu_out, _) = pipes
            .gated_delta_recurrence_f32(
                &ctx,
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut gpu_state,
                seq_len,
                hk,
                hv,
                dk,
                dv,
            )
            .unwrap();

        assert!(max_abs_err(&gpu_out, &cpu_out) < 1e-4);
        assert!(max_abs_err(&gpu_state, &cpu_state) < 1e-4);
    }

    #[test]
    fn gated_delta_recurrence_prefill_matches_token_by_token_and_chunked_ref() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let (seq_len, hk, hv, dk, dv) = (8usize, 16usize, 32usize, 128usize, 128usize);
        let mut q = det_vec(seq_len * hk * dk, 11001, 1.0);
        let mut k = det_vec(seq_len * hk * dk, 11002, 1.0);
        cpu_ref::l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6).unwrap();
        let v = det_vec(seq_len * hv * dv, 11003, 1.0);
        let a = det_vec(seq_len * hv, 11004, 1.5);
        let b = det_vec(seq_len * hv, 11005, 2.0);
        let a_log = det_vec(hv, 11006, 1.0);
        let dt_bias = det_vec(hv, 11007, 1.0);
        let init_state = det_vec(hv * dv * dk, 11008, 0.2);

        let mut prefill_state = init_state.clone();
        let (prefill_out, _) = pipes
            .gated_delta_recurrence_f32(
                &ctx,
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut prefill_state,
                seq_len,
                hk,
                hv,
                dk,
                dv,
            )
            .unwrap();

        let mut step_state = init_state.clone();
        let mut step_out = Vec::with_capacity(seq_len * hv * dv);
        for t in 0..seq_len {
            let (tok_out, _) = pipes
                .gated_delta_recurrence_f32(
                    &ctx,
                    &q[t * hk * dk..(t + 1) * hk * dk],
                    &k[t * hk * dk..(t + 1) * hk * dk],
                    &v[t * hv * dv..(t + 1) * hv * dv],
                    &a[t * hv..(t + 1) * hv],
                    &b[t * hv..(t + 1) * hv],
                    &a_log,
                    &dt_bias,
                    &mut step_state,
                    1,
                    hk,
                    hv,
                    dk,
                    dv,
                )
                .unwrap();
            step_out.extend_from_slice(&tok_out);
        }

        assert!(max_abs_err(&prefill_out, &step_out) < 1e-6);
        assert!(max_abs_err(&prefill_state, &step_state) < 1e-6);

        let mut chunked_state = init_state;
        let mut chunked_out = vec![0.0f32; seq_len * hv * dv];
        cpu_ref::gated_delta_chunked(
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &mut chunked_state,
            seq_len,
            hk,
            hv,
            dk,
            dv,
            4,
            &mut chunked_out,
        )
        .unwrap();

        assert!(max_abs_err(&prefill_out, &chunked_out) < 1e-4);
        assert!(max_abs_err(&prefill_state, &chunked_state) < 1e-4);
    }

    #[test]
    fn rmsnorm_gated_matches_cpu_ref_tiny_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shapes (seq=1 & seq=7, hv=4, dv=16)
            (4usize, 16usize),
            (28, 16),
            // Non-SIMD-multiple cols and non-multiple-of-4 rows
            (11, 131),
            // Real Qwen3.5 shapes (seq=1 & seq=8, hv=32, dv=128)
            (32, 128),
            (256, 128),
        ];
        let eps = 1e-6f32;

        for (idx, &(rows, cols)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 50) * 1237;
            let x = det_vec(rows * cols, seed, 2.0);
            let mut z = det_vec(rows * cols, seed + 1, 3.0);
            // Inject extreme negative z to verify overflow-free silu.
            z[0] = -100.0;
            if z.len() > 1 {
                z[1] = 80.0;
            }
            // Deliberately centered near 1.0 (and negative entries) so an accidental +1.0 offset would fail loudly.
            let w = det_vec(cols, seed + 2, 1.5);

            let mut cpu_out = vec![0.0f32; rows * cols];
            cpu_ref::rmsnorm_gated(&x, &z, &w, rows, cols, eps, &mut cpu_out).unwrap();

            let (gpu_out, _) = pipes
                .rmsnorm_gated_f32(&ctx, &x, &z, &w, rows, cols, eps)
                .expect("rmsnorm_gated_f32 failed");

            let err = max_abs_err(&gpu_out, &cpu_out);
            assert!(
                err < 1e-4,
                "rmsnorm_gated mismatch (rows={rows}, cols={cols}): max_err={err}"
            );
        }
    }

    #[test]
    fn single_command_buffer_full_deltanet_pipeline_with_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shape
            (7usize, 2usize, 4usize, 16usize, 16usize, 4usize),
            // Real Qwen3.5 decode & prefill shapes
            (1, 16, 32, 128, 128, 4),
            (8, 16, 32, 128, 128, 4),
        ];
        let eps = 1e-6f32;

        for (idx, &(seq_len, hk, hv, dk, dv, kernel_size)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 70) * 4099;
            let key_dim = hk * dk;
            let val_dim = hv * dv;
            let conv_dim = 2 * key_dim + val_dim;

            let mixed_qkv = det_vec(seq_len * conv_dim, seed, 1.5);
            let init_conv_state = det_vec((kernel_size - 1) * conv_dim, seed + 1, 1.0);
            let conv_weight = det_vec(conv_dim * kernel_size, seed + 2, 0.5);
            let a = det_vec(seq_len * hv, seed + 3, 1.5);
            let b = det_vec(seq_len * hv, seed + 4, 2.0);
            let a_log = det_vec(hv, seed + 5, 1.0);
            let dt_bias = det_vec(hv, seed + 6, 1.0);
            let init_gdn_state = det_vec(hv * dv * dk, seed + 7, 0.2);
            let z = det_vec(seq_len * val_dim, seed + 8, 2.0);
            let norm_w = det_vec(dv, seed + 9, 1.2);

            // CPU f64 reference chain
            let mut cpu_conv_state = init_conv_state.clone();
            let mut cpu_conv_out = vec![0.0f32; seq_len * conv_dim];
            cpu_ref::causal_conv1d_silu(
                &mixed_qkv,
                &mut cpu_conv_state,
                &conv_weight,
                seq_len,
                conv_dim,
                kernel_size,
                &mut cpu_conv_out,
            )
            .unwrap();

            let mut cpu_q = vec![0.0f32; seq_len * key_dim];
            let mut cpu_k = vec![0.0f32; seq_len * key_dim];
            let mut cpu_v = vec![0.0f32; seq_len * val_dim];
            cpu_ref::split_conv_qkv(
                &cpu_conv_out,
                seq_len,
                hk,
                hv,
                dk,
                dv,
                &mut cpu_q,
                &mut cpu_k,
                &mut cpu_v,
            )
            .unwrap();
            cpu_ref::l2_qk_norm(&mut cpu_q, &mut cpu_k, seq_len * hk, dk, eps).unwrap();

            let mut cpu_gdn_state = init_gdn_state.clone();
            let mut cpu_y = vec![0.0f32; seq_len * val_dim];
            cpu_ref::gated_delta_recurrence(
                &cpu_q,
                &cpu_k,
                &cpu_v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut cpu_gdn_state,
                seq_len,
                hk,
                hv,
                dk,
                dv,
                &mut cpu_y,
            )
            .unwrap();

            let mut cpu_out = vec![0.0f32; seq_len * val_dim];
            cpu_ref::rmsnorm_gated(&cpu_y, &z, &norm_w, seq_len * hv, dv, eps, &mut cpu_out)
                .unwrap();

            // Pack scratch intermediates into ONE arena buffer with non-zero byte offsets!
            let f32_bytes = std::mem::size_of::<f32>();
            let align = |n: usize| n.div_ceil(256) * 256;
            let off_conv_out = 256; // deliberately non-zero starting offset
            let off_q = off_conv_out + align(seq_len * conv_dim * f32_bytes);
            let off_k = off_q + align(seq_len * key_dim * f32_bytes);
            let off_v = off_k + align(seq_len * key_dim * f32_bytes);
            let off_y = off_v + align(seq_len * val_dim * f32_bytes);
            let off_out = off_y + align(seq_len * val_dim * f32_bytes);
            let total_arena = off_out + align(seq_len * val_dim * f32_bytes);

            let arena = ctx.alloc_shared(total_arena).unwrap();
            let mixed_buf = ctx.buffer_from_slice(&mixed_qkv).unwrap();
            let conv_state_buf = ctx.buffer_from_slice(&init_conv_state).unwrap();
            let conv_w_buf = ctx.buffer_from_slice(&conv_weight).unwrap();
            let a_buf = ctx.buffer_from_slice(&a).unwrap();
            let b_buf = ctx.buffer_from_slice(&b).unwrap();
            let a_log_buf = ctx.buffer_from_slice(&a_log).unwrap();
            let dt_bias_buf = ctx.buffer_from_slice(&dt_bias).unwrap();
            let gdn_state_buf = ctx.buffer_from_slice(&init_gdn_state).unwrap();
            let z_buf = ctx.buffer_from_slice(&z).unwrap();
            let norm_w_buf = ctx.buffer_from_slice(&norm_w).unwrap();

            // Encode all 4 kernels into ONE CommandBatch + ONE ComputeEncoder!
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_causal_conv1d_silu(
                &enc,
                (&mixed_buf, 0),
                (&conv_state_buf, 0),
                (&conv_w_buf, 0),
                (&arena, off_conv_out),
                seq_len,
                conv_dim,
                kernel_size,
            );
            pipes.encode_split_l2_qk_norm(
                &enc,
                (&arena, off_conv_out),
                (&arena, off_q),
                (&arena, off_k),
                (&arena, off_v),
                seq_len,
                hk,
                hv,
                dk,
                dv,
                eps,
            );
            pipes.encode_gated_delta_recurrence(
                &enc,
                (&arena, off_q),
                (&arena, off_k),
                (&arena, off_v),
                (&a_buf, 0),
                (&b_buf, 0),
                (&a_log_buf, 0),
                (&dt_bias_buf, 0),
                (&gdn_state_buf, 0),
                (&arena, off_y),
                seq_len,
                hk,
                hv,
                dk,
                dv,
            );
            pipes.encode_rmsnorm_gated(
                &enc,
                (&arena, off_y),
                (&z_buf, 0),
                (&norm_w_buf, 0),
                (&arena, off_out),
                seq_len * hv,
                dv,
                eps,
            );
            enc.end();
            let _timing = batch.commit_and_wait().unwrap();

            let arena_f32 = arena.as_slice::<f32>();
            let gpu_out = &arena_f32[off_out / f32_bytes..off_out / f32_bytes + seq_len * val_dim];
            let gpu_conv_state = conv_state_buf.as_slice::<f32>();
            let gpu_gdn_state = gdn_state_buf.as_slice::<f32>();

            let out_err = max_abs_err(gpu_out, &cpu_out);
            let conv_state_err = max_abs_err(gpu_conv_state, &cpu_conv_state);
            let gdn_state_err = max_abs_err(gpu_gdn_state, &cpu_gdn_state);

            assert!(
                out_err < 1e-4,
                "chained pipeline out mismatch (seq={seq_len}, hv={hv}, dv={dv}): max_err={out_err}"
            );
            assert!(
                conv_state_err < 1e-6,
                "chained pipeline conv_state mismatch: max_err={conv_state_err}"
            );
            assert!(
                gdn_state_err < 1e-4,
                "chained pipeline gdn_state mismatch: max_err={gdn_state_err}"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_ref_full_gdn_pipeline(
        mixed_qkv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        conv_state: &mut [f32],
        conv_w: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        norm_w: &[f32],
        gdn_state: &mut [f32],
        seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        kernel_size: usize,
        eps: f32,
        qk_eps: f32,
    ) -> Vec<f32> {
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;

        let mut conv_out = vec![0.0f32; seq_len * conv_dim];
        cpu_ref::causal_conv1d_silu(
            mixed_qkv,
            conv_state,
            conv_w,
            seq_len,
            conv_dim,
            kernel_size,
            &mut conv_out,
        )
        .unwrap();

        let mut q = vec![0.0f32; seq_len * key_dim];
        let mut k = vec![0.0f32; seq_len * key_dim];
        let mut v = vec![0.0f32; seq_len * val_dim];
        cpu_ref::split_conv_qkv(&conv_out, seq_len, hk, hv, dk, dv, &mut q, &mut k, &mut v)
            .unwrap();
        cpu_ref::l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, qk_eps).unwrap();

        let mut y = vec![0.0f32; seq_len * val_dim];
        cpu_ref::gated_delta_recurrence(
            &q, &k, &v, a, b, a_log, dt_bias, gdn_state, seq_len, hk, hv, dk, dv, &mut y,
        )
        .unwrap();

        let mut out = vec![0.0f32; seq_len * val_dim];
        cpu_ref::rmsnorm_gated(&y, z, norm_w, seq_len * hv, dv, eps, &mut out).unwrap();
        out
    }

    fn max_abs_err_scaled_f16_vs_f32(
        a: &[f16],
        scales: &[f32],
        b: &[f32],
        hv: usize,
        dv: usize,
        dk: usize,
    ) -> f32 {
        assert_eq!(a.len(), hv * dv * dk);
        assert_eq!(b.len(), hv * dv * dk);
        assert_eq!(scales.len(), hv);
        let head_elems = dv * dk;
        let mut max_err = 0.0f32;
        for (h, &alpha) in scales.iter().enumerate() {
            assert!(
                (0.5..=1.0).contains(&alpha),
                "head {h} log-gauge alpha={alpha} out of [0.5, 1.0]"
            );
            let base = h * head_elems;
            for i in 0..head_elems {
                let xf = a[base + i].to_f32() * alpha;
                let y = b[base + i];
                assert!(
                    xf.is_finite() && y.is_finite(),
                    "non-finite value: {xf} vs {y}"
                );
                max_err = max_err.max((xf - y).abs());
            }
        }
        max_err
    }

    #[test]
    fn gdn_decode_mega_f32_state_matches_cpu_ref_multistep() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        // (hk, hv, dk, dv, kernel_size, steps)
        let cases = [
            // Tiny shape (hv > hk)
            (2usize, 4usize, 16usize, 16usize, 4usize, 6usize),
            // Equal heads, odd dims, kernel_size == 1 (empty conv_state)
            (2, 2, 37, 37, 1, 4),
            // Odd repeat == 3 (exercises multi-batch slots_per_tg loop) and kernel_size == 3
            (2, 6, 48, 19, 3, 5),
            // Upper-bound dk == 256 and kernel_size == 8
            (1, 2, 256, 64, 8, 4),
            // Real Qwen3.5 shape (hk=16, hv=32, dk=128, dv=128, K=4)
            (16, 32, 128, 128, 4, 6),
        ];
        // Distinct eps and qk_eps to verify parameters are never swapped.
        let eps = 1e-6f32;
        let qk_eps = 1e-5f32;

        for (idx, &(hk, hv, dk, dv, kernel_size, steps)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 100) * 6151;
            let conv_dim = 2 * hk * dk + hv * dv;
            let val_dim = hv * dv;

            let init_conv_state = det_vec((kernel_size - 1) * conv_dim, seed + 1, 1.0);
            let conv_w = det_vec(conv_dim * kernel_size, seed + 2, 0.5);
            let a_log = det_vec(hv, seed + 3, 1.0);
            let dt_bias = det_vec(hv, seed + 4, 1.0);
            let norm_w = det_vec(dv, seed + 5, 1.2);
            let init_gdn_state = det_vec(hv * dv * dk, seed + 6, 0.2);

            let mut cpu_conv_state = init_conv_state.clone();
            let mut cpu_gdn_state = init_gdn_state.clone();
            let mut gpu_conv_state = init_conv_state.clone();
            let mut gpu_gdn_state = init_gdn_state.clone();

            for step in 0..steps {
                let s_seed = seed + 100 + step as u64 * 17;
                let mixed_qkv = det_vec(conv_dim, s_seed, 1.5);
                let mut z = det_vec(val_dim, s_seed + 1, 2.5);
                let mut a = det_vec(hv, s_seed + 2, 2.0);
                let mut b = det_vec(hv, s_seed + 3, 2.5);
                // Inject extreme gate inputs on step 1 to verify numerical stability.
                if step == 1 {
                    z[0] = -80.0;
                    a[0] = -60.0;
                    b[0] = 60.0;
                    if hv > 1 {
                        a[1] = 60.0;
                        b[1] = -60.0;
                    }
                }

                let cpu_out = cpu_ref_full_gdn_pipeline(
                    &mixed_qkv,
                    &z,
                    &a,
                    &b,
                    &mut cpu_conv_state,
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &norm_w,
                    &mut cpu_gdn_state,
                    1,
                    hk,
                    hv,
                    dk,
                    dv,
                    kernel_size,
                    eps,
                    qk_eps,
                );

                let (gpu_out, _) = pipes
                    .gdn_decode_mega_f32_state(
                        &ctx,
                        &mixed_qkv,
                        &z,
                        &a,
                        &b,
                        &mut gpu_conv_state,
                        &conv_w,
                        &a_log,
                        &dt_bias,
                        &norm_w,
                        &mut gpu_gdn_state,
                        hk,
                        hv,
                        dk,
                        dv,
                        kernel_size,
                        eps,
                        qk_eps,
                    )
                    .expect("gdn_decode_mega_f32_state failed");

                let out_err = max_abs_err(&gpu_out, &cpu_out);
                let conv_err = max_abs_err(&gpu_conv_state, &cpu_conv_state);
                let state_err = max_abs_err(&gpu_gdn_state, &cpu_gdn_state);

                assert!(
                    out_err < 1e-4,
                    "mega_f32 out mismatch (hk={hk}, hv={hv}, dk={dk}, dv={dv}, K={kernel_size}, step={step}): max_err={out_err}"
                );
                assert!(
                    conv_err < 1e-6,
                    "mega_f32 conv_state mismatch (hk={hk}, hv={hv}, K={kernel_size}, step={step}): max_err={conv_err}"
                );
                assert!(
                    state_err < 1e-4,
                    "mega_f32 gdn_state mismatch (hk={hk}, hv={hv}, dk={dk}, dv={dv}, step={step}): max_err={state_err}"
                );
            }
        }
    }

    #[test]
    fn gdn_decode_mega_f16_state_matches_cpu_ref_multistep() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let cases = [
            // Tiny shape (hv > hk)
            (2usize, 4usize, 16usize, 16usize, 4usize, 6usize),
            // Odd repeat == 3, general dk/dv, K == 3
            (2, 6, 48, 19, 3, 4),
            // Real Qwen3.5 shape (hk=16, hv=32, dk=128, dv=128, K=4)
            (16, 32, 128, 128, 4, 6),
        ];
        let eps = 1e-6f32;
        let qk_eps = 1e-6f32;

        for (idx, &(hk, hv, dk, dv, kernel_size, steps)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 200) * 7331;
            let conv_dim = 2 * hk * dk + hv * dv;
            let val_dim = hv * dv;

            let init_conv_state = det_vec((kernel_size - 1) * conv_dim, seed + 1, 1.0);
            let conv_w = det_vec(conv_dim * kernel_size, seed + 2, 0.5);
            let a_log = det_vec(hv, seed + 3, 1.0);
            let dt_bias = det_vec(hv, seed + 4, 1.0);
            let norm_w = det_vec(dv, seed + 5, 1.0);
            let init_gdn_state = det_vec(hv * dv * dk, seed + 6, 0.2);

            let mut cpu_conv_state = init_conv_state.clone();
            let mut cpu_gdn_state = init_gdn_state.clone();
            let mut gpu_conv_state = init_conv_state.clone();
            let mut gpu_gdn_state: Vec<f16> =
                init_gdn_state.iter().map(|&v| f16::from_f32(v)).collect();
            let mut gpu_state_scale = vec![1.0f32; hv];

            for step in 0..steps {
                let s_seed = seed + 200 + step as u64 * 23;
                let mixed_qkv = det_vec(conv_dim, s_seed, 1.5);
                let z = det_vec(val_dim, s_seed + 1, 2.0);
                let a = det_vec(hv, s_seed + 2, 1.5);
                let b = det_vec(hv, s_seed + 3, 2.0);

                let cpu_out = cpu_ref_full_gdn_pipeline(
                    &mixed_qkv,
                    &z,
                    &a,
                    &b,
                    &mut cpu_conv_state,
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &norm_w,
                    &mut cpu_gdn_state,
                    1,
                    hk,
                    hv,
                    dk,
                    dv,
                    kernel_size,
                    eps,
                    qk_eps,
                );

                let (gpu_out, _) = pipes
                    .gdn_decode_mega_f16_state(
                        &ctx,
                        &mixed_qkv,
                        &z,
                        &a,
                        &b,
                        &mut gpu_conv_state,
                        &conv_w,
                        &a_log,
                        &dt_bias,
                        &norm_w,
                        &mut gpu_gdn_state,
                        &mut gpu_state_scale,
                        hk,
                        hv,
                        dk,
                        dv,
                        kernel_size,
                        eps,
                        qk_eps,
                    )
                    .expect("gdn_decode_mega_f16_state failed");

                let out_err = max_abs_err(&gpu_out, &cpu_out);
                let conv_err = max_abs_err(&gpu_conv_state, &cpu_conv_state);
                let state_err = max_abs_err_scaled_f16_vs_f32(
                    &gpu_gdn_state,
                    &gpu_state_scale,
                    &cpu_gdn_state,
                    hv,
                    dv,
                    dk,
                );

                assert!(
                    out_err < 3e-3,
                    "mega_f16 out mismatch (hk={hk}, hv={hv}, dk={dk}, dv={dv}, step={step}): max_err={out_err}"
                );
                assert!(
                    conv_err < 1e-6,
                    "mega_f16 conv_state mismatch (hk={hk}, hv={hv}, step={step}): max_err={conv_err}"
                );
                assert!(
                    state_err < 3e-3,
                    "mega_f16 state mismatch (hk={hk}, hv={hv}, dk={dk}, dv={dv}, step={step}): max_err={state_err}"
                );
            }
        }
    }

    #[test]
    fn gated_delta_recurrence_f16_state_matches_cpu_ref_and_prefill_to_mega_decode() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        // 1. Standalone differential check on tiny, odd, and Qwen3.5 shapes.
        let cases = [
            (1usize, 2usize, 4usize, 16usize, 16usize),
            (7, 2, 4, 16, 16),
            (5, 2, 6, 48, 19),
            (1, 16, 32, 128, 128),
            (8, 16, 32, 128, 128),
        ];
        for (idx, &(seq_len, hk, hv, dk, dv)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 300) * 8191;
            let mut q = det_vec(seq_len * hk * dk, seed, 1.0);
            let mut k = det_vec(seq_len * hk * dk, seed + 1, 1.0);
            cpu_ref::l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6).unwrap();
            let v = det_vec(seq_len * hv * dv, seed + 2, 1.0);
            let a = det_vec(seq_len * hv, seed + 3, 1.5);
            let b = det_vec(seq_len * hv, seed + 4, 2.0);
            let a_log = det_vec(hv, seed + 5, 1.0);
            let dt_bias = det_vec(hv, seed + 6, 1.0);
            let init_state = det_vec(hv * dv * dk, seed + 7, 0.2);

            let mut cpu_state = init_state.clone();
            let mut cpu_out = vec![0.0f32; seq_len * hv * dv];
            cpu_ref::gated_delta_recurrence(
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut cpu_state,
                seq_len,
                hk,
                hv,
                dk,
                dv,
                &mut cpu_out,
            )
            .unwrap();

            let mut gpu_state: Vec<f16> = init_state.iter().map(|&x| f16::from_f32(x)).collect();
            let state_scale = vec![1.0f32; hv];
            let (gpu_out, _) = pipes
                .gated_delta_recurrence_f16_state(
                    &ctx,
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &a_log,
                    &dt_bias,
                    &mut gpu_state,
                    &state_scale,
                    seq_len,
                    hk,
                    hv,
                    dk,
                    dv,
                )
                .expect("gated_delta_recurrence_f16_state failed");

            let out_err = max_abs_err(&gpu_out, &cpu_out);
            let state_err =
                max_abs_err_scaled_f16_vs_f32(&gpu_state, &state_scale, &cpu_state, hv, dv, dk);
            assert!(
                out_err < 3e-3,
                "recurrence_f16 out mismatch (seq={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}): max_err={out_err}"
            );
            assert!(
                state_err < 3e-3,
                "recurrence_f16 state mismatch (seq={seq_len}, hk={hk}, hv={hv}, dk={dk}, dv={dv}): max_err={state_err}"
            );
        }

        // 2. Seamless Qwen3.5 prefill -> mega-decode handoff sharing ONE FP16 state buffer!
        let (prefill_len, decode_steps) = (8usize, 4usize);
        let (hk, hv, dk, dv, kernel_size) = (16usize, 32usize, 128usize, 128usize, 4usize);
        let total_len = prefill_len + decode_steps;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let qk_eps = 1e-6f32;

        let mixed_all = det_vec(total_len * conv_dim, 55001, 1.5);
        let z_all = det_vec(total_len * val_dim, 55002, 2.0);
        let a_all = det_vec(total_len * hv, 55003, 1.5);
        let b_all = det_vec(total_len * hv, 55004, 2.0);
        let init_conv_state = det_vec((kernel_size - 1) * conv_dim, 55005, 1.0);
        let conv_w = det_vec(conv_dim * kernel_size, 55006, 0.5);
        let a_log = det_vec(hv, 55007, 1.0);
        let dt_bias = det_vec(hv, 55008, 1.0);
        let norm_w = det_vec(dv, 55009, 1.0);
        let init_gdn_state = det_vec(hv * dv * dk, 55010, 0.2);

        let mut cpu_conv_state = init_conv_state.clone();
        let mut cpu_gdn_state = init_gdn_state.clone();
        let cpu_out_all = cpu_ref_full_gdn_pipeline(
            &mixed_all,
            &z_all,
            &a_all,
            &b_all,
            &mut cpu_conv_state,
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut cpu_gdn_state,
            total_len,
            hk,
            hv,
            dk,
            dv,
            kernel_size,
            eps,
            qk_eps,
        );

        let mixed_buf = ctx.buffer_from_slice(&mixed_all).unwrap();
        let z_buf = ctx.buffer_from_slice(&z_all).unwrap();
        let a_buf = ctx.buffer_from_slice(&a_all).unwrap();
        let b_buf = ctx.buffer_from_slice(&b_all).unwrap();
        let conv_state_buf = ctx.buffer_from_slice(&init_conv_state).unwrap();
        let conv_w_buf = ctx.buffer_from_slice(&conv_w).unwrap();
        let a_log_buf = ctx.buffer_from_slice(&a_log).unwrap();
        let dt_bias_buf = ctx.buffer_from_slice(&dt_bias).unwrap();
        let norm_w_buf = ctx.buffer_from_slice(&norm_w).unwrap();
        let init_f16: Vec<f16> = init_gdn_state.iter().map(|&x| f16::from_f32(x)).collect();
        let gdn_state_f16_buf = ctx.buffer_from_slice(&init_f16).unwrap();
        let gdn_scale_buf = ctx.buffer_from_slice(&vec![1.0f32; hv]).unwrap();

        let f32_b = std::mem::size_of::<f32>();
        let conv_out_buf = ctx.alloc_shared(prefill_len * conv_dim * f32_b).unwrap();
        let q_buf = ctx.alloc_shared(prefill_len * key_dim * f32_b).unwrap();
        let k_buf = ctx.alloc_shared(prefill_len * key_dim * f32_b).unwrap();
        let v_buf = ctx.alloc_shared(prefill_len * val_dim * f32_b).unwrap();
        let y_buf = ctx.alloc_shared(prefill_len * val_dim * f32_b).unwrap();
        let out_all_buf = ctx.alloc_shared(total_len * val_dim * f32_b).unwrap();

        // Encode prefill (8 tokens) + 4 mega-decode steps in ONE CommandBatch!
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_causal_conv1d_silu(
            &enc,
            (&mixed_buf, 0),
            (&conv_state_buf, 0),
            (&conv_w_buf, 0),
            (&conv_out_buf, 0),
            prefill_len,
            conv_dim,
            kernel_size,
        );
        pipes.encode_split_l2_qk_norm(
            &enc,
            (&conv_out_buf, 0),
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            prefill_len,
            hk,
            hv,
            dk,
            dv,
            qk_eps,
        );
        pipes.encode_gated_delta_recurrence_f16_state(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&gdn_state_f16_buf, 0),
            (&gdn_scale_buf, 0),
            (&y_buf, 0),
            prefill_len,
            hk,
            hv,
            dk,
            dv,
        );
        pipes.encode_rmsnorm_gated(
            &enc,
            (&y_buf, 0),
            (&z_buf, 0),
            (&norm_w_buf, 0),
            (&out_all_buf, 0),
            prefill_len * hv,
            dv,
            eps,
        );
        for step in 0..decode_steps {
            let t = prefill_len + step;
            pipes.encode_gdn_decode_mega_f16_state(
                &enc,
                (&mixed_buf, t * conv_dim * f32_b),
                (&z_buf, t * val_dim * f32_b),
                (&a_buf, t * hv * f32_b),
                (&b_buf, t * hv * f32_b),
                (&conv_state_buf, 0),
                (&conv_w_buf, 0),
                (&a_log_buf, 0),
                (&dt_bias_buf, 0),
                (&norm_w_buf, 0),
                (&gdn_state_f16_buf, 0),
                (&gdn_scale_buf, 0),
                (&out_all_buf, t * val_dim * f32_b),
                hk,
                hv,
                dk,
                dv,
                kernel_size,
                eps,
                qk_eps,
            );
        }
        enc.end();
        let _timing = batch.commit_and_wait().unwrap();

        let out_err = max_abs_err(out_all_buf.as_slice::<f32>(), &cpu_out_all);
        let conv_err = max_abs_err(conv_state_buf.as_slice::<f32>(), &cpu_conv_state);
        let state_err = max_abs_err_scaled_f16_vs_f32(
            gdn_state_f16_buf.as_slice::<f16>(),
            gdn_scale_buf.as_slice::<f32>(),
            &cpu_gdn_state,
            hv,
            dv,
            dk,
        );

        assert!(
            out_err < 3e-3,
            "prefill+mega_decode f16 out mismatch: max_err={out_err}"
        );
        assert!(
            conv_err < 1e-6,
            "prefill+mega_decode f16 conv_state mismatch: max_err={conv_err}"
        );
        assert!(
            state_err < 3e-3,
            "prefill+mega_decode f16 state mismatch: max_err={state_err}"
        );
    }

    #[test]
    fn gdn_decode_mega_unaligned_offsets_fallback_matches_cpu_ref() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let (hk, hv, dk, dv, kernel_size) = (2usize, 4usize, 128usize, 128usize, 4usize);
        let conv_dim = 2 * hk * dk + hv * dv;
        let val_dim = hv * dv;
        let eps = 1e-6f32;
        let qk_eps = 1e-5f32;

        let mixed_qkv = det_vec(conv_dim, 61001, 1.5);
        let z = det_vec(val_dim, 61002, 2.0);
        let a = det_vec(hv, 61003, 1.5);
        let b = det_vec(hv, 61004, 2.0);
        let init_conv_state = det_vec((kernel_size - 1) * conv_dim, 61005, 1.0);
        let conv_w = det_vec(conv_dim * kernel_size, 61006, 0.5);
        let a_log = det_vec(hv, 61007, 1.0);
        let dt_bias = det_vec(hv, 61008, 1.0);
        let norm_w = det_vec(dv, 61009, 1.0);
        let init_gdn_state = det_vec(hv * dv * dk, 61010, 0.2);

        let mut cpu_conv_state = init_conv_state.clone();
        let mut cpu_gdn_state = init_gdn_state.clone();
        let cpu_out = cpu_ref_full_gdn_pipeline(
            &mixed_qkv,
            &z,
            &a,
            &b,
            &mut cpu_conv_state,
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut cpu_gdn_state,
            1,
            hk,
            hv,
            dk,
            dv,
            kernel_size,
            eps,
            qk_eps,
        );

        // Deliberately prepend 1 f32 (4B) / 1 f16 (2B) so state and conv_w are NOT 16B/8B aligned,
        // exercising the general fallback path even when dk == 128 and conv_kernel == 4.
        let mut conv_w_padded = vec![0.0f32; 1 + conv_w.len()];
        conv_w_padded[1..].copy_from_slice(&conv_w);
        let mut state_f32_padded = vec![0.0f32; 1 + init_gdn_state.len()];
        state_f32_padded[1..].copy_from_slice(&init_gdn_state);
        let mut state_f16_padded = vec![f16::from_f32(0.0); 1 + init_gdn_state.len()];
        for (dst, &src) in state_f16_padded[1..].iter_mut().zip(init_gdn_state.iter()) {
            *dst = f16::from_f32(src);
        }

        let mixed_buf = ctx.buffer_from_slice(&mixed_qkv).unwrap();
        let z_buf = ctx.buffer_from_slice(&z).unwrap();
        let a_buf = ctx.buffer_from_slice(&a).unwrap();
        let b_buf = ctx.buffer_from_slice(&b).unwrap();
        let conv_state_f32_buf = ctx.buffer_from_slice(&init_conv_state).unwrap();
        let conv_state_f16_buf = ctx.buffer_from_slice(&init_conv_state).unwrap();
        let conv_w_buf = ctx.buffer_from_slice(&conv_w_padded).unwrap();
        let a_log_buf = ctx.buffer_from_slice(&a_log).unwrap();
        let dt_bias_buf = ctx.buffer_from_slice(&dt_bias).unwrap();
        let norm_w_buf = ctx.buffer_from_slice(&norm_w).unwrap();
        let state_f32_buf = ctx.buffer_from_slice(&state_f32_padded).unwrap();
        let state_f16_buf = ctx.buffer_from_slice(&state_f16_padded).unwrap();
        let state_scale_buf = ctx.buffer_from_slice(&vec![1.0f32; hv]).unwrap();
        let out_f32_buf = ctx
            .alloc_shared(val_dim * std::mem::size_of::<f32>())
            .unwrap();
        let out_f16_buf = ctx
            .alloc_shared(val_dim * std::mem::size_of::<f32>())
            .unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_gdn_decode_mega_f32_state(
            &enc,
            (&mixed_buf, 0),
            (&z_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&conv_state_f32_buf, 0),
            (&conv_w_buf, 4),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&norm_w_buf, 0),
            (&state_f32_buf, 4),
            (&out_f32_buf, 0),
            hk,
            hv,
            dk,
            dv,
            kernel_size,
            eps,
            qk_eps,
        );
        pipes.encode_gdn_decode_mega_f16_state(
            &enc,
            (&mixed_buf, 0),
            (&z_buf, 0),
            (&a_buf, 0),
            (&b_buf, 0),
            (&conv_state_f16_buf, 0),
            (&conv_w_buf, 4),
            (&a_log_buf, 0),
            (&dt_bias_buf, 0),
            (&norm_w_buf, 0),
            (&state_f16_buf, 2),
            (&state_scale_buf, 0),
            (&out_f16_buf, 0),
            hk,
            hv,
            dk,
            dv,
            kernel_size,
            eps,
            qk_eps,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        assert!(max_abs_err(out_f32_buf.as_slice::<f32>(), &cpu_out) < 1e-4);
        assert!(max_abs_err(&state_f32_buf.as_slice::<f32>()[1..], &cpu_gdn_state) < 1e-4);
        assert!(max_abs_err(conv_state_f32_buf.as_slice::<f32>(), &cpu_conv_state) < 1e-6);

        assert!(max_abs_err(out_f16_buf.as_slice::<f32>(), &cpu_out) < 3e-3);
        assert!(
            max_abs_err_scaled_f16_vs_f32(
                &state_f16_buf.as_slice::<f16>()[1..],
                state_scale_buf.as_slice::<f32>(),
                &cpu_gdn_state,
                hv,
                dv,
                dk,
            ) < 3e-3
        );
        assert!(max_abs_err(conv_state_f16_buf.as_slice::<f32>(), &cpu_conv_state) < 1e-6);
    }

    /// Reproduces the long-context FP16 decay-freeze / quantizer-stiction bug on slow-tail GDN
    /// heads (`Q = 1/(-ln g) = 4000`, `g ≈ 0.99975`, where naive `half(s * g) == s` freezes
    /// orthogonal needles at ~63% error after 4,096 steps) and proves our per-head FP32 log-gauge
    /// (`S_h = alpha_h * S_tilde_h`, 3.0 KiB across 24 Qwen3.5 layers) tracks CPU `f64` to `< 1e-3`,
    /// including a multi-turn prefill handoff while `alpha_h < 1.0`.
    #[test]
    fn gdn_f16_log_gauge_eliminates_4096_step_decay_freeze_and_supports_multiturn_prefill() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");

        let (hk, hv, dk, dv, kernel_size) = (16usize, 32usize, 128usize, 128usize, 4usize);
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let qk_eps = 1e-6f32;
        const STEPS: usize = 4096;

        // Configure slow-decay heads with Q = 4000 (g = exp(-1/4000) ≈ 0.99975003).
        // With a = 0, dt_bias = 0, softplus(0) = ln(2), so setting
        //   exp(a_log) = (1 / 4000) / ln(2)  =>  g = exp(-1/4000).
        let target_decay = 1.0f64 / 4000.0;
        let a_log_val = (target_decay / std::f64::consts::LN_2).ln() as f32;
        let a_log = vec![a_log_val; hv];
        let dt_bias = vec![0.0f32; hv];
        let norm_w = vec![1.0f32; dv];

        // Identity conv1d tap at k = kernel_size - 1 so conv_out[c] = silu(mixed_qkv[c]).
        let mut conv_w = vec![0.0f32; conv_dim * kernel_size];
        for c in 0..conv_dim {
            conv_w[c * kernel_size + (kernel_size - 1)] = 1.0;
        }
        let init_conv_state = vec![0.0f32; (kernel_size - 1) * conv_dim];

        // Plant an orthogonal needle in column d = 0 of every head's state (S[h, dv, 0] = 1.0).
        let mut init_state_f32 = vec![0.0f32; hv * dv * dk];
        for h in 0..hv {
            for r in 0..dv {
                init_state_f32[(h * dv + r) * dk] = 1.0;
            }
        }
        let init_state_f16: Vec<f16> = init_state_f32.iter().map(|&x| f16::from_f32(x)).collect();

        // Check naive un-gauged FP16 on CPU to prove the bug exists without log-gauge:
        let g_step = (-target_decay).exp() as f32;
        let mut naive_f16 = f16::from_f32(1.0);
        for _ in 0..STEPS {
            naive_f16 = f16::from_f32(naive_f16.to_f32() * g_step);
        }
        let exact_decayed = (-target_decay * (STEPS as f64)).exp();
        let naive_rel_err = ((naive_f16.to_f32() as f64) - exact_decayed).abs() / exact_decayed;
        assert!(
            naive_rel_err > 1.5,
            "expected naive FP16 to freeze at 1.0 (rel err > 150% vs e^-1.024), got {naive_rel_err}"
        );

        // Decode tokens carry keys purely in dim d = 1 (orthogonal to planted needle at d = 0)
        // and beta ≈ 0 (b = -20) so the planted needle decays purely under `g^STEPS`.
        let mut mixed_step = vec![0.0f32; conv_dim];
        for h in 0..hk {
            // Q probes dim 0 (the needle), K writes only to dim 1 (orthogonal to needle).
            mixed_step[h * dk] = 2.0;
            mixed_step[key_dim + h * dk + 1] = 2.0;
        }
        let z_step = vec![1.0f32; val_dim];
        let a_step = vec![0.0f32; hv];
        let b_step = vec![-20.0f32; hv];

        let mixed_buf = ctx.buffer_from_slice(&mixed_step).unwrap();
        let z_buf = ctx.buffer_from_slice(&z_step).unwrap();
        let a_buf = ctx.buffer_from_slice(&a_step).unwrap();
        let b_buf = ctx.buffer_from_slice(&b_step).unwrap();
        let conv_state_buf = ctx.buffer_from_slice(&init_conv_state).unwrap();
        let conv_w_buf = ctx.buffer_from_slice(&conv_w).unwrap();
        let a_log_buf = ctx.buffer_from_slice(&a_log).unwrap();
        let dt_bias_buf = ctx.buffer_from_slice(&dt_bias).unwrap();
        let norm_w_buf = ctx.buffer_from_slice(&norm_w).unwrap();
        let state_buf = ctx.buffer_from_slice(&init_state_f16).unwrap();
        let scale_buf = ctx.buffer_from_slice(&vec![1.0f32; hv]).unwrap();
        let out_buf = ctx
            .alloc_shared(val_dim * std::mem::size_of::<f32>())
            .unwrap();

        // Execute all 4,096 decode steps in batched GPU command buffers (256 steps/batch = 16 batches).
        for _ in 0..(STEPS / 256) {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..256 {
                pipes.encode_gdn_decode_mega_f16_state(
                    &enc,
                    (&mixed_buf, 0),
                    (&z_buf, 0),
                    (&a_buf, 0),
                    (&b_buf, 0),
                    (&conv_state_buf, 0),
                    (&conv_w_buf, 0),
                    (&a_log_buf, 0),
                    (&dt_bias_buf, 0),
                    (&norm_w_buf, 0),
                    (&state_buf, 0),
                    (&scale_buf, 0),
                    (&out_buf, 0),
                    hk,
                    hv,
                    dk,
                    dv,
                    kernel_size,
                    eps,
                    qk_eps,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap();
        }

        // Verify reconstructed needle `alpha_h * state_f16[h, r, 0]` matches `exp(-4096/4000)`!
        let scales = scale_buf.as_slice::<f32>();
        let states = state_buf.as_slice::<f16>();
        let mut worst_rel_err = 0.0f64;
        for (h, &alpha) in scales.iter().enumerate() {
            assert!(
                (0.5..=1.0).contains(&alpha),
                "head {h} scale {alpha} out of [0.5, 1.0]"
            );
            let recovered = (states[h * dv * dk].to_f32() as f64) * (alpha as f64);
            let rel = (recovered - exact_decayed).abs() / exact_decayed;
            worst_rel_err = worst_rel_err.max(rel);
        }
        // Notice `4096 / 4000 = 1.024 > ln(2) = 0.693`, so every head ALSO crossed the
        // exact power-of-2 renormalization threshold `alpha < 0.5 -> s_mul = 0.5, alpha *= 2`!
        assert!(
            worst_rel_err < 1e-3,
            "Log-Gauge FP16 needle error after {STEPS} steps = {worst_rel_err:.6} (naive FP16 was {naive_rel_err:.4})"
        );

        // Multi-turn prefill handoff test while `alpha_h < 1.0` (~0.718 after 4096 steps!):
        let seq_len = 8usize;
        let mut q_mt = det_vec(seq_len * key_dim, 91001, 1.0);
        let mut k_mt = det_vec(seq_len * key_dim, 91002, 1.0);
        cpu_ref::l2_qk_norm(&mut q_mt, &mut k_mt, seq_len * hk, dk, qk_eps).unwrap();
        let v_mt = det_vec(seq_len * val_dim, 91003, 1.0);
        let a_mt = det_vec(seq_len * hv, 91004, 1.0);
        let b_mt = det_vec(seq_len * hv, 91005, 1.5);

        // Build exact CPU reference state starting from the current GPU state `alpha_h * S_tilde_h`.
        let mut cpu_state_mt = vec![0.0f32; hv * dv * dk];
        for (h, &alpha) in scales.iter().enumerate() {
            let base = h * dv * dk;
            for i in 0..(dv * dk) {
                cpu_state_mt[base + i] = states[base + i].to_f32() * alpha;
            }
        }
        let mut cpu_out_mt = vec![0.0f32; seq_len * val_dim];
        cpu_ref::gated_delta_recurrence(
            &q_mt,
            &k_mt,
            &v_mt,
            &a_mt,
            &b_mt,
            &a_log,
            &dt_bias,
            &mut cpu_state_mt,
            seq_len,
            hk,
            hv,
            dk,
            dv,
            &mut cpu_out_mt,
        )
        .unwrap();

        let mut gpu_state_mt = states.to_vec();
        let (gpu_out_mt, _) = pipes
            .gated_delta_recurrence_f16_state(
                &ctx,
                &q_mt,
                &k_mt,
                &v_mt,
                &a_mt,
                &b_mt,
                &a_log,
                &dt_bias,
                &mut gpu_state_mt,
                scales,
                seq_len,
                hk,
                hv,
                dk,
                dv,
            )
            .expect("multi-turn prefill with alpha < 1 failed");

        let mt_out_err = max_abs_err(&gpu_out_mt, &cpu_out_mt);
        let mt_state_err =
            max_abs_err_scaled_f16_vs_f32(&gpu_state_mt, scales, &cpu_state_mt, hv, dv, dk);
        assert!(
            mt_out_err < 3e-3,
            "multi-turn prefill out mismatch at alpha={:.4}: max_err={mt_out_err}",
            scales[0]
        );
        assert!(
            mt_state_err < 3e-3,
            "multi-turn prefill state mismatch at alpha={:.4}: max_err={mt_state_err}",
            scales[0]
        );
    }

    #[test]
    #[ignore = "GPU microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_gdn_24_layers_slc_vs_dram() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = DeltanetPipelines::new(&ctx).expect("build deltanet pipelines");
        let dev = ctx.device_info();

        const LAYERS: usize = 24;
        const HK: usize = 16;
        const HV: usize = 32;
        const DK: usize = 128;
        const DV: usize = 128;
        const CONV_K: usize = 4;
        const KEY_DIM: usize = HK * DK;
        const VAL_DIM: usize = HV * DV;
        const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM; // 8192
        const STATE_ELEMS: usize = HV * DV * DK; // 524,288
        const CONV_STATE_ELEMS: usize = (CONV_K - 1) * CONV_DIM;
        const CONV_W_ELEMS: usize = CONV_DIM * CONV_K;
        const EPS: f32 = 1e-6;
        const WARMUP: usize = 20;
        const ITERS: usize = 50;

        let f32_b = std::mem::size_of::<f32>();
        let f16_b = std::mem::size_of::<f16>();

        // High-entropy realistic initial tensors (defeats Apple Silicon hardware DRAM compression).
        let mixed_data = det_vec(LAYERS * CONV_DIM, 70001, 1.0);
        let z_data = det_vec(LAYERS * VAL_DIM, 70002, 1.5);
        // Slow-decay realistic gates (g ~ 0.85..0.99) so states stay full-rank & high-entropy.
        let a_data: Vec<f32> = det_vec(LAYERS * HV, 70003, 1.0)
            .into_iter()
            .map(|v| v - 2.5)
            .collect();
        let b_data = det_vec(LAYERS * HV, 70004, 1.5);
        let conv_state_data = det_vec(LAYERS * CONV_STATE_ELEMS, 70005, 1.0);
        let conv_w_data = det_vec(LAYERS * CONV_W_ELEMS, 70006, 0.5);
        let a_log_data: Vec<f32> = det_vec(LAYERS * HV, 70007, 0.8)
            .into_iter()
            .map(|v| v - 0.8)
            .collect();
        let dt_bias_data: Vec<f32> = det_vec(LAYERS * HV, 70008, 0.5)
            .into_iter()
            .map(|v| v - 1.0)
            .collect();
        let norm_w_data = det_vec(LAYERS * DV, 70009, 1.0);
        let state_f32_data = det_vec(LAYERS * STATE_ELEMS, 70010, 0.5);
        let state_f16_data: Vec<f16> = state_f32_data.iter().map(|&v| f16::from_f32(v)).collect();

        let mixed_buf = ctx.upload_private(&mixed_data).unwrap();
        let z_buf = ctx.upload_private(&z_data).unwrap();
        let a_buf = ctx.upload_private(&a_data).unwrap();
        let b_buf = ctx.upload_private(&b_data).unwrap();
        let conv_w_buf = ctx.upload_private(&conv_w_data).unwrap();
        let a_log_buf = ctx.upload_private(&a_log_data).unwrap();
        let dt_bias_buf = ctx.upload_private(&dt_bias_data).unwrap();
        let norm_w_buf = ctx.upload_private(&norm_w_data).unwrap();
        let out_buf = ctx.alloc_private(LAYERS * VAL_DIM * f32_b).unwrap();

        // Scratch intermediates for 4-kernel baseline (reused across layers).
        let scratch_conv = ctx.alloc_private(CONV_DIM * f32_b).unwrap();
        let scratch_q = ctx.alloc_private(KEY_DIM * f32_b).unwrap();
        let scratch_k = ctx.alloc_private(KEY_DIM * f32_b).unwrap();
        let scratch_v = ctx.alloc_private(VAL_DIM * f32_b).unwrap();
        let scratch_y = ctx.alloc_private(VAL_DIM * f32_b).unwrap();

        let conv_state_stride = CONV_STATE_ELEMS * f32_b;
        let conv_w_stride = CONV_W_ELEMS * f32_b;
        let mixed_stride = CONV_DIM * f32_b;
        let val_stride = VAL_DIM * f32_b;
        let hv_stride = HV * f32_b;
        let dv_stride = DV * f32_b;
        let state_f32_stride = STATE_ELEMS * f32_b;
        let state_f16_stride = STATE_ELEMS * f16_b;

        // Measure GDN-only working-set footprint before allocating the 512 MiB copy probe buffers.
        let gdn_footprint_mb =
            crate::current_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        // Probe DRAM copy BW and lock Apple Silicon GPU DVFS to peak frequency before timing.
        let copy_bw = ctx
            .bench_copy_bandwidth(256 * 1024 * 1024, 10)
            .expect("copy bandwidth probe failed");

        let median_f64 = |xs: &[f64]| -> f64 {
            let mut v = xs.to_vec();
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        // Measure one mode at a time with fresh state buffers so FP32/FP16 arenas don't contend in SLC.
        let time_mode = |run: &dyn Fn() -> GpuTiming| -> (f64, f64, f64) {
            for _ in 0..WARMUP {
                let _ = run();
            }
            let mut gpu_samples = Vec::with_capacity(ITERS);
            let mut wall_samples = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let t = run();
                let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                gpu_samples.push(gpu);
                wall_samples.push(t.wall_ms);
            }
            let mut sorted_gpu = gpu_samples.clone();
            sorted_gpu.sort_by(|a, b| a.total_cmp(b));
            let p10 = sorted_gpu[sorted_gpu.len() / 10];
            (median_f64(&gpu_samples), p10, median_f64(&wall_samples))
        };

        // (a) 4-kernel FP32 state baseline (96 dispatches, 50.3 MB state)
        let (base_f32_ms, base_f32_p10, base_f32_wall) = {
            let conv_state_buf = ctx.upload_private(&conv_state_data).unwrap();
            let state_f32_buf = ctx.upload_private(&state_f32_data).unwrap();
            time_mode(&|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for l in 0..LAYERS {
                    pipes.encode_causal_conv1d_silu(
                        &enc,
                        (&mixed_buf, l * mixed_stride),
                        (&conv_state_buf, l * conv_state_stride),
                        (&conv_w_buf, l * conv_w_stride),
                        (&scratch_conv, 0),
                        1,
                        CONV_DIM,
                        CONV_K,
                    );
                    pipes.encode_split_l2_qk_norm(
                        &enc,
                        (&scratch_conv, 0),
                        (&scratch_q, 0),
                        (&scratch_k, 0),
                        (&scratch_v, 0),
                        1,
                        HK,
                        HV,
                        DK,
                        DV,
                        EPS,
                    );
                    pipes.encode_gated_delta_recurrence(
                        &enc,
                        (&scratch_q, 0),
                        (&scratch_k, 0),
                        (&scratch_v, 0),
                        (&a_buf, l * hv_stride),
                        (&b_buf, l * hv_stride),
                        (&a_log_buf, l * hv_stride),
                        (&dt_bias_buf, l * hv_stride),
                        (&state_f32_buf, l * state_f32_stride),
                        (&scratch_y, 0),
                        1,
                        HK,
                        HV,
                        DK,
                        DV,
                    );
                    pipes.encode_rmsnorm_gated(
                        &enc,
                        (&scratch_y, 0),
                        (&z_buf, l * val_stride),
                        (&norm_w_buf, l * dv_stride),
                        (&out_buf, l * val_stride),
                        HV,
                        DV,
                        EPS,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            })
        };

        // (b) 1-kernel Mega-GDN FP32 state (24 dispatches, 50.3 MB state — spills 48 MB SLC!)
        let (mega_f32_ms, mega_f32_p10, mega_f32_wall) = {
            let conv_state_buf = ctx.upload_private(&conv_state_data).unwrap();
            let state_f32_buf = ctx.upload_private(&state_f32_data).unwrap();
            time_mode(&|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for l in 0..LAYERS {
                    pipes.encode_gdn_decode_mega_f32_state(
                        &enc,
                        (&mixed_buf, l * mixed_stride),
                        (&z_buf, l * val_stride),
                        (&a_buf, l * hv_stride),
                        (&b_buf, l * hv_stride),
                        (&conv_state_buf, l * conv_state_stride),
                        (&conv_w_buf, l * conv_w_stride),
                        (&a_log_buf, l * hv_stride),
                        (&dt_bias_buf, l * hv_stride),
                        (&norm_w_buf, l * dv_stride),
                        (&state_f32_buf, l * state_f32_stride),
                        (&out_buf, l * val_stride),
                        HK,
                        HV,
                        DK,
                        DV,
                        CONV_K,
                        EPS,
                        EPS,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            })
        };

        // (c) 1-kernel Mega-GDN FP16 state (24 dispatches, 25.2 MB state + 3 KiB log-gauge — fits 48 MB SLC!)
        let (mega_f16_ms, mega_f16_p10, mega_f16_wall) = {
            let conv_state_buf = ctx.upload_private(&conv_state_data).unwrap();
            let state_f16_buf = ctx.upload_private(&state_f16_data).unwrap();
            let scale_buf = ctx.upload_private(&vec![1.0f32; LAYERS * HV]).unwrap();
            time_mode(&|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for l in 0..LAYERS {
                    pipes.encode_gdn_decode_mega_f16_state(
                        &enc,
                        (&mixed_buf, l * mixed_stride),
                        (&z_buf, l * val_stride),
                        (&a_buf, l * hv_stride),
                        (&b_buf, l * hv_stride),
                        (&conv_state_buf, l * conv_state_stride),
                        (&conv_w_buf, l * conv_w_stride),
                        (&a_log_buf, l * hv_stride),
                        (&dt_bias_buf, l * hv_stride),
                        (&norm_w_buf, l * dv_stride),
                        (&state_f16_buf, l * state_f16_stride),
                        (&scale_buf, l * hv_stride),
                        (&out_buf, l * val_stride),
                        HK,
                        HV,
                        DK,
                        DV,
                        CONV_K,
                        EPS,
                        EPS,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            })
        };

        // (d) 4-kernel FP16 state (96 dispatches, 25.2 MB state — isolates SLC vs fusion win)
        let (base_f16_ms, base_f16_p10, base_f16_wall) = {
            let conv_state_buf = ctx.upload_private(&conv_state_data).unwrap();
            let state_f16_buf = ctx.upload_private(&state_f16_data).unwrap();
            let scale_buf = ctx.upload_private(&vec![1.0f32; LAYERS * HV]).unwrap();
            time_mode(&|| {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for l in 0..LAYERS {
                    pipes.encode_causal_conv1d_silu(
                        &enc,
                        (&mixed_buf, l * mixed_stride),
                        (&conv_state_buf, l * conv_state_stride),
                        (&conv_w_buf, l * conv_w_stride),
                        (&scratch_conv, 0),
                        1,
                        CONV_DIM,
                        CONV_K,
                    );
                    pipes.encode_split_l2_qk_norm(
                        &enc,
                        (&scratch_conv, 0),
                        (&scratch_q, 0),
                        (&scratch_k, 0),
                        (&scratch_v, 0),
                        1,
                        HK,
                        HV,
                        DK,
                        DV,
                        EPS,
                    );
                    pipes.encode_gated_delta_recurrence_f16_state(
                        &enc,
                        (&scratch_q, 0),
                        (&scratch_k, 0),
                        (&scratch_v, 0),
                        (&a_buf, l * hv_stride),
                        (&b_buf, l * hv_stride),
                        (&a_log_buf, l * hv_stride),
                        (&dt_bias_buf, l * hv_stride),
                        (&state_f16_buf, l * state_f16_stride),
                        (&scale_buf, l * hv_stride),
                        (&scratch_y, 0),
                        1,
                        HK,
                        HV,
                        DK,
                        DV,
                    );
                    pipes.encode_rmsnorm_gated(
                        &enc,
                        (&scratch_y, 0),
                        (&z_buf, l * val_stride),
                        (&norm_w_buf, l * dv_stride),
                        (&out_buf, l * val_stride),
                        HV,
                        DV,
                        EPS,
                    );
                }
                enc.end();
                batch.commit_and_wait().unwrap()
            })
        };

        let peak_mb = crate::peak_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);

        // Total R+W traffic per 24-layer decode step (state R+W + conv_state R+W + inputs/weights/out).
        let common_io_bytes = LAYERS
            * (2 * conv_state_stride
                + conv_w_stride
                + mixed_stride
                + val_stride * 2 // z + out
                + hv_stride * 4 // a, b, a_log, dt_bias
                + dv_stride);
        let f32_state_bytes = LAYERS * state_f32_stride;
        let f16_state_bytes = LAYERS * state_f16_stride;
        let f32_rw_bytes = 2 * f32_state_bytes + common_io_bytes;
        let f16_rw_bytes = 2 * f16_state_bytes + common_io_bytes;

        let gbs = |bytes: usize, ms: f64| (bytes as f64) / (ms * 1e6);

        println!("\n=== 24-Layer Qwen3.5 GDN Decode Microbenchmark (SLC vs DRAM) ===");
        println!(
            "Device: {} | Copy BW (256 MiB): {:.1} GB/s | GDN phys_footprint: {:.1} MiB (peak w/ copy probe: {:.1} MiB)",
            dev.name, copy_bw.median_gb_s, gdn_footprint_mb, peak_mb
        );
        println!(
            "Pipeline max_tg: mega_f32={} | mega_f16={} | rec_f32={} | rec_f16={}",
            pipes
                .gdn_decode_mega_f32_state_pso
                .max_threads_per_threadgroup(),
            pipes
                .gdn_decode_mega_f16_state_pso
                .max_threads_per_threadgroup(),
            pipes
                .gated_delta_recurrence_pso
                .max_threads_per_threadgroup(),
            pipes
                .gated_delta_recurrence_f16_state_pso
                .max_threads_per_threadgroup(),
        );
        println!(
            "State footprint: FP32 = {:.2} MB (spills 48 MB SLC) | FP16 = {:.2} MB (fits 48 MB SLC)",
            f32_state_bytes as f64 / 1e6,
            f16_state_bytes as f64 / 1e6,
        );
        println!(
            "  (a) 4-kernel FP32 baseline (96 disp): median={:.4} ms (p10={:.4} ms, wall={:.4} ms) | {:.1} GB/s ({:.0}% copy BW)",
            base_f32_ms,
            base_f32_p10,
            base_f32_wall,
            gbs(f32_rw_bytes, base_f32_ms),
            100.0 * gbs(f32_rw_bytes, base_f32_ms) / copy_bw.median_gb_s
        );
        println!(
            "  (b) 1-kernel Mega FP32     (24 disp): median={:.4} ms (p10={:.4} ms, wall={:.4} ms) | {:.1} GB/s ({:.0}% copy BW) | {:.2}x vs (a)",
            mega_f32_ms,
            mega_f32_p10,
            mega_f32_wall,
            gbs(f32_rw_bytes, mega_f32_ms),
            100.0 * gbs(f32_rw_bytes, mega_f32_ms) / copy_bw.median_gb_s,
            base_f32_ms / mega_f32_ms
        );
        println!(
            "  (c) 1-kernel Mega FP16     (24 disp): median={:.4} ms (p10={:.4} ms, wall={:.4} ms) | {:.1} GB/s ({:.0}% copy BW) | {:.2}x vs (a) | {:.2}x vs (b)",
            mega_f16_ms,
            mega_f16_p10,
            mega_f16_wall,
            gbs(f16_rw_bytes, mega_f16_ms),
            100.0 * gbs(f16_rw_bytes, mega_f16_ms) / copy_bw.median_gb_s,
            base_f32_ms / mega_f16_ms,
            mega_f32_ms / mega_f16_ms
        );
        println!(
            "  (d) 4-kernel FP16 diag     (96 disp): median={:.4} ms (p10={:.4} ms, wall={:.4} ms) | {:.1} GB/s ({:.0}% copy BW) | {:.2}x vs (a)",
            base_f16_ms,
            base_f16_p10,
            base_f16_wall,
            gbs(f16_rw_bytes, base_f16_ms),
            100.0 * gbs(f16_rw_bytes, base_f16_ms) / copy_bw.median_gb_s,
            base_f32_ms / base_f16_ms
        );
    }
}
