//! Full-attention Metal kernels (deinterleave q/gate, partial RoPE, KV append, GQA SDPA, sigmoid gate).

use half::bf16;

use crate::{ComputeEncoder, ComputePipeline, GpuTiming, MetalBuffer, MetalContext, MetalError};

/// Maximum `head_dim` supported by the register-tiled FlashDecoding SDPA and fused
/// QK-norm/RoPE kernels.
pub const MAX_SDPA_HEAD_DIM: usize = 256;

/// Maximum `rotary_dim / 2` supported by the inline `RopeFreqTable` (supports `rotary_dim <= 256`).
pub const MAX_ROPE_HALF_DIM: usize = 128;

/// Maximum KV-sequence partitions supported by 2-pass FlashDecoding (`gqa_sdpa_split_p2`).
pub const MAX_SDPA_SPLITS: usize = 32;

/// Minimum effective KV length at which `encode_gqa_sdpa_bf16_kv_auto` selects 2-pass
/// FlashDecoding on single-token decode (`q_len == 1`).
pub const SDPA_SPLIT_MIN_KV_LEN: usize = 512;

/// Minimum effective KV length at which 2-pass FlashDecoding switches to the GQA-4 grouped
/// Pass-1 kernel (`gqa_sdpa_bf16_kv_split_p1_gqa4_d256`): below ~32 MiB KV cache stays SLC-
/// resident on M4 Max (per-Q-head Pass 1 wins on occupancy/latency); at >= 8192 tokens
/// (>= 33.6 MB BF16 KV), grouping 4 Q heads per KV head eliminates redundant DRAM reads.
const SDPA_GQA4_MIN_KV_LEN: usize = 8192;

/// Threads per threadgroup for `gqa_sdpa_bf16_kv_split_p1` (`SDPA_SPLIT_NUM_SIMD * 32`).
const SDPA_SPLIT_THREADS: usize = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DeinterleaveQGateParams {
    pub total_heads: u32,
    pub head_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PartialRopeParams {
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub start_pos: u32,
    pub rope_theta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KvCacheAppendParams {
    pub new_len: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_seq: u32,
    pub cache_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GqaSdpaParams {
    pub q_len: u32,
    pub kv_len: u32,
    pub kv_stride: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub causal_offset: u32,
}

/// Precomputed RoPE base angles (range-reduced in `f64` to `[-pi, pi]` for exact 262K+
/// context precision) and `inv_freq` (`f64 -> f32`), passed inline via `set_bytes` (1024 B).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeFreqTable {
    pub base_angle: [f32; MAX_ROPE_HALF_DIM],
    pub inv_freq: [f32; MAX_ROPE_HALF_DIM],
}

impl RopeFreqTable {
    /// Compute `base_angle[i] = ((start_pos * inv_freq[i]) mod 2*pi) in [-pi, pi]`
    /// and `inv_freq[i] = 1 / rope_theta^(2i / rotary_dim)` in `f64`, then round to `f32`.
    pub fn compute(rotary_dim: usize, start_pos: usize, rope_theta: f32) -> Self {
        let half = rotary_dim / 2;
        assert!(
            rotary_dim.is_multiple_of(2) && half <= MAX_ROPE_HALF_DIM,
            "rotary_dim ({rotary_dim}) must be even and <= {}",
            MAX_ROPE_HALF_DIM * 2
        );
        let mut table = Self {
            base_angle: [0.0; MAX_ROPE_HALF_DIM],
            inv_freq: [0.0; MAX_ROPE_HALF_DIM],
        };
        let theta = rope_theta as f64;
        let pos = start_pos as f64;
        let tau = std::f64::consts::TAU;
        let pi = std::f64::consts::PI;
        for i in 0..half {
            let inv = if i == 0 {
                1.0f64
            } else {
                1.0f64 / theta.powf((2 * i) as f64 / rotary_dim as f64)
            };
            let rem = (pos * inv).rem_euclid(tau);
            let reduced = if rem > pi { rem - tau } else { rem };
            table.base_angle[i] = reduced as f32;
            table.inv_freq[i] = inv as f32;
        }
        table
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DeinterleaveQNormRopeParams {
    pub seq_len: u32,
    pub num_q_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub eps: f32,
    pub add_one: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KNormRopeKvAppendParams {
    pub seq_len: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub max_seq: u32,
    pub cache_offset: u32,
    pub eps: f32,
    pub add_one: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GqaSdpaSplitParams {
    pub kv_len: u32,
    pub kv_stride: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub causal_offset: u32,
    pub num_splits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GqaSdpaSplitReduceParams {
    pub num_q_heads: u32,
    pub head_dim: u32,
    pub num_splits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SigmoidMulParams {
    pub count: u32,
    pub aligned_vec4: u32,
}

/// Pre-allocated GPU scratch arena for 2-pass FlashDecoding (`gqa_sdpa_bf16_kv_split_p1/p2`).
///
/// Allocated once up front (`StorageModePrivate`, ~516 KiB for Qwen3.5 `H_q=16, D=256, 32 splits`)
/// so long-context decode performs zero buffer allocations per token.
pub struct SdpaSplitScratch {
    buf: MetalBuffer,
    partial_m_offset: usize,
    partial_l_offset: usize,
    max_q_heads: usize,
    max_head_dim: usize,
    max_splits: usize,
}

impl SdpaSplitScratch {
    /// Allocate scratch space supporting up to `MAX_SDPA_SPLITS` (32) KV partitions.
    pub fn new(
        ctx: &MetalContext,
        max_q_heads: usize,
        max_head_dim: usize,
    ) -> Result<Self, MetalError> {
        Self::with_max_splits(ctx, max_q_heads, max_head_dim, MAX_SDPA_SPLITS)
    }

    /// Allocate scratch space with an explicit maximum split count (`1..=MAX_SDPA_SPLITS`).
    pub fn with_max_splits(
        ctx: &MetalContext,
        max_q_heads: usize,
        max_head_dim: usize,
        max_splits: usize,
    ) -> Result<Self, MetalError> {
        if max_q_heads == 0
            || max_head_dim == 0
            || max_head_dim > MAX_SDPA_HEAD_DIM
            || max_splits == 0
            || max_splits > MAX_SDPA_SPLITS
        {
            return Err(MetalError::Shape(format!(
                "invalid SdpaSplitScratch dims: max_q_heads={max_q_heads}, max_head_dim={max_head_dim}, max_splits={max_splits}"
            )));
        }
        let align256 = |n: usize| (n + 255) & !255;
        let f32_bytes = std::mem::size_of::<f32>();
        let partial_o_bytes = align256(max_q_heads * max_splits * max_head_dim * f32_bytes);
        let partial_ml_bytes = align256(max_q_heads * max_splits * f32_bytes);
        let partial_m_offset = partial_o_bytes;
        let partial_l_offset = partial_m_offset + partial_ml_bytes;
        let total_bytes = partial_l_offset + partial_ml_bytes;
        let buf = ctx.alloc_private(total_bytes)?;
        Ok(Self {
            buf,
            partial_m_offset,
            partial_l_offset,
            max_q_heads,
            max_head_dim,
            max_splits,
        })
    }

    pub fn max_q_heads(&self) -> usize {
        self.max_q_heads
    }

    pub fn max_head_dim(&self) -> usize {
        self.max_head_dim
    }

    pub fn max_splits(&self) -> usize {
        self.max_splits
    }

    pub fn len_bytes(&self) -> usize {
        self.buf.len_bytes()
    }
}

/// Select the number of KV partitions for 2-pass FlashDecoding on single-token decode.
///
/// Targets saturating all 40 M4 Max GPU cores (`num_q_heads * num_splits >= 64..512`) while
/// keeping at least ~128 KV tokens per split so Pass 2 reduction overhead stays tiny.
pub fn choose_sdpa_splits(effective_kv_len: usize, num_q_heads: usize, max_splits: usize) -> usize {
    let cap = max_splits.min(MAX_SDPA_SPLITS);
    if effective_kv_len < SDPA_SPLIT_MIN_KV_LEN || cap < 2 || num_q_heads == 0 {
        return 1;
    }
    let by_work = (effective_kv_len / 128).clamp(2, cap);
    let target_splits = 64usize.div_ceil(num_q_heads).max(2);
    let max_by_min_chunk = (effective_kv_len / 64).max(2);
    by_work.max(target_splits.min(max_by_min_chunk)).min(cap)
}

/// Compiled Metal compute pipelines for full-attention layers.
pub struct AttentionPipelines {
    deinterleave_q_gate_f32: ComputePipeline,
    partial_rope_f32: ComputePipeline,
    kv_cache_append_f32: ComputePipeline,
    kv_cache_append_bf16: ComputePipeline,
    deinterleave_qnorm_rope_f32: ComputePipeline,
    knorm_rope_kv_append_f32: ComputePipeline,
    knorm_rope_kv_append_bf16: ComputePipeline,
    gqa_sdpa_f32: ComputePipeline,
    gqa_sdpa_bf16_kv: ComputePipeline,
    gqa_sdpa_bf16_kv_split_p1: ComputePipeline,
    gqa_sdpa_bf16_kv_split_p1_gqa4_d256: ComputePipeline,
    gqa_sdpa_split_p2: ComputePipeline,
    sigmoid_mul_f32: ComputePipeline,
}

impl AttentionPipelines {
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            deinterleave_q_gate_f32: ctx.build_pipeline("deinterleave_q_gate_f32")?,
            partial_rope_f32: ctx.build_pipeline("partial_rope_f32")?,
            kv_cache_append_f32: ctx.build_pipeline("kv_cache_append_f32")?,
            kv_cache_append_bf16: ctx.build_pipeline("kv_cache_append_bf16")?,
            deinterleave_qnorm_rope_f32: ctx.build_pipeline("deinterleave_qnorm_rope_f32")?,
            knorm_rope_kv_append_f32: ctx.build_pipeline("knorm_rope_kv_append_f32")?,
            knorm_rope_kv_append_bf16: ctx.build_pipeline("knorm_rope_kv_append_bf16")?,
            gqa_sdpa_f32: ctx.build_pipeline("gqa_sdpa_f32")?,
            gqa_sdpa_bf16_kv: ctx.build_pipeline("gqa_sdpa_bf16_kv")?,
            gqa_sdpa_bf16_kv_split_p1: ctx.build_pipeline("gqa_sdpa_bf16_kv_split_p1")?,
            gqa_sdpa_bf16_kv_split_p1_gqa4_d256: ctx
                .build_pipeline("gqa_sdpa_bf16_kv_split_p1_gqa4_d256")?,
            gqa_sdpa_split_p2: ctx.build_pipeline("gqa_sdpa_split_p2")?,
            sigmoid_mul_f32: ctx.build_pipeline("sigmoid_mul_f32")?,
        })
    }

    // ---------------------------------------------------------------------
    // Zero-allocation compute-encoder methods (single-command-buffer path)
    // ---------------------------------------------------------------------

    /// Encode `deinterleave_q_gate_f32` into an active compute encoder.
    ///
    /// Splits `q_proj [seq_len, num_q_heads, 2 * head_dim]` into
    /// `q_out [seq_len, num_q_heads, head_dim]` and `gate_out [seq_len, num_q_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_deinterleave_q_gate_f32(
        &self,
        enc: &ComputeEncoder,
        q_proj: (&MetalBuffer, usize),
        q_out: (&MetalBuffer, usize),
        gate_out: (&MetalBuffer, usize),
        seq_len: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) {
        let total_heads = seq_len * num_q_heads;
        if total_heads == 0 || head_dim == 0 {
            return;
        }
        let params = DeinterleaveQGateParams {
            total_heads: total_heads as u32,
            head_dim: head_dim as u32,
        };
        let tg_x = head_dim.min(256);
        let tg_y = (256 / tg_x).min(total_heads).max(1);
        enc.set_pipeline(&self.deinterleave_q_gate_f32);
        enc.set_buffer(0, q_proj.0, q_proj.1);
        enc.set_buffer(1, q_out.0, q_out.1);
        enc.set_buffer(2, gate_out.0, gate_out.1);
        enc.set_bytes(3, &params);
        enc.dispatch_threads((head_dim, total_heads, 1), (tg_x, tg_y, 1));
    }

    /// Encode in-place half-split `partial_rope_f32` on `x [seq_len, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_partial_rope_f32(
        &self,
        enc: &ComputeEncoder,
        x: (&MetalBuffer, usize),
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
    ) {
        assert!(
            rotary_dim <= head_dim && rotary_dim.is_multiple_of(2),
            "invalid partial RoPE dims: rotary_dim={rotary_dim}, head_dim={head_dim}"
        );
        let half = rotary_dim / 2;
        if seq_len == 0 || num_heads == 0 || half == 0 {
            return;
        }
        let params = PartialRopeParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: start_pos as u32,
            rope_theta,
        };
        let tg_x = half.min(256);
        let tg_y = (256 / tg_x).min(num_heads).max(1);
        enc.set_pipeline(&self.partial_rope_f32);
        enc.set_buffer(0, x.0, x.1);
        enc.set_bytes(1, &params);
        enc.dispatch_threads((half, num_heads, seq_len), (tg_x, tg_y, 1));
    }

    /// Encode `kv_cache_append_f32` into head-major F32 KV cache `[num_kv_heads, max_seq, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_cache_append_f32(
        &self,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        new_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cache_offset: usize,
    ) {
        self.encode_kv_cache_append_inner(
            &self.kv_cache_append_f32,
            enc,
            k_in,
            v_in,
            k_cache,
            v_cache,
            new_len,
            num_kv_heads,
            head_dim,
            max_seq,
            cache_offset,
        );
    }

    /// Encode `kv_cache_append_bf16` (f32 -> bfloat) into head-major BF16 KV cache
    /// `[num_kv_heads, max_seq, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_cache_append_bf16(
        &self,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        new_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cache_offset: usize,
    ) {
        self.encode_kv_cache_append_inner(
            &self.kv_cache_append_bf16,
            enc,
            k_in,
            v_in,
            k_cache,
            v_cache,
            new_len,
            num_kv_heads,
            head_dim,
            max_seq,
            cache_offset,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_kv_cache_append_inner(
        &self,
        pso: &ComputePipeline,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        new_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cache_offset: usize,
    ) {
        assert!(
            cache_offset + new_len <= max_seq,
            "kv_cache_append overflow: {cache_offset} + {new_len} > max_seq {max_seq}"
        );
        if new_len == 0 || num_kv_heads == 0 || head_dim == 0 {
            return;
        }
        let params = KvCacheAppendParams {
            new_len: new_len as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            max_seq: max_seq as u32,
            cache_offset: cache_offset as u32,
        };
        let tg_x = head_dim.min(256);
        let tg_y = (256 / tg_x).min(num_kv_heads).max(1);
        enc.set_pipeline(pso);
        enc.set_buffer(0, k_in.0, k_in.1);
        enc.set_buffer(1, v_in.0, v_in.1);
        enc.set_buffer(2, k_cache.0, k_cache.1);
        enc.set_buffer(3, v_cache.0, v_cache.1);
        enc.set_bytes(4, &params);
        enc.dispatch_threads((head_dim, num_kv_heads, new_len), (tg_x, tg_y, 1));
    }

    /// Encode FlashDecoding `gqa_sdpa_f32` with F32 head-major KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_sdpa_f32(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) {
        self.encode_gqa_sdpa_inner(
            &self.gqa_sdpa_f32,
            enc,
            q,
            k_cache,
            v_cache,
            out,
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
    }

    /// Encode FlashDecoding `gqa_sdpa_bf16_kv` with BF16 head-major KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_sdpa_bf16_kv(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) {
        self.encode_gqa_sdpa_inner(
            &self.gqa_sdpa_bf16_kv,
            enc,
            q,
            k_cache,
            v_cache,
            out,
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gqa_sdpa_inner(
        &self,
        pso: &ComputePipeline,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) {
        assert!(
            head_dim > 0 && head_dim <= MAX_SDPA_HEAD_DIM,
            "gqa_sdpa head_dim must be in 1..={MAX_SDPA_HEAD_DIM}, got {head_dim}"
        );
        assert!(
            num_q_heads > 0 && num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
            "gqa_sdpa invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        );
        assert!(
            kv_len <= kv_stride,
            "gqa_sdpa kv_len ({kv_len}) > kv_stride ({kv_stride})"
        );
        if q_len == 0 {
            return;
        }
        let params = GqaSdpaParams {
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            kv_stride: kv_stride as u32,
            num_q_heads: num_q_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
            causal_offset: causal_offset as u32,
        };
        enc.set_pipeline(pso);
        enc.set_buffer(0, q.0, q.1);
        enc.set_buffer(1, k_cache.0, k_cache.1);
        enc.set_buffer(2, v_cache.0, v_cache.1);
        enc.set_buffer(3, out.0, out.1);
        enc.set_bytes(4, &params);
        enc.dispatch_threadgroups((num_q_heads, q_len, 1), (256, 1, 1));
    }

    /// Encode fused `deinterleave_qnorm_rope_f32` into an active compute encoder.
    ///
    /// Replaces 3 separate dispatches (`deinterleave_q_gate_f32` -> `rmsnorm(q_norm)` ->
    /// `partial_rope(q)`) with a single register-only simdgroup dispatch (zero TG memory,
    /// zero TG barriers). Uses `f64`-reduced RoPE base angles for exact 262K+ context accuracy.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_deinterleave_qnorm_rope_f32(
        &self,
        enc: &ComputeEncoder,
        q_proj: (&MetalBuffer, usize),
        q_norm_w: (&MetalBuffer, usize),
        q_out: (&MetalBuffer, usize),
        gate_out: (&MetalBuffer, usize),
        seq_len: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) {
        assert!(
            head_dim > 0 && head_dim <= MAX_SDPA_HEAD_DIM,
            "deinterleave_qnorm_rope_f32 head_dim must be in 1..={MAX_SDPA_HEAD_DIM}, got {head_dim}"
        );
        assert!(
            rotary_dim <= head_dim
                && rotary_dim.is_multiple_of(2)
                && rotary_dim / 2 <= MAX_ROPE_HALF_DIM,
            "invalid partial RoPE dims: rotary_dim={rotary_dim}, head_dim={head_dim}"
        );
        if seq_len == 0 || num_q_heads == 0 {
            return;
        }
        let params = DeinterleaveQNormRopeParams {
            seq_len: seq_len as u32,
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            eps,
            add_one: u32::from(add_one),
        };
        let rope = RopeFreqTable::compute(rotary_dim, start_pos, rope_theta);
        enc.set_pipeline(&self.deinterleave_qnorm_rope_f32);
        enc.set_buffer(0, q_proj.0, q_proj.1);
        enc.set_buffer(1, q_norm_w.0, q_norm_w.1);
        enc.set_buffer(2, q_out.0, q_out.1);
        enc.set_buffer(3, gate_out.0, gate_out.1);
        enc.set_bytes(4, &params);
        bind_rope_tables(enc, 5, 6, &rope, rotary_dim, seq_len);
        enc.dispatch_threadgroups((num_q_heads, seq_len, 1), (32, 1, 1));
    }

    /// Encode fused `knorm_rope_kv_append_f32`: `rmsnorm(k_norm)` -> `partial_rope(k)` ->
    /// head-major F32 KV cache append (`[num_kv_heads, max_seq, head_dim]`) in 1 dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_knorm_rope_kv_append_f32(
        &self,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_norm_w: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        cache_offset: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) {
        self.encode_knorm_rope_kv_append_inner(
            &self.knorm_rope_kv_append_f32,
            enc,
            k_in,
            v_in,
            k_norm_w,
            k_cache,
            v_cache,
            seq_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            cache_offset,
            start_pos,
            rope_theta,
            eps,
            add_one,
        );
    }

    /// Encode fused `knorm_rope_kv_append_bf16`: `rmsnorm(k_norm)` -> `partial_rope(k)` ->
    /// head-major BF16 KV cache append (`[num_kv_heads, max_seq, head_dim]`) in 1 dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_knorm_rope_kv_append_bf16(
        &self,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_norm_w: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        cache_offset: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) {
        self.encode_knorm_rope_kv_append_inner(
            &self.knorm_rope_kv_append_bf16,
            enc,
            k_in,
            v_in,
            k_norm_w,
            k_cache,
            v_cache,
            seq_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            cache_offset,
            start_pos,
            rope_theta,
            eps,
            add_one,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_knorm_rope_kv_append_inner(
        &self,
        pso: &ComputePipeline,
        enc: &ComputeEncoder,
        k_in: (&MetalBuffer, usize),
        v_in: (&MetalBuffer, usize),
        k_norm_w: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        cache_offset: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) {
        assert!(
            head_dim > 0 && head_dim <= MAX_SDPA_HEAD_DIM,
            "knorm_rope_kv_append head_dim must be in 1..={MAX_SDPA_HEAD_DIM}, got {head_dim}"
        );
        assert!(
            rotary_dim <= head_dim
                && rotary_dim.is_multiple_of(2)
                && rotary_dim / 2 <= MAX_ROPE_HALF_DIM,
            "invalid partial RoPE dims: rotary_dim={rotary_dim}, head_dim={head_dim}"
        );
        assert!(
            cache_offset + seq_len <= max_seq,
            "knorm_rope_kv_append overflow: {cache_offset} + {seq_len} > max_seq {max_seq}"
        );
        if seq_len == 0 || num_kv_heads == 0 {
            return;
        }
        let params = KNormRopeKvAppendParams {
            seq_len: seq_len as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            max_seq: max_seq as u32,
            cache_offset: cache_offset as u32,
            eps,
            add_one: u32::from(add_one),
        };
        let rope = RopeFreqTable::compute(rotary_dim, start_pos, rope_theta);
        enc.set_pipeline(pso);
        enc.set_buffer(0, k_in.0, k_in.1);
        enc.set_buffer(1, v_in.0, v_in.1);
        enc.set_buffer(2, k_norm_w.0, k_norm_w.1);
        enc.set_buffer(3, k_cache.0, k_cache.1);
        enc.set_buffer(4, v_cache.0, v_cache.1);
        enc.set_bytes(5, &params);
        bind_rope_tables(enc, 6, 7, &rope, rotary_dim, seq_len);
        enc.dispatch_threadgroups((num_kv_heads, seq_len, 1), (32, 1, 1));
    }

    /// Encode 2-pass FlashDecoding (`gqa_sdpa_bf16_kv_split_p1` + `gqa_sdpa_split_p2`) for
    /// single-token decode (`q_len == 1`) with an explicit `num_splits` (`1..=scratch.max_splits()`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_sdpa_bf16_kv_split(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        scratch: &SdpaSplitScratch,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
        num_splits: usize,
    ) {
        assert!(
            head_dim > 0 && head_dim <= MAX_SDPA_HEAD_DIM,
            "gqa_sdpa_split head_dim must be in 1..={MAX_SDPA_HEAD_DIM}, got {head_dim}"
        );
        assert!(
            num_q_heads > 0 && num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
            "gqa_sdpa_split invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        );
        assert!(
            kv_len <= kv_stride,
            "gqa_sdpa_split kv_len ({kv_len}) > kv_stride ({kv_stride})"
        );
        assert!(
            num_splits > 0 && num_splits <= scratch.max_splits && num_splits <= MAX_SDPA_SPLITS,
            "gqa_sdpa_split num_splits ({num_splits}) out of range 1..={}",
            scratch.max_splits.min(MAX_SDPA_SPLITS)
        );
        assert!(
            num_q_heads <= scratch.max_q_heads && head_dim <= scratch.max_head_dim,
            "SdpaSplitScratch too small: need ({num_q_heads}, {head_dim}), have ({}, {})",
            scratch.max_q_heads,
            scratch.max_head_dim
        );

        let p1_params = GqaSdpaSplitParams {
            kv_len: kv_len as u32,
            kv_stride: kv_stride as u32,
            num_q_heads: num_q_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
            causal_offset: causal_offset as u32,
            num_splits: num_splits as u32,
        };
        let effective_kv = if causal_offset < kv_len {
            (causal_offset + 1).min(kv_len)
        } else {
            kv_len
        };
        let use_gqa4_d256 = effective_kv >= SDPA_GQA4_MIN_KV_LEN
            && (num_q_heads / num_kv_heads == 4)
            && head_dim == 256
            && k_cache.1.is_multiple_of(8)
            && v_cache.1.is_multiple_of(8);
        if use_gqa4_d256 {
            enc.set_pipeline(&self.gqa_sdpa_bf16_kv_split_p1_gqa4_d256);
        } else {
            enc.set_pipeline(&self.gqa_sdpa_bf16_kv_split_p1);
        }
        enc.set_buffer(0, q.0, q.1);
        enc.set_buffer(1, k_cache.0, k_cache.1);
        enc.set_buffer(2, v_cache.0, v_cache.1);
        enc.set_buffer(3, &scratch.buf, 0);
        enc.set_buffer(4, &scratch.buf, scratch.partial_m_offset);
        enc.set_buffer(5, &scratch.buf, scratch.partial_l_offset);
        enc.set_bytes(6, &p1_params);
        let p1_groups_x = if use_gqa4_d256 {
            num_kv_heads
        } else {
            num_q_heads
        };
        enc.dispatch_threadgroups((p1_groups_x, num_splits, 1), (SDPA_SPLIT_THREADS, 1, 1));

        let p2_params = GqaSdpaSplitReduceParams {
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
        };
        let p2_tg = head_dim.div_ceil(32).saturating_mul(32).clamp(32, 256);
        enc.set_pipeline(&self.gqa_sdpa_split_p2);
        enc.set_buffer(0, &scratch.buf, 0);
        enc.set_buffer(1, &scratch.buf, scratch.partial_m_offset);
        enc.set_buffer(2, &scratch.buf, scratch.partial_l_offset);
        enc.set_buffer(3, out.0, out.1);
        enc.set_bytes(4, &p2_params);
        enc.dispatch_threadgroups((num_q_heads, 1, 1), (p2_tg, 1, 1));
    }

    /// Encode BF16-KV GQA SDPA, automatically selecting 2-pass FlashDecoding on long-context
    /// decode (`q_len == 1 && effective_kv_len >= SDPA_SPLIT_MIN_KV_LEN`) when `scratch` is
    /// provided, and using 1-pass `gqa_sdpa_bf16_kv` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_sdpa_bf16_kv_auto(
        &self,
        enc: &ComputeEncoder,
        q: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        scratch: Option<&SdpaSplitScratch>,
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) {
        if q_len == 0 {
            return;
        }
        if let Some(sc) = scratch.filter(|_| q_len == 1) {
            let effective_kv = if causal_offset < kv_len {
                (causal_offset + 1).min(kv_len)
            } else {
                kv_len
            };
            let splits = choose_sdpa_splits(effective_kv, num_q_heads, sc.max_splits);
            if splits >= 2 {
                self.encode_gqa_sdpa_bf16_kv_split(
                    enc,
                    q,
                    k_cache,
                    v_cache,
                    out,
                    sc,
                    kv_len,
                    kv_stride,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    causal_offset,
                    splits,
                );
                return;
            }
        }
        self.encode_gqa_sdpa_bf16_kv(
            enc,
            q,
            k_cache,
            v_cache,
            out,
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
    }

    /// Encode `sigmoid_mul_f32`: `out[i] = x[i] * sigmoid(gate[i])` over `count` elements.
    ///
    /// Uses vectorized `float4` loads/stores when offsets are 16B-aligned and tunes TG width
    /// (`64` threads for decode-sized vectors, `256` for large prefills).
    pub fn encode_sigmoid_mul_f32(
        &self,
        enc: &ComputeEncoder,
        x: (&MetalBuffer, usize),
        gate: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let aligned_vec4 = u32::from(
            x.1.is_multiple_of(16) && gate.1.is_multiple_of(16) && out.1.is_multiple_of(16),
        );
        let params = SigmoidMulParams {
            count: count as u32,
            aligned_vec4,
        };
        let num_vec4 = count.div_ceil(4);
        let tg_x = if num_vec4 <= 1024 {
            num_vec4.min(64)
        } else {
            num_vec4.min(256)
        };
        enc.set_pipeline(&self.sigmoid_mul_f32);
        enc.set_buffer(0, x.0, x.1);
        enc.set_buffer(1, gate.0, gate.1);
        enc.set_buffer(2, out.0, out.1);
        enc.set_bytes(3, &params);
        enc.dispatch_threads((num_vec4, 1, 1), (tg_x, 1, 1));
    }

    // ---------------------------------------------------------------------
    // Convenience standalone runners (differential tests & micro-evals)
    // ---------------------------------------------------------------------

    /// Standalone `deinterleave_q_gate_f32` returning `(q_out, gate_out, timing)`.
    pub fn deinterleave_q_gate_f32(
        &self,
        ctx: &MetalContext,
        q_proj: &[f32],
        seq_len: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, GpuTiming), MetalError> {
        let total_heads = seq_len * num_q_heads;
        if q_proj.len() != total_heads * 2 * head_dim {
            return Err(MetalError::Shape(format!(
                "deinterleave_q_gate_f32 mismatch: q_proj={}, seq={seq_len}, heads={num_q_heads}, head_dim={head_dim}",
                q_proj.len()
            )));
        }
        let out_elems = total_heads * head_dim;
        let q_proj_buf = ctx.buffer_from_slice(q_proj)?;
        let q_out_buf = ctx.alloc_shared(out_elems * std::mem::size_of::<f32>())?;
        let gate_out_buf = ctx.alloc_shared(out_elems * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_deinterleave_q_gate_f32(
            &enc,
            (&q_proj_buf, 0),
            (&q_out_buf, 0),
            (&gate_out_buf, 0),
            seq_len,
            num_q_heads,
            head_dim,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((
            q_out_buf.as_slice::<f32>().to_vec(),
            gate_out_buf.as_slice::<f32>().to_vec(),
            timing,
        ))
    }

    /// Standalone in-place `partial_rope_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn partial_rope_f32(
        &self,
        ctx: &MetalContext,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
    ) -> Result<GpuTiming, MetalError> {
        if rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || x.len() != seq_len * num_heads * head_dim
        {
            return Err(MetalError::Shape(format!(
                "partial_rope_f32 mismatch: len={}, seq={seq_len}, heads={num_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}",
                x.len()
            )));
        }
        let x_buf = ctx.buffer_from_slice(x)?;
        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_partial_rope_f32(
            &enc,
            (&x_buf, 0),
            seq_len,
            num_heads,
            head_dim,
            rotary_dim,
            start_pos,
            rope_theta,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        x.copy_from_slice(x_buf.as_slice::<f32>());
        Ok(timing)
    }

    /// Standalone `kv_cache_append_f32`, updating `k_cache` and `v_cache` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_f32(
        &self,
        ctx: &MetalContext,
        k_in: &[f32],
        v_in: &[f32],
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        new_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cache_offset: usize,
    ) -> Result<GpuTiming, MetalError> {
        let in_elems = new_len * num_kv_heads * head_dim;
        let cache_elems = num_kv_heads * max_seq * head_dim;
        if k_in.len() != in_elems
            || v_in.len() != in_elems
            || k_cache.len() != cache_elems
            || v_cache.len() != cache_elems
            || cache_offset + new_len > max_seq
        {
            return Err(MetalError::Shape(format!(
                "kv_cache_append_f32 mismatch: k_in={}, v_in={}, k_cache={}, v_cache={}, offset={cache_offset}, new_len={new_len}, max_seq={max_seq}",
                k_in.len(),
                v_in.len(),
                k_cache.len(),
                v_cache.len()
            )));
        }
        let k_in_buf = ctx.buffer_from_slice(k_in)?;
        let v_in_buf = ctx.buffer_from_slice(v_in)?;
        let k_cache_buf = ctx.buffer_from_slice(k_cache)?;
        let v_cache_buf = ctx.buffer_from_slice(v_cache)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_kv_cache_append_f32(
            &enc,
            (&k_in_buf, 0),
            (&v_in_buf, 0),
            (&k_cache_buf, 0),
            (&v_cache_buf, 0),
            new_len,
            num_kv_heads,
            head_dim,
            max_seq,
            cache_offset,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        k_cache.copy_from_slice(k_cache_buf.as_slice::<f32>());
        v_cache.copy_from_slice(v_cache_buf.as_slice::<f32>());
        Ok(timing)
    }

    /// Standalone `kv_cache_append_bf16`, converting `f32 -> bf16` into `k_cache`/`v_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        ctx: &MetalContext,
        k_in: &[f32],
        v_in: &[f32],
        k_cache: &mut [bf16],
        v_cache: &mut [bf16],
        new_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cache_offset: usize,
    ) -> Result<GpuTiming, MetalError> {
        let in_elems = new_len * num_kv_heads * head_dim;
        let cache_elems = num_kv_heads * max_seq * head_dim;
        if k_in.len() != in_elems
            || v_in.len() != in_elems
            || k_cache.len() != cache_elems
            || v_cache.len() != cache_elems
            || cache_offset + new_len > max_seq
        {
            return Err(MetalError::Shape(format!(
                "kv_cache_append_bf16 mismatch: k_in={}, v_in={}, k_cache={}, v_cache={}, offset={cache_offset}, new_len={new_len}, max_seq={max_seq}",
                k_in.len(),
                v_in.len(),
                k_cache.len(),
                v_cache.len()
            )));
        }
        let k_in_buf = ctx.buffer_from_slice(k_in)?;
        let v_in_buf = ctx.buffer_from_slice(v_in)?;
        let k_cache_buf = ctx.buffer_from_slice(k_cache)?;
        let v_cache_buf = ctx.buffer_from_slice(v_cache)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_kv_cache_append_bf16(
            &enc,
            (&k_in_buf, 0),
            (&v_in_buf, 0),
            (&k_cache_buf, 0),
            (&v_cache_buf, 0),
            new_len,
            num_kv_heads,
            head_dim,
            max_seq,
            cache_offset,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        k_cache.copy_from_slice(k_cache_buf.as_slice::<bf16>());
        v_cache.copy_from_slice(v_cache_buf.as_slice::<bf16>());
        Ok(timing)
    }

    /// Standalone `gqa_sdpa_f32` with head-major F32 KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_sdpa_f32(
        &self,
        ctx: &MetalContext,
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
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        validate_sdpa_shapes(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )?;
        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k_cache)?;
        let v_buf = ctx.buffer_from_slice(v_cache)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(q))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gqa_sdpa_f32(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&out_buf, 0),
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone `gqa_sdpa_bf16_kv` with head-major BF16 KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_sdpa_bf16_kv(
        &self,
        ctx: &MetalContext,
        q: &[f32],
        k_cache: &[bf16],
        v_cache: &[bf16],
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        validate_sdpa_shapes(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )?;
        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k_cache)?;
        let v_buf = ctx.buffer_from_slice(v_cache)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(q))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gqa_sdpa_bf16_kv(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&out_buf, 0),
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone `sigmoid_mul_f32`: `out[i] = x[i] * sigmoid(gate[i])`.
    pub fn sigmoid_mul_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        gate: &[f32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if x.len() != gate.len() {
            return Err(MetalError::Shape(format!(
                "sigmoid_mul_f32 length mismatch: x={}, gate={}",
                x.len(),
                gate.len()
            )));
        }
        let x_buf = ctx.buffer_from_slice(x)?;
        let gate_buf = ctx.buffer_from_slice(gate)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(x))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_sigmoid_mul_f32(&enc, (&x_buf, 0), (&gate_buf, 0), (&out_buf, 0), x.len());
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone fused `deinterleave_qnorm_rope_f32` returning `(q_out, gate_out, timing)`.
    #[allow(clippy::too_many_arguments)]
    pub fn deinterleave_qnorm_rope_f32(
        &self,
        ctx: &MetalContext,
        q_proj: &[f32],
        q_norm_w: &[f32],
        seq_len: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, GpuTiming), MetalError> {
        let total_heads = seq_len * num_q_heads;
        if head_dim == 0
            || head_dim > MAX_SDPA_HEAD_DIM
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || q_proj.len() != total_heads * 2 * head_dim
            || q_norm_w.len() != head_dim
        {
            return Err(MetalError::Shape(format!(
                "deinterleave_qnorm_rope_f32 mismatch: q_proj={}, q_norm_w={}, seq={seq_len}, heads={num_q_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}",
                q_proj.len(),
                q_norm_w.len()
            )));
        }
        let out_elems = total_heads * head_dim;
        let q_proj_buf = ctx.buffer_from_slice(q_proj)?;
        let q_norm_buf = ctx.buffer_from_slice(q_norm_w)?;
        let q_out_buf = ctx.alloc_shared(out_elems * std::mem::size_of::<f32>())?;
        let gate_out_buf = ctx.alloc_shared(out_elems * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_deinterleave_qnorm_rope_f32(
            &enc,
            (&q_proj_buf, 0),
            (&q_norm_buf, 0),
            (&q_out_buf, 0),
            (&gate_out_buf, 0),
            seq_len,
            num_q_heads,
            head_dim,
            rotary_dim,
            start_pos,
            rope_theta,
            eps,
            add_one,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((
            q_out_buf.as_slice::<f32>().to_vec(),
            gate_out_buf.as_slice::<f32>().to_vec(),
            timing,
        ))
    }

    /// Standalone fused `knorm_rope_kv_append_f32`, updating head-major F32 KV caches in place.
    #[allow(clippy::too_many_arguments)]
    pub fn knorm_rope_kv_append_f32(
        &self,
        ctx: &MetalContext,
        k_in: &[f32],
        v_in: &[f32],
        k_norm_w: &[f32],
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        cache_offset: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) -> Result<GpuTiming, MetalError> {
        let in_elems = seq_len * num_kv_heads * head_dim;
        let cache_elems = num_kv_heads * max_seq * head_dim;
        if head_dim == 0
            || head_dim > MAX_SDPA_HEAD_DIM
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || k_in.len() != in_elems
            || v_in.len() != in_elems
            || k_norm_w.len() != head_dim
            || k_cache.len() != cache_elems
            || v_cache.len() != cache_elems
            || cache_offset + seq_len > max_seq
        {
            return Err(MetalError::Shape(format!(
                "knorm_rope_kv_append_f32 mismatch: k_in={}, v_in={}, w={}, k_cache={}, v_cache={}, seq={seq_len}, offset={cache_offset}, max_seq={max_seq}",
                k_in.len(),
                v_in.len(),
                k_norm_w.len(),
                k_cache.len(),
                v_cache.len()
            )));
        }
        let k_in_buf = ctx.buffer_from_slice(k_in)?;
        let v_in_buf = ctx.buffer_from_slice(v_in)?;
        let k_norm_buf = ctx.buffer_from_slice(k_norm_w)?;
        let k_cache_buf = ctx.buffer_from_slice(k_cache)?;
        let v_cache_buf = ctx.buffer_from_slice(v_cache)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_knorm_rope_kv_append_f32(
            &enc,
            (&k_in_buf, 0),
            (&v_in_buf, 0),
            (&k_norm_buf, 0),
            (&k_cache_buf, 0),
            (&v_cache_buf, 0),
            seq_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            cache_offset,
            start_pos,
            rope_theta,
            eps,
            add_one,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        k_cache.copy_from_slice(k_cache_buf.as_slice::<f32>());
        v_cache.copy_from_slice(v_cache_buf.as_slice::<f32>());
        Ok(timing)
    }

    /// Standalone fused `knorm_rope_kv_append_bf16`, updating head-major BF16 KV caches in place.
    #[allow(clippy::too_many_arguments)]
    pub fn knorm_rope_kv_append_bf16(
        &self,
        ctx: &MetalContext,
        k_in: &[f32],
        v_in: &[f32],
        k_norm_w: &[f32],
        k_cache: &mut [bf16],
        v_cache: &mut [bf16],
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        cache_offset: usize,
        start_pos: usize,
        rope_theta: f32,
        eps: f32,
        add_one: bool,
    ) -> Result<GpuTiming, MetalError> {
        let in_elems = seq_len * num_kv_heads * head_dim;
        let cache_elems = num_kv_heads * max_seq * head_dim;
        if head_dim == 0
            || head_dim > MAX_SDPA_HEAD_DIM
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || k_in.len() != in_elems
            || v_in.len() != in_elems
            || k_norm_w.len() != head_dim
            || k_cache.len() != cache_elems
            || v_cache.len() != cache_elems
            || cache_offset + seq_len > max_seq
        {
            return Err(MetalError::Shape(format!(
                "knorm_rope_kv_append_bf16 mismatch: k_in={}, v_in={}, w={}, k_cache={}, v_cache={}, seq={seq_len}, offset={cache_offset}, max_seq={max_seq}",
                k_in.len(),
                v_in.len(),
                k_norm_w.len(),
                k_cache.len(),
                v_cache.len()
            )));
        }
        let k_in_buf = ctx.buffer_from_slice(k_in)?;
        let v_in_buf = ctx.buffer_from_slice(v_in)?;
        let k_norm_buf = ctx.buffer_from_slice(k_norm_w)?;
        let k_cache_buf = ctx.buffer_from_slice(k_cache)?;
        let v_cache_buf = ctx.buffer_from_slice(v_cache)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_knorm_rope_kv_append_bf16(
            &enc,
            (&k_in_buf, 0),
            (&v_in_buf, 0),
            (&k_norm_buf, 0),
            (&k_cache_buf, 0),
            (&v_cache_buf, 0),
            seq_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            cache_offset,
            start_pos,
            rope_theta,
            eps,
            add_one,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        k_cache.copy_from_slice(k_cache_buf.as_slice::<bf16>());
        v_cache.copy_from_slice(v_cache_buf.as_slice::<bf16>());
        Ok(timing)
    }

    /// Standalone 2-pass FlashDecoding `gqa_sdpa_bf16_kv_split` (`q_len == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_sdpa_bf16_kv_split(
        &self,
        ctx: &MetalContext,
        q: &[f32],
        k_cache: &[bf16],
        v_cache: &[bf16],
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
        num_splits: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        validate_sdpa_shapes(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            1,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )?;
        let scratch = SdpaSplitScratch::with_max_splits(ctx, num_q_heads, head_dim, num_splits)?;
        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k_cache)?;
        let v_buf = ctx.buffer_from_slice(v_cache)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(q))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gqa_sdpa_bf16_kv_split(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&out_buf, 0),
            &scratch,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
            num_splits,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone `gqa_sdpa_bf16_kv_auto` (automatically selects 1-pass vs 2-pass FlashDecoding).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_sdpa_bf16_kv_auto(
        &self,
        ctx: &MetalContext,
        q: &[f32],
        k_cache: &[bf16],
        v_cache: &[bf16],
        scratch: Option<&SdpaSplitScratch>,
        q_len: usize,
        kv_len: usize,
        kv_stride: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        causal_offset: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        validate_sdpa_shapes(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )?;
        let q_buf = ctx.buffer_from_slice(q)?;
        let k_buf = ctx.buffer_from_slice(k_cache)?;
        let v_buf = ctx.buffer_from_slice(v_cache)?;
        let out_buf = ctx.alloc_shared(std::mem::size_of_val(q))?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gqa_sdpa_bf16_kv_auto(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&out_buf, 0),
            scratch,
            q_len,
            kv_len,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal_offset,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_sdpa_shapes(
    q_elems: usize,
    k_elems: usize,
    v_elems: usize,
    q_len: usize,
    kv_len: usize,
    kv_stride: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(), MetalError> {
    if head_dim == 0
        || head_dim > MAX_SDPA_HEAD_DIM
        || num_q_heads == 0
        || num_kv_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
        || kv_len > kv_stride
        || q_elems != q_len * num_q_heads * head_dim
        || k_elems < num_kv_heads * kv_stride * head_dim
        || v_elems < num_kv_heads * kv_stride * head_dim
    {
        return Err(MetalError::Shape(format!(
            "gqa_sdpa mismatch: q={q_elems}, k={k_elems}, v={v_elems}, q_len={q_len}, kv_len={kv_len}, kv_stride={kv_stride}, hq={num_q_heads}, hkv={num_kv_heads}, d={head_dim}"
        )));
    }
    Ok(())
}

/// Bind precomputed `rope_base` and `rope_inv` inline via `set_bytes`, choosing the smallest
/// fixed array size (`128 B` for Qwen3.5 `rotary_dim <= 64`, `4 B` dummy `rope_inv` on decode).
fn bind_rope_tables(
    enc: &ComputeEncoder,
    base_idx: usize,
    inv_idx: usize,
    rope: &RopeFreqTable,
    rotary_dim: usize,
    _seq_len: usize,
) {
    let half = rotary_dim / 2;
    let dummy = 0.0f32;
    if half == 0 {
        enc.set_bytes(base_idx, &dummy);
        enc.set_bytes(inv_idx, &dummy);
    } else if half <= 32 {
        let base32: &[f32; 32] = rope.base_angle[..32].try_into().unwrap();
        let inv32: &[f32; 32] = rope.inv_freq[..32].try_into().unwrap();
        enc.set_bytes(base_idx, base32);
        enc.set_bytes(inv_idx, inv32);
    } else if half <= 64 {
        let base64: &[f32; 64] = rope.base_angle[..64].try_into().unwrap();
        let inv64: &[f32; 64] = rope.inv_freq[..64].try_into().unwrap();
        enc.set_bytes(base_idx, base64);
        enc.set_bytes(inv_idx, inv64);
    } else {
        enc.set_bytes(base_idx, &rope.base_angle);
        enc.set_bytes(inv_idx, &rope.inv_freq);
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
                // SplitMix64 deterministic pseudo-random in [-scale, +scale].
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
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
    fn deinterleave_q_gate_f32_matches_cpu_ref() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        for (seq_len, num_q_heads, head_dim) in [
            (1, 4, 32),    // tiny decode
            (5, 4, 32),    // tiny prefill
            (1, 16, 256),  // Qwen3.5 decode
            (13, 16, 256), // Qwen3.5 prefill
            (3, 6, 48),    // non-power-of-two head_dim
        ] {
            let q_proj = det_vec(
                seq_len * num_q_heads * 2 * head_dim,
                101 + seq_len as u64,
                3.0,
            );
            let (gpu_q, gpu_gate, _) = attn
                .deinterleave_q_gate_f32(&ctx, &q_proj, seq_len, num_q_heads, head_dim)
                .unwrap();

            let mut cpu_q = vec![0.0f32; seq_len * num_q_heads * head_dim];
            let mut cpu_gate = vec![0.0f32; seq_len * num_q_heads * head_dim];
            cpu_ref::deinterleave_q_gate(
                &q_proj,
                seq_len,
                num_q_heads,
                head_dim,
                &mut cpu_q,
                &mut cpu_gate,
            )
            .unwrap();

            assert_eq!(
                gpu_q, cpu_q,
                "q mismatch for ({seq_len}, {num_q_heads}, {head_dim})"
            );
            assert_eq!(
                gpu_gate, cpu_gate,
                "gate mismatch for ({seq_len}, {num_q_heads}, {head_dim})"
            );
        }
    }

    #[test]
    fn partial_rope_f32_matches_cpu_ref_and_preserves_tail() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        let cases = [
            // (seq_len, num_heads, head_dim, rotary_dim, start_pos, rope_theta)
            (1, 4, 32, 8, 0, 10_000.0f32),
            (5, 4, 32, 8, 7, 10_000.0f32),
            (1, 16, 256, 64, 0, 10_000_000.0f32),
            (1, 16, 256, 64, 5, 10_000_000.0f32),
            (1, 16, 256, 64, 137, 10_000_000.0f32),
            (13, 16, 256, 64, 0, 10_000_000.0f32),
            (13, 4, 256, 64, 120, 10_000_000.0f32),
        ];

        for (idx, &(seq_len, num_heads, head_dim, rotary_dim, start_pos, rope_theta)) in
            cases.iter().enumerate()
        {
            let orig = det_vec(seq_len * num_heads * head_dim, 200 + idx as u64, 2.0);
            let mut gpu = orig.clone();
            let mut cpu = orig.clone();

            attn.partial_rope_f32(
                &ctx, &mut gpu, seq_len, num_heads, head_dim, rotary_dim, start_pos, rope_theta,
            )
            .unwrap();
            cpu_ref::partial_rope_inplace(
                &mut cpu, seq_len, num_heads, head_dim, rotary_dim, start_pos, rope_theta,
            )
            .unwrap();

            let err = max_abs_err(&gpu, &cpu);
            assert!(
                err < 1e-5,
                "partial_rope case {idx} (seq={seq_len}, h={num_heads}, d={head_dim}, rot={rotary_dim}, pos={start_pos}) max_err={err}"
            );

            // Untouched tail dims [rotary_dim .. head_dim) must be bit-for-bit identical.
            for t in 0..seq_len {
                for h in 0..num_heads {
                    let base = (t * num_heads + h) * head_dim;
                    assert_eq!(
                        &gpu[base + rotary_dim..base + head_dim],
                        &orig[base + rotary_dim..base + head_dim],
                        "partial_rope modified non-rotary tail dims in case {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn kv_cache_append_f32_and_bf16_match_cpu_ref() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        for (num_kv_heads, head_dim, max_seq, steps) in [
            (2usize, 32usize, 24usize, &[5usize, 1, 3, 1][..]),
            (4usize, 256usize, 160usize, &[13usize, 1, 1, 7][..]),
        ] {
            let mut cpu_kv = merlin_ops::KvLayerState::new(num_kv_heads, max_seq, head_dim);
            let mut gpu_k_f32 = vec![0.0f32; num_kv_heads * max_seq * head_dim];
            let mut gpu_v_f32 = vec![0.0f32; num_kv_heads * max_seq * head_dim];
            let mut gpu_k_bf16 = vec![bf16::from_f32(0.0); num_kv_heads * max_seq * head_dim];
            let mut gpu_v_bf16 = vec![bf16::from_f32(0.0); num_kv_heads * max_seq * head_dim];

            let mut offset = 0usize;
            for (step_idx, &new_len) in steps.iter().enumerate() {
                let k_in = det_vec(
                    new_len * num_kv_heads * head_dim,
                    300 + step_idx as u64,
                    4.0,
                );
                let v_in = det_vec(
                    new_len * num_kv_heads * head_dim,
                    400 + step_idx as u64,
                    4.0,
                );

                cpu_kv.append(&k_in, &v_in, new_len).unwrap();
                attn.kv_cache_append_f32(
                    &ctx,
                    &k_in,
                    &v_in,
                    &mut gpu_k_f32,
                    &mut gpu_v_f32,
                    new_len,
                    num_kv_heads,
                    head_dim,
                    max_seq,
                    offset,
                )
                .unwrap();
                attn.kv_cache_append_bf16(
                    &ctx,
                    &k_in,
                    &v_in,
                    &mut gpu_k_bf16,
                    &mut gpu_v_bf16,
                    new_len,
                    num_kv_heads,
                    head_dim,
                    max_seq,
                    offset,
                )
                .unwrap();
                offset += new_len;

                assert_eq!(
                    gpu_k_f32, cpu_kv.k,
                    "kv_cache_append_f32 K mismatch at step {step_idx}"
                );
                assert_eq!(
                    gpu_v_f32, cpu_kv.v,
                    "kv_cache_append_f32 V mismatch at step {step_idx}"
                );

                let cpu_k_bf16: Vec<bf16> = cpu_kv.k.iter().map(|&x| bf16::from_f32(x)).collect();
                let cpu_v_bf16: Vec<bf16> = cpu_kv.v.iter().map(|&x| bf16::from_f32(x)).collect();
                assert_eq!(
                    gpu_k_bf16, cpu_k_bf16,
                    "kv_cache_append_bf16 K mismatch at step {step_idx}"
                );
                assert_eq!(
                    gpu_v_bf16, cpu_v_bf16,
                    "kv_cache_append_bf16 V mismatch at step {step_idx}"
                );
            }
        }
    }

    #[test]
    fn gqa_sdpa_f32_and_bf16_kv_match_cpu_ref_tiny_and_qwen35() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            q_len: usize,
            kv_len: usize,
            kv_stride: usize,
            num_q_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            causal_offset: usize,
        }

        let cases = [
            // Tiny shapes (H_q=4, H_kv=2, D=32)
            Case {
                name: "tiny_decode_kv1",
                q_len: 1,
                kv_len: 1,
                kv_stride: 16,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 0,
            },
            Case {
                name: "tiny_decode_kv5",
                q_len: 1,
                kv_len: 5,
                kv_stride: 16,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 4,
            },
            Case {
                name: "tiny_prefill_q9",
                q_len: 9,
                kv_len: 9,
                kv_stride: 16,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 0,
            },
            // Non-multiple-of-32 head_dim and D=64/128 coverage
            Case {
                name: "odd_head_dim_48",
                q_len: 3,
                kv_len: 19,
                kv_stride: 32,
                num_q_heads: 6,
                num_kv_heads: 2,
                head_dim: 48,
                causal_offset: 16,
            },
            Case {
                name: "head_dim_128_prefill",
                q_len: 7,
                kv_len: 23,
                kv_stride: 32,
                num_q_heads: 8,
                num_kv_heads: 2,
                head_dim: 128,
                causal_offset: 16,
            },
            // Real Qwen3.5 shapes (H_q=16, H_kv=4, D=256)
            Case {
                name: "qwen35_decode_kv1",
                q_len: 1,
                kv_len: 1,
                kv_stride: 256,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 0,
            },
            Case {
                name: "qwen35_decode_kv5",
                q_len: 1,
                kv_len: 5,
                kv_stride: 256,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 4,
            },
            Case {
                name: "qwen35_decode_kv137",
                q_len: 1,
                kv_len: 137,
                kv_stride: 256,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 136,
            },
            Case {
                name: "qwen35_prefill_q13",
                q_len: 13,
                kv_len: 13,
                kv_stride: 64,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 0,
            },
            Case {
                name: "qwen35_chunked_prefill_q13_offset12",
                q_len: 13,
                kv_len: 25,
                kv_stride: 64,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 12,
            },
        ];

        for (idx, c) in cases.iter().enumerate() {
            let scale = (c.head_dim as f32).powf(-0.5);
            let q = det_vec(c.q_len * c.num_q_heads * c.head_dim, 500 + idx as u64, 1.0);
            let k_cache = det_vec(
                c.num_kv_heads * c.kv_stride * c.head_dim,
                600 + idx as u64,
                1.0,
            );
            let v_cache = det_vec(
                c.num_kv_heads * c.kv_stride * c.head_dim,
                700 + idx as u64,
                1.0,
            );

            // 1. F32 KV SDPA vs CPU f64 reference (< 1e-5)
            let (gpu_f32, _) = attn
                .gqa_sdpa_f32(
                    &ctx,
                    &q,
                    &k_cache,
                    &v_cache,
                    c.q_len,
                    c.kv_len,
                    c.kv_stride,
                    c.num_q_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    scale,
                    c.causal_offset,
                )
                .unwrap();
            let mut cpu_f32 = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k_cache,
                &v_cache,
                c.q_len,
                c.kv_len,
                c.kv_stride,
                c.num_q_heads,
                c.num_kv_heads,
                c.head_dim,
                scale,
                c.causal_offset,
                &mut cpu_f32,
            )
            .unwrap();
            let err_f32 = max_abs_err(&gpu_f32, &cpu_f32);
            assert!(err_f32 < 1e-5, "gqa_sdpa_f32 {} max_err={err_f32}", c.name);

            // 2. BF16 KV SDPA vs f32-KV (< 5e-3) AND vs bf16-rounded KV (< 1e-5)
            let k_bf16: Vec<bf16> = k_cache.iter().map(|&x| bf16::from_f32(x)).collect();
            let v_bf16: Vec<bf16> = v_cache.iter().map(|&x| bf16::from_f32(x)).collect();
            let k_round: Vec<f32> = k_bf16.iter().map(|&x| x.to_f32()).collect();
            let v_round: Vec<f32> = v_bf16.iter().map(|&x| x.to_f32()).collect();

            let (gpu_bf16, _) = attn
                .gqa_sdpa_bf16_kv(
                    &ctx,
                    &q,
                    &k_bf16,
                    &v_bf16,
                    c.q_len,
                    c.kv_len,
                    c.kv_stride,
                    c.num_q_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    scale,
                    c.causal_offset,
                )
                .unwrap();

            let mut cpu_bf16_ref = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k_round,
                &v_round,
                c.q_len,
                c.kv_len,
                c.kv_stride,
                c.num_q_heads,
                c.num_kv_heads,
                c.head_dim,
                scale,
                c.causal_offset,
                &mut cpu_bf16_ref,
            )
            .unwrap();

            let err_vs_bf16 = max_abs_err(&gpu_bf16, &cpu_bf16_ref);
            let err_vs_f32 = max_abs_err(&gpu_bf16, &cpu_f32);
            assert!(
                err_vs_bf16 < 1e-5,
                "gqa_sdpa_bf16_kv {} max_err vs bf16-rounded KV = {err_vs_bf16}",
                c.name
            );
            assert!(
                err_vs_f32 < 5e-3,
                "gqa_sdpa_bf16_kv {} max_err vs f32 KV = {err_vs_f32}",
                c.name
            );
        }
    }

    #[test]
    fn sigmoid_mul_f32_matches_cpu_ref_including_extremes() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        let mut x = det_vec(4096 + 13, 800, 3.0);
        let mut gate = det_vec(4096 + 13, 801, 10.0);
        // Inject extreme positive/negative gate values to verify numerical stability.
        for (i, &g) in [-120.0f32, -88.0, -20.0, -1e-6, 0.0, 1e-6, 20.0, 88.0, 120.0]
            .iter()
            .enumerate()
        {
            gate[i] = g;
            x[i] = 1.75 * if i % 2 == 0 { 1.0 } else { -1.0 };
        }

        let (gpu, _) = attn.sigmoid_mul_f32(&ctx, &x, &gate).unwrap();
        let mut cpu = vec![0.0f32; x.len()];
        cpu_ref::sigmoid_mul(&x, &gate, &mut cpu).unwrap();

        let err = max_abs_err(&gpu, &cpu);
        assert!(err < 1e-6, "sigmoid_mul_f32 max_err={err}");
    }

    #[test]
    fn single_command_buffer_full_attention_pipeline_with_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        // Qwen3.5 full-attention geometry: H_q=16, H_kv=4, D=256, rotary=64, prefill 13 then decode 1.
        let num_q_heads = 16usize;
        let num_kv_heads = 4usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let max_seq = 64usize;
        let rope_theta = 10_000_000.0f32;
        let scale = (head_dim as f32).powf(-0.5);

        let prefill_len = 13usize;
        let q_proj_p = det_vec(prefill_len * num_q_heads * 2 * head_dim, 900, 1.2);
        let k_p = det_vec(prefill_len * num_kv_heads * head_dim, 901, 1.2);
        let v_p = det_vec(prefill_len * num_kv_heads * head_dim, 902, 1.2);

        // Allocate one single arena buffer for all activations using non-zero byte offsets!
        let f32_bytes = std::mem::size_of::<f32>();
        let q_proj_bytes = q_proj_p.len() * f32_bytes;
        let q_bytes = prefill_len * num_q_heads * head_dim * f32_bytes;
        let gate_bytes = q_bytes;
        let k_bytes = k_p.len() * f32_bytes;
        let v_bytes = v_p.len() * f32_bytes;
        let sdpa_bytes = q_bytes;
        let gated_bytes = q_bytes;

        let off_q_proj = 0usize;
        let off_q = off_q_proj + q_proj_bytes;
        let off_gate = off_q + q_bytes;
        let off_k = off_gate + gate_bytes;
        let off_v = off_k + k_bytes;
        let off_sdpa = off_v + v_bytes;
        let off_gated = off_sdpa + sdpa_bytes;
        let arena_bytes = off_gated + gated_bytes;

        let mut arena = ctx.alloc_shared(arena_bytes).unwrap();
        {
            let slice = arena.as_mut_slice::<f32>();
            slice[off_q_proj / 4..(off_q_proj + q_proj_bytes) / 4].copy_from_slice(&q_proj_p);
            slice[off_k / 4..(off_k + k_bytes) / 4].copy_from_slice(&k_p);
            slice[off_v / 4..(off_v + v_bytes) / 4].copy_from_slice(&v_p);
        }

        let kv_elems = num_kv_heads * max_seq * head_dim;
        let k_cache = ctx.alloc_shared(kv_elems * f32_bytes).unwrap();
        let v_cache = ctx.alloc_shared(kv_elems * f32_bytes).unwrap();

        // Encode the ENTIRE full-attention sub-graph into ONE command buffer!
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_deinterleave_q_gate_f32(
            &enc,
            (&arena, off_q_proj),
            (&arena, off_q),
            (&arena, off_gate),
            prefill_len,
            num_q_heads,
            head_dim,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&arena, off_q),
            prefill_len,
            num_q_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&arena, off_k),
            prefill_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        );
        attn.encode_kv_cache_append_f32(
            &enc,
            (&arena, off_k),
            (&arena, off_v),
            (&k_cache, 0),
            (&v_cache, 0),
            prefill_len,
            num_kv_heads,
            head_dim,
            max_seq,
            0,
        );
        attn.encode_gqa_sdpa_f32(
            &enc,
            (&arena, off_q),
            (&k_cache, 0),
            (&v_cache, 0),
            (&arena, off_sdpa),
            prefill_len,
            prefill_len,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            0,
        );
        attn.encode_sigmoid_mul_f32(
            &enc,
            (&arena, off_sdpa),
            (&arena, off_gate),
            (&arena, off_gated),
            prefill_len * num_q_heads * head_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // CPU reference for the exact same pipeline.
        let mut cpu_q = vec![0.0f32; prefill_len * num_q_heads * head_dim];
        let mut cpu_gate = vec![0.0f32; prefill_len * num_q_heads * head_dim];
        cpu_ref::deinterleave_q_gate(
            &q_proj_p,
            prefill_len,
            num_q_heads,
            head_dim,
            &mut cpu_q,
            &mut cpu_gate,
        )
        .unwrap();
        cpu_ref::partial_rope_inplace(
            &mut cpu_q,
            prefill_len,
            num_q_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        )
        .unwrap();
        let mut cpu_k = k_p.clone();
        cpu_ref::partial_rope_inplace(
            &mut cpu_k,
            prefill_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        )
        .unwrap();
        let mut cpu_kv = merlin_ops::KvLayerState::new(num_kv_heads, max_seq, head_dim);
        cpu_kv.append(&cpu_k, &v_p, prefill_len).unwrap();
        let mut cpu_sdpa = vec![0.0f32; cpu_q.len()];
        cpu_ref::gqa_sdpa(
            &cpu_q,
            &cpu_kv.k,
            &cpu_kv.v,
            prefill_len,
            prefill_len,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            0,
            &mut cpu_sdpa,
        )
        .unwrap();
        let mut cpu_gated = vec![0.0f32; cpu_sdpa.len()];
        cpu_ref::sigmoid_mul(&cpu_sdpa, &cpu_gate, &mut cpu_gated).unwrap();

        let gpu_gated = &arena.as_slice::<f32>()[off_gated / 4..(off_gated + gated_bytes) / 4];
        let err = max_abs_err(gpu_gated, &cpu_gated);
        assert!(
            err < 1e-5,
            "single-command-buffer full-attention pipeline max_err={err}"
        );
    }

    #[test]
    fn gqa_sdpa_extreme_scores_and_empty_kv_no_nan() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_len = 19usize;
        let kv_stride = 32usize;
        let scale = 1.0f32; // unscaled so dot products reach large +/- magnitudes

        // 1. Large positive and large negative scores (scores around +/-512 where exp would
        // overflow/underflow without online max-subtraction; f32 ULP at 512 is 6.1e-5).
        for (name, bias) in [("large_pos", 4.0f32), ("all_neg", -4.0f32)] {
            let q: Vec<f32> = det_vec(num_q_heads * head_dim, 1001, 0.5)
                .into_iter()
                .map(|v| v + 2.0)
                .collect();
            let k_cache: Vec<f32> = det_vec(num_kv_heads * kv_stride * head_dim, 1002, 0.5)
                .into_iter()
                .map(|v| v + bias)
                .collect();
            let v_cache = det_vec(num_kv_heads * kv_stride * head_dim, 1003, 1.5);

            let (gpu, _) = attn
                .gqa_sdpa_f32(
                    &ctx,
                    &q,
                    &k_cache,
                    &v_cache,
                    1,
                    kv_len,
                    kv_stride,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    kv_len - 1,
                )
                .unwrap();
            let mut cpu = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k_cache,
                &v_cache,
                1,
                kv_len,
                kv_stride,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
                kv_len - 1,
                &mut cpu,
            )
            .unwrap();
            let err = max_abs_err(&gpu, &cpu);
            assert!(err < 5e-5, "extreme score test {name} max_err={err}");
        }

        // 2. Degenerate max_k == 0 (kv_len == 0) must produce clean zeros and zero NaNs.
        let q = det_vec(num_q_heads * head_dim, 1004, 1.0);
        let q_buf = ctx.buffer_from_slice(&q).unwrap();
        let k_f32_buf = ctx
            .alloc_shared(num_kv_heads * kv_stride * head_dim * 4)
            .unwrap();
        let v_f32_buf = ctx
            .alloc_shared(num_kv_heads * kv_stride * head_dim * 4)
            .unwrap();
        let k_bf16_buf = ctx
            .alloc_shared(num_kv_heads * kv_stride * head_dim * 2)
            .unwrap();
        let v_bf16_buf = ctx
            .alloc_shared(num_kv_heads * kv_stride * head_dim * 2)
            .unwrap();
        let mut out_f32 = ctx.alloc_shared(q.len() * 4).unwrap();
        let mut out_bf16 = ctx.alloc_shared(q.len() * 4).unwrap();
        out_f32.as_mut_slice::<f32>().fill(f32::NAN);
        out_bf16.as_mut_slice::<f32>().fill(f32::NAN);

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_gqa_sdpa_f32(
            &enc,
            (&q_buf, 0),
            (&k_f32_buf, 0),
            (&v_f32_buf, 0),
            (&out_f32, 0),
            1,
            0,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            0.125,
            0,
        );
        attn.encode_gqa_sdpa_bf16_kv(
            &enc,
            (&q_buf, 0),
            (&k_bf16_buf, 0),
            (&v_bf16_buf, 0),
            (&out_bf16, 0),
            1,
            0,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            0.125,
            0,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        assert!(out_f32.as_slice::<f32>().iter().all(|&v| v == 0.0));
        assert!(out_bf16.as_slice::<f32>().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn single_command_buffer_bf16_kv_prefill_then_decode() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        let num_q_heads = 16usize;
        let num_kv_heads = 4usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let max_seq = 64usize;
        let rope_theta = 10_000_000.0f32;
        let scale = (head_dim as f32).powf(-0.5);

        let prefill_len = 13usize;
        let q_proj_p = det_vec(prefill_len * num_q_heads * 2 * head_dim, 1100, 1.0);
        let k_p = det_vec(prefill_len * num_kv_heads * head_dim, 1101, 1.0);
        let v_p = det_vec(prefill_len * num_kv_heads * head_dim, 1102, 1.0);

        let q_proj_d = det_vec(num_q_heads * 2 * head_dim, 1103, 1.0);
        let k_d = det_vec(num_kv_heads * head_dim, 1104, 1.0);
        let v_d = det_vec(num_kv_heads * head_dim, 1105, 1.0);

        let kv_elems = num_kv_heads * max_seq * head_dim;
        let k_cache = ctx
            .alloc_shared(kv_elems * std::mem::size_of::<bf16>())
            .unwrap();
        let v_cache = ctx
            .alloc_shared(kv_elems * std::mem::size_of::<bf16>())
            .unwrap();

        // Step 1: Prefill 13 tokens into BF16 KV cache.
        let q_proj_p_buf = ctx.buffer_from_slice(&q_proj_p).unwrap();
        let q_p_buf = ctx
            .alloc_shared(prefill_len * num_q_heads * head_dim * 4)
            .unwrap();
        let gate_p_buf = ctx
            .alloc_shared(prefill_len * num_q_heads * head_dim * 4)
            .unwrap();
        let k_p_buf = ctx.buffer_from_slice(&k_p).unwrap();
        let v_p_buf = ctx.buffer_from_slice(&v_p).unwrap();
        let sdpa_p_buf = ctx
            .alloc_shared(prefill_len * num_q_heads * head_dim * 4)
            .unwrap();
        let out_p_buf = ctx
            .alloc_shared(prefill_len * num_q_heads * head_dim * 4)
            .unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_deinterleave_q_gate_f32(
            &enc,
            (&q_proj_p_buf, 0),
            (&q_p_buf, 0),
            (&gate_p_buf, 0),
            prefill_len,
            num_q_heads,
            head_dim,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&q_p_buf, 0),
            prefill_len,
            num_q_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&k_p_buf, 0),
            prefill_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        );
        attn.encode_kv_cache_append_bf16(
            &enc,
            (&k_p_buf, 0),
            (&v_p_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            prefill_len,
            num_kv_heads,
            head_dim,
            max_seq,
            0,
        );
        attn.encode_gqa_sdpa_bf16_kv(
            &enc,
            (&q_p_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            (&sdpa_p_buf, 0),
            prefill_len,
            prefill_len,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            0,
        );
        attn.encode_sigmoid_mul_f32(
            &enc,
            (&sdpa_p_buf, 0),
            (&gate_p_buf, 0),
            (&out_p_buf, 0),
            prefill_len * num_q_heads * head_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // Step 2: Decode 1 token at position 13 into the same BF16 KV cache.
        let q_proj_d_buf = ctx.buffer_from_slice(&q_proj_d).unwrap();
        let q_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let gate_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let k_d_buf = ctx.buffer_from_slice(&k_d).unwrap();
        let v_d_buf = ctx.buffer_from_slice(&v_d).unwrap();
        let sdpa_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let out_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_deinterleave_q_gate_f32(
            &enc,
            (&q_proj_d_buf, 0),
            (&q_d_buf, 0),
            (&gate_d_buf, 0),
            1,
            num_q_heads,
            head_dim,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&q_d_buf, 0),
            1,
            num_q_heads,
            head_dim,
            rotary_dim,
            prefill_len,
            rope_theta,
        );
        attn.encode_partial_rope_f32(
            &enc,
            (&k_d_buf, 0),
            1,
            num_kv_heads,
            head_dim,
            rotary_dim,
            prefill_len,
            rope_theta,
        );
        attn.encode_kv_cache_append_bf16(
            &enc,
            (&k_d_buf, 0),
            (&v_d_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            1,
            num_kv_heads,
            head_dim,
            max_seq,
            prefill_len,
        );
        attn.encode_gqa_sdpa_bf16_kv(
            &enc,
            (&q_d_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            (&sdpa_d_buf, 0),
            1,
            prefill_len + 1,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            prefill_len,
        );
        attn.encode_sigmoid_mul_f32(
            &enc,
            (&sdpa_d_buf, 0),
            (&gate_d_buf, 0),
            (&out_d_buf, 0),
            num_q_heads * head_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // CPU reference with BF16-rounded KV cache.
        let mut cpu_kv = merlin_ops::KvLayerState::new(num_kv_heads, max_seq, head_dim);
        let mut cpu_k_p = k_p.clone();
        cpu_ref::partial_rope_inplace(
            &mut cpu_k_p,
            prefill_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            0,
            rope_theta,
        )
        .unwrap();
        let cpu_k_p_bf16: Vec<f32> = cpu_k_p
            .iter()
            .map(|&x| bf16::from_f32(x).to_f32())
            .collect();
        let cpu_v_p_bf16: Vec<f32> = v_p.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        cpu_kv
            .append(&cpu_k_p_bf16, &cpu_v_p_bf16, prefill_len)
            .unwrap();

        let mut cpu_q_d = vec![0.0f32; num_q_heads * head_dim];
        let mut cpu_gate_d = vec![0.0f32; num_q_heads * head_dim];
        cpu_ref::deinterleave_q_gate(
            &q_proj_d,
            1,
            num_q_heads,
            head_dim,
            &mut cpu_q_d,
            &mut cpu_gate_d,
        )
        .unwrap();
        cpu_ref::partial_rope_inplace(
            &mut cpu_q_d,
            1,
            num_q_heads,
            head_dim,
            rotary_dim,
            prefill_len,
            rope_theta,
        )
        .unwrap();
        let mut cpu_k_d = k_d.clone();
        cpu_ref::partial_rope_inplace(
            &mut cpu_k_d,
            1,
            num_kv_heads,
            head_dim,
            rotary_dim,
            prefill_len,
            rope_theta,
        )
        .unwrap();
        let cpu_k_d_bf16: Vec<f32> = cpu_k_d
            .iter()
            .map(|&x| bf16::from_f32(x).to_f32())
            .collect();
        let cpu_v_d_bf16: Vec<f32> = v_d.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        cpu_kv.append(&cpu_k_d_bf16, &cpu_v_d_bf16, 1).unwrap();

        let mut cpu_sdpa_d = vec![0.0f32; cpu_q_d.len()];
        cpu_ref::gqa_sdpa(
            &cpu_q_d,
            &cpu_kv.k,
            &cpu_kv.v,
            1,
            prefill_len + 1,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            prefill_len,
            &mut cpu_sdpa_d,
        )
        .unwrap();
        let mut cpu_out_d = vec![0.0f32; cpu_sdpa_d.len()];
        cpu_ref::sigmoid_mul(&cpu_sdpa_d, &cpu_gate_d, &mut cpu_out_d).unwrap();

        let err_decode = max_abs_err(out_d_buf.as_slice::<f32>(), &cpu_out_d);
        assert!(
            err_decode < 1e-5,
            "BF16 KV prefill+decode max_err={err_decode}"
        );
    }

    fn max_bf16_ulp_diff(a: &[bf16], b: &[bf16]) -> u16 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                assert!(
                    x.to_f32().is_finite() && y.to_f32().is_finite(),
                    "non-finite bf16: {} vs {}",
                    x.to_f32(),
                    y.to_f32()
                );
                let xb = x.to_bits();
                let yb = y.to_bits();
                if x.to_f32() == 0.0 && y.to_f32() == 0.0 {
                    return 0u16;
                }
                let to_ordered = |bits: u16| -> i32 {
                    if (bits & 0x8000) != 0 {
                        -((bits & 0x7FFF) as i32)
                    } else {
                        bits as i32
                    }
                };
                (to_ordered(xb) - to_ordered(yb)).unsigned_abs() as u16
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn deinterleave_qnorm_rope_f32_matches_cpu_ref_tiny_qwen35_and_262k() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            seq_len: usize,
            num_q_heads: usize,
            head_dim: usize,
            rotary_dim: usize,
            start_pos: usize,
            rope_theta: f32,
            eps: f32,
            add_one: bool,
        }

        let cases = [
            Case {
                name: "tiny_decode_add0",
                seq_len: 1,
                num_q_heads: 4,
                head_dim: 32,
                rotary_dim: 8,
                start_pos: 0,
                rope_theta: 10_000.0,
                eps: 1e-6,
                add_one: false,
            },
            Case {
                name: "tiny_prefill_add1",
                seq_len: 5,
                num_q_heads: 4,
                head_dim: 32,
                rotary_dim: 8,
                start_pos: 7,
                rope_theta: 10_000.0,
                eps: 1e-6,
                add_one: true,
            },
            Case {
                name: "tiny_262k",
                seq_len: 3,
                num_q_heads: 4,
                head_dim: 32,
                rotary_dim: 8,
                start_pos: 262_140,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: true,
            },
            Case {
                name: "odd_d48_rot16",
                seq_len: 3,
                num_q_heads: 6,
                head_dim: 48,
                rotary_dim: 16,
                start_pos: 19,
                rope_theta: 10_000.0,
                eps: 1e-5,
                add_one: false,
            },
            Case {
                name: "odd_d48_rot48_multichunk_shuffle",
                seq_len: 2,
                num_q_heads: 6,
                head_dim: 48,
                rotary_dim: 48,
                start_pos: 123,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: true,
            },
            Case {
                name: "odd_d50_rot10",
                seq_len: 2,
                num_q_heads: 4,
                head_dim: 50,
                rotary_dim: 10,
                start_pos: 262_140,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: false,
            },
            Case {
                name: "nope_rot0",
                seq_len: 2,
                num_q_heads: 4,
                head_dim: 64,
                rotary_dim: 0,
                start_pos: 50,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: false,
            },
            Case {
                name: "qwen35_decode_pos0",
                seq_len: 1,
                num_q_heads: 16,
                head_dim: 256,
                rotary_dim: 64,
                start_pos: 0,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: false,
            },
            Case {
                name: "qwen35_decode_pos137_add1",
                seq_len: 1,
                num_q_heads: 16,
                head_dim: 256,
                rotary_dim: 64,
                start_pos: 137,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: true,
            },
            Case {
                name: "qwen35_decode_262k",
                seq_len: 1,
                num_q_heads: 16,
                head_dim: 256,
                rotary_dim: 64,
                start_pos: 262_140,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: true,
            },
            Case {
                name: "qwen35_prefill13_262k",
                seq_len: 13,
                num_q_heads: 16,
                head_dim: 256,
                rotary_dim: 64,
                start_pos: 262_140,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: false,
            },
            Case {
                name: "full_rope_d256_rot256_262k",
                seq_len: 1,
                num_q_heads: 8,
                head_dim: 256,
                rotary_dim: 256,
                start_pos: 262_140,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                add_one: false,
            },
        ];

        for (idx, c) in cases.iter().enumerate() {
            let q_proj = det_vec(
                c.seq_len * c.num_q_heads * 2 * c.head_dim,
                1200 + idx as u64,
                2.5,
            );
            let q_norm_w = det_vec(c.head_dim, 1300 + idx as u64, 0.5);

            let (gpu_q, gpu_gate, _) = attn
                .deinterleave_qnorm_rope_f32(
                    &ctx,
                    &q_proj,
                    &q_norm_w,
                    c.seq_len,
                    c.num_q_heads,
                    c.head_dim,
                    c.rotary_dim,
                    c.start_pos,
                    c.rope_theta,
                    c.eps,
                    c.add_one,
                )
                .unwrap();

            let total_heads = c.seq_len * c.num_q_heads;
            let mut cpu_q_raw = vec![0.0f32; total_heads * c.head_dim];
            let mut cpu_gate = vec![0.0f32; total_heads * c.head_dim];
            cpu_ref::deinterleave_q_gate(
                &q_proj,
                c.seq_len,
                c.num_q_heads,
                c.head_dim,
                &mut cpu_q_raw,
                &mut cpu_gate,
            )
            .unwrap();
            let mut cpu_q = vec![0.0f32; total_heads * c.head_dim];
            cpu_ref::rmsnorm(
                &cpu_q_raw,
                &q_norm_w,
                total_heads,
                c.head_dim,
                c.eps,
                c.add_one,
                &mut cpu_q,
            )
            .unwrap();
            cpu_ref::partial_rope_inplace(
                &mut cpu_q,
                c.seq_len,
                c.num_q_heads,
                c.head_dim,
                c.rotary_dim,
                c.start_pos,
                c.rope_theta,
            )
            .unwrap();

            assert_eq!(gpu_gate, cpu_gate, "gate mismatch in {}", c.name);
            let err = max_abs_err(&gpu_q, &cpu_q);
            assert!(
                err < 1e-5,
                "deinterleave_qnorm_rope_f32 {} max_err={err}",
                c.name
            );
        }
    }

    #[test]
    fn knorm_rope_kv_append_f32_and_bf16_match_cpu_ref_tiny_qwen35_and_262k() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        #[derive(Clone, Copy)]
        struct Suite {
            name: &'static str,
            num_kv_heads: usize,
            head_dim: usize,
            rotary_dim: usize,
            max_seq: usize,
            base_pos: usize,
            base_cache_offset: usize,
            rope_theta: f32,
            add_one: bool,
            steps: &'static [usize],
        }

        let suites = [
            Suite {
                name: "tiny_multistep_add0",
                num_kv_heads: 2,
                head_dim: 32,
                rotary_dim: 8,
                max_seq: 24,
                base_pos: 0,
                base_cache_offset: 0,
                rope_theta: 10_000.0,
                add_one: false,
                steps: &[5, 1, 3, 1],
            },
            Suite {
                name: "tiny_262k_add1",
                num_kv_heads: 2,
                head_dim: 32,
                rotary_dim: 8,
                max_seq: 16,
                base_pos: 262_140,
                base_cache_offset: 3,
                rope_theta: 10_000_000.0,
                add_one: true,
                steps: &[4, 1, 2],
            },
            Suite {
                name: "odd_d48_rot48",
                num_kv_heads: 2,
                head_dim: 48,
                rotary_dim: 48,
                max_seq: 16,
                base_pos: 19,
                base_cache_offset: 2,
                rope_theta: 10_000_000.0,
                add_one: true,
                steps: &[3, 1],
            },
            Suite {
                name: "qwen35_multistep",
                num_kv_heads: 4,
                head_dim: 256,
                rotary_dim: 64,
                max_seq: 64,
                base_pos: 0,
                base_cache_offset: 0,
                rope_theta: 10_000_000.0,
                add_one: false,
                steps: &[13, 1, 1, 7],
            },
            Suite {
                name: "qwen35_262k_add1",
                num_kv_heads: 4,
                head_dim: 256,
                rotary_dim: 64,
                max_seq: 32,
                base_pos: 262_140,
                base_cache_offset: 17,
                rope_theta: 10_000_000.0,
                add_one: true,
                steps: &[1, 3, 1],
            },
        ];

        let eps = 1e-6f32;
        for (s_idx, s) in suites.iter().enumerate() {
            let k_norm_w = det_vec(s.head_dim, 1400 + s_idx as u64, 0.5);
            let cache_elems = s.num_kv_heads * s.max_seq * s.head_dim;
            let mut gpu_k_f32 = vec![0.0f32; cache_elems];
            let mut gpu_v_f32 = vec![0.0f32; cache_elems];
            let mut gpu_k_bf16 = vec![bf16::from_f32(0.0); cache_elems];
            let mut gpu_v_bf16 = vec![bf16::from_f32(0.0); cache_elems];
            let mut cpu_k_cache = vec![0.0f32; cache_elems];
            let mut cpu_v_cache = vec![0.0f32; cache_elems];

            let mut cache_off = s.base_cache_offset;
            let mut rope_pos = s.base_pos;
            for (step_idx, &seq_len) in s.steps.iter().enumerate() {
                let in_elems = seq_len * s.num_kv_heads * s.head_dim;
                let k_in = det_vec(in_elems, 1500 + (s_idx * 16 + step_idx) as u64, 2.5);
                let v_in = det_vec(in_elems, 1600 + (s_idx * 16 + step_idx) as u64, 2.5);

                attn.knorm_rope_kv_append_f32(
                    &ctx,
                    &k_in,
                    &v_in,
                    &k_norm_w,
                    &mut gpu_k_f32,
                    &mut gpu_v_f32,
                    seq_len,
                    s.num_kv_heads,
                    s.head_dim,
                    s.rotary_dim,
                    s.max_seq,
                    cache_off,
                    rope_pos,
                    s.rope_theta,
                    eps,
                    s.add_one,
                )
                .unwrap();

                attn.knorm_rope_kv_append_bf16(
                    &ctx,
                    &k_in,
                    &v_in,
                    &k_norm_w,
                    &mut gpu_k_bf16,
                    &mut gpu_v_bf16,
                    seq_len,
                    s.num_kv_heads,
                    s.head_dim,
                    s.rotary_dim,
                    s.max_seq,
                    cache_off,
                    rope_pos,
                    s.rope_theta,
                    eps,
                    s.add_one,
                )
                .unwrap();

                // CPU f64 reference: rmsnorm -> partial_rope -> head-major scatter.
                let mut cpu_k = vec![0.0f32; in_elems];
                cpu_ref::rmsnorm(
                    &k_in,
                    &k_norm_w,
                    seq_len * s.num_kv_heads,
                    s.head_dim,
                    eps,
                    s.add_one,
                    &mut cpu_k,
                )
                .unwrap();
                cpu_ref::partial_rope_inplace(
                    &mut cpu_k,
                    seq_len,
                    s.num_kv_heads,
                    s.head_dim,
                    s.rotary_dim,
                    rope_pos,
                    s.rope_theta,
                )
                .unwrap();
                for t in 0..seq_len {
                    for h in 0..s.num_kv_heads {
                        let src = (t * s.num_kv_heads + h) * s.head_dim;
                        let dst = (h * s.max_seq + cache_off + t) * s.head_dim;
                        cpu_k_cache[dst..dst + s.head_dim]
                            .copy_from_slice(&cpu_k[src..src + s.head_dim]);
                        cpu_v_cache[dst..dst + s.head_dim]
                            .copy_from_slice(&v_in[src..src + s.head_dim]);
                    }
                }

                let err_k_f32 = max_abs_err(&gpu_k_f32, &cpu_k_cache);
                assert!(
                    err_k_f32 < 1e-5,
                    "knorm_rope_kv_append_f32 {} step {step_idx} K max_err={err_k_f32}",
                    s.name
                );
                assert_eq!(
                    gpu_v_f32, cpu_v_cache,
                    "knorm_rope_kv_append_f32 {} step {step_idx} V mismatch",
                    s.name
                );

                // BF16 V must be bit-exact; BF16 K must match GPU-F32->BF16 bit-exact and CPU-F64->BF16 within 1 BF16 ULP.
                let cpu_v_bf16: Vec<bf16> =
                    cpu_v_cache.iter().map(|&x| bf16::from_f32(x)).collect();
                assert_eq!(
                    gpu_v_bf16, cpu_v_bf16,
                    "knorm_rope_kv_append_bf16 {} step {step_idx} V mismatch",
                    s.name
                );
                let gpu_f32_as_bf16: Vec<bf16> =
                    gpu_k_f32.iter().map(|&x| bf16::from_f32(x)).collect();
                assert_eq!(
                    gpu_k_bf16, gpu_f32_as_bf16,
                    "knorm_rope_kv_append_bf16 {} step {step_idx} K differs from f32->bf16",
                    s.name
                );
                let cpu_k_bf16: Vec<bf16> =
                    cpu_k_cache.iter().map(|&x| bf16::from_f32(x)).collect();
                let max_ulp = max_bf16_ulp_diff(&gpu_k_bf16, &cpu_k_bf16);
                assert!(
                    max_ulp <= 1,
                    "knorm_rope_kv_append_bf16 {} step {step_idx} K max_bf16_ulp={max_ulp}",
                    s.name
                );

                cache_off += seq_len;
                rope_pos += seq_len;
            }
        }
    }

    #[test]
    fn gqa_sdpa_vectorized_odd_dims_and_unaligned_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        // Cover scalar fallback (D=50), 1-chunk vec4 (D=64), 2-chunk partial vec4 (D=192).
        for (idx, (q_len, kv_len, kv_stride, hq, hkv, d, causal_off)) in [
            (3usize, 29usize, 32usize, 6usize, 2usize, 50usize, 26usize),
            (4, 37, 64, 8, 2, 64, 33),
            (2, 41, 64, 8, 4, 192, 39),
        ]
        .into_iter()
        .enumerate()
        {
            let scale = (d as f32).powf(-0.5);
            let q = det_vec(q_len * hq * d, 1700 + idx as u64, 1.0);
            let k = det_vec(hkv * kv_stride * d, 1800 + idx as u64, 1.0);
            let v = det_vec(hkv * kv_stride * d, 1900 + idx as u64, 1.0);

            let (gpu_f32, _) = attn
                .gqa_sdpa_f32(
                    &ctx, &q, &k, &v, q_len, kv_len, kv_stride, hq, hkv, d, scale, causal_off,
                )
                .unwrap();
            let mut cpu_f32 = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k,
                &v,
                q_len,
                kv_len,
                kv_stride,
                hq,
                hkv,
                d,
                scale,
                causal_off,
                &mut cpu_f32,
            )
            .unwrap();
            let err_f32 = max_abs_err(&gpu_f32, &cpu_f32);
            assert!(err_f32 < 1e-5, "gqa_sdpa_f32 d={d} max_err={err_f32}");

            let k_bf16: Vec<bf16> = k.iter().map(|&x| bf16::from_f32(x)).collect();
            let v_bf16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            let k_round: Vec<f32> = k_bf16.iter().map(|&x| x.to_f32()).collect();
            let v_round: Vec<f32> = v_bf16.iter().map(|&x| x.to_f32()).collect();
            let (gpu_bf16, _) = attn
                .gqa_sdpa_bf16_kv(
                    &ctx, &q, &k_bf16, &v_bf16, q_len, kv_len, kv_stride, hq, hkv, d, scale,
                    causal_off,
                )
                .unwrap();
            let mut cpu_bf16 = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k_round,
                &v_round,
                q_len,
                kv_len,
                kv_stride,
                hq,
                hkv,
                d,
                scale,
                causal_off,
                &mut cpu_bf16,
            )
            .unwrap();
            let err_bf16 = max_abs_err(&gpu_bf16, &cpu_bf16);
            assert!(err_bf16 < 1e-5, "gqa_sdpa_bf16_kv d={d} max_err={err_bf16}");
        }

        // Verify unaligned buffer offsets (4B offset for f32, 4B offset for bf16 -> not 16B/8B aligned)
        // safely trigger scalar fallback without faulting or drifting.
        let (hq, hkv, d, kv_len, kv_stride) = (4usize, 2usize, 64usize, 17usize, 32usize);
        let scale = (d as f32).powf(-0.5);
        let q = det_vec(hq * d, 1950, 1.0);
        let k = det_vec(hkv * kv_stride * d, 1951, 1.0);
        let v = det_vec(hkv * kv_stride * d, 1952, 1.0);
        let k_bf16: Vec<bf16> = k.iter().map(|&x| bf16::from_f32(x)).collect();
        let v_bf16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
        let k_round: Vec<f32> = k_bf16.iter().map(|&x| x.to_f32()).collect();
        let v_round: Vec<f32> = v_bf16.iter().map(|&x| x.to_f32()).collect();

        // Prefix 1 dummy f32 (4 bytes) so offsets are 4B-aligned but NOT 8B/16B-aligned.
        let mut q_pad = vec![0.0f32; 1 + q.len()];
        q_pad[1..].copy_from_slice(&q);
        let mut k_f32_pad = vec![0.0f32; 1 + k.len()];
        k_f32_pad[1..].copy_from_slice(&k);
        let mut v_f32_pad = vec![0.0f32; 1 + v.len()];
        v_f32_pad[1..].copy_from_slice(&v);
        let mut k_bf16_pad = vec![bf16::from_f32(0.0); 2 + k_bf16.len()];
        k_bf16_pad[2..].copy_from_slice(&k_bf16);
        let mut v_bf16_pad = vec![bf16::from_f32(0.0); 2 + v_bf16.len()];
        v_bf16_pad[2..].copy_from_slice(&v_bf16);

        let q_buf = ctx.buffer_from_slice(&q_pad).unwrap();
        let kf_buf = ctx.buffer_from_slice(&k_f32_pad).unwrap();
        let vf_buf = ctx.buffer_from_slice(&v_f32_pad).unwrap();
        let kb_buf = ctx.buffer_from_slice(&k_bf16_pad).unwrap();
        let vb_buf = ctx.buffer_from_slice(&v_bf16_pad).unwrap();
        let out_f = ctx.alloc_shared((1 + q.len()) * 4).unwrap();
        let out_b = ctx.alloc_shared((1 + q.len()) * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_gqa_sdpa_f32(
            &enc,
            (&q_buf, 4),
            (&kf_buf, 4),
            (&vf_buf, 4),
            (&out_f, 4),
            1,
            kv_len,
            kv_stride,
            hq,
            hkv,
            d,
            scale,
            kv_len - 1,
        );
        attn.encode_gqa_sdpa_bf16_kv(
            &enc,
            (&q_buf, 4),
            (&kb_buf, 4),
            (&vb_buf, 4),
            (&out_b, 4),
            1,
            kv_len,
            kv_stride,
            hq,
            hkv,
            d,
            scale,
            kv_len - 1,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_f = vec![0.0f32; q.len()];
        cpu_ref::gqa_sdpa(
            &q,
            &k,
            &v,
            1,
            kv_len,
            kv_stride,
            hq,
            hkv,
            d,
            scale,
            kv_len - 1,
            &mut cpu_f,
        )
        .unwrap();
        let mut cpu_b = vec![0.0f32; q.len()];
        cpu_ref::gqa_sdpa(
            &q,
            &k_round,
            &v_round,
            1,
            kv_len,
            kv_stride,
            hq,
            hkv,
            d,
            scale,
            kv_len - 1,
            &mut cpu_b,
        )
        .unwrap();
        assert!(max_abs_err(&out_f.as_slice::<f32>()[1..], &cpu_f) < 1e-5);
        assert!(max_abs_err(&out_b.as_slice::<f32>()[1..], &cpu_b) < 1e-5);
    }

    #[test]
    fn gqa_sdpa_bf16_kv_split_and_auto_match_cpu_ref_long_context() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            kv_len: usize,
            kv_stride: usize,
            num_q_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            causal_offset: usize,
            explicit_splits: usize,
        }

        let cases = [
            // Tiny shapes (including empty-split edge cases where num_splits > kv_len!)
            Case {
                name: "tiny_kv1_splits8",
                kv_len: 1,
                kv_stride: 16,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 0,
                explicit_splits: 8,
            },
            Case {
                name: "tiny_kv5_splits8",
                kv_len: 5,
                kv_stride: 16,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 4,
                explicit_splits: 8,
            },
            Case {
                name: "tiny_kv512",
                kv_len: 512,
                kv_stride: 512,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 511,
                explicit_splits: 8,
            },
            Case {
                name: "tiny_kv1024",
                kv_len: 1024,
                kv_stride: 1024,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                causal_offset: 1023,
                explicit_splits: 16,
            },
            // Real Qwen3.5 shapes (H_q=16, H_kv=4, D=256)
            Case {
                name: "qwen35_kv5_splits4",
                kv_len: 5,
                kv_stride: 64,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 4,
                explicit_splits: 4,
            },
            Case {
                name: "qwen35_kv512_causal_subset",
                kv_len: 512,
                kv_stride: 512,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 300,
                explicit_splits: 4,
            },
            Case {
                name: "qwen35_kv512",
                kv_len: 512,
                kv_stride: 512,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 511,
                explicit_splits: 4,
            },
            Case {
                name: "qwen35_kv1024",
                kv_len: 1024,
                kv_stride: 1024,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 1023,
                explicit_splits: 8,
            },
            Case {
                name: "qwen35_kv4096",
                kv_len: 4096,
                kv_stride: 4096,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 4095,
                explicit_splits: 32,
            },
            Case {
                name: "qwen35_kv8192_gqa4_dram_path",
                kv_len: 8192,
                kv_stride: 8192,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                causal_offset: 8191,
                explicit_splits: 32,
            },
        ];

        let scratch_qwen = SdpaSplitScratch::new(&ctx, 16, 256).unwrap();

        for (idx, c) in cases.iter().enumerate() {
            let scale = (c.head_dim as f32).powf(-0.5);
            let q = det_vec(c.num_q_heads * c.head_dim, 2000 + idx as u64, 1.0);
            let k_f32 = det_vec(
                c.num_kv_heads * c.kv_stride * c.head_dim,
                2100 + idx as u64,
                1.0,
            );
            let v_f32 = det_vec(
                c.num_kv_heads * c.kv_stride * c.head_dim,
                2200 + idx as u64,
                1.0,
            );
            let k_bf16: Vec<bf16> = k_f32.iter().map(|&x| bf16::from_f32(x)).collect();
            let v_bf16: Vec<bf16> = v_f32.iter().map(|&x| bf16::from_f32(x)).collect();
            let k_round: Vec<f32> = k_bf16.iter().map(|&x| x.to_f32()).collect();
            let v_round: Vec<f32> = v_bf16.iter().map(|&x| x.to_f32()).collect();

            let (gpu_split, _) = attn
                .gqa_sdpa_bf16_kv_split(
                    &ctx,
                    &q,
                    &k_bf16,
                    &v_bf16,
                    c.kv_len,
                    c.kv_stride,
                    c.num_q_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    scale,
                    c.causal_offset,
                    c.explicit_splits,
                )
                .unwrap();

            let (gpu_auto, _) = attn
                .gqa_sdpa_bf16_kv_auto(
                    &ctx,
                    &q,
                    &k_bf16,
                    &v_bf16,
                    Some(&scratch_qwen),
                    1,
                    c.kv_len,
                    c.kv_stride,
                    c.num_q_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    scale,
                    c.causal_offset,
                )
                .unwrap();

            let mut cpu_ref_out = vec![0.0f32; q.len()];
            cpu_ref::gqa_sdpa(
                &q,
                &k_round,
                &v_round,
                1,
                c.kv_len,
                c.kv_stride,
                c.num_q_heads,
                c.num_kv_heads,
                c.head_dim,
                scale,
                c.causal_offset,
                &mut cpu_ref_out,
            )
            .unwrap();

            let err_split = max_abs_err(&gpu_split, &cpu_ref_out);
            let err_auto = max_abs_err(&gpu_auto, &cpu_ref_out);
            assert!(
                err_split < 1e-5,
                "gqa_sdpa_bf16_kv_split {} max_err={err_split}",
                c.name
            );
            assert!(
                err_auto < 1e-5,
                "gqa_sdpa_bf16_kv_auto {} max_err={err_auto}",
                c.name
            );
        }

        // Verify empty KV (kv_len == 0) produces clean zeros and zero NaNs in 2-pass FlashDecoding.
        let q = det_vec(16 * 256, 2300, 1.0);
        let q_buf = ctx.buffer_from_slice(&q).unwrap();
        let k_buf = ctx.alloc_shared(4 * 16 * 256 * 2).unwrap();
        let v_buf = ctx.alloc_shared(4 * 16 * 256 * 2).unwrap();
        let mut out_buf = ctx.alloc_shared(q.len() * 4).unwrap();
        out_buf.as_mut_slice::<f32>().fill(f32::NAN);

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_gqa_sdpa_bf16_kv_split(
            &enc,
            (&q_buf, 0),
            (&k_buf, 0),
            (&v_buf, 0),
            (&out_buf, 0),
            &scratch_qwen,
            0,
            16,
            16,
            4,
            256,
            0.0625,
            0,
            8,
        );
        enc.end();
        batch.commit_and_wait().unwrap();
        assert!(out_buf.as_slice::<f32>().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sigmoid_mul_f32_unaligned_and_all_tail_remainders() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        for &count in &[
            1usize, 2, 3, 4, 5, 63, 64, 65, 257, 4096, 4097, 4098, 4099, 8195,
        ] {
            let x = det_vec(count, 2400 + count as u64, 3.0);
            let gate = det_vec(count, 2500 + count as u64, 15.0);
            let (gpu, _) = attn.sigmoid_mul_f32(&ctx, &x, &gate).unwrap();
            let mut cpu = vec![0.0f32; count];
            cpu_ref::sigmoid_mul(&x, &gate, &mut cpu).unwrap();
            let err = max_abs_err(&gpu, &cpu);
            assert!(err < 1e-6, "sigmoid_mul_f32 count={count} max_err={err}");
        }

        // Unaligned 4-byte offset inside an arena buffer (tests scalar fallback).
        let count = 131usize;
        let x = det_vec(count, 2600, 2.0);
        let gate = det_vec(count, 2601, 8.0);
        let mut x_pad = vec![0.0f32; 1 + count];
        let mut g_pad = vec![0.0f32; 1 + count];
        x_pad[1..].copy_from_slice(&x);
        g_pad[1..].copy_from_slice(&gate);
        let x_buf = ctx.buffer_from_slice(&x_pad).unwrap();
        let g_buf = ctx.buffer_from_slice(&g_pad).unwrap();
        let out_buf = ctx.alloc_shared((1 + count) * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_sigmoid_mul_f32(&enc, (&x_buf, 4), (&g_buf, 4), (&out_buf, 4), count);
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu = vec![0.0f32; count];
        cpu_ref::sigmoid_mul(&x, &gate, &mut cpu).unwrap();
        assert!(max_abs_err(&out_buf.as_slice::<f32>()[1..], &cpu) < 1e-6);
    }

    #[test]
    fn single_command_buffer_fused_full_attention_pipeline() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        // Qwen3.5 full-attention geometry: prefill 512 tokens, then decode token 512
        // (kv_len=513 triggers 2-pass FlashDecoding inside the same fused command buffer!).
        let num_q_heads = 16usize;
        let num_kv_heads = 4usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let max_seq = 544usize;
        let rope_theta = 10_000_000.0f32;
        let eps = 1e-6f32;
        let scale = (head_dim as f32).powf(-0.5);

        let q_norm_w = det_vec(head_dim, 2700, 0.4);
        let k_norm_w = det_vec(head_dim, 2701, 0.4);
        let q_norm_buf = ctx.buffer_from_slice(&q_norm_w).unwrap();
        let k_norm_buf = ctx.buffer_from_slice(&k_norm_w).unwrap();
        let scratch = SdpaSplitScratch::new(&ctx, num_q_heads, head_dim).unwrap();

        // Populate initial 512 BF16 KV tokens so decode step runs at kv_len = 513.
        let prefix_len = 512usize;
        let k_pref_raw = det_vec(prefix_len * num_kv_heads * head_dim, 2702, 1.0);
        let v_pref_raw = det_vec(prefix_len * num_kv_heads * head_dim, 2703, 1.0);
        let k_pref_buf = ctx.buffer_from_slice(&k_pref_raw).unwrap();
        let v_pref_buf = ctx.buffer_from_slice(&v_pref_raw).unwrap();

        let kv_elems = num_kv_heads * max_seq * head_dim;
        let k_cache = ctx
            .alloc_shared(kv_elems * std::mem::size_of::<bf16>())
            .unwrap();
        let v_cache = ctx
            .alloc_shared(kv_elems * std::mem::size_of::<bf16>())
            .unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_knorm_rope_kv_append_bf16(
            &enc,
            (&k_pref_buf, 0),
            (&v_pref_buf, 0),
            (&k_norm_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            prefix_len,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            0,
            0,
            rope_theta,
            eps,
            true,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // Fused single-command-buffer decode step at position 512 (4 dispatches total:
        // deinterleave_qnorm_rope -> knorm_rope_kv_append_bf16 -> 2-pass SDPA -> sigmoid_mul).
        let q_proj_d = det_vec(num_q_heads * 2 * head_dim, 2710, 1.5);
        let k_d = det_vec(num_kv_heads * head_dim, 2711, 1.5);
        let v_d = det_vec(num_kv_heads * head_dim, 2712, 1.5);
        let q_proj_buf = ctx.buffer_from_slice(&q_proj_d).unwrap();
        let k_d_buf = ctx.buffer_from_slice(&k_d).unwrap();
        let v_d_buf = ctx.buffer_from_slice(&v_d).unwrap();
        let q_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let gate_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let sdpa_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();
        let out_d_buf = ctx.alloc_shared(num_q_heads * head_dim * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        attn.encode_deinterleave_qnorm_rope_f32(
            &enc,
            (&q_proj_buf, 0),
            (&q_norm_buf, 0),
            (&q_d_buf, 0),
            (&gate_d_buf, 0),
            1,
            num_q_heads,
            head_dim,
            rotary_dim,
            prefix_len,
            rope_theta,
            eps,
            true,
        );
        attn.encode_knorm_rope_kv_append_bf16(
            &enc,
            (&k_d_buf, 0),
            (&v_d_buf, 0),
            (&k_norm_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            1,
            num_kv_heads,
            head_dim,
            rotary_dim,
            max_seq,
            prefix_len,
            prefix_len,
            rope_theta,
            eps,
            true,
        );
        attn.encode_gqa_sdpa_bf16_kv_auto(
            &enc,
            (&q_d_buf, 0),
            (&k_cache, 0),
            (&v_cache, 0),
            (&sdpa_d_buf, 0),
            Some(&scratch),
            1,
            prefix_len + 1,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            prefix_len,
        );
        attn.encode_sigmoid_mul_f32(
            &enc,
            (&sdpa_d_buf, 0),
            (&gate_d_buf, 0),
            (&out_d_buf, 0),
            num_q_heads * head_dim,
        );
        enc.end();
        batch.commit_and_wait().unwrap();

        // CPU reference using the BF16 KV cache contents produced by GPU (for exact SDPA parity)
        // plus independent CPU Q deinterleave -> rmsnorm -> partial_rope -> SDPA -> sigmoid_mul.
        let mut cpu_q_raw = vec![0.0f32; num_q_heads * head_dim];
        let mut cpu_gate = vec![0.0f32; num_q_heads * head_dim];
        cpu_ref::deinterleave_q_gate(
            &q_proj_d,
            1,
            num_q_heads,
            head_dim,
            &mut cpu_q_raw,
            &mut cpu_gate,
        )
        .unwrap();
        let mut cpu_q = vec![0.0f32; num_q_heads * head_dim];
        cpu_ref::rmsnorm(
            &cpu_q_raw,
            &q_norm_w,
            num_q_heads,
            head_dim,
            eps,
            true,
            &mut cpu_q,
        )
        .unwrap();
        cpu_ref::partial_rope_inplace(
            &mut cpu_q,
            1,
            num_q_heads,
            head_dim,
            rotary_dim,
            prefix_len,
            rope_theta,
        )
        .unwrap();

        let k_cache_f32: Vec<f32> = k_cache
            .as_slice::<bf16>()
            .iter()
            .map(|&x| x.to_f32())
            .collect();
        let v_cache_f32: Vec<f32> = v_cache
            .as_slice::<bf16>()
            .iter()
            .map(|&x| x.to_f32())
            .collect();
        let mut cpu_sdpa = vec![0.0f32; cpu_q.len()];
        cpu_ref::gqa_sdpa(
            &cpu_q,
            &k_cache_f32,
            &v_cache_f32,
            1,
            prefix_len + 1,
            max_seq,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            prefix_len,
            &mut cpu_sdpa,
        )
        .unwrap();
        let mut cpu_out = vec![0.0f32; cpu_sdpa.len()];
        cpu_ref::sigmoid_mul(&cpu_sdpa, &cpu_gate, &mut cpu_out).unwrap();

        let err = max_abs_err(out_d_buf.as_slice::<f32>(), &cpu_out);
        assert!(
            err < 1e-5,
            "single-command-buffer fused attention pipeline max_err={err}"
        );
    }

    #[test]
    #[ignore = "microbenchmark; run with -- --ignored --nocapture"]
    fn bench_m15_attention_fusions_and_flash_decoding() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let attn = AttentionPipelines::new(&ctx).expect("AttentionPipelines init failed");

        let num_q_heads = 16usize;
        let num_kv_heads = 4usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let rope_theta = 10_000_000.0f32;
        let eps = 1e-6f32;
        let scale = (head_dim as f32).powf(-0.5);
        let iters = 11usize;

        let median_us = |samples: &mut [f64]| -> f64 {
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2] * 1e3
        };

        // Allocate KV cache up front and run GPU warmup so M4 Max DVFS clocks reach
        // steady-state frequency (matching an active 32-layer decode token).
        let max_kv = 16384usize;
        let q_sdpa = ctx
            .buffer_from_slice(&det_vec(num_q_heads * head_dim, 3010, 1.0))
            .unwrap();
        let sdpa_out = ctx.alloc_private(num_q_heads * head_dim * 4).unwrap();
        let scratch = SdpaSplitScratch::new(&ctx, num_q_heads, head_dim).unwrap();
        // Fill KV cache with high-entropy non-NaN BF16 values to prevent DRAM compression skew.
        let kv_elems = num_kv_heads * max_kv * head_dim;
        let mut k_host = vec![bf16::from_f32(0.0); kv_elems];
        let mut v_host = vec![bf16::from_f32(0.0); kv_elems];
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        for slot in k_host.iter_mut().chain(v_host.iter_mut()) {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let bits =
                ((z as u16) & 0x807F) | (0x3B80u16.wrapping_add((((z >> 7) as u16) & 0x07) << 7));
            *slot = bf16::from_bits(bits);
        }
        let k_cache = ctx.upload_private(&k_host).unwrap();
        let v_cache = ctx.upload_private(&v_host).unwrap();

        for _ in 0..8 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            attn.encode_gqa_sdpa_bf16_kv_auto(
                &enc,
                (&q_sdpa, 0),
                (&k_cache, 0),
                (&v_cache, 0),
                (&sdpa_out, 0),
                Some(&scratch),
                1,
                max_kv,
                max_kv,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
                max_kv - 1,
            );
            enc.end();
            batch.commit_and_wait().unwrap();
        }

        // 1. Q-path decode (seq=1): 3 unfused dispatches vs 1 fused dispatch (batched 8 layers x 8 reps)
        let q_proj = ctx
            .buffer_from_slice(&det_vec(num_q_heads * 2 * head_dim, 3001, 1.0))
            .unwrap();
        let q_norm_w = ctx
            .buffer_from_slice(&det_vec(head_dim, 3002, 0.5))
            .unwrap();
        let q_raw = ctx.alloc_private(num_q_heads * head_dim * 4).unwrap();
        let q_out = ctx.alloc_private(num_q_heads * head_dim * 4).unwrap();
        let gate_out = ctx.alloc_private(num_q_heads * head_dim * 4).unwrap();

        let reps = 8usize;
        let run_q_unfused = || -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..(8 * reps) {
                attn.encode_deinterleave_q_gate_f32(
                    &enc,
                    (&q_proj, 0),
                    (&q_raw, 0),
                    (&gate_out, 0),
                    1,
                    num_q_heads,
                    head_dim,
                );
                ctx.encode_rmsnorm_f32(
                    &enc,
                    &q_raw,
                    0,
                    &q_norm_w,
                    0,
                    &q_out,
                    0,
                    num_q_heads,
                    head_dim,
                    eps,
                    false,
                );
                attn.encode_partial_rope_f32(
                    &enc,
                    (&q_out, 0),
                    1,
                    num_q_heads,
                    head_dim,
                    rotary_dim,
                    1024,
                    rope_theta,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap().gpu_ms / (reps as f64)
        };

        let run_q_fused = || -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..(8 * reps) {
                attn.encode_deinterleave_qnorm_rope_f32(
                    &enc,
                    (&q_proj, 0),
                    (&q_norm_w, 0),
                    (&q_out, 0),
                    (&gate_out, 0),
                    1,
                    num_q_heads,
                    head_dim,
                    rotary_dim,
                    1024,
                    rope_theta,
                    eps,
                    false,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap().gpu_ms / (reps as f64)
        };

        let _ = run_q_unfused();
        let _ = run_q_fused();
        let mut q_unfused_ms: Vec<f64> = (0..iters).map(|_| run_q_unfused()).collect();
        let mut q_fused_ms: Vec<f64> = (0..iters).map(|_| run_q_fused()).collect();

        // 2. KV-path decode (seq=1): 3 unfused dispatches vs 1 fused dispatch (batched 8 layers x 8 reps)
        let k_in = ctx
            .buffer_from_slice(&det_vec(num_kv_heads * head_dim, 3003, 1.0))
            .unwrap();
        let v_in = ctx
            .buffer_from_slice(&det_vec(num_kv_heads * head_dim, 3004, 1.0))
            .unwrap();
        let k_norm_w = ctx
            .buffer_from_slice(&det_vec(head_dim, 3005, 0.5))
            .unwrap();
        let k_tmp = ctx.alloc_private(num_kv_heads * head_dim * 4).unwrap();
        let k_cache_small = ctx
            .alloc_private(num_kv_heads * 2048 * head_dim * 2)
            .unwrap();
        let v_cache_small = ctx
            .alloc_private(num_kv_heads * 2048 * head_dim * 2)
            .unwrap();

        let run_kv_unfused = || -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..(8 * reps) {
                ctx.encode_rmsnorm_f32(
                    &enc,
                    &k_in,
                    0,
                    &k_norm_w,
                    0,
                    &k_tmp,
                    0,
                    num_kv_heads,
                    head_dim,
                    eps,
                    false,
                );
                attn.encode_partial_rope_f32(
                    &enc,
                    (&k_tmp, 0),
                    1,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    1024,
                    rope_theta,
                );
                attn.encode_kv_cache_append_bf16(
                    &enc,
                    (&k_tmp, 0),
                    (&v_in, 0),
                    (&k_cache_small, 0),
                    (&v_cache_small, 0),
                    1,
                    num_kv_heads,
                    head_dim,
                    2048,
                    1024,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap().gpu_ms / (reps as f64)
        };

        let run_kv_fused = || -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..(8 * reps) {
                attn.encode_knorm_rope_kv_append_bf16(
                    &enc,
                    (&k_in, 0),
                    (&v_in, 0),
                    (&k_norm_w, 0),
                    (&k_cache_small, 0),
                    (&v_cache_small, 0),
                    1,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    2048,
                    1024,
                    1024,
                    rope_theta,
                    eps,
                    false,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap().gpu_ms / (reps as f64)
        };

        let _ = run_kv_unfused();
        let _ = run_kv_fused();
        let mut kv_unfused_ms: Vec<f64> = (0..iters).map(|_| run_kv_unfused()).collect();
        let mut kv_fused_ms: Vec<f64> = (0..iters).map(|_| run_kv_fused()).collect();

        let q_u = median_us(&mut q_unfused_ms);
        let q_f = median_us(&mut q_fused_ms);
        let kv_u = median_us(&mut kv_unfused_ms);
        let kv_f = median_us(&mut kv_fused_ms);
        eprintln!(
            "[M1.5 Bench] 8-layer Q path (decode, warm): unfused={q_u:.2} us -> fused={q_f:.2} us ({:.2}x, saves {:.2} us/tok)",
            q_u / q_f.max(1e-6),
            q_u - q_f,
        );
        eprintln!(
            "[M1.5 Bench] 8-layer KV path (decode, warm): unfused={kv_u:.2} us -> fused={kv_f:.2} us ({:.2}x, saves {:.2} us/tok)",
            kv_u / kv_f.max(1e-6),
            kv_u - kv_f,
        );

        // 3. Vectorized float4 sigmoid_mul_f32 (8 layers x 8 reps, Qwen3.5 decode count=4096)
        let sig_out = ctx.alloc_private(num_q_heads * head_dim * 4).unwrap();
        let run_sig = || -> f64 {
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            for _ in 0..(8 * reps) {
                attn.encode_sigmoid_mul_f32(
                    &enc,
                    (&q_out, 0),
                    (&gate_out, 0),
                    (&sig_out, 0),
                    num_q_heads * head_dim,
                );
            }
            enc.end();
            batch.commit_and_wait().unwrap().gpu_ms / (reps as f64)
        };
        let _ = run_sig();
        let mut sig_ms: Vec<f64> = (0..iters).map(|_| run_sig()).collect();
        eprintln!(
            "[M1.5 Bench] 8-layer sigmoid_mul_f32 (float4, count=4096): {:.2} us",
            median_us(&mut sig_ms),
        );

        // 4. FlashDecoding 1-pass vs 2-pass BF16-KV SDPA at kv_len = 512, 1024, 4096, 8192, 16384
        for &kv_len in &[512usize, 1024, 4096, 8192, 16384] {
            let bytes = num_kv_heads * kv_len * head_dim * 2 * 2; // K + V bf16 bytes
            let run_1pass = || -> f64 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                attn.encode_gqa_sdpa_bf16_kv(
                    &enc,
                    (&q_sdpa, 0),
                    (&k_cache, 0),
                    (&v_cache, 0),
                    (&sdpa_out, 0),
                    1,
                    kv_len,
                    max_kv,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    kv_len - 1,
                );
                enc.end();
                batch.commit_and_wait().unwrap().gpu_ms
            };
            let run_2pass = || -> f64 {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                attn.encode_gqa_sdpa_bf16_kv_auto(
                    &enc,
                    (&q_sdpa, 0),
                    (&k_cache, 0),
                    (&v_cache, 0),
                    (&sdpa_out, 0),
                    Some(&scratch),
                    1,
                    kv_len,
                    max_kv,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    kv_len - 1,
                );
                enc.end();
                batch.commit_and_wait().unwrap().gpu_ms
            };

            let _ = run_1pass();
            let _ = run_2pass();
            let mut t1: Vec<f64> = (0..iters).map(|_| run_1pass()).collect();
            let mut t2: Vec<f64> = (0..iters).map(|_| run_2pass()).collect();
            let us1 = median_us(&mut t1);
            let us2 = median_us(&mut t2);
            let gbs1 = (bytes as f64) / (us1 * 1e3);
            let gbs2 = (bytes as f64) / (us2 * 1e3);
            let splits = choose_sdpa_splits(kv_len, num_q_heads, scratch.max_splits());
            eprintln!(
                "[M1.5 Bench] SDPA BF16 kv_len={kv_len:5} ({:.2} MB, splits={splits:2}): 1-pass={us1:6.2} us ({gbs1:5.1} GB/s) -> 2-pass={us2:6.2} us ({gbs2:5.1} GB/s, {:.2}x)",
                bytes as f64 / 1e6,
                us1 / us2.max(1e-6),
            );
        }
        if let Some(peak) = crate::peak_phys_footprint_bytes() {
            eprintln!(
                "[M1.5 Bench] Peak phys_footprint: {:.2} MiB",
                peak as f64 / (1024.0 * 1024.0)
            );
        }
    }
}
