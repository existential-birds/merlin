//! Single-command-buffer Apple Silicon Metal runtime for `Qwen3.5` (M1.5).
//!
//! Architectural highlights:
//! - **Single-Slab Direct-IO Loading (`F_NOCACHE` + `pread`):**
//!   Packs decode projections into one contiguous 256B-aligned Metal weight slab
//!   and F32 norms/conv/GDN vectors into one compact F32 slab (2 buffers instead of ~350),
//!   avoiding macOS Unified Buffer Cache duplication. Supports `SharedSingleSlab` and `PrivateSingleSlab`.
//! - **Single-`MTLCommandBuffer` Decode Pipeline Across All 32 Hybrid Layers:**
//!   - 128-bit `uint4` BF16 GEMV (`~500 GB/s` phys on M4 Max) and optional `--bf12` (`BF8+M4`)
//!   - 5-in-1 GDN decode kernel (disjoint per-TG channel ownership) with FP16 (`25.2 MB < 48 MB` SLC)
//!     + `3.0 KiB` per-head FP32 log-gauge or FP32 (`50.3 MB`) recurrent state
//!   - Fused Q/KV prep, 2-pass GQA-4 `bfloat4` FlashDecoding SDPA, fused `residual_add + rmsnorm`,
//!     fused row-interleaved `gate + up + SwiGLU` GEMV
//!   - Zero-logit-buffer 4-row BF16 `lm_head`, one-pass BF16 `FlashSampling` (pure temperature, `min_p = 0`),
//!     and greedy BF12 Cauchy-Schwarz `lm_head` screening
//!   - GPU-indirect multi-token chaining (`chain = 1..=32`) for greedy and stochastic decode.

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use merlin_metal::attention::{AttentionPipelines, SdpaSplitScratch};
use merlin_metal::bf12::{
    Bf12CsScratch, Bf12GreedyResult, Bf12Pipelines, compute_cs_radii_f16_rows_into,
    pack_bf16_le_bytes_checked_into,
};
use merlin_metal::deltanet::DeltanetPipelines;
use merlin_metal::mlp_head::{LmHeadResult, MlpHeadPipelines};
use merlin_metal::quant::QuantPipelines;
use merlin_metal::sample::{SamplePipelines, SamplerScratch};
use merlin_metal::{ComputeEncoder, GpuTiming, MetalBuffer, MetalContext, MetalError};
use merlin_ops::{QuantMode, QuantSpec, SamplingParams};
use merlin_weights::{DirectCheckpointReader, Mmap, ModelWeights, TextBackboneConfig};
use safetensors::tensor::Dtype;

use crate::cpu::ModelError;

/// KV cache precision for full-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPrecision {
    /// Compact `32 KiB/tok` BF16 KV cache (matches `mlx-vlm` BF16).
    Bf16,
    /// Full FP32 KV cache (for exact `< 1e-10` verification against CPU `f64`).
    F32,
}

/// Gated DeltaNet recurrent state precision across the 24 linear-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnPrecision {
    /// `25.2 MB` FP16 (`half4`) state — fits comfortably inside M4 Max's `48 MB` SLC!
    /// All decay/dot/delta arithmetic still executes in `float4` FP32 registers.
    F16,
    /// `50.3 MB` FP32 (`float4`) state — exact FP32 reference precision.
    F32,
}

/// Weight arena storage mode on Apple Silicon Unified Memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightStorageMode {
    /// Single contiguous `StorageModeShared` slab populated directly via `F_NOCACHE` `pread`
    /// (zero staging buffer, zero blit copy, zero OS page-cache duplication).
    SharedSingleSlab,
    /// Single contiguous `StorageModePrivate` slab populated via `F_NOCACHE` `pread` +
    /// 256 MB batched blit chunks.
    PrivateSingleSlab,
}

/// On-device weight encoding format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// Exact raw BF16 weights (`16 bits/wt`).
    Bf16,
    /// Near-lossless BF12 (`E4M7 = BF8 + M4`, `12 bits/wt` + row metadata, sub-window weights
    /// `< exp_base` flushed to `0.0` under a `< 1e-3` worst-row L2 load gate) with greedy-only
    /// Cauchy-Schwarz `BF8 + M4` `lm_head` screening (exact relative to BF12 weights).
    Bf12,
    /// Native MLX quantized weights (`affine` 4/6/8-bit, `mixed-4-8`, `mxfp8`, `nvfp4`,
    /// or mixed dense BF16 + quantized).
    Quantized,
}

#[inline]
fn align256(n: usize) -> usize {
    n.next_multiple_of(256)
}

#[derive(Clone, Copy)]
struct Bf12Offsets {
    bf8: usize,
    m4: usize,
    eb: usize,
}

#[derive(Clone, Copy)]
struct QuantOffsets {
    spec: QuantSpec,
    w: usize,
    scales: usize,
    biases: Option<usize>,
}

#[derive(Clone, Copy)]
enum ProjectionOffsets {
    Bf16(usize),
    Bf12(Bf12Offsets),
    Quant(QuantOffsets),
}

#[derive(Clone, Copy)]
enum InProjWeights {
    Fused(ProjectionOffsets),
    Separate {
        qkv: ProjectionOffsets,
        z: ProjectionOffsets,
        a: ProjectionOffsets,
        b: ProjectionOffsets,
    },
}

impl InProjWeights {
    #[inline]
    fn expect_fused(self) -> ProjectionOffsets {
        match self {
            Self::Fused(p) => p,
            Self::Separate { .. } => unreachable!("expected fused in_proj weights"),
        }
    }
}

#[derive(Clone, Copy)]
enum QkvWeights {
    Fused(ProjectionOffsets),
    Separate {
        q: ProjectionOffsets,
        k: ProjectionOffsets,
        v: ProjectionOffsets,
    },
}

impl QkvWeights {
    #[inline]
    fn expect_fused(self) -> ProjectionOffsets {
        match self {
            Self::Fused(p) => p,
            Self::Separate { .. } => unreachable!("expected fused qkv weights"),
        }
    }
}

#[derive(Clone, Copy)]
enum GateUpWeights {
    Interleaved(ProjectionOffsets),
    Separate {
        gate: ProjectionOffsets,
        up: ProjectionOffsets,
    },
}

impl GateUpWeights {
    #[inline]
    fn expect_interleaved(self) -> ProjectionOffsets {
        match self {
            Self::Interleaved(p) => p,
            Self::Separate { .. } => unreachable!("expected interleaved gate/up weights"),
        }
    }
}

struct GdnSlabOffsets {
    /// Stacked `[conv_dim + val_dim + hv + hv, hidden]` or separate projections in `weight_slab`.
    in_proj: InProjWeights,
    out_proj: ProjectionOffsets,
    /// Offsets inside `f32_slab`.
    conv1d_weight: usize,
    a_log: usize,
    dt_bias: usize,
    /// Standard `* w` (NO `+1.0`!).
    norm_weight: usize,
}

struct FullAttnSlabOffsets {
    /// Stacked `[q_proj_dim + kv_dim + kv_dim, hidden]` or separate projections in `weight_slab`.
    qkv: QkvWeights,
    o_proj: ProjectionOffsets,
    /// Offsets inside `f32_slab` (with `+1.0` already folded).
    q_norm: usize,
    k_norm: usize,
}

enum MetalMixerOffsets {
    Linear(GdnSlabOffsets),
    Full(FullAttnSlabOffsets),
}

struct MetalLayerOffsets {
    /// Offsets inside `f32_slab` (with `+1.0` already folded).
    input_layernorm: usize,
    post_attention_layernorm: usize,
    mixer: MetalMixerOffsets,
    /// Row-interleaved `[2 * inter, hidden]` (`2*r` = gate, `2*r + 1` = up) or separate projections.
    gate_up: GateUpWeights,
    down_proj: ProjectionOffsets,
}

enum EmbedStorage {
    /// Zero-copy `mmap`ped page-aligned subrange for untied `embed_tokens` (e.g. `Qwen3.5-9B`).
    ///
    /// SAFETY: `buf` MUST be declared before `_owner` because Rust drops enum variant fields
    /// in declaration order, guaranteeing Metal releases its `NoCopy` buffer before `munmap`.
    NoCopyMmap {
        buf: MetalBuffer,
        byte_offset: usize,
        _owner: Arc<Mmap>,
    },
    /// Stored directly inside `weight_slab` as BF16 at `slab_offset`.
    InSlabBf16 { slab_offset: usize },
    /// Stored directly inside `weight_slab` as BF12 `(bf8, m4, eb)` (e.g. tied `Qwen3.5-4B --bf12`).
    InSlabBf12 { offsets: Bf12Offsets },
    /// Stored directly inside `weight_slab` as MLX quantized `(w, scales, biases)`.
    InSlabQuant { offsets: QuantOffsets },
}

/// Resident Apple Silicon Metal model for `Qwen3.5` (BF16, BF12, and native MLX quantized).
pub struct Qwen35MetalModel {
    pub ctx: Arc<MetalContext>,
    pub config: TextBackboneConfig,
    pub storage_mode: WeightStorageMode,
    pub weight_precision: WeightPrecision,
    /// Human-readable quantization summary (e.g. `"affine-4bit-g64"`,
    /// `"mixed(affine-4bit-g64, affine-8bit-g64)"`, `"nvfp4-g16"`, `"mxfp8-g32"`).
    pub quant_summary: Option<String>,
    pub deltanet: DeltanetPipelines,
    pub attention: AttentionPipelines,
    pub mlp_head: MlpHeadPipelines,
    pub sample: SamplePipelines,
    pub bf12: Option<Bf12Pipelines>,
    pub quant: Option<QuantPipelines>,
    weight_slab: MetalBuffer,
    f32_slab: MetalBuffer,
    embed_storage: EmbedStorage,
    lm_head_offsets: ProjectionOffsets,
    lm_head_cs_radii_offset: Option<usize>,
    final_norm_f32_offset: usize,
    layers: Vec<MetalLayerOffsets>,
    /// Uncompressed BF16-equivalent decode bytes (`8.410 GB` on `Qwen3.5-4B`).
    pub decode_weight_bytes: u64,
    /// Physical weight bytes streamed per greedy decode step.
    pub physical_decode_bytes: u64,
    /// Physical weight bytes streamed per full-logit decode step (excludes untied `embed_tokens`,
    /// `cs_radii`, and alignment padding; equals `physical_decode_bytes` in BF16 and Quantized).
    pub full_logit_physical_decode_bytes: u64,
    /// Total weight slab size in bytes.
    pub slab_weight_bytes: u64,
    /// Worst-case per-row relative L2 error across all packed BF12 weights (`0.0` in BF16/Quantized).
    pub bf12_max_row_rel_l2: f64,
}

/// Helper for laying out 256B-aligned offsets inside a single slab before allocation.
struct SlabPlanner {
    cursor: usize,
}

impl SlabPlanner {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn reserve(&mut self, bytes: usize) -> usize {
        let off = align256(self.cursor);
        self.cursor = off + bytes;
        off
    }

    fn reserve_bf12(&mut self, rows: usize, cols: usize) -> Bf12Offsets {
        let bf8 = self.reserve(rows * cols);
        let m4 = self.reserve(rows * (cols / 2));
        let eb = self.reserve(rows);
        Bf12Offsets { bf8, m4, eb }
    }

    fn reserve_quant(&mut self, spec: QuantSpec, rows: usize, cols: usize) -> QuantOffsets {
        let w = self.reserve(rows * spec.weight_row_bytes(cols));
        let scales = self.reserve(rows * spec.scales_row_bytes(cols));
        let biases = if spec.has_biases() {
            Some(self.reserve(rows * spec.biases_row_bytes(cols)))
        } else {
            None
        };
        QuantOffsets {
            spec,
            w,
            scales,
            biases,
        }
    }

    fn total_bytes(&self) -> usize {
        align256(self.cursor).max(256)
    }
}

/// Abstraction for filling a single giant slab either directly (`SharedSingleSlab`)
/// or via 256 MB batched blit chunks (`PrivateSingleSlab`).
enum SlabWriter<'a> {
    Shared {
        buf: MetalBuffer,
    },
    Private {
        ctx: &'a MetalContext,
        dst: MetalBuffer,
        staging: MetalBuffer,
        window_start: usize,
        window_len: usize,
    },
}

impl<'a> SlabWriter<'a> {
    fn new(
        ctx: &'a MetalContext,
        total_bytes: usize,
        mode: WeightStorageMode,
    ) -> Result<Self, MetalError> {
        match mode {
            WeightStorageMode::SharedSingleSlab => Ok(Self::Shared {
                buf: ctx.alloc_shared(total_bytes)?,
            }),
            WeightStorageMode::PrivateSingleSlab => {
                let dst = ctx.alloc_private(total_bytes)?;
                let staging_bytes = total_bytes.clamp(4 * 1024 * 1024, 256 * 1024 * 1024);
                let staging = ctx.alloc_shared(staging_bytes)?;
                Ok(Self::Private {
                    ctx,
                    dst,
                    staging,
                    window_start: 0,
                    window_len: 0,
                })
            }
        }
    }

    fn flush_private(&mut self) -> Result<(), MetalError> {
        if let Self::Private {
            ctx,
            dst,
            staging,
            window_start,
            window_len,
        } = self
            && *window_len > 0
        {
            let batch = ctx.begin_batch()?;
            batch.blit_copy(staging, 0, dst, *window_start, *window_len)?;
            batch.commit_and_wait()?;
            *window_start += *window_len;
            *window_len = 0;
        }
        Ok(())
    }

    /// Write `bytes` at monotonically non-decreasing `slab_offset` into the slab.
    fn write_at_with<F>(&mut self, slab_offset: usize, len: usize, f: F) -> Result<(), ModelError>
    where
        F: FnOnce(&mut [u8]) -> Result<(), ModelError>,
    {
        if len == 0 {
            return Ok(());
        }
        match self {
            Self::Shared { buf } => {
                let slice = &mut buf.as_mut_slice::<u8>()[slab_offset..slab_offset + len];
                f(slice)
            }
            Self::Private {
                ctx,
                dst,
                staging,
                window_start,
                window_len,
            } => {
                // Ensure staging can hold `len` bytes.
                if staging.len_bytes() < len {
                    if *window_len > 0 {
                        let batch = ctx.begin_batch()?;
                        batch.blit_copy(staging, 0, dst, *window_start, *window_len)?;
                        batch.commit_and_wait()?;
                        *window_len = 0;
                    }
                    *staging = ctx.alloc_shared(len)?;
                    *window_start = slab_offset;
                }
                // Flush current window if this write doesn't fit inside [window_start, window_start + cap).
                let need_flush = *window_len > 0
                    && (slab_offset < *window_start
                        || slab_offset + len > *window_start + staging.len_bytes());
                if need_flush {
                    let batch = ctx.begin_batch()?;
                    batch.blit_copy(staging, 0, dst, *window_start, *window_len)?;
                    batch.commit_and_wait()?;
                    *window_len = 0;
                    *window_start = slab_offset;
                } else if *window_len == 0 {
                    *window_start = slab_offset;
                }

                let rel = slab_offset - *window_start;
                let dst_slice = &mut staging.as_mut_slice::<u8>()[rel..rel + len];
                f(dst_slice)?;
                *window_len = (*window_len).max(rel + len);
                Ok(())
            }
        }
    }

    /// Stream a BF16 tensor in bounded chunks (<= 64 MiB) so `PrivateSingleSlab` never inflates
    /// its staging buffer beyond 256 MiB even for 1–2 GiB `embed_tokens`/`lm_head` tables.
    fn write_bf16_tensor_from_reader(
        &mut self,
        reader: &DirectCheckpointReader,
        slab_offset: usize,
        key: &str,
        len: usize,
    ) -> Result<(), ModelError> {
        if len == 0 {
            return Ok(());
        }
        match self {
            Self::Shared { buf } => {
                let slice = &mut buf.as_mut_slice::<u8>()[slab_offset..slab_offset + len];
                reader.read_as_bf16_into(key, slice)?;
                Ok(())
            }
            Self::Private { staging, .. } => {
                let max_chunk = (staging.len_bytes().min(64 * 1024 * 1024)) & !1usize;
                let mut done = 0usize;
                while done < len {
                    let n = (len - done).min(max_chunk);
                    self.write_at_with(slab_offset + done, n, |dst| {
                        reader.read_as_bf16_range_into(key, done, dst)?;
                        Ok(())
                    })?;
                    done += n;
                }
                Ok(())
            }
        }
    }

    fn finish(mut self) -> Result<MetalBuffer, MetalError> {
        self.flush_private()?;
        match self {
            Self::Shared { buf } => Ok(buf),
            Self::Private { dst, .. } => Ok(dst),
        }
    }
}

fn read_folded_norm(reader: &DirectCheckpointReader, key: &str) -> Result<Vec<f32>, ModelError> {
    let mut vals = reader.read_f32_vec(key)?;
    if reader.should_add_one_to_norm(key)? {
        for v in &mut vals {
            *v += 1.0;
        }
    }
    Ok(vals)
}

fn copy_f32_to_bytes(src: &[f32], dst: &mut [u8]) {
    // SAFETY: `f32` has no invalid byte patterns.
    let bytes = unsafe {
        std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
    };
    dst.copy_from_slice(bytes);
}

fn validate_bf16_len(
    reader: &DirectCheckpointReader,
    key: &str,
    expected_elems: usize,
) -> Result<usize, ModelError> {
    let got = reader.tensor_bf16_byte_len(key)?;
    let expected = expected_elems.checked_mul(2).ok_or_else(|| {
        ModelError::Config(format!("expected BF16 byte length overflow for {key}"))
    })?;
    if got != expected {
        return Err(ModelError::Config(format!(
            "tensor {key} has {got} BF16 bytes, expected {expected} ({expected_elems} elements)"
        )));
    }
    Ok(got)
}

fn validate_f32_len(vals: &[f32], key: &str, expected_elems: usize) -> Result<(), ModelError> {
    if vals.len() != expected_elems {
        return Err(ModelError::Config(format!(
            "tensor {key} has {} F32 elements, expected {expected_elems}",
            vals.len()
        )));
    }
    Ok(())
}

/// Row-interleave `gate_proj` and `up_proj` (`[gate_0, up_0, gate_1, up_1, ...]`) directly
/// into `dst` in L2-resident 256-row stripes (`~1.3 MiB` scratch per thread).
fn interleave_gate_up_striped(
    reader: &DirectCheckpointReader,
    k_gate: &str,
    k_up: &str,
    inter: usize,
    row_bytes: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    const STRIPE_ROWS: usize = 256;
    let stripe_cap = STRIPE_ROWS.min(inter) * row_bytes;
    let mut gate_buf = vec![0u8; stripe_cap];
    let mut up_buf = vec![0u8; stripe_cap];
    let mut r0 = 0usize;
    while r0 < inter {
        let rows = (inter - r0).min(STRIPE_ROWS);
        let bytes = rows * row_bytes;
        let src_off = r0 * row_bytes;
        reader.read_as_bf16_range_into(k_gate, src_off, &mut gate_buf[..bytes])?;
        reader.read_as_bf16_range_into(k_up, src_off, &mut up_buf[..bytes])?;
        for r in 0..rows {
            let s = r * row_bytes;
            let global_r = r0 + r;
            let dst_g = (2 * global_r) * row_bytes;
            let dst_u = (2 * global_r + 1) * row_bytes;
            dst[dst_g..dst_g + row_bytes].copy_from_slice(&gate_buf[s..s + row_bytes]);
            dst[dst_u..dst_u + row_bytes].copy_from_slice(&up_buf[s..s + row_bytes]);
        }
        r0 += rows;
    }
    Ok(())
}

/// Stream a row subrange `[row_start..row_start + row_count)` of a BF16 tensor into BF12 planes
/// in L2-resident 256-row stripes, optionally computing exact Higham Cauchy-Schwarz `f16` radii
/// while each stripe is hot in L2. Returns worst-case per-row relative L2 packing error.
#[allow(clippy::too_many_arguments)]
fn pack_bf12_tensor_rows_striped(
    reader: &DirectCheckpointReader,
    key: &str,
    row_start: usize,
    row_count: usize,
    cols: usize,
    bf8_dst: &mut [u8],
    m4_dst: &mut [u8],
    eb_dst: &mut [u8],
    mut cs_radii_and_norm: Option<(&mut [u8], &[f32])>,
) -> Result<f64, ModelError> {
    const STRIPE_ROWS: usize = 256;
    let row_bf16_bytes = cols * 2;
    let half_cols = cols / 2;
    let mut raw = vec![0u8; STRIPE_ROWS.min(row_count.max(1)) * row_bf16_bytes];
    let mut max_err = 0.0f64;
    let mut done = 0usize;
    while done < row_count {
        let n = (row_count - done).min(STRIPE_ROWS);
        let src_off = (row_start + done) * row_bf16_bytes;
        let bf16_slice = &mut raw[..n * row_bf16_bytes];
        reader.read_as_bf16_range_into(key, src_off, bf16_slice)?;
        let bf8_s = &mut bf8_dst[done * cols..(done + n) * cols];
        let m4_s = &mut m4_dst[done * half_cols..(done + n) * half_cols];
        let eb_s = &mut eb_dst[done..done + n];
        let err = pack_bf16_le_bytes_checked_into(bf16_slice, n, cols, bf8_s, m4_s, eb_s)?;
        if err > max_err {
            max_err = err;
        }
        if let Some((ref mut radii_dst, norm_w)) = cs_radii_and_norm {
            compute_cs_radii_f16_rows_into(
                bf8_s,
                m4_s,
                eb_s,
                n,
                cols,
                norm_w,
                &mut radii_dst[done * 2..(done + n) * 2],
            )?;
        }
        done += n;
    }
    Ok(max_err)
}

/// Stream `gate_proj` + `up_proj` into row-interleaved `[2 * inter, cols]` BF12 planes in L2-hot
/// 256-row stripes. Returns worst-case per-row relative L2 packing error.
#[allow(clippy::too_many_arguments)]
fn pack_bf12_gate_up_striped(
    reader: &DirectCheckpointReader,
    k_gate: &str,
    k_up: &str,
    inter: usize,
    cols: usize,
    bf8_dst: &mut [u8],
    m4_dst: &mut [u8],
    eb_dst: &mut [u8],
) -> Result<f64, ModelError> {
    const STRIPE_ROWS: usize = 256;
    let row_bf16_bytes = cols * 2;
    let half_cols = cols / 2;
    let cap = STRIPE_ROWS.min(inter.max(1));
    let mut gate_raw = vec![0u8; cap * row_bf16_bytes];
    let mut up_raw = vec![0u8; cap * row_bf16_bytes];
    let mut interleaved = vec![0u8; 2 * cap * row_bf16_bytes];
    let mut max_err = 0.0f64;
    let mut r0 = 0usize;
    while r0 < inter {
        let n = (inter - r0).min(STRIPE_ROWS);
        let bytes = n * row_bf16_bytes;
        let src_off = r0 * row_bf16_bytes;
        reader.read_as_bf16_range_into(k_gate, src_off, &mut gate_raw[..bytes])?;
        reader.read_as_bf16_range_into(k_up, src_off, &mut up_raw[..bytes])?;
        for r in 0..n {
            let s = r * row_bf16_bytes;
            let dg = (2 * r) * row_bf16_bytes;
            let du = (2 * r + 1) * row_bf16_bytes;
            interleaved[dg..dg + row_bf16_bytes].copy_from_slice(&gate_raw[s..s + row_bf16_bytes]);
            interleaved[du..du + row_bf16_bytes].copy_from_slice(&up_raw[s..s + row_bf16_bytes]);
        }
        let out_r0 = 2 * r0;
        let out_n = 2 * n;
        let err = pack_bf16_le_bytes_checked_into(
            &interleaved[..out_n * row_bf16_bytes],
            out_n,
            cols,
            &mut bf8_dst[out_r0 * cols..(out_r0 + out_n) * cols],
            &mut m4_dst[out_r0 * half_cols..(out_r0 + out_n) * half_cols],
            &mut eb_dst[out_r0..out_r0 + out_n],
        )?;
        if err > max_err {
            max_err = err;
        }
        r0 += n;
    }
    Ok(max_err)
}

/// Split a mutable byte slice covering `[base_off..)` into three non-overlapping mutable sub-slices
/// corresponding to `(off.bf8, off.m4, off.eb)` (guaranteed monotonically increasing by `SlabPlanner`).
fn split_bf12_planes(
    dst: &mut [u8],
    base_off: usize,
    off: Bf12Offsets,
    rows: usize,
    cols: usize,
) -> (&mut [u8], &mut [u8], &mut [u8]) {
    let bf8_len = rows * cols;
    let m4_len = rows * (cols / 2);
    let eb_len = rows;
    let bf8_rel = off.bf8 - base_off;
    let (_, after_bf8_pad) = dst.split_at_mut(bf8_rel);
    let (bf8_slice, rest1) = after_bf8_pad.split_at_mut(bf8_len);
    let m4_gap = (off.m4 - base_off) - (bf8_rel + bf8_len);
    let (_, after_m4_pad) = rest1.split_at_mut(m4_gap);
    let (m4_slice, rest2) = after_m4_pad.split_at_mut(m4_len);
    let eb_gap = (off.eb - base_off) - ((off.m4 - base_off) + m4_len);
    let (_, after_eb_pad) = rest2.split_at_mut(eb_gap);
    let (eb_slice, _) = after_eb_pad.split_at_mut(eb_len);
    (bf8_slice, m4_slice, eb_slice)
}

#[inline]
fn expect_bf16(p: ProjectionOffsets) -> usize {
    match p {
        ProjectionOffsets::Bf16(off) => off,
        _ => unreachable!("expected BF16 projection offset"),
    }
}

#[inline]
fn expect_bf12(p: ProjectionOffsets) -> Bf12Offsets {
    match p {
        ProjectionOffsets::Bf12(off) => off,
        _ => unreachable!("expected BF12 projection offset"),
    }
}

fn format_quant_spec_label(spec: QuantSpec) -> String {
    match spec.mode {
        QuantMode::Affine => format!("affine-{}bit-g{}", spec.bits, spec.group_size),
        QuantMode::Mxfp8 => format!("mxfp8-g{}", spec.group_size),
        QuantMode::Nvfp4 => format!("nvfp4-g{}", spec.group_size),
    }
}

#[inline]
fn quant_payload_bytes(spec: QuantSpec, rows: usize, cols: usize) -> usize {
    rows * (spec.weight_row_bytes(cols) + spec.scales_row_bytes(cols) + spec.biases_row_bytes(cols))
}

#[inline]
fn proj_phys_bytes(spec: Option<QuantSpec>, rows: usize, cols: usize) -> u64 {
    match spec {
        Some(s) => quant_payload_bytes(s, rows, cols) as u64,
        None => (rows * cols * 2) as u64,
    }
}

fn reserve_proj(
    plan: &mut SlabPlanner,
    spec: Option<QuantSpec>,
    rows: usize,
    cols: usize,
) -> ProjectionOffsets {
    match spec {
        Some(s) => ProjectionOffsets::Quant(plan.reserve_quant(s, rows, cols)),
        None => ProjectionOffsets::Bf16(plan.reserve(rows * cols * 2)),
    }
}

fn inspect_and_validate_proj(
    reader: &DirectCheckpointReader,
    base_key: &str,
    rows: usize,
    cols: usize,
    quant_labels: &mut BTreeSet<String>,
    any_quantized: &mut bool,
) -> Result<Option<QuantSpec>, ModelError> {
    match reader.projection_quant_spec(base_key)? {
        Some(s) => {
            s.validate_for_cols(cols).map_err(|e| {
                ModelError::Config(format!(
                    "invalid quantization for {base_key} [{rows}, {cols}]: {e}"
                ))
            })?;
            let w_key = format!("{base_key}.weight");
            let s_key = format!("{base_key}.scales");
            let exp_w = rows * s.weight_row_bytes(cols);
            let exp_s = rows * s.scales_row_bytes(cols);
            let got_w = reader.tensor_byte_len(&w_key)?;
            let got_s = reader.tensor_byte_len(&s_key)?;
            if got_w != exp_w {
                return Err(ModelError::Config(format!(
                    "tensor {w_key} has {got_w} bytes, expected {exp_w} for {s} [{rows}, {cols}]"
                )));
            }
            if got_s != exp_s {
                return Err(ModelError::Config(format!(
                    "tensor {s_key} has {got_s} bytes, expected {exp_s} for {s} [{rows}, {cols}]"
                )));
            }
            if s.has_biases() {
                let b_key = format!("{base_key}.biases");
                let exp_b = rows * s.biases_row_bytes(cols);
                let got_b = reader.tensor_byte_len(&b_key)?;
                if got_b != exp_b {
                    return Err(ModelError::Config(format!(
                        "tensor {b_key} has {got_b} bytes, expected {exp_b} for {s} [{rows}, {cols}]"
                    )));
                }
            }
            *any_quantized = true;
            quant_labels.insert(format_quant_spec_label(s));
            Ok(Some(s))
        }
        None => {
            validate_bf16_len(reader, &format!("{base_key}.weight"), rows * cols)?;
            quant_labels.insert("bf16".to_string());
            Ok(None)
        }
    }
}

/// Split a mutable byte slice covering `[base_off..)` into `(w, scales, biases)` sub-slices.
fn split_quant_planes(
    dst: &mut [u8],
    base_off: usize,
    off: QuantOffsets,
    rows: usize,
    cols: usize,
) -> (&mut [u8], &mut [u8], Option<&mut [u8]>) {
    let w_len = rows * off.spec.weight_row_bytes(cols);
    let s_len = rows * off.spec.scales_row_bytes(cols);
    let w_rel = off.w - base_off;
    let (_, after_w_pad) = dst.split_at_mut(w_rel);
    let (w_slice, rest1) = after_w_pad.split_at_mut(w_len);
    let s_gap = (off.scales - base_off) - (w_rel + w_len);
    let (_, after_s_pad) = rest1.split_at_mut(s_gap);
    let (s_slice, rest2) = after_s_pad.split_at_mut(s_len);
    let b_slice = if let Some(b_off) = off.biases {
        let b_len = rows * off.spec.biases_row_bytes(cols);
        let b_gap = (b_off - base_off) - ((off.scales - base_off) + s_len);
        let (_, after_b_pad) = rest2.split_at_mut(b_gap);
        let (bs, _) = after_b_pad.split_at_mut(b_len);
        Some(bs)
    } else {
        None
    };
    (w_slice, s_slice, b_slice)
}

/// Row-interleave quantized `gate_proj` and `up_proj` (`even = gate`, `odd = up`) in 256-row stripes.
#[allow(clippy::too_many_arguments)]
fn interleave_gate_up_quant_striped(
    reader: &DirectCheckpointReader,
    gate_base: &str,
    up_base: &str,
    spec: QuantSpec,
    inter: usize,
    cols: usize,
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    mut b_dst: Option<&mut [u8]>,
) -> Result<(), ModelError> {
    const STRIPE_ROWS: usize = 256;
    let w_row = spec.weight_row_bytes(cols);
    let s_row = spec.scales_row_bytes(cols);
    let b_row = spec.biases_row_bytes(cols);
    let cap = STRIPE_ROWS.min(inter.max(1));

    let mut gw = vec![0u8; cap * w_row];
    let mut uw = vec![0u8; cap * w_row];
    let mut gs = vec![0u8; cap * s_row];
    let mut us = vec![0u8; cap * s_row];
    let mut gb = if spec.has_biases() {
        vec![0u8; cap * b_row]
    } else {
        Vec::new()
    };
    let mut ub = if spec.has_biases() {
        vec![0u8; cap * b_row]
    } else {
        Vec::new()
    };

    let gate_w_key = format!("{gate_base}.weight");
    let up_w_key = format!("{up_base}.weight");
    let gate_s_key = format!("{gate_base}.scales");
    let up_s_key = format!("{up_base}.scales");
    let gate_b_key = format!("{gate_base}.biases");
    let up_b_key = format!("{up_base}.biases");

    let mut r0 = 0usize;
    while r0 < inter {
        let n = (inter - r0).min(STRIPE_ROWS);
        reader.read_raw_range_into(&gate_w_key, r0 * w_row, &mut gw[..n * w_row])?;
        reader.read_raw_range_into(&up_w_key, r0 * w_row, &mut uw[..n * w_row])?;
        reader.read_raw_range_into(&gate_s_key, r0 * s_row, &mut gs[..n * s_row])?;
        reader.read_raw_range_into(&up_s_key, r0 * s_row, &mut us[..n * s_row])?;
        if spec.has_biases() {
            reader.read_raw_range_into(&gate_b_key, r0 * b_row, &mut gb[..n * b_row])?;
            reader.read_raw_range_into(&up_b_key, r0 * b_row, &mut ub[..n * b_row])?;
        }
        for r in 0..n {
            let gr = r0 + r;
            w_dst[(2 * gr) * w_row..(2 * gr + 1) * w_row]
                .copy_from_slice(&gw[r * w_row..(r + 1) * w_row]);
            w_dst[(2 * gr + 1) * w_row..(2 * gr + 2) * w_row]
                .copy_from_slice(&uw[r * w_row..(r + 1) * w_row]);

            s_dst[(2 * gr) * s_row..(2 * gr + 1) * s_row]
                .copy_from_slice(&gs[r * s_row..(r + 1) * s_row]);
            s_dst[(2 * gr + 1) * s_row..(2 * gr + 2) * s_row]
                .copy_from_slice(&us[r * s_row..(r + 1) * s_row]);

            if let Some(bd) = b_dst.as_deref_mut() {
                bd[(2 * gr) * b_row..(2 * gr + 1) * b_row]
                    .copy_from_slice(&gb[r * b_row..(r + 1) * b_row]);
                bd[(2 * gr + 1) * b_row..(2 * gr + 2) * b_row]
                    .copy_from_slice(&ub[r * b_row..(r + 1) * b_row]);
            }
        }
        r0 += n;
    }
    Ok(())
}

fn load_proj_into(
    reader: &DirectCheckpointReader,
    base_key: &str,
    proj: ProjectionOffsets,
    rows: usize,
    cols: usize,
    base_off: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    match proj {
        ProjectionOffsets::Bf16(off) => {
            let rel = off - base_off;
            let len = rows * cols * 2;
            reader.read_as_bf16_into(&format!("{base_key}.weight"), &mut dst[rel..rel + len])?;
            Ok(())
        }
        ProjectionOffsets::Quant(q) => {
            let (w_s, s_s, b_s) = split_quant_planes(dst, base_off, q, rows, cols);
            reader.read_raw_tensor_into(&format!("{base_key}.weight"), w_s)?;
            reader.read_raw_tensor_into(&format!("{base_key}.scales"), s_s)?;
            if let Some(bs) = b_s {
                reader.read_raw_tensor_into(&format!("{base_key}.biases"), bs)?;
            }
            Ok(())
        }
        ProjectionOffsets::Bf12(_) => unreachable!("BF12 not used in quantized/mixed loader"),
    }
}

fn load_stacked_projs_into(
    reader: &DirectCheckpointReader,
    parts: &[(&str, usize)],
    proj: ProjectionOffsets,
    cols: usize,
    base_off: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    let total_rows: usize = parts.iter().map(|&(_, r)| r).sum();
    match proj {
        ProjectionOffsets::Bf16(off) => {
            let mut rel = off - base_off;
            for &(base_key, rows) in parts {
                let len = rows * cols * 2;
                reader
                    .read_as_bf16_into(&format!("{base_key}.weight"), &mut dst[rel..rel + len])?;
                rel += len;
            }
            Ok(())
        }
        ProjectionOffsets::Quant(q) => {
            let (w_s, s_s, mut b_s) = split_quant_planes(dst, base_off, q, total_rows, cols);
            let w_row = q.spec.weight_row_bytes(cols);
            let s_row = q.spec.scales_row_bytes(cols);
            let b_row = q.spec.biases_row_bytes(cols);
            let mut r_off = 0usize;
            for &(base_key, rows) in parts {
                reader.read_raw_tensor_into(
                    &format!("{base_key}.weight"),
                    &mut w_s[r_off * w_row..(r_off + rows) * w_row],
                )?;
                reader.read_raw_tensor_into(
                    &format!("{base_key}.scales"),
                    &mut s_s[r_off * s_row..(r_off + rows) * s_row],
                )?;
                if let Some(bs) = b_s.as_deref_mut() {
                    reader.read_raw_tensor_into(
                        &format!("{base_key}.biases"),
                        &mut bs[r_off * b_row..(r_off + rows) * b_row],
                    )?;
                }
                r_off += rows;
            }
            Ok(())
        }
        ProjectionOffsets::Bf12(_) => unreachable!("BF12 not used in quantized/mixed loader"),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_gate_up_into(
    reader: &DirectCheckpointReader,
    gate_base: &str,
    up_base: &str,
    gate_up: GateUpWeights,
    inter: usize,
    hidden: usize,
    base_off: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    match gate_up {
        GateUpWeights::Interleaved(ProjectionOffsets::Bf16(off)) => {
            let rel = off - base_off;
            let row_bytes = hidden * 2;
            interleave_gate_up_striped(
                reader,
                &format!("{gate_base}.weight"),
                &format!("{up_base}.weight"),
                inter,
                row_bytes,
                &mut dst[rel..rel + 2 * inter * row_bytes],
            )
        }
        GateUpWeights::Interleaved(ProjectionOffsets::Quant(q)) => {
            let (w_s, s_s, b_s) = split_quant_planes(dst, base_off, q, 2 * inter, hidden);
            interleave_gate_up_quant_striped(
                reader, gate_base, up_base, q.spec, inter, hidden, w_s, s_s, b_s,
            )
        }
        GateUpWeights::Interleaved(ProjectionOffsets::Bf12(_)) => {
            unreachable!("BF12 not used in quantized/mixed loader")
        }
        GateUpWeights::Separate { gate, up } => {
            load_proj_into(reader, gate_base, gate, inter, hidden, base_off, dst)?;
            load_proj_into(reader, up_base, up, inter, hidden, base_off, dst)
        }
    }
}

fn vocab_chunk_stage_bytes(proj: ProjectionOffsets, chunk_rows: usize, hidden: usize) -> usize {
    match proj {
        ProjectionOffsets::Bf16(_) => align256(chunk_rows * hidden * 2),
        ProjectionOffsets::Quant(q) => {
            let w_b = align256(chunk_rows * q.spec.weight_row_bytes(hidden));
            let s_b = align256(chunk_rows * q.spec.scales_row_bytes(hidden));
            let b_b = if q.biases.is_some() {
                align256(chunk_rows * q.spec.biases_row_bytes(hidden))
            } else {
                0
            };
            w_b + s_b + b_b
        }
        ProjectionOffsets::Bf12(_) => unreachable!("BF12 uses dedicated vocab staging"),
    }
}

/// Maximum allowed worst-case per-row relative L2 error when packing BF12 weights.
const BF12_MAX_ROW_REL_L2_GATE: f64 = 1e-3;

fn validate_sampling_params(params: &SamplingParams) -> Result<(), ModelError> {
    if !params.temperature.is_finite()
        || !params.min_p.is_finite()
        || !params.top_p.is_finite()
        || !params.repetition_penalty.is_finite()
    {
        return Err(ModelError::Config(format!(
            "sampling parameters must be finite (T={}, min_p={}, top_p={}, rep_pen={})",
            params.temperature, params.min_p, params.top_p, params.repetition_penalty
        )));
    }
    Ok(())
}

impl Qwen35MetalModel {
    /// Load a checkpoint directory in BF16 using zero-cache-pollution Direct-IO (`F_NOCACHE`)
    /// into a single contiguous Metal weight slab (parallelized across up to 8 threads for
    /// `SharedSingleSlab`).
    pub fn load_dir(
        ctx: Arc<MetalContext>,
        dir: &Path,
        storage_mode: WeightStorageMode,
        no_cache: bool,
    ) -> Result<Self, ModelError> {
        Self::load_dir_with_precision(ctx, dir, storage_mode, no_cache, WeightPrecision::Bf16)
    }

    /// Load a checkpoint directory in BF16, BF12, or native MLX quantized mode
    /// (auto-detected when the checkpoint contains `.scales`/`.biases` or MLX quantization config).
    pub fn load_dir_with_precision(
        ctx: Arc<MetalContext>,
        dir: &Path,
        storage_mode: WeightStorageMode,
        no_cache: bool,
        weight_precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        let reader = DirectCheckpointReader::open(dir, no_cache)?;
        if reader.is_mlx_quantized && weight_precision == WeightPrecision::Bf12 {
            return Err(ModelError::Config(
                "cannot combine --bf12 with an already-quantized MLX checkpoint".into(),
            ));
        }
        if !reader.is_mlx_quantized && weight_precision == WeightPrecision::Quantized {
            return Err(ModelError::Config(format!(
                "checkpoint '{}' is not MLX-quantized (contains no .scales/.biases or quantization config)",
                dir.display()
            )));
        }
        let is_quant_ckpt = reader.is_mlx_quantized;
        let is_bf12 = !is_quant_ckpt && weight_precision == WeightPrecision::Bf12;

        let cfg = reader.config.clone();
        if cfg.vocab_size == 0 || cfg.num_hidden_layers == 0 || cfg.hidden_size == 0 {
            return Err(ModelError::Config(format!(
                "invalid model dimensions: vocab_size={}, num_hidden_layers={}, hidden_size={}",
                cfg.vocab_size, cfg.num_hidden_layers, cfg.hidden_size
            )));
        }
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            return Err(ModelError::Config(format!(
                "layer_types.len() ({}) != num_hidden_layers ({})",
                cfg.layer_types.len(),
                cfg.num_hidden_layers
            )));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 256 {
            return Err(ModelError::Config(format!(
                "unsupported attention head_dim {} (must be in 1..=256)",
                cfg.head_dim
            )));
        }
        let hk = cfg.linear_num_key_heads.unwrap_or(0);
        let hv = cfg.linear_num_value_heads.unwrap_or(0);
        let dk = cfg.linear_key_head_dim.unwrap_or(0);
        let dv = cfg.linear_value_head_dim.unwrap_or(0);
        let conv_kernel = cfg.conv_kernel_dim();
        if cfg.linear_attention_layers() > 0 {
            if hk == 0 || hv == 0 || !hv.is_multiple_of(hk) {
                return Err(ModelError::Config(format!(
                    "invalid GDN head counts hk={hk}, hv={hv}"
                )));
            }
            if dk == 0 || dk > 256 || dv == 0 || dv > 256 {
                return Err(ModelError::Config(format!(
                    "unsupported GDN head dims dk={dk}, dv={dv} (must be in 1..=256)"
                )));
            }
            if conv_kernel == 0 || conv_kernel > 8 {
                return Err(ModelError::Config(format!(
                    "unsupported GDN conv_kernel {conv_kernel} (must be in 1..=8)"
                )));
            }
        }

        let deltanet = DeltanetPipelines::new(&ctx)?;
        let attention = AttentionPipelines::new(&ctx)?;
        let mlp_head = MlpHeadPipelines::new(&ctx)?;
        let sample = SamplePipelines::new(&ctx)?;
        let bf12 = if is_bf12 {
            Some(Bf12Pipelines::new(&ctx)?)
        } else {
            None
        };

        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_proj_dim = if cfg.has_attn_output_gate() {
            q_dim * 2
        } else {
            q_dim
        };

        if is_bf12 {
            let linear_ok = cfg.linear_attention_layers() == 0 || val_dim.is_multiple_of(16);
            if !hidden.is_multiple_of(16)
                || !inter.is_multiple_of(16)
                || !q_dim.is_multiple_of(16)
                || !linear_ok
            {
                return Err(ModelError::Config(format!(
                    "BF12 mode requires hidden({hidden}), inter({inter}), q_dim({q_dim}), and val_dim({val_dim}) to be multiples of 16"
                )));
            }
        }

        // Phase 1: Plan exact 256B-aligned layout for BOTH slabs (`weight_slab` and `f32_slab`)
        // and validate every tensor shape against `config.json` before allocating.
        let mut weight_plan = SlabPlanner::new();
        let mut f32_plan = SlabPlanner::new();
        let mut nocopy_embed: Option<EmbedStorage> = None;

        let embed_slab_offsets: Option<ProjectionOffsets>;
        let embed_span: Option<(usize, usize)>;
        let lm_head_offsets: ProjectionOffsets;
        let lm_head_cs_radii_offset: Option<usize>;
        let lm_head_span_start: usize;
        let lm_head_span_end: usize;
        let final_norm_f32_offset: usize;
        let mut decode_weight_bytes: u64;
        let mut physical_decode_bytes: u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_weight_spans = Vec::with_capacity(cfg.num_hidden_layers);
        let quant: Option<QuantPipelines>;
        let quant_summary: Option<String>;
        let effective_precision: WeightPrecision;
        let embed_expected_bytes = cfg.vocab_size * hidden * 2;
        let lm_head_expected_bytes = embed_expected_bytes;

        if is_quant_ckpt {
            let mut quant_labels = BTreeSet::new();
            let mut any_quantized = false;

            let embed_spec = inspect_and_validate_proj(
                &reader,
                "embed_tokens",
                cfg.vocab_size,
                hidden,
                &mut quant_labels,
                &mut any_quantized,
            )?;
            if !cfg.tie_word_embeddings
                && embed_spec.is_none()
                && let Some(storage) = try_nocopy_embed_subrange(&ctx, &reader)?
            {
                nocopy_embed = Some(storage);
            }
            if nocopy_embed.is_none() {
                let s0 = align256(weight_plan.cursor);
                embed_slab_offsets = Some(reserve_proj(
                    &mut weight_plan,
                    embed_spec,
                    cfg.vocab_size,
                    hidden,
                ));
                embed_span = Some((s0, weight_plan.cursor));
            } else {
                embed_slab_offsets = None;
                embed_span = None;
            }

            let lm_head_spec = if cfg.tie_word_embeddings {
                embed_spec
            } else {
                inspect_and_validate_proj(
                    &reader,
                    "lm_head",
                    cfg.vocab_size,
                    hidden,
                    &mut quant_labels,
                    &mut any_quantized,
                )?
            };
            lm_head_span_start = if cfg.tie_word_embeddings {
                embed_span.expect("tied embed_tokens is in weight_slab").0
            } else {
                align256(weight_plan.cursor)
            };
            lm_head_offsets = if cfg.tie_word_embeddings {
                embed_slab_offsets.expect("tied embed_tokens is in weight_slab")
            } else {
                reserve_proj(&mut weight_plan, lm_head_spec, cfg.vocab_size, hidden)
            };
            lm_head_cs_radii_offset = None;
            lm_head_span_end = weight_plan.cursor;

            final_norm_f32_offset = f32_plan.reserve(hidden * 4);
            decode_weight_bytes = lm_head_expected_bytes as u64;
            physical_decode_bytes = proj_phys_bytes(lm_head_spec, cfg.vocab_size, hidden);

            for (i, layer_type) in cfg.layer_types.iter().enumerate() {
                let p = format!("layers.{i}");
                let input_layernorm = f32_plan.reserve(hidden * 4);
                let post_attention_layernorm = f32_plan.reserve(hidden * 4);
                let layer_start = align256(weight_plan.cursor);

                let mixer = if layer_type == "linear_attention" {
                    let s_qkv = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_qkv"),
                        conv_dim,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let s_z = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_z"),
                        val_dim,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let s_a = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_a"),
                        hv,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let s_b = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_b"),
                        hv,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let total_in_rows = conv_dim + val_dim + 2 * hv;
                    let in_proj = if s_qkv == s_z && s_qkv == s_a && s_qkv == s_b {
                        InProjWeights::Fused(reserve_proj(
                            &mut weight_plan,
                            s_qkv,
                            total_in_rows,
                            hidden,
                        ))
                    } else {
                        InProjWeights::Separate {
                            qkv: reserve_proj(&mut weight_plan, s_qkv, conv_dim, hidden),
                            z: reserve_proj(&mut weight_plan, s_z, val_dim, hidden),
                            a: reserve_proj(&mut weight_plan, s_a, hv, hidden),
                            b: reserve_proj(&mut weight_plan, s_b, hv, hidden),
                        }
                    };
                    let s_out = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.linear_attn.out_proj"),
                        hidden,
                        val_dim,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let out_proj = reserve_proj(&mut weight_plan, s_out, hidden, val_dim);
                    decode_weight_bytes += ((total_in_rows * hidden + hidden * val_dim) * 2) as u64;
                    physical_decode_bytes += proj_phys_bytes(s_qkv, conv_dim, hidden)
                        + proj_phys_bytes(s_z, val_dim, hidden)
                        + proj_phys_bytes(s_a, hv, hidden)
                        + proj_phys_bytes(s_b, hv, hidden)
                        + proj_phys_bytes(s_out, hidden, val_dim);

                    let conv_elems = conv_dim * conv_kernel;
                    let conv_entry =
                        reader.tensor_entry(&format!("{p}.linear_attn.conv1d.weight"))?;
                    let got_conv: usize = conv_entry.shape.iter().product();
                    if got_conv != conv_elems {
                        return Err(ModelError::Config(format!(
                            "{p}.linear_attn.conv1d.weight has {got_conv} elements, expected {conv_elems}"
                        )));
                    }
                    let conv1d_weight = f32_plan.reserve(conv_elems * 4);
                    let a_log = f32_plan.reserve(hv * 4);
                    let dt_bias = f32_plan.reserve(hv * 4);
                    let norm_weight = f32_plan.reserve(dv * 4);

                    MetalMixerOffsets::Linear(GdnSlabOffsets {
                        in_proj,
                        out_proj,
                        conv1d_weight,
                        a_log,
                        dt_bias,
                        norm_weight,
                    })
                } else {
                    let s_q = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.self_attn.q_proj"),
                        q_proj_dim,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let s_k = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.self_attn.k_proj"),
                        kv_dim,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let s_v = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.self_attn.v_proj"),
                        kv_dim,
                        hidden,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let total_qkv_rows = q_proj_dim + 2 * kv_dim;
                    let qkv = if s_q == s_k && s_q == s_v {
                        QkvWeights::Fused(reserve_proj(
                            &mut weight_plan,
                            s_q,
                            total_qkv_rows,
                            hidden,
                        ))
                    } else {
                        QkvWeights::Separate {
                            q: reserve_proj(&mut weight_plan, s_q, q_proj_dim, hidden),
                            k: reserve_proj(&mut weight_plan, s_k, kv_dim, hidden),
                            v: reserve_proj(&mut weight_plan, s_v, kv_dim, hidden),
                        }
                    };
                    let s_o = inspect_and_validate_proj(
                        &reader,
                        &format!("{p}.self_attn.o_proj"),
                        hidden,
                        q_dim,
                        &mut quant_labels,
                        &mut any_quantized,
                    )?;
                    let o_proj = reserve_proj(&mut weight_plan, s_o, hidden, q_dim);
                    decode_weight_bytes += ((total_qkv_rows * hidden + hidden * q_dim) * 2) as u64;
                    physical_decode_bytes += proj_phys_bytes(s_q, q_proj_dim, hidden)
                        + proj_phys_bytes(s_k, kv_dim, hidden)
                        + proj_phys_bytes(s_v, kv_dim, hidden)
                        + proj_phys_bytes(s_o, hidden, q_dim);

                    let q_norm = f32_plan.reserve(cfg.head_dim * 4);
                    let k_norm = f32_plan.reserve(cfg.head_dim * 4);

                    MetalMixerOffsets::Full(FullAttnSlabOffsets {
                        qkv,
                        o_proj,
                        q_norm,
                        k_norm,
                    })
                };

                let s_gate = inspect_and_validate_proj(
                    &reader,
                    &format!("{p}.mlp.gate_proj"),
                    inter,
                    hidden,
                    &mut quant_labels,
                    &mut any_quantized,
                )?;
                let s_up = inspect_and_validate_proj(
                    &reader,
                    &format!("{p}.mlp.up_proj"),
                    inter,
                    hidden,
                    &mut quant_labels,
                    &mut any_quantized,
                )?;
                let gate_up = if s_gate == s_up {
                    GateUpWeights::Interleaved(reserve_proj(
                        &mut weight_plan,
                        s_gate,
                        2 * inter,
                        hidden,
                    ))
                } else {
                    GateUpWeights::Separate {
                        gate: reserve_proj(&mut weight_plan, s_gate, inter, hidden),
                        up: reserve_proj(&mut weight_plan, s_up, inter, hidden),
                    }
                };
                let s_down = inspect_and_validate_proj(
                    &reader,
                    &format!("{p}.mlp.down_proj"),
                    hidden,
                    inter,
                    &mut quant_labels,
                    &mut any_quantized,
                )?;
                let down_proj = reserve_proj(&mut weight_plan, s_down, hidden, inter);
                decode_weight_bytes += ((2 * inter * hidden + hidden * inter) * 2) as u64;
                physical_decode_bytes += proj_phys_bytes(s_gate, inter, hidden)
                    + proj_phys_bytes(s_up, inter, hidden)
                    + proj_phys_bytes(s_down, hidden, inter);

                let layer_end = weight_plan.cursor;
                layer_weight_spans.push((layer_start, layer_end));
                layers.push(MetalLayerOffsets {
                    input_layernorm,
                    post_attention_layernorm,
                    mixer,
                    gate_up,
                    down_proj,
                });
            }

            if weight_precision == WeightPrecision::Quantized && !any_quantized {
                return Err(ModelError::Config(format!(
                    "checkpoint '{}' has no quantized text projections",
                    dir.display()
                )));
            }
            if any_quantized {
                quant = Some(QuantPipelines::new(&ctx)?);
                quant_summary = if quant_labels.len() == 1 {
                    quant_labels.into_iter().next()
                } else {
                    Some(format!(
                        "mixed({})",
                        quant_labels.into_iter().collect::<Vec<_>>().join(", ")
                    ))
                };
                effective_precision = WeightPrecision::Quantized;
            } else {
                quant = None;
                quant_summary = None;
                effective_precision = WeightPrecision::Bf16;
            }
        } else {
            if !cfg.tie_word_embeddings
                && let Some(storage) = try_nocopy_embed_subrange(&ctx, &reader)?
            {
                nocopy_embed = Some(storage);
            }

            let embed_bytes =
                validate_bf16_len(&reader, "embed_tokens.weight", cfg.vocab_size * hidden)?;
            if nocopy_embed.is_none() {
                let s0 = align256(weight_plan.cursor);
                embed_slab_offsets = Some(if is_bf12 {
                    ProjectionOffsets::Bf12(weight_plan.reserve_bf12(cfg.vocab_size, hidden))
                } else {
                    ProjectionOffsets::Bf16(weight_plan.reserve(embed_bytes))
                });
                embed_span = Some((s0, weight_plan.cursor));
            } else {
                embed_slab_offsets = None;
                embed_span = None;
            }

            let lm_head_bytes = if cfg.tie_word_embeddings {
                embed_bytes
            } else {
                validate_bf16_len(&reader, "lm_head.weight", cfg.vocab_size * hidden)?
            };
            lm_head_span_start = if cfg.tie_word_embeddings {
                embed_span.expect("tied embed_tokens is in weight_slab").0
            } else {
                align256(weight_plan.cursor)
            };
            lm_head_offsets = if cfg.tie_word_embeddings {
                embed_slab_offsets.expect("tied embed_tokens is in weight_slab")
            } else if is_bf12 {
                ProjectionOffsets::Bf12(weight_plan.reserve_bf12(cfg.vocab_size, hidden))
            } else {
                ProjectionOffsets::Bf16(weight_plan.reserve(lm_head_bytes))
            };
            lm_head_cs_radii_offset = if is_bf12 {
                Some(weight_plan.reserve(cfg.vocab_size * 2))
            } else {
                None
            };
            lm_head_span_end = weight_plan.cursor;

            final_norm_f32_offset = f32_plan.reserve(hidden * 4);
            decode_weight_bytes = lm_head_bytes as u64;
            // Greedy BF12 `lm_head` streams Plane 0 (`bf8` = 50% of BF16) + row `exp_base` + `cs_radii`.
            physical_decode_bytes = if is_bf12 {
                (cfg.vocab_size * hidden + cfg.vocab_size + cfg.vocab_size * 2) as u64
            } else {
                lm_head_bytes as u64
            };

            for (i, layer_type) in cfg.layer_types.iter().enumerate() {
                let p = format!("layers.{i}");
                let input_layernorm = f32_plan.reserve(hidden * 4);
                let post_attention_layernorm = f32_plan.reserve(hidden * 4);
                let layer_start = align256(weight_plan.cursor);

                let mixer = if layer_type == "linear_attention" {
                    let b_qkv = validate_bf16_len(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_qkv.weight"),
                        conv_dim * hidden,
                    )?;
                    let b_z = validate_bf16_len(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_z.weight"),
                        val_dim * hidden,
                    )?;
                    let b_a = validate_bf16_len(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_a.weight"),
                        hv * hidden,
                    )?;
                    let b_b = validate_bf16_len(
                        &reader,
                        &format!("{p}.linear_attn.in_proj_b.weight"),
                        hv * hidden,
                    )?;
                    let total_in_rows = conv_dim + val_dim + 2 * hv;
                    let total_in = b_qkv + b_z + b_a + b_b;
                    let in_proj = InProjWeights::Fused(if is_bf12 {
                        ProjectionOffsets::Bf12(weight_plan.reserve_bf12(total_in_rows, hidden))
                    } else {
                        ProjectionOffsets::Bf16(weight_plan.reserve(total_in))
                    });
                    let b_out = validate_bf16_len(
                        &reader,
                        &format!("{p}.linear_attn.out_proj.weight"),
                        hidden * val_dim,
                    )?;
                    let out_proj = if is_bf12 {
                        ProjectionOffsets::Bf12(weight_plan.reserve_bf12(hidden, val_dim))
                    } else {
                        ProjectionOffsets::Bf16(weight_plan.reserve(b_out))
                    };
                    decode_weight_bytes += (total_in + b_out) as u64;
                    physical_decode_bytes += if is_bf12 {
                        ((total_in + b_out) * 3 / 4 + total_in_rows + hidden) as u64
                    } else {
                        (total_in + b_out) as u64
                    };

                    let conv_elems = conv_dim * conv_kernel;
                    let conv_entry =
                        reader.tensor_entry(&format!("{p}.linear_attn.conv1d.weight"))?;
                    let got_conv: usize = conv_entry.shape.iter().product();
                    if got_conv != conv_elems {
                        return Err(ModelError::Config(format!(
                            "{p}.linear_attn.conv1d.weight has {got_conv} elements, expected {conv_elems}"
                        )));
                    }
                    let conv1d_weight = f32_plan.reserve(conv_elems * 4);
                    let a_log = f32_plan.reserve(hv * 4);
                    let dt_bias = f32_plan.reserve(hv * 4);
                    let norm_weight = f32_plan.reserve(dv * 4);

                    MetalMixerOffsets::Linear(GdnSlabOffsets {
                        in_proj,
                        out_proj,
                        conv1d_weight,
                        a_log,
                        dt_bias,
                        norm_weight,
                    })
                } else {
                    let b_q = validate_bf16_len(
                        &reader,
                        &format!("{p}.self_attn.q_proj.weight"),
                        q_proj_dim * hidden,
                    )?;
                    let b_k = validate_bf16_len(
                        &reader,
                        &format!("{p}.self_attn.k_proj.weight"),
                        kv_dim * hidden,
                    )?;
                    let b_v = validate_bf16_len(
                        &reader,
                        &format!("{p}.self_attn.v_proj.weight"),
                        kv_dim * hidden,
                    )?;
                    let total_qkv_rows = q_proj_dim + 2 * kv_dim;
                    let total_qkv = b_q + b_k + b_v;
                    let qkv = QkvWeights::Fused(if is_bf12 {
                        ProjectionOffsets::Bf12(weight_plan.reserve_bf12(total_qkv_rows, hidden))
                    } else {
                        ProjectionOffsets::Bf16(weight_plan.reserve(total_qkv))
                    });
                    let b_o = validate_bf16_len(
                        &reader,
                        &format!("{p}.self_attn.o_proj.weight"),
                        hidden * q_dim,
                    )?;
                    let o_proj = if is_bf12 {
                        ProjectionOffsets::Bf12(weight_plan.reserve_bf12(hidden, q_dim))
                    } else {
                        ProjectionOffsets::Bf16(weight_plan.reserve(b_o))
                    };
                    decode_weight_bytes += (total_qkv + b_o) as u64;
                    physical_decode_bytes += if is_bf12 {
                        ((total_qkv + b_o) * 3 / 4 + total_qkv_rows + hidden) as u64
                    } else {
                        (total_qkv + b_o) as u64
                    };

                    let q_norm = f32_plan.reserve(cfg.head_dim * 4);
                    let k_norm = f32_plan.reserve(cfg.head_dim * 4);

                    MetalMixerOffsets::Full(FullAttnSlabOffsets {
                        qkv,
                        o_proj,
                        q_norm,
                        k_norm,
                    })
                };

                let b_gate = validate_bf16_len(
                    &reader,
                    &format!("{p}.mlp.gate_proj.weight"),
                    inter * hidden,
                )?;
                let b_up =
                    validate_bf16_len(&reader, &format!("{p}.mlp.up_proj.weight"), inter * hidden)?;
                let gate_up = GateUpWeights::Interleaved(if is_bf12 {
                    ProjectionOffsets::Bf12(weight_plan.reserve_bf12(2 * inter, hidden))
                } else {
                    ProjectionOffsets::Bf16(weight_plan.reserve(b_gate + b_up))
                });
                let b_down = validate_bf16_len(
                    &reader,
                    &format!("{p}.mlp.down_proj.weight"),
                    hidden * inter,
                )?;
                let down_proj = if is_bf12 {
                    ProjectionOffsets::Bf12(weight_plan.reserve_bf12(hidden, inter))
                } else {
                    ProjectionOffsets::Bf16(weight_plan.reserve(b_down))
                };
                decode_weight_bytes += (b_gate + b_up + b_down) as u64;
                physical_decode_bytes += if is_bf12 {
                    ((b_gate + b_up + b_down) * 3 / 4 + 2 * inter + hidden) as u64
                } else {
                    (b_gate + b_up + b_down) as u64
                };

                let layer_end = weight_plan.cursor;
                layer_weight_spans.push((layer_start, layer_end));

                layers.push(MetalLayerOffsets {
                    input_layernorm,
                    post_attention_layernorm,
                    mixer,
                    gate_up,
                    down_proj,
                });
            }

            quant = None;
            quant_summary = None;
            effective_precision = weight_precision;
        }

        // Pre-flight working-set check so users on smaller-RAM Macs see a clear diagnostic.
        let slab_weight_bytes = weight_plan.total_bytes() as u64;
        let total_slab_bytes = slab_weight_bytes + f32_plan.total_bytes() as u64;
        let rec_max = ctx.device_info().recommended_max_working_set_bytes;
        if rec_max > 0 && total_slab_bytes > rec_max {
            eprintln!(
                "[merlin] warning: {:?} model weights ({:.2} GiB) exceed recommended GPU working set ({:.2} GiB); macOS may swap or throttle",
                effective_precision,
                total_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rec_max as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        // Phase 2A: Populate tiny F32 slab (norms, conv1d weights, GDN vectors — ~1.5 MB total).
        let mut f32_staging = ctx.alloc_shared(f32_plan.total_bytes())?;
        let f32_bytes = f32_staging.as_mut_slice::<u8>();

        let final_norm = read_folded_norm(&reader, "norm.weight")?;
        validate_f32_len(&final_norm, "norm.weight", hidden)?;
        copy_f32_to_bytes(
            &final_norm,
            &mut f32_bytes[final_norm_f32_offset..final_norm_f32_offset + hidden * 4],
        );

        for (i, layer) in layers.iter().enumerate() {
            let p = format!("layers.{i}");
            let k_in = format!("{p}.input_layernorm.weight");
            let in_ln = read_folded_norm(&reader, &k_in)?;
            validate_f32_len(&in_ln, &k_in, hidden)?;
            copy_f32_to_bytes(
                &in_ln,
                &mut f32_bytes[layer.input_layernorm..layer.input_layernorm + hidden * 4],
            );

            let k_post = format!("{p}.post_attention_layernorm.weight");
            let post_ln = read_folded_norm(&reader, &k_post)?;
            validate_f32_len(&post_ln, &k_post, hidden)?;
            copy_f32_to_bytes(
                &post_ln,
                &mut f32_bytes
                    [layer.post_attention_layernorm..layer.post_attention_layernorm + hidden * 4],
            );

            match &layer.mixer {
                MetalMixerOffsets::Linear(g) => {
                    let k_conv = format!("{p}.linear_attn.conv1d.weight");
                    let conv_w = reader.read_f32_vec(&k_conv)?;
                    validate_f32_len(&conv_w, &k_conv, conv_dim * conv_kernel)?;
                    copy_f32_to_bytes(
                        &conv_w,
                        &mut f32_bytes[g.conv1d_weight..g.conv1d_weight + conv_w.len() * 4],
                    );

                    let k_a = format!("{p}.linear_attn.A_log");
                    let a_log = reader.read_f32_vec(&k_a)?;
                    validate_f32_len(&a_log, &k_a, hv)?;
                    copy_f32_to_bytes(&a_log, &mut f32_bytes[g.a_log..g.a_log + hv * 4]);

                    let k_dt = format!("{p}.linear_attn.dt_bias");
                    let dt_bias = reader.read_f32_vec(&k_dt)?;
                    validate_f32_len(&dt_bias, &k_dt, hv)?;
                    copy_f32_to_bytes(&dt_bias, &mut f32_bytes[g.dt_bias..g.dt_bias + hv * 4]);

                    // IMPORTANT: `linear_attn.norm.weight` uses standard `* w` (NO `+1.0`!).
                    let k_norm = format!("{p}.linear_attn.norm.weight");
                    let norm_w = reader.read_f32_vec(&k_norm)?;
                    validate_f32_len(&norm_w, &k_norm, dv)?;
                    copy_f32_to_bytes(
                        &norm_w,
                        &mut f32_bytes[g.norm_weight..g.norm_weight + dv * 4],
                    );
                }
                MetalMixerOffsets::Full(a) => {
                    let k_qn = format!("{p}.self_attn.q_norm.weight");
                    let qn = read_folded_norm(&reader, &k_qn)?;
                    validate_f32_len(&qn, &k_qn, cfg.head_dim)?;
                    copy_f32_to_bytes(&qn, &mut f32_bytes[a.q_norm..a.q_norm + cfg.head_dim * 4]);

                    let k_kn = format!("{p}.self_attn.k_norm.weight");
                    let kn = read_folded_norm(&reader, &k_kn)?;
                    validate_f32_len(&kn, &k_kn, cfg.head_dim)?;
                    copy_f32_to_bytes(&kn, &mut f32_bytes[a.k_norm..a.k_norm + cfg.head_dim * 4]);
                }
            }
        }

        // Phase 2B: Populate the single giant weight slab (Quantized/mixed, BF12, or BF16).
        let row_bytes = hidden * 2;
        let inter_bytes = inter * row_bytes;
        let mut bf12_max_row_rel_l2 = 0.0f64;
        let weight_slab = if is_quant_ckpt {
            let load_layer_mixed = |idx: usize,
                                    base_off: usize,
                                    dst: &mut [u8]|
             -> Result<(), ModelError> {
                let layer = &layers[idx];
                let p = format!("layers.{idx}");
                match &layer.mixer {
                    MetalMixerOffsets::Linear(g) => {
                        let k_qkv = format!("{p}.linear_attn.in_proj_qkv");
                        let k_z = format!("{p}.linear_attn.in_proj_z");
                        let k_a = format!("{p}.linear_attn.in_proj_a");
                        let k_b = format!("{p}.linear_attn.in_proj_b");
                        match g.in_proj {
                            InProjWeights::Fused(proj) => load_stacked_projs_into(
                                &reader,
                                &[(&k_qkv, conv_dim), (&k_z, val_dim), (&k_a, hv), (&k_b, hv)],
                                proj,
                                hidden,
                                base_off,
                                dst,
                            )?,
                            InProjWeights::Separate { qkv, z, a, b } => {
                                load_proj_into(
                                    &reader, &k_qkv, qkv, conv_dim, hidden, base_off, dst,
                                )?;
                                load_proj_into(&reader, &k_z, z, val_dim, hidden, base_off, dst)?;
                                load_proj_into(&reader, &k_a, a, hv, hidden, base_off, dst)?;
                                load_proj_into(&reader, &k_b, b, hv, hidden, base_off, dst)?;
                            }
                        }
                        load_proj_into(
                            &reader,
                            &format!("{p}.linear_attn.out_proj"),
                            g.out_proj,
                            hidden,
                            val_dim,
                            base_off,
                            dst,
                        )?;
                    }
                    MetalMixerOffsets::Full(a) => {
                        let k_q = format!("{p}.self_attn.q_proj");
                        let k_k = format!("{p}.self_attn.k_proj");
                        let k_v = format!("{p}.self_attn.v_proj");
                        match a.qkv {
                            QkvWeights::Fused(proj) => load_stacked_projs_into(
                                &reader,
                                &[(&k_q, q_proj_dim), (&k_k, kv_dim), (&k_v, kv_dim)],
                                proj,
                                hidden,
                                base_off,
                                dst,
                            )?,
                            QkvWeights::Separate { q, k, v } => {
                                load_proj_into(
                                    &reader, &k_q, q, q_proj_dim, hidden, base_off, dst,
                                )?;
                                load_proj_into(&reader, &k_k, k, kv_dim, hidden, base_off, dst)?;
                                load_proj_into(&reader, &k_v, v, kv_dim, hidden, base_off, dst)?;
                            }
                        }
                        load_proj_into(
                            &reader,
                            &format!("{p}.self_attn.o_proj"),
                            a.o_proj,
                            hidden,
                            q_dim,
                            base_off,
                            dst,
                        )?;
                    }
                }
                load_gate_up_into(
                    &reader,
                    &format!("{p}.mlp.gate_proj"),
                    &format!("{p}.mlp.up_proj"),
                    layer.gate_up,
                    inter,
                    hidden,
                    base_off,
                    dst,
                )?;
                load_proj_into(
                    &reader,
                    &format!("{p}.mlp.down_proj"),
                    layer.down_proj,
                    hidden,
                    inter,
                    base_off,
                    dst,
                )
            };

            match storage_mode {
                WeightStorageMode::SharedSingleSlab => {
                    let mut slab = ctx.alloc_shared(weight_plan.total_bytes())?;
                    let all_bytes = slab.as_mut_slice::<u8>();

                    enum ParallelMixedJob<'a> {
                        Bf16Chunk {
                            base_key: &'static str,
                            byte_offset: usize,
                            dst: &'a mut [u8],
                        },
                        QuantChunk {
                            base_key: &'static str,
                            spec: QuantSpec,
                            row_start: usize,
                            w_dst: &'a mut [u8],
                            s_dst: &'a mut [u8],
                            b_dst: Option<&'a mut [u8]>,
                        },
                        Layer {
                            idx: usize,
                            base_off: usize,
                            dst: &'a mut [u8],
                        },
                    }

                    fn push_vocab_jobs<'a>(
                        jobs: &mut Vec<ParallelMixedJob<'a>>,
                        base_key: &'static str,
                        proj: ProjectionOffsets,
                        span_start: usize,
                        vocab_dst: &'a mut [u8],
                        vocab_size: usize,
                        hidden: usize,
                    ) {
                        let n_chunks = 8usize.min(vocab_size.max(1));
                        let chunk_rows = vocab_size.div_ceil(n_chunks);
                        match proj {
                            ProjectionOffsets::Bf16(off) => {
                                let rel = off - span_start;
                                let (_, s0) = vocab_dst.split_at_mut(rel);
                                let (all, _) = s0.split_at_mut(vocab_size * hidden * 2);
                                let mut row_cursor = 0usize;
                                for chunk in all.chunks_mut(chunk_rows * hidden * 2) {
                                    let rc = chunk.len() / (hidden * 2);
                                    jobs.push(ParallelMixedJob::Bf16Chunk {
                                        base_key,
                                        byte_offset: row_cursor * hidden * 2,
                                        dst: chunk,
                                    });
                                    row_cursor += rc;
                                }
                            }
                            ProjectionOffsets::Quant(q) => {
                                let (w_all, s_all, b_all) = split_quant_planes(
                                    vocab_dst, span_start, q, vocab_size, hidden,
                                );
                                let w_row = q.spec.weight_row_bytes(hidden);
                                let s_row = q.spec.scales_row_bytes(hidden);
                                let b_row = q.spec.biases_row_bytes(hidden);
                                let mut w_it = w_all.chunks_mut(chunk_rows * w_row);
                                let mut s_it = s_all.chunks_mut(chunk_rows * s_row);
                                let mut b_it = b_all.map(|ba| ba.chunks_mut(chunk_rows * b_row));
                                let mut row_cursor = 0usize;
                                while let (Some(w_c), Some(s_c)) = (w_it.next(), s_it.next()) {
                                    let b_c = b_it.as_mut().and_then(Iterator::next);
                                    let rc = w_c.len() / w_row;
                                    jobs.push(ParallelMixedJob::QuantChunk {
                                        base_key,
                                        spec: q.spec,
                                        row_start: row_cursor,
                                        w_dst: w_c,
                                        s_dst: s_c,
                                        b_dst: b_c,
                                    });
                                    row_cursor += rc;
                                }
                            }
                            ProjectionOffsets::Bf12(_) => unreachable!(),
                        }
                    }

                    let mut jobs: Vec<ParallelMixedJob<'_>> = Vec::with_capacity(layers.len() + 16);
                    let mut cursor = 0usize;
                    let mut rest = all_bytes;

                    if let (Some(proj), Some((s0, s1))) = (embed_slab_offsets, embed_span) {
                        let (_, after_pad) = rest.split_at_mut(s0 - cursor);
                        let (dst, rem) = after_pad.split_at_mut(s1 - s0);
                        push_vocab_jobs(
                            &mut jobs,
                            "embed_tokens",
                            proj,
                            s0,
                            dst,
                            cfg.vocab_size,
                            hidden,
                        );
                        cursor = s1;
                        rest = rem;
                    }
                    if !cfg.tie_word_embeddings {
                        let (_, after_pad) = rest.split_at_mut(lm_head_span_start - cursor);
                        let (dst, rem) =
                            after_pad.split_at_mut(lm_head_span_end - lm_head_span_start);
                        push_vocab_jobs(
                            &mut jobs,
                            "lm_head",
                            lm_head_offsets,
                            lm_head_span_start,
                            dst,
                            cfg.vocab_size,
                            hidden,
                        );
                        cursor = lm_head_span_end;
                        rest = rem;
                    }
                    for (idx, &(span_start, span_end)) in layer_weight_spans.iter().enumerate() {
                        let (_, after_pad) = rest.split_at_mut(span_start - cursor);
                        let (dst, rem) = after_pad.split_at_mut(span_end - span_start);
                        jobs.push(ParallelMixedJob::Layer {
                            idx,
                            base_off: span_start,
                            dst,
                        });
                        cursor = span_end;
                        rest = rem;
                    }

                    let num_workers = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8)
                        .min(jobs.len().max(1));
                    let queue = std::sync::Mutex::new(jobs);
                    let first_err: std::sync::Mutex<Option<ModelError>> =
                        std::sync::Mutex::new(None);
                    let reader_ref = &reader;
                    let load_layer_ref = &load_layer_mixed;

                    std::thread::scope(|s| {
                        for _ in 0..num_workers {
                            s.spawn(|| {
                                loop {
                                    if first_err.lock().unwrap().is_some() {
                                        break;
                                    }
                                    let job = queue.lock().unwrap().pop();
                                    let Some(job) = job else { break };
                                    let res: Result<(), ModelError> = match job {
                                        ParallelMixedJob::Bf16Chunk {
                                            base_key,
                                            byte_offset,
                                            dst,
                                        } => reader_ref
                                            .read_as_bf16_range_into(
                                                &format!("{base_key}.weight"),
                                                byte_offset,
                                                dst,
                                            )
                                            .map_err(Into::into),
                                        ParallelMixedJob::QuantChunk {
                                            base_key,
                                            spec,
                                            row_start,
                                            w_dst,
                                            s_dst,
                                            b_dst,
                                        } => (|| {
                                            reader_ref.read_raw_range_into(
                                                &format!("{base_key}.weight"),
                                                row_start * spec.weight_row_bytes(hidden),
                                                w_dst,
                                            )?;
                                            reader_ref.read_raw_range_into(
                                                &format!("{base_key}.scales"),
                                                row_start * spec.scales_row_bytes(hidden),
                                                s_dst,
                                            )?;
                                            if let Some(bd) = b_dst {
                                                reader_ref.read_raw_range_into(
                                                    &format!("{base_key}.biases"),
                                                    row_start * spec.biases_row_bytes(hidden),
                                                    bd,
                                                )?;
                                            }
                                            Ok(())
                                        })(),
                                        ParallelMixedJob::Layer { idx, base_off, dst } => {
                                            load_layer_ref(idx, base_off, dst)
                                        }
                                    };
                                    if let Err(e) = res {
                                        let mut slot = first_err.lock().unwrap();
                                        if slot.is_none() {
                                            *slot = Some(e);
                                        }
                                        break;
                                    }
                                }
                            });
                        }
                    });

                    if let Some(err) = first_err.into_inner().unwrap() {
                        return Err(err);
                    }
                    slab
                }
                WeightStorageMode::PrivateSingleSlab => {
                    let dst_slab = ctx.alloc_private(weight_plan.total_bytes())?;
                    let chunk_rows = 16_384usize.min(cfg.vocab_size.max(1));
                    let max_layer_bytes = layer_weight_spans
                        .iter()
                        .map(|&(s, e)| align256(e - s))
                        .max()
                        .unwrap_or(0);
                    let embed_stage = embed_slab_offsets
                        .map(|p| vocab_chunk_stage_bytes(p, chunk_rows, hidden))
                        .unwrap_or(0);
                    let lm_stage = vocab_chunk_stage_bytes(lm_head_offsets, chunk_rows, hidden);
                    let mut staging =
                        ctx.alloc_shared(max_layer_bytes.max(embed_stage).max(lm_stage).max(256))?;

                    let mut blit_chunked_vocab = |base_key: &str,
                                                  proj: ProjectionOffsets|
                     -> Result<(), ModelError> {
                        match proj {
                            ProjectionOffsets::Bf16(off) => {
                                let w_key = format!("{base_key}.weight");
                                let mut r0 = 0usize;
                                while r0 < cfg.vocab_size {
                                    let n = (cfg.vocab_size - r0).min(chunk_rows);
                                    let len = n * hidden * 2;
                                    reader.read_as_bf16_range_into(
                                        &w_key,
                                        r0 * hidden * 2,
                                        &mut staging.as_mut_slice::<u8>()[..len],
                                    )?;
                                    let batch = ctx.begin_batch()?;
                                    batch.blit_copy(
                                        &staging,
                                        0,
                                        &dst_slab,
                                        off + r0 * hidden * 2,
                                        len.next_multiple_of(4),
                                    )?;
                                    batch.commit_and_wait()?;
                                    r0 += n;
                                }
                            }
                            ProjectionOffsets::Quant(q) => {
                                let w_key = format!("{base_key}.weight");
                                let s_key = format!("{base_key}.scales");
                                let b_key = format!("{base_key}.biases");
                                let w_row = q.spec.weight_row_bytes(hidden);
                                let s_row = q.spec.scales_row_bytes(hidden);
                                let b_row = q.spec.biases_row_bytes(hidden);
                                let mut r0 = 0usize;
                                while r0 < cfg.vocab_size {
                                    let n = (cfg.vocab_size - r0).min(chunk_rows);
                                    let w_len = n * w_row;
                                    let s_len = n * s_row;
                                    let b_len = n * b_row;
                                    let s_stage = align256(w_len);
                                    let b_stage = align256(s_stage + s_len);
                                    {
                                        let buf = staging.as_mut_slice::<u8>();
                                        let (w_part, rest1) = buf.split_at_mut(s_stage);
                                        let (s_part, rest2) = rest1.split_at_mut(b_stage - s_stage);
                                        reader.read_raw_range_into(
                                            &w_key,
                                            r0 * w_row,
                                            &mut w_part[..w_len],
                                        )?;
                                        reader.read_raw_range_into(
                                            &s_key,
                                            r0 * s_row,
                                            &mut s_part[..s_len],
                                        )?;
                                        if q.biases.is_some() {
                                            reader.read_raw_range_into(
                                                &b_key,
                                                r0 * b_row,
                                                &mut rest2[..b_len],
                                            )?;
                                        }
                                    }
                                    let batch = ctx.begin_batch()?;
                                    batch.blit_copy(
                                        &staging,
                                        0,
                                        &dst_slab,
                                        q.w + r0 * w_row,
                                        w_len.next_multiple_of(4),
                                    )?;
                                    batch.blit_copy(
                                        &staging,
                                        s_stage,
                                        &dst_slab,
                                        q.scales + r0 * s_row,
                                        s_len.next_multiple_of(4),
                                    )?;
                                    if let Some(b_off) = q.biases {
                                        batch.blit_copy(
                                            &staging,
                                            b_stage,
                                            &dst_slab,
                                            b_off + r0 * b_row,
                                            b_len.next_multiple_of(4),
                                        )?;
                                    }
                                    batch.commit_and_wait()?;
                                    r0 += n;
                                }
                            }
                            ProjectionOffsets::Bf12(_) => unreachable!(),
                        }
                        Ok(())
                    };

                    if let Some(proj) = embed_slab_offsets {
                        blit_chunked_vocab("embed_tokens", proj)?;
                    }
                    if !cfg.tie_word_embeddings {
                        blit_chunked_vocab("lm_head", lm_head_offsets)?;
                    }
                    for (idx, &(span_start, span_end)) in layer_weight_spans.iter().enumerate() {
                        let len = span_end - span_start;
                        load_layer_mixed(
                            idx,
                            span_start,
                            &mut staging.as_mut_slice::<u8>()[..len],
                        )?;
                        let batch = ctx.begin_batch()?;
                        batch.blit_copy(
                            &staging,
                            0,
                            &dst_slab,
                            span_start,
                            len.next_multiple_of(4),
                        )?;
                        batch.commit_and_wait()?;
                    }
                    dst_slab
                }
            }
        } else if is_bf12 {
            let lm_key = if cfg.tie_word_embeddings {
                "embed_tokens.weight"
            } else {
                "lm_head.weight"
            };
            let lm_bf12 = expect_bf12(lm_head_offsets);
            let cs_radii_off = lm_head_cs_radii_offset.expect("BF12 lm_head has cs_radii");
            let untied_embed_in_slab = if !cfg.tie_word_embeddings {
                embed_slab_offsets.map(expect_bf12)
            } else {
                None
            };

            let pack_layer_bf12 =
                |idx: usize, base_off: usize, dst: &mut [u8]| -> Result<f64, ModelError> {
                    let layer = &layers[idx];
                    let p = format!("layers.{idx}");
                    let mut lmax = 0.0f64;
                    let mut bump = |e: f64| {
                        if e > lmax {
                            lmax = e;
                        }
                    };
                    match &layer.mixer {
                        MetalMixerOffsets::Linear(g) => {
                            let in_off = expect_bf12(g.in_proj.expect_fused());
                            let total_in_rows = conv_dim + val_dim + 2 * hv;
                            let (bf8, m4, eb) =
                                split_bf12_planes(dst, base_off, in_off, total_in_rows, hidden);
                            let half_h = hidden / 2;
                            let mut r = 0usize;
                            for (sub_key, rows) in [
                                (format!("{p}.linear_attn.in_proj_qkv.weight"), conv_dim),
                                (format!("{p}.linear_attn.in_proj_z.weight"), val_dim),
                                (format!("{p}.linear_attn.in_proj_a.weight"), hv),
                                (format!("{p}.linear_attn.in_proj_b.weight"), hv),
                            ] {
                                bump(pack_bf12_tensor_rows_striped(
                                    &reader,
                                    &sub_key,
                                    0,
                                    rows,
                                    hidden,
                                    &mut bf8[r * hidden..(r + rows) * hidden],
                                    &mut m4[r * half_h..(r + rows) * half_h],
                                    &mut eb[r..r + rows],
                                    None,
                                )?);
                                r += rows;
                            }
                            let out_off = expect_bf12(g.out_proj);
                            let (bf8, m4, eb) =
                                split_bf12_planes(dst, base_off, out_off, hidden, val_dim);
                            bump(pack_bf12_tensor_rows_striped(
                                &reader,
                                &format!("{p}.linear_attn.out_proj.weight"),
                                0,
                                hidden,
                                val_dim,
                                bf8,
                                m4,
                                eb,
                                None,
                            )?);
                        }
                        MetalMixerOffsets::Full(a) => {
                            let qkv_off = expect_bf12(a.qkv.expect_fused());
                            let total_qkv_rows = q_proj_dim + 2 * kv_dim;
                            let (bf8, m4, eb) =
                                split_bf12_planes(dst, base_off, qkv_off, total_qkv_rows, hidden);
                            let half_h = hidden / 2;
                            let mut r = 0usize;
                            for (sub_key, rows) in [
                                (format!("{p}.self_attn.q_proj.weight"), q_proj_dim),
                                (format!("{p}.self_attn.k_proj.weight"), kv_dim),
                                (format!("{p}.self_attn.v_proj.weight"), kv_dim),
                            ] {
                                bump(pack_bf12_tensor_rows_striped(
                                    &reader,
                                    &sub_key,
                                    0,
                                    rows,
                                    hidden,
                                    &mut bf8[r * hidden..(r + rows) * hidden],
                                    &mut m4[r * half_h..(r + rows) * half_h],
                                    &mut eb[r..r + rows],
                                    None,
                                )?);
                                r += rows;
                            }
                            let o_off = expect_bf12(a.o_proj);
                            let (bf8, m4, eb) =
                                split_bf12_planes(dst, base_off, o_off, hidden, q_dim);
                            bump(pack_bf12_tensor_rows_striped(
                                &reader,
                                &format!("{p}.self_attn.o_proj.weight"),
                                0,
                                hidden,
                                q_dim,
                                bf8,
                                m4,
                                eb,
                                None,
                            )?);
                        }
                    }
                    let gu_off = expect_bf12(layer.gate_up.expect_interleaved());
                    let (bf8, m4, eb) = split_bf12_planes(dst, base_off, gu_off, 2 * inter, hidden);
                    bump(pack_bf12_gate_up_striped(
                        &reader,
                        &format!("{p}.mlp.gate_proj.weight"),
                        &format!("{p}.mlp.up_proj.weight"),
                        inter,
                        hidden,
                        bf8,
                        m4,
                        eb,
                    )?);
                    let down_off = expect_bf12(layer.down_proj);
                    let (bf8, m4, eb) = split_bf12_planes(dst, base_off, down_off, hidden, inter);
                    bump(pack_bf12_tensor_rows_striped(
                        &reader,
                        &format!("{p}.mlp.down_proj.weight"),
                        0,
                        hidden,
                        inter,
                        bf8,
                        m4,
                        eb,
                        None,
                    )?);
                    Ok(lmax)
                };

            match storage_mode {
                WeightStorageMode::SharedSingleSlab => {
                    let mut slab = ctx.alloc_shared(weight_plan.total_bytes())?;
                    let all_bytes = slab.as_mut_slice::<u8>();

                    enum ParallelBf12Job<'a> {
                        UntiedEmbed {
                            base_off: usize,
                            off: Bf12Offsets,
                            dst: &'a mut [u8],
                        },
                        LmHeadChunk {
                            row_start: usize,
                            row_count: usize,
                            bf8: &'a mut [u8],
                            m4: &'a mut [u8],
                            eb: &'a mut [u8],
                            radii: &'a mut [u8],
                        },
                        Layer {
                            idx: usize,
                            base_off: usize,
                            dst: &'a mut [u8],
                        },
                    }

                    let mut jobs: Vec<ParallelBf12Job<'_>> = Vec::with_capacity(layers.len() + 10);
                    let mut cursor = 0usize;
                    let mut rest = all_bytes;

                    if let Some(off) = untied_embed_in_slab {
                        let embed_end = off.eb + cfg.vocab_size;
                        let (_, after_pad) = rest.split_at_mut(off.bf8 - cursor);
                        let (dst, rem) = after_pad.split_at_mut(embed_end - off.bf8);
                        jobs.push(ParallelBf12Job::UntiedEmbed {
                            base_off: off.bf8,
                            off,
                            dst,
                        });
                        cursor = embed_end;
                        rest = rem;
                    }

                    // Carve `lm_head` span into 8 parallel row stripes (bf8 + m4 + eb + cs_radii)!
                    {
                        let (_, after_pad) = rest.split_at_mut(lm_head_span_start - cursor);
                        let (lm_dst, rem) =
                            after_pad.split_at_mut(lm_head_span_end - lm_head_span_start);
                        let v = cfg.vocab_size;
                        let half_h = hidden / 2;
                        let bf8_rel = lm_bf12.bf8 - lm_head_span_start;
                        let (_, s0) = lm_dst.split_at_mut(bf8_rel);
                        let (bf8_all, s1) = s0.split_at_mut(v * hidden);
                        let m4_gap = (lm_bf12.m4 - lm_head_span_start) - (bf8_rel + v * hidden);
                        let (_, s2) = s1.split_at_mut(m4_gap);
                        let (m4_all, s3) = s2.split_at_mut(v * half_h);
                        let eb_gap = (lm_bf12.eb - lm_head_span_start)
                            - ((lm_bf12.m4 - lm_head_span_start) + v * half_h);
                        let (_, s4) = s3.split_at_mut(eb_gap);
                        let (eb_all, s5) = s4.split_at_mut(v);
                        let rad_gap = (cs_radii_off - lm_head_span_start)
                            - ((lm_bf12.eb - lm_head_span_start) + v);
                        let (_, s6) = s5.split_at_mut(rad_gap);
                        let (rad_all, _) = s6.split_at_mut(v * 2);

                        let n_chunks = 8usize.min(v.max(1));
                        let chunk_rows = v.div_ceil(n_chunks);
                        let mut row_cursor = 0usize;
                        for (((bf8_c, m4_c), eb_c), rad_c) in bf8_all
                            .chunks_mut(chunk_rows * hidden)
                            .zip(m4_all.chunks_mut(chunk_rows * half_h))
                            .zip(eb_all.chunks_mut(chunk_rows))
                            .zip(rad_all.chunks_mut(chunk_rows * 2))
                        {
                            let rc = eb_c.len();
                            jobs.push(ParallelBf12Job::LmHeadChunk {
                                row_start: row_cursor,
                                row_count: rc,
                                bf8: bf8_c,
                                m4: m4_c,
                                eb: eb_c,
                                radii: rad_c,
                            });
                            row_cursor += rc;
                        }
                        cursor = lm_head_span_end;
                        rest = rem;
                    }

                    for (idx, &(span_start, span_end)) in layer_weight_spans.iter().enumerate() {
                        let (_, after_pad) = rest.split_at_mut(span_start - cursor);
                        let (dst, rem) = after_pad.split_at_mut(span_end - span_start);
                        jobs.push(ParallelBf12Job::Layer {
                            idx,
                            base_off: span_start,
                            dst,
                        });
                        cursor = span_end;
                        rest = rem;
                    }

                    let num_workers = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8)
                        .min(jobs.len().max(1));
                    let queue = std::sync::Mutex::new(jobs);
                    let first_err: std::sync::Mutex<Option<ModelError>> =
                        std::sync::Mutex::new(None);
                    let max_err_lock = std::sync::Mutex::new(0.0f64);
                    let reader_ref = &reader;
                    let final_norm_ref = &final_norm;
                    let pack_layer_ref = &pack_layer_bf12;

                    std::thread::scope(|s| {
                        for _ in 0..num_workers {
                            s.spawn(|| {
                                let mut local_max = 0.0f64;
                                loop {
                                    if first_err.lock().unwrap().is_some() {
                                        break;
                                    }
                                    let job = queue.lock().unwrap().pop();
                                    let Some(job) = job else { break };
                                    let res: Result<f64, ModelError> = match job {
                                        ParallelBf12Job::UntiedEmbed { base_off, off, dst } => {
                                            let (bf8, m4, eb) = split_bf12_planes(
                                                dst,
                                                base_off,
                                                off,
                                                cfg.vocab_size,
                                                hidden,
                                            );
                                            pack_bf12_tensor_rows_striped(
                                                reader_ref,
                                                "embed_tokens.weight",
                                                0,
                                                cfg.vocab_size,
                                                hidden,
                                                bf8,
                                                m4,
                                                eb,
                                                None,
                                            )
                                        }
                                        ParallelBf12Job::LmHeadChunk {
                                            row_start,
                                            row_count,
                                            bf8,
                                            m4,
                                            eb,
                                            radii,
                                        } => pack_bf12_tensor_rows_striped(
                                            reader_ref,
                                            lm_key,
                                            row_start,
                                            row_count,
                                            hidden,
                                            bf8,
                                            m4,
                                            eb,
                                            Some((radii, final_norm_ref)),
                                        ),
                                        ParallelBf12Job::Layer { idx, base_off, dst } => {
                                            pack_layer_ref(idx, base_off, dst)
                                        }
                                    };
                                    match res {
                                        Ok(e) => {
                                            if e > local_max {
                                                local_max = e;
                                            }
                                        }
                                        Err(e) => {
                                            let mut slot = first_err.lock().unwrap();
                                            if slot.is_none() {
                                                *slot = Some(e);
                                            }
                                            break;
                                        }
                                    }
                                }
                                let mut g = max_err_lock.lock().unwrap();
                                if local_max > *g {
                                    *g = local_max;
                                }
                            });
                        }
                    });

                    if let Some(err) = first_err.into_inner().unwrap() {
                        return Err(err);
                    }
                    bf12_max_row_rel_l2 = max_err_lock.into_inner().unwrap();
                    slab
                }
                WeightStorageMode::PrivateSingleSlab => {
                    let dst_slab = ctx.alloc_private(weight_plan.total_bytes())?;
                    // Bounded staging buffer: large enough for one full layer (~180 MiB max)
                    // or a 16,384-row lm_head chunk (~64 MiB), avoiding peak RAM inflation.
                    let max_layer_bytes = layer_weight_spans
                        .iter()
                        .map(|&(s, e)| e - s)
                        .max()
                        .unwrap_or(0);
                    let chunk_rows = 16_384usize.min(cfg.vocab_size.max(1));
                    let chunk_stage_bytes = align256(chunk_rows * hidden)
                        + align256(chunk_rows * (hidden / 2))
                        + align256(chunk_rows)
                        + align256(chunk_rows * 2);
                    let mut staging =
                        ctx.alloc_shared(max_layer_bytes.max(chunk_stage_bytes).max(256))?;

                    let mut blit_chunked_bf12_vocab =
                        |key: &str,
                         off: Bf12Offsets,
                         cs_off: Option<usize>|
                         -> Result<(), ModelError> {
                            let half_h = hidden / 2;
                            let mut r0 = 0usize;
                            while r0 < cfg.vocab_size {
                                let n = (cfg.vocab_size - r0).min(chunk_rows);
                                let bf8_len = n * hidden;
                                let m4_len = n * half_h;
                                let eb_len = n;
                                let rad_len = n * 2;
                                let m4_s = align256(bf8_len);
                                let eb_s = align256(m4_s + m4_len);
                                let rad_s = align256(eb_s + eb_len);
                                {
                                    let buf = staging.as_mut_slice::<u8>();
                                    let (bf8_part, rest1) = buf.split_at_mut(m4_s);
                                    let (m4_part, rest2) = rest1.split_at_mut(eb_s - m4_s);
                                    let (eb_part, rest3) = rest2.split_at_mut(rad_s - eb_s);
                                    let err = pack_bf12_tensor_rows_striped(
                                        &reader,
                                        key,
                                        r0,
                                        n,
                                        hidden,
                                        &mut bf8_part[..bf8_len],
                                        &mut m4_part[..m4_len],
                                        &mut eb_part[..eb_len],
                                        cs_off.map(|_| {
                                            (&mut rest3[..rad_len], final_norm.as_slice())
                                        }),
                                    )?;
                                    if err > bf12_max_row_rel_l2 {
                                        bf12_max_row_rel_l2 = err;
                                    }
                                }
                                let batch = ctx.begin_batch()?;
                                batch.blit_copy(
                                    &staging,
                                    0,
                                    &dst_slab,
                                    off.bf8 + r0 * hidden,
                                    bf8_len,
                                )?;
                                batch.blit_copy(
                                    &staging,
                                    m4_s,
                                    &dst_slab,
                                    off.m4 + r0 * half_h,
                                    m4_len,
                                )?;
                                batch.blit_copy(
                                    &staging,
                                    eb_s,
                                    &dst_slab,
                                    off.eb + r0,
                                    eb_len.next_multiple_of(4),
                                )?;
                                if let Some(co) = cs_off {
                                    batch.blit_copy(
                                        &staging,
                                        rad_s,
                                        &dst_slab,
                                        co + r0 * 2,
                                        rad_len.next_multiple_of(4),
                                    )?;
                                }
                                batch.commit_and_wait()?;
                                r0 += n;
                            }
                            Ok(())
                        };

                    if let Some(off) = untied_embed_in_slab {
                        blit_chunked_bf12_vocab("embed_tokens.weight", off, None)?;
                    }
                    blit_chunked_bf12_vocab(lm_key, lm_bf12, Some(cs_radii_off))?;

                    for (idx, &(span_start, span_end)) in layer_weight_spans.iter().enumerate() {
                        let len = span_end - span_start;
                        let err = pack_layer_bf12(
                            idx,
                            span_start,
                            &mut staging.as_mut_slice::<u8>()[..len],
                        )?;
                        if err > bf12_max_row_rel_l2 {
                            bf12_max_row_rel_l2 = err;
                        }
                        let batch = ctx.begin_batch()?;
                        batch.blit_copy(&staging, 0, &dst_slab, span_start, len)?;
                        batch.commit_and_wait()?;
                    }
                    dst_slab
                }
            }
        } else {
            let embed_slab_offset = embed_slab_offsets.map(expect_bf16);
            let lm_head_slab_offset = expect_bf16(lm_head_offsets);
            match storage_mode {
                WeightStorageMode::SharedSingleSlab => {
                    let mut slab = ctx.alloc_shared(weight_plan.total_bytes())?;
                    let all_bytes = slab.as_mut_slice::<u8>();

                    enum ParallelJob<'a> {
                        SingleTensor {
                            key: &'static str,
                            dst: &'a mut [u8],
                        },
                        Layer {
                            idx: usize,
                            base_off: usize,
                            dst: &'a mut [u8],
                        },
                    }

                    // Carve strictly monotonic, non-overlapping mutable slices (100% safe Rust).
                    let mut jobs: Vec<ParallelJob<'_>> = Vec::with_capacity(layers.len() + 2);
                    let mut cursor = 0usize;
                    let mut rest = all_bytes;

                    if let Some(off) = embed_slab_offset {
                        let (_, after_pad) = rest.split_at_mut(off - cursor);
                        let (dst, rem) = after_pad.split_at_mut(embed_expected_bytes);
                        jobs.push(ParallelJob::SingleTensor {
                            key: "embed_tokens.weight",
                            dst,
                        });
                        cursor = off + embed_expected_bytes;
                        rest = rem;
                    }
                    if !cfg.tie_word_embeddings {
                        let (_, after_pad) = rest.split_at_mut(lm_head_slab_offset - cursor);
                        let (dst, rem) = after_pad.split_at_mut(lm_head_expected_bytes);
                        jobs.push(ParallelJob::SingleTensor {
                            key: "lm_head.weight",
                            dst,
                        });
                        cursor = lm_head_slab_offset + lm_head_expected_bytes;
                        rest = rem;
                    }
                    for (idx, &(span_start, span_end)) in layer_weight_spans.iter().enumerate() {
                        let (_, after_pad) = rest.split_at_mut(span_start - cursor);
                        let (dst, rem) = after_pad.split_at_mut(span_end - span_start);
                        jobs.push(ParallelJob::Layer {
                            idx,
                            base_off: span_start,
                            dst,
                        });
                        cursor = span_end;
                        rest = rem;
                    }

                    let num_workers = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8)
                        .min(jobs.len().max(1));
                    let queue = std::sync::Mutex::new(jobs);
                    let first_err: std::sync::Mutex<Option<ModelError>> =
                        std::sync::Mutex::new(None);
                    let layers_ref = &layers;
                    let reader_ref = &reader;

                    std::thread::scope(|s| {
                        for _ in 0..num_workers {
                            s.spawn(|| {
                                loop {
                                    if first_err.lock().unwrap().is_some() {
                                        break;
                                    }
                                    let job = queue.lock().unwrap().pop();
                                    let Some(job) = job else { break };
                                    let res: Result<(), ModelError> = match job {
                                        ParallelJob::SingleTensor { key, dst } => reader_ref
                                            .read_as_bf16_into(key, dst)
                                            .map_err(Into::into),
                                        ParallelJob::Layer { idx, base_off, dst } => {
                                            let layer = &layers_ref[idx];
                                            let p = format!("layers.{idx}");
                                            let r: Result<(), ModelError> = (|| {
                                                match &layer.mixer {
                                                    MetalMixerOffsets::Linear(g) => {
                                                        let k_qkv = format!(
                                                            "{p}.linear_attn.in_proj_qkv.weight"
                                                        );
                                                        let k_z = format!(
                                                            "{p}.linear_attn.in_proj_z.weight"
                                                        );
                                                        let k_a = format!(
                                                            "{p}.linear_attn.in_proj_a.weight"
                                                        );
                                                        let k_b = format!(
                                                            "{p}.linear_attn.in_proj_b.weight"
                                                        );
                                                        let b_qkv = conv_dim * hidden * 2;
                                                        let b_z = val_dim * hidden * 2;
                                                        let b_a = hv * hidden * 2;
                                                        let b_b = hv * hidden * 2;
                                                        let in_rel =
                                                            expect_bf16(g.in_proj.expect_fused())
                                                                - base_off;
                                                        let in_dst = &mut dst[in_rel
                                                            ..in_rel + b_qkv + b_z + b_a + b_b];
                                                        reader_ref.read_as_bf16_into(
                                                            &k_qkv,
                                                            &mut in_dst[..b_qkv],
                                                        )?;
                                                        reader_ref.read_as_bf16_into(
                                                            &k_z,
                                                            &mut in_dst[b_qkv..b_qkv + b_z],
                                                        )?;
                                                        reader_ref.read_as_bf16_into(
                                                            &k_a,
                                                            &mut in_dst
                                                                [b_qkv + b_z..b_qkv + b_z + b_a],
                                                        )?;
                                                        reader_ref.read_as_bf16_into(
                                                            &k_b,
                                                            &mut in_dst[b_qkv + b_z + b_a..],
                                                        )?;

                                                        let b_out = hidden * val_dim * 2;
                                                        let out_rel =
                                                            expect_bf16(g.out_proj) - base_off;
                                                        reader_ref.read_as_bf16_into(
                                                            &format!(
                                                                "{p}.linear_attn.out_proj.weight"
                                                            ),
                                                            &mut dst[out_rel..out_rel + b_out],
                                                        )?;
                                                    }
                                                    MetalMixerOffsets::Full(a) => {
                                                        let k_q =
                                                            format!("{p}.self_attn.q_proj.weight");
                                                        let k_k =
                                                            format!("{p}.self_attn.k_proj.weight");
                                                        let k_v =
                                                            format!("{p}.self_attn.v_proj.weight");
                                                        let b_q = q_proj_dim * hidden * 2;
                                                        let b_k = kv_dim * hidden * 2;
                                                        let b_v = kv_dim * hidden * 2;
                                                        let qkv_rel =
                                                            expect_bf16(a.qkv.expect_fused())
                                                                - base_off;
                                                        let qkv_dst = &mut dst
                                                            [qkv_rel..qkv_rel + b_q + b_k + b_v];
                                                        reader_ref.read_as_bf16_into(
                                                            &k_q,
                                                            &mut qkv_dst[..b_q],
                                                        )?;
                                                        reader_ref.read_as_bf16_into(
                                                            &k_k,
                                                            &mut qkv_dst[b_q..b_q + b_k],
                                                        )?;
                                                        reader_ref.read_as_bf16_into(
                                                            &k_v,
                                                            &mut qkv_dst[b_q + b_k..],
                                                        )?;

                                                        let b_o = hidden * q_dim * 2;
                                                        let o_rel =
                                                            expect_bf16(a.o_proj) - base_off;
                                                        reader_ref.read_as_bf16_into(
                                                            &format!("{p}.self_attn.o_proj.weight"),
                                                            &mut dst[o_rel..o_rel + b_o],
                                                        )?;
                                                    }
                                                }
                                                let gu_rel =
                                                    expect_bf16(layer.gate_up.expect_interleaved())
                                                        - base_off;
                                                interleave_gate_up_striped(
                                                    reader_ref,
                                                    &format!("{p}.mlp.gate_proj.weight"),
                                                    &format!("{p}.mlp.up_proj.weight"),
                                                    inter,
                                                    row_bytes,
                                                    &mut dst[gu_rel..gu_rel + 2 * inter_bytes],
                                                )?;
                                                let b_down = hidden * inter * 2;
                                                let down_rel =
                                                    expect_bf16(layer.down_proj) - base_off;
                                                reader_ref.read_as_bf16_into(
                                                    &format!("{p}.mlp.down_proj.weight"),
                                                    &mut dst[down_rel..down_rel + b_down],
                                                )?;
                                                Ok(())
                                            })(
                                            );
                                            r
                                        }
                                    };
                                    if let Err(e) = res {
                                        let mut slot = first_err.lock().unwrap();
                                        if slot.is_none() {
                                            *slot = Some(e);
                                        }
                                        break;
                                    }
                                }
                            });
                        }
                    });

                    if let Some(err) = first_err.into_inner().unwrap() {
                        return Err(err);
                    }
                    slab
                }
                WeightStorageMode::PrivateSingleSlab => {
                    let mut bf16_writer =
                        SlabWriter::new(&ctx, weight_plan.total_bytes(), storage_mode)?;
                    if let Some(off) = embed_slab_offset {
                        bf16_writer.write_bf16_tensor_from_reader(
                            &reader,
                            off,
                            "embed_tokens.weight",
                            embed_expected_bytes,
                        )?;
                    }
                    if !cfg.tie_word_embeddings {
                        bf16_writer.write_bf16_tensor_from_reader(
                            &reader,
                            lm_head_slab_offset,
                            "lm_head.weight",
                            lm_head_expected_bytes,
                        )?;
                    }
                    for (i, layer) in layers.iter().enumerate() {
                        let p = format!("layers.{i}");
                        match &layer.mixer {
                            MetalMixerOffsets::Linear(g) => {
                                let in_off = expect_bf16(g.in_proj.expect_fused());
                                let b_qkv = conv_dim * hidden * 2;
                                let b_z = val_dim * hidden * 2;
                                let b_a = hv * hidden * 2;
                                let b_b = hv * hidden * 2;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    in_off,
                                    &format!("{p}.linear_attn.in_proj_qkv.weight"),
                                    b_qkv,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    in_off + b_qkv,
                                    &format!("{p}.linear_attn.in_proj_z.weight"),
                                    b_z,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    in_off + b_qkv + b_z,
                                    &format!("{p}.linear_attn.in_proj_a.weight"),
                                    b_a,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    in_off + b_qkv + b_z + b_a,
                                    &format!("{p}.linear_attn.in_proj_b.weight"),
                                    b_b,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    expect_bf16(g.out_proj),
                                    &format!("{p}.linear_attn.out_proj.weight"),
                                    hidden * val_dim * 2,
                                )?;
                            }
                            MetalMixerOffsets::Full(a) => {
                                let qkv_off = expect_bf16(a.qkv.expect_fused());
                                let b_q = q_proj_dim * hidden * 2;
                                let b_k = kv_dim * hidden * 2;
                                let b_v = kv_dim * hidden * 2;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    qkv_off,
                                    &format!("{p}.self_attn.q_proj.weight"),
                                    b_q,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    qkv_off + b_q,
                                    &format!("{p}.self_attn.k_proj.weight"),
                                    b_k,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    qkv_off + b_q + b_k,
                                    &format!("{p}.self_attn.v_proj.weight"),
                                    b_v,
                                )?;
                                bf16_writer.write_bf16_tensor_from_reader(
                                    &reader,
                                    expect_bf16(a.o_proj),
                                    &format!("{p}.self_attn.o_proj.weight"),
                                    hidden * q_dim * 2,
                                )?;
                            }
                        }
                        bf16_writer.write_at_with(
                            expect_bf16(layer.gate_up.expect_interleaved()),
                            2 * inter_bytes,
                            |dst| {
                                interleave_gate_up_striped(
                                    &reader,
                                    &format!("{p}.mlp.gate_proj.weight"),
                                    &format!("{p}.mlp.up_proj.weight"),
                                    inter,
                                    row_bytes,
                                    dst,
                                )
                            },
                        )?;
                        bf16_writer.write_bf16_tensor_from_reader(
                            &reader,
                            expect_bf16(layer.down_proj),
                            &format!("{p}.mlp.down_proj.weight"),
                            hidden * inter * 2,
                        )?;
                    }
                    bf16_writer.finish()?
                }
            }
        };

        if is_bf12 && bf12_max_row_rel_l2 > BF12_MAX_ROW_REL_L2_GATE {
            return Err(ModelError::Config(format!(
                "BF12 safety gate tripped on '{}': worst-row rel L2 = {:.3e} > {:.1e} \
                 (checkpoint contains extreme intra-row weight outliers outside a 15-exponent window; use BF16)",
                dir.display(),
                bf12_max_row_rel_l2,
                BF12_MAX_ROW_REL_L2_GATE
            )));
        }

        let f32_slab = match storage_mode {
            WeightStorageMode::SharedSingleSlab => f32_staging,
            WeightStorageMode::PrivateSingleSlab => {
                let priv_f32 = ctx.alloc_private(f32_staging.len_bytes())?;
                let batch = ctx.begin_batch()?;
                batch.blit_copy(&f32_staging, 0, &priv_f32, 0, f32_staging.len_bytes())?;
                batch.commit_and_wait()?;
                priv_f32
            }
        };

        let embed_storage = match nocopy_embed {
            Some(s) => s,
            None => match embed_slab_offsets.expect("embed_tokens in slab") {
                ProjectionOffsets::Bf16(slab_offset) => EmbedStorage::InSlabBf16 { slab_offset },
                ProjectionOffsets::Bf12(offsets) => EmbedStorage::InSlabBf12 { offsets },
                ProjectionOffsets::Quant(offsets) => EmbedStorage::InSlabQuant { offsets },
            },
        };

        let full_logit_physical_decode_bytes = if is_bf12 {
            physical_decode_bytes - (cfg.vocab_size * 2) as u64
                + (cfg.vocab_size * (hidden / 2)) as u64
        } else {
            physical_decode_bytes
        };

        Ok(Self {
            ctx,
            config: cfg,
            storage_mode,
            weight_precision: effective_precision,
            quant_summary,
            deltanet,
            attention,
            mlp_head,
            sample,
            bf12,
            quant,
            weight_slab,
            f32_slab,
            embed_storage,
            lm_head_offsets,
            lm_head_cs_radii_offset,
            final_norm_f32_offset,
            layers,
            decode_weight_bytes,
            physical_decode_bytes,
            full_logit_physical_decode_bytes,
            slab_weight_bytes,
            bf12_max_row_rel_l2,
        })
    }

    /// Backwards-compatible loader from an open `ModelWeights` handle (uses `SharedSingleSlab` + `F_NOCACHE`).
    pub fn load(ctx: Arc<MetalContext>, weights: Arc<ModelWeights>) -> Result<Self, ModelError> {
        Self::load_dir(
            ctx,
            &weights.model_dir,
            WeightStorageMode::SharedSingleSlab,
            true,
        )
    }

    pub fn new_session(
        &self,
        max_seq: usize,
        max_prefill_chunk: usize,
        kv_precision: KvPrecision,
    ) -> Result<Qwen35MetalSession, ModelError> {
        self.new_session_with_gdn(max_seq, max_prefill_chunk, kv_precision, GdnPrecision::F16)
    }

    pub fn new_session_with_gdn(
        &self,
        max_seq: usize,
        max_prefill_chunk: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
    ) -> Result<Qwen35MetalSession, ModelError> {
        Qwen35MetalSession::new(
            self,
            max_seq,
            max_prefill_chunk,
            kv_precision,
            gdn_precision,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_embed_gather(
        &self,
        enc: &ComputeEncoder,
        token_buf: &MetalBuffer,
        token_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
    ) {
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        match &self.embed_storage {
            EmbedStorage::NoCopyMmap {
                buf, byte_offset, ..
            } => self.mlp_head.encode_embed_gather_bf16(
                enc,
                buf,
                *byte_offset,
                token_buf,
                token_off,
                out,
                out_off,
                vocab,
                hidden,
                seq_len,
            ),
            EmbedStorage::InSlabBf16 { slab_offset } => self.mlp_head.encode_embed_gather_bf16(
                enc,
                &self.weight_slab,
                *slab_offset,
                token_buf,
                token_off,
                out,
                out_off,
                vocab,
                hidden,
                seq_len,
            ),
            EmbedStorage::InSlabBf12 { offsets } => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_embed_gather_bf12(
                    enc,
                    &self.weight_slab,
                    offsets.bf8,
                    &self.weight_slab,
                    offsets.m4,
                    &self.weight_slab,
                    offsets.eb,
                    token_buf,
                    token_off,
                    out,
                    out_off,
                    vocab,
                    hidden,
                    seq_len,
                ),
            EmbedStorage::InSlabQuant { offsets } => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_embed_gather_quant(
                    enc,
                    offsets.spec,
                    &self.weight_slab,
                    offsets.w,
                    &self.weight_slab,
                    offsets.scales,
                    offsets.biases.map(|b| (&self.weight_slab, b)),
                    token_buf,
                    token_off,
                    out,
                    out_off,
                    vocab,
                    hidden,
                    seq_len,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_decode(
        &self,
        enc: &ComputeEncoder,
        proj: ProjectionOffsets,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        cols: usize,
    ) {
        match proj {
            ProjectionOffsets::Bf16(off) => self.mlp_head.encode_gemv_bf16_fast(
                enc,
                &self.weight_slab,
                off,
                x,
                x_off,
                y,
                y_off,
                rows,
                cols,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_gemv_bf12_uint4_2row_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    x,
                    x_off,
                    y,
                    y_off,
                    rows,
                    cols,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_qmv(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    y,
                    y_off,
                    rows,
                    cols,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_prefill(
        &self,
        enc: &ComputeEncoder,
        proj: ProjectionOffsets,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 1 {
            self.encode_linear_decode(enc, proj, x, x_off, y, y_off, out_dim, in_dim);
            return;
        }
        match proj {
            ProjectionOffsets::Bf16(off) => self.mlp_head.encode_gemm_bf16_f32(
                enc,
                &self.weight_slab,
                off,
                x,
                x_off,
                y,
                y_off,
                rows,
                out_dim,
                in_dim,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_gemm_bf12_f32_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    x,
                    x_off,
                    y,
                    y_off,
                    rows,
                    out_dim,
                    in_dim,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_qmm(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    y,
                    y_off,
                    rows,
                    out_dim,
                    in_dim,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_split4_prefill(
        &self,
        enc: &ComputeEncoder,
        proj: ProjectionOffsets,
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
        match proj {
            ProjectionOffsets::Bf16(off) => self.mlp_head.encode_gemm_bf16_f32_split4(
                enc,
                &self.weight_slab,
                off,
                x,
                x_off,
                y0,
                y0_off,
                d0,
                y1,
                y1_off,
                d1,
                y2,
                y2_off,
                d2,
                y3,
                y3_off,
                d3,
                rows,
                in_dim,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_gemm_bf12_f32_split4_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    x,
                    x_off,
                    y0,
                    y0_off,
                    d0,
                    y1,
                    y1_off,
                    d1,
                    y2,
                    y2_off,
                    d2,
                    y3,
                    y3_off,
                    d3,
                    rows,
                    in_dim,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_qmm_split4(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    y0,
                    y0_off,
                    d0,
                    y1,
                    y1_off,
                    d1,
                    y2,
                    y2_off,
                    d2,
                    y3,
                    y3_off,
                    d3,
                    rows,
                    in_dim,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_swiglu_decode(
        &self,
        enc: &ComputeEncoder,
        proj: ProjectionOffsets,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        inter: usize,
        in_dim: usize,
    ) {
        match proj {
            ProjectionOffsets::Bf16(off) => self.mlp_head.encode_gemv_bf16_swiglu(
                enc,
                &self.weight_slab,
                off,
                x,
                x_off,
                out,
                out_off,
                inter,
                in_dim,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_gemv_bf12_swiglu_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    x,
                    x_off,
                    out,
                    out_off,
                    inter,
                    in_dim,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_qmv_swiglu(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    out,
                    out_off,
                    inter,
                    in_dim,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_swiglu_prefill(
        &self,
        enc: &ComputeEncoder,
        proj: ProjectionOffsets,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        rows: usize,
        inter: usize,
        in_dim: usize,
    ) {
        match proj {
            ProjectionOffsets::Bf16(off) => self.mlp_head.encode_gemm_bf16_swiglu_interleaved(
                enc,
                &self.weight_slab,
                off,
                x,
                x_off,
                out,
                out_off,
                rows,
                inter,
                in_dim,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_gemm_bf12_swiglu_interleaved_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    x,
                    x_off,
                    out,
                    out_off,
                    rows,
                    inter,
                    in_dim,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_qmm_swiglu(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    out,
                    out_off,
                    rows,
                    inter,
                    in_dim,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_greedy(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        lm_head_scratch: &MetalBuffer,
        bf12_cs_scratch: Option<&Bf12CsScratch>,
        out_results: &MetalBuffer,
        out_results_off: usize,
    ) {
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        match self.lm_head_offsets {
            ProjectionOffsets::Bf16(head_off) => self.mlp_head.encode_lm_head_fused_argmax_lse(
                enc,
                &self.weight_slab,
                head_off,
                x,
                x_off,
                lm_head_scratch,
                0,
                out_results,
                out_results_off,
                vocab,
                hidden,
            ),
            ProjectionOffsets::Bf12(off) => self
                .bf12
                .as_ref()
                .expect("bf12 pipelines initialized")
                .encode_lm_head_bf8_m4_greedy_raw(
                    enc,
                    &self.weight_slab,
                    off.bf8,
                    &self.weight_slab,
                    off.m4,
                    &self.weight_slab,
                    off.eb,
                    &self.weight_slab,
                    self.lm_head_cs_radii_offset.expect("BF12 cs_radii"),
                    x,
                    x_off,
                    bf12_cs_scratch.expect("BF12 CS scratch allocated"),
                    out_results,
                    out_results_off,
                    vocab,
                    hidden,
                ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_lm_head_quant_greedy(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    lm_head_scratch,
                    0,
                    out_results,
                    out_results_off,
                    vocab,
                    hidden,
                ),
        }
    }

    #[inline]
    fn supports_flash_gumbel(&self) -> bool {
        matches!(
            self.lm_head_offsets,
            ProjectionOffsets::Bf16(_) | ProjectionOffsets::Quant(_)
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_flash_gumbel(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_off: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) {
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        match self.lm_head_offsets {
            ProjectionOffsets::Bf16(head_off) => self.mlp_head.encode_lm_head_flash_gumbel_sample(
                enc,
                &self.weight_slab,
                head_off,
                x,
                x_off,
                scratch,
                0,
                out_tokens,
                out_off,
                vocab,
                hidden,
                temperature,
                seed,
                step,
            ),
            ProjectionOffsets::Quant(q) => self
                .quant
                .as_ref()
                .expect("quant pipelines initialized")
                .encode_lm_head_quant_flash_gumbel(
                    enc,
                    q.spec,
                    &self.weight_slab,
                    q.w,
                    &self.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&self.weight_slab, b)),
                    x,
                    x_off,
                    scratch,
                    0,
                    out_tokens,
                    out_off,
                    vocab,
                    hidden,
                    temperature,
                    seed,
                    step,
                ),
            ProjectionOffsets::Bf12(_) => {
                unreachable!("FlashSampling not supported for BF12 lm_head")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_full_logits(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        logits: &MetalBuffer,
        logits_off: usize,
        rows: usize,
    ) {
        self.encode_linear_prefill(
            enc,
            self.lm_head_offsets,
            x,
            x_off,
            logits,
            logits_off,
            rows,
            self.config.vocab_size,
            self.config.hidden_size,
        );
    }
}

fn try_nocopy_embed_subrange(
    ctx: &MetalContext,
    reader: &DirectCheckpointReader,
) -> Result<Option<EmbedStorage>, ModelError> {
    let entry = reader.tensor_entry("embed_tokens.weight")?;
    if entry.dtype != Dtype::BF16 {
        return Ok(None);
    }
    let mmap = Arc::new(reader.mmap_shard(entry.shard_idx)?);
    let shard: &[u8] = &mmap;
    const PAGE_SIZE: usize = 16384; // Apple Silicon macOS vm_page_size
    let base_addr = shard.as_ptr() as usize;
    let (start, end) = entry.file_byte_range;
    let page_start = start - (start % PAGE_SIZE);
    let page_end = end.next_multiple_of(PAGE_SIZE);
    let mapped_end = shard.len().next_multiple_of(PAGE_SIZE);
    if base_addr.is_multiple_of(PAGE_SIZE) && page_end <= mapped_end {
        let sub_len = page_end - page_start;
        let logical_len = end - page_start;
        let rel_offset = start - page_start;
        // SAFETY: `page_start < page_end <= mapped_end` and `base_addr` is 16 KiB page-aligned.
        let sub_ptr = unsafe { shard.as_ptr().add(page_start) };
        let ptr = NonNull::new(sub_ptr as *mut c_void).expect("non-null mmap");
        // SAFETY: `buf` is declared before `_owner: Arc<Mmap>` in `EmbedStorage::NoCopyMmap`,
        // so Rust drops `buf` before `_owner`, guaranteeing the mapping outlives `buf`.
        if let Ok(buf) = unsafe { ctx.buffer_from_page_aligned_nocopy(ptr, sub_len, logical_len) } {
            return Ok(Some(EmbedStorage::NoCopyMmap {
                buf,
                byte_offset: rel_offset,
                _owner: mmap,
            }));
        }
    }
    Ok(None)
}

enum MetalLayerState {
    Linear {
        conv_state: MetalBuffer,
        recurrent: MetalBuffer,
        /// Per-head FP32 log-gauge `alpha_h in [0.5, 1.0]` (`S_h = alpha_h * S_tilde_h`,
        /// `128 B` per layer = `3.0 KiB` across 24 layers) preventing FP16 decay-freeze on
        /// slow-tail GDN heads.
        state_scale: MetalBuffer,
    },
    Full {
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
    },
}

/// Pre-allocated static Metal session arena — zero buffer allocations during prefill or decode!
pub struct Qwen35MetalSession {
    pub max_seq: usize,
    pub max_prefill_chunk: usize,
    pub kv_precision: KvPrecision,
    pub gdn_precision: GdnPrecision,
    pub position: usize,
    layer_states: Vec<MetalLayerState>,
    // Pre-allocated activation scratch (`StorageModePrivate`):
    h: MetalBuffer,
    norm_x: MetalBuffer,
    mixer_out: MetalBuffer,
    // GDN scratch:
    gdn_proj_decode: MetalBuffer, // [conv_dim + val_dim + 2*hv] for seq_len == 1 fused GEMV
    gdn_mixed_qkv: MetalBuffer,   // [max_chunk, conv_dim] (prefill)
    gdn_z: MetalBuffer,           // [max_chunk, val_dim] (prefill)
    gdn_a: MetalBuffer,           // [max_chunk, hv] (prefill)
    gdn_b: MetalBuffer,           // [max_chunk, hv] (prefill)
    gdn_conv_out: MetalBuffer,    // [max_chunk, conv_dim] (prefill)
    gdn_q: MetalBuffer,           // [max_chunk, key_dim] (prefill)
    gdn_k: MetalBuffer,           // [max_chunk, key_dim] (prefill)
    gdn_v: MetalBuffer,           // [max_chunk, val_dim] (prefill)
    gdn_rec_out: MetalBuffer,     // [max_chunk, val_dim] (prefill)
    gdn_normed: MetalBuffer,      // [max_chunk, val_dim] (both decode Mega-Op out & prefill)
    // Full-attention scratch:
    attn_qkv_decode: MetalBuffer, // [q_proj_dim + 2*kv_dim] for seq_len == 1 fused GEMV
    attn_q_proj: MetalBuffer,     // [max_chunk, q_proj_dim] (prefill)
    attn_k_raw: MetalBuffer,      // [max_chunk, kv_dim] (prefill)
    attn_v: MetalBuffer,          // [max_chunk, kv_dim] (prefill)
    attn_gate: MetalBuffer,       // [max_chunk, q_dim]
    attn_q: MetalBuffer,          // [max_chunk, q_dim]
    attn_sdpa: MetalBuffer,       // [max_chunk, q_dim]
    attn_gated: MetalBuffer,      // [max_chunk, q_dim]
    sdpa_split_scratch: SdpaSplitScratch,
    // MLP scratch:
    mlp_act: MetalBuffer,          // [max_chunk, inter]
    mlp_out: MetalBuffer,          // [max_chunk, hidden]
    mlp_gate: Option<MetalBuffer>, // Only allocated if any layer has separate gate/up precisions
    mlp_up: Option<MetalBuffer>,   // Only allocated if any layer has separate gate/up precisions
    // Head + sampling + GPU-indirect token chaining buffers:
    token_ring: MetalBuffer,      // Shared `[max(chunk, MAX_CHAIN + 1)]` u32
    lm_head_scratch: MetalBuffer, // Private block stats (greedy + LSE)
    flash_gumbel_scratch: MetalBuffer, // Private FlashSampling scratch (~61 KiB)
    bf12_cs_scratch: Option<Bf12CsScratch>, // BF8+M4 Cauchy-Schwarz scratch (~2.0 MiB, Shared/Private)
    lm_head_results: MetalBuffer, // Shared `[MAX_CHAIN]` LmHeadResult / Bf12GreedyResult (16B each; argmax_idx at offset 0!)
    sampler_scratch: SamplerScratch,
    recent_tokens_buf: MetalBuffer,  // Shared `[max_seq]` u32
    logits_buf: Option<MetalBuffer>, // Lazily allocated only if full logits / min_p / rep_pen used
    // Live Cauchy-Schwarz survivor telemetry across greedy steps in BF12 mode:
    cs_survivor_sum: u64,
    cs_survivor_max: u32,
    cs_survivor_steps: u64,
}

const MAX_CHAIN_STEPS: usize = 32;
// `decode_greedy_chained` feeds `&lm_head_results` directly to `embed_gather_*` as a `u32` token ID.
const _: () = assert!(std::mem::offset_of!(LmHeadResult, argmax_idx) == 0);
const _: () = assert!(std::mem::offset_of!(Bf12GreedyResult, argmax_idx) == 0);
const _: () =
    assert!(std::mem::size_of::<Bf12GreedyResult>() == std::mem::size_of::<LmHeadResult>());

impl Qwen35MetalSession {
    fn new(
        model: &Qwen35MetalModel,
        max_seq: usize,
        max_prefill_chunk: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
    ) -> Result<Self, ModelError> {
        let ctx = &model.ctx;
        let cfg = &model.config;
        let chunk = max_prefill_chunk.max(1);
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hk = cfg.linear_num_key_heads.unwrap_or(0);
        let hv = cfg.linear_num_value_heads.unwrap_or(0);
        let dk = cfg.linear_key_head_dim.unwrap_or(0);
        let dv = cfg.linear_value_head_dim.unwrap_or(0);
        let conv_kernel = cfg.conv_kernel_dim();
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;

        let n_q_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let q_proj_dim = if cfg.has_attn_output_gate() {
            q_dim * 2
        } else {
            q_dim
        };

        let kv_elem_bytes = match kv_precision {
            KvPrecision::Bf16 => 2,
            KvPrecision::F32 => 4,
        };
        let gdn_elem_bytes = match gdn_precision {
            GdnPrecision::F16 => 2,
            GdnPrecision::F32 => 4,
        };

        let mut layer_states = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_type in &cfg.layer_types {
            if layer_type == "linear_attention" {
                let conv_bytes = conv_kernel.saturating_sub(1) * conv_dim * 4;
                let rec_bytes = hv * dv * dk * gdn_elem_bytes;
                layer_states.push(MetalLayerState::Linear {
                    conv_state: ctx.alloc_private(conv_bytes)?,
                    recurrent: ctx.alloc_private(rec_bytes)?,
                    state_scale: ctx.alloc_shared(hv.max(1) * 4)?,
                });
            } else {
                let kv_bytes = n_kv_heads * max_seq * head_dim * kv_elem_bytes;
                layer_states.push(MetalLayerState::Full {
                    k_cache: ctx.alloc_private(kv_bytes)?,
                    v_cache: ctx.alloc_private(kv_bytes)?,
                });
            }
        }

        let mut session = Self {
            max_seq,
            max_prefill_chunk: chunk,
            kv_precision,
            gdn_precision,
            position: 0,
            layer_states,
            h: ctx.alloc_private(chunk * hidden * 4)?,
            norm_x: ctx.alloc_private(chunk * hidden * 4)?,
            mixer_out: ctx.alloc_private(chunk * hidden * 4)?,
            gdn_proj_decode: ctx.alloc_private((conv_dim + val_dim + 2 * hv).max(1) * 4)?,
            gdn_mixed_qkv: ctx.alloc_private((chunk * conv_dim).max(1) * 4)?,
            gdn_z: ctx.alloc_private((chunk * val_dim).max(1) * 4)?,
            gdn_a: ctx.alloc_private((chunk * hv).max(1) * 4)?,
            gdn_b: ctx.alloc_private((chunk * hv).max(1) * 4)?,
            gdn_conv_out: ctx.alloc_private((chunk * conv_dim).max(1) * 4)?,
            gdn_q: ctx.alloc_private((chunk * key_dim).max(1) * 4)?,
            gdn_k: ctx.alloc_private((chunk * key_dim).max(1) * 4)?,
            gdn_v: ctx.alloc_private((chunk * val_dim).max(1) * 4)?,
            gdn_rec_out: ctx.alloc_private((chunk * val_dim).max(1) * 4)?,
            gdn_normed: ctx.alloc_private((chunk * val_dim).max(1) * 4)?,
            attn_qkv_decode: ctx.alloc_private((q_proj_dim + 2 * kv_dim) * 4)?,
            attn_q_proj: ctx.alloc_private(chunk * q_proj_dim * 4)?,
            attn_k_raw: ctx.alloc_private(chunk * kv_dim * 4)?,
            attn_v: ctx.alloc_private(chunk * kv_dim * 4)?,
            attn_gate: ctx.alloc_private(chunk * q_dim * 4)?,
            attn_q: ctx.alloc_private(chunk * q_dim * 4)?,
            attn_sdpa: ctx.alloc_private(chunk * q_dim * 4)?,
            attn_gated: ctx.alloc_private(chunk * q_dim * 4)?,
            sdpa_split_scratch: SdpaSplitScratch::new(ctx, n_q_heads, head_dim)?,
            mlp_act: ctx.alloc_private(chunk * inter * 4)?,
            mlp_out: ctx.alloc_private(chunk * hidden * 4)?,
            mlp_gate: if model
                .layers
                .iter()
                .any(|l| matches!(l.gate_up, GateUpWeights::Separate { .. }))
            {
                Some(ctx.alloc_private(chunk * inter * 4)?)
            } else {
                None
            },
            mlp_up: if model
                .layers
                .iter()
                .any(|l| matches!(l.gate_up, GateUpWeights::Separate { .. }))
            {
                Some(ctx.alloc_private(chunk * inter * 4)?)
            } else {
                None
            },
            token_ring: ctx.alloc_shared(chunk.max(MAX_CHAIN_STEPS + 1) * 4)?,
            lm_head_scratch: ctx.alloc_private(
                MlpHeadPipelines::lm_head_scratch_bytes(cfg.vocab_size)
                    .max(QuantPipelines::lm_head_scratch_bytes(cfg.vocab_size)),
            )?,
            flash_gumbel_scratch: ctx.alloc_private(
                MlpHeadPipelines::flash_gumbel_scratch_bytes(cfg.vocab_size)
                    .max(QuantPipelines::flash_gumbel_scratch_bytes(cfg.vocab_size)),
            )?,
            bf12_cs_scratch: if model.weight_precision == WeightPrecision::Bf12 {
                Some(Bf12CsScratch::new(ctx, cfg.vocab_size)?)
            } else {
                None
            },
            lm_head_results: ctx
                .alloc_shared(MAX_CHAIN_STEPS * std::mem::size_of::<LmHeadResult>())?,
            sampler_scratch: SamplerScratch::new(ctx, cfg.vocab_size)?,
            recent_tokens_buf: ctx.alloc_shared(max_seq.max(16) * 4)?,
            logits_buf: None,
            cs_survivor_sum: 0,
            cs_survivor_max: 0,
            cs_survivor_steps: 0,
        };
        session.reset(model)?;
        Ok(session)
    }

    /// Return `(mean_survivors, max_survivors, num_steps)` across BF12 Cauchy-Schwarz greedy steps
    /// executed since the last `reset()`, or `None` if no BF12 CS steps have run.
    pub fn cs_survivor_stats(&self) -> Option<(f64, u32, u64)> {
        if self.cs_survivor_steps == 0 {
            None
        } else {
            Some((
                self.cs_survivor_sum as f64 / self.cs_survivor_steps as f64,
                self.cs_survivor_max,
                self.cs_survivor_steps,
            ))
        }
    }

    fn record_cs_survivors(&mut self, model: &Qwen35MetalModel, steps: usize) {
        if model.weight_precision != WeightPrecision::Bf12 || steps == 0 {
            return;
        }
        let results = self.lm_head_results.as_slice::<Bf12GreedyResult>();
        for r in &results[..steps] {
            self.cs_survivor_sum += u64::from(r.cand_count);
            if r.cand_count > self.cs_survivor_max {
                self.cs_survivor_max = r.cand_count;
            }
            self.cs_survivor_steps += 1;
        }
    }

    fn read_single_greedy_result(&self, model: &Qwen35MetalModel) -> LmHeadResult {
        match model.weight_precision {
            WeightPrecision::Bf16 | WeightPrecision::Quantized => {
                self.lm_head_results.as_slice::<LmHeadResult>()[0]
            }
            WeightPrecision::Bf12 => {
                let r = self.lm_head_results.as_slice::<Bf12GreedyResult>()[0];
                LmHeadResult {
                    argmax_idx: r.argmax_idx,
                    max_logit: r.max_logit,
                    logsumexp: f32::NAN,
                    _pad: 0,
                }
            }
        }
    }

    /// Zero all GDN recurrent states and conv1d rolling windows, reset per-head FP32 log-gauges
    /// to `1.0`, and reset KV length to 0.
    pub fn reset(&mut self, model: &Qwen35MetalModel) -> Result<(), ModelError> {
        let batch = model.ctx.begin_batch()?;
        for state in &mut self.layer_states {
            if let MetalLayerState::Linear {
                conv_state,
                recurrent,
                state_scale,
            } = state
            {
                batch.blit_fill(conv_state, 0, conv_state.len_bytes(), 0)?;
                batch.blit_fill(recurrent, 0, recurrent.len_bytes(), 0)?;
                state_scale.as_mut_slice::<f32>().fill(1.0);
            }
        }
        batch.commit_and_wait()?;
        self.position = 0;
        self.cs_survivor_sum = 0;
        self.cs_survivor_max = 0;
        self.cs_survivor_steps = 0;
        Ok(())
    }

    /// Encode all 32 transformer layers + final RMSNorm into `enc` (ONLY 250 dispatches on decode!),
    /// writing the final normalized hidden states `[seq_len, hidden]` into `self.norm_x`.
    fn encode_backbone(
        &self,
        model: &Qwen35MetalModel,
        enc: &ComputeEncoder,
        token_buf: &MetalBuffer,
        token_offset: usize,
        seq_len: usize,
        start_pos: usize,
    ) {
        let ctx = &model.ctx;
        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps_f32();
        let f_slab = &model.f32_slab;

        let hk = cfg.linear_num_key_heads.unwrap_or(0);
        let hv = cfg.linear_num_value_heads.unwrap_or(0);
        let dk = cfg.linear_key_head_dim.unwrap_or(0);
        let dv = cfg.linear_value_head_dim.unwrap_or(0);
        let conv_kernel = cfg.conv_kernel_dim();
        let val_dim = hv * dv;
        let conv_dim = 2 * hk * dk + val_dim;

        let n_q_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let attn_output_gate = cfg.has_attn_output_gate();
        let q_proj_dim = if attn_output_gate { q_dim * 2 } else { q_dim };
        let rotary_dim = cfg.rotary_dim();
        let rope_theta = cfg.rope_theta_f32();
        let attn_scale = (head_dim as f32).powf(-0.5);

        model.encode_embed_gather(enc, token_buf, token_offset, &self.h, 0, seq_len);

        // Prime `self.norm_x` with layer 0's input RMSNorm (subsequent layers fuse
        // `residual_add + next_input_layernorm` at the end of the previous layer!).
        if let Some(first_layer) = model.layers.first() {
            ctx.encode_rmsnorm_f32(
                enc,
                &self.h,
                0,
                f_slab,
                first_layer.input_layernorm,
                &self.norm_x,
                0,
                seq_len,
                hidden,
                eps,
                false,
            );
        }

        let num_layers = model.layers.len();
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            match (&layer.mixer, &self.layer_states[layer_idx]) {
                (
                    MetalMixerOffsets::Linear(w),
                    MetalLayerState::Linear {
                        conv_state,
                        recurrent,
                        state_scale,
                    },
                ) => {
                    if seq_len == 1 {
                        // 1. Stacked [qkv, z, a, b] GEMV (or separate on mixed precision).
                        match w.in_proj {
                            InProjWeights::Fused(proj) => {
                                let total_rows = conv_dim + val_dim + 2 * hv;
                                model.encode_linear_decode(
                                    enc,
                                    proj,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_proj_decode,
                                    0,
                                    total_rows,
                                    hidden,
                                );
                            }
                            InProjWeights::Separate { qkv, z, a, b } => {
                                model.encode_linear_decode(
                                    enc,
                                    qkv,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_proj_decode,
                                    0,
                                    conv_dim,
                                    hidden,
                                );
                                model.encode_linear_decode(
                                    enc,
                                    z,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_proj_decode,
                                    conv_dim * 4,
                                    val_dim,
                                    hidden,
                                );
                                model.encode_linear_decode(
                                    enc,
                                    a,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_proj_decode,
                                    (conv_dim + val_dim) * 4,
                                    hv,
                                    hidden,
                                );
                                model.encode_linear_decode(
                                    enc,
                                    b,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_proj_decode,
                                    (conv_dim + val_dim + hv) * 4,
                                    hv,
                                    hidden,
                                );
                            }
                        }
                        // 2. Single-dispatch 5-in-1 GDN Mega-Op (conv1d+SiLU+split+L2+delta+RMSNormGated)!
                        let qkv_s = (&self.gdn_proj_decode, 0usize);
                        let z_s = (&self.gdn_proj_decode, conv_dim * 4);
                        let a_s = (&self.gdn_proj_decode, (conv_dim + val_dim) * 4);
                        let b_s = (&self.gdn_proj_decode, (conv_dim + val_dim + hv) * 4);
                        match self.gdn_precision {
                            GdnPrecision::F16 => {
                                model.deltanet.encode_gdn_decode_mega_f16_state(
                                    enc,
                                    qkv_s,
                                    z_s,
                                    a_s,
                                    b_s,
                                    (conv_state, 0),
                                    (f_slab, w.conv1d_weight),
                                    (f_slab, w.a_log),
                                    (f_slab, w.dt_bias),
                                    (f_slab, w.norm_weight),
                                    (recurrent, 0),
                                    (state_scale, 0),
                                    (&self.gdn_normed, 0),
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                    conv_kernel,
                                    eps,
                                    1e-6,
                                );
                            }
                            GdnPrecision::F32 => {
                                model.deltanet.encode_gdn_decode_mega_f32_state(
                                    enc,
                                    qkv_s,
                                    z_s,
                                    a_s,
                                    b_s,
                                    (conv_state, 0),
                                    (f_slab, w.conv1d_weight),
                                    (f_slab, w.a_log),
                                    (f_slab, w.dt_bias),
                                    (f_slab, w.norm_weight),
                                    (recurrent, 0),
                                    (&self.gdn_normed, 0),
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                    conv_kernel,
                                    eps,
                                    1e-6,
                                );
                            }
                        }
                        // 3. Output projection GEMV (BF16 or BF12)!
                        model.encode_linear_decode(
                            enc,
                            w.out_proj,
                            &self.gdn_normed,
                            0,
                            &self.mixer_out,
                            0,
                            hidden,
                            val_dim,
                        );
                    } else {
                        // Prefill (`seq_len > 1`): stacked 4-way GEMM (or separate on mixed precision).
                        match w.in_proj {
                            InProjWeights::Fused(proj) => {
                                model.encode_split4_prefill(
                                    enc,
                                    proj,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_mixed_qkv,
                                    0,
                                    conv_dim,
                                    &self.gdn_z,
                                    0,
                                    val_dim,
                                    &self.gdn_a,
                                    0,
                                    hv,
                                    &self.gdn_b,
                                    0,
                                    hv,
                                    seq_len,
                                    hidden,
                                );
                            }
                            InProjWeights::Separate { qkv, z, a, b } => {
                                model.encode_linear_prefill(
                                    enc,
                                    qkv,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_mixed_qkv,
                                    0,
                                    seq_len,
                                    conv_dim,
                                    hidden,
                                );
                                model.encode_linear_prefill(
                                    enc,
                                    z,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_z,
                                    0,
                                    seq_len,
                                    val_dim,
                                    hidden,
                                );
                                model.encode_linear_prefill(
                                    enc,
                                    a,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_a,
                                    0,
                                    seq_len,
                                    hv,
                                    hidden,
                                );
                                model.encode_linear_prefill(
                                    enc,
                                    b,
                                    &self.norm_x,
                                    0,
                                    &self.gdn_b,
                                    0,
                                    seq_len,
                                    hv,
                                    hidden,
                                );
                            }
                        }

                        model.deltanet.encode_causal_conv1d_silu(
                            enc,
                            (&self.gdn_mixed_qkv, 0),
                            (conv_state, 0),
                            (f_slab, w.conv1d_weight),
                            (&self.gdn_conv_out, 0),
                            seq_len,
                            conv_dim,
                            conv_kernel,
                        );
                        model.deltanet.encode_split_l2_qk_norm(
                            enc,
                            (&self.gdn_conv_out, 0),
                            (&self.gdn_q, 0),
                            (&self.gdn_k, 0),
                            (&self.gdn_v, 0),
                            seq_len,
                            hk,
                            hv,
                            dk,
                            dv,
                            1e-6,
                        );
                        match self.gdn_precision {
                            GdnPrecision::F16 => {
                                model.deltanet.encode_gated_delta_recurrence_f16_state(
                                    enc,
                                    (&self.gdn_q, 0),
                                    (&self.gdn_k, 0),
                                    (&self.gdn_v, 0),
                                    (&self.gdn_a, 0),
                                    (&self.gdn_b, 0),
                                    (f_slab, w.a_log),
                                    (f_slab, w.dt_bias),
                                    (recurrent, 0),
                                    (state_scale, 0),
                                    (&self.gdn_rec_out, 0),
                                    seq_len,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                );
                            }
                            GdnPrecision::F32 => {
                                model.deltanet.encode_gated_delta_recurrence(
                                    enc,
                                    (&self.gdn_q, 0),
                                    (&self.gdn_k, 0),
                                    (&self.gdn_v, 0),
                                    (&self.gdn_a, 0),
                                    (&self.gdn_b, 0),
                                    (f_slab, w.a_log),
                                    (f_slab, w.dt_bias),
                                    (recurrent, 0),
                                    (&self.gdn_rec_out, 0),
                                    seq_len,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                );
                            }
                        }
                        model.deltanet.encode_rmsnorm_gated(
                            enc,
                            (&self.gdn_rec_out, 0),
                            (&self.gdn_z, 0),
                            (f_slab, w.norm_weight),
                            (&self.gdn_normed, 0),
                            seq_len * hv,
                            dv,
                            eps,
                        );
                        model.encode_linear_prefill(
                            enc,
                            w.out_proj,
                            &self.gdn_normed,
                            0,
                            &self.mixer_out,
                            0,
                            seq_len,
                            hidden,
                            val_dim,
                        );
                    }
                }
                (MetalMixerOffsets::Full(w), MetalLayerState::Full { k_cache, v_cache }) => {
                    let (q_proj_buf, q_proj_off, k_raw_buf, k_raw_off, v_buf, v_off) =
                        if seq_len == 1 {
                            match w.qkv {
                                QkvWeights::Fused(proj) => {
                                    model.encode_linear_decode(
                                        enc,
                                        proj,
                                        &self.norm_x,
                                        0,
                                        &self.attn_qkv_decode,
                                        0,
                                        q_proj_dim + 2 * kv_dim,
                                        hidden,
                                    );
                                }
                                QkvWeights::Separate { q, k, v } => {
                                    model.encode_linear_decode(
                                        enc,
                                        q,
                                        &self.norm_x,
                                        0,
                                        &self.attn_qkv_decode,
                                        0,
                                        q_proj_dim,
                                        hidden,
                                    );
                                    model.encode_linear_decode(
                                        enc,
                                        k,
                                        &self.norm_x,
                                        0,
                                        &self.attn_qkv_decode,
                                        q_proj_dim * 4,
                                        kv_dim,
                                        hidden,
                                    );
                                    model.encode_linear_decode(
                                        enc,
                                        v,
                                        &self.norm_x,
                                        0,
                                        &self.attn_qkv_decode,
                                        (q_proj_dim + kv_dim) * 4,
                                        kv_dim,
                                        hidden,
                                    );
                                }
                            }
                            (
                                &self.attn_qkv_decode,
                                0usize,
                                &self.attn_qkv_decode,
                                q_proj_dim * 4,
                                &self.attn_qkv_decode,
                                (q_proj_dim + kv_dim) * 4,
                            )
                        } else {
                            match w.qkv {
                                QkvWeights::Fused(proj) => {
                                    model.encode_split4_prefill(
                                        enc,
                                        proj,
                                        &self.norm_x,
                                        0,
                                        &self.attn_q_proj,
                                        0,
                                        q_proj_dim,
                                        &self.attn_k_raw,
                                        0,
                                        kv_dim,
                                        &self.attn_v,
                                        0,
                                        kv_dim,
                                        &self.attn_v,
                                        0,
                                        0,
                                        seq_len,
                                        hidden,
                                    );
                                }
                                QkvWeights::Separate { q, k, v } => {
                                    model.encode_linear_prefill(
                                        enc,
                                        q,
                                        &self.norm_x,
                                        0,
                                        &self.attn_q_proj,
                                        0,
                                        seq_len,
                                        q_proj_dim,
                                        hidden,
                                    );
                                    model.encode_linear_prefill(
                                        enc,
                                        k,
                                        &self.norm_x,
                                        0,
                                        &self.attn_k_raw,
                                        0,
                                        seq_len,
                                        kv_dim,
                                        hidden,
                                    );
                                    model.encode_linear_prefill(
                                        enc,
                                        v,
                                        &self.norm_x,
                                        0,
                                        &self.attn_v,
                                        0,
                                        seq_len,
                                        kv_dim,
                                        hidden,
                                    );
                                }
                            }
                            (&self.attn_q_proj, 0, &self.attn_k_raw, 0, &self.attn_v, 0)
                        };

                    // Fused Q-prep (deinterleave + q_norm + f64-mod-2π RoPE): 3 dispatches -> 1!
                    if attn_output_gate {
                        model.attention.encode_deinterleave_qnorm_rope_f32(
                            enc,
                            (q_proj_buf, q_proj_off),
                            (f_slab, w.q_norm),
                            (&self.attn_q, 0),
                            (&self.attn_gate, 0),
                            seq_len,
                            n_q_heads,
                            head_dim,
                            rotary_dim,
                            start_pos,
                            rope_theta,
                            eps,
                            false,
                        );
                    } else {
                        ctx.encode_rmsnorm_f32(
                            enc,
                            q_proj_buf,
                            q_proj_off,
                            f_slab,
                            w.q_norm,
                            &self.attn_q,
                            0,
                            seq_len * n_q_heads,
                            head_dim,
                            eps,
                            false,
                        );
                        model.attention.encode_partial_rope_f32(
                            enc,
                            (&self.attn_q, 0),
                            seq_len,
                            n_q_heads,
                            head_dim,
                            rotary_dim,
                            start_pos,
                            rope_theta,
                        );
                    }

                    // Fused KV-prep (k_norm + f64-mod-2π RoPE + head-major KV append): 3 dispatches -> 1!
                    let new_kv_len = start_pos + seq_len;
                    match self.kv_precision {
                        KvPrecision::Bf16 => {
                            model.attention.encode_knorm_rope_kv_append_bf16(
                                enc,
                                (k_raw_buf, k_raw_off),
                                (v_buf, v_off),
                                (f_slab, w.k_norm),
                                (k_cache, 0),
                                (v_cache, 0),
                                seq_len,
                                n_kv_heads,
                                head_dim,
                                rotary_dim,
                                self.max_seq,
                                start_pos,
                                start_pos,
                                rope_theta,
                                eps,
                                false,
                            );
                            model.attention.encode_gqa_sdpa_bf16_kv_auto(
                                enc,
                                (&self.attn_q, 0),
                                (k_cache, 0),
                                (v_cache, 0),
                                (&self.attn_sdpa, 0),
                                Some(&self.sdpa_split_scratch),
                                seq_len,
                                new_kv_len,
                                self.max_seq,
                                n_q_heads,
                                n_kv_heads,
                                head_dim,
                                attn_scale,
                                start_pos,
                            );
                        }
                        KvPrecision::F32 => {
                            model.attention.encode_knorm_rope_kv_append_f32(
                                enc,
                                (k_raw_buf, k_raw_off),
                                (v_buf, v_off),
                                (f_slab, w.k_norm),
                                (k_cache, 0),
                                (v_cache, 0),
                                seq_len,
                                n_kv_heads,
                                head_dim,
                                rotary_dim,
                                self.max_seq,
                                start_pos,
                                start_pos,
                                rope_theta,
                                eps,
                                false,
                            );
                            model.attention.encode_gqa_sdpa_f32(
                                enc,
                                (&self.attn_q, 0),
                                (k_cache, 0),
                                (v_cache, 0),
                                (&self.attn_sdpa, 0),
                                seq_len,
                                new_kv_len,
                                self.max_seq,
                                n_q_heads,
                                n_kv_heads,
                                head_dim,
                                attn_scale,
                                start_pos,
                            );
                        }
                    }

                    let o_in = if attn_output_gate {
                        model.attention.encode_sigmoid_mul_f32(
                            enc,
                            (&self.attn_sdpa, 0),
                            (&self.attn_gate, 0),
                            (&self.attn_gated, 0),
                            seq_len * q_dim,
                        );
                        &self.attn_gated
                    } else {
                        &self.attn_sdpa
                    };

                    model.encode_linear_prefill(
                        enc,
                        w.o_proj,
                        o_in,
                        0,
                        &self.mixer_out,
                        0,
                        seq_len,
                        hidden,
                        q_dim,
                    );
                }
                _ => unreachable!("layer_states matches model.layers"),
            }

            // Fused `h += mixer_out; norm_x = rmsnorm(h, post_attention_layernorm)`!
            model.mlp_head.encode_residual_add_rmsnorm_f32(
                enc,
                &self.h,
                0,
                &self.mixer_out,
                0,
                f_slab,
                layer.post_attention_layernorm,
                &self.norm_x,
                0,
                seq_len,
                hidden,
                eps,
                false,
            );

            // Fused row-interleaved MLP (or separate gate + up + SwiGLU on mixed precision).
            if seq_len == 1 {
                match layer.gate_up {
                    GateUpWeights::Interleaved(proj) => {
                        model.encode_swiglu_decode(
                            enc,
                            proj,
                            &self.norm_x,
                            0,
                            &self.mlp_act,
                            0,
                            inter,
                            hidden,
                        );
                    }
                    GateUpWeights::Separate { gate, up } => {
                        let mlp_gate = self.mlp_gate.as_ref().expect("separate MLP gate scratch");
                        let mlp_up = self.mlp_up.as_ref().expect("separate MLP up scratch");
                        model.encode_linear_decode(
                            enc,
                            gate,
                            &self.norm_x,
                            0,
                            mlp_gate,
                            0,
                            inter,
                            hidden,
                        );
                        model.encode_linear_decode(
                            enc,
                            up,
                            &self.norm_x,
                            0,
                            mlp_up,
                            0,
                            inter,
                            hidden,
                        );
                        model.mlp_head.encode_swiglu_f32(
                            enc,
                            mlp_gate,
                            0,
                            mlp_up,
                            0,
                            &self.mlp_act,
                            0,
                            inter,
                        );
                    }
                }
                model.encode_linear_decode(
                    enc,
                    layer.down_proj,
                    &self.mlp_act,
                    0,
                    &self.mlp_out,
                    0,
                    hidden,
                    inter,
                );
            } else {
                match layer.gate_up {
                    GateUpWeights::Interleaved(proj) => {
                        model.encode_swiglu_prefill(
                            enc,
                            proj,
                            &self.norm_x,
                            0,
                            &self.mlp_act,
                            0,
                            seq_len,
                            inter,
                            hidden,
                        );
                    }
                    GateUpWeights::Separate { gate, up } => {
                        let mlp_gate = self.mlp_gate.as_ref().expect("separate MLP gate scratch");
                        let mlp_up = self.mlp_up.as_ref().expect("separate MLP up scratch");
                        model.encode_linear_prefill(
                            enc,
                            gate,
                            &self.norm_x,
                            0,
                            mlp_gate,
                            0,
                            seq_len,
                            inter,
                            hidden,
                        );
                        model.encode_linear_prefill(
                            enc,
                            up,
                            &self.norm_x,
                            0,
                            mlp_up,
                            0,
                            seq_len,
                            inter,
                            hidden,
                        );
                        model.mlp_head.encode_swiglu_f32(
                            enc,
                            mlp_gate,
                            0,
                            mlp_up,
                            0,
                            &self.mlp_act,
                            0,
                            seq_len * inter,
                        );
                    }
                }
                model.encode_linear_prefill(
                    enc,
                    layer.down_proj,
                    &self.mlp_act,
                    0,
                    &self.mlp_out,
                    0,
                    seq_len,
                    hidden,
                    inter,
                );
            }

            // Loop-carried fused `h += mlp_out; norm_x = rmsnorm(h, next_input_ln OR final_norm)`!
            let next_norm_off = if layer_idx + 1 < num_layers {
                model.layers[layer_idx + 1].input_layernorm
            } else {
                model.final_norm_f32_offset
            };
            model.mlp_head.encode_residual_add_rmsnorm_f32(
                enc,
                &self.h,
                0,
                &self.mlp_out,
                0,
                f_slab,
                next_norm_off,
                &self.norm_x,
                0,
                seq_len,
                hidden,
                eps,
                false,
            );
        }
    }

    fn ensure_logits_buf(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        vocab_size: usize,
    ) -> Result<&MetalBuffer, MetalError> {
        let need = rows * vocab_size * 4;
        let realloc = self
            .logits_buf
            .as_ref()
            .is_none_or(|b| b.len_bytes() < need);
        if realloc {
            self.logits_buf = Some(ctx.alloc_shared(need)?);
        }
        Ok(self.logits_buf.as_ref().expect("allocated"))
    }

    /// Prefill `token_ids` (chunked automatically if longer than `max_prefill_chunk`) and
    /// return the final token's `(argmax_idx, max_logit, logsumexp)` + total GPU timing.
    /// In `WeightPrecision::Bf12` mode, Cauchy-Schwarz screening skips full softmax so
    /// `logsumexp` is `f32::NAN`.
    pub fn prefill_greedy(
        &mut self,
        model: &Qwen35MetalModel,
        token_ids: &[u32],
    ) -> Result<(LmHeadResult, GpuTiming), ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::Config("empty prompt".into()));
        }
        if self.position + token_ids.len() > self.max_seq {
            return Err(ModelError::Config(format!(
                "prompt exceeds max_seq {} (pos={}, len={})",
                self.max_seq,
                self.position,
                token_ids.len()
            )));
        }

        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut offset = 0usize;

        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(self.max_prefill_chunk);
            let is_last = offset + chunk_len == token_ids.len();
            self.token_ring.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&token_ids[offset..offset + chunk_len]);

            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(model, &enc, &self.token_ring, 0, chunk_len, self.position);
            if is_last {
                let last_h_off = (chunk_len - 1) * hidden * 4;
                model.encode_lm_head_greedy(
                    &enc,
                    &self.norm_x,
                    last_h_off,
                    &self.lm_head_scratch,
                    self.bf12_cs_scratch.as_ref(),
                    &self.lm_head_results,
                    0,
                );
            }
            enc.end();
            let t = batch.commit_and_wait()?;
            total_gpu_ms += t.gpu_ms;
            total_wall_ms += t.wall_ms;
            self.position += chunk_len;
            offset += chunk_len;
        }

        self.record_cs_survivors(model, 1);
        let res = self.read_single_greedy_result(model);
        Ok((
            res,
            GpuTiming {
                gpu_ms: total_gpu_ms,
                wall_ms: total_wall_ms,
            },
        ))
    }

    /// Prefill `token_ids` and sample the next token without materializing `[prompt_len, vocab]`
    /// logits! Runs `lm_head` ONLY on the final prompt token (using zero-logit-buffer
    /// `FlashSampling` when `T > 0, min_p <= 0, top_p >= 1, no rep`, or a single-row 1 MB logit
    /// buffer otherwise).
    pub fn prefill_sampled(
        &mut self,
        model: &Qwen35MetalModel,
        token_ids: &[u32],
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        validate_sampling_params(params)?;
        let no_rep =
            (params.repetition_penalty - 1.0).abs() <= 1e-7 || recent_unique_tokens.is_empty();
        if params.temperature <= 0.0 && no_rep {
            let (res, t) = self.prefill_greedy(model, token_ids)?;
            return Ok((res.argmax_idx, t));
        }
        if token_ids.is_empty() {
            return Err(ModelError::Config("empty prompt".into()));
        }
        if self.position + token_ids.len() > self.max_seq {
            return Err(ModelError::Config(format!(
                "prompt exceeds max_seq {} (pos={}, len={})",
                self.max_seq,
                self.position,
                token_ids.len()
            )));
        }

        let cfg = &model.config;
        let vocab = cfg.vocab_size;
        let hidden = cfg.hidden_size;
        let use_flash_gumbel = model.supports_flash_gumbel()
            && params.temperature > 0.0
            && params.min_p <= 0.0
            && (params.top_p <= 0.0 || params.top_p >= 1.0)
            && no_rep;
        let gpu_sample = params.top_p <= 0.0 || params.top_p >= 1.0;

        if !use_flash_gumbel {
            self.ensure_logits_buf(&model.ctx, 1, vocab)?;
        }
        let use_rep = !no_rep;
        let num_recent = recent_unique_tokens
            .len()
            .min(self.recent_tokens_buf.len_bytes() / 4);
        if use_rep {
            self.recent_tokens_buf.as_mut_slice::<u32>()[..num_recent]
                .copy_from_slice(&recent_unique_tokens[..num_recent]);
        }

        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut offset = 0usize;

        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(self.max_prefill_chunk);
            let is_last = offset + chunk_len == token_ids.len();
            self.token_ring.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&token_ids[offset..offset + chunk_len]);

            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(model, &enc, &self.token_ring, 0, chunk_len, self.position);
            if is_last {
                let last_h_off = (chunk_len - 1) * hidden * 4;
                if use_flash_gumbel {
                    model.encode_lm_head_flash_gumbel(
                        &enc,
                        &self.norm_x,
                        last_h_off,
                        &self.flash_gumbel_scratch,
                        self.sampler_scratch.out_token_buffer(),
                        0,
                        params.temperature,
                        params.seed,
                        params.step,
                    );
                } else {
                    let logits_buf = self.logits_buf.as_ref().expect("allocated");
                    model.encode_lm_head_full_logits(
                        &enc,
                        &self.norm_x,
                        last_h_off,
                        logits_buf,
                        0,
                        1,
                    );
                    if use_rep {
                        model.sample.encode_repetition_penalty_f32(
                            &enc,
                            logits_buf,
                            0,
                            &self.recent_tokens_buf,
                            0,
                            vocab,
                            num_recent,
                            params.repetition_penalty,
                        );
                    }
                    if gpu_sample {
                        model.sample.encode_sample(
                            &enc,
                            logits_buf,
                            0,
                            vocab,
                            params,
                            &self.sampler_scratch,
                            self.sampler_scratch.out_token_buffer(),
                            0,
                        )?;
                    }
                }
            }
            enc.end();
            let t = batch.commit_and_wait()?;
            total_gpu_ms += t.gpu_ms;
            total_wall_ms += t.wall_ms;
            self.position += chunk_len;
            offset += chunk_len;
        }

        let next_tok = if use_flash_gumbel || gpu_sample {
            self.sampler_scratch.read_token()
        } else {
            let logits_buf = self.logits_buf.as_ref().expect("allocated");
            let logits_slice = &logits_buf.as_slice::<f32>()[..vocab];
            merlin_ops::sample_token(logits_slice, &[], params)
                .map_err(|e| ModelError::Ops(e.to_string()))?
        };
        Ok((
            next_tok,
            GpuTiming {
                gpu_ms: total_gpu_ms,
                wall_ms: total_wall_ms,
            },
        ))
    }

    /// Forward `token_ids` and materialize full `[token_ids.len(), vocab_size]` FP32 logits
    /// (used for teacher-forced KL evaluation and layer/logit parity verification).
    pub fn forward_logits(
        &mut self,
        model: &Qwen35MetalModel,
        token_ids: &[u32],
    ) -> Result<(Vec<f32>, GpuTiming), ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::Config("empty token_ids".into()));
        }
        if self.position + token_ids.len() > self.max_seq {
            return Err(ModelError::Config("sequence exceeds max_seq".into()));
        }

        let vocab = model.config.vocab_size;
        let mut all_logits = Vec::with_capacity(token_ids.len() * vocab);
        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut offset = 0usize;

        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(self.max_prefill_chunk);
            self.ensure_logits_buf(&model.ctx, chunk_len, vocab)?;
            self.token_ring.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&token_ids[offset..offset + chunk_len]);

            let logits_buf = self.logits_buf.as_ref().expect("allocated");

            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(model, &enc, &self.token_ring, 0, chunk_len, self.position);
            model.encode_lm_head_full_logits(&enc, &self.norm_x, 0, logits_buf, 0, chunk_len);
            enc.end();
            let t = batch.commit_and_wait()?;
            total_gpu_ms += t.gpu_ms;
            total_wall_ms += t.wall_ms;
            self.position += chunk_len;
            offset += chunk_len;

            all_logits.extend_from_slice(&logits_buf.as_slice::<f32>()[..chunk_len * vocab]);
        }

        Ok((
            all_logits,
            GpuTiming {
                gpu_ms: total_gpu_ms,
                wall_ms: total_wall_ms,
            },
        ))
    }

    /// Single-token greedy decode in ONE `MTLCommandBuffer` using zero-logit-buffer fused `lm_head`
    /// (or exact Higham Cauchy-Schwarz `BF8+M4` `lm_head` in BF12 mode).
    pub fn decode_greedy_step(
        &mut self,
        model: &Qwen35MetalModel,
        token_id: u32,
    ) -> Result<(LmHeadResult, GpuTiming), ModelError> {
        if self.position >= self.max_seq {
            return Err(ModelError::Config("decode exceeded max_seq".into()));
        }
        self.token_ring.as_mut_slice::<u32>()[0] = token_id;

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_backbone(model, &enc, &self.token_ring, 0, 1, self.position);
        model.encode_lm_head_greedy(
            &enc,
            &self.norm_x,
            0,
            &self.lm_head_scratch,
            self.bf12_cs_scratch.as_ref(),
            &self.lm_head_results,
            0,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += 1;

        self.record_cs_survivors(model, 1);
        let res = self.read_single_greedy_result(model);
        Ok((res, timing))
    }

    /// **GPU-Indirect Multi-Token Chained Decode (`T = 0` greedy):**
    /// Encodes `steps` (`1..=32`) consecutive decode tokens into **ONE `MTLCommandBuffer`**
    /// with ZERO CPU round-trips and ZERO logit buffer!
    pub fn decode_greedy_chained(
        &mut self,
        model: &Qwen35MetalModel,
        first_token_id: u32,
        steps: usize,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
        if steps == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }
        if steps > MAX_CHAIN_STEPS {
            return Err(ModelError::Config(format!(
                "chained decode steps ({steps}) exceeds MAX_CHAIN_STEPS ({MAX_CHAIN_STEPS})"
            )));
        }
        if self.position + steps > self.max_seq {
            return Err(ModelError::Config("chained decode exceeds max_seq".into()));
        }
        self.token_ring.as_mut_slice::<u32>()[0] = first_token_id;
        let res_stride = std::mem::size_of::<LmHeadResult>();

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        for s in 0..steps {
            let (tok_buf, tok_off) = if s == 0 {
                (&self.token_ring, 0)
            } else {
                (&self.lm_head_results, (s - 1) * res_stride)
            };
            self.encode_backbone(model, &enc, tok_buf, tok_off, 1, self.position + s);
            model.encode_lm_head_greedy(
                &enc,
                &self.norm_x,
                0,
                &self.lm_head_scratch,
                self.bf12_cs_scratch.as_ref(),
                &self.lm_head_results,
                s * res_stride,
            );
        }
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += steps;

        self.record_cs_survivors(model, steps);
        let tokens = match model.weight_precision {
            WeightPrecision::Bf16 | WeightPrecision::Quantized => {
                self.lm_head_results.as_slice::<LmHeadResult>()[..steps]
                    .iter()
                    .map(|r| r.argmax_idx)
                    .collect()
            }
            WeightPrecision::Bf12 => self.lm_head_results.as_slice::<Bf12GreedyResult>()[..steps]
                .iter()
                .map(|r| r.argmax_idx)
                .collect(),
        };
        Ok((tokens, timing))
    }

    /// **Zero-Logit-Buffer One-Pass `FlashSampling` (`arXiv:2603.15854`) Chained Decode:**
    /// Encodes `steps` (`1..=32`) exact stochastic softmax (`T > 0`, `min_p = 0`) tokens into
    /// ONE `MTLCommandBuffer` with ZERO 1 MB logit buffer and ZERO CPU round-trips!
    pub fn decode_flash_gumbel_chained(
        &mut self,
        model: &Qwen35MetalModel,
        first_token_id: u32,
        steps: usize,
        temperature: f32,
        seed: u64,
        base_step: u64,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
        if !model.supports_flash_gumbel() {
            return Err(ModelError::Config(
                "decode_flash_gumbel_chained requires BF16 or Quantized lm_head (use decode_stochastic_chained for BF12)".into(),
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(ModelError::Config(format!(
                "flash-gumbel requires finite temperature > 0.0 (got {temperature})"
            )));
        }
        if steps == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }
        if steps > MAX_CHAIN_STEPS {
            return Err(ModelError::Config(format!(
                "flash-gumbel chained decode steps ({steps}) exceeds MAX_CHAIN_STEPS ({MAX_CHAIN_STEPS})"
            )));
        }
        if self.position + steps > self.max_seq {
            return Err(ModelError::Config(
                "flash-gumbel chained decode exceeds max_seq".into(),
            ));
        }
        self.token_ring.as_mut_slice::<u32>()[0] = first_token_id;

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        for s in 0..steps {
            self.encode_backbone(model, &enc, &self.token_ring, s * 4, 1, self.position + s);
            model.encode_lm_head_flash_gumbel(
                &enc,
                &self.norm_x,
                0,
                &self.flash_gumbel_scratch,
                &self.token_ring,
                (s + 1) * 4,
                temperature,
                seed,
                base_step.wrapping_add(s as u64),
            );
        }
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += steps;

        let tokens = self.token_ring.as_slice::<u32>()[1..=steps].to_vec();
        Ok((tokens, timing))
    }

    /// Single-token stochastic (Philox-4x32-10 + temperature + `min_p` + repetition penalty)
    /// or greedy decode step in ONE `MTLCommandBuffer`.
    pub fn decode_sampled_step(
        &mut self,
        model: &Qwen35MetalModel,
        token_id: u32,
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        validate_sampling_params(params)?;
        let no_rep =
            (params.repetition_penalty - 1.0).abs() <= 1e-7 || recent_unique_tokens.is_empty();
        if params.temperature <= 0.0 && no_rep {
            let (res, timing) = self.decode_greedy_step(model, token_id)?;
            return Ok((res.argmax_idx, timing));
        }
        // Zero-logit-buffer one-pass FlashSampling fast path when BF16/Quantized, T > 0, min_p == 0, top_p >= 1, no rep!
        if model.supports_flash_gumbel()
            && params.temperature > 0.0
            && params.min_p <= 0.0
            && (params.top_p <= 0.0 || params.top_p >= 1.0)
            && no_rep
        {
            let (toks, timing) = self.decode_flash_gumbel_chained(
                model,
                token_id,
                1,
                params.temperature,
                params.seed,
                params.step,
            )?;
            return Ok((toks[0], timing));
        }

        if self.position >= self.max_seq {
            return Err(ModelError::Config("decode exceeded max_seq".into()));
        }

        let cfg = &model.config;
        let vocab = cfg.vocab_size;
        self.ensure_logits_buf(&model.ctx, 1, vocab)?;
        self.token_ring.as_mut_slice::<u32>()[0] = token_id;

        let use_rep = !no_rep;
        let num_recent = recent_unique_tokens
            .len()
            .min(self.recent_tokens_buf.len_bytes() / 4);
        if use_rep {
            self.recent_tokens_buf.as_mut_slice::<u32>()[..num_recent]
                .copy_from_slice(&recent_unique_tokens[..num_recent]);
        }

        let logits_buf = self.logits_buf.as_ref().expect("allocated");
        let gpu_sample = params.top_p <= 0.0 || params.top_p >= 1.0;

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_backbone(model, &enc, &self.token_ring, 0, 1, self.position);
        model.encode_lm_head_full_logits(&enc, &self.norm_x, 0, logits_buf, 0, 1);
        if use_rep {
            model.sample.encode_repetition_penalty_f32(
                &enc,
                logits_buf,
                0,
                &self.recent_tokens_buf,
                0,
                vocab,
                num_recent,
                params.repetition_penalty,
            );
        }
        if gpu_sample {
            model.sample.encode_sample(
                &enc,
                logits_buf,
                0,
                vocab,
                params,
                &self.sampler_scratch,
                self.sampler_scratch.out_token_buffer(),
                0,
            )?;
        }
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += 1;

        let next_tok = if gpu_sample {
            self.sampler_scratch.read_token()
        } else {
            let logits_slice = &logits_buf.as_slice::<f32>()[..vocab];
            merlin_ops::sample_token(logits_slice, &[], params)
                .map_err(|e| ModelError::Ops(e.to_string()))?
        };
        Ok((next_tok, timing))
    }

    /// **GPU-Indirect Multi-Token Chained Stochastic Decode (`T > 0, min_p >= 0, top_p = 1.0`):**
    /// Uses zero-logit-buffer FlashSampling when `min_p <= 0`, or 4-stage Philox `min_p` when `min_p > 0`.
    pub fn decode_stochastic_chained(
        &mut self,
        model: &Qwen35MetalModel,
        first_token_id: u32,
        steps: usize,
        base_params: &SamplingParams,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
        validate_sampling_params(base_params)?;
        if (base_params.repetition_penalty - 1.0).abs() > 1e-7 {
            return Err(ModelError::Config(
                "decode_stochastic_chained does not support repetition_penalty != 1.0; use decode_sampled_step".into(),
            ));
        }
        if base_params.temperature > 0.0 && base_params.top_p > 0.0 && base_params.top_p < 1.0 {
            return Err(ModelError::Config(format!(
                "decode_stochastic_chained does not support top_p={} in (0, 1); use decode_sampled_step",
                base_params.top_p
            )));
        }
        if steps == 0 {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }
        if steps > MAX_CHAIN_STEPS {
            return Err(ModelError::Config(format!(
                "chained decode steps ({steps}) exceeds MAX_CHAIN_STEPS ({MAX_CHAIN_STEPS})"
            )));
        }
        if base_params.temperature <= 0.0 {
            return self.decode_greedy_chained(model, first_token_id, steps);
        }
        if model.supports_flash_gumbel() && base_params.min_p <= 0.0 {
            return self.decode_flash_gumbel_chained(
                model,
                first_token_id,
                steps,
                base_params.temperature,
                base_params.seed,
                base_params.step,
            );
        }

        if self.position + steps > self.max_seq {
            return Err(ModelError::Config("chained decode exceeds max_seq".into()));
        }
        let cfg = &model.config;
        let vocab = cfg.vocab_size;
        self.ensure_logits_buf(&model.ctx, 1, vocab)?;
        self.token_ring.as_mut_slice::<u32>()[0] = first_token_id;

        let logits_buf = self.logits_buf.as_ref().expect("allocated");

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        for s in 0..steps {
            let mut step_params = *base_params;
            step_params.step = base_params.step.wrapping_add(s as u64);
            self.encode_backbone(model, &enc, &self.token_ring, s * 4, 1, self.position + s);
            model.encode_lm_head_full_logits(&enc, &self.norm_x, 0, logits_buf, 0, 1);
            model.sample.encode_sample(
                &enc,
                logits_buf,
                0,
                vocab,
                &step_params,
                &self.sampler_scratch,
                &self.token_ring,
                (s + 1) * 4,
            )?;
        }
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += steps;

        let tokens = self.token_ring.as_slice::<u32>()[1..=steps].to_vec();
        Ok((tokens, timing))
    }
}
