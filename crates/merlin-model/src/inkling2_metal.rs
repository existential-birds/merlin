//! Single-command-buffer Apple Silicon Metal runtime for `Inkling-2-Mini` looped MoE (`c1`).
//!
//! Architectural highlights:
//! - **Single-Slab Direct-IO Loading (`F_NOCACHE` + `pread`):**
//!   Packs all quantized/BF16 weights into one contiguous 256B-aligned weight slab and
//!   F32 residual/bank/router/scale vectors into one compact F32 slab, avoiding macOS
//!   Unified Buffer Cache duplication. `SharedSingleSlab` (default) populates the slab in place
//!   with `< 400 MB` transient overhead and keeps peak `phys_footprint` near `1.07×` slab size
//!   (well under `36 GiB`); `PrivateSingleSlab` stages through shared memory before blitting to
//!   private memory, temporarily peaking near `2×` slab size during load.
//! - **Load-Time Fusion & Layout Transforms:**
//!   - Stacks `[q_proj, r_proj, gate_proj, sink_proj]` + `[k_proj (+ k_sconv.weight_proj)]` +
//!     `[v_proj (+ v_sconv.weight_proj)]` into one contiguous matrix per layer for 1-dispatch
//!     multi-input decode GEMV (`inkling2_qmv_multi3_affine4` / `inkling2_gemv_multi3_bf16`)
//!     and 3-dispatch `qmm_split4` prefill.
//!   - Transposes `rel_proj` from `[d_rel, rel_extent]` to `[rel_extent, d_rel]` for coalesced
//!     relative-bias loads in SDPA.
//!   - Row-interleaves per-expert `switch_mlp.{gate,up}_proj` into `[E, 2 * inter, hidden]` for
//!     fused 1-dispatch `SoftcappedSwiGLU` + per-expert `weight_scale_2` across `NVFP4`,
//!     `MXFP8`, `Affine4`, and `BF16`.
//! - **48 Independent Visit Caches (Ring-Buffered Sliding + Full):**
//!   40 sliding visits use power-of-2 ring buffers (`pos & (ring_cap - 1)`) so KV memory stays
//!   bounded regardless of `max_seq`, and 8 full visits use linear KV caches with automatic
//!   2-pass FlashDecoding Split-KV for long contexts.
//! - **Zero-Alloc Single-`MTLCommandBuffer` Decode & GPU-Indirect Chaining (`chain = 1..=32`):**
//!   Supports exact `T = 0` greedy, zero-logit-buffer softcapped `FlashSampling` (`T > 0, min_p = 0`),
//!   and GPU-chained stochastic Philox `min_p` (`T > 0, min_p > 0`).

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use half::bf16;
use merlin_metal::inkling2::{
    INKLING2_SDPA_MAX_SPLITS, Inkling2Pipelines, interleave_expert_gate_up_bf16,
    interleave_expert_gate_up_quant, transpose_rel_proj_bf16,
};
use merlin_metal::mlp_head::{LmHeadResult, MlpHeadPipelines};
use merlin_metal::quant::QuantPipelines;
use merlin_metal::sample::{SamplePipelines, SamplerScratch};
use merlin_metal::{ComputeEncoder, GpuTiming, MetalBuffer, MetalContext, MetalError};
use merlin_ops::{QuantMode, QuantSpec, SamplingParams};
use merlin_weights::{DirectCheckpointReader, TextBackboneConfig};
use safetensors::tensor::Dtype;

use crate::cpu::ModelError;
use crate::metal_engine::{KvPrecision, WeightStorageMode};

const MAX_CHAIN_STEPS: usize = 32;
const DEFAULT_PREFILL_CHUNK: usize = 512;

#[inline]
fn align256(n: usize) -> usize {
    n.next_multiple_of(256)
}

#[derive(Clone, Copy)]
struct QuantOffsets {
    spec: QuantSpec,
    w: usize,
    scales: usize,
    biases: Option<usize>,
}

#[derive(Clone, Copy)]
enum MatrixOffsets {
    Bf16(usize),
    Quant(QuantOffsets),
}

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

    fn reserve_matrix(
        &mut self,
        spec: Option<QuantSpec>,
        rows: usize,
        cols: usize,
    ) -> MatrixOffsets {
        match spec {
            None => MatrixOffsets::Bf16(self.reserve(rows * cols * 2)),
            Some(s) => {
                let w = self.reserve(rows * s.weight_row_bytes(cols));
                let scales = self.reserve(rows * s.scales_row_bytes(cols));
                let biases = if s.has_biases() {
                    Some(self.reserve(rows * s.biases_row_bytes(cols)))
                } else {
                    None
                };
                MatrixOffsets::Quant(QuantOffsets {
                    spec: s,
                    w,
                    scales,
                    biases,
                })
            }
        }
    }
}

struct CoreControllerOffsets {
    /// Stacked `[3, gate_rank, 2 * hidden]` BF16 for `(attn, k, v)`.
    ctl3_down: usize,
    /// Stacked `[3, hidden, gate_rank]` BF16 for `(attn, k, v)`.
    ctl3_forget: usize,
    /// Stacked `[3, hidden, gate_rank]` BF16 for `(attn, k, v)`.
    ctl3_gain: usize,
    /// `[gate_rank, 2 * hidden]` BF16 for `mlp`.
    ctl_mlp_down: usize,
    /// `[hidden, gate_rank]` BF16 for `mlp`.
    ctl_mlp_forget: usize,
    /// `[hidden, gate_rank]` BF16 for `mlp`.
    ctl_mlp_gain: usize,
}

struct Inkling2LayerOffsets {
    is_sliding: bool,
    is_block_boundary: bool,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    rel_extent: usize,
    /// Stacked `[r0 + r1 + r2, hidden]` (when all segments share spec; always true on Inkling-2).
    qkv_rgs: MatrixOffsets,
    r0: usize,
    r1: usize,
    r2: usize,
    o_proj: MatrixOffsets,
    /// BF16 offsets in `weight_slab`.
    q_scale: usize,
    rel_scale: usize,
    /// Transposed `[rel_extent, d_rel]` BF16 in `weight_slab`.
    rel_proj_t: usize,
    /// Static `[kv_dim, 4]` or dynamic `[4, kv_dim]` BF16 in `weight_slab`.
    k_conv_w: usize,
    v_conv_w: usize,
    attn_sconv_w: usize,
    mlp_sconv_w: usize,
    /// Sliding: `[1, hidden]` BF16; Full: stacked `[3, hidden]` BF16 (`q, k, v`).
    input_layernorms: usize,
    post_attention_layernorm: usize,
    controllers: Option<CoreControllerOffsets>,
    /// MoE router `[E, hidden]` BF16 in `weight_slab`.
    moe_gate_weight: usize,
    /// Row-interleaved `[E, 2 * inter, hidden]` in `weight_slab`.
    moe_gate_up: MatrixOffsets,
    /// `[E, hidden, inter]` in `weight_slab`.
    moe_down: MatrixOffsets,
    /// F32 offsets in `f32_slab`.
    attention_input_query: Option<usize>,
    mlp_input_query: usize,
    e_score_correction_bias: usize,
    ws2_gate: Option<usize>,
    ws2_up: Option<usize>,
    ws2_down: Option<usize>,
}

/// Resident Apple Silicon Metal model for `Inkling-2-Mini` looped MoE (`c1`).
pub struct Inkling2MetalModel {
    pub ctx: Arc<MetalContext>,
    pub config: TextBackboneConfig,
    pub storage_mode: WeightStorageMode,
    pub quant_summary: Option<String>,
    pub inkling2: Inkling2Pipelines,
    pub mlp_head: MlpHeadPipelines,
    pub quant: QuantPipelines,
    pub sample: SamplePipelines,
    weight_slab: MetalBuffer,
    f32_slab: MetalBuffer,
    embed_offsets: MatrixOffsets,
    lm_head_offsets: MatrixOffsets,
    embed_norm_bf16: usize,
    final_norm_bf16: usize,
    final_input_query_f32: usize,
    message_queries_f32: Option<usize>,
    layers: Vec<Inkling2LayerOffsets>,
    layer_indices: Vec<usize>,
    /// Active physical weight bytes streamed per `c1` decode token across all 48 visits + `lm_head`.
    pub physical_decode_bytes: u64,
    /// Equivalent uncompressed BF16 active decode bytes per `c1` token.
    pub decode_weight_bytes: u64,
    /// Total resident weight slab size in bytes (`weight_slab + f32_slab`).
    pub slab_weight_bytes: u64,
}

fn validate_proj_spec(
    reader: &DirectCheckpointReader,
    base_key: &str,
    rows: usize,
    cols: usize,
    quant_labels: &mut BTreeSet<String>,
) -> Result<Option<QuantSpec>, ModelError> {
    let spec = reader.projection_quant_spec(base_key)?;
    let w_entry = reader.tensor_entry(&format!("{base_key}.weight"))?;
    if w_entry.shape.len() != 2 {
        return Err(ModelError::Config(format!(
            "expected 2D weight for {base_key}.weight, got {:?}",
            w_entry.shape
        )));
    }
    if w_entry.shape[0] < rows {
        return Err(ModelError::Config(format!(
            "{base_key}.weight has {} rows < expected {rows}",
            w_entry.shape[0]
        )));
    }
    match spec {
        None => {
            if w_entry.shape[1] != cols {
                return Err(ModelError::Config(format!(
                    "{base_key}.weight cols {} != expected {cols}",
                    w_entry.shape[1]
                )));
            }
        }
        Some(s) => {
            s.validate_for_cols(cols)
                .map_err(|e| ModelError::Ops(e.to_string()))?;
            if w_entry.shape[1] != s.packed_cols_u32(cols) {
                return Err(ModelError::Config(format!(
                    "{base_key}.weight packed cols {} != expected {}",
                    w_entry.shape[1],
                    s.packed_cols_u32(cols)
                )));
            }
            quant_labels.insert(s.to_string());
        }
    }
    Ok(spec)
}

fn validate_expert_spec(
    reader: &DirectCheckpointReader,
    base_key: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
    quant_labels: &mut BTreeSet<String>,
) -> Result<Option<QuantSpec>, ModelError> {
    let spec = reader.projection_quant_spec(base_key)?;
    let w_entry = reader.tensor_entry(&format!("{base_key}.weight"))?;
    if w_entry.shape.len() != 3 || w_entry.shape[0] != num_experts || w_entry.shape[1] != rows {
        return Err(ModelError::Config(format!(
            "unexpected 3D expert shape {:?} for {base_key}.weight (expected [{num_experts}, {rows}, *])",
            w_entry.shape
        )));
    }
    match spec {
        None => {
            if w_entry.shape[2] != cols {
                return Err(ModelError::Config(format!(
                    "{base_key}.weight cols {} != expected {cols}",
                    w_entry.shape[2]
                )));
            }
        }
        Some(s) => {
            s.validate_for_cols(cols)
                .map_err(|e| ModelError::Ops(e.to_string()))?;
            if w_entry.shape[2] != s.packed_cols_u32(cols) {
                return Err(ModelError::Config(format!(
                    "{base_key}.weight packed cols {} != expected {}",
                    w_entry.shape[2],
                    s.packed_cols_u32(cols)
                )));
            }
            quant_labels.insert(s.to_string());
        }
    }
    Ok(spec)
}

fn read_tensor_as_bf16_bytes(
    reader: &DirectCheckpointReader,
    key: &str,
    expected_elems: usize,
) -> Result<Vec<u8>, ModelError> {
    let entry = reader.tensor_entry(key)?;
    match entry.dtype {
        Dtype::BF16 => {
            let mut buf = vec![0u8; expected_elems * 2];
            if entry.byte_len() != buf.len() {
                return Err(ModelError::Config(format!(
                    "tensor {key} byte len {} != expected {}",
                    entry.byte_len(),
                    buf.len()
                )));
            }
            reader.read_raw_tensor_into(key, &mut buf)?;
            Ok(buf)
        }
        Dtype::F32 | Dtype::F16 => {
            let vals = reader.read_f32_vec(key)?;
            if vals.len() != expected_elems {
                return Err(ModelError::Config(format!(
                    "tensor {key} elems {} != expected {expected_elems}",
                    vals.len()
                )));
            }
            let mut out = Vec::with_capacity(expected_elems * 2);
            for v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(ModelError::Config(format!(
            "unsupported dtype {other:?} for BF16 tensor {key}"
        ))),
    }
}

fn read_tensor_prefix_into(
    reader: &DirectCheckpointReader,
    key: &str,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    let entry = reader.tensor_entry(key)?;
    if dst.len() > entry.byte_len() {
        return Err(ModelError::Config(format!(
            "tensor {key} byte len {} < requested prefix {}",
            entry.byte_len(),
            dst.len()
        )));
    }
    reader.read_raw_range_into(key, 0, dst)?;
    Ok(())
}

fn read_raw_vec(reader: &DirectCheckpointReader, key: &str) -> Result<Vec<u8>, ModelError> {
    let len = reader.tensor_byte_len(key)?;
    let mut buf = vec![0u8; len];
    reader.read_raw_tensor_into(key, &mut buf)?;
    Ok(buf)
}

fn read_f32_into(
    reader: &DirectCheckpointReader,
    key: &str,
    dst_bytes: &mut [u8],
) -> Result<(), ModelError> {
    let vals = reader.read_f32_vec(key)?;
    if vals.len() * 4 != dst_bytes.len() {
        return Err(ModelError::Config(format!(
            "tensor {key} F32 len {} != expected {}",
            vals.len(),
            dst_bytes.len() / 4
        )));
    }
    for (chunk, v) in dst_bytes.as_chunks_mut::<4>().0.iter_mut().zip(vals) {
        *chunk = v.to_le_bytes();
    }
    Ok(())
}

/// Read per-expert NVFP4 `weight_scale_2` (`[num_experts]` or broadcastable scalar `[1]`) into F32 slab.
fn read_ws2_into(
    reader: &DirectCheckpointReader,
    key: &str,
    num_experts: usize,
    dst_bytes: &mut [u8],
) -> Result<(), ModelError> {
    let vals = reader.read_f32_vec(key)?;
    if vals.len() == num_experts {
        for (chunk, v) in dst_bytes.as_chunks_mut::<4>().0.iter_mut().zip(vals) {
            *chunk = v.to_le_bytes();
        }
        Ok(())
    } else if vals.len() == 1 {
        let bytes = vals[0].to_le_bytes();
        for chunk in dst_bytes.as_chunks_mut::<4>().0 {
            *chunk = bytes;
        }
        Ok(())
    } else {
        Err(ModelError::Config(format!(
            "tensor {key} F32 len {} != expected {num_experts} (or scalar 1)",
            vals.len()
        )))
    }
}

fn load_matrix_into_slab(
    reader: &DirectCheckpointReader,
    base_key: &str,
    rows: usize,
    cols: usize,
    offsets: MatrixOffsets,
    slab: &mut [u8],
) -> Result<(), ModelError> {
    match offsets {
        MatrixOffsets::Bf16(off) => {
            let entry = reader.tensor_entry(&format!("{base_key}.weight"))?;
            let byte_len = rows * cols * 2;
            if entry.dtype == Dtype::BF16 {
                read_tensor_prefix_into(
                    reader,
                    &format!("{base_key}.weight"),
                    &mut slab[off..off + byte_len],
                )?;
            } else {
                let vals = reader.read_f32_vec(&format!("{base_key}.weight"))?;
                for (i, &v) in vals[..rows * cols].iter().enumerate() {
                    slab[off + i * 2..off + i * 2 + 2]
                        .copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        MatrixOffsets::Quant(q) => {
            let w_len = rows * q.spec.weight_row_bytes(cols);
            let s_len = rows * q.spec.scales_row_bytes(cols);
            read_tensor_prefix_into(
                reader,
                &format!("{base_key}.weight"),
                &mut slab[q.w..q.w + w_len],
            )?;
            read_tensor_prefix_into(
                reader,
                &format!("{base_key}.scales"),
                &mut slab[q.scales..q.scales + s_len],
            )?;
            if let Some(b_off) = q.biases {
                let b_len = rows * q.spec.biases_row_bytes(cols);
                read_tensor_prefix_into(
                    reader,
                    &format!("{base_key}.biases"),
                    &mut slab[b_off..b_off + b_len],
                )?;
            }
        }
    }
    Ok(())
}

fn load_stacked_matrices_into_slab(
    reader: &DirectCheckpointReader,
    parts: &[(&str, usize)],
    cols: usize,
    offsets: MatrixOffsets,
    slab: &mut [u8],
) -> Result<(), ModelError> {
    match offsets {
        MatrixOffsets::Bf16(mut off) => {
            for &(key, rows) in parts {
                let bytes = rows * cols * 2;
                let entry = reader.tensor_entry(&format!("{key}.weight"))?;
                if entry.dtype == Dtype::BF16 {
                    reader.read_raw_tensor_into(
                        &format!("{key}.weight"),
                        &mut slab[off..off + bytes],
                    )?;
                } else {
                    let vals = reader.read_f32_vec(&format!("{key}.weight"))?;
                    for (i, &v) in vals.iter().enumerate() {
                        slab[off + i * 2..off + i * 2 + 2]
                            .copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
                off += bytes;
            }
        }
        MatrixOffsets::Quant(q) => {
            let mut w_off = q.w;
            let mut s_off = q.scales;
            let mut b_off = q.biases;
            for &(key, rows) in parts {
                let w_len = rows * q.spec.weight_row_bytes(cols);
                let s_len = rows * q.spec.scales_row_bytes(cols);
                reader.read_raw_tensor_into(
                    &format!("{key}.weight"),
                    &mut slab[w_off..w_off + w_len],
                )?;
                reader.read_raw_tensor_into(
                    &format!("{key}.scales"),
                    &mut slab[s_off..s_off + s_len],
                )?;
                w_off += w_len;
                s_off += s_len;
                if let Some(bo) = b_off.as_mut() {
                    let b_len = rows * q.spec.biases_row_bytes(cols);
                    reader.read_raw_tensor_into(
                        &format!("{key}.biases"),
                        &mut slab[*bo..*bo + b_len],
                    )?;
                    *bo += b_len;
                }
            }
        }
    }
    Ok(())
}

fn proj_phys_bytes(spec: Option<QuantSpec>, rows: usize, cols: usize) -> u64 {
    match spec {
        None => (rows as u64) * (cols as u64) * 2,
        Some(s) => {
            let per_row = s.weight_row_bytes(cols)
                + s.scales_row_bytes(cols)
                + if s.has_biases() {
                    s.biases_row_bytes(cols)
                } else {
                    0
                };
            (rows as u64) * (per_row as u64)
        }
    }
}

impl Inkling2MetalModel {
    /// Load an `Inkling-2-Mini` checkpoint directory directly into Metal weight slabs using
    /// `F_NOCACHE` `pread` (zero OS page-cache duplication).
    pub fn load_dir(
        ctx: Arc<MetalContext>,
        dir: impl AsRef<Path>,
        storage_mode: WeightStorageMode,
    ) -> Result<Self, ModelError> {
        Self::load_dir_with_options(ctx, dir, storage_mode, true)
    }

    /// Load an `Inkling-2-Mini` checkpoint directory with explicit `no_cache` (`F_NOCACHE`) control.
    pub fn load_dir_with_options(
        ctx: Arc<MetalContext>,
        dir: impl AsRef<Path>,
        storage_mode: WeightStorageMode,
        no_cache: bool,
    ) -> Result<Self, ModelError> {
        let reader = DirectCheckpointReader::open(dir.as_ref(), no_cache)?;
        let cfg = reader.config.clone();
        if !cfg.is_inkling2() {
            return Err(ModelError::Config(format!(
                "expected Inkling-2 model_type, got {}",
                cfg.model_type
            )));
        }

        let inkling2 = Inkling2Pipelines::new(&ctx)?;
        let mlp_head = MlpHeadPipelines::new(&ctx)?;
        let quant = QuantPipelines::new(&ctx)?;
        let sample = SamplePipelines::new(&ctx)?;

        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let d_rel = cfg.d_rel();
        let num_experts = cfg.n_routed_experts();
        let top_k = cfg.num_experts_per_tok();
        let sconv_k = cfg.sconv_kernel_size();
        let eff_vocab = cfg.effective_vocab_size();
        let block_size = cfg.n_layers_per_attn_res_block().max(1);
        let loop_cfg = cfg.loop_config;
        let layer_indices = cfg.layer_indices();

        // Fail fast on config parameters that exceed compiled Metal kernel invariants.
        if sconv_k != 4 {
            return Err(ModelError::Config(format!(
                "Inkling-2 Metal requires sconv_kernel_size == 4 (got {sconv_k})"
            )));
        }
        if cfg.head_dim > 256 || cfg.swa_head_dim() > 256 {
            return Err(ModelError::Config(format!(
                "Inkling-2 Metal requires head_dim <= 256 (got full={}, swa={})",
                cfg.head_dim,
                cfg.swa_head_dim()
            )));
        }
        if top_k == 0 || top_k > 32 || top_k > num_experts {
            return Err(ModelError::Config(format!(
                "Inkling-2 Metal requires 1 <= top_k <= min(32, num_experts) (got top_k={top_k}, num_experts={num_experts})"
            )));
        }
        let max_blocks = cfg.num_hidden_layers.div_ceil(block_size) + 1;
        if max_blocks > 31 {
            return Err(ModelError::Config(format!(
                "Inkling-2 Metal supports at most 31 AttentionResidual blocks (got {max_blocks})"
            )));
        }
        if let Some(lc) = loop_cfg {
            let n_core = lc.core_end.saturating_sub(lc.core_start);
            if n_core == 0 || n_core > 32 {
                return Err(ModelError::Config(format!(
                    "Inkling-2 Metal requires 1 <= loop core layers <= 32 (got {n_core})"
                )));
            }
        }
        if !cfg.use_value_norm_no_gamma() {
            return Err(ModelError::Config(
                "Inkling-2 Metal requires use_value_norm_no_gamma == true".into(),
            ));
        }

        let mut weight_plan = SlabPlanner::new();
        let mut f32_plan = SlabPlanner::new();
        let mut quant_labels = BTreeSet::new();

        // Embeddings & LM head
        let embed_spec = validate_proj_spec(
            &reader,
            "embed_tokens",
            cfg.vocab_size,
            hidden,
            &mut quant_labels,
        )?;
        let embed_offsets = weight_plan.reserve_matrix(embed_spec, cfg.vocab_size, hidden);

        let lm_head_spec =
            validate_proj_spec(&reader, "lm_head", eff_vocab, hidden, &mut quant_labels)?;
        let lm_head_offsets = weight_plan.reserve_matrix(lm_head_spec, eff_vocab, hidden);

        let embed_norm_bf16 = weight_plan.reserve(hidden * 2);
        let final_norm_bf16 = weight_plan.reserve(hidden * 2);
        let final_input_query_f32 = f32_plan.reserve(hidden * 4);
        let message_queries_f32 = loop_cfg.map(|lc| {
            let n_core = lc.core_end - lc.core_start;
            f32_plan.reserve(n_core * 4 * hidden * 4)
        });

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_phys_bytes = vec![0u64; cfg.num_hidden_layers];
        let mut layer_bf16_bytes = vec![0u64; cfg.num_hidden_layers];
        let mut layer_ctl_phys_bytes = vec![0u64; cfg.num_hidden_layers];

        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_sliding = cfg.layer_is_sliding(i);
            if is_sliding && cfg.sliding_window_size() == 0 {
                return Err(ModelError::Config(format!(
                    "layer {i}: sliding-window layer requires sliding_window_size > 0"
                )));
            }
            let is_block_boundary = i % block_size == 0;
            let n_heads = if is_sliding {
                cfg.swa_num_attention_heads()
            } else {
                cfg.num_attention_heads
            };
            let n_kv = if is_sliding {
                cfg.swa_num_key_value_heads()
            } else {
                cfg.num_key_value_heads
            };
            let head_dim = if is_sliding {
                cfg.swa_head_dim()
            } else {
                cfg.head_dim
            };
            let rel_extent = if is_sliding {
                cfg.sliding_window_size()
            } else {
                cfg.rel_extent()
            };
            let q_dim = n_heads * head_dim;
            let r_dim = n_heads * d_rel;
            let kv_dim = n_kv * head_dim;
            let dyn_dim = if is_sliding { 0 } else { n_kv * sconv_k };

            // Validate & ensure uniform format across stacked Q/R/Gate/Sink/K[+kd]/V[+vd]
            let s_q = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                hidden,
                &mut quant_labels,
            )?;
            let s_r = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.r_proj"),
                r_dim,
                hidden,
                &mut quant_labels,
            )?;
            let s_g = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.gate_proj"),
                q_dim,
                hidden,
                &mut quant_labels,
            )?;
            let s_s = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.sink_proj"),
                n_heads,
                hidden,
                &mut quant_labels,
            )?;
            let s_k = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                hidden,
                &mut quant_labels,
            )?;
            let s_v = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                hidden,
                &mut quant_labels,
            )?;
            let mut all_qkv_same =
                s_q == s_r && s_q == s_g && s_q == s_s && s_q == s_k && s_q == s_v;
            if !is_sliding {
                let s_kd = validate_proj_spec(
                    &reader,
                    &format!("{p}.self_attn.k_sconv.weight_proj"),
                    dyn_dim,
                    hidden,
                    &mut quant_labels,
                )?;
                let s_vd = validate_proj_spec(
                    &reader,
                    &format!("{p}.self_attn.v_sconv.weight_proj"),
                    dyn_dim,
                    hidden,
                    &mut quant_labels,
                )?;
                all_qkv_same = all_qkv_same && s_q == s_kd && s_q == s_vd;
            }
            if !all_qkv_same {
                return Err(ModelError::Config(format!(
                    "layer {i}: Inkling-2 Metal expects uniform quant spec across attention input projections"
                )));
            }
            if let Some(sq) = s_q
                && !(sq.mode == QuantMode::Affine && sq.bits == 4)
            {
                return Err(ModelError::Config(format!(
                    "layer {i}: unsupported attention quant spec {sq} (expected affine-4bit or dense BF16)"
                )));
            }
            let r0 = q_dim + r_dim + q_dim + n_heads;
            let r1 = kv_dim + dyn_dim;
            let r2 = kv_dim + dyn_dim;
            let qkv_rgs = weight_plan.reserve_matrix(s_q, r0 + r1 + r2, hidden);

            let s_o = validate_proj_spec(
                &reader,
                &format!("{p}.self_attn.o_proj"),
                hidden,
                q_dim,
                &mut quant_labels,
            )?;
            let o_proj = weight_plan.reserve_matrix(s_o, hidden, q_dim);

            let q_scale = weight_plan.reserve(q_dim * 2);
            let rel_scale = weight_plan.reserve(r_dim * 2);
            let rel_proj_t = weight_plan.reserve(rel_extent * d_rel * 2);
            let k_conv_w = weight_plan.reserve(kv_dim * sconv_k * 2);
            let v_conv_w = weight_plan.reserve(kv_dim * sconv_k * 2);
            let attn_sconv_w = weight_plan.reserve(hidden * sconv_k * 2);
            let mlp_sconv_w = weight_plan.reserve(hidden * sconv_k * 2);

            let input_layernorms = weight_plan.reserve(if is_sliding {
                hidden * 2
            } else {
                3 * hidden * 2
            });
            let post_attention_layernorm = weight_plan.reserve(hidden * 2);

            let is_core = loop_cfg.is_some_and(|lc| i >= lc.core_start && i < lc.core_end);
            let controllers = if is_core {
                let rank = loop_cfg.unwrap().gate_rank;
                let ctl3_down = weight_plan.reserve(3 * rank * 2 * hidden * 2);
                let ctl3_forget = weight_plan.reserve(3 * hidden * rank * 2);
                let ctl3_gain = weight_plan.reserve(3 * hidden * rank * 2);
                let ctl_mlp_down = weight_plan.reserve(rank * 2 * hidden * 2);
                let ctl_mlp_forget = weight_plan.reserve(hidden * rank * 2);
                let ctl_mlp_gain = weight_plan.reserve(hidden * rank * 2);
                layer_ctl_phys_bytes[i] = (4 * (rank * 2 * hidden + 2 * hidden * rank) * 2) as u64;
                Some(CoreControllerOffsets {
                    ctl3_down,
                    ctl3_forget,
                    ctl3_gain,
                    ctl_mlp_down,
                    ctl_mlp_forget,
                    ctl_mlp_gain,
                })
            } else {
                None
            };

            let moe_gate_weight = weight_plan.reserve(num_experts * hidden * 2);
            let s_mg = validate_expert_spec(
                &reader,
                &format!("{p}.mlp.switch_mlp.gate_proj"),
                num_experts,
                inter,
                hidden,
                &mut quant_labels,
            )?;
            let s_mu = validate_expert_spec(
                &reader,
                &format!("{p}.mlp.switch_mlp.up_proj"),
                num_experts,
                inter,
                hidden,
                &mut quant_labels,
            )?;
            let s_md = validate_expert_spec(
                &reader,
                &format!("{p}.mlp.switch_mlp.down_proj"),
                num_experts,
                hidden,
                inter,
                &mut quant_labels,
            )?;
            if s_mg != s_mu {
                return Err(ModelError::Config(format!(
                    "layer {i}: switch_mlp gate_proj ({s_mg:?}) != up_proj ({s_mu:?})"
                )));
            }
            for (name, spec_opt) in [("gate_up", s_mg), ("down", s_md)] {
                if let Some(sp) = spec_opt
                    && !matches!(
                        (sp.mode, sp.bits),
                        (QuantMode::Nvfp4, 4) | (QuantMode::Mxfp8, 8) | (QuantMode::Affine, 4)
                    )
                {
                    return Err(ModelError::Config(format!(
                        "layer {i}: unsupported switch_mlp {name} quant spec {sp} (expected NVFP4, MXFP8, Affine4, or BF16)"
                    )));
                }
            }
            let moe_gate_up = weight_plan.reserve_matrix(s_mg, num_experts * 2 * inter, hidden);
            let moe_down = weight_plan.reserve_matrix(s_md, num_experts * hidden, inter);

            let attention_input_query = if i > 0 {
                let nq = if is_sliding { 1 } else { 3 };
                Some(f32_plan.reserve(nq * hidden * 4))
            } else {
                None
            };
            let mlp_input_query = f32_plan.reserve(hidden * 4);
            let e_score_correction_bias = f32_plan.reserve(num_experts * 4);
            let has_ws2_g =
                reader.contains(&format!("{p}.mlp.switch_mlp.gate_proj.weight_scale_2"));
            let has_ws2_u = reader.contains(&format!("{p}.mlp.switch_mlp.up_proj.weight_scale_2"));
            let has_ws2_d =
                reader.contains(&format!("{p}.mlp.switch_mlp.down_proj.weight_scale_2"));
            if has_ws2_g != has_ws2_u {
                return Err(ModelError::Config(format!(
                    "layer {i}: mismatched weight_scale_2 presence between gate_proj ({has_ws2_g}) and up_proj ({has_ws2_u})"
                )));
            }
            let ws2_gate = has_ws2_g.then(|| f32_plan.reserve(num_experts * 4));
            let ws2_up = has_ws2_u.then(|| f32_plan.reserve(num_experts * 4));
            let ws2_down = has_ws2_d.then(|| f32_plan.reserve(num_experts * 4));

            // Per-visit active byte accounting (phys & BF16-equiv)
            let attn_phys =
                proj_phys_bytes(s_q, r0 + r1 + r2, hidden) + proj_phys_bytes(s_o, hidden, q_dim);
            let attn_bf16 = (((r0 + r1 + r2) * hidden + hidden * q_dim) * 2) as u64;
            let moe_phys = (num_experts * hidden * 2) as u64
                + proj_phys_bytes(s_mg, top_k * 2 * inter, hidden)
                + proj_phys_bytes(s_md, top_k * hidden, inter);
            let moe_bf16 =
                ((num_experts * hidden + top_k * (2 * inter * hidden + hidden * inter)) * 2) as u64;
            let small_phys = ((q_dim
                + r_dim
                + rel_extent * d_rel
                + 2 * kv_dim * sconv_k
                + 2 * hidden * sconv_k
                + (if is_sliding { 2 } else { 4 }) * hidden)
                * 2) as u64;
            layer_phys_bytes[i] = attn_phys + moe_phys + small_phys;
            layer_bf16_bytes[i] = attn_bf16 + moe_bf16 + small_phys;

            layers.push(Inkling2LayerOffsets {
                is_sliding,
                is_block_boundary,
                n_heads,
                n_kv,
                head_dim,
                rel_extent,
                qkv_rgs,
                r0,
                r1,
                r2,
                o_proj,
                q_scale,
                rel_scale,
                rel_proj_t,
                k_conv_w,
                v_conv_w,
                attn_sconv_w,
                mlp_sconv_w,
                input_layernorms,
                post_attention_layernorm,
                controllers,
                moe_gate_weight,
                moe_gate_up,
                moe_down,
                attention_input_query,
                mlp_input_query,
                e_score_correction_bias,
                ws2_gate,
                ws2_up,
                ws2_down,
            });
        }

        // Sum exact active decode bytes across all 48 scheduled visits + lm_head!
        let mut physical_decode_bytes = proj_phys_bytes(lm_head_spec, eff_vocab, hidden);
        let mut decode_weight_bytes = (eff_vocab as u64) * (hidden as u64) * 2;
        let mut core_pass = 0usize;
        for (visit, &layer_idx) in layer_indices.iter().enumerate() {
            if let Some(lc) = loop_cfg
                && layer_idx == lc.core_start
                && visit > layer_idx
            {
                core_pass += 1;
            }
            let in_core =
                loop_cfg.is_some_and(|lc| layer_idx >= lc.core_start && layer_idx < lc.core_end);
            physical_decode_bytes += layer_phys_bytes[layer_idx];
            decode_weight_bytes += layer_bf16_bytes[layer_idx];
            if in_core && core_pass > 0 {
                physical_decode_bytes += layer_ctl_phys_bytes[layer_idx];
                decode_weight_bytes += layer_ctl_phys_bytes[layer_idx];
            }
        }

        // Allocate untracked shared slabs (read-only on GPU after CPU population via F_NOCACHE pread).
        let weight_total = align256(weight_plan.cursor.max(256));
        let f32_total = align256(f32_plan.cursor.max(256));
        let mut shared_weight = ctx.alloc_shared_untracked(weight_total)?;
        let mut shared_f32 = ctx.alloc_shared_untracked(f32_total)?;

        {
            let w_slab = shared_weight.as_mut_slice::<u8>();
            let f_slab = shared_f32.as_mut_slice::<u8>();

            load_matrix_into_slab(
                &reader,
                "embed_tokens",
                cfg.vocab_size,
                hidden,
                embed_offsets,
                w_slab,
            )?;
            load_matrix_into_slab(
                &reader,
                "lm_head",
                eff_vocab,
                hidden,
                lm_head_offsets,
                w_slab,
            )?;

            let en = read_tensor_as_bf16_bytes(&reader, "embed_norm.weight", hidden)?;
            w_slab[embed_norm_bf16..embed_norm_bf16 + en.len()].copy_from_slice(&en);
            let fn_w = read_tensor_as_bf16_bytes(&reader, "norm.weight", hidden)?;
            w_slab[final_norm_bf16..final_norm_bf16 + fn_w.len()].copy_from_slice(&fn_w);
            read_f32_into(
                &reader,
                "final_input.query",
                &mut f_slab[final_input_query_f32..final_input_query_f32 + hidden * 4],
            )?;
            if let Some(mq_off) = message_queries_f32 {
                let lc = loop_cfg.unwrap();
                let n_core = lc.core_end - lc.core_start;
                read_f32_into(
                    &reader,
                    "message_queries",
                    &mut f_slab[mq_off..mq_off + n_core * 4 * hidden * 4],
                )?;
            }

            // Populate layer-by-layer (bounded transient RAM < 400 MB even on full 16.6 GB checkpoint).
            for (i, lo) in layers.iter().enumerate() {
                let p = format!("layers.{i}");
                let q_dim = lo.n_heads * lo.head_dim;
                let r_dim = lo.n_heads * d_rel;
                let kv_dim = lo.n_kv * lo.head_dim;
                let dyn_dim = if lo.is_sliding { 0 } else { lo.n_kv * sconv_k };

                let k_q = format!("{p}.self_attn.q_proj");
                let k_r = format!("{p}.self_attn.r_proj");
                let k_g = format!("{p}.self_attn.gate_proj");
                let k_s = format!("{p}.self_attn.sink_proj");
                let k_k = format!("{p}.self_attn.k_proj");
                let k_kd = format!("{p}.self_attn.k_sconv.weight_proj");
                let k_v = format!("{p}.self_attn.v_proj");
                let k_vd = format!("{p}.self_attn.v_sconv.weight_proj");

                if lo.is_sliding {
                    load_stacked_matrices_into_slab(
                        &reader,
                        &[
                            (&k_q, q_dim),
                            (&k_r, r_dim),
                            (&k_g, q_dim),
                            (&k_s, lo.n_heads),
                            (&k_k, kv_dim),
                            (&k_v, kv_dim),
                        ],
                        hidden,
                        lo.qkv_rgs,
                        w_slab,
                    )?;
                } else {
                    load_stacked_matrices_into_slab(
                        &reader,
                        &[
                            (&k_q, q_dim),
                            (&k_r, r_dim),
                            (&k_g, q_dim),
                            (&k_s, lo.n_heads),
                            (&k_k, kv_dim),
                            (&k_kd, dyn_dim),
                            (&k_v, kv_dim),
                            (&k_vd, dyn_dim),
                        ],
                        hidden,
                        lo.qkv_rgs,
                        w_slab,
                    )?;
                }
                load_matrix_into_slab(
                    &reader,
                    &format!("{p}.self_attn.o_proj"),
                    hidden,
                    q_dim,
                    lo.o_proj,
                    w_slab,
                )?;

                let qs =
                    read_tensor_as_bf16_bytes(&reader, &format!("{p}.self_attn.q_scale"), q_dim)?;
                w_slab[lo.q_scale..lo.q_scale + qs.len()].copy_from_slice(&qs);
                let rs =
                    read_tensor_as_bf16_bytes(&reader, &format!("{p}.self_attn.rel_scale"), r_dim)?;
                w_slab[lo.rel_scale..lo.rel_scale + rs.len()].copy_from_slice(&rs);
                let rp_raw = read_tensor_as_bf16_bytes(
                    &reader,
                    &format!("{p}.self_attn.rel_proj"),
                    d_rel * lo.rel_extent,
                )?;
                let rp_t = transpose_rel_proj_bf16(&rp_raw, d_rel, lo.rel_extent)?;
                w_slab[lo.rel_proj_t..lo.rel_proj_t + rp_t.len()].copy_from_slice(&rp_t);

                let kc_key = if lo.is_sliding {
                    format!("{p}.self_attn.k_sconv.conv.weight")
                } else {
                    format!("{p}.self_attn.k_sconv.static_weight")
                };
                let vc_key = if lo.is_sliding {
                    format!("{p}.self_attn.v_sconv.conv.weight")
                } else {
                    format!("{p}.self_attn.v_sconv.static_weight")
                };
                let kcw = read_tensor_as_bf16_bytes(&reader, &kc_key, kv_dim * sconv_k)?;
                w_slab[lo.k_conv_w..lo.k_conv_w + kcw.len()].copy_from_slice(&kcw);
                let vcw = read_tensor_as_bf16_bytes(&reader, &vc_key, kv_dim * sconv_k)?;
                w_slab[lo.v_conv_w..lo.v_conv_w + vcw.len()].copy_from_slice(&vcw);

                let ascw = read_tensor_as_bf16_bytes(
                    &reader,
                    &format!("{p}.attn_sconv.conv.weight"),
                    hidden * sconv_k,
                )?;
                w_slab[lo.attn_sconv_w..lo.attn_sconv_w + ascw.len()].copy_from_slice(&ascw);
                let mscw = read_tensor_as_bf16_bytes(
                    &reader,
                    &format!("{p}.mlp_sconv.conv.weight"),
                    hidden * sconv_k,
                )?;
                w_slab[lo.mlp_sconv_w..lo.mlp_sconv_w + mscw.len()].copy_from_slice(&mscw);

                if lo.is_sliding {
                    let ln = read_tensor_as_bf16_bytes(
                        &reader,
                        &format!("{p}.input_layernorm.weight"),
                        hidden,
                    )?;
                    w_slab[lo.input_layernorms..lo.input_layernorms + ln.len()]
                        .copy_from_slice(&ln);
                } else {
                    for (idx, nm) in [
                        "q_input_layernorm",
                        "k_input_layernorm",
                        "v_input_layernorm",
                    ]
                    .iter()
                    .enumerate()
                    {
                        let ln = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{p}.{nm}.weight"),
                            hidden,
                        )?;
                        let dst = lo.input_layernorms + idx * hidden * 2;
                        w_slab[dst..dst + ln.len()].copy_from_slice(&ln);
                    }
                }
                let paln = read_tensor_as_bf16_bytes(
                    &reader,
                    &format!("{p}.post_attention_layernorm.weight"),
                    hidden,
                )?;
                w_slab[lo.post_attention_layernorm..lo.post_attention_layernorm + paln.len()]
                    .copy_from_slice(&paln);

                if let Some(ctl) = &lo.controllers {
                    let rank = loop_cfg.unwrap().gate_rank;
                    let down_bytes = rank * 2 * hidden * 2;
                    let fg_bytes = hidden * rank * 2;
                    for (idx, nm) in ["attn", "k", "v"].iter().enumerate() {
                        let dw = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{p}.controllers.{nm}.down_weight"),
                            rank * 2 * hidden,
                        )?;
                        let fw = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{p}.controllers.{nm}.forget_weight"),
                            hidden * rank,
                        )?;
                        let gw = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{p}.controllers.{nm}.gain_weight"),
                            hidden * rank,
                        )?;
                        w_slab[ctl.ctl3_down + idx * down_bytes
                            ..ctl.ctl3_down + (idx + 1) * down_bytes]
                            .copy_from_slice(&dw);
                        w_slab[ctl.ctl3_forget + idx * fg_bytes
                            ..ctl.ctl3_forget + (idx + 1) * fg_bytes]
                            .copy_from_slice(&fw);
                        w_slab
                            [ctl.ctl3_gain + idx * fg_bytes..ctl.ctl3_gain + (idx + 1) * fg_bytes]
                            .copy_from_slice(&gw);
                    }
                    let dw = read_tensor_as_bf16_bytes(
                        &reader,
                        &format!("{p}.controllers.mlp.down_weight"),
                        rank * 2 * hidden,
                    )?;
                    let fw = read_tensor_as_bf16_bytes(
                        &reader,
                        &format!("{p}.controllers.mlp.forget_weight"),
                        hidden * rank,
                    )?;
                    let gw = read_tensor_as_bf16_bytes(
                        &reader,
                        &format!("{p}.controllers.mlp.gain_weight"),
                        hidden * rank,
                    )?;
                    w_slab[ctl.ctl_mlp_down..ctl.ctl_mlp_down + down_bytes].copy_from_slice(&dw);
                    w_slab[ctl.ctl_mlp_forget..ctl.ctl_mlp_forget + fg_bytes].copy_from_slice(&fw);
                    w_slab[ctl.ctl_mlp_gain..ctl.ctl_mlp_gain + fg_bytes].copy_from_slice(&gw);
                }

                // MoE router & experts (row-interleave gate_proj + up_proj per layer!)
                let mgw = read_tensor_as_bf16_bytes(
                    &reader,
                    &format!("{p}.mlp.gate_weight"),
                    num_experts * hidden,
                )?;
                w_slab[lo.moe_gate_weight..lo.moe_gate_weight + mgw.len()].copy_from_slice(&mgw);

                let g_base = format!("{p}.mlp.switch_mlp.gate_proj");
                let u_base = format!("{p}.mlp.switch_mlp.up_proj");
                let d_base = format!("{p}.mlp.switch_mlp.down_proj");
                match lo.moe_gate_up {
                    MatrixOffsets::Bf16(off) => {
                        let gb = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{g_base}.weight"),
                            num_experts * inter * hidden,
                        )?;
                        let ub = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{u_base}.weight"),
                            num_experts * inter * hidden,
                        )?;
                        let interleaved =
                            interleave_expert_gate_up_bf16(num_experts, inter, hidden, &gb, &ub)?;
                        w_slab[off..off + interleaved.len()].copy_from_slice(&interleaved);
                    }
                    MatrixOffsets::Quant(q) => {
                        let gw = read_raw_vec(&reader, &format!("{g_base}.weight"))?;
                        let gs = read_raw_vec(&reader, &format!("{g_base}.scales"))?;
                        let gb = if q.spec.has_biases() {
                            Some(read_raw_vec(&reader, &format!("{g_base}.biases"))?)
                        } else {
                            None
                        };
                        let uw = read_raw_vec(&reader, &format!("{u_base}.weight"))?;
                        let us = read_raw_vec(&reader, &format!("{u_base}.scales"))?;
                        let ub = if q.spec.has_biases() {
                            Some(read_raw_vec(&reader, &format!("{u_base}.biases"))?)
                        } else {
                            None
                        };
                        let (ow, os, ob) = interleave_expert_gate_up_quant(
                            q.spec,
                            num_experts,
                            inter,
                            hidden,
                            &gw,
                            &gs,
                            gb.as_deref(),
                            &uw,
                            &us,
                            ub.as_deref(),
                        )?;
                        w_slab[q.w..q.w + ow.len()].copy_from_slice(&ow);
                        w_slab[q.scales..q.scales + os.len()].copy_from_slice(&os);
                        if let (Some(b_off), Some(ob_bytes)) = (q.biases, ob) {
                            w_slab[b_off..b_off + ob_bytes.len()].copy_from_slice(&ob_bytes);
                        }
                    }
                }
                match lo.moe_down {
                    MatrixOffsets::Bf16(off) => {
                        let db = read_tensor_as_bf16_bytes(
                            &reader,
                            &format!("{d_base}.weight"),
                            num_experts * hidden * inter,
                        )?;
                        w_slab[off..off + db.len()].copy_from_slice(&db);
                    }
                    MatrixOffsets::Quant(q) => {
                        let w_len = num_experts * hidden * q.spec.weight_row_bytes(inter);
                        let s_len = num_experts * hidden * q.spec.scales_row_bytes(inter);
                        reader.read_raw_tensor_into(
                            &format!("{d_base}.weight"),
                            &mut w_slab[q.w..q.w + w_len],
                        )?;
                        reader.read_raw_tensor_into(
                            &format!("{d_base}.scales"),
                            &mut w_slab[q.scales..q.scales + s_len],
                        )?;
                        if let Some(b_off) = q.biases {
                            let b_len = num_experts * hidden * q.spec.biases_row_bytes(inter);
                            reader.read_raw_tensor_into(
                                &format!("{d_base}.biases"),
                                &mut w_slab[b_off..b_off + b_len],
                            )?;
                        }
                    }
                }

                // F32 slab entries
                if let Some(aq_off) = lo.attention_input_query {
                    let nq = if lo.is_sliding { 1 } else { 3 };
                    read_f32_into(
                        &reader,
                        &format!("{p}.attention_input.query"),
                        &mut f_slab[aq_off..aq_off + nq * hidden * 4],
                    )?;
                }
                read_f32_into(
                    &reader,
                    &format!("{p}.mlp_input.query"),
                    &mut f_slab[lo.mlp_input_query..lo.mlp_input_query + hidden * 4],
                )?;
                read_f32_into(
                    &reader,
                    &format!("{p}.mlp.e_score_correction_bias"),
                    &mut f_slab
                        [lo.e_score_correction_bias..lo.e_score_correction_bias + num_experts * 4],
                )?;
                if let Some(off) = lo.ws2_gate {
                    read_ws2_into(
                        &reader,
                        &format!("{g_base}.weight_scale_2"),
                        num_experts,
                        &mut f_slab[off..off + num_experts * 4],
                    )?;
                }
                if let Some(off) = lo.ws2_up {
                    read_ws2_into(
                        &reader,
                        &format!("{u_base}.weight_scale_2"),
                        num_experts,
                        &mut f_slab[off..off + num_experts * 4],
                    )?;
                }
                if let Some(off) = lo.ws2_down {
                    read_ws2_into(
                        &reader,
                        &format!("{d_base}.weight_scale_2"),
                        num_experts,
                        &mut f_slab[off..off + num_experts * 4],
                    )?;
                }
            }
        }

        // `SharedSingleSlab` keeps the populated slab in place (`~1.07x` peak RSS);
        // `PrivateSingleSlab` allocates a second private slab and blits from shared (temporarily ~2x peak).
        let (weight_slab, f32_slab) = match storage_mode {
            WeightStorageMode::SharedSingleSlab => (shared_weight, shared_f32),
            WeightStorageMode::PrivateSingleSlab => {
                let priv_w = ctx.alloc_private_untracked(weight_total)?;
                let priv_f = ctx.alloc_private_untracked(f32_total)?;
                let chunk = 256 * 1024 * 1024;
                let mut off = 0usize;
                while off < weight_total {
                    let len = (weight_total - off).min(chunk);
                    let batch = ctx.begin_batch()?;
                    batch.blit_copy(&shared_weight, off, &priv_w, off, len)?;
                    batch.commit_and_wait()?;
                    off += len;
                }
                let batch = ctx.begin_batch()?;
                batch.blit_copy(&shared_f32, 0, &priv_f, 0, f32_total)?;
                batch.commit_and_wait()?;
                (priv_w, priv_f)
            }
        };

        let quant_summary = if quant_labels.is_empty() {
            None
        } else {
            Some(quant_labels.into_iter().collect::<Vec<_>>().join(", "))
        };

        Ok(Self {
            ctx,
            config: cfg,
            storage_mode,
            quant_summary,
            inkling2,
            mlp_head,
            quant,
            sample,
            weight_slab,
            f32_slab,
            embed_offsets,
            lm_head_offsets,
            embed_norm_bf16,
            final_norm_bf16,
            final_input_query_f32,
            message_queries_f32,
            layers,
            layer_indices,
            physical_decode_bytes,
            decode_weight_bytes,
            slab_weight_bytes: (weight_total + f32_total) as u64,
        })
    }

    /// Create a stateful Metal inference session with 48 independent visit caches
    /// (ring-buffered sliding visits + full causal visits).
    pub fn new_session(
        &self,
        max_seq: usize,
        kv_precision: KvPrecision,
    ) -> Result<Inkling2MetalSession, ModelError> {
        Inkling2MetalSession::new(self, max_seq, kv_precision)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_linear(
        &self,
        enc: &ComputeEncoder,
        mat: MatrixOffsets,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        match mat {
            MatrixOffsets::Bf16(w_off) => {
                self.mlp_head.encode_linear_bf16(
                    &self.ctx,
                    enc,
                    &self.weight_slab,
                    w_off,
                    x,
                    x_off,
                    y,
                    y_off,
                    rows,
                    out_dim,
                    in_dim,
                );
            }
            MatrixOffsets::Quant(q) => {
                if rows == 1 {
                    self.quant.encode_qmv(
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
                        out_dim,
                        in_dim,
                    );
                } else {
                    self.quant.encode_qmm(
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
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_greedy(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &MetalBuffer,
        out: &MetalBuffer,
        out_off: usize,
    ) {
        let vocab = self.config.effective_vocab_size();
        let hidden = self.config.hidden_size;
        let softcap = self.config.final_logit_softcapping_f32();
        match self.lm_head_offsets {
            MatrixOffsets::Bf16(w_off) => {
                self.mlp_head.encode_lm_head_fused_argmax_lse_softcap(
                    enc,
                    &self.weight_slab,
                    w_off,
                    x,
                    x_off,
                    scratch,
                    0,
                    out,
                    out_off,
                    vocab,
                    hidden,
                    softcap,
                );
            }
            MatrixOffsets::Quant(q) => {
                self.quant.encode_lm_head_quant_softcap(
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
                    out,
                    out_off,
                    vocab,
                    hidden,
                    softcap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_flash_gumbel(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &MetalBuffer,
        out_tok: &MetalBuffer,
        out_tok_off: usize,
        temperature: f32,
        seed: u64,
        step: u64,
    ) {
        let vocab = self.config.effective_vocab_size();
        let hidden = self.config.hidden_size;
        let softcap = self.config.final_logit_softcapping_f32();
        match self.lm_head_offsets {
            MatrixOffsets::Bf16(w_off) => {
                self.mlp_head.encode_lm_head_flash_gumbel_sample_softcap(
                    enc,
                    &self.weight_slab,
                    w_off,
                    x,
                    x_off,
                    scratch,
                    0,
                    out_tok,
                    out_tok_off,
                    vocab,
                    hidden,
                    temperature,
                    seed,
                    step,
                    softcap,
                );
            }
            MatrixOffsets::Quant(q) => {
                self.quant.encode_lm_head_quant_flash_gumbel_softcap(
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
                    out_tok,
                    out_tok_off,
                    vocab,
                    hidden,
                    temperature,
                    seed,
                    step,
                    softcap,
                );
            }
        }
    }

    fn encode_lm_head_full_logits(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_off: usize,
        logits: &MetalBuffer,
        logits_off: usize,
        rows: usize,
    ) {
        let vocab = self.config.effective_vocab_size();
        let hidden = self.config.hidden_size;
        self.encode_linear(
            enc,
            self.lm_head_offsets,
            x,
            x_off,
            logits,
            logits_off,
            rows,
            vocab,
            hidden,
        );
        let cap = self.config.final_logit_softcapping_f32();
        if cap > 0.0 {
            self.inkling2
                .encode_logit_softcap_inplace(enc, logits, logits_off, rows * vocab, cap);
        }
    }
}

struct VisitCacheMeta {
    kv_stride: usize,
    ring_mask: usize,
    k_cache_off: usize,
    v_cache_off: usize,
    k_sconv_off: usize,
    v_sconv_off: usize,
    attn_sconv_off: usize,
    mlp_sconv_off: usize,
}

/// Stateful single-stream (`c1`) Metal inference session for `Inkling-2-Mini`.
pub struct Inkling2MetalSession {
    pub max_seq: usize,
    pub position: usize,
    pub kv_precision: KvPrecision,
    prefill_chunk: usize,
    /// Persistent `StorageModePrivate` KV cache arena across all 48 visits.
    kv_arena: MetalBuffer,
    /// Persistent `StorageModePrivate` rolling conv state arena (4 states × 48 visits).
    conv_arena: MetalBuffer,
    visit_meta: Vec<VisitCacheMeta>,
    /// Current activation scratch capacity (`>= 1`, grows up to `prefill_chunk`).
    scratch_seq_cap: usize,
    max_blocks: usize,
    n_core: usize,
    // Activation scratch buffers (`StorageModePrivate`)
    x_buf: MetalBuffer,
    prelude_x_buf: MetalBuffer,
    residual_buf: MetalBuffer,
    blocks_buf: MetalBuffer,
    bank_buf: MetalBuffer,
    messages_buf: MetalBuffer,
    norm_messages_buf: MetalBuffer,
    mixed_buf: MetalBuffer,
    norm_mixed_buf: MetalBuffer,
    ctl_hidden_buf: MetalBuffer,
    ctl_out_buf: MetalBuffer,
    attn_in_buf: MetalBuffer,
    qkv_buf: MetalBuffer,
    kv_conv_tmp_buf: MetalBuffer,
    attn_out_buf: MetalBuffer,
    o_out_buf: MetalBuffer,
    mlp_in_buf: MetalBuffer,
    moe_scores_buf: MetalBuffer,
    moe_topk_idx_buf: MetalBuffer,
    moe_topk_w_buf: MetalBuffer,
    moe_act_buf: MetalBuffer,
    mlp_out_buf: MetalBuffer,
    norm_x: MetalBuffer,
    // 2-pass FlashDecoding split-KV scratch
    sdpa_partial_m: MetalBuffer,
    sdpa_partial_l: MetalBuffer,
    sdpa_partial_o: MetalBuffer,
    // LM head & sampling scratch
    lm_head_scratch: MetalBuffer,
    lm_head_results: MetalBuffer,
    flash_gumbel_scratch: MetalBuffer,
    sampler_scratch: SamplerScratch,
    token_ring: MetalBuffer,
    prompt_tokens_buf: MetalBuffer,
    recent_tokens_buf: MetalBuffer,
    logits_buf: Option<MetalBuffer>,
    logits_rows_cap: usize,
}

impl Inkling2MetalSession {
    fn new(
        model: &Inkling2MetalModel,
        max_seq: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, ModelError> {
        let cfg = &model.config;
        let max_seq = max_seq.max(1);
        let prefill_chunk = DEFAULT_PREFILL_CHUNK.min(max_seq);
        let elem_bytes = match kv_precision {
            KvPrecision::Bf16 => 2usize,
            KvPrecision::F32 => 4usize,
        };

        let mut kv_plan = SlabPlanner::new();
        let mut conv_plan = SlabPlanner::new();
        let mut visit_meta = Vec::with_capacity(model.layer_indices.len());

        for &layer_idx in &model.layer_indices {
            let lo = &model.layers[layer_idx];
            let (kv_stride, ring_mask) = if lo.is_sliding {
                let sw = cfg.sliding_window_size();
                let ring_cap = (sw + prefill_chunk).max(sw.max(2)).next_power_of_two();
                (ring_cap, ring_cap - 1)
            } else {
                (max_seq, 0)
            };
            let kv_bytes = lo.n_kv * kv_stride * lo.head_dim * elem_bytes;
            let k_cache_off = kv_plan.reserve(kv_bytes);
            let v_cache_off = kv_plan.reserve(kv_bytes);
            let sconv_k = cfg.sconv_kernel_size();
            let kv_conv_bytes = (sconv_k - 1) * lo.n_kv * lo.head_dim * 4;
            let hid_conv_bytes = (sconv_k - 1) * cfg.hidden_size * 4;
            let k_sconv_off = conv_plan.reserve(kv_conv_bytes);
            let v_sconv_off = conv_plan.reserve(kv_conv_bytes);
            let attn_sconv_off = conv_plan.reserve(hid_conv_bytes);
            let mlp_sconv_off = conv_plan.reserve(hid_conv_bytes);

            visit_meta.push(VisitCacheMeta {
                kv_stride,
                ring_mask,
                k_cache_off,
                v_cache_off,
                k_sconv_off,
                v_sconv_off,
                attn_sconv_off,
                mlp_sconv_off,
            });
        }

        let kv_arena = model.ctx.alloc_private(align256(kv_plan.cursor.max(256)))?;
        let conv_arena = model
            .ctx
            .alloc_private(align256(conv_plan.cursor.max(256)))?;

        // Zero-initialize rolling conv states.
        let batch = model.ctx.begin_batch()?;
        batch.blit_fill(&conv_arena, 0, conv_arena.len_bytes(), 0)?;
        batch.commit_and_wait()?;

        let block_size = cfg.n_layers_per_attn_res_block().max(1);
        let max_blocks = cfg.num_hidden_layers.div_ceil(block_size) + 2;
        let n_core = cfg
            .loop_config
            .map(|lc| lc.core_end - lc.core_start)
            .unwrap_or(1)
            .max(1);
        let eff_vocab = cfg.effective_vocab_size();
        let max_n_heads = cfg.num_attention_heads.max(cfg.swa_num_attention_heads());
        let max_hd = cfg.head_dim.max(cfg.swa_head_dim());

        let initial_cap = 1usize;
        let (
            x_buf,
            prelude_x_buf,
            residual_buf,
            blocks_buf,
            bank_buf,
            messages_buf,
            norm_messages_buf,
            mixed_buf,
            norm_mixed_buf,
            ctl_hidden_buf,
            ctl_out_buf,
            attn_in_buf,
            qkv_buf,
            kv_conv_tmp_buf,
            attn_out_buf,
            o_out_buf,
            mlp_in_buf,
            moe_scores_buf,
            moe_topk_idx_buf,
            moe_topk_w_buf,
            moe_act_buf,
            mlp_out_buf,
            norm_x,
        ) = Self::alloc_activation_scratch(model, initial_cap, max_blocks, n_core)?;

        let lm_head_scratch_bytes = MlpHeadPipelines::lm_head_scratch_bytes(eff_vocab)
            .max(QuantPipelines::lm_head_scratch_bytes(eff_vocab));
        let fg_scratch_bytes = MlpHeadPipelines::flash_gumbel_scratch_bytes(eff_vocab)
            .max(QuantPipelines::flash_gumbel_scratch_bytes(eff_vocab));

        Ok(Self {
            max_seq,
            position: 0,
            kv_precision,
            prefill_chunk,
            kv_arena,
            conv_arena,
            visit_meta,
            scratch_seq_cap: initial_cap,
            max_blocks,
            n_core,
            x_buf,
            prelude_x_buf,
            residual_buf,
            blocks_buf,
            bank_buf,
            messages_buf,
            norm_messages_buf,
            mixed_buf,
            norm_mixed_buf,
            ctl_hidden_buf,
            ctl_out_buf,
            attn_in_buf,
            qkv_buf,
            kv_conv_tmp_buf,
            attn_out_buf,
            o_out_buf,
            mlp_in_buf,
            moe_scores_buf,
            moe_topk_idx_buf,
            moe_topk_w_buf,
            moe_act_buf,
            mlp_out_buf,
            norm_x,
            sdpa_partial_m: model
                .ctx
                .alloc_private(max_n_heads * INKLING2_SDPA_MAX_SPLITS * 4)?,
            sdpa_partial_l: model
                .ctx
                .alloc_private(max_n_heads * INKLING2_SDPA_MAX_SPLITS * 4)?,
            sdpa_partial_o: model
                .ctx
                .alloc_private(max_n_heads * INKLING2_SDPA_MAX_SPLITS * max_hd * 4)?,
            lm_head_scratch: model.ctx.alloc_private(lm_head_scratch_bytes)?,
            lm_head_results: model
                .ctx
                .alloc_shared(MAX_CHAIN_STEPS * std::mem::size_of::<LmHeadResult>())?,
            flash_gumbel_scratch: model.ctx.alloc_private(fg_scratch_bytes)?,
            sampler_scratch: SamplerScratch::new(&model.ctx, eff_vocab)?,
            token_ring: model.ctx.alloc_shared((MAX_CHAIN_STEPS + 1) * 4)?,
            prompt_tokens_buf: model.ctx.alloc_shared(prefill_chunk * 4)?,
            recent_tokens_buf: model.ctx.alloc_shared(max_seq.max(64) * 4)?,
            logits_buf: None,
            logits_rows_cap: 0,
        })
    }

    #[allow(clippy::type_complexity)]
    fn alloc_activation_scratch(
        model: &Inkling2MetalModel,
        cap_seq: usize,
        max_blocks: usize,
        n_core: usize,
    ) -> Result<
        (
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
            MetalBuffer,
        ),
        MetalError,
    > {
        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let rank = cfg.loop_config.map(|lc| lc.gate_rank).unwrap_or(1).max(1);
        let max_qkv_row = model
            .layers
            .iter()
            .map(|l| l.r0 + l.r1 + l.r2)
            .max()
            .unwrap_or(hidden);
        let max_q_dim = model
            .layers
            .iter()
            .map(|l| l.n_heads * l.head_dim)
            .max()
            .unwrap_or(hidden);
        let max_kv_dim = model
            .layers
            .iter()
            .map(|l| l.n_kv * l.head_dim)
            .max()
            .unwrap_or(hidden);
        let ctx = &model.ctx;
        Ok((
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(max_blocks * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(n_core * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(4 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(4 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(3 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(3 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(3 * cap_seq * rank * 4))?,
            ctx.alloc_private(align256(3 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(3 * cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * max_qkv_row * 4 + 2048))?,
            ctx.alloc_private(align256(2 * cap_seq * max_kv_dim * 4))?,
            ctx.alloc_private(align256(cap_seq * max_q_dim * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * cfg.n_routed_experts() * 4))?,
            ctx.alloc_private(align256(cap_seq * cfg.num_experts_per_tok() * 4))?,
            ctx.alloc_private(align256(cap_seq * cfg.num_experts_per_tok() * 4))?,
            ctx.alloc_private(align256(cap_seq * cfg.num_experts_per_tok() * inter * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
            ctx.alloc_private(align256(cap_seq * hidden * 4))?,
        ))
    }

    fn ensure_scratch_cap(
        &mut self,
        model: &Inkling2MetalModel,
        seq_len: usize,
    ) -> Result<(), ModelError> {
        if seq_len <= self.scratch_seq_cap {
            return Ok(());
        }
        let new_cap = seq_len;
        let (
            x_buf,
            prelude_x_buf,
            residual_buf,
            blocks_buf,
            bank_buf,
            messages_buf,
            norm_messages_buf,
            mixed_buf,
            norm_mixed_buf,
            ctl_hidden_buf,
            ctl_out_buf,
            attn_in_buf,
            qkv_buf,
            kv_conv_tmp_buf,
            attn_out_buf,
            o_out_buf,
            mlp_in_buf,
            moe_scores_buf,
            moe_topk_idx_buf,
            moe_topk_w_buf,
            moe_act_buf,
            mlp_out_buf,
            norm_x,
        ) = Self::alloc_activation_scratch(model, new_cap, self.max_blocks, self.n_core)?;
        self.scratch_seq_cap = new_cap;
        self.x_buf = x_buf;
        self.prelude_x_buf = prelude_x_buf;
        self.residual_buf = residual_buf;
        self.blocks_buf = blocks_buf;
        self.bank_buf = bank_buf;
        self.messages_buf = messages_buf;
        self.norm_messages_buf = norm_messages_buf;
        self.mixed_buf = mixed_buf;
        self.norm_mixed_buf = norm_mixed_buf;
        self.ctl_hidden_buf = ctl_hidden_buf;
        self.ctl_out_buf = ctl_out_buf;
        self.attn_in_buf = attn_in_buf;
        self.qkv_buf = qkv_buf;
        self.kv_conv_tmp_buf = kv_conv_tmp_buf;
        self.attn_out_buf = attn_out_buf;
        self.o_out_buf = o_out_buf;
        self.mlp_in_buf = mlp_in_buf;
        self.moe_scores_buf = moe_scores_buf;
        self.moe_topk_idx_buf = moe_topk_idx_buf;
        self.moe_topk_w_buf = moe_topk_w_buf;
        self.moe_act_buf = moe_act_buf;
        self.mlp_out_buf = mlp_out_buf;
        self.norm_x = norm_x;
        Ok(())
    }

    fn ensure_logits_buf(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        vocab: usize,
    ) -> Result<(), ModelError> {
        if rows <= self.logits_rows_cap && self.logits_buf.is_some() {
            return Ok(());
        }
        self.logits_buf = Some(ctx.alloc_shared(rows * vocab * 4)?);
        self.logits_rows_cap = rows;
        Ok(())
    }

    /// Reset session position and clear all 48 short-convolution rolling states.
    pub fn reset(&mut self, model: &Inkling2MetalModel) -> Result<(), ModelError> {
        let batch = model.ctx.begin_batch()?;
        batch.blit_fill(&self.conv_arena, 0, self.conv_arena.len_bytes(), 0)?;
        batch.commit_and_wait()?;
        self.position = 0;
        Ok(())
    }

    /// Encode the complete 48-visit `Inkling-2-Mini` backbone into a single active
    /// `ComputeEncoder` (`seq_len >= 1`), leaving the final normed hidden state in `self.norm_x`.
    fn encode_backbone(
        &self,
        model: &Inkling2MetalModel,
        enc: &ComputeEncoder,
        token_ids: &MetalBuffer,
        tok_off: usize,
        seq_len: usize,
        start_pos: usize,
    ) {
        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps_f32();
        let d_rel = cfg.d_rel();
        let sconv_k = cfg.sconv_kernel_size();
        let norm_vals = cfg.attn_res_normalize_values();
        let sw_size = cfg.sliding_window_size();
        let n_experts = cfg.n_routed_experts();
        let top_k = cfg.num_experts_per_tok();
        let route_scale = cfg.route_scale_f32();
        let gate_cap = cfg.mlp_gate_softcap_f32();
        let up_cap = cfg.mlp_up_softcap_f32();
        let qk_clip = cfg.qk_l2_clip_threshold_f32();
        let rel_clip = cfg.rel_l2_clip_threshold_f32();
        let (log_alpha_full, log_n_floor) = match cfg.log_scaling_n_floor {
            Some(n_floor) if n_floor > 0 => (cfg.log_scaling_alpha_f32(), n_floor as f32),
            _ => (0.0f32, 1.0f32),
        };
        let kv_bf16 = matches!(self.kv_precision, KvPrecision::Bf16);
        let loop_cfg = cfg.loop_config;
        let stream_stride_elems = seq_len * hidden;
        let stream_stride_bytes = stream_stride_elems * 4;
        let block_stride_elems = stream_stride_elems;
        let core_stride_elems = stream_stride_elems;

        // 1. embed_tokens + embed_norm -> x_buf
        match model.embed_offsets {
            MatrixOffsets::Bf16(w_off) => {
                model.mlp_head.encode_embed_gather_bf16(
                    enc,
                    &model.weight_slab,
                    w_off,
                    token_ids,
                    tok_off,
                    &self.o_out_buf,
                    0,
                    cfg.vocab_size,
                    hidden,
                    seq_len,
                );
            }
            MatrixOffsets::Quant(q) => {
                model.quant.encode_embed_gather_quant(
                    enc,
                    q.spec,
                    &model.weight_slab,
                    q.w,
                    &model.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&model.weight_slab, b)),
                    token_ids,
                    tok_off,
                    &self.o_out_buf,
                    0,
                    cfg.vocab_size,
                    hidden,
                    seq_len,
                );
            }
        }
        model.inkling2.encode_rmsnorm_multi_bf16(
            enc,
            &self.o_out_buf,
            0,
            &model.weight_slab,
            model.embed_norm_bf16,
            &self.x_buf,
            0,
            1,
            seq_len,
            hidden,
            eps,
            true,
        );

        let mut num_blocks = 0usize;
        let mut prelude_blocks_len = 0usize;
        let mut num_bank_states = 0usize;

        // 2. Execute all 48 scheduled layer visits!
        for (visit, &layer_idx) in model.layer_indices.iter().enumerate() {
            let lo = &model.layers[layer_idx];
            let vm = &self.visit_meta[visit];
            let mut is_loop_restart = false;

            if let Some(lc) = loop_cfg
                && layer_idx == lc.core_start
            {
                if visit == layer_idx {
                    // Entry into pass 0: prelude_x was already saved by layer core_start - 1.
                    prelude_blocks_len = num_blocks;
                } else {
                    // Entry into pass 1 or pass 2: build normalized cross-pass message bank
                    // from completed core AttentionResidual blocks (`blocks[prelude_blocks_len + 1..]`)
                    // plus the final core partial `x`, then reset `x` to `prelude_x` and `blocks`
                    // to `prelude_blocks_len` (matching `mlx-vlm` `TextModel.__call__`).
                    let core_start_blk = prelude_blocks_len + 1;
                    let completed_core = num_blocks.saturating_sub(core_start_blk);
                    let n_bank = completed_core + 1;
                    let (src_buf, src_off) = if completed_core > 0 {
                        (&self.blocks_buf, core_start_blk * stream_stride_bytes)
                    } else {
                        (&self.x_buf, 0)
                    };
                    model.inkling2.encode_bank_build(
                        enc,
                        src_buf,
                        src_off,
                        &self.bank_buf,
                        0,
                        n_bank,
                        seq_len,
                        hidden,
                        core_stride_elems,
                        eps,
                    );
                    num_blocks = prelude_blocks_len;
                    num_bank_states = n_bank;
                    is_loop_restart = true;
                }
            }

            let in_core =
                loop_cfg.is_some_and(|lc| layer_idx >= lc.core_start && layer_idx < lc.core_end);
            let has_messages = num_bank_states > 0 && in_core;
            let x_in_buf = if is_loop_restart {
                &self.prelude_x_buf
            } else {
                &self.x_buf
            };

            // 2a. Pre-Attention: [fused bank_mix + attention_input] + [triple controllers] + input_layernorm(s)
            if has_messages {
                let lc = loop_cfg.unwrap();
                let mq_off = model.message_queries_f32.unwrap()
                    + (layer_idx - lc.core_start) * 4 * hidden * 4;
                let nq = if lo.is_sliding { 1 } else { 3 };
                let aq_off = lo
                    .attention_input_query
                    .expect("core layer has attention_input");
                model.inkling2.encode_bank_mix_attn_res(
                    enc,
                    &self.bank_buf,
                    0,
                    &model.f32_slab,
                    mq_off,
                    &self.messages_buf,
                    0,
                    &self.norm_messages_buf,
                    0,
                    &self.blocks_buf,
                    0,
                    x_in_buf,
                    0,
                    &model.f32_slab,
                    aq_off,
                    &model.weight_slab,
                    lo.input_layernorms,
                    &self.mixed_buf,
                    0,
                    &self.norm_mixed_buf,
                    0,
                    num_bank_states,
                    4,
                    num_blocks,
                    nq,
                    seq_len,
                    hidden,
                    core_stride_elems,
                    eps,
                    norm_vals,
                    2, // write raw mixed AND norm0_mixed
                    lo.is_sliding,
                );
                let ctl = lo.controllers.as_ref().expect("core layer has controllers");
                model.inkling2.encode_ctl_down_bf16(
                    enc,
                    &self.norm_mixed_buf,
                    0,
                    &self.norm_messages_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl3_down,
                    &self.ctl_hidden_buf,
                    0,
                    3,
                    seq_len,
                    lc.gate_rank,
                    hidden,
                    lo.is_sliding,
                    0,
                );
                model.inkling2.encode_ctl_apply_bf16(
                    enc,
                    &self.mixed_buf,
                    0,
                    &self.messages_buf,
                    0,
                    &self.ctl_hidden_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl3_forget,
                    &model.weight_slab,
                    ctl.ctl3_gain,
                    &self.ctl_out_buf,
                    0,
                    3,
                    seq_len,
                    lc.gate_rank,
                    hidden,
                    lo.is_sliding,
                    0,
                );
                model.inkling2.encode_rmsnorm_multi_bf16(
                    enc,
                    &self.ctl_out_buf,
                    0,
                    &model.weight_slab,
                    lo.input_layernorms,
                    &self.attn_in_buf,
                    0,
                    3,
                    seq_len,
                    hidden,
                    eps,
                    lo.is_sliding,
                );
            } else if let Some(aq_off) = lo.attention_input_query {
                let nq = if lo.is_sliding { 1 } else { 3 };
                model.inkling2.encode_attn_res(
                    enc,
                    &self.blocks_buf,
                    0,
                    x_in_buf,
                    0,
                    &model.f32_slab,
                    aq_off,
                    &model.weight_slab,
                    lo.input_layernorms,
                    &self.attn_in_buf,
                    0,
                    &self.norm_mixed_buf,
                    0,
                    num_blocks,
                    nq,
                    seq_len,
                    hidden,
                    block_stride_elems,
                    eps,
                    norm_vals,
                    1, // fused RMSNorm!
                    lo.is_sliding,
                );
            } else {
                // Layer 0 (attention_input == None): direct RMSNorm!
                model.inkling2.encode_rmsnorm_multi_bf16(
                    enc,
                    x_in_buf,
                    0,
                    &model.weight_slab,
                    lo.input_layernorms,
                    &self.attn_in_buf,
                    0,
                    1,
                    seq_len,
                    hidden,
                    eps,
                    true,
                );
            }

            let distinct_qkv = !lo.is_sliding || has_messages;
            let q_in_off = 0usize;
            let k_in_off = if distinct_qkv { stream_stride_bytes } else { 0 };
            let v_in_off = if distinct_qkv {
                2 * stream_stride_bytes
            } else {
                0
            };

            let q_dim = lo.n_heads * lo.head_dim;
            let r_dim = lo.n_heads * d_rel;
            let kv_dim = lo.n_kv * lo.head_dim;
            let dyn_dim = if lo.is_sliding { 0 } else { lo.n_kv * sconv_k };

            // 2b. Attention input projections -> qkv_buf
            let (r_off_e, gate_off_e, sink_off_e, k_off_e, kd_off_e, v_off_e, vd_off_e);
            if seq_len == 1 {
                r_off_e = q_dim;
                gate_off_e = q_dim + r_dim;
                sink_off_e = q_dim + r_dim + q_dim;
                k_off_e = lo.r0;
                kd_off_e = lo.r0 + kv_dim;
                v_off_e = lo.r0 + lo.r1;
                vd_off_e = lo.r0 + lo.r1 + kv_dim;

                match lo.qkv_rgs {
                    MatrixOffsets::Bf16(w_off) => {
                        model.inkling2.encode_gemv_multi3_bf16(
                            enc,
                            &model.weight_slab,
                            w_off,
                            &self.attn_in_buf,
                            q_in_off,
                            &self.attn_in_buf,
                            k_in_off,
                            &self.attn_in_buf,
                            v_in_off,
                            &self.qkv_buf,
                            0,
                            lo.r0,
                            lo.r1,
                            lo.r2,
                            hidden,
                        );
                    }
                    MatrixOffsets::Quant(q) => {
                        model.inkling2.encode_qmv_multi3_affine4(
                            enc,
                            q.spec,
                            &model.weight_slab,
                            q.w,
                            &model.weight_slab,
                            q.scales,
                            &model.weight_slab,
                            q.biases.expect("affine4 requires biases"),
                            &self.attn_in_buf,
                            q_in_off,
                            &self.attn_in_buf,
                            k_in_off,
                            &self.attn_in_buf,
                            v_in_off,
                            &self.qkv_buf,
                            0,
                            lo.r0,
                            lo.r1,
                            lo.r2,
                            hidden,
                        );
                    }
                }
            } else {
                // Prefill (`seq_len > 1`): 16B-aligned contiguous slices inside `qkv_buf` via `split4` GEMMs.
                let q_elems = seq_len * q_dim;
                let r_elems = seq_len * r_dim;
                let gate_elems = seq_len * q_dim;
                let sink_elems = seq_len * lo.n_heads;
                let k_elems = seq_len * kv_dim;
                let kd_elems = seq_len * dyn_dim;

                r_off_e = q_elems.next_multiple_of(4);
                gate_off_e = (r_off_e + r_elems).next_multiple_of(4);
                sink_off_e = (gate_off_e + gate_elems).next_multiple_of(4);
                k_off_e = (sink_off_e + sink_elems).next_multiple_of(4);
                kd_off_e = (k_off_e + k_elems).next_multiple_of(4);
                v_off_e = (kd_off_e + kd_elems).next_multiple_of(4);
                vd_off_e = (v_off_e + k_elems).next_multiple_of(4);

                match lo.qkv_rgs {
                    MatrixOffsets::Bf16(w_off) => {
                        let row_bytes = hidden * 2;
                        model.mlp_head.encode_gemm_bf16_f32_split4(
                            enc,
                            &model.weight_slab,
                            w_off,
                            &self.attn_in_buf,
                            q_in_off,
                            &self.qkv_buf,
                            0,
                            q_dim,
                            &self.qkv_buf,
                            r_off_e * 4,
                            r_dim,
                            &self.qkv_buf,
                            gate_off_e * 4,
                            q_dim,
                            &self.qkv_buf,
                            sink_off_e * 4,
                            lo.n_heads,
                            seq_len,
                            hidden,
                        );
                        let w_k = w_off + lo.r0 * row_bytes;
                        let w_v = w_k + lo.r1 * row_bytes;
                        if lo.is_sliding {
                            model.mlp_head.encode_gemm_bf16_f32(
                                enc,
                                &model.weight_slab,
                                w_k,
                                &self.attn_in_buf,
                                k_in_off,
                                &self.qkv_buf,
                                k_off_e * 4,
                                seq_len,
                                kv_dim,
                                hidden,
                            );
                            model.mlp_head.encode_gemm_bf16_f32(
                                enc,
                                &model.weight_slab,
                                w_v,
                                &self.attn_in_buf,
                                v_in_off,
                                &self.qkv_buf,
                                v_off_e * 4,
                                seq_len,
                                kv_dim,
                                hidden,
                            );
                        } else {
                            model.mlp_head.encode_gemm_bf16_f32_split4(
                                enc,
                                &model.weight_slab,
                                w_k,
                                &self.attn_in_buf,
                                k_in_off,
                                &self.qkv_buf,
                                k_off_e * 4,
                                kv_dim,
                                &self.qkv_buf,
                                kd_off_e * 4,
                                dyn_dim,
                                &self.qkv_buf,
                                0,
                                0,
                                &self.qkv_buf,
                                0,
                                0,
                                seq_len,
                                hidden,
                            );
                            model.mlp_head.encode_gemm_bf16_f32_split4(
                                enc,
                                &model.weight_slab,
                                w_v,
                                &self.attn_in_buf,
                                v_in_off,
                                &self.qkv_buf,
                                v_off_e * 4,
                                kv_dim,
                                &self.qkv_buf,
                                vd_off_e * 4,
                                dyn_dim,
                                &self.qkv_buf,
                                0,
                                0,
                                &self.qkv_buf,
                                0,
                                0,
                                seq_len,
                                hidden,
                            );
                        }
                    }
                    MatrixOffsets::Quant(q) => {
                        let w_row = q.spec.weight_row_bytes(hidden);
                        let s_row = q.spec.scales_row_bytes(hidden);
                        let b_row = q.spec.biases_row_bytes(hidden);
                        let b_base = q.biases.expect("affine4 requires biases");
                        model.quant.encode_qmm_split4(
                            enc,
                            q.spec,
                            &model.weight_slab,
                            q.w,
                            &model.weight_slab,
                            q.scales,
                            Some((&model.weight_slab, b_base)),
                            &self.attn_in_buf,
                            q_in_off,
                            &self.qkv_buf,
                            0,
                            q_dim,
                            &self.qkv_buf,
                            r_off_e * 4,
                            r_dim,
                            &self.qkv_buf,
                            gate_off_e * 4,
                            q_dim,
                            &self.qkv_buf,
                            sink_off_e * 4,
                            lo.n_heads,
                            seq_len,
                            hidden,
                        );
                        let (wk, sk, bk) = (
                            q.w + lo.r0 * w_row,
                            q.scales + lo.r0 * s_row,
                            b_base + lo.r0 * b_row,
                        );
                        let (wv, sv, bv) =
                            (wk + lo.r1 * w_row, sk + lo.r1 * s_row, bk + lo.r1 * b_row);
                        if lo.is_sliding {
                            model.quant.encode_qmm(
                                enc,
                                q.spec,
                                &model.weight_slab,
                                wk,
                                &model.weight_slab,
                                sk,
                                Some((&model.weight_slab, bk)),
                                &self.attn_in_buf,
                                k_in_off,
                                &self.qkv_buf,
                                k_off_e * 4,
                                seq_len,
                                kv_dim,
                                hidden,
                            );
                            model.quant.encode_qmm(
                                enc,
                                q.spec,
                                &model.weight_slab,
                                wv,
                                &model.weight_slab,
                                sv,
                                Some((&model.weight_slab, bv)),
                                &self.attn_in_buf,
                                v_in_off,
                                &self.qkv_buf,
                                v_off_e * 4,
                                seq_len,
                                kv_dim,
                                hidden,
                            );
                        } else {
                            model.quant.encode_qmm_split4(
                                enc,
                                q.spec,
                                &model.weight_slab,
                                wk,
                                &model.weight_slab,
                                sk,
                                Some((&model.weight_slab, bk)),
                                &self.attn_in_buf,
                                k_in_off,
                                &self.qkv_buf,
                                k_off_e * 4,
                                kv_dim,
                                &self.qkv_buf,
                                kd_off_e * 4,
                                dyn_dim,
                                &self.qkv_buf,
                                0,
                                0,
                                &self.qkv_buf,
                                0,
                                0,
                                seq_len,
                                hidden,
                            );
                            model.quant.encode_qmm_split4(
                                enc,
                                q.spec,
                                &model.weight_slab,
                                wv,
                                &model.weight_slab,
                                sv,
                                Some((&model.weight_slab, bv)),
                                &self.attn_in_buf,
                                v_in_off,
                                &self.qkv_buf,
                                v_off_e * 4,
                                kv_dim,
                                &self.qkv_buf,
                                vd_off_e * 4,
                                dyn_dim,
                                &self.qkv_buf,
                                0,
                                0,
                                &self.qkv_buf,
                                0,
                                0,
                                seq_len,
                                hidden,
                            );
                        }
                    }
                }
            }

            // 2c. K/V ShortConv + Head Prep (L2-clip / RMSNorm0 / full log_scaling) + KV append
            if seq_len > 1 {
                // Run k_sconv and v_sconv into kv_conv_tmp_buf, then copy back or pass to prep.
                // Actually: write convolved K/V directly back into qkv_buf? Wait: sconv reads x
                // across t=0..seq_len per channel c (disjoint channels!), so writing in-place to
                // qkv_buf[k_off_e..] is 100% race-free because thread c only reads & writes channel c!
                model.inkling2.encode_sconv_f32(
                    enc,
                    &self.qkv_buf,
                    k_off_e * 4,
                    &model.weight_slab,
                    lo.k_conv_w,
                    &self.qkv_buf,
                    kd_off_e * 4,
                    &self.qkv_buf,
                    0,
                    &self.conv_arena,
                    vm.k_sconv_off,
                    &self.qkv_buf,
                    k_off_e * 4,
                    &self.kv_conv_tmp_buf,
                    0,
                    seq_len,
                    kv_dim,
                    lo.n_kv,
                    !lo.is_sliding,
                    false,
                    0,
                );
                model.inkling2.encode_sconv_f32(
                    enc,
                    &self.qkv_buf,
                    v_off_e * 4,
                    &model.weight_slab,
                    lo.v_conv_w,
                    &self.qkv_buf,
                    vd_off_e * 4,
                    &self.qkv_buf,
                    0,
                    &self.conv_arena,
                    vm.v_sconv_off,
                    &self.qkv_buf,
                    v_off_e * 4,
                    &self.kv_conv_tmp_buf,
                    0,
                    seq_len,
                    kv_dim,
                    lo.n_kv,
                    !lo.is_sliding,
                    false,
                    0,
                );
            }

            let log_alpha = if lo.is_sliding { 0.0 } else { log_alpha_full };
            model.inkling2.encode_attn_prep_kv(
                enc,
                kv_bf16,
                &self.qkv_buf,
                0,
                &model.weight_slab,
                lo.q_scale,
                &model.weight_slab,
                lo.rel_scale,
                &model.weight_slab,
                lo.k_conv_w,
                &model.weight_slab,
                lo.v_conv_w,
                &self.conv_arena,
                vm.k_sconv_off,
                &self.conv_arena,
                vm.v_sconv_off,
                &self.kv_arena,
                vm.k_cache_off,
                &self.kv_arena,
                vm.v_cache_off,
                seq_len,
                start_pos,
                lo.n_heads,
                lo.n_kv,
                lo.head_dim,
                d_rel,
                vm.kv_stride,
                vm.ring_mask,
                !lo.is_sliding,
                seq_len == 1, // fuse k/v sconv directly on c1 decode!
                k_off_e,
                v_off_e,
                r_off_e,
                kd_off_e,
                vd_off_e,
                qk_clip,
                rel_clip,
                eps,
                log_alpha,
                log_n_floor,
            );

            // 2d. Inkling-2 GQA SDPA + banded relative bias + zero-V sink + sigmoid(gate)
            let sliding_window = if lo.is_sliding { sw_size } else { 0 };
            let valid_len = if sliding_window > 0 {
                (start_pos + 1).min(sliding_window)
            } else {
                start_pos + 1
            };
            if seq_len == 1 && Inkling2Pipelines::sdpa_split_count(valid_len) > 1 {
                let splits = Inkling2Pipelines::sdpa_split_count(valid_len);
                model.inkling2.encode_sdpa_split_gated(
                    enc,
                    kv_bf16,
                    &self.qkv_buf,
                    0,
                    &self.qkv_buf,
                    r_off_e * 4,
                    &self.qkv_buf,
                    gate_off_e * 4,
                    &self.qkv_buf,
                    sink_off_e * 4,
                    &model.weight_slab,
                    lo.rel_proj_t,
                    &self.kv_arena,
                    vm.k_cache_off,
                    &self.kv_arena,
                    vm.v_cache_off,
                    &self.sdpa_partial_m,
                    0,
                    &self.sdpa_partial_l,
                    0,
                    &self.sdpa_partial_o,
                    0,
                    &self.attn_out_buf,
                    0,
                    start_pos,
                    lo.n_heads,
                    lo.n_kv,
                    lo.head_dim,
                    d_rel,
                    lo.rel_extent,
                    sliding_window,
                    vm.kv_stride,
                    vm.ring_mask,
                    splits,
                );
            } else {
                model.inkling2.encode_sdpa_gated(
                    enc,
                    kv_bf16,
                    &self.qkv_buf,
                    0,
                    &self.qkv_buf,
                    r_off_e * 4,
                    &self.qkv_buf,
                    gate_off_e * 4,
                    &self.qkv_buf,
                    sink_off_e * 4,
                    &model.weight_slab,
                    lo.rel_proj_t,
                    &self.kv_arena,
                    vm.k_cache_off,
                    &self.kv_arena,
                    vm.v_cache_off,
                    &self.attn_out_buf,
                    0,
                    seq_len,
                    start_pos,
                    lo.n_heads,
                    lo.n_kv,
                    lo.head_dim,
                    d_rel,
                    lo.rel_extent,
                    sliding_window,
                    vm.kv_stride,
                    vm.ring_mask,
                );
            }

            // 2e + 2f. Attention o_proj + attn_sconv + block boundary push -> residual_buf
            // On c1 decode (`seq_len == 1`), fuse o_proj + attn_sconv into ONE dispatch!
            let block_dst_off = num_blocks * stream_stride_bytes;
            let attn_copy_mode = if lo.is_block_boundary { 1u32 } else { 0u32 };
            let fused_o_proj = seq_len == 1
                && match lo.o_proj {
                    MatrixOffsets::Bf16(_) => true,
                    MatrixOffsets::Quant(q) => q.spec.mode == QuantMode::Affine && q.spec.bits == 4,
                };
            if fused_o_proj {
                match lo.o_proj {
                    MatrixOffsets::Bf16(w_off) => {
                        model.inkling2.encode_o_proj_sconv_bf16(
                            enc,
                            &model.weight_slab,
                            w_off,
                            &self.attn_out_buf,
                            0,
                            &model.weight_slab,
                            lo.attn_sconv_w,
                            x_in_buf,
                            0,
                            &self.conv_arena,
                            vm.attn_sconv_off,
                            &self.residual_buf,
                            0,
                            &self.blocks_buf,
                            block_dst_off,
                            hidden,
                            q_dim,
                            !lo.is_block_boundary,
                            attn_copy_mode,
                        );
                    }
                    MatrixOffsets::Quant(q) => {
                        model.inkling2.encode_o_proj_sconv_affine4(
                            enc,
                            q.spec,
                            &model.weight_slab,
                            q.w,
                            &model.weight_slab,
                            q.scales,
                            &model.weight_slab,
                            q.biases.expect("affine4 o_proj requires biases"),
                            &self.attn_out_buf,
                            0,
                            &model.weight_slab,
                            lo.attn_sconv_w,
                            x_in_buf,
                            0,
                            &self.conv_arena,
                            vm.attn_sconv_off,
                            &self.residual_buf,
                            0,
                            &self.blocks_buf,
                            block_dst_off,
                            hidden,
                            q_dim,
                            !lo.is_block_boundary,
                            attn_copy_mode,
                        );
                    }
                }
            } else {
                model.encode_linear(
                    enc,
                    lo.o_proj,
                    &self.attn_out_buf,
                    0,
                    &self.o_out_buf,
                    0,
                    seq_len,
                    hidden,
                    q_dim,
                );
                model.inkling2.encode_sconv_f32(
                    enc,
                    &self.o_out_buf,
                    0,
                    &model.weight_slab,
                    lo.attn_sconv_w,
                    &self.o_out_buf,
                    0,
                    x_in_buf,
                    0,
                    &self.conv_arena,
                    vm.attn_sconv_off,
                    &self.residual_buf,
                    0,
                    &self.blocks_buf,
                    block_dst_off,
                    seq_len,
                    hidden,
                    1,
                    false,
                    !lo.is_block_boundary,
                    attn_copy_mode,
                );
            }
            if lo.is_block_boundary {
                num_blocks += 1;
            }

            // 2g. Pre-MLP: mlp_input AttentionResidual + [mlp controller] + post_attention_layernorm -> mlp_in_buf
            if has_messages {
                let lc = loop_cfg.unwrap();
                let ctl = lo.controllers.as_ref().expect("core layer has controllers");
                model.inkling2.encode_attn_res(
                    enc,
                    &self.blocks_buf,
                    0,
                    &self.residual_buf,
                    0,
                    &model.f32_slab,
                    lo.mlp_input_query,
                    &model.weight_slab,
                    lo.post_attention_layernorm,
                    &self.mixed_buf,
                    0,
                    &self.norm_mixed_buf,
                    0,
                    num_blocks,
                    1,
                    seq_len,
                    hidden,
                    block_stride_elems,
                    eps,
                    norm_vals,
                    2,
                    true,
                );
                model.inkling2.encode_ctl_down_bf16(
                    enc,
                    &self.norm_mixed_buf,
                    0,
                    &self.norm_messages_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl_mlp_down,
                    &self.ctl_hidden_buf,
                    0,
                    1,
                    seq_len,
                    lc.gate_rank,
                    hidden,
                    true,
                    3, // message stream 3 = mlp
                );
                model.inkling2.encode_ctl_apply_bf16(
                    enc,
                    &self.mixed_buf,
                    0,
                    &self.messages_buf,
                    0,
                    &self.ctl_hidden_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl_mlp_forget,
                    &model.weight_slab,
                    ctl.ctl_mlp_gain,
                    &self.ctl_out_buf,
                    0,
                    1,
                    seq_len,
                    lc.gate_rank,
                    hidden,
                    true,
                    3,
                );
                model.inkling2.encode_rmsnorm_multi_bf16(
                    enc,
                    &self.ctl_out_buf,
                    0,
                    &model.weight_slab,
                    lo.post_attention_layernorm,
                    &self.mlp_in_buf,
                    0,
                    1,
                    seq_len,
                    hidden,
                    eps,
                    true,
                );
            } else {
                model.inkling2.encode_attn_res(
                    enc,
                    &self.blocks_buf,
                    0,
                    &self.residual_buf,
                    0,
                    &model.f32_slab,
                    lo.mlp_input_query,
                    &model.weight_slab,
                    lo.post_attention_layernorm,
                    &self.mlp_in_buf,
                    0,
                    &self.norm_mixed_buf,
                    0,
                    num_blocks,
                    1,
                    seq_len,
                    hidden,
                    block_stride_elems,
                    eps,
                    norm_vals,
                    1, // fused post_attention_layernorm!
                    true,
                );
            }

            // 2h. RoutedMoeBlock: router + fused gate_up SoftcappedSwiGLU + fused down_combine
            model.inkling2.encode_moe_route(
                enc,
                &model.weight_slab,
                lo.moe_gate_weight,
                &model.f32_slab,
                lo.e_score_correction_bias,
                &self.mlp_in_buf,
                0,
                &self.moe_scores_buf,
                0,
                &self.moe_topk_idx_buf,
                0,
                &self.moe_topk_w_buf,
                0,
                seq_len,
                n_experts,
                hidden,
                top_k,
                route_scale,
            );
            match lo.moe_gate_up {
                MatrixOffsets::Bf16(w_off) => {
                    model.inkling2.encode_moe_gate_up_bf16(
                        enc,
                        &model.weight_slab,
                        w_off,
                        &self.mlp_in_buf,
                        0,
                        &self.moe_topk_idx_buf,
                        0,
                        &self.moe_act_buf,
                        0,
                        seq_len,
                        top_k,
                        inter,
                        hidden,
                        gate_cap,
                        up_cap,
                    );
                }
                MatrixOffsets::Quant(q) => {
                    model.inkling2.encode_moe_gate_up_quant(
                        enc,
                        q.spec,
                        &model.weight_slab,
                        q.w,
                        &model.weight_slab,
                        q.scales,
                        q.biases.map(|b| (&model.weight_slab, b)),
                        lo.ws2_gate.map(|o| (&model.f32_slab, o)),
                        lo.ws2_up.map(|o| (&model.f32_slab, o)),
                        &self.mlp_in_buf,
                        0,
                        &self.moe_topk_idx_buf,
                        0,
                        &self.moe_act_buf,
                        0,
                        seq_len,
                        top_k,
                        inter,
                        hidden,
                        gate_cap,
                        up_cap,
                    );
                }
            }
            // 2h + 2i. MoE down_combine + mlp_sconv + residual_buf -> x_buf (fused into 1 dispatch on decode!)
            let (copy_mode, copy_buf, copy_off) = if let Some(lc) = loop_cfg {
                let next_restarts_core = visit + 1 < model.layer_indices.len()
                    && model.layer_indices[visit + 1] == lc.core_start;
                if layer_idx + 1 == lc.core_start && visit == layer_idx {
                    (2u32, &self.prelude_x_buf, 0usize)
                } else if layer_idx + 1 == lc.core_end
                    && next_restarts_core
                    && num_blocks > prelude_blocks_len + 1
                {
                    (2u32, &self.blocks_buf, num_blocks * stream_stride_bytes)
                } else {
                    (0u32, &self.prelude_x_buf, 0usize)
                }
            } else {
                (0u32, &self.prelude_x_buf, 0usize)
            };

            if seq_len == 1 {
                match lo.moe_down {
                    MatrixOffsets::Bf16(w_off) => {
                        model.inkling2.encode_moe_down_combine_sconv_bf16(
                            enc,
                            &model.weight_slab,
                            w_off,
                            &self.moe_act_buf,
                            0,
                            &self.moe_topk_idx_buf,
                            0,
                            &self.moe_topk_w_buf,
                            0,
                            &self.x_buf,
                            0,
                            &model.weight_slab,
                            lo.mlp_sconv_w,
                            &self.residual_buf,
                            0,
                            &self.conv_arena,
                            vm.mlp_sconv_off,
                            copy_buf,
                            copy_off,
                            top_k,
                            hidden,
                            inter,
                            copy_mode,
                        );
                    }
                    MatrixOffsets::Quant(q) => {
                        model.inkling2.encode_moe_down_combine_sconv_quant(
                            enc,
                            q.spec,
                            &model.weight_slab,
                            q.w,
                            &model.weight_slab,
                            q.scales,
                            q.biases.map(|b| (&model.weight_slab, b)),
                            lo.ws2_down.map(|o| (&model.f32_slab, o)),
                            &self.moe_act_buf,
                            0,
                            &self.moe_topk_idx_buf,
                            0,
                            &self.moe_topk_w_buf,
                            0,
                            &self.x_buf,
                            0,
                            &model.weight_slab,
                            lo.mlp_sconv_w,
                            &self.residual_buf,
                            0,
                            &self.conv_arena,
                            vm.mlp_sconv_off,
                            copy_buf,
                            copy_off,
                            top_k,
                            hidden,
                            inter,
                            copy_mode,
                        );
                    }
                }
            } else {
                match lo.moe_down {
                    MatrixOffsets::Bf16(w_off) => {
                        model.inkling2.encode_moe_down_combine_bf16(
                            enc,
                            &model.weight_slab,
                            w_off,
                            &self.moe_act_buf,
                            0,
                            &self.moe_topk_idx_buf,
                            0,
                            &self.moe_topk_w_buf,
                            0,
                            &self.mlp_out_buf,
                            0,
                            seq_len,
                            top_k,
                            hidden,
                            inter,
                        );
                    }
                    MatrixOffsets::Quant(q) => {
                        model.inkling2.encode_moe_down_combine_quant(
                            enc,
                            q.spec,
                            &model.weight_slab,
                            q.w,
                            &model.weight_slab,
                            q.scales,
                            q.biases.map(|b| (&model.weight_slab, b)),
                            lo.ws2_down.map(|o| (&model.f32_slab, o)),
                            &self.moe_act_buf,
                            0,
                            &self.moe_topk_idx_buf,
                            0,
                            &self.moe_topk_w_buf,
                            0,
                            &self.mlp_out_buf,
                            0,
                            seq_len,
                            top_k,
                            hidden,
                            inter,
                        );
                    }
                }
                model.inkling2.encode_sconv_f32(
                    enc,
                    &self.mlp_out_buf,
                    0,
                    &model.weight_slab,
                    lo.mlp_sconv_w,
                    &self.mlp_out_buf,
                    0,
                    &self.residual_buf,
                    0,
                    &self.conv_arena,
                    vm.mlp_sconv_off,
                    &self.x_buf,
                    0,
                    copy_buf,
                    copy_off,
                    seq_len,
                    hidden,
                    1,
                    false,
                    true,
                    copy_mode,
                );
            }
        }

        // 3. final_input AttentionResidual + final RMSNorm -> norm_x
        model.inkling2.encode_attn_res(
            enc,
            &self.blocks_buf,
            0,
            &self.x_buf,
            0,
            &model.f32_slab,
            model.final_input_query_f32,
            &model.weight_slab,
            model.final_norm_bf16,
            &self.norm_x,
            0,
            &self.norm_mixed_buf,
            0,
            num_blocks,
            1,
            seq_len,
            hidden,
            block_stride_elems,
            eps,
            norm_vals,
            1, // fused final norm!
            true,
        );
    }

    /// Prefill `tokens` (automatically chunked by `prefill_chunk` to respect sliding ring cap)
    /// and return the greedy `LmHeadResult` for the last prompt token.
    pub fn prefill_greedy(
        &mut self,
        model: &Inkling2MetalModel,
        tokens: &[u32],
    ) -> Result<(LmHeadResult, GpuTiming), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Config("prefill requires >= 1 token".into()));
        }
        if self.position + tokens.len() > self.max_seq {
            return Err(ModelError::Config(format!(
                "prefill {} + {} exceeds max_seq {}",
                self.position,
                tokens.len(),
                self.max_seq
            )));
        }

        let mut total_gpu_ms = 0.0f64;
        let mut total_wall_ms = 0.0f64;
        let hidden = model.config.hidden_size;
        let mut offset = 0usize;

        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
            let is_last = offset + chunk_len == tokens.len();
            self.ensure_scratch_cap(model, chunk_len)?;
            self.prompt_tokens_buf.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&tokens[offset..offset + chunk_len]);

            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(
                model,
                &enc,
                &self.prompt_tokens_buf,
                0,
                chunk_len,
                self.position,
            );
            if is_last {
                model.encode_lm_head_greedy(
                    &enc,
                    &self.norm_x,
                    (chunk_len - 1) * hidden * 4,
                    &self.lm_head_scratch,
                    &self.lm_head_results,
                    0,
                );
            }
            enc.end();
            let timing = batch.commit_and_wait()?;
            total_gpu_ms += timing.gpu_ms;
            total_wall_ms += timing.wall_ms;
            self.position += chunk_len;
            offset += chunk_len;
        }

        let res = self.lm_head_results.as_slice::<LmHeadResult>()[0];
        Ok((
            res,
            GpuTiming {
                gpu_ms: total_gpu_ms,
                wall_ms: total_wall_ms,
            },
        ))
    }

    /// Prefill `tokens` and sample the next token according to `params`.
    pub fn prefill_sampled(
        &mut self,
        model: &Inkling2MetalModel,
        tokens: &[u32],
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        let no_rep =
            (params.repetition_penalty - 1.0).abs() <= 1e-7 || recent_unique_tokens.is_empty();
        if params.temperature <= 0.0 && no_rep {
            let (res, timing) = self.prefill_greedy(model, tokens)?;
            return Ok((res.argmax_idx, timing));
        }
        if tokens.is_empty() {
            return Err(ModelError::Config("prefill requires >= 1 token".into()));
        }
        if self.position + tokens.len() > self.max_seq {
            return Err(ModelError::Config("prefill exceeds max_seq".into()));
        }

        let vocab = model.config.effective_vocab_size();
        let hidden = model.config.hidden_size;
        let use_flash_gumbel = params.temperature > 0.0
            && params.min_p <= 0.0
            && (params.top_p <= 0.0 || params.top_p >= 1.0)
            && no_rep;

        if !use_flash_gumbel {
            self.ensure_logits_buf(&model.ctx, 1, vocab)?;
        }
        let num_recent = recent_unique_tokens
            .len()
            .min(self.recent_tokens_buf.len_bytes() / 4);
        if !no_rep {
            self.recent_tokens_buf.as_mut_slice::<u32>()[..num_recent]
                .copy_from_slice(&recent_unique_tokens[..num_recent]);
        }

        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut offset = 0usize;
        let gpu_sample = params.top_p <= 0.0 || params.top_p >= 1.0;

        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
            let is_last = offset + chunk_len == tokens.len();
            self.ensure_scratch_cap(model, chunk_len)?;
            self.prompt_tokens_buf.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&tokens[offset..offset + chunk_len]);

            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(
                model,
                &enc,
                &self.prompt_tokens_buf,
                0,
                chunk_len,
                self.position,
            );
            if is_last {
                let last_x_off = (chunk_len - 1) * hidden * 4;
                if use_flash_gumbel {
                    model.encode_lm_head_flash_gumbel(
                        &enc,
                        &self.norm_x,
                        last_x_off,
                        &self.flash_gumbel_scratch,
                        &self.token_ring,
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
                        last_x_off,
                        logits_buf,
                        0,
                        1,
                    );
                    if !no_rep {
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
            let timing = batch.commit_and_wait()?;
            total_gpu_ms += timing.gpu_ms;
            total_wall_ms += timing.wall_ms;
            self.position += chunk_len;
            offset += chunk_len;
        }

        let next_tok = if use_flash_gumbel {
            self.token_ring.as_slice::<u32>()[0]
        } else if gpu_sample {
            self.sampler_scratch.read_token()
        } else {
            let logits = &self.logits_buf.as_ref().unwrap().as_slice::<f32>()[..vocab];
            merlin_ops::sample_token(logits, &[], params)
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

    /// Forward `tokens` and return full softcapped logits `[tokens.len(), effective_vocab_size]`
    /// (used for KL-divergence verification against MLX oracles).
    pub fn forward_logits(
        &mut self,
        model: &Inkling2MetalModel,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, GpuTiming), ModelError> {
        if tokens.is_empty() {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }
        if self.position + tokens.len() > self.max_seq {
            return Err(ModelError::Config("forward_logits exceeds max_seq".into()));
        }

        let vocab = model.config.effective_vocab_size();
        let mut all_logits = Vec::with_capacity(tokens.len() * vocab);
        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut offset = 0usize;

        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
            self.ensure_scratch_cap(model, chunk_len)?;
            self.ensure_logits_buf(&model.ctx, chunk_len, vocab)?;
            self.prompt_tokens_buf.as_mut_slice::<u32>()[..chunk_len]
                .copy_from_slice(&tokens[offset..offset + chunk_len]);

            let logits_buf = self.logits_buf.as_ref().expect("allocated");
            let batch = model.ctx.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_backbone(
                model,
                &enc,
                &self.prompt_tokens_buf,
                0,
                chunk_len,
                self.position,
            );
            model.encode_lm_head_full_logits(&enc, &self.norm_x, 0, logits_buf, 0, chunk_len);
            enc.end();
            let timing = batch.commit_and_wait()?;
            total_gpu_ms += timing.gpu_ms;
            total_wall_ms += timing.wall_ms;
            self.position += chunk_len;
            all_logits.extend_from_slice(&logits_buf.as_slice::<f32>()[..chunk_len * vocab]);
            offset += chunk_len;
        }

        Ok((
            all_logits,
            GpuTiming {
                gpu_ms: total_gpu_ms,
                wall_ms: total_wall_ms,
            },
        ))
    }

    /// Single-token greedy decode step in ONE `MTLCommandBuffer` (zero logit buffer).
    pub fn decode_greedy_step(
        &mut self,
        model: &Inkling2MetalModel,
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
            &self.lm_head_results,
            0,
        );
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += 1;
        Ok((self.lm_head_results.as_slice::<LmHeadResult>()[0], timing))
    }

    /// GPU-indirect multi-token chained greedy decode (`steps = 1..=32`) in ONE `MTLCommandBuffer`.
    pub fn decode_greedy_chained(
        &mut self,
        model: &Inkling2MetalModel,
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
                &self.lm_head_results,
                s * res_stride,
            );
        }
        enc.end();
        let timing = batch.commit_and_wait()?;
        self.position += steps;

        let tokens = self.lm_head_results.as_slice::<LmHeadResult>()[..steps]
            .iter()
            .map(|r| r.argmax_idx)
            .collect();
        Ok((tokens, timing))
    }

    /// GPU-indirect multi-token zero-logit-buffer softcapped `FlashSampling` (`T > 0, min_p = 0`).
    pub fn decode_flash_gumbel_chained(
        &mut self,
        model: &Inkling2MetalModel,
        first_token_id: u32,
        steps: usize,
        temperature: f32,
        seed: u64,
        base_step: u64,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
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
                "chained decode steps ({steps}) exceeds MAX_CHAIN_STEPS ({MAX_CHAIN_STEPS})"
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

        Ok((
            self.token_ring.as_slice::<u32>()[1..=steps].to_vec(),
            timing,
        ))
    }

    /// Single-token sampled decode step (greedy, FlashSampling, `min_p`, `top_p`, repetition penalty).
    pub fn decode_sampled_step(
        &mut self,
        model: &Inkling2MetalModel,
        token_id: u32,
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        let no_rep =
            (params.repetition_penalty - 1.0).abs() <= 1e-7 || recent_unique_tokens.is_empty();
        if params.temperature <= 0.0 && no_rep {
            let (res, timing) = self.decode_greedy_step(model, token_id)?;
            return Ok((res.argmax_idx, timing));
        }
        if params.temperature > 0.0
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

        let vocab = model.config.effective_vocab_size();
        self.ensure_logits_buf(&model.ctx, 1, vocab)?;
        self.token_ring.as_mut_slice::<u32>()[0] = token_id;
        let num_recent = recent_unique_tokens
            .len()
            .min(self.recent_tokens_buf.len_bytes() / 4);
        if !no_rep {
            self.recent_tokens_buf.as_mut_slice::<u32>()[..num_recent]
                .copy_from_slice(&recent_unique_tokens[..num_recent]);
        }

        let logits_buf = self.logits_buf.as_ref().expect("allocated");
        let gpu_sample = params.top_p <= 0.0 || params.top_p >= 1.0;

        let batch = model.ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_backbone(model, &enc, &self.token_ring, 0, 1, self.position);
        model.encode_lm_head_full_logits(&enc, &self.norm_x, 0, logits_buf, 0, 1);
        if !no_rep {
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

    /// GPU-indirect multi-token chained stochastic decode (`T = 0`, `T > 0 & min_p = 0`
    /// FlashSampling, and `T > 0 & min_p > 0` 4-stage Philox `min_p`).
    pub fn decode_stochastic_chained(
        &mut self,
        model: &Inkling2MetalModel,
        first_token_id: u32,
        steps: usize,
        base_params: &SamplingParams,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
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
        if base_params.min_p <= 0.0 {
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

        let vocab = model.config.effective_vocab_size();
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

        Ok((
            self.token_ring.as_slice::<u32>()[1..=steps].to_vec(),
            timing,
        ))
    }
}

#[cfg(test)]
mod profile_tests {
    use super::*;

    #[test]
    #[ignore = "Profiles real Inkling-2-Mini-4bit per-stage GPU time on M4 Max"]
    fn profile_inkling2_real_stages() {
        let dir = merlin_weights::resolve_model_dir(Path::new(
            "existentialbirds/Inkling-2-Mini-mlx-vlm-4bit",
        ))
        .expect("Inkling-2-Mini-4bit cached locally");
        let ctx = Arc::new(MetalContext::new().expect("Metal device required"));
        let model =
            Inkling2MetalModel::load_dir(ctx.clone(), &dir, WeightStorageMode::SharedSingleSlab)
                .unwrap();
        let mut session = Inkling2MetalSession::new(&model, 4096, KvPrecision::Bf16).unwrap();

        // Warmup prefill (32 tokens) + 16 greedy decode tokens so clocks & KV are real.
        let prompt: Vec<u32> = (100u32..132u32).collect();
        let (first_tok, _) = session.prefill_greedy(&model, &prompt).unwrap();
        let (toks, _) = session
            .decode_greedy_chained(&model, first_tok.argmax_idx, 8)
            .unwrap();
        let last_tok = *toks.last().unwrap();

        // Measure real full end-to-end decode (median of 5 chain-8 runs)
        let mut full_times = Vec::new();
        let mut tok = last_tok;
        for _ in 0..5 {
            let (ts, t) = session.decode_greedy_chained(&model, tok, 8).unwrap();
            tok = *ts.last().unwrap();
            full_times.push(t.gpu_ms / 8.0);
        }
        full_times.sort_by(|a, b| a.total_cmp(b));
        let full_ms = full_times[full_times.len() / 2];

        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps_f32();
        let d_rel = cfg.d_rel();
        let n_experts = cfg.n_routed_experts();
        let top_k = cfg.num_experts_per_tok();
        let route_scale = cfg.route_scale_f32();
        let gate_cap = cfg.mlp_gate_softcap_f32();
        let up_cap = cfg.mlp_up_softcap_f32();
        let qk_clip = cfg.qk_l2_clip_threshold_f32();
        let rel_clip = cfg.rel_l2_clip_threshold_f32();
        let (log_alpha_full, log_n_floor) = match cfg.log_scaling_n_floor {
            Some(n_floor) if n_floor > 0 => (cfg.log_scaling_alpha_f32(), n_floor as f32),
            _ => (0.0f32, 1.0f32),
        };
        let sw_size = cfg.sliding_window_size();
        let lc = cfg.loop_config.unwrap();
        let pos = session.position;

        // Distinct realistic routed experts per visit
        let mut topk_host = vec![0u32; 48 * top_k];
        for v in 0..48 {
            for k in 0..top_k {
                topk_host[v * top_k + k] = ((v * 13 + k * 17 + 3) % n_experts) as u32;
            }
        }
        let topk_idx_all = ctx.buffer_from_slice(&topk_host).unwrap();
        let topk_w_all = ctx.buffer_from_slice(&vec![1.0f32; 48 * top_k]).unwrap();

        let time_stage = |name: &str,
                          count: usize,
                          bytes: u64,
                          f: &dyn Fn(&ComputeEncoder)|
         -> f64 {
            for _ in 0..2 {
                let b = ctx.begin_batch().unwrap();
                let e = b.compute_encoder().unwrap();
                f(&e);
                e.end();
                b.commit_and_wait().unwrap();
            }
            let mut ts = Vec::with_capacity(9);
            for _ in 0..9 {
                let b = ctx.begin_batch().unwrap();
                let e = b.compute_encoder().unwrap();
                f(&e);
                e.end();
                ts.push(b.commit_and_wait().unwrap().gpu_ms);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            let med = ts[ts.len() / 2];
            let bw = if bytes > 0 {
                (bytes as f64 / 1e9) / (med / 1e3)
            } else {
                0.0
            };
            println!(
                "  {name:<30} x{count:<3}  total={med:6.3} ms  each={:6.1} us  bw={bw:5.1} GB/s  ({:.1} MB)",
                med * 1000.0 / count.max(1) as f64,
                bytes as f64 / 1e6,
            );
            med
        };

        println!(
            "\n=== REAL Inkling-2-Mini-4bit (16.628 GB SharedSingleSlab) Stage Profile (pos={pos}) ==="
        );
        let mut sum_ms = 0.0;

        // Collect visits by quant format
        let mut nv_visits = Vec::new();
        let mut mx_visits = Vec::new();
        for (v, &li) in model.layer_indices.iter().enumerate() {
            if let MatrixOffsets::Quant(q) = model.layers[li].moe_gate_up {
                if q.spec.mode == QuantMode::Nvfp4 {
                    nv_visits.push((v, li));
                } else {
                    mx_visits.push((v, li));
                }
            }
        }

        let nv_gu_bytes: u64 = nv_visits
            .iter()
            .map(|&(_, li)| {
                let MatrixOffsets::Quant(q) = model.layers[li].moe_gate_up else {
                    unreachable!()
                };
                (top_k
                    * 2
                    * inter
                    * (q.spec.weight_row_bytes(hidden) + q.spec.scales_row_bytes(hidden)))
                    as u64
            })
            .sum();
        sum_ms += time_stage("moe_gate_up_nvfp4", nv_visits.len(), nv_gu_bytes, &|enc| {
            for &(v, li) in &nv_visits {
                let lo = &model.layers[li];
                let MatrixOffsets::Quant(q) = lo.moe_gate_up else {
                    unreachable!()
                };
                model.inkling2.encode_moe_gate_up_quant(
                    enc,
                    q.spec,
                    &model.weight_slab,
                    q.w,
                    &model.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&model.weight_slab, b)),
                    lo.ws2_gate.map(|o| (&model.f32_slab, o)),
                    lo.ws2_up.map(|o| (&model.f32_slab, o)),
                    &session.mlp_in_buf,
                    0,
                    &topk_idx_all,
                    v * top_k * 4,
                    &session.moe_act_buf,
                    0,
                    1,
                    top_k,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                );
            }
        });

        let nv_dn_bytes: u64 = nv_visits
            .iter()
            .map(|&(_, li)| {
                let MatrixOffsets::Quant(q) = model.layers[li].moe_down else {
                    unreachable!()
                };
                (top_k * hidden * (q.spec.weight_row_bytes(inter) + q.spec.scales_row_bytes(inter)))
                    as u64
            })
            .sum();
        sum_ms += time_stage(
            "moe_down_sconv_nvfp4",
            nv_visits.len(),
            nv_dn_bytes,
            &|enc| {
                for &(v, li) in &nv_visits {
                    let lo = &model.layers[li];
                    let vm = &session.visit_meta[v];
                    let MatrixOffsets::Quant(q) = lo.moe_down else {
                        unreachable!()
                    };
                    model.inkling2.encode_moe_down_combine_sconv_quant(
                        enc,
                        q.spec,
                        &model.weight_slab,
                        q.w,
                        &model.weight_slab,
                        q.scales,
                        q.biases.map(|b| (&model.weight_slab, b)),
                        lo.ws2_down.map(|o| (&model.f32_slab, o)),
                        &session.moe_act_buf,
                        0,
                        &topk_idx_all,
                        v * top_k * 4,
                        &topk_w_all,
                        v * top_k * 4,
                        &session.x_buf,
                        0,
                        &model.weight_slab,
                        lo.mlp_sconv_w,
                        &session.residual_buf,
                        0,
                        &session.conv_arena,
                        vm.mlp_sconv_off,
                        &session.prelude_x_buf,
                        0,
                        top_k,
                        hidden,
                        inter,
                        0,
                    );
                }
            },
        );

        let mx_gu_bytes: u64 = mx_visits
            .iter()
            .map(|&(_, li)| {
                let MatrixOffsets::Quant(q) = model.layers[li].moe_gate_up else {
                    unreachable!()
                };
                (top_k
                    * 2
                    * inter
                    * (q.spec.weight_row_bytes(hidden) + q.spec.scales_row_bytes(hidden)))
                    as u64
            })
            .sum();
        sum_ms += time_stage("moe_gate_up_mxfp8", mx_visits.len(), mx_gu_bytes, &|enc| {
            for &(v, li) in &mx_visits {
                let lo = &model.layers[li];
                let MatrixOffsets::Quant(q) = lo.moe_gate_up else {
                    unreachable!()
                };
                model.inkling2.encode_moe_gate_up_quant(
                    enc,
                    q.spec,
                    &model.weight_slab,
                    q.w,
                    &model.weight_slab,
                    q.scales,
                    q.biases.map(|b| (&model.weight_slab, b)),
                    lo.ws2_gate.map(|o| (&model.f32_slab, o)),
                    lo.ws2_up.map(|o| (&model.f32_slab, o)),
                    &session.mlp_in_buf,
                    0,
                    &topk_idx_all,
                    v * top_k * 4,
                    &session.moe_act_buf,
                    0,
                    1,
                    top_k,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                );
            }
        });

        let mx_dn_bytes: u64 = mx_visits
            .iter()
            .map(|&(_, li)| {
                let MatrixOffsets::Quant(q) = model.layers[li].moe_down else {
                    unreachable!()
                };
                (top_k * hidden * (q.spec.weight_row_bytes(inter) + q.spec.scales_row_bytes(inter)))
                    as u64
            })
            .sum();
        sum_ms += time_stage(
            "moe_down_sconv_mxfp8",
            mx_visits.len(),
            mx_dn_bytes,
            &|enc| {
                for &(v, li) in &mx_visits {
                    let lo = &model.layers[li];
                    let vm = &session.visit_meta[v];
                    let MatrixOffsets::Quant(q) = lo.moe_down else {
                        unreachable!()
                    };
                    model.inkling2.encode_moe_down_combine_sconv_quant(
                        enc,
                        q.spec,
                        &model.weight_slab,
                        q.w,
                        &model.weight_slab,
                        q.scales,
                        q.biases.map(|b| (&model.weight_slab, b)),
                        lo.ws2_down.map(|o| (&model.f32_slab, o)),
                        &session.moe_act_buf,
                        0,
                        &topk_idx_all,
                        v * top_k * 4,
                        &topk_w_all,
                        v * top_k * 4,
                        &session.x_buf,
                        0,
                        &model.weight_slab,
                        lo.mlp_sconv_w,
                        &session.residual_buf,
                        0,
                        &session.conv_arena,
                        vm.mlp_sconv_off,
                        &session.prelude_x_buf,
                        0,
                        top_k,
                        hidden,
                        inter,
                        0,
                    );
                }
            },
        );

        let qkv_bytes: u64 = model
            .layer_indices
            .iter()
            .map(|&li| {
                let lo = &model.layers[li];
                let MatrixOffsets::Quant(q) = lo.qkv_rgs else {
                    return 0;
                };
                let rows = lo.r0 + lo.r1 + lo.r2;
                (rows
                    * (q.spec.weight_row_bytes(hidden)
                        + q.spec.scales_row_bytes(hidden)
                        + q.spec.biases_row_bytes(hidden))) as u64
            })
            .sum();
        sum_ms += time_stage("qmv_multi3_affine4", 48, qkv_bytes, &|enc| {
            for &li in &model.layer_indices {
                let lo = &model.layers[li];
                let MatrixOffsets::Quant(q) = lo.qkv_rgs else {
                    continue;
                };
                model.inkling2.encode_qmv_multi3_affine4(
                    enc,
                    q.spec,
                    &model.weight_slab,
                    q.w,
                    &model.weight_slab,
                    q.scales,
                    &model.weight_slab,
                    q.biases.unwrap(),
                    &session.attn_in_buf,
                    0,
                    &session.attn_in_buf,
                    hidden * 4,
                    &session.attn_in_buf,
                    2 * hidden * 4,
                    &session.qkv_buf,
                    0,
                    lo.r0,
                    lo.r1,
                    lo.r2,
                    hidden,
                );
            }
        });

        let o_bytes: u64 = model
            .layer_indices
            .iter()
            .map(|&li| {
                let lo = &model.layers[li];
                let MatrixOffsets::Quant(q) = lo.o_proj else {
                    return 0;
                };
                let q_dim = lo.n_heads * lo.head_dim;
                (hidden
                    * (q.spec.weight_row_bytes(q_dim)
                        + q.spec.scales_row_bytes(q_dim)
                        + q.spec.biases_row_bytes(q_dim))) as u64
            })
            .sum();
        sum_ms += time_stage("o_proj_sconv_affine4", 48, o_bytes, &|enc| {
            for (v, &li) in model.layer_indices.iter().enumerate() {
                let lo = &model.layers[li];
                let vm = &session.visit_meta[v];
                let MatrixOffsets::Quant(q) = lo.o_proj else {
                    continue;
                };
                let q_dim = lo.n_heads * lo.head_dim;
                model.inkling2.encode_o_proj_sconv_affine4(
                    enc,
                    q.spec,
                    &model.weight_slab,
                    q.w,
                    &model.weight_slab,
                    q.scales,
                    &model.weight_slab,
                    q.biases.unwrap(),
                    &session.attn_out_buf,
                    0,
                    &model.weight_slab,
                    lo.attn_sconv_w,
                    &session.x_buf,
                    0,
                    &session.conv_arena,
                    vm.attn_sconv_off,
                    &session.residual_buf,
                    0,
                    &session.blocks_buf,
                    0,
                    hidden,
                    q_dim,
                    !lo.is_block_boundary,
                    u32::from(lo.is_block_boundary),
                );
            }
        });

        let eff_vocab = cfg.effective_vocab_size();
        let lm_bytes = match model.lm_head_offsets {
            MatrixOffsets::Quant(q) => {
                (eff_vocab
                    * (q.spec.weight_row_bytes(hidden)
                        + q.spec.scales_row_bytes(hidden)
                        + q.spec.biases_row_bytes(hidden))) as u64
            }
            MatrixOffsets::Bf16(_) => (eff_vocab * hidden * 2) as u64,
        };
        sum_ms += time_stage("lm_head_quant_softcap", 1, lm_bytes, &|enc| {
            let MatrixOffsets::Quant(q) = model.lm_head_offsets else {
                unreachable!()
            };
            model.quant.encode_lm_head_quant_softcap(
                enc,
                q.spec,
                &model.weight_slab,
                q.w,
                &model.weight_slab,
                q.scales,
                q.biases.map(|b| (&model.weight_slab, b)),
                &session.norm_x,
                0,
                &session.lm_head_scratch,
                0,
                &session.lm_head_results,
                0,
                eff_vocab,
                hidden,
                cfg.final_logit_softcapping_f32(),
            );
        });

        let core_p12: Vec<usize> = model
            .layer_indices
            .iter()
            .enumerate()
            .filter_map(|(v, &li)| {
                if v >= lc.core_end && li >= lc.core_start && li < lc.core_end {
                    Some(li)
                } else {
                    None
                }
            })
            .collect();
        let ctl3_down_bytes = (core_p12.len() * 3 * lc.gate_rank * 2 * hidden * 2) as u64;
        let ctl3_fg_bytes = (core_p12.len() * 2 * 3 * hidden * lc.gate_rank * 2) as u64;
        sum_ms += time_stage("ctl3_down_bf16", core_p12.len(), ctl3_down_bytes, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                let ctl = lo.controllers.as_ref().unwrap();
                model.inkling2.encode_ctl_down_bf16(
                    enc,
                    &session.norm_mixed_buf,
                    0,
                    &session.norm_messages_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl3_down,
                    &session.ctl_hidden_buf,
                    0,
                    3,
                    1,
                    lc.gate_rank,
                    hidden,
                    lo.is_sliding,
                    0,
                );
            }
        });
        sum_ms += time_stage("ctl3_apply_bf16", core_p12.len(), ctl3_fg_bytes, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                let ctl = lo.controllers.as_ref().unwrap();
                model.inkling2.encode_ctl_apply_bf16(
                    enc,
                    &session.mixed_buf,
                    0,
                    &session.messages_buf,
                    0,
                    &session.ctl_hidden_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl3_forget,
                    &model.weight_slab,
                    ctl.ctl3_gain,
                    &session.ctl_out_buf,
                    0,
                    3,
                    1,
                    lc.gate_rank,
                    hidden,
                    lo.is_sliding,
                    0,
                );
            }
        });
        sum_ms += time_stage("ctl3_rmsnorm3", core_p12.len(), 0, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                model.inkling2.encode_rmsnorm_multi_bf16(
                    enc,
                    &session.ctl_out_buf,
                    0,
                    &model.weight_slab,
                    lo.input_layernorms,
                    &session.attn_in_buf,
                    0,
                    3,
                    1,
                    hidden,
                    eps,
                    lo.is_sliding,
                );
            }
        });

        let ctl1_down_bytes = (core_p12.len() * lc.gate_rank * 2 * hidden * 2) as u64;
        let ctl1_fg_bytes = (core_p12.len() * 2 * hidden * lc.gate_rank * 2) as u64;
        sum_ms += time_stage("ctl1_down_bf16", core_p12.len(), ctl1_down_bytes, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                let ctl = lo.controllers.as_ref().unwrap();
                model.inkling2.encode_ctl_down_bf16(
                    enc,
                    &session.norm_mixed_buf,
                    0,
                    &session.norm_messages_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl_mlp_down,
                    &session.ctl_hidden_buf,
                    0,
                    1,
                    1,
                    lc.gate_rank,
                    hidden,
                    true,
                    3,
                );
            }
        });
        sum_ms += time_stage("ctl1_apply_bf16", core_p12.len(), ctl1_fg_bytes, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                let ctl = lo.controllers.as_ref().unwrap();
                model.inkling2.encode_ctl_apply_bf16(
                    enc,
                    &session.mixed_buf,
                    0,
                    &session.messages_buf,
                    0,
                    &session.ctl_hidden_buf,
                    0,
                    &model.weight_slab,
                    ctl.ctl_mlp_forget,
                    &model.weight_slab,
                    ctl.ctl_mlp_gain,
                    &session.ctl_out_buf,
                    0,
                    1,
                    1,
                    lc.gate_rank,
                    hidden,
                    true,
                    3,
                );
            }
        });
        sum_ms += time_stage("ctl1_rmsnorm1", core_p12.len(), 0, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                model.inkling2.encode_rmsnorm_multi_bf16(
                    enc,
                    &session.ctl_out_buf,
                    0,
                    &model.weight_slab,
                    lo.post_attention_layernorm,
                    &session.mlp_in_buf,
                    0,
                    1,
                    1,
                    hidden,
                    eps,
                    true,
                );
            }
        });

        let router_bytes = (48 * n_experts * hidden * 2) as u64;
        sum_ms += time_stage("moe_router (gemv+topk)", 48, router_bytes, &|enc| {
            for &li in &model.layer_indices {
                let lo = &model.layers[li];
                model.inkling2.encode_moe_route(
                    enc,
                    &model.weight_slab,
                    lo.moe_gate_weight,
                    &model.f32_slab,
                    lo.e_score_correction_bias,
                    &session.mlp_in_buf,
                    0,
                    &session.moe_scores_buf,
                    0,
                    &session.moe_topk_idx_buf,
                    0,
                    &session.moe_topk_w_buf,
                    0,
                    1,
                    n_experts,
                    hidden,
                    top_k,
                    route_scale,
                );
            }
        });

        sum_ms += time_stage("bank_mix_attn_res", 24, 0, &|enc| {
            for &li in &core_p12 {
                let lo = &model.layers[li];
                let mq_off =
                    model.message_queries_f32.unwrap() + (li - lc.core_start) * 4 * hidden * 4;
                let nq = if lo.is_sliding { 1 } else { 3 };
                model.inkling2.encode_bank_mix_attn_res(
                    enc,
                    &session.bank_buf,
                    0,
                    &model.f32_slab,
                    mq_off,
                    &session.messages_buf,
                    0,
                    &session.norm_messages_buf,
                    0,
                    &session.blocks_buf,
                    0,
                    &session.x_buf,
                    0,
                    &model.f32_slab,
                    lo.attention_input_query.unwrap(),
                    &model.weight_slab,
                    lo.input_layernorms,
                    &session.mixed_buf,
                    0,
                    &session.norm_mixed_buf,
                    0,
                    2,
                    4,
                    2,
                    nq,
                    1,
                    hidden,
                    hidden,
                    eps,
                    true,
                    2,
                    lo.is_sliding,
                );
            }
        });

        sum_ms += time_stage("attn_res (72 standalone)", 72, 0, &|enc| {
            // 48 pre-MLP AttentionResiduals across all 48 visits
            for &li in &model.layer_indices {
                let lo = &model.layers[li];
                model.inkling2.encode_attn_res(
                    enc,
                    &session.blocks_buf,
                    0,
                    &session.residual_buf,
                    0,
                    &model.f32_slab,
                    lo.mlp_input_query,
                    &model.weight_slab,
                    lo.post_attention_layernorm,
                    &session.mlp_in_buf,
                    0,
                    &session.norm_mixed_buf,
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
            }
            // 23 pre-attention standalone AttentionResiduals (prelude 1..5, core pass-0 6..17, coda 18..23)
            for (v, &li) in model.layer_indices.iter().enumerate() {
                let lo = &model.layers[li];
                let in_core_p12 = v >= lc.core_end && li >= lc.core_start && li < lc.core_end;
                if !in_core_p12 && let Some(aq) = lo.attention_input_query {
                    model.inkling2.encode_attn_res(
                        enc,
                        &session.blocks_buf,
                        0,
                        &session.x_buf,
                        0,
                        &model.f32_slab,
                        aq,
                        &model.weight_slab,
                        lo.input_layernorms,
                        &session.attn_in_buf,
                        0,
                        &session.norm_mixed_buf,
                        0,
                        2,
                        if lo.is_sliding { 1 } else { 3 },
                        1,
                        hidden,
                        hidden,
                        eps,
                        true,
                        1,
                        lo.is_sliding,
                    );
                }
            }
            // 1 final AttentionResidual + final RMSNorm
            model.inkling2.encode_attn_res(
                enc,
                &session.blocks_buf,
                0,
                &session.x_buf,
                0,
                &model.f32_slab,
                model.final_input_query_f32,
                &model.weight_slab,
                model.final_norm_bf16,
                &session.norm_x,
                0,
                &session.norm_mixed_buf,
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

        sum_ms += time_stage("embed+norm+l0ln+2xbank", 5, 0, &|enc| {
            let MatrixOffsets::Quant(q) = model.embed_offsets else {
                unreachable!()
            };
            model.quant.encode_embed_gather_quant(
                enc,
                q.spec,
                &model.weight_slab,
                q.w,
                &model.weight_slab,
                q.scales,
                q.biases.map(|b| (&model.weight_slab, b)),
                &session.token_ring,
                0,
                &session.o_out_buf,
                0,
                cfg.vocab_size,
                hidden,
                1,
            );
            model.inkling2.encode_rmsnorm_multi_bf16(
                enc,
                &session.o_out_buf,
                0,
                &model.weight_slab,
                model.embed_norm_bf16,
                &session.x_buf,
                0,
                1,
                1,
                hidden,
                eps,
                true,
            );
            model.inkling2.encode_rmsnorm_multi_bf16(
                enc,
                &session.x_buf,
                0,
                &model.weight_slab,
                model.layers[0].input_layernorms,
                &session.attn_in_buf,
                0,
                1,
                1,
                hidden,
                eps,
                true,
            );
            for _ in 0..2 {
                model.inkling2.encode_bank_build(
                    enc,
                    &session.blocks_buf,
                    0,
                    &session.bank_buf,
                    0,
                    2,
                    1,
                    hidden,
                    hidden,
                    eps,
                );
            }
        });

        sum_ms += time_stage("attn_prep_kv_bf16", 48, 0, &|enc| {
            for (v, &li) in model.layer_indices.iter().enumerate() {
                let lo = &model.layers[li];
                let vm = &session.visit_meta[v];
                let q_dim = lo.n_heads * lo.head_dim;
                let kv_dim = lo.n_kv * lo.head_dim;
                let log_alpha = if lo.is_sliding { 0.0 } else { log_alpha_full };
                model.inkling2.encode_attn_prep_kv(
                    enc,
                    true,
                    &session.qkv_buf,
                    0,
                    &model.weight_slab,
                    lo.q_scale,
                    &model.weight_slab,
                    lo.rel_scale,
                    &model.weight_slab,
                    lo.k_conv_w,
                    &model.weight_slab,
                    lo.v_conv_w,
                    &session.conv_arena,
                    vm.k_sconv_off,
                    &session.conv_arena,
                    vm.v_sconv_off,
                    &session.kv_arena,
                    vm.k_cache_off,
                    &session.kv_arena,
                    vm.v_cache_off,
                    1,
                    pos,
                    lo.n_heads,
                    lo.n_kv,
                    lo.head_dim,
                    d_rel,
                    vm.kv_stride,
                    vm.ring_mask,
                    !lo.is_sliding,
                    true,
                    lo.r0,
                    lo.r0 + lo.r1,
                    q_dim,
                    lo.r0 + kv_dim,
                    lo.r0 + lo.r1 + kv_dim,
                    qk_clip,
                    rel_clip,
                    eps,
                    log_alpha,
                    log_n_floor,
                );
            }
        });

        sum_ms += time_stage("sdpa_gated_bf16", 48, 0, &|enc| {
            for (v, &li) in model.layer_indices.iter().enumerate() {
                let lo = &model.layers[li];
                let vm = &session.visit_meta[v];
                let q_dim = lo.n_heads * lo.head_dim;
                let r_dim = lo.n_heads * d_rel;
                let sliding_window = if lo.is_sliding { sw_size } else { 0 };
                model.inkling2.encode_sdpa_gated(
                    enc,
                    true,
                    &session.qkv_buf,
                    0,
                    &session.qkv_buf,
                    q_dim * 4,
                    &session.qkv_buf,
                    (q_dim + r_dim) * 4,
                    &session.qkv_buf,
                    (q_dim + r_dim + q_dim) * 4,
                    &model.weight_slab,
                    lo.rel_proj_t,
                    &session.kv_arena,
                    vm.k_cache_off,
                    &session.kv_arena,
                    vm.v_cache_off,
                    &session.attn_out_buf,
                    0,
                    1,
                    pos,
                    lo.n_heads,
                    lo.n_kv,
                    lo.head_dim,
                    d_rel,
                    lo.rel_extent,
                    sliding_window,
                    vm.kv_stride,
                    vm.ring_mask,
                );
            }
        });

        println!(
            "  --------------------------------------------------------------------------------\n  SUM(isolated stages) = {sum_ms:.3} ms ({:.1} tok/s)  vs  REAL full decode = {full_ms:.3} ms ({:.1} tok/s)  gap = {:+.3} ms",
            1000.0 / sum_ms,
            1000.0 / full_ms,
            full_ms - sum_ms,
        );
    }
}
