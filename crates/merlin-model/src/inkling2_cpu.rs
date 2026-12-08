//! Pure-CPU `f64`-accumulated `Inkling-2` / `Inkling-2-Mini` reference runtime (`0% GPU`).
//!
//! Implements `RoutedMoeBlock` (bias-assisted sigmoid top-k routing, stacked dense/quantized
//! experts with optional per-expert NVFP4 `weight_scale_2`, `SoftcappedSwiGLU`) and `LoopCore`
//! (3-pass looped middle layers, per-pass `MessageController`s, `AttentionResidual` block mixing,
//! bank mixing, static & dynamic `ShortConvolution`, banded relative attention with query-dependent
//! sinks, and final logit softcapping over `unpadded_vocab_size`).

use half::bf16;
use merlin_ops::{
    Inkling2Cache, Inkling2VisitCache, KernelBackend, QuantSpec, attention_residual, bank_mix,
    dynamic_short_conv1d, embed_gather_quantized_into, final_logit_softcap_inplace, inkling2_sdpa,
    l2_clip_heads, linear_quantized_f64_into, message_controller, moe_route_sigmoid_topk,
    rmsnorm_no_weight, short_conv1d, softcapped_swiglu,
};
use merlin_weights::{ModelWeights, TextBackboneConfig};

use crate::cpu::{CpuLinearWeight, ModelError};

fn load_cpu_linear(
    weights: &ModelWeights,
    base_key: &str,
    rows: usize,
    cols: usize,
) -> Result<CpuLinearWeight, ModelError> {
    match weights.projection_quant_spec(base_key)? {
        None => {
            let key = format!("{base_key}.weight");
            let data = weights.tensor_as_bf16_vec(&key)?;
            let expected = rows * cols;
            if data.len() != expected {
                return Err(ModelError::Config(format!(
                    "tensor {key} has {} elements, expected {expected} ([{rows}, {cols}])",
                    data.len()
                )));
            }
            Ok(CpuLinearWeight::Dense(data))
        }
        Some(spec) => {
            spec.validate_for_cols(cols).map_err(|e| {
                ModelError::Config(format!(
                    "invalid quantization for {base_key} [{rows}, {cols}]: {e}"
                ))
            })?;
            let w_key = format!("{base_key}.weight");
            let s_key = format!("{base_key}.scales");
            let weight = weights.tensor_raw_bytes(&w_key)?.to_vec();
            let scales = weights.tensor_raw_bytes(&s_key)?.to_vec();
            let exp_w = rows * spec.weight_row_bytes(cols);
            let exp_s = rows * spec.scales_row_bytes(cols);
            if weight.len() != exp_w {
                return Err(ModelError::Config(format!(
                    "tensor {w_key} has {} bytes, expected {exp_w} for {spec} [{rows}, {cols}]",
                    weight.len()
                )));
            }
            if scales.len() != exp_s {
                return Err(ModelError::Config(format!(
                    "tensor {s_key} has {} bytes, expected {exp_s} for {spec} [{rows}, {cols}]",
                    scales.len()
                )));
            }
            let biases = if spec.has_biases() {
                let b_key = format!("{base_key}.biases");
                let b = weights.tensor_raw_bytes(&b_key)?.to_vec();
                let exp_b = rows * spec.biases_row_bytes(cols);
                if b.len() != exp_b {
                    return Err(ModelError::Config(format!(
                        "tensor {b_key} has {} bytes, expected {exp_b} for {spec} [{rows}, {cols}]",
                        b.len()
                    )));
                }
                Some(b)
            } else {
                None
            };
            Ok(CpuLinearWeight::Quantized {
                spec,
                rows,
                cols,
                weight,
                scales,
                biases,
            })
        }
    }
}

fn cpu_embed<B: KernelBackend>(
    backend: &B,
    table: &CpuLinearWeight,
    vocab_size: usize,
    hidden_size: usize,
    token_ids: &[u32],
    out: &mut [f32],
) -> Result<(), ModelError> {
    match table {
        CpuLinearWeight::Dense(w) => backend
            .embed_gather(w, vocab_size, hidden_size, token_ids, out)
            .map_err(|e| ModelError::Ops(e.to_string())),
        CpuLinearWeight::Quantized {
            spec,
            rows,
            cols,
            weight,
            scales,
            biases,
        } => {
            if *rows != vocab_size || *cols != hidden_size {
                return Err(ModelError::Config(format!(
                    "embed_tokens shape [{rows}, {cols}] != [{vocab_size}, {hidden_size}]"
                )));
            }
            embed_gather_quantized_into(
                token_ids,
                vocab_size,
                hidden_size,
                *spec,
                weight,
                scales,
                biases.as_deref(),
                out,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))
        }
    }
}

fn cpu_linear_rows<B: KernelBackend>(
    backend: &B,
    x: &[f32],
    w: &CpuLinearWeight,
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) -> Result<(), ModelError> {
    match w {
        CpuLinearWeight::Dense(weights) => {
            let need = out_dim * in_dim;
            backend
                .linear_bf16(x, &weights[..need], seq_len, out_dim, in_dim, out)
                .map_err(|e| ModelError::Ops(e.to_string()))
        }
        CpuLinearWeight::Quantized {
            spec,
            rows,
            cols,
            weight,
            scales,
            biases,
        } => {
            if out_dim > *rows || *cols != in_dim {
                return Err(ModelError::Config(format!(
                    "quantized weight shape [{rows}, {cols}] incompatible with [{out_dim}, {in_dim}]"
                )));
            }
            let w_end = out_dim * spec.weight_row_bytes(in_dim);
            let s_end = out_dim * spec.scales_row_bytes(in_dim);
            let b_slice = biases
                .as_deref()
                .map(|b| &b[..out_dim * spec.biases_row_bytes(in_dim)]);
            linear_quantized_f64_into(
                x,
                out_dim,
                in_dim,
                seq_len,
                *spec,
                &weight[..w_end],
                &scales[..s_end],
                b_slice,
                out,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))
        }
    }
}

/// Stacked 3D routed-expert projection `[num_experts, out_dim, in_dim]`.
pub enum CpuExpertProjWeight {
    Dense {
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        weight: Vec<bf16>,
    },
    Quantized {
        spec: QuantSpec,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        weight: Vec<u8>,
        scales: Vec<u8>,
        biases: Option<Vec<u8>>,
        /// Optional per-expert (or scalar) multiplicative outer scale (`weight_scale_2` for NVFP4).
        weight_scale_2: Option<Vec<f32>>,
    },
}

impl CpuExpertProjWeight {
    fn load(
        weights: &ModelWeights,
        base_key: &str,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, ModelError> {
        match weights.projection_quant_spec(base_key)? {
            None => {
                let key = format!("{base_key}.weight");
                let data = weights.tensor_as_bf16_vec(&key)?;
                let expected = num_experts * out_dim * in_dim;
                if data.len() != expected {
                    return Err(ModelError::Config(format!(
                        "expert tensor {key} has {} elems, expected {expected}",
                        data.len()
                    )));
                }
                Ok(Self::Dense {
                    num_experts,
                    out_dim,
                    in_dim,
                    weight: data,
                })
            }
            Some(spec) => {
                spec.validate_for_cols(in_dim).map_err(|e| {
                    ModelError::Config(format!(
                        "invalid expert quant for {base_key} [{num_experts}, {out_dim}, {in_dim}]: {e}"
                    ))
                })?;
                let w_key = format!("{base_key}.weight");
                let s_key = format!("{base_key}.scales");
                let weight = weights.tensor_raw_bytes(&w_key)?.to_vec();
                let scales = weights.tensor_raw_bytes(&s_key)?.to_vec();
                let exp_w = num_experts * out_dim * spec.weight_row_bytes(in_dim);
                let exp_s = num_experts * out_dim * spec.scales_row_bytes(in_dim);
                if weight.len() != exp_w {
                    return Err(ModelError::Config(format!(
                        "expert {w_key} has {} bytes, expected {exp_w}",
                        weight.len()
                    )));
                }
                if scales.len() != exp_s {
                    return Err(ModelError::Config(format!(
                        "expert {s_key} has {} bytes, expected {exp_s}",
                        scales.len()
                    )));
                }
                let biases = if spec.has_biases() {
                    let b_key = format!("{base_key}.biases");
                    let b = weights.tensor_raw_bytes(&b_key)?.to_vec();
                    let exp_b = num_experts * out_dim * spec.biases_row_bytes(in_dim);
                    if b.len() != exp_b {
                        return Err(ModelError::Config(format!(
                            "expert {b_key} has {} bytes, expected {exp_b}",
                            b.len()
                        )));
                    }
                    Some(b)
                } else {
                    None
                };
                let ws2_key = format!("{base_key}.weight_scale_2");
                let weight_scale_2 = if weights.contains(&ws2_key) {
                    let v = weights.tensor_f32_vec(&ws2_key)?;
                    if v.len() != 1 && v.len() != num_experts {
                        return Err(ModelError::Config(format!(
                            "{ws2_key} has len {}, expected 1 or {num_experts}",
                            v.len()
                        )));
                    }
                    Some(v)
                } else {
                    None
                };
                Ok(Self::Quantized {
                    spec,
                    num_experts,
                    out_dim,
                    in_dim,
                    weight,
                    scales,
                    biases,
                    weight_scale_2,
                })
            }
        }
    }

    fn eval_single_expert<B: KernelBackend>(
        &self,
        backend: &B,
        expert_idx: usize,
        x_row: &[f32],
        out_row: &mut [f32],
    ) -> Result<(), ModelError> {
        match self {
            Self::Dense {
                num_experts,
                out_dim,
                in_dim,
                weight,
            } => {
                if expert_idx >= *num_experts {
                    return Err(ModelError::Config(format!(
                        "expert index {expert_idx} >= {num_experts}"
                    )));
                }
                let stride = out_dim * in_dim;
                let w_e = &weight[expert_idx * stride..(expert_idx + 1) * stride];
                backend
                    .linear_bf16(x_row, w_e, 1, *out_dim, *in_dim, out_row)
                    .map_err(|e| ModelError::Ops(e.to_string()))
            }
            Self::Quantized {
                spec,
                num_experts,
                out_dim,
                in_dim,
                weight,
                scales,
                biases,
                weight_scale_2,
            } => {
                if expert_idx >= *num_experts {
                    return Err(ModelError::Config(format!(
                        "expert index {expert_idx} >= {num_experts}"
                    )));
                }
                let w_stride = out_dim * spec.weight_row_bytes(*in_dim);
                let s_stride = out_dim * spec.scales_row_bytes(*in_dim);
                let b_stride = out_dim * spec.biases_row_bytes(*in_dim);
                let w_e = &weight[expert_idx * w_stride..(expert_idx + 1) * w_stride];
                let s_e = &scales[expert_idx * s_stride..(expert_idx + 1) * s_stride];
                let b_e = biases
                    .as_deref()
                    .map(|b| &b[expert_idx * b_stride..(expert_idx + 1) * b_stride]);
                linear_quantized_f64_into(
                    x_row, *out_dim, *in_dim, 1, *spec, w_e, s_e, b_e, out_row,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                if let Some(ws2) = weight_scale_2 {
                    let factor = if ws2.len() == 1 {
                        ws2[0] as f64
                    } else {
                        ws2[expert_idx] as f64
                    };
                    for v in out_row.iter_mut() {
                        *v = ((*v as f64) * factor) as f32;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Composable routed MoE block (`SparseMoE`) with bias-assisted sigmoid top-K routing
/// and `SoftcappedSwiGLU`.
pub struct RoutedMoeBlock {
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub gate_weight: Vec<bf16>,
    pub e_score_correction_bias: Vec<f32>,
    pub gate_proj: CpuExpertProjWeight,
    pub up_proj: CpuExpertProjWeight,
    pub down_proj: CpuExpertProjWeight,
}

impl RoutedMoeBlock {
    pub fn forward<B: KernelBackend>(
        &self,
        backend: &B,
        x: &[f32],
        seq_len: usize,
        out: &mut [f32],
    ) -> Result<(), ModelError> {
        let mut indices = vec![0u32; seq_len * self.top_k];
        let mut weights = vec![0.0f32; seq_len * self.top_k];
        moe_route_sigmoid_topk(
            x,
            &self.gate_weight,
            &self.e_score_correction_bias,
            seq_len,
            self.hidden_size,
            self.num_experts,
            self.top_k,
            self.route_scale,
            &mut indices,
            &mut weights,
        )
        .map_err(|e| ModelError::Ops(e.to_string()))?;

        let mut gate_buf = vec![0.0f32; self.intermediate_size];
        let mut up_buf = vec![0.0f32; self.intermediate_size];
        let mut act_buf = vec![0.0f32; self.intermediate_size];
        let mut down_buf = vec![0.0f32; self.hidden_size];
        let mut accum = vec![0.0f64; self.hidden_size];

        for t in 0..seq_len {
            let xt = &x[t * self.hidden_size..(t + 1) * self.hidden_size];
            accum.fill(0.0);
            for k in 0..self.top_k {
                let e = indices[t * self.top_k + k] as usize;
                let wk = weights[t * self.top_k + k] as f64;
                self.gate_proj
                    .eval_single_expert(backend, e, xt, &mut gate_buf)?;
                self.up_proj
                    .eval_single_expert(backend, e, xt, &mut up_buf)?;
                softcapped_swiglu(&up_buf, &gate_buf, self.gate_cap, self.up_cap, &mut act_buf)
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                self.down_proj
                    .eval_single_expert(backend, e, &act_buf, &mut down_buf)?;
                for (acc, &dv) in accum.iter_mut().zip(down_buf.iter()) {
                    *acc += (dv as f64) * wk;
                }
            }
            let ot = &mut out[t * self.hidden_size..(t + 1) * self.hidden_size];
            for (dst, &acc) in ot.iter_mut().zip(accum.iter()) {
                *dst = acc as f32;
            }
        }
        Ok(())
    }
}

pub struct MessageControllerWeights {
    pub down_weight: Vec<bf16>,
    pub forget_weight: Vec<bf16>,
    pub gain_weight: Vec<bf16>,
}

pub struct LayerControllers {
    pub attn: MessageControllerWeights,
    pub k: MessageControllerWeights,
    pub v: MessageControllerWeights,
    pub mlp: MessageControllerWeights,
}

#[allow(clippy::large_enum_variant)]
pub enum KvShortConvWeights {
    Static {
        k_weight: Vec<f32>,
        v_weight: Vec<f32>,
    },
    Dynamic {
        k_static_weight: Vec<f32>,
        k_weight_proj: CpuLinearWeight,
        v_static_weight: Vec<f32>,
        v_weight_proj: CpuLinearWeight,
    },
}

pub enum InputLayerNorms {
    Sliding(Vec<f32>),
    Full {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

pub struct Inkling2AttnWeights {
    pub is_sliding: bool,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rel_extent: usize,
    pub q_proj: CpuLinearWeight,
    pub k_proj: CpuLinearWeight,
    pub v_proj: CpuLinearWeight,
    pub r_proj: CpuLinearWeight,
    pub o_proj: CpuLinearWeight,
    pub gate_proj: CpuLinearWeight,
    pub sink_proj: CpuLinearWeight,
    pub q_scale: Vec<f32>,
    pub rel_scale: Vec<f32>,
    pub rel_proj: Vec<f32>,
    pub kv_sconv: KvShortConvWeights,
}

pub struct Inkling2LayerWeights {
    pub layer_idx: usize,
    pub is_block_boundary: bool,
    pub is_sliding: bool,
    pub attention_input_query: Option<Vec<f32>>,
    pub mlp_input_query: Vec<f32>,
    pub input_norms: InputLayerNorms,
    pub post_attention_layernorm: Vec<f32>,
    pub attn_sconv_weight: Vec<f32>,
    pub mlp_sconv_weight: Vec<f32>,
    pub self_attn: Inkling2AttnWeights,
    pub mlp: RoutedMoeBlock,
    pub controllers: Option<LayerControllers>,
}

/// Optional visit-by-visit trace captured during an Inkling-2 CPU forward pass.
#[derive(Debug, Default, Clone)]
pub struct Inkling2ForwardTrace {
    pub embed_out: Vec<f32>,
    /// Hidden state entering each layer visit (`0..layer_indices.len()`), matching
    /// `mlx-vlm` `capture_layer_ids = 0..len(layer_indices)`.
    pub visit_inputs: Vec<Vec<f32>>,
    /// Hidden state exiting each layer visit (`0..layer_indices.len()`).
    pub visit_outputs: Vec<Vec<f32>>,
    pub final_norm_out: Vec<f32>,
}

/// Pure-CPU `Inkling-2` / `Inkling-2-Mini` looped-MoE model (`LoopCore` + `RoutedMoeBlock`).
pub struct Inkling2CpuModel {
    pub config: TextBackboneConfig,
    pub embed_tokens: CpuLinearWeight,
    pub embed_norm: Vec<f32>,
    pub layers: Vec<Inkling2LayerWeights>,
    pub layer_indices: Vec<usize>,
    /// Cross-pass message queries `[core_end - core_start, 4, hidden_size]` (`0=attn, 1=k, 2=v, 3=mlp`).
    pub message_queries: Option<Vec<f32>>,
    pub final_input_query: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub lm_head: CpuLinearWeight,
}

impl Inkling2CpuModel {
    pub fn from_weights(weights: &ModelWeights) -> Result<Self, ModelError> {
        let cfg = weights.config.clone();
        if !cfg.is_inkling2() {
            return Err(ModelError::Config(format!(
                "Inkling2CpuModel expects inkling2 model_type, got '{}'",
                cfg.model_type
            )));
        }
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let d_rel = cfg.d_rel();
        let sconv_k = cfg.sconv_kernel_size();
        let n_experts = cfg.n_routed_experts();
        let top_k = cfg.num_experts_per_tok();
        let route_scale = cfg.route_scale_f32();
        let gate_cap = cfg.mlp_gate_softcap_f32();
        let up_cap = cfg.mlp_up_softcap_f32();
        let loop_cfg = cfg.loop_config;

        let embed_tokens = load_cpu_linear(weights, "embed_tokens", cfg.vocab_size, hidden)?;
        let embed_norm = weights.tensor_f32_vec("embed_norm.weight")?;
        let final_input_query = weights.tensor_f32_vec("final_input.query")?;
        let final_norm = weights.tensor_f32_vec("norm.weight")?;
        let lm_head = load_cpu_linear(weights, "lm_head", cfg.vocab_size, hidden)?;
        let message_queries = if let Some(lc) = loop_cfg {
            let mq = weights.tensor_f32_vec("message_queries")?;
            let expected = (lc.core_end - lc.core_start) * 4 * hidden;
            if mq.len() != expected {
                return Err(ModelError::Config(format!(
                    "message_queries len {} != expected {expected}",
                    mq.len()
                )));
            }
            Some(mq)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_sliding = cfg.layer_is_sliding(i);
            let is_block_boundary = cfg.is_block_boundary(i);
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
            let q_dim = n_heads * head_dim;
            let kv_dim = n_kv * head_dim;
            let sliding_window = if is_sliding {
                cfg.sliding_window_size()
            } else {
                0
            };
            let rel_extent = if sliding_window > 0 {
                sliding_window
            } else {
                cfg.rel_extent()
            };

            let attention_input_query = if i > 0 {
                let q = weights.tensor_f32_vec(&format!("{p}.attention_input.query"))?;
                let expected = if is_sliding { hidden } else { 3 * hidden };
                if q.len() != expected {
                    return Err(ModelError::Config(format!(
                        "{p}.attention_input.query len {} != {expected}",
                        q.len()
                    )));
                }
                Some(q)
            } else {
                None
            };
            let mlp_input_query = weights.tensor_f32_vec(&format!("{p}.mlp_input.query"))?;

            let input_norms = if is_sliding {
                InputLayerNorms::Sliding(
                    weights.tensor_f32_vec(&format!("{p}.input_layernorm.weight"))?,
                )
            } else {
                InputLayerNorms::Full {
                    q: weights.tensor_f32_vec(&format!("{p}.q_input_layernorm.weight"))?,
                    k: weights.tensor_f32_vec(&format!("{p}.k_input_layernorm.weight"))?,
                    v: weights.tensor_f32_vec(&format!("{p}.v_input_layernorm.weight"))?,
                }
            };
            let post_attention_layernorm =
                weights.tensor_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?;
            let attn_sconv_weight =
                weights.tensor_f32_vec(&format!("{p}.attn_sconv.conv.weight"))?;
            let mlp_sconv_weight = weights.tensor_f32_vec(&format!("{p}.mlp_sconv.conv.weight"))?;

            let kv_sconv = if is_sliding {
                KvShortConvWeights::Static {
                    k_weight: weights
                        .tensor_f32_vec(&format!("{p}.self_attn.k_sconv.conv.weight"))?,
                    v_weight: weights
                        .tensor_f32_vec(&format!("{p}.self_attn.v_sconv.conv.weight"))?,
                }
            } else {
                KvShortConvWeights::Dynamic {
                    k_static_weight: weights
                        .tensor_f32_vec(&format!("{p}.self_attn.k_sconv.static_weight"))?,
                    k_weight_proj: load_cpu_linear(
                        weights,
                        &format!("{p}.self_attn.k_sconv.weight_proj"),
                        n_kv * sconv_k,
                        hidden,
                    )?,
                    v_static_weight: weights
                        .tensor_f32_vec(&format!("{p}.self_attn.v_sconv.static_weight"))?,
                    v_weight_proj: load_cpu_linear(
                        weights,
                        &format!("{p}.self_attn.v_sconv.weight_proj"),
                        n_kv * sconv_k,
                        hidden,
                    )?,
                }
            };

            let self_attn = Inkling2AttnWeights {
                is_sliding,
                n_heads,
                n_kv,
                head_dim,
                sliding_window,
                rel_extent,
                q_proj: load_cpu_linear(weights, &format!("{p}.self_attn.q_proj"), q_dim, hidden)?,
                k_proj: load_cpu_linear(weights, &format!("{p}.self_attn.k_proj"), kv_dim, hidden)?,
                v_proj: load_cpu_linear(weights, &format!("{p}.self_attn.v_proj"), kv_dim, hidden)?,
                r_proj: load_cpu_linear(
                    weights,
                    &format!("{p}.self_attn.r_proj"),
                    n_heads * d_rel,
                    hidden,
                )?,
                o_proj: load_cpu_linear(weights, &format!("{p}.self_attn.o_proj"), hidden, q_dim)?,
                gate_proj: load_cpu_linear(
                    weights,
                    &format!("{p}.self_attn.gate_proj"),
                    q_dim,
                    hidden,
                )?,
                sink_proj: load_cpu_linear(
                    weights,
                    &format!("{p}.self_attn.sink_proj"),
                    n_heads,
                    hidden,
                )?,
                q_scale: weights.tensor_f32_vec(&format!("{p}.self_attn.q_scale"))?,
                rel_scale: weights.tensor_f32_vec(&format!("{p}.self_attn.rel_scale"))?,
                rel_proj: weights.tensor_f32_vec(&format!("{p}.self_attn.rel_proj"))?,
                kv_sconv,
            };

            let mlp = RoutedMoeBlock {
                num_experts: n_experts,
                top_k,
                route_scale,
                gate_cap,
                up_cap,
                hidden_size: hidden,
                intermediate_size: inter,
                gate_weight: weights.tensor_as_bf16_vec(&format!("{p}.mlp.gate_weight"))?,
                e_score_correction_bias: weights
                    .tensor_f32_vec(&format!("{p}.mlp.e_score_correction_bias"))?,
                gate_proj: CpuExpertProjWeight::load(
                    weights,
                    &format!("{p}.mlp.switch_mlp.gate_proj"),
                    n_experts,
                    inter,
                    hidden,
                )?,
                up_proj: CpuExpertProjWeight::load(
                    weights,
                    &format!("{p}.mlp.switch_mlp.up_proj"),
                    n_experts,
                    inter,
                    hidden,
                )?,
                down_proj: CpuExpertProjWeight::load(
                    weights,
                    &format!("{p}.mlp.switch_mlp.down_proj"),
                    n_experts,
                    hidden,
                    inter,
                )?,
            };

            let controllers = if let Some(lc) = loop_cfg
                && i >= lc.core_start
                && i < lc.core_end
            {
                let load_ctrl = |name: &str| -> Result<MessageControllerWeights, ModelError> {
                    Ok(MessageControllerWeights {
                        down_weight: weights
                            .tensor_as_bf16_vec(&format!("{p}.controllers.{name}.down_weight"))?,
                        forget_weight: weights
                            .tensor_as_bf16_vec(&format!("{p}.controllers.{name}.forget_weight"))?,
                        gain_weight: weights
                            .tensor_as_bf16_vec(&format!("{p}.controllers.{name}.gain_weight"))?,
                    })
                };
                Some(LayerControllers {
                    attn: load_ctrl("attn")?,
                    k: load_ctrl("k")?,
                    v: load_ctrl("v")?,
                    mlp: load_ctrl("mlp")?,
                })
            } else {
                None
            };

            layers.push(Inkling2LayerWeights {
                layer_idx: i,
                is_block_boundary,
                is_sliding,
                attention_input_query,
                mlp_input_query,
                input_norms,
                post_attention_layernorm,
                attn_sconv_weight,
                mlp_sconv_weight,
                self_attn,
                mlp,
                controllers,
            });
        }

        let layer_indices = cfg.layer_indices();
        Ok(Self {
            config: cfg,
            embed_tokens,
            embed_norm,
            layers,
            layer_indices,
            message_queries,
            final_input_query,
            final_norm,
            lm_head,
        })
    }

    pub fn make_cache(&self, max_seq: usize) -> Inkling2Cache {
        let sconv_k = self.config.sconv_kernel_size();
        let hidden = self.config.hidden_size;
        let visits = self
            .layer_indices
            .iter()
            .map(|&idx| {
                let l = &self.layers[idx];
                Inkling2VisitCache::new(
                    l.self_attn.n_kv,
                    max_seq,
                    l.self_attn.head_dim,
                    hidden,
                    sconv_k,
                )
            })
            .collect();
        Inkling2Cache::new(visits)
    }

    /// Execute a full `LoopCore` + `RoutedMoeBlock` forward pass over `token_ids`, returning
    /// `[seq_len, effective_vocab_size]` softcapped FP32 logits.
    pub fn forward<B: KernelBackend>(
        &self,
        backend: &B,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
        mut trace: Option<&mut Inkling2ForwardTrace>,
    ) -> Result<Vec<f32>, ModelError> {
        let cfg = &self.config;
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(ModelError::Config("empty token_ids".into()));
        }
        if cache.visits.len() != self.layer_indices.len() {
            return Err(ModelError::Config(format!(
                "Inkling2Cache visit count {} != expected {}",
                cache.visits.len(),
                self.layer_indices.len()
            )));
        }

        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps_f32();
        let sconv_k = cfg.sconv_kernel_size();
        let d_rel = cfg.d_rel();
        let norm_values = cfg.attn_res_normalize_values();
        let use_v_norm = cfg.use_value_norm_no_gamma();
        let qk_clip = cfg.qk_l2_clip_threshold_f32();
        let rel_clip = cfg.rel_l2_clip_threshold_f32();
        let log_floor = cfg.log_scaling_n_floor;
        let log_alpha = cfg.log_scaling_alpha_f32();
        let loop_cfg = cfg.loop_config;
        let map_err = |e: B::Error| ModelError::Ops(e.to_string());

        // 1. Token embeddings + embed_norm.
        let mut emb_raw = vec![0.0f32; seq_len * hidden];
        cpu_embed(
            backend,
            &self.embed_tokens,
            cfg.vocab_size,
            hidden,
            token_ids,
            &mut emb_raw,
        )?;
        let mut x = vec![0.0f32; seq_len * hidden];
        backend
            .rmsnorm(
                &emb_raw,
                &self.embed_norm,
                seq_len,
                hidden,
                eps,
                false,
                &mut x,
            )
            .map_err(map_err)?;

        if let Some(ref mut tr) = trace {
            tr.embed_out = x.clone();
            tr.visit_inputs.clear();
            tr.visit_outputs.clear();
        }

        // 2. Looped backbone execution across all `layer_indices.len()` visits.
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude: Option<Vec<f32>> = None;
        let mut prelude_blocks: Vec<Vec<f32>> = Vec::new();
        // Normalized cross-pass message bank: `[seq_len, num_bank, hidden]`.
        let mut bank: Option<(Vec<f32>, usize)> = None;

        for (visit, &layer_idx) in self.layer_indices.iter().enumerate() {
            if let Some(lc) = loop_cfg
                && layer_idx == lc.core_start
            {
                if visit == layer_idx {
                    prelude = Some(x.clone());
                    prelude_blocks = blocks.clone();
                } else {
                    // Build cross-pass bank from completed core blocks (skipping prelude partial
                    // appended at `core_start`) plus the final core partial `x`.
                    let core_start_blk = prelude_blocks.len() + 1;
                    let core_completed = &blocks[core_start_blk..];
                    let num_bank = core_completed.len() + 1;
                    let mut bank_buf = vec![0.0f32; seq_len * num_bank * hidden];
                    let mut normed_state = vec![0.0f32; seq_len * hidden];
                    for (s, st) in core_completed.iter().chain(std::iter::once(&x)).enumerate() {
                        rmsnorm_no_weight(st, seq_len, hidden, 1e-6, &mut normed_state)
                            .map_err(|e| ModelError::Ops(e.to_string()))?;
                        for t in 0..seq_len {
                            bank_buf[(t * num_bank + s) * hidden..(t * num_bank + s + 1) * hidden]
                                .copy_from_slice(&normed_state[t * hidden..(t + 1) * hidden]);
                        }
                    }
                    bank = Some((bank_buf, num_bank));
                    x = prelude
                        .as_ref()
                        .expect("prelude captured before loop restart")
                        .clone();
                    blocks = prelude_blocks.clone();
                }
            }

            if let Some(ref mut tr) = trace {
                tr.visit_inputs.push(x.clone());
            }

            // Compute cross-pass messages `[seq_len, 4, hidden]` if in core pass >= 1.
            let messages: Option<Vec<f32>> = if let (Some(lc), Some((bank_buf, num_bank))) =
                (loop_cfg, bank.as_ref())
                && layer_idx >= lc.core_start
                && layer_idx < lc.core_end
            {
                let mq = self
                    .message_queries
                    .as_ref()
                    .expect("message_queries required for looped core");
                let core_off = (layer_idx - lc.core_start) * 4 * hidden;
                let q_slice = &mq[core_off..core_off + 4 * hidden];
                let mut msgs = vec![0.0f32; seq_len * 4 * hidden];
                bank_mix(bank_buf, q_slice, seq_len, *num_bank, 4, hidden, &mut msgs)
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                Some(msgs)
            } else {
                None
            };

            let layer = &self.layers[layer_idx];
            let visit_cache = &mut cache.visits[visit];

            // 2a. AttentionResidual for attention input.
            let (q_pre, k_pre, v_pre) = if let Some(ref q_ar) = layer.attention_input_query {
                let nq = if layer.is_sliding { 1 } else { 3 };
                let mut state_refs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
                state_refs.push(&x);
                let mut mixed = vec![0.0f32; seq_len * nq * hidden];
                attention_residual(
                    &state_refs,
                    q_ar,
                    seq_len,
                    nq,
                    hidden,
                    norm_values,
                    &mut mixed,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                if nq == 1 {
                    (mixed.clone(), mixed.clone(), mixed)
                } else {
                    let mut p0 = vec![0.0f32; seq_len * hidden];
                    let mut p1 = vec![0.0f32; seq_len * hidden];
                    let mut p2 = vec![0.0f32; seq_len * hidden];
                    for t in 0..seq_len {
                        p0[t * hidden..(t + 1) * hidden]
                            .copy_from_slice(&mixed[(t * 3) * hidden..(t * 3 + 1) * hidden]);
                        p1[t * hidden..(t + 1) * hidden]
                            .copy_from_slice(&mixed[(t * 3 + 1) * hidden..(t * 3 + 2) * hidden]);
                        p2[t * hidden..(t + 1) * hidden]
                            .copy_from_slice(&mixed[(t * 3 + 2) * hidden..(t * 3 + 3) * hidden]);
                    }
                    (p0, p1, p2)
                }
            } else {
                (x.clone(), x.clone(), x.clone())
            };

            // 2b. Optional per-pass MessageControllers for attn/k/v.
            let (q_ctrl, k_ctrl, v_ctrl) = if let Some(ref msgs) = messages {
                let ctrls = layer
                    .controllers
                    .as_ref()
                    .expect("core layer missing controllers");
                let gate_rank = loop_cfg.expect("loop_cfg present").gate_rank;
                let mut m0 = vec![0.0f32; seq_len * hidden];
                let mut m1 = vec![0.0f32; seq_len * hidden];
                let mut m2 = vec![0.0f32; seq_len * hidden];
                for t in 0..seq_len {
                    m0[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&msgs[(t * 4) * hidden..(t * 4 + 1) * hidden]);
                    m1[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&msgs[(t * 4 + 1) * hidden..(t * 4 + 2) * hidden]);
                    m2[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&msgs[(t * 4 + 2) * hidden..(t * 4 + 3) * hidden]);
                }
                let mut c0 = vec![0.0f32; seq_len * hidden];
                let mut c1 = vec![0.0f32; seq_len * hidden];
                let mut c2 = vec![0.0f32; seq_len * hidden];
                message_controller(
                    &q_pre,
                    &m0,
                    &ctrls.attn.down_weight,
                    &ctrls.attn.forget_weight,
                    &ctrls.attn.gain_weight,
                    seq_len,
                    hidden,
                    gate_rank,
                    eps,
                    &mut c0,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                message_controller(
                    &k_pre,
                    &m1,
                    &ctrls.k.down_weight,
                    &ctrls.k.forget_weight,
                    &ctrls.k.gain_weight,
                    seq_len,
                    hidden,
                    gate_rank,
                    eps,
                    &mut c1,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                message_controller(
                    &v_pre,
                    &m2,
                    &ctrls.v.down_weight,
                    &ctrls.v.forget_weight,
                    &ctrls.v.gain_weight,
                    seq_len,
                    hidden,
                    gate_rank,
                    eps,
                    &mut c2,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                (c0, c1, c2)
            } else {
                (q_pre, k_pre, v_pre)
            };

            // 2c. Input RMSNorms (standard `* w`, NO +1.0).
            let mut q_in = vec![0.0f32; seq_len * hidden];
            let mut k_in = vec![0.0f32; seq_len * hidden];
            let mut v_in = vec![0.0f32; seq_len * hidden];
            match &layer.input_norms {
                InputLayerNorms::Sliding(w) => {
                    backend
                        .rmsnorm(&q_ctrl, w, seq_len, hidden, eps, false, &mut q_in)
                        .map_err(map_err)?;
                    if messages.is_some() {
                        backend
                            .rmsnorm(&k_ctrl, w, seq_len, hidden, eps, false, &mut k_in)
                            .map_err(map_err)?;
                        backend
                            .rmsnorm(&v_ctrl, w, seq_len, hidden, eps, false, &mut v_in)
                            .map_err(map_err)?;
                    } else {
                        k_in.copy_from_slice(&q_in);
                        v_in.copy_from_slice(&q_in);
                    }
                }
                InputLayerNorms::Full {
                    q: wq,
                    k: wk,
                    v: wv,
                } => {
                    backend
                        .rmsnorm(&q_ctrl, wq, seq_len, hidden, eps, false, &mut q_in)
                        .map_err(map_err)?;
                    backend
                        .rmsnorm(&k_ctrl, wk, seq_len, hidden, eps, false, &mut k_in)
                        .map_err(map_err)?;
                    backend
                        .rmsnorm(&v_ctrl, wv, seq_len, hidden, eps, false, &mut v_in)
                        .map_err(map_err)?;
                }
            }

            // 2d. Self-Attention.
            let attn = &layer.self_attn;
            let q_dim = attn.n_heads * attn.head_dim;
            let kv_dim = attn.n_kv * attn.head_dim;

            let mut k_raw = vec![0.0f32; seq_len * kv_dim];
            let mut v_raw = vec![0.0f32; seq_len * kv_dim];
            cpu_linear_rows(
                backend,
                &k_in,
                &attn.k_proj,
                seq_len,
                kv_dim,
                hidden,
                &mut k_raw,
            )?;
            cpu_linear_rows(
                backend,
                &v_in,
                &attn.v_proj,
                seq_len,
                kv_dim,
                hidden,
                &mut v_raw,
            )?;

            let mut k_conv = vec![0.0f32; seq_len * kv_dim];
            let mut v_conv = vec![0.0f32; seq_len * kv_dim];
            match &attn.kv_sconv {
                KvShortConvWeights::Static { k_weight, v_weight } => {
                    short_conv1d(
                        &k_raw,
                        &mut visit_cache.k_sconv_state,
                        k_weight,
                        None,
                        seq_len,
                        kv_dim,
                        sconv_k,
                        &mut k_conv,
                    )
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                    short_conv1d(
                        &v_raw,
                        &mut visit_cache.v_sconv_state,
                        v_weight,
                        None,
                        seq_len,
                        kv_dim,
                        sconv_k,
                        &mut v_conv,
                    )
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                }
                KvShortConvWeights::Dynamic {
                    k_static_weight,
                    k_weight_proj,
                    v_static_weight,
                    v_weight_proj,
                } => {
                    let mut k_dyn = vec![0.0f32; seq_len * attn.n_kv * sconv_k];
                    let mut v_dyn = vec![0.0f32; seq_len * attn.n_kv * sconv_k];
                    cpu_linear_rows(
                        backend,
                        &k_in,
                        k_weight_proj,
                        seq_len,
                        attn.n_kv * sconv_k,
                        hidden,
                        &mut k_dyn,
                    )?;
                    cpu_linear_rows(
                        backend,
                        &v_in,
                        v_weight_proj,
                        seq_len,
                        attn.n_kv * sconv_k,
                        hidden,
                        &mut v_dyn,
                    )?;
                    dynamic_short_conv1d(
                        &k_raw,
                        &k_dyn,
                        &mut visit_cache.k_sconv_state,
                        k_static_weight,
                        seq_len,
                        attn.n_kv,
                        attn.head_dim,
                        sconv_k,
                        &mut k_conv,
                    )
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                    dynamic_short_conv1d(
                        &v_raw,
                        &v_dyn,
                        &mut visit_cache.v_sconv_state,
                        v_static_weight,
                        seq_len,
                        attn.n_kv,
                        attn.head_dim,
                        sconv_k,
                        &mut v_conv,
                    )
                    .map_err(|e| ModelError::Ops(e.to_string()))?;
                }
            }

            let mut q_raw = vec![0.0f32; seq_len * q_dim];
            let mut r_raw = vec![0.0f32; seq_len * attn.n_heads * d_rel];
            let mut sinks = vec![0.0f32; seq_len * attn.n_heads];
            let mut gate = vec![0.0f32; seq_len * q_dim];
            cpu_linear_rows(
                backend,
                &q_in,
                &attn.q_proj,
                seq_len,
                q_dim,
                hidden,
                &mut q_raw,
            )?;
            cpu_linear_rows(
                backend,
                &q_in,
                &attn.r_proj,
                seq_len,
                attn.n_heads * d_rel,
                hidden,
                &mut r_raw,
            )?;
            cpu_linear_rows(
                backend,
                &q_in,
                &attn.sink_proj,
                seq_len,
                attn.n_heads,
                hidden,
                &mut sinks,
            )?;
            cpu_linear_rows(
                backend,
                &q_in,
                &attn.gate_proj,
                seq_len,
                q_dim,
                hidden,
                &mut gate,
            )?;

            let mut q_prep = vec![0.0f32; seq_len * q_dim];
            let mut k_prep = vec![0.0f32; seq_len * kv_dim];
            let mut v_prep = vec![0.0f32; seq_len * kv_dim];
            let mut r_prep = vec![0.0f32; seq_len * attn.n_heads * d_rel];
            l2_clip_heads(
                &q_raw,
                Some(&attn.q_scale),
                seq_len,
                attn.n_heads,
                attn.head_dim,
                qk_clip,
                &mut q_prep,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;
            l2_clip_heads(
                &k_conv,
                None,
                seq_len,
                attn.n_kv,
                attn.head_dim,
                qk_clip,
                &mut k_prep,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;
            if use_v_norm {
                rmsnorm_no_weight(
                    &v_conv,
                    seq_len * attn.n_kv,
                    attn.head_dim,
                    eps,
                    &mut v_prep,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
            } else {
                v_prep.copy_from_slice(&v_conv);
            }
            l2_clip_heads(
                &r_raw,
                Some(&attn.rel_scale),
                seq_len,
                attn.n_heads,
                d_rel,
                rel_clip,
                &mut r_prep,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;

            let start_pos = visit_cache.kv.seq_len;
            if !attn.is_sliding
                && let Some(floor) = log_floor
            {
                let floor_f = floor as f64;
                let alpha_f = log_alpha as f64;
                for t in 0..seq_len {
                    let pos_1 = (start_pos + t + 1) as f64;
                    let ratio = (pos_1 / floor_f).max(1.0);
                    let tau = 1.0 + alpha_f * ratio.ln();
                    if tau != 1.0 {
                        for v in &mut q_prep[t * q_dim..(t + 1) * q_dim] {
                            *v = ((*v as f64) * tau) as f32;
                        }
                        for v in
                            &mut r_prep[t * attn.n_heads * d_rel..(t + 1) * attn.n_heads * d_rel]
                        {
                            *v = ((*v as f64) * tau) as f32;
                        }
                    }
                }
            }

            visit_cache
                .kv
                .append(&k_prep, &v_prep, seq_len)
                .map_err(|e| ModelError::Ops(e.to_string()))?;

            let mut sdpa_out = vec![0.0f32; seq_len * q_dim];
            let attn_scale = (attn.head_dim as f32).powf(-0.5);
            inkling2_sdpa(
                &q_prep,
                &visit_cache.kv.k,
                &visit_cache.kv.v,
                &r_prep,
                &attn.rel_proj,
                &sinks,
                seq_len,
                visit_cache.kv.seq_len,
                visit_cache.kv.max_seq,
                attn.n_heads,
                attn.n_kv,
                attn.head_dim,
                d_rel,
                attn.rel_extent,
                attn.sliding_window,
                attn_scale,
                start_pos,
                &mut sdpa_out,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;

            let mut gated_out = vec![0.0f32; seq_len * q_dim];
            backend
                .sigmoid_mul(&sdpa_out, &gate, &mut gated_out)
                .map_err(map_err)?;
            let mut attn_out = vec![0.0f32; seq_len * hidden];
            cpu_linear_rows(
                backend,
                &gated_out,
                &attn.o_proj,
                seq_len,
                hidden,
                q_dim,
                &mut attn_out,
            )?;

            // 2e. Post-attention ShortConv + block-boundary append.
            let mut residual = vec![0.0f32; seq_len * hidden];
            short_conv1d(
                &attn_out,
                &mut visit_cache.attn_sconv_state,
                &layer.attn_sconv_weight,
                if layer.is_block_boundary {
                    None
                } else {
                    Some(&x)
                },
                seq_len,
                hidden,
                sconv_k,
                &mut residual,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;

            if layer.is_block_boundary {
                blocks.push(x.clone());
            }

            // 2f. MLP input AttentionResidual + optional controller + layernorm.
            let mut mlp_state_refs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            mlp_state_refs.push(&residual);
            let mut mlp_hidden = vec![0.0f32; seq_len * hidden];
            attention_residual(
                &mlp_state_refs,
                &layer.mlp_input_query,
                seq_len,
                1,
                hidden,
                norm_values,
                &mut mlp_hidden,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;

            if let Some(ref msgs) = messages {
                let ctrls = layer
                    .controllers
                    .as_ref()
                    .expect("core layer missing controllers");
                let gate_rank = loop_cfg.expect("loop_cfg present").gate_rank;
                let mut m3 = vec![0.0f32; seq_len * hidden];
                for t in 0..seq_len {
                    m3[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&msgs[(t * 4 + 3) * hidden..(t * 4 + 4) * hidden]);
                }
                let mut ctrl_out = vec![0.0f32; seq_len * hidden];
                message_controller(
                    &mlp_hidden,
                    &m3,
                    &ctrls.mlp.down_weight,
                    &ctrls.mlp.forget_weight,
                    &ctrls.mlp.gain_weight,
                    seq_len,
                    hidden,
                    gate_rank,
                    eps,
                    &mut ctrl_out,
                )
                .map_err(|e| ModelError::Ops(e.to_string()))?;
                mlp_hidden = ctrl_out;
            }

            let mut mlp_in = vec![0.0f32; seq_len * hidden];
            backend
                .rmsnorm(
                    &mlp_hidden,
                    &layer.post_attention_layernorm,
                    seq_len,
                    hidden,
                    eps,
                    false,
                    &mut mlp_in,
                )
                .map_err(map_err)?;

            // 2g. Routed MoE + post-MLP ShortConv.
            let mut moe_out = vec![0.0f32; seq_len * hidden];
            layer.mlp.forward(backend, &mlp_in, seq_len, &mut moe_out)?;

            let mut next_x = vec![0.0f32; seq_len * hidden];
            short_conv1d(
                &moe_out,
                &mut visit_cache.mlp_sconv_state,
                &layer.mlp_sconv_weight,
                Some(&residual),
                seq_len,
                hidden,
                sconv_k,
                &mut next_x,
            )
            .map_err(|e| ModelError::Ops(e.to_string()))?;

            x = next_x;
            if let Some(ref mut tr) = trace {
                tr.visit_outputs.push(x.clone());
            }
        }

        cache.position += seq_len;

        // 3. Final AttentionResidual + final RMSNorm + unpadded lm_head + softcap.
        let mut final_refs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        final_refs.push(&x);
        let mut final_h = vec![0.0f32; seq_len * hidden];
        attention_residual(
            &final_refs,
            &self.final_input_query,
            seq_len,
            1,
            hidden,
            norm_values,
            &mut final_h,
        )
        .map_err(|e| ModelError::Ops(e.to_string()))?;

        let mut final_normed = vec![0.0f32; seq_len * hidden];
        backend
            .rmsnorm(
                &final_h,
                &self.final_norm,
                seq_len,
                hidden,
                eps,
                false,
                &mut final_normed,
            )
            .map_err(map_err)?;

        if let Some(ref mut tr) = trace {
            tr.final_norm_out = final_normed.clone();
        }

        let eff_vocab = cfg.effective_vocab_size();
        let mut logits = vec![0.0f32; seq_len * eff_vocab];
        cpu_linear_rows(
            backend,
            &final_normed,
            &self.lm_head,
            seq_len,
            eff_vocab,
            hidden,
            &mut logits,
        )?;
        final_logit_softcap_inplace(&mut logits, cfg.final_logit_softcapping_f32());

        Ok(logits)
    }
}
