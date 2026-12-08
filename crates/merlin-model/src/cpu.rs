//! Composable Qwen3.5 reference runtime monomorphized over `KernelBackend` (`CpuRefBackend`).
//!
//! Runs with 0% GPU so model wiring, hybrid KV+GDN cache indexing, chunked vs.
//! autoregressive parity, and `mlx-vlm` layer-by-layer oracle verification execute
//! in milliseconds in `cargo test`.

use half::bf16;
use merlin_ops::cache::{GdnLayerState, HybridCache, KvLayerState, LayerCache};
use merlin_ops::{
    KernelBackend, QuantSpec, deinterleave_q_gate, embed_gather_quantized_into,
    linear_quantized_f64_into, split_conv_qkv,
};
use merlin_weights::{ModelWeights, TextBackboneConfig, WeightsError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("weights error: {0}")]
    Weights(#[from] WeightsError),
    #[error("ops error: {0}")]
    Ops(String),
    #[error("metal error: {0}")]
    Metal(#[from] merlin_metal::MetalError),
    #[error("invalid model configuration: {0}")]
    Config(String),
}

/// Dense BF16 or raw MLX-quantized linear / embedding weight matrix `[rows, cols]`.
pub enum CpuLinearWeight {
    Dense(Vec<bf16>),
    Quantized {
        spec: QuantSpec,
        rows: usize,
        cols: usize,
        weight: Vec<u8>,
        scales: Vec<u8>,
        biases: Option<Vec<u8>>,
    },
}

fn load_cpu_weight(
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

fn cpu_embed_gather<B: KernelBackend>(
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

fn cpu_linear<B: KernelBackend>(
    backend: &B,
    x: &[f32],
    w: &CpuLinearWeight,
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) -> Result<(), ModelError> {
    match w {
        CpuLinearWeight::Dense(weights) => backend
            .linear_bf16(x, weights, seq_len, out_dim, in_dim, out)
            .map_err(|e| ModelError::Ops(e.to_string())),
        CpuLinearWeight::Quantized {
            spec,
            rows,
            cols,
            weight,
            scales,
            biases,
        } => {
            if *rows != out_dim || *cols != in_dim {
                return Err(ModelError::Config(format!(
                    "quantized weight shape [{rows}, {cols}] != [{out_dim}, {in_dim}]"
                )));
            }
            linear_quantized_f64_into(
                x,
                out_dim,
                in_dim,
                seq_len,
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

pub struct DenseMlpWeights {
    pub gate_proj: CpuLinearWeight,
    pub up_proj: CpuLinearWeight,
    pub down_proj: CpuLinearWeight,
}

pub struct GatedDeltaNetWeights {
    pub in_proj_qkv: CpuLinearWeight,
    pub in_proj_z: CpuLinearWeight,
    pub in_proj_a: CpuLinearWeight,
    pub in_proj_b: CpuLinearWeight,
    pub out_proj: CpuLinearWeight,
    pub conv1d_weight: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// Standard (non-offset) RMSNormGated weight `[head_v_dim]`.
    pub norm_weight: Vec<f32>,
}

pub struct FullAttnWeights {
    pub q_proj: CpuLinearWeight,
    pub k_proj: CpuLinearWeight,
    pub v_proj: CpuLinearWeight,
    pub o_proj: CpuLinearWeight,
    pub q_norm: Vec<f32>,
    pub q_norm_add_one: bool,
    pub k_norm: Vec<f32>,
    pub k_norm_add_one: bool,
}

pub enum MixerWeights {
    Linear(GatedDeltaNetWeights),
    Full(FullAttnWeights),
}

pub struct DecoderLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub input_layernorm_add_one: bool,
    pub post_attention_layernorm: Vec<f32>,
    pub post_attention_layernorm_add_one: bool,
    pub mixer: MixerWeights,
    pub mlp: DenseMlpWeights,
}

/// CPU/generic-backend Qwen3.5 model supporting dense BF16 and MLX-quantized projections.
pub struct Qwen35CpuModel {
    pub config: TextBackboneConfig,
    pub embed_tokens: CpuLinearWeight,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_norm: Vec<f32>,
    pub final_norm_add_one: bool,
    pub lm_head: Option<CpuLinearWeight>,
}

/// Optional layer-by-layer trace captured during a forward pass (for oracle comparison).
#[derive(Debug, Default, Clone)]
pub struct ForwardTrace {
    pub embed_out: Vec<f32>,
    pub layer_outs: Vec<Vec<f32>>,
    pub final_norm_out: Vec<f32>,
}

impl Qwen35CpuModel {
    pub fn from_weights(weights: &ModelWeights) -> Result<Self, ModelError> {
        let cfg = weights.config.clone();
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hk = cfg.linear_num_key_heads.unwrap_or(0);
        let hv = cfg.linear_num_value_heads.unwrap_or(0);
        let dk = cfg.linear_key_head_dim.unwrap_or(0);
        let dv = cfg.linear_value_head_dim.unwrap_or(0);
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

        let embed_tokens = load_cpu_weight(weights, "embed_tokens", cfg.vocab_size, hidden)?;
        let final_norm = weights.tensor_f32_vec("norm.weight")?;
        let final_norm_add_one = weights.should_add_one_to_norm("norm.weight")?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(load_cpu_weight(weights, "lm_head", cfg.vocab_size, hidden)?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, layer_type) in cfg.layer_types.iter().enumerate() {
            let p = format!("layers.{i}");
            let in_ln_key = format!("{p}.input_layernorm.weight");
            let post_ln_key = format!("{p}.post_attention_layernorm.weight");

            let input_layernorm = weights.tensor_f32_vec(&in_ln_key)?;
            let input_layernorm_add_one = weights.should_add_one_to_norm(&in_ln_key)?;
            let post_attention_layernorm = weights.tensor_f32_vec(&post_ln_key)?;
            let post_attention_layernorm_add_one = weights.should_add_one_to_norm(&post_ln_key)?;

            let mixer = if layer_type == "linear_attention" {
                MixerWeights::Linear(GatedDeltaNetWeights {
                    in_proj_qkv: load_cpu_weight(
                        weights,
                        &format!("{p}.linear_attn.in_proj_qkv"),
                        conv_dim,
                        hidden,
                    )?,
                    in_proj_z: load_cpu_weight(
                        weights,
                        &format!("{p}.linear_attn.in_proj_z"),
                        val_dim,
                        hidden,
                    )?,
                    in_proj_a: load_cpu_weight(
                        weights,
                        &format!("{p}.linear_attn.in_proj_a"),
                        hv,
                        hidden,
                    )?,
                    in_proj_b: load_cpu_weight(
                        weights,
                        &format!("{p}.linear_attn.in_proj_b"),
                        hv,
                        hidden,
                    )?,
                    out_proj: load_cpu_weight(
                        weights,
                        &format!("{p}.linear_attn.out_proj"),
                        hidden,
                        val_dim,
                    )?,
                    conv1d_weight: weights
                        .tensor_f32_vec(&format!("{p}.linear_attn.conv1d.weight"))?,
                    a_log: weights.tensor_f32_vec(&format!("{p}.linear_attn.A_log"))?,
                    dt_bias: weights.tensor_f32_vec(&format!("{p}.linear_attn.dt_bias"))?,
                    norm_weight: weights.tensor_f32_vec(&format!("{p}.linear_attn.norm.weight"))?,
                })
            } else {
                let qn_key = format!("{p}.self_attn.q_norm.weight");
                let kn_key = format!("{p}.self_attn.k_norm.weight");
                MixerWeights::Full(FullAttnWeights {
                    q_proj: load_cpu_weight(
                        weights,
                        &format!("{p}.self_attn.q_proj"),
                        q_proj_dim,
                        hidden,
                    )?,
                    k_proj: load_cpu_weight(
                        weights,
                        &format!("{p}.self_attn.k_proj"),
                        kv_dim,
                        hidden,
                    )?,
                    v_proj: load_cpu_weight(
                        weights,
                        &format!("{p}.self_attn.v_proj"),
                        kv_dim,
                        hidden,
                    )?,
                    o_proj: load_cpu_weight(
                        weights,
                        &format!("{p}.self_attn.o_proj"),
                        hidden,
                        q_dim,
                    )?,
                    q_norm: weights.tensor_f32_vec(&qn_key)?,
                    q_norm_add_one: weights.should_add_one_to_norm(&qn_key)?,
                    k_norm: weights.tensor_f32_vec(&kn_key)?,
                    k_norm_add_one: weights.should_add_one_to_norm(&kn_key)?,
                })
            };

            let mlp = DenseMlpWeights {
                gate_proj: load_cpu_weight(weights, &format!("{p}.mlp.gate_proj"), inter, hidden)?,
                up_proj: load_cpu_weight(weights, &format!("{p}.mlp.up_proj"), inter, hidden)?,
                down_proj: load_cpu_weight(weights, &format!("{p}.mlp.down_proj"), hidden, inter)?,
            };

            layers.push(DecoderLayerWeights {
                input_layernorm,
                input_layernorm_add_one,
                post_attention_layernorm,
                post_attention_layernorm_add_one,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            final_norm,
            final_norm_add_one,
            lm_head,
        })
    }

    pub fn make_cache(&self, max_seq: usize) -> Result<HybridCache, ModelError> {
        let cfg = &self.config;
        let hk = cfg.linear_num_key_heads.unwrap_or(0);
        let hv = cfg.linear_num_value_heads.unwrap_or(0);
        let dk = cfg.linear_key_head_dim.unwrap_or(0);
        let dv = cfg.linear_value_head_dim.unwrap_or(0);
        let conv_kernel = cfg.conv_kernel_dim();
        let conv_dim = 2 * hk * dk + hv * dv;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_type in &cfg.layer_types {
            if layer_type == "linear_attention" {
                layers.push(LayerCache::Linear(GdnLayerState::new(
                    conv_dim,
                    conv_kernel,
                    hv,
                    dv,
                    dk,
                )));
            } else {
                layers.push(LayerCache::Full(KvLayerState::new(
                    cfg.num_key_value_heads,
                    max_seq,
                    cfg.head_dim,
                )));
            }
        }
        Ok(HybridCache::new(layers))
    }

    /// Run a forward pass over `token_ids` (prefill or single-token decode), returning
    /// `[seq_len, vocab_size]` logits and optionally recording layer outputs.
    pub fn forward<B: KernelBackend>(
        &self,
        backend: &B,
        token_ids: &[u32],
        cache: &mut HybridCache,
        mut trace: Option<&mut ForwardTrace>,
    ) -> Result<Vec<f32>, ModelError> {
        let cfg = &self.config;
        let seq_len = token_ids.len();
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps_f32();
        let map_err = |e: B::Error| ModelError::Ops(e.to_string());

        let mut h = vec![0.0f32; seq_len * hidden];
        cpu_embed_gather(
            backend,
            &self.embed_tokens,
            cfg.vocab_size,
            hidden,
            token_ids,
            &mut h,
        )?;

        if let Some(ref mut tr) = trace {
            tr.embed_out = h.clone();
            tr.layer_outs.clear();
        }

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
        let rotary_dim = cfg.rotary_dim();
        let rope_theta = cfg.rope_theta_f32();
        let attn_scale = (head_dim as f32).powf(-0.5);
        let attn_output_gate = cfg.has_attn_output_gate();

        let mut norm_x = vec![0.0f32; seq_len * hidden];
        let mut mixer_out = vec![0.0f32; seq_len * hidden];
        let mut mlp_gate = vec![0.0f32; seq_len * inter];
        let mut mlp_up = vec![0.0f32; seq_len * inter];
        let mut mlp_act = vec![0.0f32; seq_len * inter];
        let mut mlp_out = vec![0.0f32; seq_len * hidden];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            backend
                .rmsnorm(
                    &h,
                    &layer.input_layernorm,
                    seq_len,
                    hidden,
                    eps,
                    layer.input_layernorm_add_one,
                    &mut norm_x,
                )
                .map_err(map_err)?;

            match (&layer.mixer, &mut cache.layers[layer_idx]) {
                (MixerWeights::Linear(w), LayerCache::Linear(gdn_state)) => {
                    let mut mixed_qkv = vec![0.0f32; seq_len * conv_dim];
                    let mut z = vec![0.0f32; seq_len * val_dim];
                    let mut a = vec![0.0f32; seq_len * hv];
                    let mut b = vec![0.0f32; seq_len * hv];

                    cpu_linear(
                        backend,
                        &norm_x,
                        &w.in_proj_qkv,
                        seq_len,
                        conv_dim,
                        hidden,
                        &mut mixed_qkv,
                    )?;
                    cpu_linear(
                        backend,
                        &norm_x,
                        &w.in_proj_z,
                        seq_len,
                        val_dim,
                        hidden,
                        &mut z,
                    )?;
                    cpu_linear(backend, &norm_x, &w.in_proj_a, seq_len, hv, hidden, &mut a)?;
                    cpu_linear(backend, &norm_x, &w.in_proj_b, seq_len, hv, hidden, &mut b)?;

                    let mut conv_out = vec![0.0f32; seq_len * conv_dim];
                    backend
                        .causal_conv1d_silu(
                            &mixed_qkv,
                            &mut gdn_state.conv_state,
                            &w.conv1d_weight,
                            seq_len,
                            conv_dim,
                            conv_kernel,
                            &mut conv_out,
                        )
                        .map_err(map_err)?;

                    let mut q = vec![0.0f32; seq_len * key_dim];
                    let mut k = vec![0.0f32; seq_len * key_dim];
                    let mut v = vec![0.0f32; seq_len * val_dim];
                    split_conv_qkv(&conv_out, seq_len, hk, hv, dk, dv, &mut q, &mut k, &mut v)
                        .map_err(|e| ModelError::Ops(e.to_string()))?;

                    backend
                        .l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6)
                        .map_err(map_err)?;

                    let mut rec_out = vec![0.0f32; seq_len * val_dim];
                    backend
                        .gated_delta_recurrence(
                            &q,
                            &k,
                            &v,
                            &a,
                            &b,
                            &w.a_log,
                            &w.dt_bias,
                            &mut gdn_state.recurrent,
                            seq_len,
                            hk,
                            hv,
                            dk,
                            dv,
                            &mut rec_out,
                        )
                        .map_err(map_err)?;

                    let mut normed = vec![0.0f32; seq_len * val_dim];
                    backend
                        .rmsnorm_gated(
                            &rec_out,
                            &z,
                            &w.norm_weight,
                            seq_len * hv,
                            dv,
                            eps,
                            &mut normed,
                        )
                        .map_err(map_err)?;

                    cpu_linear(
                        backend,
                        &normed,
                        &w.out_proj,
                        seq_len,
                        hidden,
                        val_dim,
                        &mut mixer_out,
                    )?;
                }
                (MixerWeights::Full(w), LayerCache::Full(kv_state)) => {
                    let q_dim = n_q_heads * head_dim;
                    let kv_dim = n_kv_heads * head_dim;
                    let q_proj_out_dim = if attn_output_gate { q_dim * 2 } else { q_dim };

                    let mut q_proj_out = vec![0.0f32; seq_len * q_proj_out_dim];
                    let mut k_raw = vec![0.0f32; seq_len * kv_dim];
                    let mut v = vec![0.0f32; seq_len * kv_dim];

                    cpu_linear(
                        backend,
                        &norm_x,
                        &w.q_proj,
                        seq_len,
                        q_proj_out_dim,
                        hidden,
                        &mut q_proj_out,
                    )?;
                    cpu_linear(
                        backend, &norm_x, &w.k_proj, seq_len, kv_dim, hidden, &mut k_raw,
                    )?;
                    cpu_linear(backend, &norm_x, &w.v_proj, seq_len, kv_dim, hidden, &mut v)?;

                    let mut q_raw = vec![0.0f32; seq_len * q_dim];
                    let mut gate = vec![0.0f32; seq_len * q_dim];
                    if attn_output_gate {
                        deinterleave_q_gate(
                            &q_proj_out,
                            seq_len,
                            n_q_heads,
                            head_dim,
                            &mut q_raw,
                            &mut gate,
                        )
                        .map_err(|e| ModelError::Ops(e.to_string()))?;
                    } else {
                        q_raw.copy_from_slice(&q_proj_out);
                    }

                    let mut q = vec![0.0f32; seq_len * q_dim];
                    let mut k = vec![0.0f32; seq_len * kv_dim];
                    backend
                        .rmsnorm(
                            &q_raw,
                            &w.q_norm,
                            seq_len * n_q_heads,
                            head_dim,
                            eps,
                            w.q_norm_add_one,
                            &mut q,
                        )
                        .map_err(map_err)?;
                    backend
                        .rmsnorm(
                            &k_raw,
                            &w.k_norm,
                            seq_len * n_kv_heads,
                            head_dim,
                            eps,
                            w.k_norm_add_one,
                            &mut k,
                        )
                        .map_err(map_err)?;

                    let start_pos = kv_state.seq_len;
                    backend
                        .partial_rope_inplace(
                            &mut q, seq_len, n_q_heads, head_dim, rotary_dim, start_pos, rope_theta,
                        )
                        .map_err(map_err)?;
                    backend
                        .partial_rope_inplace(
                            &mut k, seq_len, n_kv_heads, head_dim, rotary_dim, start_pos,
                            rope_theta,
                        )
                        .map_err(map_err)?;

                    kv_state
                        .append(&k, &v, seq_len)
                        .map_err(|e| ModelError::Ops(e.to_string()))?;

                    let mut sdpa_out = vec![0.0f32; seq_len * q_dim];
                    backend
                        .gqa_sdpa(
                            &q,
                            &kv_state.k,
                            &kv_state.v,
                            seq_len,
                            kv_state.seq_len,
                            kv_state.max_seq,
                            n_q_heads,
                            n_kv_heads,
                            head_dim,
                            attn_scale,
                            start_pos,
                            &mut sdpa_out,
                        )
                        .map_err(map_err)?;

                    let mut gated_out = vec![0.0f32; seq_len * q_dim];
                    if attn_output_gate {
                        backend
                            .sigmoid_mul(&sdpa_out, &gate, &mut gated_out)
                            .map_err(map_err)?;
                    } else {
                        gated_out.copy_from_slice(&sdpa_out);
                    }

                    cpu_linear(
                        backend,
                        &gated_out,
                        &w.o_proj,
                        seq_len,
                        hidden,
                        q_dim,
                        &mut mixer_out,
                    )?;
                }
                _ => {
                    return Err(ModelError::Config(format!(
                        "cache/layer type mismatch at layer {layer_idx}"
                    )));
                }
            }

            backend.residual_add(&mut h, &mixer_out).map_err(map_err)?;

            backend
                .rmsnorm(
                    &h,
                    &layer.post_attention_layernorm,
                    seq_len,
                    hidden,
                    eps,
                    layer.post_attention_layernorm_add_one,
                    &mut norm_x,
                )
                .map_err(map_err)?;

            cpu_linear(
                backend,
                &norm_x,
                &layer.mlp.gate_proj,
                seq_len,
                inter,
                hidden,
                &mut mlp_gate,
            )?;
            cpu_linear(
                backend,
                &norm_x,
                &layer.mlp.up_proj,
                seq_len,
                inter,
                hidden,
                &mut mlp_up,
            )?;
            backend
                .swiglu(&mlp_gate, &mlp_up, &mut mlp_act)
                .map_err(map_err)?;
            cpu_linear(
                backend,
                &mlp_act,
                &layer.mlp.down_proj,
                seq_len,
                hidden,
                inter,
                &mut mlp_out,
            )?;

            backend.residual_add(&mut h, &mlp_out).map_err(map_err)?;

            if let Some(ref mut tr) = trace {
                tr.layer_outs.push(h.clone());
            }
        }

        cache.position += seq_len;

        let mut final_h = vec![0.0f32; seq_len * hidden];
        backend
            .rmsnorm(
                &h,
                &self.final_norm,
                seq_len,
                hidden,
                eps,
                self.final_norm_add_one,
                &mut final_h,
            )
            .map_err(map_err)?;

        if let Some(ref mut tr) = trace {
            tr.final_norm_out = final_h.clone();
        }

        let head_w = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        let mut logits = vec![0.0f32; seq_len * cfg.vocab_size];
        cpu_linear(
            backend,
            &final_h,
            head_w,
            seq_len,
            cfg.vocab_size,
            hidden,
            &mut logits,
        )?;

        Ok(logits)
    }
}
