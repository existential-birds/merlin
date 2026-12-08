//! VLM-stripping Hugging Face / MLX safetensors loader and canonical schema validator.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use half::{bf16, f16};
pub use memmap2::Mmap;
pub use merlin_ops::{QuantMode, QuantSpec, ScaleDtype};
use safetensors::SafeTensors;
use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("safetensors error in {path}: {reason}")]
    SafeTensors { path: PathBuf, reason: String },
    #[error("unsupported or invalid config: {0}")]
    Config(String),
    #[error("no safetensors files found in {0}")]
    NoWeights(PathBuf),
    #[error("missing canonical tensor: {0}")]
    MissingTensor(String),
    #[error("unsupported dtype {dtype:?} for tensor {key}")]
    UnsupportedDtype { key: String, dtype: Dtype },
    #[error("unexpected tensor shape for {key}: expected {expected}, got {got:?}")]
    ShapeMismatch {
        key: String,
        expected: String,
        got: Vec<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkipReason {
    Vision,
    MtpDraft,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyAction {
    Keep(String),
    Skip(SkipReason),
}

/// Declarative, idempotent key normalizer.
///
/// Strips multimodal (`vision_tower.*`, `model.visual.*`, `visual.*`) and MTP
/// draft (`mtp.*`) prefixes, and normalizes all text-backbone conventions
/// (`model.language_model.*`, `language_model.model.*`, `model.*`,
/// `language_model.lm_head.*`, `lm_head.*`) into Merlin's single canonical
/// namespace (`embed_tokens.*`, `layers.{i}.*`, `norm.*`, `lm_head.*`).
pub fn normalize_weight_key(raw: &str) -> KeyAction {
    if raw.starts_with("vision_tower.")
        || raw.starts_with("model.visual.")
        || raw.starts_with("model.language_model.visual.")
        || raw.starts_with("visual.")
        || raw.starts_with("audio_tower.")
        || raw.starts_with("model.audio.")
    {
        return KeyAction::Skip(SkipReason::Vision);
    }
    if raw.starts_with("mtp.") || raw.contains(".mtp.") {
        return KeyAction::Skip(SkipReason::MtpDraft);
    }

    let stripped = raw
        .strip_prefix("language_model.model.")
        .or_else(|| raw.strip_prefix("model.language_model."))
        .or_else(|| raw.strip_prefix("language_model."))
        .or_else(|| raw.strip_prefix("model."))
        .unwrap_or(raw);

    KeyAction::Keep(stripped.to_string())
}

fn is_skipped_module_path(raw: &str) -> bool {
    raw == "vision_tower"
        || raw.starts_with("vision_tower.")
        || raw == "model.visual"
        || raw.starts_with("model.visual.")
        || raw == "model.language_model.visual"
        || raw.starts_with("model.language_model.visual.")
        || raw == "visual"
        || raw.starts_with("visual.")
        || raw == "audio_tower"
        || raw.starts_with("audio_tower.")
        || raw == "model.audio"
        || raw.starts_with("model.audio.")
        || raw == "mtp"
        || raw.starts_with("mtp.")
        || raw.contains(".mtp.")
}

/// Normalize a projection/module base path (e.g. `"language_model.model.layers.0.mlp.down_proj"`,
/// `"model.embed_tokens"`, `"language_model.lm_head"`, or canonical `"layers.0.mlp.down_proj"`)
/// into Merlin's canonical module namespace.
pub fn normalize_module_key(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("language_model.model.")
        .or_else(|| raw.strip_prefix("model.language_model."))
        .or_else(|| raw.strip_prefix("language_model."))
        .or_else(|| raw.strip_prefix("model."))
        .unwrap_or(raw);
    stripped
        .strip_suffix(".weight")
        .unwrap_or(stripped)
        .to_string()
}

/// Mode + bit-width + group-size parameters parsed from `config.json["quantization"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantParams {
    pub mode: QuantMode,
    pub bits: u8,
    pub group_size: usize,
}

impl QuantParams {
    fn default_for_mode(mode: QuantMode) -> Self {
        match mode {
            QuantMode::Affine => Self {
                mode,
                bits: 4,
                group_size: 64,
            },
            QuantMode::Mxfp8 => Self {
                mode,
                bits: 8,
                group_size: 32,
            },
            QuantMode::Nvfp4 => Self {
                mode,
                bits: 4,
                group_size: 16,
            },
        }
    }

    fn validate(self, context: &str) -> Result<(), WeightsError> {
        let probe_dtype = match self.mode {
            QuantMode::Affine => ScaleDtype::Bf16,
            QuantMode::Mxfp8 | QuantMode::Nvfp4 => ScaleDtype::U8,
        };
        let spec = QuantSpec {
            mode: self.mode,
            bits: self.bits,
            group_size: self.group_size,
            scale_dtype: probe_dtype,
        };
        spec.validate()
            .map_err(|e| WeightsError::Config(format!("invalid quantization for {context}: {e}")))
    }
}

/// Per-module override inside `config.json["quantization"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleQuantOverride {
    /// Module explicitly left unquantized (`false`).
    Dense,
    /// Module quantized with specific `(mode, bits, group_size)`.
    Quantized(QuantParams),
}

/// Parsed MLX `config.json["quantization"]` (or fallback `quantization_config`) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizationConfig {
    pub default: QuantParams,
    /// Canonical module base path (e.g. `"embed_tokens"`, `"lm_head"`, `"layers.0.mlp.down_proj"`)
    /// -> explicit override.
    pub overrides: BTreeMap<String, ModuleQuantOverride>,
}

fn parse_quant_mode(raw: &str) -> Result<QuantMode, WeightsError> {
    match raw {
        "affine" => Ok(QuantMode::Affine),
        "mxfp8" => Ok(QuantMode::Mxfp8),
        "nvfp4" => Ok(QuantMode::Nvfp4),
        other => Err(WeightsError::Config(format!(
            "unsupported MLX quantization mode '{other}'; expected 'affine', 'mxfp8', or 'nvfp4'"
        ))),
    }
}

fn parse_u8_field(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    context: &str,
) -> Result<Option<u8>, WeightsError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    let n = val.as_u64().ok_or_else(|| {
        WeightsError::Config(format!(
            "quantization field '{field}' in {context} must be an integer"
        ))
    })?;
    let u = u8::try_from(n).map_err(|_| {
        WeightsError::Config(format!(
            "quantization field '{field}'={n} in {context} exceeds u8"
        ))
    })?;
    Ok(Some(u))
}

fn parse_usize_field(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    context: &str,
) -> Result<Option<usize>, WeightsError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    let n = val.as_u64().ok_or_else(|| {
        WeightsError::Config(format!(
            "quantization field '{field}' in {context} must be an integer"
        ))
    })?;
    let u = usize::try_from(n).map_err(|_| {
        WeightsError::Config(format!(
            "quantization field '{field}'={n} in {context} exceeds usize"
        ))
    })?;
    Ok(Some(u))
}

impl QuantizationConfig {
    /// Parse `config.json["quantization"]`, falling back to `config.json["quantization_config"]`
    /// (and then `text_config.{quantization,quantization_config}` if top-level is absent).
    pub fn from_config_json(value: &serde_json::Value) -> Result<Option<Self>, WeightsError> {
        let q_val = value
            .get("quantization")
            .filter(|v| !v.is_null())
            .or_else(|| value.get("quantization_config").filter(|v| !v.is_null()))
            .or_else(|| {
                value.get("text_config").and_then(|tc| {
                    tc.get("quantization")
                        .filter(|v| !v.is_null())
                        .or_else(|| tc.get("quantization_config").filter(|v| !v.is_null()))
                })
            });

        let Some(q_val) = q_val else {
            return Ok(None);
        };
        let obj = q_val.as_object().ok_or_else(|| {
            WeightsError::Config("quantization config must be a JSON object".to_string())
        })?;

        if let Some(method) = obj.get("quant_method").and_then(|v| v.as_str())
            && method != "mlx"
        {
            return Err(WeightsError::Config(format!(
                "unsupported non-MLX quantization_config quant_method '{method}'"
            )));
        }

        let mode = match obj.get("mode") {
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    WeightsError::Config("quantization 'mode' must be a string".to_string())
                })?;
                parse_quant_mode(s)?
            }
            None => QuantMode::Affine,
        };
        let mode_defaults = QuantParams::default_for_mode(mode);
        let bits = parse_u8_field(obj, "bits", "defaults")?.unwrap_or(mode_defaults.bits);
        let group_size =
            parse_usize_field(obj, "group_size", "defaults")?.unwrap_or(mode_defaults.group_size);
        let default = QuantParams {
            mode,
            bits,
            group_size,
        };
        default.validate("defaults")?;

        let mut overrides = BTreeMap::new();
        for (key, val) in obj {
            if matches!(
                key.as_str(),
                "bits" | "group_size" | "mode" | "quant_method"
            ) {
                continue;
            }
            if is_skipped_module_path(key) {
                continue;
            }
            let canonical = normalize_module_key(key);
            let parsed_override = match val {
                serde_json::Value::Bool(false) => ModuleQuantOverride::Dense,
                serde_json::Value::Bool(true) => ModuleQuantOverride::Quantized(default),
                serde_json::Value::Object(sub) => {
                    let sub_mode = match sub.get("mode") {
                        Some(v) => {
                            let s = v.as_str().ok_or_else(|| {
                                WeightsError::Config(format!(
                                    "quantization override '{key}.mode' must be a string"
                                ))
                            })?;
                            parse_quant_mode(s)?
                        }
                        None => default.mode,
                    };
                    let fallback = if sub_mode == default.mode {
                        default
                    } else {
                        QuantParams::default_for_mode(sub_mode)
                    };
                    let sub_bits = parse_u8_field(sub, "bits", key)?.unwrap_or(fallback.bits);
                    let sub_group =
                        parse_usize_field(sub, "group_size", key)?.unwrap_or(fallback.group_size);
                    let params = QuantParams {
                        mode: sub_mode,
                        bits: sub_bits,
                        group_size: sub_group,
                    };
                    params.validate(key)?;
                    ModuleQuantOverride::Quantized(params)
                }
                other => {
                    return Err(WeightsError::Config(format!(
                        "invalid quantization override for '{key}': expected bool or object, got {other}"
                    )));
                }
            };
            overrides.insert(canonical, parsed_override);
        }

        Ok(Some(Self { default, overrides }))
    }

    /// Look up an explicit per-module override (accepts `language_model.<path>`, `model.<path>`, or canonical `<path>`).
    pub fn override_for(&self, base_key: &str) -> Option<ModuleQuantOverride> {
        let canonical = normalize_module_key(base_key);
        self.overrides.get(&canonical).copied()
    }

    /// Resolve effective quantization parameters for `base_key` according to `config.json`.
    /// Returns `None` if the module is explicitly marked dense (`false`).
    pub fn resolve_module(&self, base_key: &str) -> Option<QuantParams> {
        match self.override_for(base_key) {
            Some(ModuleQuantOverride::Dense) => None,
            Some(ModuleQuantOverride::Quantized(params)) => Some(params),
            None => Some(self.default),
        }
    }
}

fn infer_affine_bits_group(
    bg: usize,
    weight_key: &str,
    shape: &[usize],
) -> Result<(u8, usize), WeightsError> {
    // Prefer MLX's standard group_size=64 on the two ratio collisions (bg=256 => (4,64), bg=512 => (8,64))
    // when config.json does not disambiguate.
    match bg {
        128 => Ok((4, 32)),
        192 => Ok((6, 32)),
        256 => Ok((4, 64)),
        384 => Ok((6, 64)),
        512 => Ok((8, 64)),
        768 => Ok((6, 128)),
        1024 => Ok((8, 128)),
        _ => Err(WeightsError::ShapeMismatch {
            key: weight_key.to_string(),
            expected: format!(
                "affine packed_cols*32/num_groups in {{128,192,256,384,512,768,1024}}, got {bg}"
            ),
            got: shape.to_vec(),
        }),
    }
}

fn infer_projection_quant_spec(
    tensors: &BTreeMap<String, TensorEntry>,
    quantization: Option<&QuantizationConfig>,
    base_key: &str,
) -> Result<Option<QuantSpec>, WeightsError> {
    let base = normalize_module_key(base_key);
    let weight_key = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    let biases_key = format!("{base}.biases");

    let weight = tensors
        .get(&weight_key)
        .ok_or_else(|| WeightsError::MissingTensor(weight_key.clone()))?;
    let scales = tensors.get(&scales_key);
    let biases = tensors.get(&biases_key);
    let module_override = quantization.and_then(|q| q.override_for(&base));

    let Some(scales) = scales else {
        if biases.is_some() {
            return Err(WeightsError::Config(format!(
                "tensor '{biases_key}' exists without matching '{scales_key}'"
            )));
        }
        match weight.dtype {
            Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                if let Some(ModuleQuantOverride::Quantized(ovr)) = module_override {
                    return Err(WeightsError::Config(format!(
                        "config.json overrides '{base}' as quantized ({ovr:?}), \
                         but safetensors stores dense {:?} without '{scales_key}'",
                        weight.dtype
                    )));
                }
                return Ok(None);
            }
            Dtype::U32 => {
                return Err(WeightsError::Config(format!(
                    "quantized weight '{weight_key}' (U32) is missing '{scales_key}'"
                )));
            }
            other => {
                return Err(WeightsError::UnsupportedDtype {
                    key: weight_key,
                    dtype: other,
                });
            }
        }
    };

    if weight.dtype != Dtype::U32 {
        return Err(WeightsError::UnsupportedDtype {
            key: weight_key,
            dtype: weight.dtype,
        });
    }

    if weight.shape.len() < 2
        || scales.shape.len() != weight.shape.len()
        || weight.shape[..weight.shape.len() - 1] != scales.shape[..scales.shape.len() - 1]
    {
        return Err(WeightsError::ShapeMismatch {
            key: scales_key,
            expected: format!(
                "rank {} with leading dims {:?}",
                weight.shape.len(),
                &weight.shape[..weight.shape.len().saturating_sub(1)]
            ),
            got: scales.shape.clone(),
        });
    }

    let packed_cols = *weight.shape.last().unwrap();
    let num_groups = *scales.shape.last().unwrap();
    if packed_cols == 0 || num_groups == 0 {
        return Err(WeightsError::ShapeMismatch {
            key: weight_key,
            expected: "non-zero packed_cols and num_groups".to_string(),
            got: weight.shape.clone(),
        });
    }
    let packed_bits = packed_cols
        .checked_mul(32)
        .ok_or_else(|| WeightsError::ShapeMismatch {
            key: weight_key.clone(),
            expected: "non-overflowing packed_cols * 32".to_string(),
            got: weight.shape.clone(),
        })?;
    if !packed_bits.is_multiple_of(num_groups) {
        return Err(WeightsError::ShapeMismatch {
            key: weight_key,
            expected: format!(
                "packed_cols*32 ({packed_bits}) divisible by num_groups ({num_groups})"
            ),
            got: weight.shape.clone(),
        });
    }
    let bg = packed_bits / num_groups;

    if matches!(module_override, Some(ModuleQuantOverride::Dense)) {
        return Err(WeightsError::Config(format!(
            "config.json marks '{base}' as dense (false), but '{scales_key}' exists in safetensors"
        )));
    }

    let spec = if let Some(biases) = biases {
        if biases.shape != scales.shape {
            return Err(WeightsError::ShapeMismatch {
                key: biases_key,
                expected: format!("{:?}", scales.shape),
                got: biases.shape.clone(),
            });
        }
        if biases.dtype != scales.dtype {
            return Err(WeightsError::UnsupportedDtype {
                key: biases_key,
                dtype: biases.dtype,
            });
        }
        let scale_dtype = match scales.dtype {
            Dtype::BF16 => ScaleDtype::Bf16,
            Dtype::F16 => ScaleDtype::F16,
            Dtype::F32 => ScaleDtype::F32,
            other => {
                return Err(WeightsError::UnsupportedDtype {
                    key: scales_key,
                    dtype: other,
                });
            }
        };

        let (bits, group_size) = if let Some(ModuleQuantOverride::Quantized(ovr)) = module_override
        {
            if ovr.mode != QuantMode::Affine || (ovr.bits as usize) * ovr.group_size != bg {
                return Err(WeightsError::Config(format!(
                    "config.json override for '{base}' ({ovr:?}) disagrees with safetensors \
                     (affine, bits*group_size={bg})"
                )));
            }
            (ovr.bits, ovr.group_size)
        } else if let Some(def) = quantization.map(|q| q.default) {
            if def.mode == QuantMode::Affine && (def.bits as usize) * def.group_size == bg {
                (def.bits, def.group_size)
            } else if def.mode == QuantMode::Affine
                && bg.is_multiple_of(def.group_size)
                && matches!(bg / def.group_size, 4 | 6 | 8)
            {
                ((bg / def.group_size) as u8, def.group_size)
            } else if def.mode == QuantMode::Affine
                && bg.is_multiple_of(def.bits as usize)
                && matches!(bg / (def.bits as usize), 32 | 64 | 128)
            {
                (def.bits, bg / (def.bits as usize))
            } else {
                infer_affine_bits_group(bg, &weight_key, &weight.shape)?
            }
        } else {
            infer_affine_bits_group(bg, &weight_key, &weight.shape)?
        };

        QuantSpec {
            mode: QuantMode::Affine,
            bits,
            group_size,
            scale_dtype,
        }
    } else {
        if scales.dtype != Dtype::U8 {
            return Err(WeightsError::UnsupportedDtype {
                key: scales_key,
                dtype: scales.dtype,
            });
        }
        let (mode, bits, group_size) = match bg {
            256 => (QuantMode::Mxfp8, 8u8, 32usize),
            64 => (QuantMode::Nvfp4, 4u8, 16usize),
            _ => {
                return Err(WeightsError::ShapeMismatch {
                    key: weight_key,
                    expected: format!(
                        "FP-block packed_cols*32/num_groups in {{64 (nvfp4), 256 (mxfp8)}}, got {bg}"
                    ),
                    got: weight.shape.clone(),
                });
            }
        };
        if let Some(ModuleQuantOverride::Quantized(ovr)) = module_override
            && (ovr.mode != mode || ovr.bits != bits || ovr.group_size != group_size)
        {
            return Err(WeightsError::Config(format!(
                "config.json override for '{base}' ({ovr:?}) disagrees with safetensors \
                 ({mode:?}, bits={bits}, group_size={group_size})"
            )));
        }
        QuantSpec {
            mode,
            bits,
            group_size,
            scale_dtype: ScaleDtype::U8,
        }
    };

    let cols =
        num_groups
            .checked_mul(spec.group_size)
            .ok_or_else(|| WeightsError::ShapeMismatch {
                key: weight_key.clone(),
                expected: "non-overflowing cols".to_string(),
                got: weight.shape.clone(),
            })?;
    spec.validate_for_cols(cols)
        .map_err(|e| WeightsError::ShapeMismatch {
            key: weight_key.clone(),
            expected: e.to_string(),
            got: weight.shape.clone(),
        })?;
    if spec.packed_cols_u32(cols) != packed_cols {
        return Err(WeightsError::ShapeMismatch {
            key: weight_key,
            expected: format!("packed_cols {}", spec.packed_cols_u32(cols)),
            got: weight.shape.clone(),
        });
    }

    Ok(Some(spec))
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RopeParameters {
    #[serde(default, alias = "type")]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn as_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextBackboneConfig {
    pub model_type: String,
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub rms_norm_eps: Option<f64>,
    #[serde(default, alias = "model_max_length")]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default, alias = "torch_dtype")]
    pub dtype: Option<String>,
    #[serde(default)]
    pub attn_output_gate: Option<bool>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    // Inkling-2 / Inkling-2-Mini looped-MoE fields
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub sliding_window_size: Option<usize>,
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub swa_num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub swa_head_dim: Option<usize>,
    #[serde(default)]
    pub d_rel: Option<usize>,
    #[serde(default)]
    pub rel_extent: Option<usize>,
    #[serde(default)]
    pub log_scaling_n_floor: Option<usize>,
    #[serde(default)]
    pub log_scaling_alpha: Option<f64>,
    #[serde(default)]
    pub sconv_kernel_size: Option<usize>,
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default)]
    pub route_scale: Option<f64>,
    #[serde(default)]
    pub qk_l2_clip_threshold: Option<f64>,
    #[serde(default)]
    pub rel_l2_clip_threshold: Option<f64>,
    #[serde(default)]
    pub n_layers_per_attn_res_block: Option<usize>,
    #[serde(default)]
    pub attn_res_normalize_values: Option<bool>,
    #[serde(default)]
    pub use_value_norm_no_gamma: Option<bool>,
    #[serde(default)]
    pub mlp_gate_softcap: Option<f64>,
    #[serde(default)]
    pub mlp_up_softcap: Option<f64>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub loop_config: Option<LoopConfig>,
}

impl TextBackboneConfig {
    pub fn from_config_json(value: &serde_json::Value) -> Result<Self, WeightsError> {
        // Multimodal checkpoints (e.g., Qwen/Qwen3.5-9B, Inkling-2-Mini) nest text parameters under `text_config`.
        let text_obj = value.get("text_config").unwrap_or(value);
        let mut cfg: Self = serde_json::from_value(text_obj.clone())
            .map_err(|e| WeightsError::Config(format!("failed to parse text config: {e}")))?;

        // Propagate top-level `tie_word_embeddings` and `eos_token_id` if unset in `text_config`.
        if !cfg.tie_word_embeddings
            && let Some(tied) = value.get("tie_word_embeddings").and_then(|v| v.as_bool())
            && text_obj.get("tie_word_embeddings").is_none()
        {
            cfg.tie_word_embeddings = tied;
        }
        if cfg.eos_token_id.is_none()
            && let Some(eos_val) = value.get("eos_token_id")
            && let Ok(parsed_eos) = serde_json::from_value::<EosTokenId>(eos_val.clone())
        {
            cfg.eos_token_id = Some(parsed_eos);
        }

        // Validate Inkling-2 loop_config invariants if present.
        if cfg.is_inkling2() {
            if let Some(loop_cfg) = cfg.loop_config {
                let block = cfg.n_layers_per_attn_res_block();
                if !(0 < loop_cfg.core_start
                    && loop_cfg.core_start < loop_cfg.core_end
                    && loop_cfg.core_end <= cfg.num_hidden_layers
                    && block > 0
                    && loop_cfg.core_start.is_multiple_of(block)
                    && loop_cfg.core_end.is_multiple_of(block)
                    && loop_cfg.num_passes >= 1
                    && loop_cfg.gate_rank >= 1
                    && !loop_cfg.is_varloop)
                {
                    return Err(WeightsError::Config(format!(
                        "unsupported Inkling-2 loop_config: {loop_cfg:?} (layers={}, block={block})",
                        cfg.num_hidden_layers
                    )));
                }
            } else if cfg.model_type == "inkling2_loop_text" || cfg.model_type == "inkling2_loop" {
                return Err(WeightsError::Config(
                    "Inkling-2-Mini (`inkling2_loop_text`) requires loop_config".to_string(),
                ));
            }
        }

        // Fill `layer_types` if omitted.
        if cfg.layer_types.is_empty() {
            if cfg.is_inkling2() {
                cfg.layer_types = (0..cfg.num_hidden_layers)
                    .map(|i| {
                        if cfg.layer_is_sliding(i) {
                            "hybrid_sliding".to_string()
                        } else {
                            "full_attention".to_string()
                        }
                    })
                    .collect();
            } else if let Some(interval) = cfg.full_attention_interval.filter(|&v| v > 0) {
                cfg.layer_types = (0..cfg.num_hidden_layers)
                    .map(|i| {
                        if (i + 1) % interval == 0 {
                            "full_attention".to_string()
                        } else {
                            "linear_attention".to_string()
                        }
                    })
                    .collect();
            } else {
                cfg.layer_types = vec!["full_attention".to_string(); cfg.num_hidden_layers];
            }
        }
        Ok(cfg)
    }

    pub fn is_qwen35(&self) -> bool {
        self.model_type == "qwen3_5_text" || self.model_type == "qwen3_5"
    }

    pub fn is_inkling2(&self) -> bool {
        matches!(
            self.model_type.as_str(),
            "inkling2_loop_text" | "inkling2_text" | "inkling2_loop" | "inkling2"
        )
    }

    pub fn effective_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
            .unwrap_or(self.vocab_size)
            .min(self.vocab_size)
    }

    pub fn n_layers_per_attn_res_block(&self) -> usize {
        self.n_layers_per_attn_res_block.unwrap_or(6)
    }

    pub fn is_block_boundary(&self, layer_idx: usize) -> bool {
        let block = self.n_layers_per_attn_res_block();
        block > 0 && layer_idx.is_multiple_of(block)
    }

    pub fn layer_is_sliding(&self, index: usize) -> bool {
        if let Some(lt) = self.layer_types.get(index) {
            return lt == "hybrid_sliding";
        }
        if let Some(ref local) = self.local_layer_ids {
            return local.contains(&index);
        }
        let block = self.n_layers_per_attn_res_block();
        !(index + 1).is_multiple_of(block)
    }

    pub fn layer_indices(&self) -> Vec<usize> {
        let Some(loop_cfg) = self.loop_config else {
            return (0..self.num_hidden_layers).collect();
        };
        let mut out = Vec::with_capacity(
            self.num_hidden_layers
                + (loop_cfg.core_end - loop_cfg.core_start) * loop_cfg.num_passes.saturating_sub(1),
        );
        out.extend(0..loop_cfg.core_start);
        for _ in 0..loop_cfg.num_passes {
            out.extend(loop_cfg.core_start..loop_cfg.core_end);
        }
        out.extend(loop_cfg.core_end..self.num_hidden_layers);
        out
    }

    pub fn sliding_window_size(&self) -> usize {
        self.sliding_window_size.unwrap_or(1024)
    }

    pub fn swa_num_attention_heads(&self) -> usize {
        self.swa_num_attention_heads
            .unwrap_or(self.num_attention_heads)
    }

    pub fn swa_num_key_value_heads(&self) -> usize {
        self.swa_num_key_value_heads
            .unwrap_or(self.num_key_value_heads)
    }

    pub fn swa_head_dim(&self) -> usize {
        self.swa_head_dim.unwrap_or(self.head_dim)
    }

    pub fn d_rel(&self) -> usize {
        self.d_rel.unwrap_or(16)
    }

    pub fn rel_extent(&self) -> usize {
        self.rel_extent.unwrap_or(1024)
    }

    pub fn sconv_kernel_size(&self) -> usize {
        self.sconv_kernel_size.unwrap_or(4)
    }

    pub fn n_routed_experts(&self) -> usize {
        self.n_routed_experts.unwrap_or(0)
    }

    pub fn num_experts_per_tok(&self) -> usize {
        self.num_experts_per_tok.unwrap_or(8)
    }

    pub fn route_scale_f32(&self) -> f32 {
        self.route_scale.unwrap_or(8.0) as f32
    }

    pub fn qk_l2_clip_threshold_f32(&self) -> f32 {
        self.qk_l2_clip_threshold.unwrap_or(22.627416997969522) as f32
    }

    pub fn rel_l2_clip_threshold_f32(&self) -> f32 {
        self.rel_l2_clip_threshold.unwrap_or(8.0) as f32
    }

    pub fn attn_res_normalize_values(&self) -> bool {
        self.attn_res_normalize_values.unwrap_or(true)
    }

    pub fn use_value_norm_no_gamma(&self) -> bool {
        self.use_value_norm_no_gamma.unwrap_or(true)
    }

    pub fn mlp_gate_softcap_f32(&self) -> f32 {
        self.mlp_gate_softcap.unwrap_or(4.0) as f32
    }

    pub fn mlp_up_softcap_f32(&self) -> f32 {
        self.mlp_up_softcap.unwrap_or(25.0) as f32
    }

    pub fn final_logit_softcapping_f32(&self) -> f32 {
        self.final_logit_softcapping.unwrap_or(30.0) as f32
    }

    pub fn log_scaling_alpha_f32(&self) -> f32 {
        self.log_scaling_alpha.unwrap_or(0.1) as f32
    }

    pub fn rms_norm_eps_f32(&self) -> f32 {
        self.rms_norm_eps.unwrap_or(1e-6) as f32
    }

    pub fn conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim.unwrap_or(4)
    }

    pub fn rope_theta_f32(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(if self.is_qwen35() {
                10_000_000.0
            } else {
                10_000.0
            }) as f32
    }

    pub fn partial_rotary_factor_f64(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(self.partial_rotary_factor)
            .unwrap_or(if self.is_qwen35() { 0.25 } else { 1.0 })
    }

    pub fn rotary_dim(&self) -> usize {
        let raw = ((self.head_dim as f64) * self.partial_rotary_factor_f64()).round() as usize;
        raw - (raw % 2)
    }

    pub fn has_attn_output_gate(&self) -> bool {
        self.attn_output_gate.unwrap_or(self.is_qwen35())
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = self
            .eos_token_id
            .as_ref()
            .map(EosTokenId::as_vec)
            .unwrap_or_default();
        if self.is_qwen35() {
            // Mirror `mlx-vlm` `resolve_qwen_eos_token_id`: always include `<|im_end|>` (248046).
            if !ids.contains(&248046) {
                ids.push(248046);
            }
            if ids.len() == 1 && !ids.contains(&248044) {
                ids.push(248044);
            }
        } else if self.is_inkling2() && ids.is_empty() {
            ids.push(200006);
        }
        ids
    }

    pub fn full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "full_attention")
            .count()
    }

    pub fn linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "linear_attention")
            .count()
    }

    pub fn sliding_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "hybrid_sliding")
            .count()
    }

    pub fn full_attention_visits(&self) -> usize {
        self.layer_indices()
            .into_iter()
            .filter(|&i| !self.layer_is_sliding(i))
            .count()
    }

    pub fn sliding_attention_visits(&self) -> usize {
        self.layer_indices()
            .into_iter()
            .filter(|&i| self.layer_is_sliding(i))
            .count()
    }

    /// BF16 KV cache bytes per token across unbounded full-attention visits/layers.
    pub fn kv_bytes_per_token_bf16(&self) -> usize {
        if self.is_inkling2() {
            self.full_attention_visits() * 2 * self.num_key_value_heads * self.head_dim * 2
        } else {
            self.full_attention_layers() * 2 * self.num_key_value_heads * self.head_dim * 2
        }
    }

    /// Total BF16 KV cache bytes read at `context_tokens` (caps sliding-window visits at `sliding_window_size`).
    pub fn kv_bytes_for_context_bf16(&self, context_tokens: usize) -> usize {
        if self.is_inkling2() {
            let full = self.full_attention_visits()
                * 2
                * self.num_key_value_heads
                * self.head_dim
                * 2
                * context_tokens;
            let swa_ctx = context_tokens.min(self.sliding_window_size());
            let swa = self.sliding_attention_visits()
                * 2
                * self.swa_num_key_value_heads()
                * self.swa_head_dim()
                * 2
                * swa_ctx;
            full + swa
        } else {
            self.kv_bytes_per_token_bf16() * context_tokens
        }
    }

    /// Total FP16 Gated DeltaNet recurrent state bytes across linear-attention layers.
    pub fn deltanet_state_bytes_fp16(&self) -> usize {
        let Some(v_heads) = self.linear_num_value_heads else {
            return 0;
        };
        let Some(k_dim) = self.linear_key_head_dim else {
            return 0;
        };
        let Some(v_dim) = self.linear_value_head_dim else {
            return 0;
        };
        self.linear_attention_layers() * v_heads * k_dim * v_dim * 2
    }
}

/// Metadata for a single tensor inside a memory-mapped safetensors shard.
#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub canonical_key: String,
    pub original_key: String,
    pub shard_idx: usize,
    /// Absolute byte range `(start, end)` within the memory-mapped shard file.
    pub file_byte_range: (usize, usize),
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl TensorEntry {
    /// Raw stored byte length of this tensor inside its shard file.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.file_byte_range.1 - self.file_byte_range.0
    }
}

/// Zero-copy `mmap`-backed Hugging Face / MLX safetensors checkpoint loader.
pub struct ModelWeights {
    pub model_dir: PathBuf,
    pub config: TextBackboneConfig,
    pub quantization: Option<QuantizationConfig>,
    pub is_mlx_quantized: bool,
    shards: Vec<Mmap>,
    tensors: BTreeMap<String, TensorEntry>,
    has_conv1d_weight: bool,
    shift_norm_weights: bool,
}

impl ModelWeights {
    pub fn open(dir: &Path) -> Result<Self, WeightsError> {
        let config_path = dir.join("config.json");
        let config_raw =
            std::fs::read_to_string(&config_path).map_err(|source| WeightsError::Io {
                path: config_path.clone(),
                source,
            })?;
        let config_json: serde_json::Value =
            serde_json::from_str(&config_raw).map_err(|source| WeightsError::Json {
                path: config_path,
                source,
            })?;
        let config = TextBackboneConfig::from_config_json(&config_json)?;
        let quantization = QuantizationConfig::from_config_json(&config_json)?;

        let shard_paths = discover_shards(dir)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = BTreeMap::new();
        let mut has_conv1d_weight = false;
        let mut has_unsanitized_conv1d = false;
        let mut is_mlx_quantized = quantization.is_some();

        for (shard_idx, shard) in shard_paths.iter().enumerate() {
            let file = File::open(shard).map_err(|source| WeightsError::Io {
                path: shard.clone(),
                source,
            })?;
            // SAFETY: Read-only mmap of an immutable safetensors checkpoint file.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|source| WeightsError::Io {
                    path: shard.clone(),
                    source,
                })?
            };
            let (header_size, meta) =
                SafeTensors::read_metadata(&mmap).map_err(|e| WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: e.to_string(),
                })?;
            // Tensor data starts immediately after the 8-byte header length + JSON header.
            let data_base = 8 + header_size;

            for (raw_name, info) in meta.tensors() {
                if let KeyAction::Keep(canonical) = normalize_weight_key(&raw_name) {
                    if canonical.ends_with(".scales") || canonical.ends_with(".biases") {
                        is_mlx_quantized = true;
                    }
                    if canonical.contains("conv1d.weight") {
                        has_conv1d_weight = true;
                        if info.shape.last().copied().unwrap_or(0) != 1 {
                            has_unsanitized_conv1d = true;
                        }
                    }
                    let start = data_base + info.data_offsets.0;
                    let end = data_base + info.data_offsets.1;
                    tensors.insert(
                        canonical.clone(),
                        TensorEntry {
                            canonical_key: canonical,
                            original_key: raw_name.to_string(),
                            shard_idx,
                            file_byte_range: (start, end),
                            dtype: info.dtype,
                            shape: info.shape.clone(),
                        },
                    );
                }
            }
            shards.push(mmap);
        }

        // Mirrors `mlx-vlm/mlx_vlm/models/qwen3_5/qwen3_5.py` `should_shift_norm_weights`.
        let shift_norm_weights = has_unsanitized_conv1d;

        Ok(Self {
            model_dir: dir.to_path_buf(),
            config,
            quantization,
            is_mlx_quantized,
            shards,
            tensors,
            has_conv1d_weight,
            shift_norm_weights,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Raw page-aligned bytes of a memory-mapped shard file (for zero-copy Metal `NoCopy`).
    pub fn shard_bytes(&self, shard_idx: usize) -> &[u8] {
        &self.shards[shard_idx]
    }

    pub fn tensor_entry(&self, canonical_key: &str) -> Result<&TensorEntry, WeightsError> {
        self.tensors
            .get(canonical_key)
            .ok_or_else(|| WeightsError::MissingTensor(canonical_key.to_string()))
    }

    pub fn contains(&self, canonical_key: &str) -> bool {
        self.tensors.contains_key(canonical_key)
    }

    /// Raw stored byte length of a canonical tensor.
    pub fn tensor_byte_len(&self, key: &str) -> Result<usize, WeightsError> {
        Ok(self.tensor_entry(key)?.byte_len())
    }

    /// Exact zero-copy byte slice of a canonical tensor inside its `mmap`ped shard.
    pub fn tensor_bytes(&self, canonical_key: &str) -> Result<&[u8], WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        let (start, end) = entry.file_byte_range;
        Ok(&self.shards[entry.shard_idx][start..end])
    }

    /// Zero-copy raw byte slice of a canonical tensor (`U32`, `BF16`, `F16`, `F32`, `U8`, etc.).
    pub fn tensor_raw_bytes(&self, key: &str) -> Result<&[u8], WeightsError> {
        self.tensor_bytes(key)
    }

    /// Copy raw byte subrange `[byte_offset, byte_offset + dst.len())` of a canonical tensor into `dst`.
    pub fn read_raw_range_into(
        &self,
        key: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let raw = self.tensor_bytes(key)?;
        let end = byte_offset
            .checked_add(dst.len())
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| WeightsError::ShapeMismatch {
                key: key.to_string(),
                expected: format!("raw subrange within {} bytes", raw.len()),
                got: vec![byte_offset, dst.len()],
            })?;
        dst.copy_from_slice(&raw[byte_offset..end]);
        Ok(())
    }

    /// Copy the full raw bytes of a canonical tensor into `dst` (zero conversion).
    pub fn read_raw_tensor_into(&self, key: &str, dst: &mut [u8]) -> Result<(), WeightsError> {
        let expected = self.tensor_byte_len(key)?;
        if dst.len() != expected {
            return Err(WeightsError::ShapeMismatch {
                key: key.to_string(),
                expected: format!("{expected} bytes"),
                got: vec![dst.len()],
            });
        }
        self.read_raw_range_into(key, 0, dst)
    }

    /// Determine the exact MLX quantization spec for a projection/embedding base key
    /// (e.g. `"embed_tokens"`, `"lm_head"`, `"layers.0.mlp.gate_proj"`), using safetensors
    /// ground truth and cross-checking `config.json` overrides. Returns `Ok(None)` if dense.
    pub fn projection_quant_spec(&self, base_key: &str) -> Result<Option<QuantSpec>, WeightsError> {
        infer_projection_quant_spec(&self.tensors, self.quantization.as_ref(), base_key)
    }

    /// Whether the given Qwen3.5 RMSNorm weight needs `+1.0` zero-centered offset.
    /// Applies ONLY to the 5 zero-centered norms (`input_layernorm`, `post_attention_layernorm`,
    /// `norm.weight`, `q_norm`, `k_norm`) — never `linear_attn.norm.weight`.
    pub fn should_add_one_to_norm(&self, canonical_key: &str) -> Result<bool, WeightsError> {
        let is_zero_centered_norm = canonical_key == "norm.weight"
            || canonical_key.ends_with(".input_layernorm.weight")
            || canonical_key.ends_with(".post_attention_layernorm.weight")
            || canonical_key.ends_with(".q_norm.weight")
            || canonical_key.ends_with(".k_norm.weight");
        if !is_zero_centered_norm || !self.config.is_qwen35() {
            return Ok(false);
        }
        if self.has_conv1d_weight {
            // Raw HF checkpoints store conv1d.weight as [C, 1, K] (shift_norm_weights == true),
            // whereas both mlx-vlm and pure-text mlx-lm sanitized checkpoints store [C, K, 1]
            // with +1.0 already baked into norm weights.
            return Ok(self.shift_norm_weights);
        }
        let entry = self.tensor_entry(canonical_key)?;
        Ok(self.shift_norm_weights || !entry.original_key.starts_with("language_model."))
    }

    /// Zero-copy BF16 view when 2-byte aligned (standard for safetensors), else owned copy.
    pub fn tensor_bf16(&self, canonical_key: &str) -> Result<Cow<'_, [bf16]>, WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        if entry.dtype != Dtype::BF16 {
            return Err(WeightsError::UnsupportedDtype {
                key: canonical_key.to_string(),
                dtype: entry.dtype,
            });
        }
        let bytes = self.tensor_bytes(canonical_key)?;
        let count = bytes.len() / 2;
        if (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<bf16>()) {
            // SAFETY: `bf16` is `#[repr(transparent)]` over `u16`, pointer is 2-byte aligned.
            let slice = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<bf16>(), count) };
            Ok(Cow::Borrowed(slice))
        } else {
            let mut out = Vec::with_capacity(count);
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(bf16::from_le_bytes(chunk));
            }
            Ok(Cow::Owned(out))
        }
    }

    /// Decode a small tensor (`F32`, `BF16`, or `F16`) into `Vec<f32>`.
    pub fn tensor_f32_vec(&self, canonical_key: &str) -> Result<Vec<f32>, WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        let bytes = self.tensor_bytes(canonical_key)?;
        match entry.dtype {
            Dtype::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            Dtype::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            Dtype::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect()),
            other => Err(WeightsError::UnsupportedDtype {
                key: canonical_key.to_string(),
                dtype: other,
            }),
        }
    }

    /// Decode a 2D weight tensor into owned `Vec<bf16>` (converting `F32`/`F16` if needed,
    /// e.g. for tiny test fixtures).
    pub fn tensor_as_bf16_vec(&self, canonical_key: &str) -> Result<Vec<bf16>, WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        match entry.dtype {
            Dtype::BF16 => Ok(self.tensor_bf16(canonical_key)?.into_owned()),
            Dtype::F32 | Dtype::F16 => Ok(self
                .tensor_f32_vec(canonical_key)?
                .into_iter()
                .map(bf16::from_f32)
                .collect()),
            other => Err(WeightsError::UnsupportedDtype {
                key: canonical_key.to_string(),
                dtype: other,
            }),
        }
    }
}

/// Zero-cache-pollution streaming safetensors reader (`fcntl(F_NOCACHE, 1)` + `pread`).
///
/// Unlike `mmap` + `StorageModePrivate` copy (which faults 8–18 GB into macOS's file cache
/// *simultaneously* with Metal private buffers and triggers the macOS memory compressor),
/// `DirectCheckpointReader` parses only the tiny JSON shard headers and streams raw tensor
/// bytes straight from NVMe SSD into pre-allocated Metal arena slices with zero OS page-cache
/// duplication.
pub struct DirectCheckpointReader {
    pub model_dir: PathBuf,
    pub config: TextBackboneConfig,
    pub quantization: Option<QuantizationConfig>,
    pub skipped_vision_tensors: usize,
    pub skipped_mtp_tensors: usize,
    pub is_mlx_quantized: bool,
    shard_paths: Vec<PathBuf>,
    shards: Vec<File>,
    tensors: BTreeMap<String, TensorEntry>,
    has_conv1d_weight: bool,
    shift_norm_weights: bool,
}

/// Resolve a model specification that is either a local checkpoint directory or a cached
/// Hugging Face repository ID (`org/repo` -> `$HF_HOME/hub/models--org--repo/snapshots/<ref>`).
pub fn resolve_model_dir(spec: &Path) -> Result<PathBuf, WeightsError> {
    if spec.is_dir() {
        return Ok(spec.to_path_buf());
    }
    let raw = spec.to_string_lossy();
    let parts: Vec<&str> = raw.split('/').collect();
    if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
        let hub_root = std::env::var_os("HF_HOME")
            .map(|h| PathBuf::from(h).join("hub"))
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
            });
        if let Some(hub) = hub_root {
            let repo_dir = hub.join(format!("models--{}--{}", parts[0], parts[1]));
            let snapshots_dir = repo_dir.join("snapshots");
            // Prefer `refs/main` if present and valid.
            let ref_main = repo_dir.join("refs/main");
            if let Ok(rev) = std::fs::read_to_string(&ref_main) {
                let candidate = snapshots_dir.join(rev.trim());
                if candidate.is_dir() {
                    return Ok(candidate);
                }
            }
            // Otherwise pick the first snapshot directory containing `config.json`.
            if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
                let mut candidates: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.join("config.json").is_file())
                    .collect();
                candidates.sort();
                if let Some(found) = candidates.pop() {
                    return Ok(found);
                }
            }
        }
        return Err(WeightsError::Config(format!(
            "model '{raw}' not found locally or in Hugging Face cache (~/.cache/huggingface/hub); \
             download it first with `hf download {raw}` or pass a local snapshot path"
        )));
    }
    Err(WeightsError::Config(format!(
        "checkpoint directory does not exist: {}",
        spec.display()
    )))
}

const MAX_SAFETENSORS_HEADER_BYTES: usize = 100_000_000;

fn checked_num_elements(shape: &[usize], path: &Path, name: &str) -> Result<usize, WeightsError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| WeightsError::SafeTensors {
            path: path.to_path_buf(),
            reason: format!("tensor {name} shape {shape:?} overflows usize"),
        })
}

impl DirectCheckpointReader {
    pub fn open(dir: &Path, no_cache: bool) -> Result<Self, WeightsError> {
        let config_path = dir.join("config.json");
        let config_raw =
            std::fs::read_to_string(&config_path).map_err(|source| WeightsError::Io {
                path: config_path.clone(),
                source,
            })?;
        let config_json: serde_json::Value =
            serde_json::from_str(&config_raw).map_err(|source| WeightsError::Json {
                path: config_path,
                source,
            })?;
        let config = TextBackboneConfig::from_config_json(&config_json)?;
        let quantization = QuantizationConfig::from_config_json(&config_json)?;

        let shard_paths = discover_shards(dir)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = BTreeMap::new();
        let mut has_conv1d_weight = false;
        let mut has_unsanitized_conv1d = false;
        let mut skipped_vision_tensors = 0usize;
        let mut skipped_mtp_tensors = 0usize;
        let mut is_mlx_quantized = quantization.is_some();

        for (shard_idx, shard) in shard_paths.iter().enumerate() {
            let mut file = File::open(shard).map_err(|source| WeightsError::Io {
                path: shard.clone(),
                source,
            })?;
            let file_len_u64 = file
                .metadata()
                .map_err(|source| WeightsError::Io {
                    path: shard.clone(),
                    source,
                })?
                .len();
            let file_len =
                usize::try_from(file_len_u64).map_err(|_| WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: format!("file size {file_len_u64} exceeds usize"),
                })?;
            // Read ONLY the 8-byte header length + JSON header (typically < 100 KB; zero body mmap!).
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|source| WeightsError::Io {
                    path: shard.clone(),
                    source,
                })?;
            let header_len_u64 = u64::from_le_bytes(len_buf);
            let header_len =
                usize::try_from(header_len_u64).map_err(|_| WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: format!("header_len {header_len_u64} exceeds usize"),
                })?;
            if header_len > MAX_SAFETENSORS_HEADER_BYTES {
                return Err(WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: format!(
                        "header_len {header_len} exceeds max allowed {MAX_SAFETENSORS_HEADER_BYTES} bytes"
                    ),
                });
            }
            let data_base = 8usize
                .checked_add(header_len)
                .filter(|&end| end <= file_len)
                .ok_or_else(|| WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: format!("header_len {header_len} exceeds file size {file_len}"),
                })?;
            let mut header_json = vec![0u8; header_len];
            file.read_exact(&mut header_json)
                .map_err(|source| WeightsError::Io {
                    path: shard.clone(),
                    source,
                })?;

            #[derive(Deserialize)]
            struct RawTensorHeader {
                dtype: Dtype,
                shape: Vec<usize>,
                data_offsets: (usize, usize),
            }

            let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_json)
                .map_err(|e| WeightsError::SafeTensors {
                    path: shard.clone(),
                    reason: format!("invalid safetensors header JSON: {e}"),
                })?;

            for (raw_name, val) in raw_map {
                if raw_name == "__metadata__" {
                    continue;
                }
                let info: RawTensorHeader =
                    serde_json::from_value(val).map_err(|e| WeightsError::SafeTensors {
                        path: shard.clone(),
                        reason: format!("invalid tensor header for {raw_name}: {e}"),
                    })?;
                match normalize_weight_key(&raw_name) {
                    KeyAction::Skip(SkipReason::Vision) => {
                        skipped_vision_tensors += 1;
                    }
                    KeyAction::Skip(SkipReason::MtpDraft) => {
                        skipped_mtp_tensors += 1;
                    }
                    KeyAction::Keep(canonical) => {
                        if canonical.ends_with(".scales") || canonical.ends_with(".biases") {
                            is_mlx_quantized = true;
                        }
                        if canonical.contains("conv1d.weight") {
                            has_conv1d_weight = true;
                            if info.shape.last().copied().unwrap_or(0) != 1 {
                                has_unsanitized_conv1d = true;
                            }
                        }
                        let start =
                            data_base.checked_add(info.data_offsets.0).ok_or_else(|| {
                                WeightsError::SafeTensors {
                                    path: shard.clone(),
                                    reason: format!("tensor {raw_name} start offset overflow"),
                                }
                            })?;
                        let end = data_base.checked_add(info.data_offsets.1).ok_or_else(|| {
                            WeightsError::SafeTensors {
                                path: shard.clone(),
                                reason: format!("tensor {raw_name} end offset overflow"),
                            }
                        })?;
                        if end < start || end > file_len {
                            return Err(WeightsError::SafeTensors {
                                path: shard.clone(),
                                reason: format!(
                                    "tensor {raw_name} range [{start}, {end}) out of file bounds {file_len}"
                                ),
                            });
                        }
                        let elems = checked_num_elements(&info.shape, shard, &raw_name)?;
                        let expected_bits =
                            elems.checked_mul(info.dtype.bitsize()).ok_or_else(|| {
                                WeightsError::SafeTensors {
                                    path: shard.clone(),
                                    reason: format!("tensor {raw_name} bit length overflow"),
                                }
                            })?;
                        let expected_bytes = expected_bits.div_ceil(8);
                        let actual_bytes = end - start;
                        if actual_bytes != expected_bytes {
                            return Err(WeightsError::SafeTensors {
                                path: shard.clone(),
                                reason: format!(
                                    "tensor {raw_name} byte length mismatch: range has {actual_bytes} B, shape {:?} x {:?} expects {expected_bytes} B",
                                    info.shape, info.dtype
                                ),
                            });
                        }
                        tensors.insert(
                            canonical.clone(),
                            TensorEntry {
                                canonical_key: canonical,
                                original_key: raw_name,
                                shard_idx,
                                file_byte_range: (start, end),
                                dtype: info.dtype,
                                shape: info.shape,
                            },
                        );
                    }
                }
            }

            if no_cache {
                #[cfg(target_os = "macos")]
                {
                    unsafe extern "C" {
                        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                    }
                    const F_NOCACHE: i32 = 48;
                    // SAFETY: `F_NOCACHE` takes a single `c_int` argument (1 = disable OS page cache).
                    unsafe {
                        let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
                    }
                }
            }

            shards.push(file);
        }

        Ok(Self {
            model_dir: dir.to_path_buf(),
            config,
            quantization,
            skipped_vision_tensors,
            skipped_mtp_tensors,
            is_mlx_quantized,
            shard_paths,
            shards,
            tensors,
            has_conv1d_weight,
            shift_norm_weights: has_unsanitized_conv1d,
        })
    }

    pub fn mmap_shard(&self, shard_idx: usize) -> Result<Mmap, WeightsError> {
        let path = self
            .shard_paths
            .get(shard_idx)
            .ok_or_else(|| WeightsError::Config(format!("invalid shard index {shard_idx}")))?;
        let file = File::open(path).map_err(|source| WeightsError::Io {
            path: path.clone(),
            source,
        })?;
        // SAFETY: Read-only mmap of an immutable safetensors checkpoint shard.
        unsafe {
            Mmap::map(&file).map_err(|source| WeightsError::Io {
                path: path.clone(),
                source,
            })
        }
    }

    pub fn tensor_entry(&self, canonical_key: &str) -> Result<&TensorEntry, WeightsError> {
        self.tensors
            .get(canonical_key)
            .ok_or_else(|| WeightsError::MissingTensor(canonical_key.to_string()))
    }

    pub fn contains(&self, canonical_key: &str) -> bool {
        self.tensors.contains_key(canonical_key)
    }

    /// Raw stored byte length of a canonical tensor on disk.
    pub fn tensor_byte_len(&self, key: &str) -> Result<usize, WeightsError> {
        Ok(self.tensor_entry(key)?.byte_len())
    }

    /// Determine the exact MLX quantization spec for a projection/embedding base key
    /// (e.g. `"embed_tokens"`, `"lm_head"`, `"layers.0.mlp.gate_proj"`), using safetensors
    /// ground truth and cross-checking `config.json` overrides. Returns `Ok(None)` if dense.
    pub fn projection_quant_spec(&self, base_key: &str) -> Result<Option<QuantSpec>, WeightsError> {
        infer_projection_quant_spec(&self.tensors, self.quantization.as_ref(), base_key)
    }

    /// Number of bytes this tensor occupies once stored as BF16 (`num_elements * 2`).
    pub fn tensor_bf16_byte_len(&self, canonical_key: &str) -> Result<usize, WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        let elems = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| WeightsError::ShapeMismatch {
                key: canonical_key.to_string(),
                expected: "non-overflowing shape".into(),
                got: entry.shape.clone(),
            })?;
        elems
            .checked_mul(2)
            .ok_or_else(|| WeightsError::ShapeMismatch {
                key: canonical_key.to_string(),
                expected: "non-overflowing bf16 byte length".into(),
                got: entry.shape.clone(),
            })
    }

    pub fn should_add_one_to_norm(&self, canonical_key: &str) -> Result<bool, WeightsError> {
        let is_zero_centered_norm = canonical_key == "norm.weight"
            || canonical_key.ends_with(".input_layernorm.weight")
            || canonical_key.ends_with(".post_attention_layernorm.weight")
            || canonical_key.ends_with(".q_norm.weight")
            || canonical_key.ends_with(".k_norm.weight");
        if !is_zero_centered_norm || !self.config.is_qwen35() {
            return Ok(false);
        }
        if self.has_conv1d_weight {
            return Ok(self.shift_norm_weights);
        }
        let entry = self.tensor_entry(canonical_key)?;
        Ok(self.shift_norm_weights || !entry.original_key.starts_with("language_model."))
    }

    /// Thread-safe zero-conversion `pread` of raw tensor byte subrange
    /// `[byte_offset, byte_offset + dst.len())` via the `F_NOCACHE` shard descriptor.
    pub fn read_raw_range_into(
        &self,
        key: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let entry = self.tensor_entry(key)?;
        let (start, end) = entry.file_byte_range;
        let total = end - start;
        if byte_offset.checked_add(dst.len()).is_none_or(|e| e > total) {
            return Err(WeightsError::ShapeMismatch {
                key: key.to_string(),
                expected: format!("raw subrange within {total} bytes"),
                got: vec![byte_offset, dst.len()],
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let file_off =
            start
                .checked_add(byte_offset)
                .ok_or_else(|| WeightsError::ShapeMismatch {
                    key: key.to_string(),
                    expected: "non-overflowing file offset".to_string(),
                    got: vec![byte_offset, dst.len()],
                })?;
        self.shards[entry.shard_idx]
            .read_exact_at(dst, file_off as u64)
            .map_err(|source| WeightsError::Io {
                path: self.shard_paths[entry.shard_idx].clone(),
                source,
            })
    }

    /// Thread-safe zero-conversion `pread` of an entire raw tensor (`U32` weights, `BF16`/`F16`/`F32`/`U8` scales/biases) into `dst`.
    pub fn read_raw_tensor_into(&self, key: &str, dst: &mut [u8]) -> Result<(), WeightsError> {
        let expected = self.tensor_byte_len(key)?;
        if dst.len() != expected {
            return Err(WeightsError::ShapeMismatch {
                key: key.to_string(),
                expected: format!("{expected} bytes"),
                got: vec![dst.len()],
            });
        }
        self.read_raw_range_into(key, 0, dst)
    }

    /// Thread-safe `pread` of a raw tensor directly into `dst`.
    pub fn read_raw_into(&self, canonical_key: &str, dst: &mut [u8]) -> Result<(), WeightsError> {
        self.read_raw_tensor_into(canonical_key, dst)
    }

    /// Thread-safe streaming direct read of a BF16 byte subrange `[bf16_byte_offset, bf16_byte_offset + dst.len())`
    /// into `dst` (converts F32/F16 in bounded 4 MiB chunks without allocating the whole tensor).
    pub fn read_as_bf16_range_into(
        &self,
        canonical_key: &str,
        bf16_byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        let total_bf16_bytes = self.tensor_bf16_byte_len(canonical_key)?;
        let end_bf16 =
            bf16_byte_offset
                .checked_add(dst.len())
                .ok_or_else(|| WeightsError::ShapeMismatch {
                    key: canonical_key.to_string(),
                    expected: format!("<= {total_bf16_bytes} bytes"),
                    got: vec![dst.len()],
                })?;
        if !bf16_byte_offset.is_multiple_of(2)
            || !dst.len().is_multiple_of(2)
            || end_bf16 > total_bf16_bytes
        {
            return Err(WeightsError::ShapeMismatch {
                key: canonical_key.to_string(),
                expected: format!("even BF16 subrange within {total_bf16_bytes} bytes"),
                got: vec![bf16_byte_offset, dst.len()],
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let elem_start = bf16_byte_offset / 2;
        let elem_count = dst.len() / 2;
        let (file_start, _) = entry.file_byte_range;
        let file = &self.shards[entry.shard_idx];
        let shard_path = &self.shard_paths[entry.shard_idx];
        match entry.dtype {
            Dtype::BF16 => file
                .read_exact_at(dst, (file_start + bf16_byte_offset) as u64)
                .map_err(|source| WeightsError::Io {
                    path: shard_path.clone(),
                    source,
                }),
            Dtype::F32 => {
                const CHUNK_ELEMS: usize = 1024 * 1024; // 4 MiB raw F32 chunk
                let mut raw = vec![0u8; CHUNK_ELEMS.min(elem_count) * 4];
                let mut done = 0usize;
                while done < elem_count {
                    let n = (elem_count - done).min(CHUNK_ELEMS);
                    let src_off = (file_start + (elem_start + done) * 4) as u64;
                    let raw_slice = &mut raw[..n * 4];
                    file.read_exact_at(raw_slice, src_off)
                        .map_err(|source| WeightsError::Io {
                            path: shard_path.clone(),
                            source,
                        })?;
                    let dst_chunk = &mut dst[done * 2..(done + n) * 2];
                    for (slot, src4) in dst_chunk
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(raw_slice.as_chunks::<4>().0)
                    {
                        *slot = bf16::from_f32(f32::from_le_bytes(*src4)).to_le_bytes();
                    }
                    done += n;
                }
                Ok(())
            }
            Dtype::F16 => {
                const CHUNK_ELEMS: usize = 2 * 1024 * 1024; // 4 MiB raw F16 chunk
                let mut raw = vec![0u8; CHUNK_ELEMS.min(elem_count) * 2];
                let mut done = 0usize;
                while done < elem_count {
                    let n = (elem_count - done).min(CHUNK_ELEMS);
                    let src_off = (file_start + (elem_start + done) * 2) as u64;
                    let raw_slice = &mut raw[..n * 2];
                    file.read_exact_at(raw_slice, src_off)
                        .map_err(|source| WeightsError::Io {
                            path: shard_path.clone(),
                            source,
                        })?;
                    let dst_chunk = &mut dst[done * 2..(done + n) * 2];
                    for (slot, src2) in dst_chunk
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(raw_slice.as_chunks::<2>().0)
                    {
                        *slot = bf16::from_f32(f16::from_le_bytes(*src2).to_f32()).to_le_bytes();
                    }
                    done += n;
                }
                Ok(())
            }
            other => Err(WeightsError::UnsupportedDtype {
                key: canonical_key.to_string(),
                dtype: other,
            }),
        }
    }

    /// Thread-safe direct read of a BF16 tensor into `dst` (converts F32/F16 in bounded chunks if needed).
    pub fn read_as_bf16_into(
        &self,
        canonical_key: &str,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let expected = self.tensor_bf16_byte_len(canonical_key)?;
        if dst.len() != expected {
            return Err(WeightsError::ShapeMismatch {
                key: canonical_key.to_string(),
                expected: format!("{expected} bytes"),
                got: vec![dst.len()],
            });
        }
        self.read_as_bf16_range_into(canonical_key, 0, dst)
    }

    /// Thread-safe direct read of a small tensor (`F32`, `BF16`, or `F16`) into `Vec<f32>`.
    pub fn read_f32_vec(&self, canonical_key: &str) -> Result<Vec<f32>, WeightsError> {
        let entry = self.tensor_entry(canonical_key)?;
        let (start, end) = entry.file_byte_range;
        let mut raw = vec![0u8; end - start];
        self.read_raw_into(canonical_key, &mut raw)?;
        match entry.dtype {
            Dtype::F32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            Dtype::BF16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            Dtype::F16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect()),
            other => Err(WeightsError::UnsupportedDtype {
                key: canonical_key.to_string(),
                dtype: other,
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ComponentStats {
    pub tensors: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckpointReport {
    pub model_dir: PathBuf,
    pub config: TextBackboneConfig,
    pub shard_count: usize,
    pub kept_tensors: usize,
    pub skipped_vision_tensors: usize,
    pub skipped_mtp_tensors: usize,
    pub total_stored_bytes: u64,
    pub decode_read_bytes: u64,
    pub is_quantized: bool,
    pub quantized_projections: usize,
    pub quantization_modes: BTreeMap<String, usize>,
    pub quant_weight_bytes: u64,
    pub quant_scales_bytes: u64,
    pub quant_biases_bytes: u64,
    pub dtypes: BTreeMap<String, usize>,
    pub components: BTreeMap<String, ComponentStats>,
    pub missing_expected_keys: Vec<String>,
    pub kv_bytes_per_token_bf16: usize,
    pub deltanet_state_bytes_fp16: usize,
}

/// Alias for [`CheckpointReport`].
pub type CheckpointSummary = CheckpointReport;

impl CheckpointReport {
    pub fn decode_ceiling_tok_s(&self, bandwidth_gb_s: f64, context_tokens: usize) -> f64 {
        let kv_bytes = self.config.kv_bytes_for_context_bf16(context_tokens) as f64;
        let read_gb = (self.decode_read_bytes as f64 + kv_bytes) / 1e9;
        if read_gb <= 0.0 {
            0.0
        } else {
            bandwidth_gb_s / read_gb
        }
    }
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

fn classify_component(canonical_key: &str) -> &'static str {
    if canonical_key.starts_with("embed_tokens") {
        "embed_tokens"
    } else if canonical_key.starts_with("lm_head") {
        "lm_head"
    } else if canonical_key.contains(".controllers.") {
        "controllers"
    } else if canonical_key.contains(".mlp.switch_mlp.") {
        "moe_experts"
    } else if canonical_key.contains(".mlp.") {
        "mlp"
    } else if canonical_key.contains(".linear_attn.") {
        "linear_attn"
    } else if canonical_key.contains(".self_attn.") {
        "self_attn"
    } else {
        "norms_other"
    }
}

fn expected_inkling2_core_keys(cfg: &TextBackboneConfig) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    keys.insert("embed_tokens.weight".to_string());
    keys.insert("embed_norm.weight".to_string());
    keys.insert("final_input.query".to_string());
    keys.insert("norm.weight".to_string());
    keys.insert("lm_head.weight".to_string());
    if cfg.loop_config.is_some() {
        keys.insert("message_queries".to_string());
    }
    for idx in 0..cfg.num_hidden_layers {
        let p = format!("layers.{idx}");
        let is_sliding = cfg.layer_is_sliding(idx);
        if idx > 0 {
            keys.insert(format!("{p}.attention_input.query"));
        }
        keys.insert(format!("{p}.mlp_input.query"));
        keys.insert(format!("{p}.post_attention_layernorm.weight"));
        keys.insert(format!("{p}.attn_sconv.conv.weight"));
        keys.insert(format!("{p}.mlp_sconv.conv.weight"));
        if is_sliding {
            keys.insert(format!("{p}.input_layernorm.weight"));
            keys.insert(format!("{p}.self_attn.k_sconv.conv.weight"));
            keys.insert(format!("{p}.self_attn.v_sconv.conv.weight"));
        } else {
            keys.insert(format!("{p}.q_input_layernorm.weight"));
            keys.insert(format!("{p}.k_input_layernorm.weight"));
            keys.insert(format!("{p}.v_input_layernorm.weight"));
            keys.insert(format!("{p}.self_attn.k_sconv.static_weight"));
            keys.insert(format!("{p}.self_attn.k_sconv.weight_proj.weight"));
            keys.insert(format!("{p}.self_attn.v_sconv.static_weight"));
            keys.insert(format!("{p}.self_attn.v_sconv.weight_proj.weight"));
        }
        for sfx in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.r_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.sink_proj.weight",
            "self_attn.q_scale",
            "self_attn.rel_scale",
            "self_attn.rel_proj",
            "mlp.gate_weight",
            "mlp.e_score_correction_bias",
            "mlp.switch_mlp.gate_proj.weight",
            "mlp.switch_mlp.up_proj.weight",
            "mlp.switch_mlp.down_proj.weight",
        ] {
            keys.insert(format!("{p}.{sfx}"));
        }
        if let Some(loop_cfg) = cfg.loop_config
            && idx >= loop_cfg.core_start
            && idx < loop_cfg.core_end
        {
            for name in ["attn", "k", "v", "mlp"] {
                keys.insert(format!("{p}.controllers.{name}.down_weight"));
                keys.insert(format!("{p}.controllers.{name}.forget_weight"));
                keys.insert(format!("{p}.controllers.{name}.gain_weight"));
            }
        }
    }
    keys
}

/// Compute exact per-token active decode-read bytes for Inkling-2 (48 looped visits, top-k MoE,
/// controllers active only on passes 1..num_passes, unpadded `lm_head`, 1-row `embed_tokens`).
pub fn inkling2_active_decode_bytes(
    cfg: &TextBackboneConfig,
    tensors: &BTreeMap<String, TensorEntry>,
) -> u64 {
    let n_experts = cfg.n_routed_experts().max(1) as u64;
    let top_k = cfg.num_experts_per_tok().min(n_experts as usize) as u64;
    let vocab = cfg.vocab_size.max(1) as u64;
    let eff_vocab = cfg.effective_vocab_size() as u64;
    let num_passes = cfg.loop_config.map_or(1, |l| l.num_passes) as u64;
    let active_ctrl_passes = num_passes.saturating_sub(1);

    let mut total = 0u64;
    for (key, entry) in tensors {
        let b = entry.byte_len() as u64;
        if key.starts_with("embed_tokens.") {
            // Single row gathered per decode step.
            total += b / vocab;
        } else if key.starts_with("lm_head.") {
            total += (b * eff_vocab) / vocab;
        } else if key == "message_queries" {
            total += b * active_ctrl_passes;
        } else if let Some(rest) = key.strip_prefix("layers.") {
            let Some((li_str, sub)) = rest.split_once('.') else {
                total += b;
                continue;
            };
            let Ok(li) = li_str.parse::<usize>() else {
                total += b;
                continue;
            };
            let in_core = cfg
                .loop_config
                .is_some_and(|l| li >= l.core_start && li < l.core_end);
            let visits = if in_core { num_passes } else { 1 };
            if sub.starts_with("controllers.") {
                total += b * active_ctrl_passes;
            } else if sub.starts_with("mlp.switch_mlp.") {
                total += ((b * top_k) / n_experts) * visits;
            } else {
                total += b * visits;
            }
        } else {
            total += b;
        }
    }
    total
}

fn expected_qwen35_core_keys(cfg: &TextBackboneConfig) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    keys.insert("embed_tokens.weight".to_string());
    keys.insert("norm.weight".to_string());
    if !cfg.tie_word_embeddings {
        keys.insert("lm_head.weight".to_string());
    }
    for (idx, layer_type) in cfg.layer_types.iter().enumerate() {
        let p = format!("layers.{idx}");
        keys.insert(format!("{p}.input_layernorm.weight"));
        keys.insert(format!("{p}.post_attention_layernorm.weight"));
        keys.insert(format!("{p}.mlp.gate_proj.weight"));
        keys.insert(format!("{p}.mlp.up_proj.weight"));
        keys.insert(format!("{p}.mlp.down_proj.weight"));
        if layer_type == "linear_attention" {
            for sfx in [
                "linear_attn.A_log",
                "linear_attn.conv1d.weight",
                "linear_attn.dt_bias",
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ] {
                keys.insert(format!("{p}.{sfx}"));
            }
        } else {
            for sfx in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                keys.insert(format!("{p}.{sfx}"));
            }
        }
    }
    keys
}

/// Inspect a local HF/MLX checkpoint directory zero-copy (reads headers only).
pub fn inspect_checkpoint(dir: &Path) -> Result<CheckpointReport, WeightsError> {
    let config_path = dir.join("config.json");
    let config_raw = std::fs::read_to_string(&config_path).map_err(|source| WeightsError::Io {
        path: config_path.clone(),
        source,
    })?;
    let config_json: serde_json::Value =
        serde_json::from_str(&config_raw).map_err(|source| WeightsError::Json {
            path: config_path,
            source,
        })?;
    let config = TextBackboneConfig::from_config_json(&config_json)?;
    let quantization = QuantizationConfig::from_config_json(&config_json)?;

    let shards = discover_shards(dir)?;
    let mut kept_keys = BTreeSet::new();
    let mut tensors = BTreeMap::new();
    let mut kept_tensors = 0usize;
    let mut skipped_vision_tensors = 0usize;
    let mut skipped_mtp_tensors = 0usize;
    let mut total_stored_bytes = 0u64;
    let mut embed_bytes = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut components: BTreeMap<String, ComponentStats> = BTreeMap::new();

    for (shard_idx, shard) in shards.iter().enumerate() {
        let file = File::open(shard).map_err(|source| WeightsError::Io {
            path: shard.clone(),
            source,
        })?;
        // SAFETY: Read-only mmap of an immutable safetensors checkpoint file.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| WeightsError::Io {
                path: shard.clone(),
                source,
            })?
        };
        let (header_size, meta) =
            SafeTensors::read_metadata(&mmap).map_err(|e| WeightsError::SafeTensors {
                path: shard.clone(),
                reason: e.to_string(),
            })?;
        let data_base = 8 + header_size;

        for (raw_name, info) in meta.tensors() {
            match normalize_weight_key(&raw_name) {
                KeyAction::Skip(SkipReason::Vision) => skipped_vision_tensors += 1,
                KeyAction::Skip(SkipReason::MtpDraft) => skipped_mtp_tensors += 1,
                KeyAction::Keep(canonical) => {
                    let nbytes = (info.data_offsets.1 - info.data_offsets.0) as u64;
                    kept_tensors += 1;
                    total_stored_bytes += nbytes;
                    let comp_name = classify_component(&canonical);
                    if comp_name == "embed_tokens" {
                        embed_bytes += nbytes;
                    }
                    let entry = components
                        .entry(comp_name.to_string())
                        .or_insert(ComponentStats {
                            tensors: 0,
                            bytes: 0,
                        });
                    entry.tensors += 1;
                    entry.bytes += nbytes;
                    *dtypes.entry(format!("{:?}", info.dtype)).or_insert(0) += 1;
                    kept_keys.insert(canonical.clone());
                    tensors.insert(
                        canonical.clone(),
                        TensorEntry {
                            canonical_key: canonical,
                            original_key: raw_name.to_string(),
                            shard_idx,
                            file_byte_range: (
                                data_base + info.data_offsets.0,
                                data_base + info.data_offsets.1,
                            ),
                            dtype: info.dtype,
                            shape: info.shape.clone(),
                        },
                    );
                }
            }
        }
    }

    // Validate & summarize quantized projections across all shards (weight + scales + biases).
    let mut quantized_projections = 0usize;
    let mut quantization_modes: BTreeMap<String, usize> = BTreeMap::new();
    let mut quant_weight_bytes = 0u64;
    let mut quant_scales_bytes = 0u64;
    let mut quant_biases_bytes = 0u64;
    let mut checked_bases = BTreeSet::new();
    for (key, entry) in &tensors {
        let base = key
            .strip_suffix(".scales")
            .or_else(|| key.strip_suffix(".biases"))
            .or_else(|| {
                (entry.dtype == Dtype::U32)
                    .then(|| key.strip_suffix(".weight"))
                    .flatten()
            });
        let Some(base) = base else {
            continue;
        };
        if !checked_bases.insert(base.to_string()) {
            continue;
        }
        if let Some(spec) = infer_projection_quant_spec(&tensors, quantization.as_ref(), base)? {
            quantized_projections += 1;
            *quantization_modes.entry(spec.short_name()).or_insert(0) += 1;
            quant_weight_bytes += tensors[&format!("{base}.weight")].byte_len() as u64;
            quant_scales_bytes += tensors[&format!("{base}.scales")].byte_len() as u64;
            if let Some(bias_entry) = tensors.get(&format!("{base}.biases")) {
                quant_biases_bytes += bias_entry.byte_len() as u64;
            }
        }
    }
    let is_quantized = quantized_projections > 0;

    let missing_expected_keys = if config.is_qwen35() {
        expected_qwen35_core_keys(&config)
            .difference(&kept_keys)
            .cloned()
            .collect()
    } else if config.is_inkling2() {
        expected_inkling2_core_keys(&config)
            .difference(&kept_keys)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };

    // For Inkling-2, decode reads 48 looped layer visits with top-k active MoE experts and
    // active controllers only on passes 1..num_passes. For dense Qwen3.5, tied embeddings are
    // scanned as `lm_head` while untied `embed_tokens` is row-gathered only.
    let decode_read_bytes = if config.is_inkling2() {
        inkling2_active_decode_bytes(&config, &tensors)
    } else if config.tie_word_embeddings {
        total_stored_bytes
    } else {
        total_stored_bytes.saturating_sub(embed_bytes)
    };

    Ok(CheckpointReport {
        model_dir: dir.to_path_buf(),
        kv_bytes_per_token_bf16: config.kv_bytes_per_token_bf16(),
        deltanet_state_bytes_fp16: config.deltanet_state_bytes_fp16(),
        config,
        shard_count: shards.len(),
        kept_tensors,
        skipped_vision_tensors,
        skipped_mtp_tensors,
        total_stored_bytes,
        decode_read_bytes,
        is_quantized,
        quantized_projections,
        quantization_modes,
        quant_weight_bytes,
        quant_scales_bytes,
        quant_biases_bytes,
        dtypes,
        components,
        missing_expected_keys,
    })
}

fn discover_shards(dir: &Path) -> Result<Vec<PathBuf>, WeightsError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path).map_err(|source| WeightsError::Io {
            path: index_path.clone(),
            source,
        })?;
        let idx: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|source| WeightsError::Json {
                path: index_path,
                source,
            })?;
        let unique: BTreeSet<String> = idx.weight_map.into_values().collect();
        return Ok(unique.into_iter().map(|name| dir.join(name)).collect());
    }

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|source| WeightsError::Io {
            path: dir.to_path_buf(),
            source,
        })?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(WeightsError::NoWeights(dir.to_path_buf()));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;

    #[test]
    fn key_normalizer_is_idempotent_and_strips_vlm_and_mtp() {
        for raw in [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.linear_attn.in_proj_qkv.weight",
        ] {
            let first = normalize_weight_key(raw);
            let KeyAction::Keep(k1) = first else {
                panic!("expected Keep for {raw}");
            };
            assert_eq!(k1, "layers.0.linear_attn.in_proj_qkv.weight");
            assert_eq!(normalize_weight_key(&k1), KeyAction::Keep(k1));
        }

        assert_eq!(
            normalize_weight_key("model.visual.patch_embed.proj.weight"),
            KeyAction::Skip(SkipReason::Vision)
        );
        assert_eq!(
            normalize_weight_key("vision_tower.blocks.0.attn.weight"),
            KeyAction::Skip(SkipReason::Vision)
        );
        assert_eq!(
            normalize_weight_key("mtp.layers.0.weight"),
            KeyAction::Skip(SkipReason::MtpDraft)
        );
    }

    #[test]
    fn inspect_and_open_checkpoint_strips_vlm_and_reads_tensors() {
        let tmp = std::env::temp_dir().join(format!("merlin_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let cfg = serde_json::json!({
            "model_type": "qwen3_5_text",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        });
        std::fs::write(tmp.join("config.json"), cfg.to_string()).unwrap();

        let parsed = TextBackboneConfig::from_config_json(&cfg).unwrap();
        assert_eq!(parsed.rotary_dim(), 2);
        assert_eq!(parsed.rope_theta_f32(), 10_000_000.0);

        let expected = expected_qwen35_core_keys(&parsed);
        let dummy_vals: Vec<bf16> = (0..16).map(|i| bf16::from_f32(i as f32 * 0.25)).collect();
        let dummy_bytes: Vec<u8> = dummy_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut tensors: HashMap<String, TensorView<'_>> = HashMap::new();
        for key in &expected {
            let raw_name = if key == "lm_head.weight" {
                key.clone()
            } else {
                format!("model.language_model.{key}")
            };
            let shape = if key.contains("conv1d.weight") {
                vec![4, 1, 4]
            } else {
                vec![4, 4]
            };
            tensors.insert(
                raw_name,
                TensorView::new(Dtype::BF16, shape, &dummy_bytes).unwrap(),
            );
        }
        tensors.insert(
            "model.visual.patch_embed.proj.weight".to_string(),
            TensorView::new(Dtype::BF16, vec![4, 4], &dummy_bytes).unwrap(),
        );
        tensors.insert(
            "mtp.layers.0.weight".to_string(),
            TensorView::new(Dtype::BF16, vec![4, 4], &dummy_bytes).unwrap(),
        );

        safetensors::serialize_to_file(&tensors, None, &tmp.join("model.safetensors")).unwrap();

        let report = inspect_checkpoint(&tmp).unwrap();
        assert_eq!(report.kept_tensors, expected.len());
        assert_eq!(report.skipped_vision_tensors, 1);
        assert_eq!(report.skipped_mtp_tensors, 1);
        assert!(
            report.missing_expected_keys.is_empty(),
            "missing: {:?}",
            report.missing_expected_keys
        );
        assert_eq!(report.decode_read_bytes, report.total_stored_bytes - 32);

        let weights = ModelWeights::open(&tmp).unwrap();
        assert!(weights.should_add_one_to_norm("norm.weight").unwrap());
        assert!(
            weights
                .should_add_one_to_norm("layers.0.input_layernorm.weight")
                .unwrap()
        );
        assert!(
            !weights
                .should_add_one_to_norm("layers.0.linear_attn.norm.weight")
                .unwrap()
        );
        let loaded = weights.tensor_f32_vec("norm.weight").unwrap();
        assert_eq!(loaded.len(), 16);
        assert!((loaded[4] - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct TempCheckpoint {
        dir: PathBuf,
    }

    impl TempCheckpoint {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("merlin_weights_test_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }
    }

    impl Drop for TempCheckpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn base_test_config_json(
        tie_word_embeddings: bool,
        quant_key: Option<(&str, serde_json::Value)>,
    ) -> serde_json::Value {
        let mut cfg = serde_json::json!({
            "model_type": "qwen3_5_text",
            "vocab_size": 8,
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "layer_types": ["full_attention"],
            "tie_word_embeddings": tie_word_embeddings,
        });
        if let Some((k, v)) = quant_key {
            cfg.as_object_mut().unwrap().insert(k.to_string(), v);
        }
        cfg
    }

    fn scale_dtype_to_safetensors(dt: ScaleDtype) -> Dtype {
        match dt {
            ScaleDtype::Bf16 => Dtype::BF16,
            ScaleDtype::F16 => Dtype::F16,
            ScaleDtype::F32 => Dtype::F32,
            ScaleDtype::U8 => Dtype::U8,
        }
    }

    fn make_quant_tensors_bytes(
        rows: usize,
        cols: usize,
        spec: QuantSpec,
        seed: u8,
    ) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>) {
        let w_len = rows * spec.weight_row_bytes(cols);
        let s_len = rows * spec.scales_row_bytes(cols);
        let b_len = rows * spec.biases_row_bytes(cols);
        let w: Vec<u8> = (0..w_len)
            .map(|i| ((i * 29 + seed as usize * 7 + 3) % 0x68) as u8)
            .collect();
        let s: Vec<u8> = match spec.scale_dtype {
            ScaleDtype::U8 => (0..s_len)
                .map(|i| match spec.mode {
                    QuantMode::Mxfp8 => (125 + (i % 5)) as u8,
                    QuantMode::Nvfp4 => (0x34 + (i % 8)) as u8,
                    QuantMode::Affine => unreachable!(),
                })
                .collect(),
            ScaleDtype::Bf16 => (0..rows * spec.groups_per_row(cols))
                .flat_map(|i| bf16::from_f32(if i % 2 == 0 { 0.25 } else { -0.5 }).to_le_bytes())
                .collect(),
            ScaleDtype::F16 => (0..rows * spec.groups_per_row(cols))
                .flat_map(|i| f16::from_f32(if i % 2 == 0 { 0.125 } else { -0.25 }).to_le_bytes())
                .collect(),
            ScaleDtype::F32 => (0..rows * spec.groups_per_row(cols))
                .flat_map(|i| (if i % 2 == 0 { 0.0625f32 } else { -0.125f32 }).to_le_bytes())
                .collect(),
        };
        let b = if spec.has_biases() {
            let vals: Vec<u8> = match spec.scale_dtype {
                ScaleDtype::Bf16 => (0..rows * spec.groups_per_row(cols))
                    .flat_map(|i| bf16::from_f32((i as f32) * 0.25 - 1.0).to_le_bytes())
                    .collect(),
                ScaleDtype::F16 => (0..rows * spec.groups_per_row(cols))
                    .flat_map(|i| f16::from_f32((i as f32) * 0.25 - 1.0).to_le_bytes())
                    .collect(),
                ScaleDtype::F32 => (0..rows * spec.groups_per_row(cols))
                    .flat_map(|i| ((i as f32) * 0.25 - 1.0).to_le_bytes())
                    .collect(),
                ScaleDtype::U8 => unreachable!(),
            };
            assert_eq!(vals.len(), b_len);
            Some(vals)
        } else {
            None
        };
        (w, s, b)
    }

    #[test]
    fn parse_quantization_config_defaults_fallback_and_overrides() {
        // Primary `quantization` with mixed-4-8 overrides using all prefix styles + `false` + vision skip
        let cfg_primary = serde_json::json!({
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.embed_tokens": { "bits": 8, "group_size": 64 },
                "model.layers.0.mlp.down_proj": { "bits": 6 },
                "layers.0.self_attn.q_proj": { "mode": "mxfp8" },
                "language_model.lm_head": false,
                "vision_tower.blocks.0.attn": false
            }
        });
        let q = QuantizationConfig::from_config_json(&cfg_primary)
            .unwrap()
            .unwrap();
        assert_eq!(
            q.default,
            QuantParams {
                mode: QuantMode::Affine,
                bits: 4,
                group_size: 64
            }
        );
        // Vision key skipped
        assert!(!q.overrides.contains_key("vision_tower.blocks.0.attn"));
        // All prefix lookup forms match canonical override
        assert_eq!(
            q.resolve_module("embed_tokens"),
            Some(QuantParams {
                mode: QuantMode::Affine,
                bits: 8,
                group_size: 64
            })
        );
        assert_eq!(
            q.resolve_module("language_model.embed_tokens"),
            q.resolve_module("model.embed_tokens")
        );
        assert_eq!(
            q.resolve_module("layers.0.mlp.down_proj"),
            Some(QuantParams {
                mode: QuantMode::Affine,
                bits: 6,
                group_size: 64
            })
        );
        assert_eq!(
            q.resolve_module("layers.0.self_attn.q_proj"),
            Some(QuantParams {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32
            })
        );
        assert_eq!(q.resolve_module("lm_head"), None);
        assert_eq!(q.resolve_module("language_model.lm_head"), None);
        assert_eq!(q.resolve_module("layers.0.mlp.gate_proj"), Some(q.default));

        // Fallback to `quantization_config` when `quantization` is null or omitted
        let cfg_fallback = serde_json::json!({
            "quantization": null,
            "quantization_config": {
                "mode": "nvfp4",
                "bits": 4,
                "group_size": 16
            }
        });
        let q2 = QuantizationConfig::from_config_json(&cfg_fallback)
            .unwrap()
            .unwrap();
        assert_eq!(
            q2.default,
            QuantParams {
                mode: QuantMode::Nvfp4,
                bits: 4,
                group_size: 16
            }
        );

        // Non-MLX HF quantization_config rejected cleanly
        let cfg_gptq = serde_json::json!({
            "quantization_config": { "quant_method": "gptq", "bits": 4 }
        });
        assert!(QuantizationConfig::from_config_json(&cfg_gptq).is_err());
    }

    #[test]
    fn synthetic_uniform_quantized_checkpoints_all_5_formats() {
        let formats = [
            (
                "affine4",
                QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 4,
                    group_size: 64,
                    scale_dtype: ScaleDtype::Bf16,
                },
                serde_json::json!({"mode": "affine", "bits": 4, "group_size": 64}),
            ),
            (
                "affine6",
                QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 6,
                    group_size: 64,
                    scale_dtype: ScaleDtype::F16,
                },
                serde_json::json!({"mode": "affine", "bits": 6, "group_size": 64}),
            ),
            (
                "affine8_g32",
                QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 8,
                    group_size: 32,
                    scale_dtype: ScaleDtype::F32,
                },
                // Specifically disambiguates (bits=8, g=32) from (bits=4, g=64) which share bg=256!
                serde_json::json!({"mode": "affine", "bits": 8, "group_size": 32}),
            ),
            (
                "mxfp8",
                QuantSpec {
                    mode: QuantMode::Mxfp8,
                    bits: 8,
                    group_size: 32,
                    scale_dtype: ScaleDtype::U8,
                },
                serde_json::json!({"mode": "mxfp8", "bits": 8, "group_size": 32}),
            ),
            (
                "nvfp4",
                QuantSpec {
                    mode: QuantMode::Nvfp4,
                    bits: 4,
                    group_size: 16,
                    scale_dtype: ScaleDtype::U8,
                },
                serde_json::json!({"mode": "nvfp4", "bits": 4, "group_size": 16}),
            ),
        ];

        for (tag, spec, q_json) in formats {
            let ckpt = TempCheckpoint::new(tag);
            let cfg = base_test_config_json(false, Some(("quantization", q_json)));
            std::fs::write(ckpt.dir.join("config.json"), cfg.to_string()).unwrap();

            let rows = 4usize;
            let cols = 128usize;
            let packed_cols = spec.packed_cols_u32(cols);
            let num_groups = spec.groups_per_row(cols);
            let s_dtype = scale_dtype_to_safetensors(spec.scale_dtype);

            let (emb_w, emb_s, emb_b) = make_quant_tensors_bytes(8, cols, spec, 1);
            let (proj_w, proj_s, proj_b) = make_quant_tensors_bytes(rows, cols, spec, 2);
            let norm_bytes: Vec<u8> = (0..cols)
                .flat_map(|_| bf16::from_f32(1.0).to_le_bytes())
                .collect();

            let mut tensors: HashMap<String, TensorView<'_>> = HashMap::new();
            tensors.insert(
                "language_model.model.embed_tokens.weight".to_string(),
                TensorView::new(Dtype::U32, vec![8, packed_cols], &emb_w).unwrap(),
            );
            tensors.insert(
                "language_model.model.embed_tokens.scales".to_string(),
                TensorView::new(s_dtype, vec![8, num_groups], &emb_s).unwrap(),
            );
            if let Some(ref b) = emb_b {
                tensors.insert(
                    "language_model.model.embed_tokens.biases".to_string(),
                    TensorView::new(s_dtype, vec![8, num_groups], b).unwrap(),
                );
            }
            tensors.insert(
                "language_model.model.layers.0.mlp.gate_proj.weight".to_string(),
                TensorView::new(Dtype::U32, vec![rows, packed_cols], &proj_w).unwrap(),
            );
            tensors.insert(
                "language_model.model.layers.0.mlp.gate_proj.scales".to_string(),
                TensorView::new(s_dtype, vec![rows, num_groups], &proj_s).unwrap(),
            );
            if let Some(ref b) = proj_b {
                tensors.insert(
                    "language_model.model.layers.0.mlp.gate_proj.biases".to_string(),
                    TensorView::new(s_dtype, vec![rows, num_groups], b).unwrap(),
                );
            }
            tensors.insert(
                "language_model.model.norm.weight".to_string(),
                TensorView::new(Dtype::BF16, vec![cols], &norm_bytes).unwrap(),
            );

            safetensors::serialize_to_file(&tensors, None, &ckpt.dir.join("model.safetensors"))
                .unwrap();

            // 1. Inspect checkpoint & verify byte budgets (weight + scales + biases)
            let summary: CheckpointSummary = inspect_checkpoint(&ckpt.dir).unwrap();
            assert!(summary.is_quantized, "{tag}");
            assert_eq!(summary.quantized_projections, 2, "{tag}");
            assert_eq!(
                summary.quantization_modes.get(&spec.short_name()),
                Some(&2),
                "{tag}"
            );
            let exp_q_w = (emb_w.len() + proj_w.len()) as u64;
            let exp_q_s = (emb_s.len() + proj_s.len()) as u64;
            let exp_q_b =
                (emb_b.as_ref().map_or(0, Vec::len) + proj_b.as_ref().map_or(0, Vec::len)) as u64;
            assert_eq!(summary.quant_weight_bytes, exp_q_w, "{tag}");
            assert_eq!(summary.quant_scales_bytes, exp_q_s, "{tag}");
            assert_eq!(summary.quant_biases_bytes, exp_q_b, "{tag}");
            let emb_total = (emb_w.len() + emb_s.len() + emb_b.as_ref().map_or(0, Vec::len)) as u64;
            assert_eq!(
                summary.total_stored_bytes,
                exp_q_w + exp_q_s + exp_q_b + norm_bytes.len() as u64,
                "{tag}"
            );
            assert_eq!(
                summary.decode_read_bytes,
                summary.total_stored_bytes - emb_total,
                "{tag}"
            );

            // 2. Verify ModelWeights (mmap) & DirectCheckpointReader (F_NOCACHE pread)
            let mw = ModelWeights::open(&ckpt.dir).unwrap();
            let dr = DirectCheckpointReader::open(&ckpt.dir, true).unwrap();
            assert!(mw.is_mlx_quantized);
            assert!(dr.is_mlx_quantized);

            for base in ["embed_tokens", "layers.0.mlp.gate_proj"] {
                assert_eq!(
                    mw.projection_quant_spec(base).unwrap(),
                    Some(spec),
                    "{tag}:{base}"
                );
                assert_eq!(
                    dr.projection_quant_spec(base).unwrap(),
                    Some(spec),
                    "{tag}:{base}"
                );
            }
            assert_eq!(mw.projection_quant_spec("norm").unwrap(), None);
            assert_eq!(dr.projection_quant_spec("norm").unwrap(), None);

            // Raw zero-conversion reads match exact bytes + subrange reads work
            assert_eq!(
                mw.tensor_raw_bytes("layers.0.mlp.gate_proj.weight")
                    .unwrap(),
                &proj_w[..]
            );
            assert_eq!(
                mw.tensor_raw_bytes("layers.0.mlp.gate_proj.scales")
                    .unwrap(),
                &proj_s[..]
            );

            let mut dr_w = vec![0u8; proj_w.len()];
            let mut dr_s = vec![0u8; proj_s.len()];
            dr.read_raw_tensor_into("layers.0.mlp.gate_proj.weight", &mut dr_w)
                .unwrap();
            dr.read_raw_tensor_into("layers.0.mlp.gate_proj.scales", &mut dr_s)
                .unwrap();
            assert_eq!(dr_w, proj_w);
            assert_eq!(dr_s, proj_s);

            // Subrange read (row 2 only) via both ModelWeights and DirectCheckpointReader
            let row_bytes = spec.weight_row_bytes(cols);
            let mut sub_mw = vec![0u8; row_bytes];
            let mut sub_dr = vec![0u8; row_bytes];
            mw.read_raw_range_into("layers.0.mlp.gate_proj.weight", row_bytes * 2, &mut sub_mw)
                .unwrap();
            dr.read_raw_range_into("layers.0.mlp.gate_proj.weight", row_bytes * 2, &mut sub_dr)
                .unwrap();
            assert_eq!(sub_mw, &proj_w[row_bytes * 2..row_bytes * 3]);
            assert_eq!(sub_dr, &proj_w[row_bytes * 2..row_bytes * 3]);

            // Out-of-bounds subrange rejected
            assert!(
                dr.read_raw_range_into(
                    "layers.0.mlp.gate_proj.weight",
                    proj_w.len() - 4,
                    &mut [0u8; 8]
                )
                .is_err()
            );

            // End-to-end dequantize + linear check with merlin-ops
            let mut dr_b = proj_b.as_ref().map(|b| vec![0u8; b.len()]);
            if let Some(ref mut buf) = dr_b {
                dr.read_raw_tensor_into("layers.0.mlp.gate_proj.biases", buf)
                    .unwrap();
            }
            let x = vec![0.5f32; cols];
            let y = merlin_ops::linear_quantized_f64(
                &x,
                rows,
                cols,
                1,
                spec,
                &dr_w,
                &dr_s,
                dr_b.as_deref(),
            )
            .unwrap();
            assert_eq!(y.len(), rows);
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn synthetic_mixed_4_8_and_dense_overrides_and_validation_errors() {
        let ckpt = TempCheckpoint::new("mixed_4_8");
        let q_json = serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.embed_tokens": { "bits": 8, "group_size": 64 },
            "model.layers.0.mlp.down_proj": { "bits": 6, "group_size": 64 },
            "layers.0.self_attn.v_proj": { "mode": "nvfp4" },
            "lm_head": false
        });
        let cfg = base_test_config_json(false, Some(("quantization_config", q_json)));
        std::fs::write(ckpt.dir.join("config.json"), cfg.to_string()).unwrap();

        let cols = 128usize;
        let spec_a4 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let spec_a6 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 6,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let spec_a8 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 8,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        let spec_nv4 = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };

        let (emb_w, emb_s, emb_b) = make_quant_tensors_bytes(8, cols, spec_a8, 1);
        let (gate_w, gate_s, gate_b) = make_quant_tensors_bytes(4, cols, spec_a4, 2);
        let (down_w, down_s, down_b) = make_quant_tensors_bytes(4, cols, spec_a6, 3);
        let (v_w, v_s, _) = make_quant_tensors_bytes(4, cols, spec_nv4, 4);
        let lm_head_bf16: Vec<u8> = (0..8 * cols)
            .flat_map(|_| bf16::from_f32(0.1).to_le_bytes())
            .collect();
        // Unannotated dense layer (no `false` in config, no `.scales` in safetensors)
        let q_proj_bf16: Vec<u8> = (0..4 * cols)
            .flat_map(|_| bf16::from_f32(0.2).to_le_bytes())
            .collect();

        let mut tensors: HashMap<String, TensorView<'_>> = HashMap::new();
        tensors.insert(
            "model.embed_tokens.weight".into(),
            TensorView::new(Dtype::U32, vec![8, spec_a8.packed_cols_u32(cols)], &emb_w).unwrap(),
        );
        tensors.insert(
            "model.embed_tokens.scales".into(),
            TensorView::new(Dtype::BF16, vec![8, spec_a8.groups_per_row(cols)], &emb_s).unwrap(),
        );
        tensors.insert(
            "model.embed_tokens.biases".into(),
            TensorView::new(
                Dtype::BF16,
                vec![8, spec_a8.groups_per_row(cols)],
                emb_b.as_ref().unwrap(),
            )
            .unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.gate_proj.weight".into(),
            TensorView::new(Dtype::U32, vec![4, spec_a4.packed_cols_u32(cols)], &gate_w).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.gate_proj.scales".into(),
            TensorView::new(Dtype::BF16, vec![4, spec_a4.groups_per_row(cols)], &gate_s).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.gate_proj.biases".into(),
            TensorView::new(
                Dtype::BF16,
                vec![4, spec_a4.groups_per_row(cols)],
                gate_b.as_ref().unwrap(),
            )
            .unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            TensorView::new(Dtype::U32, vec![4, spec_a6.packed_cols_u32(cols)], &down_w).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.down_proj.scales".into(),
            TensorView::new(Dtype::BF16, vec![4, spec_a6.groups_per_row(cols)], &down_s).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.down_proj.biases".into(),
            TensorView::new(
                Dtype::BF16,
                vec![4, spec_a6.groups_per_row(cols)],
                down_b.as_ref().unwrap(),
            )
            .unwrap(),
        );
        tensors.insert(
            "model.layers.0.self_attn.v_proj.weight".into(),
            TensorView::new(Dtype::U32, vec![4, spec_nv4.packed_cols_u32(cols)], &v_w).unwrap(),
        );
        tensors.insert(
            "model.layers.0.self_attn.v_proj.scales".into(),
            TensorView::new(Dtype::U8, vec![4, spec_nv4.groups_per_row(cols)], &v_s).unwrap(),
        );
        tensors.insert(
            "lm_head.weight".into(),
            TensorView::new(Dtype::BF16, vec![8, cols], &lm_head_bf16).unwrap(),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            TensorView::new(Dtype::BF16, vec![4, cols], &q_proj_bf16).unwrap(),
        );

        safetensors::serialize_to_file(&tensors, None, &ckpt.dir.join("model.safetensors"))
            .unwrap();

        let report = inspect_checkpoint(&ckpt.dir).unwrap();
        assert!(report.is_quantized);
        assert_eq!(report.quantized_projections, 4);
        assert_eq!(
            report.quantization_modes.get("affine-8bit-g64-bf16"),
            Some(&1)
        );
        assert_eq!(
            report.quantization_modes.get("affine-4bit-g64-bf16"),
            Some(&1)
        );
        assert_eq!(
            report.quantization_modes.get("affine-6bit-g64-bf16"),
            Some(&1)
        );
        assert_eq!(report.quantization_modes.get("nvfp4-g16"), Some(&1));

        let mw = ModelWeights::open(&ckpt.dir).unwrap();
        let dr = DirectCheckpointReader::open(&ckpt.dir, true).unwrap();
        for (base, expected) in [
            ("embed_tokens", Some(spec_a8)),
            ("layers.0.mlp.gate_proj", Some(spec_a4)),
            ("layers.0.mlp.down_proj", Some(spec_a6)),
            ("layers.0.self_attn.v_proj", Some(spec_nv4)),
            ("lm_head", None),
            ("layers.0.self_attn.q_proj", None),
        ] {
            assert_eq!(
                mw.projection_quant_spec(base).unwrap(),
                expected,
                "mw:{base}"
            );
            assert_eq!(
                dr.projection_quant_spec(base).unwrap(),
                expected,
                "dr:{base}"
            );
        }

        // Cross-check failure: explicit `false` override when `.scales` exists must error!
        let bad_ckpt = TempCheckpoint::new("mixed_conflict");
        let bad_cfg = base_test_config_json(
            false,
            Some((
                "quantization",
                serde_json::json!({
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "layers.0.mlp.gate_proj": false
                }),
            )),
        );
        std::fs::write(bad_ckpt.dir.join("config.json"), bad_cfg.to_string()).unwrap();
        let mut bad_tensors: HashMap<String, TensorView<'_>> = HashMap::new();
        bad_tensors.insert(
            "model.layers.0.mlp.gate_proj.weight".into(),
            TensorView::new(Dtype::U32, vec![4, spec_a4.packed_cols_u32(cols)], &gate_w).unwrap(),
        );
        bad_tensors.insert(
            "model.layers.0.mlp.gate_proj.scales".into(),
            TensorView::new(Dtype::BF16, vec![4, spec_a4.groups_per_row(cols)], &gate_s).unwrap(),
        );
        bad_tensors.insert(
            "model.layers.0.mlp.gate_proj.biases".into(),
            TensorView::new(
                Dtype::BF16,
                vec![4, spec_a4.groups_per_row(cols)],
                gate_b.as_ref().unwrap(),
            )
            .unwrap(),
        );
        safetensors::serialize_to_file(&bad_tensors, None, &bad_ckpt.dir.join("model.safetensors"))
            .unwrap();
        let bad_dr = DirectCheckpointReader::open(&bad_ckpt.dir, true).unwrap();
        assert!(
            bad_dr
                .projection_quant_spec("layers.0.mlp.gate_proj")
                .is_err()
        );
        assert!(inspect_checkpoint(&bad_ckpt.dir).is_err());
    }

    #[test]
    fn inkling2_config_loop_schedule_and_keys() {
        let cfg_json = serde_json::json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "swa_num_attention_heads": 24,
                "swa_num_key_value_heads": 8,
                "swa_head_dim": 128,
                "sliding_window_size": 1024,
                "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
                "d_rel": 16,
                "rel_extent": 1024,
                "log_scaling_n_floor": 1024,
                "log_scaling_alpha": 0.1,
                "sconv_kernel_size": 4,
                "intermediate_size": 1152,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "route_scale": 8.0,
                "n_layers_per_attn_res_block": 6,
                "attn_res_normalize_values": true,
                "use_value_norm_no_gamma": true,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "final_logit_softcapping": 30.0,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        });
        let parsed: TextBackboneConfig =
            serde_json::from_value(cfg_json["text_config"].clone()).unwrap();
        assert!(parsed.is_inkling2());
        assert_eq!(parsed.effective_vocab_size(), 200_058);
        let visits = parsed.layer_indices();
        assert_eq!(visits.len(), 48);
        assert_eq!(&visits[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&visits[6..18], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&visits[18..30], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&visits[30..42], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&visits[42..48], &[18, 19, 20, 21, 22, 23]);
        let n_sliding = visits
            .iter()
            .filter(|&&l| parsed.layer_is_sliding(l))
            .count();
        let n_full = visits.len() - n_sliding;
        assert_eq!((n_sliding, n_full), (40, 8));
        assert!(parsed.layer_is_sliding(0));
        assert!(!parsed.layer_is_sliding(5));
        assert!(!parsed.layer_is_sliding(11));
        assert!(!parsed.layer_is_sliding(17));
        assert!(!parsed.layer_is_sliding(23));

        // 4K context KV: 40 sliding visits capped at 1024 + 8 full visits at 4096.
        let kv_4k = parsed.kv_bytes_for_context_bf16(4096);
        let expected_kv_4k = (40usize * 1024 + 8usize * 4096) * 2 * 8 * 128 * 2;
        assert_eq!(kv_4k, expected_kv_4k);

        let keys = expected_inkling2_core_keys(&parsed);
        assert!(keys.contains("embed_tokens.weight"));
        assert!(keys.contains("embed_norm.weight"));
        assert!(keys.contains("message_queries"));
        assert!(keys.contains("final_input.query"));
        assert!(keys.contains("layers.6.controllers.attn.down_weight"));
        assert!(!keys.contains("layers.0.attention_input.query"));
        assert!(keys.contains("layers.5.self_attn.k_sconv.weight_proj.weight"));
        assert!(keys.contains("layers.0.self_attn.k_sconv.conv.weight"));
    }
}
