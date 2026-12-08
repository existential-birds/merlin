//! Architecture-dispatching Metal model and session wrappers (`Qwen3.5` and `Inkling-2-Mini`).

use std::path::Path;
use std::sync::Arc;

use merlin_metal::mlp_head::LmHeadResult;
use merlin_metal::{GpuTiming, MetalContext};
use merlin_ops::SamplingParams;
use merlin_weights::{DirectCheckpointReader, TextBackboneConfig};

use crate::chat::{ChatMessage, format_inkling2_chat, format_qwen35_chat};
use crate::cpu::ModelError;
use crate::inkling2_metal::{Inkling2MetalModel, Inkling2MetalSession};
use crate::metal_engine::{
    GdnPrecision, KvPrecision, Qwen35MetalModel, Qwen35MetalSession, WeightPrecision,
    WeightStorageMode,
};

/// Unified resident Metal model supporting both `Qwen3.5` hybrid GDN/attention checkpoints
/// and `Inkling-2-Mini` looped-MoE checkpoints.
pub enum MerlinMetalModel {
    Qwen35(Qwen35MetalModel),
    Inkling2(Inkling2MetalModel),
}

/// Unified stateful single-stream (`c1`) Metal inference session.
pub enum MerlinMetalSession {
    Qwen35(Qwen35MetalSession),
    Inkling2(Inkling2MetalSession),
}

impl MerlinMetalModel {
    /// Inspect `config.json` in `dir` and load either `Inkling2MetalModel` or `Qwen35MetalModel`.
    pub fn load_dir_with_precision(
        ctx: Arc<MetalContext>,
        dir: impl AsRef<Path>,
        storage_mode: WeightStorageMode,
        no_cache: bool,
        requested_precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        let dir_ref = dir.as_ref();
        let probe = DirectCheckpointReader::open(dir_ref, no_cache)?;
        if probe.config.is_inkling2() {
            if requested_precision == WeightPrecision::Bf12 {
                return Err(ModelError::Config(
                    "--bf12 is only supported on dense Qwen3.5 checkpoints (Inkling-2-Mini uses native quantized weights)".into(),
                ));
            }
            drop(probe);
            let m =
                Inkling2MetalModel::load_dir_with_options(ctx, dir_ref, storage_mode, no_cache)?;
            Ok(Self::Inkling2(m))
        } else {
            drop(probe);
            let m = Qwen35MetalModel::load_dir_with_precision(
                ctx,
                dir_ref,
                storage_mode,
                no_cache,
                requested_precision,
            )?;
            Ok(Self::Qwen35(m))
        }
    }

    pub fn config(&self) -> &TextBackboneConfig {
        match self {
            Self::Qwen35(m) => &m.config,
            Self::Inkling2(m) => &m.config,
        }
    }

    pub fn weight_precision(&self) -> WeightPrecision {
        match self {
            Self::Qwen35(m) => m.weight_precision,
            Self::Inkling2(m) => {
                if m.quant_summary.is_some() {
                    WeightPrecision::Quantized
                } else {
                    WeightPrecision::Bf16
                }
            }
        }
    }

    pub fn quant_summary(&self) -> Option<&str> {
        match self {
            Self::Qwen35(m) => m.quant_summary.as_deref(),
            Self::Inkling2(m) => m.quant_summary.as_deref(),
        }
    }

    pub fn slab_weight_bytes(&self) -> u64 {
        match self {
            Self::Qwen35(m) => m.slab_weight_bytes,
            Self::Inkling2(m) => m.slab_weight_bytes,
        }
    }

    pub fn physical_decode_bytes(&self) -> u64 {
        match self {
            Self::Qwen35(m) => m.physical_decode_bytes,
            Self::Inkling2(m) => m.physical_decode_bytes,
        }
    }

    pub fn full_logit_physical_decode_bytes(&self) -> u64 {
        match self {
            Self::Qwen35(m) => m.full_logit_physical_decode_bytes,
            Self::Inkling2(m) => m.physical_decode_bytes,
        }
    }

    pub fn decode_weight_bytes(&self) -> u64 {
        match self {
            Self::Qwen35(m) => m.decode_weight_bytes,
            Self::Inkling2(m) => m.decode_weight_bytes,
        }
    }

    pub fn bf12_max_row_rel_l2(&self) -> f64 {
        match self {
            Self::Qwen35(m) => m.bf12_max_row_rel_l2,
            Self::Inkling2(_) => 0.0,
        }
    }

    /// Format chat messages using the checkpoint's native chat template.
    pub fn format_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> String {
        match self {
            Self::Qwen35(_) => format_qwen35_chat(messages, add_generation_prompt, enable_thinking),
            Self::Inkling2(_) => format_inkling2_chat(messages, enable_thinking),
        }
    }

    pub fn new_session_with_gdn(
        &self,
        max_seq: usize,
        prefill_chunk: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
    ) -> Result<MerlinMetalSession, ModelError> {
        match self {
            Self::Qwen35(m) => Ok(MerlinMetalSession::Qwen35(m.new_session_with_gdn(
                max_seq,
                prefill_chunk,
                kv_precision,
                gdn_precision,
            )?)),
            Self::Inkling2(m) => Ok(MerlinMetalSession::Inkling2(
                m.new_session(max_seq, kv_precision)?,
            )),
        }
    }
}

impl MerlinMetalSession {
    pub fn position(&self) -> usize {
        match self {
            Self::Qwen35(s) => s.position,
            Self::Inkling2(s) => s.position,
        }
    }

    pub fn cs_survivor_stats(&self) -> Option<(f64, u32, u64)> {
        match self {
            Self::Qwen35(s) => s.cs_survivor_stats(),
            Self::Inkling2(_) => None,
        }
    }

    pub fn reset(&mut self, model: &MerlinMetalModel) -> Result<(), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => s.reset(m),
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => s.reset(m),
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn prefill_greedy(
        &mut self,
        model: &MerlinMetalModel,
        tokens: &[u32],
    ) -> Result<(LmHeadResult, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => s.prefill_greedy(m, tokens),
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => s.prefill_greedy(m, tokens),
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn prefill_sampled(
        &mut self,
        model: &MerlinMetalModel,
        tokens: &[u32],
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => {
                s.prefill_sampled(m, tokens, recent_unique_tokens, params)
            }
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => {
                s.prefill_sampled(m, tokens, recent_unique_tokens, params)
            }
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn forward_logits(
        &mut self,
        model: &MerlinMetalModel,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => s.forward_logits(m, tokens),
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => s.forward_logits(m, tokens),
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn decode_greedy_step(
        &mut self,
        model: &MerlinMetalModel,
        token_id: u32,
    ) -> Result<(LmHeadResult, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => s.decode_greedy_step(m, token_id),
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => s.decode_greedy_step(m, token_id),
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn decode_greedy_chained(
        &mut self,
        model: &MerlinMetalModel,
        first_token_id: u32,
        steps: usize,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => {
                s.decode_greedy_chained(m, first_token_id, steps)
            }
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => {
                s.decode_greedy_chained(m, first_token_id, steps)
            }
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn decode_sampled_step(
        &mut self,
        model: &MerlinMetalModel,
        token_id: u32,
        recent_unique_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => {
                s.decode_sampled_step(m, token_id, recent_unique_tokens, params)
            }
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => {
                s.decode_sampled_step(m, token_id, recent_unique_tokens, params)
            }
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }

    pub fn decode_stochastic_chained(
        &mut self,
        model: &MerlinMetalModel,
        first_token_id: u32,
        steps: usize,
        base_params: &SamplingParams,
    ) -> Result<(Vec<u32>, GpuTiming), ModelError> {
        match (self, model) {
            (Self::Qwen35(s), MerlinMetalModel::Qwen35(m)) => {
                s.decode_stochastic_chained(m, first_token_id, steps, base_params)
            }
            (Self::Inkling2(s), MerlinMetalModel::Inkling2(m)) => {
                s.decode_stochastic_chained(m, first_token_id, steps, base_params)
            }
            _ => Err(ModelError::Config(
                "session/model architecture mismatch".into(),
            )),
        }
    }
}
