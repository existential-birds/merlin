//! Apple Silicon Metal Qwen3.5 inference engine implementing [`InferenceEngine`].

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use merlin_metal::MetalContext;
use merlin_model::{
    GdnPrecision, KvPrecision, MerlinMetalModel, MerlinMetalSession, MerlinTokenizer,
    Qwen35MetalModel, WeightPrecision, WeightStorageMode,
};
use merlin_ops::SamplingParams;

use crate::engine::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, InferenceEngine, LogprobsInput,
    LogprobsOutput, LogprobsRequest, StreamStopBuffer, compute_position_logprobs,
};

const DEFAULT_PREFILL_CHUNK: usize = 128;

/// Single-owner Apple Silicon Metal inference engine supporting both `Qwen3.5` and
/// `Inkling-2-Mini` checkpoints via [`MerlinMetalModel`] and [`MerlinMetalSession`].
pub struct MetalQwen35Engine {
    model: MerlinMetalModel,
    session: MerlinMetalSession,
    tokenizer: Option<MerlinTokenizer>,
    model_id: String,
    eos_token_ids: Vec<u32>,
    max_seq: usize,
    chain: usize,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MetalQwen35Engine>();
};

impl MetalQwen35Engine {
    /// Load a `Qwen3.5` or `Inkling-2-Mini` checkpoint directory onto Metal.
    #[allow(clippy::too_many_arguments)]
    pub fn from_model_dir(
        dir: &Path,
        model_id: String,
        max_seq: usize,
        chain: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
        storage_mode: WeightStorageMode,
        weight_precision: WeightPrecision,
        no_cache: bool,
    ) -> Result<Self, EngineError> {
        let ctx = Arc::new(MetalContext::new()?);
        let model = MerlinMetalModel::load_dir_with_precision(
            ctx,
            dir,
            storage_mode,
            no_cache,
            weight_precision,
        )?;
        let tokenizer = if dir.join("tokenizer.json").is_file() {
            Some(MerlinTokenizer::from_model_dir(dir)?)
        } else {
            None
        };
        Self::new_merlin(
            model,
            tokenizer,
            model_id,
            max_seq,
            chain,
            kv_precision,
            gdn_precision,
        )
    }

    /// Construct a Metal engine from an already-loaded [`Qwen35MetalModel`] and optional tokenizer.
    pub fn new(
        model: Qwen35MetalModel,
        tokenizer: Option<MerlinTokenizer>,
        model_id: String,
        max_seq: usize,
        chain: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
    ) -> Result<Self, EngineError> {
        Self::new_merlin(
            MerlinMetalModel::Qwen35(model),
            tokenizer,
            model_id,
            max_seq,
            chain,
            kv_precision,
            gdn_precision,
        )
    }

    /// Construct a Metal engine from an already-loaded [`MerlinMetalModel`] and optional tokenizer.
    pub fn new_merlin(
        model: MerlinMetalModel,
        tokenizer: Option<MerlinTokenizer>,
        model_id: String,
        max_seq: usize,
        chain: usize,
        kv_precision: KvPrecision,
        gdn_precision: GdnPrecision,
    ) -> Result<Self, EngineError> {
        if max_seq == 0 {
            return Err(EngineError::InvalidRequest(
                "max_seq must be >= 1".to_string(),
            ));
        }
        let prefill_chunk = DEFAULT_PREFILL_CHUNK.min(max_seq);
        let session =
            model.new_session_with_gdn(max_seq, prefill_chunk, kv_precision, gdn_precision)?;
        let eos_token_ids = model.config().eos_token_ids();
        Ok(Self {
            model,
            session,
            tokenizer,
            model_id,
            eos_token_ids,
            max_seq,
            chain: chain.clamp(1, 32),
        })
    }

    /// Borrow the underlying resident Metal model (for telemetry / precision inspection).
    pub fn model(&self) -> &MerlinMetalModel {
        &self.model
    }

    fn require_tokenizer(&self) -> Result<&MerlinTokenizer, EngineError> {
        self.tokenizer.as_ref().ok_or_else(|| {
            EngineError::TokenizerUnavailable(
                "tokenizer.json was not loaded for this model".to_string(),
            )
        })
    }

    fn validate_token_ids(&self, token_ids: &[u32]) -> Result<(), EngineError> {
        let vocab = self.model.config().effective_vocab_size();
        for &tok in token_ids {
            if (tok as usize) >= vocab {
                return Err(EngineError::InvalidRequest(format!(
                    "token id {tok} out of range for effective_vocab_size {vocab}"
                )));
            }
        }
        Ok(())
    }
}

impl InferenceEngine for MetalQwen35Engine {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerateOutput, EngineError> {
        if req.messages.is_empty() {
            return Err(EngineError::InvalidRequest(
                "messages must be non-empty".to_string(),
            ));
        }
        if req.max_tokens == 0 {
            return Err(EngineError::InvalidRequest(
                "max_tokens must be >= 1".to_string(),
            ));
        }

        let prompt_ids = {
            let tokenizer = self.require_tokenizer()?;
            let prompt_text = self
                .model
                .format_chat(&req.messages, true, req.enable_thinking);
            tokenizer.encode(&prompt_text)?
        };
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidRequest(
                "formatted prompt encoded to zero tokens".to_string(),
            ));
        }
        if prompt_ids.len() > self.max_seq {
            return Err(EngineError::InvalidRequest(format!(
                "prompt length {} exceeds max_seq {}",
                prompt_ids.len(),
                self.max_seq
            )));
        }
        self.validate_token_ids(&prompt_ids)?;

        self.session.reset(&self.model)?;

        let use_rep_pen = (req.repetition_penalty - 1.0).abs() > 1e-7;
        let mut seen: BTreeSet<u32> = if use_rep_pen {
            prompt_ids.iter().copied().collect()
        } else {
            BTreeSet::new()
        };

        let first_tok = if req.temperature <= 0.0 && !use_rep_pen {
            self.session
                .prefill_greedy(&self.model, &prompt_ids)?
                .0
                .argmax_idx
        } else {
            let recent: Vec<u32> = if use_rep_pen {
                seen.iter().copied().collect()
            } else {
                Vec::new()
            };
            let params = SamplingParams {
                temperature: req.temperature,
                top_p: req.top_p,
                min_p: req.min_p,
                repetition_penalty: req.repetition_penalty,
                seed: req.seed,
                step: 0,
            };
            self.session
                .prefill_sampled(&self.model, &prompt_ids, &recent, &params)?
                .0
        };

        let mut generated: Vec<u32> = Vec::with_capacity(req.max_tokens.min(1024));
        let mut stream_buf = StreamStopBuffer::new(&req.stop);
        let need_incremental = req.stream || !req.stop.is_empty();

        if self.eos_token_ids.contains(&first_tok) {
            return Ok(GenerateOutput {
                text: String::new(),
                prompt_tokens: prompt_ids.len(),
                completion_tokens: 0,
                finish_reason: FinishReason::Stop,
            });
        }

        generated.push(first_tok);
        if use_rep_pen {
            seen.insert(first_tok);
        }
        let mut cur = first_tok;

        if need_incremental {
            let decoded = self.require_tokenizer()?.decode(&generated, true)?;
            if let Some(truncated) = stream_buf.push_decoded(&decoded, on_delta) {
                return Ok(GenerateOutput {
                    text: truncated,
                    prompt_tokens: prompt_ids.len(),
                    completion_tokens: generated.len(),
                    finish_reason: FinishReason::Stop,
                });
            }
        }

        let can_chain = !req.stream && req.stop.is_empty() && !use_rep_pen && req.top_p >= 1.0;
        let mut finish_reason = FinishReason::Length;

        while generated.len() < req.max_tokens {
            let rem_seq = self.max_seq.saturating_sub(self.session.position());
            if rem_seq == 0 {
                break;
            }
            let rem_gen = req.max_tokens - generated.len();
            let batch_n = rem_gen.min(self.chain).min(rem_seq);

            if can_chain && batch_n > 1 {
                let toks = if req.temperature <= 0.0 {
                    self.session
                        .decode_greedy_chained(&self.model, cur, batch_n)?
                        .0
                } else {
                    let params = SamplingParams {
                        temperature: req.temperature,
                        top_p: req.top_p,
                        min_p: req.min_p,
                        repetition_penalty: 1.0,
                        seed: req.seed,
                        step: generated.len() as u64,
                    };
                    self.session
                        .decode_stochastic_chained(&self.model, cur, batch_n, &params)?
                        .0
                };
                let mut hit_eos = false;
                for tok in toks {
                    if self.eos_token_ids.contains(&tok) {
                        finish_reason = FinishReason::Stop;
                        hit_eos = true;
                        break;
                    }
                    generated.push(tok);
                    cur = tok;
                }
                if hit_eos {
                    break;
                }
            } else {
                let tok = if req.temperature <= 0.0 && !use_rep_pen {
                    self.session
                        .decode_greedy_step(&self.model, cur)?
                        .0
                        .argmax_idx
                } else {
                    let recent: Vec<u32> = if use_rep_pen {
                        seen.iter().copied().collect()
                    } else {
                        Vec::new()
                    };
                    let params = SamplingParams {
                        temperature: req.temperature,
                        top_p: req.top_p,
                        min_p: req.min_p,
                        repetition_penalty: req.repetition_penalty,
                        seed: req.seed,
                        step: generated.len() as u64,
                    };
                    self.session
                        .decode_sampled_step(&self.model, cur, &recent, &params)?
                        .0
                };
                if self.eos_token_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                generated.push(tok);
                if use_rep_pen {
                    seen.insert(tok);
                }
                cur = tok;

                if need_incremental {
                    let decoded = self.require_tokenizer()?.decode(&generated, true)?;
                    if let Some(truncated) = stream_buf.push_decoded(&decoded, on_delta) {
                        return Ok(GenerateOutput {
                            text: truncated,
                            prompt_tokens: prompt_ids.len(),
                            completion_tokens: generated.len(),
                            finish_reason: FinishReason::Stop,
                        });
                    }
                }
            }
        }

        let decoded = if generated.is_empty() {
            String::new()
        } else {
            self.require_tokenizer()?.decode(&generated, true)?
        };
        let text = stream_buf.finish(&decoded, on_delta);

        Ok(GenerateOutput {
            text,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated.len(),
            finish_reason,
        })
    }

    fn logprobs(&mut self, req: &LogprobsRequest) -> Result<LogprobsOutput, EngineError> {
        let (prompt_tokens, full_ids) = match &req.input {
            LogprobsInput::TokenIds(ids) => (ids.len(), ids.clone()),
            LogprobsInput::Chat {
                messages,
                completion,
                enable_thinking,
            } => {
                if messages.is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "messages must be non-empty".to_string(),
                    ));
                }
                let tokenizer = self.require_tokenizer()?;
                let prompt_text = self.model.format_chat(messages, true, *enable_thinking);
                let prompt_ids = tokenizer.encode(&prompt_text)?;
                let comp_ids = tokenizer.encode(completion)?;
                let prompt_len = prompt_ids.len();
                let mut combined = Vec::with_capacity(prompt_len + comp_ids.len());
                combined.extend_from_slice(&prompt_ids);
                combined.extend_from_slice(&comp_ids);
                (prompt_len, combined)
            }
        };

        if full_ids.len() < 2 {
            return Err(EngineError::InvalidRequest(
                "logprobs requires at least 2 tokens".to_string(),
            ));
        }
        let eval_len = full_ids.len() - 1;
        if req.start_pos >= eval_len {
            return Err(EngineError::InvalidRequest(format!(
                "start_pos {} must be < token_ids.len() - 1 ({eval_len})",
                req.start_pos
            )));
        }
        if eval_len > self.max_seq {
            return Err(EngineError::InvalidRequest(format!(
                "sequence length {eval_len} exceeds max_seq {}",
                self.max_seq
            )));
        }
        self.validate_token_ids(&full_ids)?;

        let vocab = self.model.config().effective_vocab_size();
        self.session.reset(&self.model)?;
        let (logits, _) = self
            .session
            .forward_logits(&self.model, &full_ids[..eval_len])?;

        let mut positions = Vec::with_capacity(eval_len - req.start_pos);
        for pos in req.start_pos..eval_len {
            let row = &logits[pos * vocab..(pos + 1) * vocab];
            let target_tok = full_ids[pos + 1];
            positions.push(compute_position_logprobs(pos, row, target_tok, req.top_k)?);
        }

        Ok(LogprobsOutput {
            prompt_tokens,
            positions,
        })
    }
}
