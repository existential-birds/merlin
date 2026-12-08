//! Inference engine trait, UTF-8/stop-sequence stream buffer, and CPU Qwen3.5 reference engine.

use std::collections::BTreeSet;
use std::path::Path;

use merlin_model::{
    ChatMessage, MerlinTokenizer, ModelError, Qwen35CpuModel, TokenizerError, format_qwen35_chat,
};
use merlin_ops::{CpuRefBackend, OpsError, SamplingParams, log_softmax_and_lse, sample_token};
use merlin_weights::{ModelWeights, WeightsError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("tokenizer unavailable: {0}")]
    TokenizerUnavailable(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("weights error: {0}")]
    Weights(#[from] WeightsError),
    #[error("model error: {0}")]
    Model(#[from] ModelError),
    #[error("metal error: {0}")]
    Metal(#[from] merlin_metal::MetalError),
    #[error("ops error: {0}")]
    Ops(#[from] OpsError),
    #[error("internal engine error: {0}")]
    Internal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub messages: Vec<ChatMessage>,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    pub seed: u64,
    pub enable_thinking: bool,
    pub stop: Vec<String>,
    pub stream: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Clone)]
pub enum LogprobsInput {
    TokenIds(Vec<u32>),
    Chat {
        messages: Vec<ChatMessage>,
        completion: String,
        enable_thinking: bool,
    },
}

#[derive(Debug, Clone)]
pub struct LogprobsRequest {
    pub input: LogprobsInput,
    pub top_k: usize,
    pub start_pos: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PositionLogprobs {
    pub pos: usize,
    pub target_token_id: u32,
    pub target_logprob: f64,
    pub top_k: Vec<TokenLogprob>,
    pub tail_mass: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogprobsOutput {
    pub prompt_tokens: usize,
    pub positions: Vec<PositionLogprobs>,
}

/// Single-owner text inference backend executed synchronously on a blocking thread.
pub trait InferenceEngine: Send + 'static {
    fn model_id(&self) -> &str;
    fn eos_token_ids(&self) -> &[u32];
    fn generate(
        &mut self,
        req: &GenerateRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerateOutput, EngineError>;
    fn logprobs(&mut self, req: &LogprobsRequest) -> Result<LogprobsOutput, EngineError>;
}

/// Incremental UTF-8 + stop-sequence stream buffer.
///
/// Holds back trailing U+FFFD replacement characters (multi-byte chars split across BPE tokens)
/// and any suffix that is a strict prefix of a configured stop sequence, guaranteeing that
/// streamed deltas concatenate to the exact final text without leaking stop prefixes.
#[derive(Debug, Clone)]
pub struct StreamStopBuffer {
    stops: Vec<String>,
    emitted: String,
}

impl StreamStopBuffer {
    pub fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            emitted: String::new(),
        }
    }

    /// Process the full decoded text so far. Emits any newly safe delta via `on_delta`.
    /// Returns `Some(truncated_text)` if a stop sequence matched, else `None`.
    pub fn push_decoded(
        &mut self,
        decoded_full: &str,
        on_delta: &mut dyn FnMut(&str),
    ) -> Option<String> {
        if let Some(match_pos) = self
            .stops
            .iter()
            .filter_map(|stop| decoded_full.find(stop.as_str()))
            .min()
        {
            let truncated = &decoded_full[..match_pos];
            self.emit_up_to(truncated, on_delta);
            return Some(truncated.to_string());
        }

        let stable = decoded_full.trim_end_matches('\u{FFFD}');
        let safe_end = safe_prefix_end(stable, &self.stops);
        self.emit_up_to(&stable[..safe_end], on_delta);
        None
    }

    /// Flush any held-back suffix on natural completion (EOS or `max_tokens`).
    pub fn finish(&mut self, decoded_full: &str, on_delta: &mut dyn FnMut(&str)) -> String {
        self.emit_up_to(decoded_full, on_delta);
        decoded_full.to_string()
    }

    fn emit_up_to(&mut self, target: &str, on_delta: &mut dyn FnMut(&str)) {
        if let Some(delta) = target.strip_prefix(&self.emitted) {
            if !delta.is_empty() {
                self.emitted.push_str(delta);
                on_delta(delta);
            }
            return;
        }
        if self.emitted.starts_with(target) {
            return;
        }
        let shared = self
            .emitted
            .char_indices()
            .zip(target.char_indices())
            .take_while(|&((_, a), (_, b))| a == b)
            .map(|((idx, ch), _)| idx + ch.len_utf8())
            .last()
            .unwrap_or(0);
        let delta = &target[shared..];
        self.emitted.clear();
        self.emitted.push_str(target);
        if !delta.is_empty() {
            on_delta(delta);
        }
    }
}

fn safe_prefix_end(stable: &str, stops: &[String]) -> usize {
    let max_len = stops.iter().map(String::len).max().unwrap_or(0);
    if max_len <= 1 || stable.is_empty() {
        return stable.len();
    }
    let mut safe_end = stable.len();
    for (idx, _) in stable.char_indices().rev() {
        let tail_len = stable.len() - idx;
        if tail_len >= max_len {
            break;
        }
        let tail = &stable[idx..];
        if stops.iter().any(|s| s.starts_with(tail)) {
            safe_end = idx;
        }
    }
    safe_end
}

/// Extract exact top-K `(token_id, logprob)` pairs and residual `tail_mass` from a logit row.
pub fn compute_position_logprobs(
    pos: usize,
    logits: &[f32],
    target_token_id: u32,
    top_k: usize,
) -> Result<PositionLogprobs, EngineError> {
    let vocab = logits.len();
    if (target_token_id as usize) >= vocab {
        return Err(EngineError::InvalidRequest(format!(
            "target token id {target_token_id} out of range for vocab_size {vocab}"
        )));
    }
    let (_lse, log_probs) = log_softmax_and_lse(logits)?;
    let target_logprob = log_probs[target_token_id as usize];

    let k = top_k.min(vocab);
    let top_entries = if k == 0 {
        Vec::new()
    } else {
        let mut indexed: Vec<(u32, f64)> = log_probs
            .iter()
            .enumerate()
            .map(|(i, &lp)| (i as u32, lp))
            .collect();
        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if k < indexed.len() {
            indexed.select_nth_unstable_by(k, cmp);
            indexed.truncate(k);
        }
        indexed.sort_by(cmp);
        indexed
            .into_iter()
            .map(|(token_id, logprob)| TokenLogprob { token_id, logprob })
            .collect()
    };

    let sum_exp_topk: f64 = top_entries.iter().map(|e| e.logprob.exp()).sum();
    let tail_mass = (1.0 - sum_exp_topk).max(0.0);

    Ok(PositionLogprobs {
        pos,
        target_token_id,
        target_logprob,
        top_k: top_entries,
        tail_mass,
    })
}

/// Pure-CPU Qwen3.5 inference engine backed by `Qwen35CpuModel` + `CpuRefBackend` (0% GPU).
pub struct CpuQwen35Engine {
    model: Qwen35CpuModel,
    tokenizer: Option<MerlinTokenizer>,
    backend: CpuRefBackend,
    model_id: String,
    eos_token_ids: Vec<u32>,
    max_seq: usize,
}

impl CpuQwen35Engine {
    pub fn new(
        model: Qwen35CpuModel,
        tokenizer: MerlinTokenizer,
        model_id: impl Into<String>,
        max_seq: usize,
    ) -> Self {
        let eos_token_ids = model.config.eos_token_ids();
        Self {
            model,
            tokenizer: Some(tokenizer),
            backend: CpuRefBackend,
            model_id: model_id.into(),
            eos_token_ids,
            max_seq,
        }
    }

    pub fn new_without_tokenizer(
        model: Qwen35CpuModel,
        model_id: impl Into<String>,
        max_seq: usize,
    ) -> Self {
        let eos_token_ids = model.config.eos_token_ids();
        Self {
            model,
            tokenizer: None,
            backend: CpuRefBackend,
            model_id: model_id.into(),
            eos_token_ids,
            max_seq,
        }
    }

    /// Load a Qwen3.5 checkpoint directory on CPU. Loads `tokenizer.json` if present.
    pub fn from_model_dir(
        dir: &Path,
        model_id: impl Into<String>,
        max_seq: usize,
    ) -> Result<Self, EngineError> {
        let weights = ModelWeights::open(dir)?;
        let model = Qwen35CpuModel::from_weights(&weights)?;
        let tokenizer = if dir.join("tokenizer.json").is_file() {
            Some(MerlinTokenizer::from_model_dir(dir)?)
        } else {
            None
        };
        let eos_token_ids = model.config.eos_token_ids();
        Ok(Self {
            model,
            tokenizer,
            backend: CpuRefBackend,
            model_id: model_id.into(),
            eos_token_ids,
            max_seq,
        })
    }

    fn require_tokenizer(&self) -> Result<&MerlinTokenizer, EngineError> {
        self.tokenizer.as_ref().ok_or_else(|| {
            EngineError::TokenizerUnavailable(
                "tokenizer.json was not loaded for this model".to_string(),
            )
        })
    }

    fn validate_token_ids(&self, token_ids: &[u32]) -> Result<(), EngineError> {
        let vocab = self.model.config.vocab_size;
        for &tok in token_ids {
            if (tok as usize) >= vocab {
                return Err(EngineError::InvalidRequest(format!(
                    "token id {tok} out of range for vocab_size {vocab}"
                )));
            }
        }
        Ok(())
    }
}

impl InferenceEngine for CpuQwen35Engine {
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

        let tokenizer = self.require_tokenizer()?;
        let prompt_text = format_qwen35_chat(&req.messages, true, req.enable_thinking);
        let prompt_ids = tokenizer.encode(&prompt_text)?;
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

        let vocab = self.model.config.vocab_size;
        let cache_cap = prompt_ids
            .len()
            .saturating_add(req.max_tokens)
            .min(self.max_seq);
        let mut cache = self.model.make_cache(cache_cap)?;

        let use_rep_pen = (req.repetition_penalty - 1.0).abs() > 1e-7;
        let mut seen: BTreeSet<u32> = if use_rep_pen {
            prompt_ids.iter().copied().collect()
        } else {
            BTreeSet::new()
        };

        let prefill_logits = self
            .model
            .forward(&self.backend, &prompt_ids, &mut cache, None)?;
        let last_logits = &prefill_logits[(prompt_ids.len() - 1) * vocab..];

        let mut generated: Vec<u32> = Vec::with_capacity(req.max_tokens.min(1024));
        let mut stream_buf = StreamStopBuffer::new(&req.stop);

        let sample_step = |logits: &[f32], seen_set: &BTreeSet<u32>, step: u64| {
            let recent: Vec<u32> = if use_rep_pen {
                seen_set.iter().copied().collect()
            } else {
                Vec::new()
            };
            let params = SamplingParams {
                temperature: req.temperature,
                top_p: req.top_p,
                min_p: req.min_p,
                repetition_penalty: req.repetition_penalty,
                seed: req.seed,
                step,
            };
            sample_token(logits, &recent, &params)
        };

        let mut cur = sample_step(last_logits, &seen, 0)?;
        let finish_reason;

        loop {
            if self.eos_token_ids.contains(&cur) {
                finish_reason = FinishReason::Stop;
                break;
            }

            generated.push(cur);
            if use_rep_pen {
                seen.insert(cur);
            }

            let decoded = tokenizer.decode(&generated, true)?;
            if let Some(truncated) = stream_buf.push_decoded(&decoded, on_delta) {
                return Ok(GenerateOutput {
                    text: truncated,
                    prompt_tokens: prompt_ids.len(),
                    completion_tokens: generated.len(),
                    finish_reason: FinishReason::Stop,
                });
            }

            if generated.len() >= req.max_tokens || cache.position >= cache_cap {
                finish_reason = FinishReason::Length;
                break;
            }

            let step_logits = self
                .model
                .forward(&self.backend, &[cur], &mut cache, None)?;
            cur = sample_step(&step_logits, &seen, generated.len() as u64)?;
        }

        let decoded = if generated.is_empty() {
            String::new()
        } else {
            tokenizer.decode(&generated, true)?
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
                let prompt_text = format_qwen35_chat(messages, true, *enable_thinking);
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

        let vocab = self.model.config.vocab_size;
        let mut cache = self.model.make_cache(eval_len)?;
        let logits = self
            .model
            .forward(&self.backend, &full_ids[..eval_len], &mut cache, None)?;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_stop_buffer_handles_split_utf8_and_partial_stop_prefixes() {
        let stops = vec!["END".to_string(), "\n\n".to_string()];
        let mut buf = StreamStopBuffer::new(&stops);
        let mut streamed = String::new();

        // Multi-byte UTF-8 incomplete char held back.
        assert_eq!(
            buf.push_decoded("Hi \u{FFFD}", &mut |d| streamed.push_str(d)),
            None
        );
        assert_eq!(streamed, "Hi ");

        // Char completes + trailing 'E' is a prefix of "END" -> held back.
        assert_eq!(
            buf.push_decoded("Hi 🌍 E", &mut |d| streamed.push_str(d)),
            None
        );
        assert_eq!(streamed, "Hi 🌍 ");

        // 'E' turns into "Echo" -> flushed, trailing '\n' held back as prefix of "\n\n".
        assert_eq!(
            buf.push_decoded("Hi 🌍 Echo\n", &mut |d| streamed.push_str(d)),
            None
        );
        assert_eq!(streamed, "Hi 🌍 Echo");

        // Next token completes "END" after "\n" -> emits "\n" and stops cleanly before "END".
        let stopped = buf.push_decoded("Hi 🌍 Echo\nEND trailing", &mut |d| streamed.push_str(d));
        assert_eq!(stopped.as_deref(), Some("Hi 🌍 Echo\n"));
        assert_eq!(streamed, "Hi 🌍 Echo\n");
    }

    #[test]
    fn stream_stop_buffer_flushes_unmatched_prefix_on_finish() {
        let stops = vec!["STOP".to_string()];
        let mut buf = StreamStopBuffer::new(&stops);
        let mut streamed = String::new();

        assert_eq!(
            buf.push_decoded("Hello ST", &mut |d| streamed.push_str(d)),
            None
        );
        assert_eq!(streamed, "Hello ");

        let final_text = buf.finish("Hello ST", &mut |d| streamed.push_str(d));
        assert_eq!(final_text, "Hello ST");
        assert_eq!(streamed, "Hello ST");
    }

    #[test]
    fn compute_position_logprobs_sums_to_one_and_tracks_tail() {
        let logits = vec![2.0f32, 0.5, -1.0, 2.0];
        let full = compute_position_logprobs(0, &logits, 2, 4).unwrap();
        assert_eq!(full.top_k.len(), 4);
        // Ties break by ascending token_id: 0 before 3.
        assert_eq!(full.top_k[0].token_id, 0);
        assert_eq!(full.top_k[1].token_id, 3);
        assert_eq!(full.top_k[2].token_id, 1);
        assert_eq!(full.top_k[3].token_id, 2);
        let sum_full: f64 = full.top_k.iter().map(|t| t.logprob.exp()).sum();
        assert!((sum_full - 1.0).abs() < 1e-12);
        assert!(full.tail_mass >= 0.0 && full.tail_mass < 1e-12);

        let partial = compute_position_logprobs(1, &logits, 2, 2).unwrap();
        assert_eq!(partial.top_k.len(), 2);
        assert!((partial.target_logprob - full.top_k[3].logprob).abs() < 1e-12);
        let sum_partial: f64 = partial.top_k.iter().map(|t| t.logprob.exp()).sum();
        assert!(partial.tail_mass > 0.0);
        assert!(((sum_partial + partial.tail_mass) - 1.0).abs() < 1e-12);
    }
}
