//! Qwen3.5 text-only chat template and Hugging Face `tokenizer.json` wrapper.

use std::path::Path;

use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer from {path}: {reason}")]
    Load { path: String, reason: String },
    #[error("tokenizer encode error: {0}")]
    Encode(String),
    #[error("tokenizer decode error: {0}")]
    Decode(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

/// Format text-only messages using Qwen3.5's exact `chat_template.jinja` convention.
///
/// When `enable_thinking == false`, emits `<|im_start|>assistant\n<think>\n\n</think>\n\n`
/// (matching `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` with `enable_thinking=False`).
pub fn format_qwen35_chat(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> String {
    let mut out = String::new();
    let last_user_idx = messages
        .iter()
        .rposition(|m| {
            let trimmed = m.content.trim();
            m.role == Role::User
                && !(trimmed.starts_with("<tool_response>")
                    && trimmed.ends_with("</tool_response>"))
        })
        .unwrap_or(messages.len().saturating_sub(1));

    for (idx, msg) in messages.iter().enumerate() {
        let content = msg.content.trim();
        match msg.role {
            Role::System => {
                out.push_str("<|im_start|>system\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            Role::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                let mut reasoning = "";
                let mut body = content;
                if content.contains("</think>") {
                    if let Some((before, _)) = content.split_once("</think>") {
                        reasoning = before
                            .trim_end_matches('\n')
                            .rsplit("<think>")
                            .next()
                            .unwrap_or("")
                            .trim();
                    }
                    if let Some((_, after)) = content.rsplit_once("</think>") {
                        body = after.trim_start_matches('\n');
                    }
                }
                if idx > last_user_idx {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(body);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(body);
                }
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }

    out
}

/// Format text-only messages using Inkling-2's exact `chat_template.jinja` convention.
///
/// Emits `<|message_system|><|content_text|>Thinking effort level: {0|0.9}<|end_message|>`
/// before the first non-system message (matching `reasoning_effort="none"` when
/// `enable_thinking == false` and `"high"` when `enable_thinking == true`).
pub fn format_inkling2_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    let effort_str = if enable_thinking { "0.9" } else { "0" };
    let mut effort_emitted = false;

    for msg in messages {
        if !effort_emitted && msg.role != Role::System {
            out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            out.push_str(effort_str);
            out.push_str("<|end_message|>");
            effort_emitted = true;
        }
        let rtok = match msg.role {
            Role::System => "<|message_system|>",
            Role::User => "<|message_user|>",
            Role::Assistant => "<|message_model|>",
        };
        out.push_str(rtok);
        out.push_str("<|content_text|>");
        out.push_str(&msg.content);
        out.push_str("<|end_message|>");
        if msg.role == Role::Assistant {
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(effort_str);
        out.push_str("<|end_message|>");
    }

    out
}

pub struct MerlinTokenizer {
    inner: Tokenizer,
}

impl MerlinTokenizer {
    pub fn from_model_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let path = dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&path).map_err(|e| TokenizerError::Load {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_chat_template_matches_jinja_no_thinking_and_thinking() {
        let msgs = vec![ChatMessage::user(
            "Explain in one clear paragraph why unified memory helps LLM decoding on Apple Silicon.",
        )];
        let no_think = format_qwen35_chat(&msgs, true, false);
        assert_eq!(
            no_think,
            "<|im_start|>user\nExplain in one clear paragraph why unified memory helps LLM decoding on Apple Silicon.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        let think = format_qwen35_chat(&msgs, true, true);
        assert_eq!(
            think,
            "<|im_start|>user\nExplain in one clear paragraph why unified memory helps LLM decoding on Apple Silicon.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn inkling2_chat_template_matches_jinja() {
        let single = vec![ChatMessage::user("Hello!")];
        assert_eq!(
            format_inkling2_chat(&single, false),
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello!<|end_message|>"
        );
        assert_eq!(
            format_inkling2_chat(&single, true),
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello!<|end_message|>"
        );
        let multi = vec![
            ChatMessage::system("Be brief."),
            ChatMessage::user("Hi"),
            ChatMessage::assistant("Hello."),
            ChatMessage::user("2+2?"),
        ];
        assert_eq!(
            format_inkling2_chat(&multi, false),
            "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>2+2?<|end_message|>"
        );
    }
}
