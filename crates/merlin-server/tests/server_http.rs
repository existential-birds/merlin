//! 0%-GPU HTTP integration tests for `merlin-server` via `tower::ServiceExt::oneshot`,
//! real `CpuQwen35Engine` (`target/oracle/tiny_qwen35`), and live ephemeral loopback TCP.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use merlin_metal::MetalContext;
use merlin_model::{
    GdnPrecision, KvPrecision, MerlinMetalModel, MerlinTokenizer, Qwen35CpuModel, Qwen35MetalModel,
    WeightPrecision, WeightStorageMode,
};
use merlin_ops::log_softmax_and_lse;
use merlin_server::{
    ApiErrorBody, ChatCompletionChunk, ChatCompletionsResponse, CpuQwen35Engine, EngineError,
    FinishReason, GenerateOutput, GenerateRequest, HealthResponse, InferenceEngine, LogprobsInput,
    LogprobsOutput, LogprobsRequest, MetalQwen35Engine, ModelsListResponse, PidFileGuard,
    StreamStopBuffer, build_router, compute_position_logprobs, serve_tcp,
};
use merlin_weights::ModelWeights;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tower::ServiceExt;

/// Deterministic mock engine that records every received request and emits scripted token chunks.
struct MockEngine {
    model_id: String,
    eos_ids: Vec<u32>,
    chunks: Vec<String>,
    emit_eos: bool,
    recorded_generate: Arc<Mutex<Vec<GenerateRequest>>>,
    recorded_logprobs: Arc<Mutex<Vec<LogprobsRequest>>>,
}

impl MockEngine {
    fn new(model_id: &str, chunks: &[&str], emit_eos: bool) -> Self {
        Self {
            model_id: model_id.to_string(),
            eos_ids: vec![248046, 248044],
            chunks: chunks.iter().map(|s| (*s).to_string()).collect(),
            emit_eos,
            recorded_generate: Arc::new(Mutex::new(Vec::new())),
            recorded_logprobs: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl InferenceEngine for MockEngine {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerateOutput, EngineError> {
        self.recorded_generate.lock().unwrap().push(req.clone());

        let prompt_tokens = req.messages.iter().map(|m| m.content.len().max(1)).sum();
        let mut stop_buf = StreamStopBuffer::new(&req.stop);
        let mut accumulated = String::new();
        let mut completion_tokens = 0usize;

        for chunk in &self.chunks {
            if completion_tokens >= req.max_tokens {
                let text = stop_buf.finish(&accumulated, on_delta);
                return Ok(GenerateOutput {
                    text,
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: FinishReason::Length,
                });
            }
            completion_tokens += 1;
            accumulated.push_str(chunk);
            if let Some(truncated) = stop_buf.push_decoded(&accumulated, on_delta) {
                return Ok(GenerateOutput {
                    text: truncated,
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: FinishReason::Stop,
                });
            }
        }

        let finish_reason = if self.emit_eos && completion_tokens <= req.max_tokens {
            FinishReason::Stop
        } else if completion_tokens >= req.max_tokens {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        let text = stop_buf.finish(&accumulated, on_delta);
        Ok(GenerateOutput {
            text,
            prompt_tokens,
            completion_tokens,
            finish_reason,
        })
    }

    fn logprobs(&mut self, req: &LogprobsRequest) -> Result<LogprobsOutput, EngineError> {
        self.recorded_logprobs.lock().unwrap().push(req.clone());

        let (prompt_tokens, ids) = match &req.input {
            LogprobsInput::TokenIds(ids) => (ids.len(), ids.clone()),
            LogprobsInput::Chat {
                messages,
                completion,
                enable_thinking,
            } => {
                // Deterministic pseudo-tokenization for mock verification.
                let mut prompt_ids: Vec<u32> = vec![if *enable_thinking { 2 } else { 1 }];
                for msg in messages {
                    for b in msg.content.bytes() {
                        prompt_ids.push((b as u32) % 8);
                    }
                }
                let prompt_len = prompt_ids.len();
                for b in completion.bytes() {
                    prompt_ids.push((b as u32) % 8);
                }
                (prompt_len, prompt_ids)
            }
        };

        if ids.len() < 2 {
            return Err(EngineError::InvalidRequest(
                "need at least 2 tokens".to_string(),
            ));
        }
        let eval_len = ids.len() - 1;
        if req.start_pos >= eval_len {
            return Err(EngineError::InvalidRequest(
                "start_pos out of range".to_string(),
            ));
        }

        let vocab = 8usize;
        let mut positions = Vec::with_capacity(eval_len - req.start_pos);
        for pos in req.start_pos..eval_len {
            let logits: Vec<f32> = (0..vocab)
                .map(|v| {
                    let delta =
                        ((v as i32 - ((ids[pos] as i32 + pos as i32) % vocab as i32)).abs()) as f32;
                    3.0 - 0.7 * delta
                })
                .collect();
            positions.push(compute_position_logprobs(
                pos,
                &logits,
                ids[pos + 1],
                req.top_k,
            )?);
        }

        Ok(LogprobsOutput {
            prompt_tokens,
            positions,
        })
    }
}

async fn send_json(
    router: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<String>,
) -> (StatusCode, header::HeaderMap, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req = if let Some(raw) = body {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
        builder.body(Body::from(raw)).unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };

    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn health_and_models_endpoints() {
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(
        MockEngine::new("qwen35-9b", &["ok"], true),
    )));
    let app = build_router(engine);

    let (status, _, body) = send_json(&app, Method::GET, "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let health: HealthResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "qwen35-9b");

    let (status, _, body) = send_json(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let models: ModelsListResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(models.object, "list");
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "qwen35-9b");
    assert_eq!(models.data[0].object, "model");
    assert_eq!(models.data[0].owned_by, "merlin");
}

#[tokio::test]
async fn chat_completions_t09_and_greedy_presets() {
    let mock = MockEngine::new("qwen35-9b", &["Unified ", "memory ", "rules."], true);
    let recorded = Arc::clone(&mock.recorded_generate);
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(mock)));
    let app = build_router(engine);

    // Stochastic t09 preset.
    let t09_body = json!({
        "model": "qwen35-9b",
        "messages": [{"role": "user", "content": "Explain unified memory."}],
        "temperature": 0.9,
        "top_p": 1.0,
        "min_p": 0.05,
        "repetition_penalty": 1.02,
        "enable_thinking": false,
        "seed": 42,
        "max_tokens": 64,
        "stream": false
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(t09_body.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: ChatCompletionsResponse = serde_json::from_str(&body).unwrap();
    assert!(resp.id.starts_with("chatcmpl-"));
    assert_eq!(resp.object, "chat.completion");
    assert!(resp.created > 0);
    assert_eq!(resp.model, "qwen35-9b");
    assert_eq!(resp.choices.len(), 1);
    assert_eq!(resp.choices[0].index, 0);
    assert_eq!(resp.choices[0].message.role, "assistant");
    assert_eq!(resp.choices[0].message.content, "Unified memory rules.");
    assert_eq!(resp.choices[0].finish_reason, FinishReason::Stop);
    assert_eq!(resp.usage.completion_tokens, 3);
    assert_eq!(
        resp.usage.total_tokens,
        resp.usage.prompt_tokens + resp.usage.completion_tokens
    );

    // Greedy preset (default temperature=0.0, top_p=1.0, min_p=0.0, rep_pen=1.0).
    let greedy_body = json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.0,
        "max_tokens": 2
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(greedy_body.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let greedy_resp: ChatCompletionsResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(greedy_resp.choices[0].message.content, "Unified memory ");
    assert_eq!(greedy_resp.choices[0].finish_reason, FinishReason::Length);
    assert_eq!(greedy_resp.usage.completion_tokens, 2);

    let recs = recorded.lock().unwrap();
    assert_eq!(recs.len(), 2);
    assert!((recs[0].temperature - 0.9).abs() < 1e-6);
    assert!((recs[0].top_p - 1.0).abs() < 1e-6);
    assert!((recs[0].min_p - 0.05).abs() < 1e-6);
    assert!((recs[0].repetition_penalty - 1.02).abs() < 1e-6);
    assert!(!recs[0].enable_thinking);
    assert_eq!(recs[0].seed, 42);
    assert_eq!(recs[0].max_tokens, 64);

    assert!((recs[1].temperature - 0.0).abs() < 1e-6);
    assert!((recs[1].top_p - 1.0).abs() < 1e-6);
    assert!((recs[1].min_p - 0.0).abs() < 1e-6);
    assert!((recs[1].repetition_penalty - 1.0).abs() < 1e-6);
    assert!(!recs[1].enable_thinking);
    assert_eq!(recs[1].seed, 0);
    assert_eq!(recs[1].max_tokens, 2);
}

#[tokio::test]
async fn chat_completions_stop_truncation_and_enable_thinking_precedence() {
    let mock = MockEngine::new("qwen35-9b", &["Alpha ", "BE", "TA gamma"], true);
    let recorded = Arc::clone(&mock.recorded_generate);
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(mock)));
    let app = build_router(engine);

    // Single stop string splitting across chunks ("BE" + "TA").
    let body_single = json!({
        "messages": [{"role": "user", "content": "Go"}],
        "stop": "BETA",
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(body_single.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: ChatCompletionsResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(resp.choices[0].message.content, "Alpha ");
    assert_eq!(resp.choices[0].finish_reason, FinishReason::Stop);

    // Top-level enable_thinking overrides chat_template_kwargs, and stop accepts Vec<String>.
    let body_override = json!({
        "messages": [{"role": "user", "content": "Go"}],
        "stop": ["ZZZ", "BETA"],
        "enable_thinking": false,
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(body_override.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp2: ChatCompletionsResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(resp2.choices[0].message.content, "Alpha ");
    assert_eq!(resp2.choices[0].finish_reason, FinishReason::Stop);

    let recs = recorded.lock().unwrap();
    assert!(recs[0].enable_thinking);
    assert_eq!(recs[0].stop, vec!["BETA".to_string()]);
    assert!(!recs[1].enable_thinking);
    assert_eq!(recs[1].stop, vec!["ZZZ".to_string(), "BETA".to_string()]);
}

#[tokio::test]
async fn chat_completions_streaming_sse_format_and_stop_holdback() {
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(
        MockEngine::new("qwen35-9b", &["Hello ", "wor", "ld! END", " extra"], true),
    )));
    let app = build_router(engine);

    let payload = json!({
        "messages": [{"role": "user", "content": "Greet"}],
        "stop": " END",
        "stream": true
    });
    let (status, headers, raw) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(payload.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ct = headers.get(header::CONTENT_TYPE).unwrap().to_str().unwrap();
    assert!(ct.starts_with("text/event-stream"), "unexpected ct={ct}");
    assert!(
        raw.ends_with("data: [DONE]\n\n"),
        "SSE stream must end with data: [DONE]\\n\\n, got: {raw:?}"
    );

    let data_lines: Vec<&str> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert!(data_lines.len() >= 3);
    assert_eq!(*data_lines.last().unwrap(), "[DONE]");

    let chunks: Vec<ChatCompletionChunk> = data_lines[..data_lines.len() - 1]
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    assert_eq!(chunks[0].object, "chat.completion.chunk");
    assert_eq!(chunks[0].model, "qwen35-9b");
    assert_eq!(
        chunks[0].choices[0].delta.role.as_deref(),
        Some("assistant")
    );
    assert_eq!(chunks[0].choices[0].finish_reason, None);

    let mut content = String::new();
    for chunk in &chunks[1..chunks.len() - 1] {
        assert_eq!(chunk.object, "chat.completion.chunk");
        assert_eq!(chunk.choices[0].finish_reason, None);
        if let Some(c) = &chunk.choices[0].delta.content {
            content.push_str(c);
        }
    }
    assert_eq!(content, "Hello world!");

    let final_chunk = chunks.last().unwrap();
    assert_eq!(
        final_chunk.choices[0].finish_reason,
        Some(FinishReason::Stop)
    );
    assert!(final_chunk.choices[0].delta.content.is_none());
    assert!(final_chunk.choices[0].delta.role.is_none());

    // Streaming with max_tokens=2 produces finish_reason="length".
    let len_payload = json!({
        "messages": [{"role": "user", "content": "Greet"}],
        "max_tokens": 2,
        "stream": true
    });
    let (status, _, raw_len) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(len_payload.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let len_data: Vec<&str> = raw_len
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert_eq!(*len_data.last().unwrap(), "[DONE]");
    let len_last: ChatCompletionChunk = serde_json::from_str(len_data[len_data.len() - 2]).unwrap();
    assert_eq!(
        len_last.choices[0].finish_reason,
        Some(FinishReason::Length)
    );

    // Streaming with immediate EOS (0 content deltas) emits role -> finish -> [DONE].
    let eos_app = build_router(Arc::new(Mutex::new(Box::new(MockEngine::new(
        "qwen35-9b",
        &[],
        true,
    )))));
    let (status, _, raw_eos) = send_json(
        &eos_app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({"messages": [{"role": "user", "content": "hi"}], "stream": true}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(raw_eos.ends_with("data: [DONE]\n\n"));
    let eos_data: Vec<&str> = raw_eos
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert_eq!(eos_data.len(), 3); // role chunk, final chunk, [DONE]
    let eos_final: ChatCompletionChunk = serde_json::from_str(eos_data[1]).unwrap();
    assert_eq!(eos_final.choices[0].finish_reason, Some(FinishReason::Stop));
    assert_eq!(eos_final.usage.unwrap().completion_tokens, 0);
}

#[tokio::test]
async fn chat_completions_validation_returns_400() {
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(
        MockEngine::new("qwen35-9b", &["ok"], true),
    )));
    let app = build_router(engine);

    let bad_payloads = [
        // Empty messages.
        r#"{"messages":[]}"#,
        // Negative temperature.
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-0.2}"#,
        // NaN literal (invalid JSON syntax).
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}"#,
        // Overflow to non-finite f32.
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1e50}"#,
        // max_tokens == 0.
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
        // top_p out of (0, 1].
        r#"{"messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#,
        // min_p out of [0, 1].
        r#"{"messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#,
        // repetition_penalty <= 0.
        r#"{"messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}"#,
    ];

    for raw in bad_payloads {
        let (status, _, body) = send_json(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(raw.to_string()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 for payload {raw}, got {status} with body {body}"
        );
        let err: ApiErrorBody = serde_json::from_str(&body).unwrap();
        assert_eq!(err.error.error_type, "invalid_request_error");
        assert!(!err.error.message.is_empty());
    }
}

#[tokio::test]
async fn logprobs_endpoint_mock_token_ids_and_chat_and_validation() {
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(
        MockEngine::new("qwen35-9b", &[], true),
    )));
    let app = build_router(engine);

    // Token-ID mode with start_pos and top_k < vocab.
    let req = json!({
        "token_ids": [1, 3, 5, 2, 7],
        "top_k": 4,
        "start_pos": 1
    });
    let (status, _, body) =
        send_json(&app, Method::POST, "/v1/logprobs", Some(req.to_string())).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["model"], "qwen35-9b");
    assert_eq!(v["prompt_tokens"], 5);
    let positions = v["positions"].as_array().unwrap();
    assert_eq!(positions.len(), 3);
    assert_eq!(positions[0]["pos"], 1);
    assert_eq!(positions[0]["target_token_id"], 5);
    assert_eq!(positions[2]["pos"], 3);
    assert_eq!(positions[2]["target_token_id"], 7);
    for p in positions {
        let top_k = p["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), 4);
        let tail = p["tail_mass"].as_f64().unwrap();
        assert!(tail >= 0.0);
        let mut prev = f64::INFINITY;
        let mut sum = 0.0;
        for entry in top_k {
            let lp = entry["logprob"].as_f64().unwrap();
            assert!(lp <= prev + 1e-12);
            prev = lp;
            sum += lp.exp();
        }
        assert!(((sum + tail) - 1.0).abs() < 1e-12);
    }

    // Messages + completion mode.
    let chat_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "completion": "ok",
        "enable_thinking": false,
        "top_k": 8
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(chat_req.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let cv: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(cv["prompt_tokens"], 3);
    let cpos = cv["positions"].as_array().unwrap();
    assert_eq!(cpos.len(), 4);
    for p in cpos {
        let sum: f64 = p["top_k"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["logprob"].as_f64().unwrap().exp())
            .sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(p["tail_mass"].as_f64().unwrap() < 1e-12);
    }

    // Invalid logprobs requests return 400.
    for bad in [
        r#"{"token_ids":[1]}"#,
        r#"{"token_ids":[1,2],"start_pos":1}"#,
        r#"{"messages":[],"completion":"x"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"token_ids":[1,2],"messages":[{"role":"user","content":"hi"}],"completion":"x"}"#,
        r#"{}"#,
    ] {
        let (status, _, _) =
            send_json(&app, Method::POST, "/v1/logprobs", Some(bad.to_string())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
    }
}

#[derive(Deserialize)]
struct TinyOracle {
    prompt: Vec<u32>,
    prefill_logits: Vec<Vec<f32>>,
}

#[tokio::test]
async fn real_cpu_qwen35_engine_logprobs_and_chat_on_tiny_oracle() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle/tiny_qwen35");
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping real CpuQwen35Engine test ({} not found)",
            oracle_path.display()
        );
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();

    // 1. Load directly via `CpuQwen35Engine::from_model_dir` and verify `/v1/logprobs`.
    let cpu_engine = CpuQwen35Engine::from_model_dir(&tiny_dir, "tiny-qwen35", 64).unwrap();
    assert!(cpu_engine.eos_token_ids().contains(&126));
    assert!(cpu_engine.eos_token_ids().contains(&127));
    let app = build_router(Arc::new(Mutex::new(Box::new(cpu_engine))));

    // Full vocab top_k=128: sum(exp(logp)) == 1.0 and tail_mass == 0.0, matching oracle logprobs.
    let req_full = json!({
        "token_ids": oracle.prompt,
        "top_k": 128,
        "start_pos": 0
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(req_full.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(resp["model"], "tiny-qwen35");
    assert_eq!(resp["prompt_tokens"], oracle.prompt.len());

    let positions = resp["positions"].as_array().unwrap();
    assert_eq!(positions.len(), oracle.prompt.len() - 1);
    for (idx, pos_val) in positions.iter().enumerate() {
        assert_eq!(pos_val["pos"].as_u64().unwrap() as usize, idx);
        let target_tok = oracle.prompt[idx + 1];
        assert_eq!(
            pos_val["target_token_id"].as_u64().unwrap() as u32,
            target_tok
        );

        let (_, oracle_lp) = log_softmax_and_lse(&oracle.prefill_logits[idx]).unwrap();
        let got_target_lp = pos_val["target_logprob"].as_f64().unwrap();
        let diff = (got_target_lp - oracle_lp[target_tok as usize]).abs();
        assert!(
            diff < 1e-3,
            "pos {idx}: target_logprob diff {diff} too large (got={got_target_lp}, oracle={})",
            oracle_lp[target_tok as usize]
        );

        let top_k = pos_val["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), 128);
        let mut prev = f64::INFINITY;
        let mut sum_exp = 0.0f64;
        let mut found_target = false;
        for entry in top_k {
            let tid = entry["token_id"].as_u64().unwrap() as u32;
            let lp = entry["logprob"].as_f64().unwrap();
            assert!(lp <= prev + 1e-12);
            prev = lp;
            sum_exp += lp.exp();
            if tid == target_tok {
                assert!((lp - got_target_lp).abs() < 1e-12);
                found_target = true;
            }
        }
        assert!(found_target);
        assert!(
            (sum_exp - 1.0).abs() < 1e-11,
            "pos {idx}: sum_exp={sum_exp} != 1.0"
        );
        let tail = pos_val["tail_mass"].as_f64().unwrap();
        assert!((0.0..1e-11).contains(&tail), "pos {idx}: tail_mass={tail}");
    }

    // Truncated top_k=16 with start_pos=2: sum_exp + tail_mass == 1.0 and tail_mass > 0.
    let req_trunc = json!({
        "token_ids": oracle.prompt,
        "top_k": 16,
        "start_pos": 2
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(req_trunc.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let trunc: Value = serde_json::from_str(&body).unwrap();
    let tpos = trunc["positions"].as_array().unwrap();
    assert_eq!(tpos.len(), oracle.prompt.len() - 3);
    for p in tpos {
        let top_k = p["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), 16);
        let sum_exp: f64 = top_k
            .iter()
            .map(|e| e["logprob"].as_f64().unwrap().exp())
            .sum();
        let tail = p["tail_mass"].as_f64().unwrap();
        assert!(tail > 0.0);
        assert!(((sum_exp + tail) - 1.0).abs() < 1e-11);
    }

    // 2. Attach a tiny synthetic WordLevel tokenizer (vocab=128) to exercise real CPU generation.
    let tok_dir =
        std::env::temp_dir().join(format!("merlin_server_tiny_tok_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tok_dir);
    std::fs::create_dir_all(&tok_dir).unwrap();
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_string(), json!(0));
    for i in 1..126u32 {
        vocab.insert(format!("w{i}"), json!(i));
    }
    vocab.insert("<|im_end|>".to_string(), json!(126));
    vocab.insert("<|endoftext|>".to_string(), json!(127));
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 126, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 127, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    std::fs::write(tok_dir.join("tokenizer.json"), tok_json.to_string()).unwrap();

    let weights = ModelWeights::open(&tiny_dir).unwrap();
    let cpu_model = Qwen35CpuModel::from_weights(&weights).unwrap();
    let tokenizer = MerlinTokenizer::from_model_dir(&tok_dir).unwrap();
    let chat_engine = CpuQwen35Engine::new(cpu_model, tokenizer, "tiny-qwen35-chat", 64);
    let chat_app = build_router(Arc::new(Mutex::new(Box::new(chat_engine))));

    // Non-streaming t09 generation is deterministic with fixed seed.
    let req_body = json!({
        "messages": [{"role": "user", "content": "w3 w17 w42"}],
        "temperature": 0.9,
        "top_p": 1.0,
        "min_p": 0.05,
        "repetition_penalty": 1.02,
        "seed": 42,
        "max_tokens": 4,
        "enable_thinking": false,
        "stream": false
    });
    let (s1, _, b1) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(req_body.to_string()),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "b1={b1}");
    let r1: ChatCompletionsResponse = serde_json::from_str(&b1).unwrap();
    assert!(r1.usage.completion_tokens <= 4);

    // Streaming with the exact same seed produces identical concatenated content.
    let mut stream_body = req_body.clone();
    stream_body["stream"] = json!(true);
    let (s2, _, b2) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(stream_body.to_string()),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let mut streamed = String::new();
    for line in b2.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" {
            break;
        }
        let chunk: ChatCompletionChunk = serde_json::from_str(line).unwrap();
        if let Some(ref c) = chunk.choices[0].delta.content {
            streamed.push_str(c);
        }
    }
    assert_eq!(streamed, r1.choices[0].message.content);

    // Real CPU `/v1/logprobs` with `messages` + `completion`.
    let lp_chat = json!({
        "messages": [{"role": "user", "content": "w3 w17"}],
        "completion": "w42 w7",
        "enable_thinking": false,
        "top_k": 128
    });
    let (s3, _, b3) = send_json(
        &chat_app,
        Method::POST,
        "/v1/logprobs",
        Some(lp_chat.to_string()),
    )
    .await;
    assert_eq!(s3, StatusCode::OK, "b3={b3}");
    let lp_val: Value = serde_json::from_str(&b3).unwrap();
    assert_eq!(lp_val["model"], "tiny-qwen35-chat");
    let lp_pos = lp_val["positions"].as_array().unwrap();
    assert!(!lp_pos.is_empty());
    for p in lp_pos {
        let sum_exp: f64 = p["top_k"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["logprob"].as_f64().unwrap().exp())
            .sum();
        assert!((sum_exp - 1.0).abs() < 1e-11);
        assert!(p["tail_mass"].as_f64().unwrap() >= 0.0);
    }

    let _ = std::fs::remove_dir_all(&tok_dir);
}

async fn raw_http_request(addr: std::net::SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8(buf).unwrap()
}

#[tokio::test]
async fn live_ephemeral_tcp_server_and_pid_file_guard() {
    let pid_dir =
        std::env::temp_dir().join(format!("merlin_server_tcp_pid_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&pid_dir);
    let pid_path = pid_dir.join("merlin.pid");

    let pid_guard = PidFileGuard::create(Some(pid_path.clone())).unwrap();
    assert_eq!(
        std::fs::read_to_string(&pid_path).unwrap().trim(),
        std::process::id().to_string()
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let engine: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(Box::new(
        MockEngine::new("qwen35-9b-tcp", &["Hi ", "over ", "TCP!"], true),
    )));

    let server_task = tokio::spawn(async move {
        let _ = serve_tcp(listener, engine).await;
    });

    // GET /health over live loopback TCP.
    let health_raw = raw_http_request(
        addr,
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(health_raw.starts_with("HTTP/1.1 200 OK\r\n"));
    let health_body = health_raw.split_once("\r\n\r\n").unwrap().1;
    let health: HealthResponse = serde_json::from_str(health_body).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "qwen35-9b-tcp");

    // POST /v1/chat/completions over live loopback TCP.
    let chat_payload = json!({
        "messages": [{"role": "user", "content": "ping"}],
        "stream": false
    })
    .to_string();
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        chat_payload.len(),
        chat_payload
    );
    let chat_raw = raw_http_request(addr, &chat_req).await;
    assert!(chat_raw.starts_with("HTTP/1.1 200 OK\r\n"));
    let chat_body = chat_raw.split_once("\r\n\r\n").unwrap().1;
    let chat_resp: ChatCompletionsResponse = serde_json::from_str(chat_body).unwrap();
    assert_eq!(chat_resp.choices[0].message.content, "Hi over TCP!");
    assert_eq!(chat_resp.choices[0].finish_reason, FinishReason::Stop);

    // GET /v1/models over live loopback TCP.
    let models_raw = raw_http_request(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(models_raw.starts_with("HTTP/1.1 200 OK\r\n"));
    let models_body = models_raw.split_once("\r\n\r\n").unwrap().1;
    let models: ModelsListResponse = serde_json::from_str(models_body).unwrap();
    assert_eq!(models.data[0].id, "qwen35-9b-tcp");

    // POST /v1/logprobs over live loopback TCP.
    let lp_payload = json!({"token_ids": [1, 2, 3], "top_k": 8}).to_string();
    let lp_req = format!(
        "POST /v1/logprobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        lp_payload.len(),
        lp_payload
    );
    let lp_raw = raw_http_request(addr, &lp_req).await;
    assert!(lp_raw.starts_with("HTTP/1.1 200 OK\r\n"));
    let lp_body = lp_raw.split_once("\r\n\r\n").unwrap().1;
    let lp_json: Value = serde_json::from_str(lp_body).unwrap();
    assert_eq!(lp_json["positions"].as_array().unwrap().len(), 2);

    server_task.abort();
    let _ = server_task.await;

    drop(pid_guard);
    assert!(!pid_path.exists());
    let _ = std::fs::remove_dir_all(&pid_dir);
}

fn build_tiny_wordlevel_tokenizer(tag: &str, vocab_size: usize) -> (PathBuf, MerlinTokenizer) {
    let tok_dir = std::env::temp_dir().join(format!(
        "merlin_server_tiny_tok_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tok_dir);
    std::fs::create_dir_all(&tok_dir).unwrap();
    let eos1 = (vocab_size - 2) as u32;
    let eos2 = (vocab_size - 1) as u32;
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_string(), json!(0));
    for i in 1..eos1 {
        vocab.insert(format!("w{i}"), json!(i));
    }
    vocab.insert("<|im_end|>".to_string(), json!(eos1));
    vocab.insert("<|endoftext|>".to_string(), json!(eos2));
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": eos1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": eos2, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    std::fs::write(tok_dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
    let tokenizer = MerlinTokenizer::from_model_dir(&tok_dir).unwrap();
    (tok_dir, tokenizer)
}

fn collect_sse_text_and_finish(raw: &str) -> (String, FinishReason, usize) {
    assert!(
        raw.ends_with("data: [DONE]\n\n"),
        "SSE stream must end with data: [DONE]\\n\\n, got: {raw:?}"
    );
    let mut text = String::new();
    let mut finish = None;
    let mut comp_tokens = 0usize;
    for line in raw.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" {
            break;
        }
        let chunk: ChatCompletionChunk = serde_json::from_str(line).unwrap();
        if let Some(ref c) = chunk.choices[0].delta.content {
            text.push_str(c);
        }
        if let Some(fr) = chunk.choices[0].finish_reason {
            finish = Some(fr);
        }
        if let Some(usage) = chunk.usage {
            comp_tokens = usage.completion_tokens;
        }
    }
    (text, finish.expect("missing finish_reason"), comp_tokens)
}

#[tokio::test]
async fn real_metal_qwen35_engine_quantized_oracle_and_chat() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let quant_dir = workspace_root.join("target/oracle/tiny_qwen35_quant/affine4_g64");
    let oracle_path = quant_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping real MetalQwen35Engine test ({} not found)",
            oracle_path.display()
        );
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();

    // 1. Load quantized checkpoint via `MetalQwen35Engine::from_model_dir` (auto-detects Quantized).
    let engine = MetalQwen35Engine::from_model_dir(
        &quant_dir,
        "tiny-qwen35-affine4".to_string(),
        64,
        8,
        KvPrecision::Bf16,
        GdnPrecision::F16,
        WeightStorageMode::SharedSingleSlab,
        WeightPrecision::Bf16,
        false,
    )
    .unwrap();
    assert_eq!(
        engine.model().weight_precision(),
        WeightPrecision::Quantized
    );
    assert_eq!(engine.model().quant_summary(), Some("affine-4bit-g64"));
    let vocab = engine.model().config().vocab_size;
    assert_eq!(vocab, 256);
    assert!(engine.eos_token_ids().contains(&254));
    assert!(engine.eos_token_ids().contains(&255));

    let app = build_router(Arc::new(Mutex::new(Box::new(engine))));

    // Verify /health and /v1/models.
    let (status, _, body) = send_json(&app, Method::GET, "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let health: HealthResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "tiny-qwen35-affine4");

    let (status, _, body) = send_json(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let models: ModelsListResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "tiny-qwen35-affine4");

    // Verify /v1/logprobs matches `oracle.json` to < 1e-4 nats at every position.
    let req_full = json!({
        "token_ids": oracle.prompt,
        "top_k": vocab,
        "start_pos": 0
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(req_full.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(resp["model"], "tiny-qwen35-affine4");
    assert_eq!(resp["prompt_tokens"], oracle.prompt.len());

    let positions = resp["positions"].as_array().unwrap();
    assert_eq!(positions.len(), oracle.prompt.len() - 1);
    for (idx, pos_val) in positions.iter().enumerate() {
        assert_eq!(pos_val["pos"].as_u64().unwrap() as usize, idx);
        let target_tok = oracle.prompt[idx + 1];
        assert_eq!(
            pos_val["target_token_id"].as_u64().unwrap() as u32,
            target_tok
        );

        let (_, oracle_lp) = log_softmax_and_lse(&oracle.prefill_logits[idx]).unwrap();
        let top_k = pos_val["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), vocab);

        let mut got_lp = vec![f64::NEG_INFINITY; vocab];
        let mut sum_exp = 0.0f64;
        for entry in top_k {
            let tid = entry["token_id"].as_u64().unwrap() as usize;
            let lp = entry["logprob"].as_f64().unwrap();
            got_lp[tid] = lp;
            sum_exp += lp.exp();
        }
        assert!(
            (sum_exp - 1.0).abs() < 1e-11,
            "pos {idx}: sum_exp={sum_exp} != 1.0"
        );
        let tail = pos_val["tail_mass"].as_f64().unwrap();
        assert!((0.0..1e-11).contains(&tail), "pos {idx}: tail_mass={tail}");

        let kl: f64 = oracle_lp
            .iter()
            .zip(got_lp.iter())
            .map(|(&p_lp, &q_lp)| p_lp.exp() * (p_lp - q_lp))
            .sum::<f64>()
            .max(0.0);
        assert!(
            kl < 1e-4,
            "pos {idx}: Metal quantized /v1/logprobs KL={kl:.3e} >= 1e-4 nats"
        );
    }

    // Truncated top_k=16 with start_pos=2.
    let req_trunc = json!({
        "token_ids": oracle.prompt,
        "top_k": 16,
        "start_pos": 2
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(req_trunc.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let trunc: Value = serde_json::from_str(&body).unwrap();
    let tpos = trunc["positions"].as_array().unwrap();
    assert_eq!(tpos.len(), oracle.prompt.len() - 3);
    for p in tpos {
        let top_k = p["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), 16);
        let sum_exp: f64 = top_k
            .iter()
            .map(|e| e["logprob"].as_f64().unwrap().exp())
            .sum();
        let tail = p["tail_mass"].as_f64().unwrap();
        assert!(tail > 0.0);
        assert!(((sum_exp + tail) - 1.0).abs() < 1e-11);
    }

    // 2. Attach tiny tokenizer to exercise chained vs streaming chat, rep penalty, stop, and chat logprobs.
    let (tok_dir, tokenizer) = build_tiny_wordlevel_tokenizer("metal_quant", vocab);
    let ctx = Arc::new(MetalContext::new().unwrap());
    let model = Qwen35MetalModel::load_dir_with_precision(
        ctx,
        &quant_dir,
        WeightStorageMode::SharedSingleSlab,
        false,
        WeightPrecision::Bf16,
    )
    .unwrap();
    let chat_engine = MetalQwen35Engine::new(
        model,
        Some(tokenizer),
        "tiny-qwen35-metal-chat".to_string(),
        64,
        8,
        KvPrecision::Bf16,
        GdnPrecision::F16,
    )
    .unwrap();
    let chat_app = build_router(Arc::new(Mutex::new(Box::new(chat_engine))));

    // Greedy non-streaming (chained) vs streaming (1-step) must match identically.
    let greedy_req = json!({
        "messages": [{"role": "user", "content": "w3 w17 w42"}],
        "temperature": 0.0,
        "max_tokens": 6,
        "enable_thinking": false,
        "stream": false
    });
    let (s1, _, b1) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(greedy_req.to_string()),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "b1={b1}");
    let r1: ChatCompletionsResponse = serde_json::from_str(&b1).unwrap();

    let mut greedy_stream_req = greedy_req.clone();
    greedy_stream_req["stream"] = json!(true);
    let (s2, _, b2) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(greedy_stream_req.to_string()),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let (stream_text, stream_finish, stream_comp) = collect_sse_text_and_finish(&b2);
    assert_eq!(stream_text, r1.choices[0].message.content);
    assert_eq!(stream_finish, r1.choices[0].finish_reason);
    assert_eq!(stream_comp, r1.usage.completion_tokens);

    // Stochastic non-streaming (chained, rep_pen=1.0) vs streaming (1-step) with same seed must match identically.
    let stoch_req = json!({
        "messages": [{"role": "user", "content": "w3 w17 w42"}],
        "temperature": 0.9,
        "top_p": 1.0,
        "min_p": 0.05,
        "repetition_penalty": 1.0,
        "seed": 42,
        "max_tokens": 6,
        "enable_thinking": false,
        "stream": false
    });
    let (s3, _, b3) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(stoch_req.to_string()),
    )
    .await;
    assert_eq!(s3, StatusCode::OK, "b3={b3}");
    let r3: ChatCompletionsResponse = serde_json::from_str(&b3).unwrap();

    let mut stoch_stream_req = stoch_req.clone();
    stoch_stream_req["stream"] = json!(true);
    let (s4, _, b4) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(stoch_stream_req.to_string()),
    )
    .await;
    assert_eq!(s4, StatusCode::OK);
    let (s4_text, s4_finish, s4_comp) = collect_sse_text_and_finish(&b4);
    assert_eq!(s4_text, r3.choices[0].message.content);
    assert_eq!(s4_finish, r3.choices[0].finish_reason);
    assert_eq!(s4_comp, r3.usage.completion_tokens);

    // Repetition penalty + stop sequence parity across non-streaming and streaming.
    let rep_req = json!({
        "messages": [{"role": "user", "content": "w3 w17 w42"}],
        "temperature": 0.9,
        "top_p": 1.0,
        "min_p": 0.05,
        "repetition_penalty": 1.05,
        "seed": 7,
        "max_tokens": 6,
        "enable_thinking": false,
        "stream": false
    });
    let (s5, _, b5) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(rep_req.to_string()),
    )
    .await;
    assert_eq!(s5, StatusCode::OK, "b5={b5}");
    let r5: ChatCompletionsResponse = serde_json::from_str(&b5).unwrap();

    let mut rep_stream_req = rep_req.clone();
    rep_stream_req["stream"] = json!(true);
    let (s6, _, b6) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(rep_stream_req.to_string()),
    )
    .await;
    assert_eq!(s6, StatusCode::OK);
    let (s6_text, s6_finish, s6_comp) = collect_sse_text_and_finish(&b6);
    assert_eq!(s6_text, r5.choices[0].message.content);
    assert_eq!(s6_finish, r5.choices[0].finish_reason);
    assert_eq!(s6_comp, r5.usage.completion_tokens);

    // Nucleus top_p < 1.0 parity across non-streaming and streaming (steps 1 token at a time).
    let topp_req = json!({
        "messages": [{"role": "user", "content": "w3 w17 w42"}],
        "temperature": 0.8,
        "top_p": 0.8,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "seed": 11,
        "max_tokens": 5,
        "enable_thinking": false,
        "stream": false
    });
    let (tp1, _, tpb1) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(topp_req.to_string()),
    )
    .await;
    assert_eq!(tp1, StatusCode::OK, "tpb1={tpb1}");
    let tpr1: ChatCompletionsResponse = serde_json::from_str(&tpb1).unwrap();

    let mut topp_stream_req = topp_req.clone();
    topp_stream_req["stream"] = json!(true);
    let (tp2, _, tpb2) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(topp_stream_req.to_string()),
    )
    .await;
    assert_eq!(tp2, StatusCode::OK);
    let (tp_text, tp_finish, tp_comp) = collect_sse_text_and_finish(&tpb2);
    assert_eq!(tp_text, tpr1.choices[0].message.content);
    assert_eq!(tp_finish, tpr1.choices[0].finish_reason);
    assert_eq!(tp_comp, tpr1.usage.completion_tokens);

    assert!(
        r1.usage.completion_tokens >= 2,
        "expected >= 2 greedy tokens, got {:?}",
        r1.choices[0].message.content
    );
    let stop_word = r1.choices[0]
        .message
        .content
        .split_whitespace()
        .nth(1)
        .expect("at least 2 whitespace-separated tokens");
    {
        let stop_req = json!({
            "messages": [{"role": "user", "content": "w3 w17 w42"}],
            "temperature": 0.0,
            "max_tokens": 6,
            "stop": stop_word,
            "enable_thinking": false,
            "stream": false
        });
        let (st1, _, sb1) = send_json(
            &chat_app,
            Method::POST,
            "/v1/chat/completions",
            Some(stop_req.to_string()),
        )
        .await;
        assert_eq!(st1, StatusCode::OK);
        let sr1: ChatCompletionsResponse = serde_json::from_str(&sb1).unwrap();
        assert_eq!(sr1.choices[0].finish_reason, FinishReason::Stop);
        assert!(!sr1.choices[0].message.content.contains(stop_word));

        let mut stop_stream = stop_req.clone();
        stop_stream["stream"] = json!(true);
        let (st2, _, sb2) = send_json(
            &chat_app,
            Method::POST,
            "/v1/chat/completions",
            Some(stop_stream.to_string()),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        let (st_text, st_finish, _) = collect_sse_text_and_finish(&sb2);
        assert_eq!(st_text, sr1.choices[0].message.content);
        assert_eq!(st_finish, FinishReason::Stop);
    }

    // Chat-mode /v1/logprobs on Metal.
    let lp_chat = json!({
        "messages": [{"role": "user", "content": "w3 w17"}],
        "completion": "w42 w7",
        "enable_thinking": false,
        "top_k": vocab
    });
    let (slp, _, blp) = send_json(
        &chat_app,
        Method::POST,
        "/v1/logprobs",
        Some(lp_chat.to_string()),
    )
    .await;
    assert_eq!(slp, StatusCode::OK, "blp={blp}");
    let lp_val: Value = serde_json::from_str(&blp).unwrap();
    assert!(!lp_val["positions"].as_array().unwrap().is_empty());

    // Oversized prompt (> max_seq = 64) returns HTTP 400.
    let long_prompt = (0..80)
        .map(|i| format!("w{}", (i % 100) + 1))
        .collect::<Vec<_>>()
        .join(" ");
    let over_req = json!({
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 4
    });
    let (sover, _, bover) = send_json(
        &chat_app,
        Method::POST,
        "/v1/chat/completions",
        Some(over_req.to_string()),
    )
    .await;
    assert_eq!(sover, StatusCode::BAD_REQUEST, "bover={bover}");

    let _ = std::fs::remove_dir_all(&tok_dir);
}

#[tokio::test]
async fn real_metal_inkling2_engine_mixed_quant_oracle_and_chat() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let quant_dir = workspace_root.join("target/oracle/tiny_inkling2_quant");
    let oracle_path = quant_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping real Metal Inkling-2 test ({} not found)",
            oracle_path.display()
        );
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();

    let engine = MetalQwen35Engine::from_model_dir(
        &quant_dir,
        "tiny-inkling2-quant".to_string(),
        64,
        8,
        KvPrecision::F32,
        GdnPrecision::F16,
        WeightStorageMode::SharedSingleSlab,
        WeightPrecision::Bf16,
        false,
    )
    .unwrap();
    assert_eq!(
        engine.model().weight_precision(),
        WeightPrecision::Quantized
    );
    assert!(
        engine
            .model()
            .quant_summary()
            .is_some_and(|s| s.contains("nvfp4") && s.contains("mxfp8") && s.contains("affine"))
    );
    let eff_vocab = engine.model().config().effective_vocab_size();
    assert_eq!(eff_vocab, 240);
    // Regression check for enable_thinking dispatch routing (not swapped with add_generation_prompt).
    let no_think =
        engine
            .model()
            .format_chat(&[merlin_model::ChatMessage::user("hi")], true, false);
    assert!(
        no_think.contains("Thinking effort level: 0<|end_message|>"),
        "enable_thinking=false must set Thinking effort level: 0, got: {no_think:?}"
    );
    let with_think =
        engine
            .model()
            .format_chat(&[merlin_model::ChatMessage::user("hi")], true, true);
    assert!(
        with_think.contains("Thinking effort level: 0.9<|end_message|>"),
        "enable_thinking=true must set Thinking effort level: 0.9, got: {with_think:?}"
    );

    let app = build_router(Arc::new(Mutex::new(Box::new(engine))));

    // 1. /health and /v1/models
    let (status, _, body) = send_json(&app, Method::GET, "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let health: HealthResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "tiny-inkling2-quant");

    let (status, _, body) = send_json(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let models: ModelsListResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "tiny-inkling2-quant");

    // 2. /v1/logprobs vs MLX oracle (< 1e-4 nats KL at every position)
    let req_full = json!({
        "token_ids": oracle.prompt,
        "top_k": eff_vocab,
        "start_pos": 0
    });
    let (status, _, body) = send_json(
        &app,
        Method::POST,
        "/v1/logprobs",
        Some(req_full.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let resp: Value = serde_json::from_str(&body).unwrap();
    let positions = resp["positions"].as_array().unwrap();
    assert_eq!(positions.len(), oracle.prompt.len() - 1);
    for (idx, pos_val) in positions.iter().enumerate() {
        let (_, oracle_lp) = log_softmax_and_lse(&oracle.prefill_logits[idx]).unwrap();
        let top_k = pos_val["top_k"].as_array().unwrap();
        assert_eq!(top_k.len(), eff_vocab);
        let mut got_lp = vec![f64::NEG_INFINITY; eff_vocab];
        for entry in top_k {
            let tid = entry["token_id"].as_u64().unwrap() as usize;
            got_lp[tid] = entry["logprob"].as_f64().unwrap();
        }
        let kl: f64 = oracle_lp
            .iter()
            .zip(got_lp.iter())
            .map(|(&p_lp, &q_lp)| p_lp.exp() * (p_lp - q_lp))
            .sum::<f64>()
            .max(0.0);
        assert!(
            kl < 1e-4,
            "Inkling-2 pos {idx}: /v1/logprobs KL={kl:.3e} >= 1e-4 nats"
        );
    }

    // 3. Streaming SSE vs non-streaming greedy and stochastic T=0.6 min_p=0.05 parity
    let (tok_dir, tokenizer) = build_tiny_wordlevel_tokenizer("metal_inkling2", eff_vocab);
    let ctx = Arc::new(MetalContext::new().unwrap());
    let model = MerlinMetalModel::load_dir_with_precision(
        ctx,
        &quant_dir,
        WeightStorageMode::SharedSingleSlab,
        false,
        WeightPrecision::Bf16,
    )
    .unwrap();
    let chat_engine = MetalQwen35Engine::new_merlin(
        model,
        Some(tokenizer),
        "tiny-inkling2-chat".to_string(),
        64,
        8,
        KvPrecision::Bf16,
        GdnPrecision::F16,
    )
    .unwrap();
    let chat_app = build_router(Arc::new(Mutex::new(Box::new(chat_engine))));

    for (temp, min_p, seed) in [(0.0, 0.0, 0u64), (0.6, 0.0, 42), (0.6, 0.05, 99)] {
        let req = json!({
            "messages": [{"role": "user", "content": "w3 w17 w42"}],
            "temperature": temp,
            "top_p": 1.0,
            "min_p": min_p,
            "repetition_penalty": 1.0,
            "seed": seed,
            "max_tokens": 6,
            "enable_thinking": false,
            "stream": false
        });
        let (s1, _, b1) = send_json(
            &chat_app,
            Method::POST,
            "/v1/chat/completions",
            Some(req.to_string()),
        )
        .await;
        assert_eq!(s1, StatusCode::OK, "b1={b1}");
        let r1: ChatCompletionsResponse = serde_json::from_str(&b1).unwrap();

        let mut stream_req = req.clone();
        stream_req["stream"] = json!(true);
        let (s2, _, b2) = send_json(
            &chat_app,
            Method::POST,
            "/v1/chat/completions",
            Some(stream_req.to_string()),
        )
        .await;
        assert_eq!(s2, StatusCode::OK, "b2={b2}");
        let (stream_text, stream_finish, stream_comp) = collect_sse_text_and_finish(&b2);
        assert_eq!(stream_text, r1.choices[0].message.content);
        assert_eq!(stream_finish, r1.choices[0].finish_reason);
        assert_eq!(stream_comp, r1.usage.completion_tokens);
    }

    let _ = std::fs::remove_dir_all(&tok_dir);
}
