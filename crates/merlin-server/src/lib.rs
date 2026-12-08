//! Minimal `axum` HTTP server for Merlin (`/v1/chat/completions`, `/v1/logprobs`, `/v1/models`, `/health`).

pub mod engine;
pub mod metal;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{FromRequest, Request, State, rejection::JsonRejection};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use merlin_model::{ChatMessage, Role};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::sync::{Semaphore, mpsc};

pub use engine::{
    CpuQwen35Engine, EngineError, FinishReason, GenerateOutput, GenerateRequest, InferenceEngine,
    LogprobsInput, LogprobsOutput, LogprobsRequest, PositionLogprobs, StreamStopBuffer,
    TokenLogprob, compute_position_logprobs,
};
pub use metal::MetalQwen35Engine;

const DEFAULT_MAX_TOKENS: usize = 512;
const DEFAULT_LOGPROBS_TOP_K: usize = 128;

static PID_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Writes the current process PID to an optional file on startup and removes it on drop.
///
/// Uses atomic temp-file + rename so external memory monitors (e.g. `proc_pid_rusage`)
/// never observe a partially written PID file.
#[derive(Debug)]
pub struct PidFileGuard {
    path: Option<PathBuf>,
    inode: Option<(u64, u64)>,
}

impl PidFileGuard {
    pub fn new(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::create(Some(path.as_ref().to_path_buf()))
    }

    pub fn create(path: Option<PathBuf>) -> std::io::Result<Self> {
        let mut inode = None;
        if let Some(ref p) = path {
            let file_name = p
                .file_name()
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("pid file path must end in a file name: {}", p.display()),
                    )
                })?
                .to_string_lossy()
                .into_owned();
            if let Some(parent) = p.parent().filter(|parent| !parent.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pid = std::process::id();
            let now_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut created: Option<(PathBuf, std::fs::File)> = None;
            for attempt in 0..16u32 {
                let seq = PID_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp =
                    p.with_file_name(format!(".{file_name}.tmp.{pid}.{now_ns}.{seq}.{attempt}"));
                match OpenOptions::new().write(true).create_new(true).open(&tmp) {
                    Ok(f) => {
                        created = Some((tmp, f));
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e),
                }
            }
            let (tmp, mut file) = created.ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "failed to create unique temporary pid file",
                )
            })?;
            let write_res = (|| -> std::io::Result<(u64, u64)> {
                writeln!(file, "{pid}")?;
                file.flush()?;
                let meta = file.metadata()?;
                Ok((meta.dev(), meta.ino()))
            })();
            drop(file);
            let dev_ino = match write_res {
                Ok(id) => id,
                Err(err) => {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(err);
                }
            };
            if let Err(err) = std::fs::rename(&tmp, p) {
                let _ = std::fs::remove_file(&tmp);
                return Err(err);
            }
            inode = Some(dev_ino);
        }
        Ok(Self { path, inode })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        if let (Some(p), Some((dev, ino))) = (&self.path, self.inode)
            && let Ok(meta) = std::fs::symlink_metadata(p)
            && meta.dev() == dev
            && meta.ino() == ino
        {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiRole {
    System,
    User,
    Assistant,
}

impl From<ApiRole> for Role {
    fn from(role: ApiRole) -> Self {
        match role {
            ApiRole::System => Role::System,
            ApiRole::User => Role::User,
            ApiRole::Assistant => Role::Assistant,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiChatMessage {
    pub role: ApiRole,
    pub content: String,
}

impl From<&ApiChatMessage> for ChatMessage {
    fn from(msg: &ApiChatMessage) -> Self {
        ChatMessage {
            role: msg.role.into(),
            content: msg.content.clone(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) if !s.is_empty() => vec![s],
            Self::Single(_) => Vec::new(),
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ApiChatMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: AssistantMessage,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogprobsHttpRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub messages: Option<Vec<ApiChatMessage>>,
    #[serde(default)]
    pub completion: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub start_pos: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogprobsHttpResponse {
    pub model: String,
    pub prompt_tokens: usize,
    pub positions: Vec<PositionLogprobs>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub error: ApiErrorDetail,
}

#[derive(Debug)]
enum ApiError {
    BadRequest(String),
    Internal(String),
}

impl From<EngineError> for ApiError {
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::InvalidRequest(msg) => Self::BadRequest(msg),
            other => Self::Internal(other.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, error_type, message) = match self {
            Self::BadRequest(msg) => (StatusCode::BAD_REQUEST, "invalid_request_error", msg),
            Self::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg),
        };
        let body = ApiErrorBody {
            error: ApiErrorDetail {
                message,
                error_type: error_type.to_string(),
            },
        };
        (status, Json(body)).into_response()
    }
}

struct ValidatedJson<T>(T);

impl<S, T> FromRequest<S> for ValidatedJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
    Json<T>: FromRequest<S, Rejection = JsonRejection>,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(Self(val)),
            Err(rej) => Err(ApiError::BadRequest(rej.body_text())),
        }
    }
}

struct AppState {
    engine: Arc<Mutex<Box<dyn InferenceEngine>>>,
    model_id: Arc<str>,
    gate: Arc<Semaphore>,
    next_id: AtomicU64,
}

impl AppState {
    fn next_completion_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-{n}")
    }
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Validate and normalize a `/v1/chat/completions` payload into an engine `GenerateRequest`.
pub fn validate_chat_request(
    req: ChatCompletionsRequest,
) -> Result<(GenerateRequest, bool), String> {
    if req.messages.is_empty() {
        return Err("messages must be non-empty".to_string());
    }

    let temperature = req.temperature.unwrap_or(0.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!(
            "temperature must be finite and >= 0.0, got {temperature}"
        ));
    }

    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(format!(
            "top_p must be finite and in (0.0, 1.0], got {top_p}"
        ));
    }

    let min_p = req.min_p.unwrap_or(0.0);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(format!(
            "min_p must be finite and in [0.0, 1.0], got {min_p}"
        ));
    }

    let repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err(format!(
            "repetition_penalty must be finite and > 0.0, got {repetition_penalty}"
        ));
    }

    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens < 1 {
        return Err("max_tokens must be >= 1".to_string());
    }

    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.enable_thinking)
        })
        .unwrap_or(false);

    let stop = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let stream = req.stream.unwrap_or(false);

    let gen_req = GenerateRequest {
        messages: req.messages.iter().map(ChatMessage::from).collect(),
        temperature,
        top_p,
        min_p,
        repetition_penalty,
        max_tokens,
        seed: req.seed.unwrap_or(0),
        enable_thinking,
        stop,
        stream,
    };
    Ok((gen_req, stream))
}

/// Validate and normalize a `/v1/logprobs` payload into an engine `LogprobsRequest`.
pub fn validate_logprobs_request(req: LogprobsHttpRequest) -> Result<LogprobsRequest, String> {
    let start_pos = req.start_pos.unwrap_or(0);
    let top_k = req.top_k.unwrap_or(DEFAULT_LOGPROBS_TOP_K);

    let input = match (req.token_ids, req.messages, req.completion) {
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
            return Err(
                "specify either `token_ids` or `messages` + `completion`, not both".to_string(),
            );
        }
        (Some(ids), None, None) => {
            if ids.len() < 2 {
                return Err("token_ids must have length >= 2".to_string());
            }
            if start_pos >= ids.len() - 1 {
                return Err(format!(
                    "start_pos {start_pos} must be < token_ids.len() - 1 ({})",
                    ids.len() - 1
                ));
            }
            LogprobsInput::TokenIds(ids)
        }
        (None, Some(messages), Some(completion)) => {
            if messages.is_empty() {
                return Err("messages must be non-empty".to_string());
            }
            let enable_thinking = req
                .enable_thinking
                .or_else(|| {
                    req.chat_template_kwargs
                        .as_ref()
                        .and_then(|kw| kw.enable_thinking)
                })
                .unwrap_or(false);
            LogprobsInput::Chat {
                messages: messages.iter().map(ChatMessage::from).collect(),
                completion,
                enable_thinking,
            }
        }
        (None, Some(_), None) => {
            return Err("`completion` is required when `messages` is provided".to_string());
        }
        (None, None, Some(_)) => {
            return Err("`messages` is required when `completion` is provided".to_string());
        }
        (None, None, None) => {
            return Err("must specify either `token_ids` or `messages` + `completion`".to_string());
        }
    };

    Ok(LogprobsRequest {
        input,
        top_k,
        start_pos,
    })
}

/// Build the `axum` router exposing `/health`, `/v1/models`, `/v1/chat/completions`, and `/v1/logprobs`.
pub fn build_router(engine: Arc<Mutex<Box<dyn InferenceEngine>>>) -> Router {
    let model_id: Arc<str> = {
        let guard = engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::from(guard.model_id())
    };
    let state = Arc::new(AppState {
        engine,
        model_id,
        gate: Arc::new(Semaphore::new(1)),
        next_id: AtomicU64::new(1),
    });

    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/logprobs", post(handle_logprobs))
        .with_state(state)
}

/// Serve the Merlin HTTP API on an already-bound `TcpListener`.
pub async fn serve_tcp(
    listener: tokio::net::TcpListener,
    engine: Arc<Mutex<Box<dyn InferenceEngine>>>,
) -> Result<(), std::io::Error> {
    let router = build_router(engine);
    axum::serve(listener, router).await
}

/// Serve the Merlin HTTP API with a graceful shutdown signal.
pub async fn serve_tcp_with_shutdown<F>(
    listener: tokio::net::TcpListener,
    engine: Arc<Mutex<Box<dyn InferenceEngine>>>,
    signal: F,
) -> Result<(), std::io::Error>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let router = build_router(engine);
    axum::serve(listener, router)
        .with_graceful_shutdown(signal)
        .await
}

async fn handle_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        model: state.model_id.to_string(),
    })
}

async fn handle_models(State(state): State<Arc<AppState>>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list".to_string(),
        data: vec![ModelObject {
            id: state.model_id.to_string(),
            object: "model".to_string(),
            owned_by: "merlin".to_string(),
        }],
    })
}

enum StreamMsg {
    Delta(String),
    Done(GenerateOutput),
    Err(EngineError),
}

struct StreamMeta {
    id: String,
    created: u64,
    model: String,
}

impl StreamMeta {
    fn chunk_event(
        &self,
        delta: ChatDelta,
        finish_reason: Option<FinishReason>,
        usage: Option<Usage>,
    ) -> Event {
        let payload = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage,
        };
        let json = serde_json::to_string(&payload).unwrap_or_default();
        Event::default().data(json)
    }

    fn done_event() -> Event {
        Event::default().data("[DONE]")
    }
}

async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    ValidatedJson(payload): ValidatedJson<ChatCompletionsRequest>,
) -> Result<Response, ApiError> {
    let (gen_req, is_stream) = validate_chat_request(payload).map_err(ApiError::BadRequest)?;
    let permit = state
        .gate
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| ApiError::Internal("engine gate closed".to_string()))?;

    let id = state.next_completion_id();
    let created = unix_timestamp_secs();
    let model = state.model_id.to_string();

    if !is_stream {
        let engine = Arc::clone(&state.engine);
        let output = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut guard = engine
                .lock()
                .map_err(|_| EngineError::Internal("engine mutex poisoned".to_string()))?;
            guard.generate(&gen_req, &mut |_| {})
        })
        .await
        .map_err(|e| ApiError::Internal(format!("inference task failed: {e}")))??;

        let resp = ChatCompletionsResponse {
            id,
            object: "chat.completion".to_string(),
            created,
            model,
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant".to_string(),
                    content: output.text,
                },
                finish_reason: output.finish_reason,
            }],
            usage: Usage {
                prompt_tokens: output.prompt_tokens,
                completion_tokens: output.completion_tokens,
                total_tokens: output.prompt_tokens + output.completion_tokens,
            },
        };
        return Ok(Json(resp).into_response());
    }

    let (tx, mut rx) = mpsc::channel::<StreamMsg>(64);
    let engine = Arc::clone(&state.engine);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut guard = match engine.lock() {
            Ok(g) => g,
            Err(_) => {
                let _ = tx.blocking_send(StreamMsg::Err(EngineError::Internal(
                    "engine mutex poisoned".to_string(),
                )));
                return;
            }
        };
        let res = guard.generate(&gen_req, &mut |delta| {
            if !delta.is_empty() {
                let _ = tx.blocking_send(StreamMsg::Delta(delta.to_string()));
            }
        });
        match res {
            Ok(out) => {
                let _ = tx.blocking_send(StreamMsg::Done(out));
            }
            Err(err) => {
                let _ = tx.blocking_send(StreamMsg::Err(err));
            }
        }
    });

    // Await first message so prefill/setup errors surface as proper HTTP 4xx/5xx before SSE begins.
    let first = match rx.recv().await {
        Some(StreamMsg::Err(err)) => return Err(ApiError::from(err)),
        Some(msg) => msg,
        None => {
            return Err(ApiError::Internal(
                "inference task terminated unexpectedly".to_string(),
            ));
        }
    };

    let meta = StreamMeta { id, created, model };
    let mut pending = VecDeque::with_capacity(3);
    pending.push_back(meta.chunk_event(
        ChatDelta {
            role: Some("assistant".to_string()),
            content: None,
        },
        None,
        None,
    ));

    let mut finished = false;
    match first {
        StreamMsg::Delta(text) => {
            pending.push_back(meta.chunk_event(
                ChatDelta {
                    role: None,
                    content: Some(text),
                },
                None,
                None,
            ));
        }
        StreamMsg::Done(out) => {
            pending.push_back(meta.chunk_event(
                ChatDelta::default(),
                Some(out.finish_reason),
                Some(Usage {
                    prompt_tokens: out.prompt_tokens,
                    completion_tokens: out.completion_tokens,
                    total_tokens: out.prompt_tokens + out.completion_tokens,
                }),
            ));
            pending.push_back(StreamMeta::done_event());
            finished = true;
        }
        StreamMsg::Err(_) => unreachable!("handled above"),
    }

    let sse_stream = stream::unfold(
        (pending, rx, finished, meta),
        |(mut pending, mut rx, mut finished, meta)| async move {
            if let Some(ev) = pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), (pending, rx, finished, meta)));
            }
            if finished {
                return None;
            }
            match rx.recv().await {
                Some(StreamMsg::Delta(text)) => {
                    let ev = meta.chunk_event(
                        ChatDelta {
                            role: None,
                            content: Some(text),
                        },
                        None,
                        None,
                    );
                    Some((Ok(ev), (pending, rx, finished, meta)))
                }
                Some(StreamMsg::Done(out)) => {
                    let ev = meta.chunk_event(
                        ChatDelta::default(),
                        Some(out.finish_reason),
                        Some(Usage {
                            prompt_tokens: out.prompt_tokens,
                            completion_tokens: out.completion_tokens,
                            total_tokens: out.prompt_tokens + out.completion_tokens,
                        }),
                    );
                    pending.push_back(StreamMeta::done_event());
                    finished = true;
                    Some((Ok(ev), (pending, rx, finished, meta)))
                }
                Some(StreamMsg::Err(err)) => {
                    let body = ApiErrorBody {
                        error: ApiErrorDetail {
                            message: err.to_string(),
                            error_type: "server_error".to_string(),
                        },
                    };
                    let ev =
                        Event::default().data(serde_json::to_string(&body).unwrap_or_default());
                    finished = true;
                    Some((Ok(ev), (pending, rx, finished, meta)))
                }
                None => {
                    let body = ApiErrorBody {
                        error: ApiErrorDetail {
                            message: "inference task terminated unexpectedly".to_string(),
                            error_type: "server_error".to_string(),
                        },
                    };
                    let ev =
                        Event::default().data(serde_json::to_string(&body).unwrap_or_default());
                    finished = true;
                    Some((Ok(ev), (pending, rx, finished, meta)))
                }
            }
        },
    );

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

async fn handle_logprobs(
    State(state): State<Arc<AppState>>,
    ValidatedJson(payload): ValidatedJson<LogprobsHttpRequest>,
) -> Result<Json<LogprobsHttpResponse>, ApiError> {
    let lp_req = validate_logprobs_request(payload).map_err(ApiError::BadRequest)?;
    let permit = state
        .gate
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| ApiError::Internal("engine gate closed".to_string()))?;

    let engine = Arc::clone(&state.engine);
    let output = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut guard = engine
            .lock()
            .map_err(|_| EngineError::Internal("engine mutex poisoned".to_string()))?;
        guard.logprobs(&lp_req)
    })
    .await
    .map_err(|e| ApiError::Internal(format!("logprobs task failed: {e}")))??;

    Ok(Json(LogprobsHttpResponse {
        model: state.model_id.to_string(),
        prompt_tokens: output.prompt_tokens,
        positions: output.positions,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_chat_req() -> ChatCompletionsRequest {
        ChatCompletionsRequest {
            model: None,
            messages: vec![ApiChatMessage {
                role: ApiRole::User,
                content: "hi".to_string(),
            }],
            temperature: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            max_tokens: None,
            seed: None,
            enable_thinking: None,
            chat_template_kwargs: None,
            stop: None,
            stream: None,
        }
    }

    #[test]
    fn validate_chat_rejects_nan_infinity_and_out_of_range_params() {
        let mut r = minimal_chat_req();
        r.temperature = Some(f32::NAN);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.temperature = Some(f32::INFINITY);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.temperature = Some(-0.1);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.top_p = Some(0.0);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.top_p = Some(1.1);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.min_p = Some(-0.01);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.min_p = Some(1.01);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.repetition_penalty = Some(0.0);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.max_tokens = Some(0);
        assert!(validate_chat_request(r).is_err());

        let mut r = minimal_chat_req();
        r.messages.clear();
        assert!(validate_chat_request(r).is_err());
    }

    #[test]
    fn pid_file_guard_writes_pid_and_cleans_up_on_drop() {
        let dir =
            std::env::temp_dir().join(format!("merlin_server_pid_unit_{}", std::process::id()));
        let pid_path = dir.join("server.pid");
        let _ = std::fs::remove_dir_all(&dir);

        {
            let guard = PidFileGuard::create(Some(pid_path.clone())).unwrap();
            assert_eq!(guard.path(), Some(pid_path.as_path()));
            let raw = std::fs::read_to_string(&pid_path).unwrap();
            assert_eq!(raw.trim(), std::process::id().to_string());
        }
        assert!(!pid_path.exists());

        let none_guard = PidFileGuard::create(None).unwrap();
        assert!(none_guard.path().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
