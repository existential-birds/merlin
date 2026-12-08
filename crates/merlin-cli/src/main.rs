use std::collections::BTreeSet;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::{Parser, Subcommand};
use merlin_metal::{MetalContext, current_phys_footprint_bytes, peak_phys_footprint_bytes};
use merlin_model::{
    ChatMessage, GdnPrecision, KvPrecision, MerlinMetalModel, MerlinMetalSession, MerlinTokenizer,
    WeightPrecision, WeightStorageMode,
};
use merlin_ops::SamplingParams;
use merlin_ops::cpu_ref::log_softmax_and_lse;
use merlin_server::{
    CpuQwen35Engine, InferenceEngine, MetalQwen35Engine, PidFileGuard, serve_tcp_with_shutdown,
};
use merlin_weights::{inspect_checkpoint, resolve_model_dir};
use serde::Deserialize;

#[derive(Parser)]
#[command(
    name = "merlin",
    about = "Native Rust + Metal text-only LLM inference engine for Apple Silicon"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Probe Apple Silicon Metal GPU capabilities, copy bandwidth, and BF16 GEMV throughput.
    Probe {
        /// Copy buffer size in MiB (total traffic = 2x buffer size).
        #[arg(long, default_value_t = 256)]
        copy_mb: usize,
        /// Number of timed iterations per microbenchmark.
        #[arg(long, default_value_t = 9)]
        iters: usize,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Inspect a local checkpoint directory or cached HF repo ID (e.g. `Qwen/Qwen3.5-4B`).
    Inspect {
        /// Local checkpoint path or cached Hugging Face repo ID (`org/repo`).
        model: PathBuf,
        /// Metal memory bandwidth assumption (GB/s) for decode ceiling estimate.
        #[arg(long, default_value_t = 440.0)]
        bw_gbs: f64,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Generate text on Apple Silicon Metal (one-shot prompt, piped stdin, or interactive chat REPL).
    Run {
        /// Local checkpoint path or cached Hugging Face repo ID (`org/repo`).
        model: PathBuf,
        /// Optional positional prompt text (omit for piped stdin or interactive chat REPL).
        #[arg(value_name = "PROMPT")]
        prompt_arg: Option<String>,
        /// User prompt text (alternative to positional PROMPT).
        #[arg(long, short = 'p', conflicts_with = "prompt_arg")]
        prompt: Option<String>,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Maximum number of generated tokens per turn.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Sampling temperature (`0.0` = greedy argmax).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-p nucleus threshold (`1.0` = disabled).
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Min-p threshold relative to peak probability (`0.0` = zero-logit FlashSampling when T > 0).
        #[arg(long, default_value_t = 0.05)]
        min_p: f32,
        /// HF-style repetition penalty (`1.0` = disabled).
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        /// Deterministic Philox-4x32-10 RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Enable `<think>` reasoning block in Qwen3.5 chat template.
        #[arg(long)]
        thinking: bool,
        /// Send raw prompt without wrapping in Qwen3.5 chat template.
        #[arg(long)]
        raw: bool,
        /// Maximum sequence length for static KV cache arena.
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        /// Pack weights into near-lossless BF12 (`BF8+M4`, `<1e-3` row rel L2 gate) with greedy Cauchy-Schwarz `lm_head`.
        #[arg(long)]
        bf12: bool,
        /// Number of GPU-chained decode steps per MTLCommandBuffer (`1..=32`).
        #[arg(long, default_value_t = 1, help_heading = "Diagnostics")]
        chain: usize,
        /// Store KV cache in FP32 instead of BF16.
        #[arg(long, help_heading = "Diagnostics")]
        kv_f32: bool,
        /// Store GDN recurrent state in FP32 (`50.3 MB`) instead of SLC-resident FP16 (`25.2 MB`).
        #[arg(long, help_heading = "Diagnostics")]
        gdn_f32: bool,
        /// Pack single-slab weights in StorageModePrivate instead of StorageModeShared.
        #[arg(long, help_heading = "Diagnostics")]
        private_weights: bool,
        /// Allow macOS Unified Buffer Cache during weight loading (disables default `F_NOCACHE`).
        #[arg(long, help_heading = "Diagnostics")]
        os_cache: bool,
    },
    /// Benchmark prefill and decode throughput (`tok/s`, GPU ms, achieved GB/s, peak `phys_footprint`).
    Bench {
        /// Local checkpoint path or cached Hugging Face repo ID (`org/repo`).
        model: PathBuf,
        /// Synthetic prompt length in tokens for prefill timing.
        #[arg(long, default_value_t = 32)]
        prompt_len: usize,
        /// Number of generated decode tokens to time.
        #[arg(long, default_value_t = 128)]
        gen_tokens: usize,
        /// Pack weights into near-lossless BF12 (`BF8+M4`, `<1e-3` row rel L2 gate) with greedy Cauchy-Schwarz `lm_head`.
        #[arg(long)]
        bf12: bool,
        /// Number of GPU-chained decode steps per MTLCommandBuffer (`1..=32`).
        #[arg(long, default_value_t = 8)]
        chain: usize,
        /// Sampling temperature (`0.0` = fused zero-logit-buffer greedy, `> 0` = GPU Philox / FlashSampling).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Min-p threshold when `temperature > 0` (`0.0` uses zero-logit-buffer FlashSampling).
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        /// Maximum sequence length for static KV cache arena.
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        /// Store KV cache in FP32 instead of BF16.
        #[arg(long, help_heading = "Diagnostics")]
        kv_f32: bool,
        /// Store GDN recurrent state in FP32 (`50.3 MB`) instead of SLC-resident FP16 (`25.2 MB`).
        #[arg(long, help_heading = "Diagnostics")]
        gdn_f32: bool,
        /// Pack single-slab weights in StorageModePrivate instead of StorageModeShared.
        #[arg(long, help_heading = "Diagnostics")]
        private_weights: bool,
        /// Allow macOS Unified Buffer Cache during weight loading (disables default `F_NOCACHE`).
        #[arg(long, help_heading = "Diagnostics")]
        os_cache: bool,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Verify teacher-forced KL divergence and greedy parity against an `mlx-vlm` oracle JSON.
    Kl {
        /// Local checkpoint path or cached Hugging Face repo ID (`org/repo`).
        model: PathBuf,
        /// Path to oracle JSON produced by `scripts/dump_qwen35_oracle.py`.
        #[arg(long)]
        oracle: PathBuf,
        /// Also verify 256-token greedy parity and measure decode tok/s.
        #[arg(long)]
        verify_greedy: bool,
        /// Number of GPU-chained steps for greedy verification (`1..=32`).
        #[arg(long, default_value_t = 8)]
        chain: usize,
        /// Pack weights into near-lossless BF12 (`BF8+M4`, `<1e-3` row rel L2 gate) with greedy Cauchy-Schwarz `lm_head`.
        #[arg(long)]
        bf12: bool,
        /// Store KV cache in FP32 instead of BF16.
        #[arg(long, help_heading = "Diagnostics")]
        kv_f32: bool,
        /// Store GDN recurrent state in FP32 (`50.3 MB`) instead of SLC-resident FP16 (`25.2 MB`).
        #[arg(long, help_heading = "Diagnostics")]
        gdn_f32: bool,
        /// Pack single-slab weights in StorageModePrivate instead of StorageModeShared.
        #[arg(long, help_heading = "Diagnostics")]
        private_weights: bool,
        /// Allow macOS Unified Buffer Cache during weight loading (disables default `F_NOCACHE`).
        #[arg(long, help_heading = "Diagnostics")]
        os_cache: bool,
    },
    /// Serve an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/logprobs`, `/v1/models`, `/health`).
    Serve {
        /// Local checkpoint path or cached Hugging Face repo ID (`org/repo`).
        model: PathBuf,
        /// Bind host address for the HTTP listener.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port for the HTTP listener.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Override model ID exposed by `/v1/models` and response `model` fields (defaults to checkpoint spec).
        #[arg(long)]
        model_name: Option<String>,
        /// Maximum sequence length for static KV cache arena.
        #[arg(long, default_value_t = 8192)]
        max_seq: usize,
        /// Number of GPU-chained decode steps per MTLCommandBuffer (`1..=32`).
        #[arg(long, default_value_t = 8)]
        chain: usize,
        /// Pack weights into near-lossless BF12 (`BF8+M4`, `<1e-3` row rel L2 gate) with greedy Cauchy-Schwarz `lm_head`.
        #[arg(long)]
        bf12: bool,
        /// Store KV cache in FP32 instead of BF16.
        #[arg(long, help_heading = "Diagnostics")]
        kv_f32: bool,
        /// Store GDN recurrent state in FP32 (`50.3 MB`) instead of SLC-resident FP16 (`25.2 MB`).
        #[arg(long, help_heading = "Diagnostics")]
        gdn_f32: bool,
        /// Pack single-slab weights in StorageModePrivate instead of StorageModeShared.
        #[arg(long, help_heading = "Diagnostics")]
        private_weights: bool,
        /// Allow macOS Unified Buffer Cache during weight loading (disables default `F_NOCACHE`).
        #[arg(long, help_heading = "Diagnostics")]
        os_cache: bool,
        /// Write server PID atomically to this file on startup and remove on graceful shutdown.
        #[arg(long)]
        pid_file: Option<PathBuf>,
        /// Run on the pure-CPU reference backend instead of Metal GPU (for debugging).
        #[arg(long, help_heading = "Diagnostics")]
        cpu: bool,
    },
}

/// UTF-8-safe incremental token-stream printer.
///
/// Multi-byte characters (CJK, emoji, em-dashes, curly quotes) can split across two BPE tokens,
/// decoding temporarily to a trailing U+FFFD replacement character until the remaining bytes arrive.
/// Holding back trailing U+FFFD until completed (or `flush_final = true`) prevents permanent
/// `strip_prefix` stalls.
#[derive(Default)]
struct Utf8StreamState {
    emitted: String,
}

impl Utf8StreamState {
    fn next_delta(&mut self, decoded_full: &str, flush_final: bool) -> String {
        if !flush_final && decoded_full.ends_with('\u{FFFD}') {
            // Emit any stable non-replacement prefix before the trailing incomplete sequence.
            let stable = decoded_full.trim_end_matches('\u{FFFD}');
            if stable.len() > self.emitted.len()
                && let Some(delta) = stable.strip_prefix(&self.emitted)
            {
                self.emitted.push_str(delta);
                return delta.to_string();
            }
            return String::new();
        }
        if let Some(delta) = decoded_full.strip_prefix(&self.emitted) {
            self.emitted.push_str(delta);
            return delta.to_string();
        }
        // Fallback if tokenizer normalization ever rewrites an earlier boundary: find the longest
        // shared UTF-8 char prefix so output never freezes permanently.
        let shared_bytes = self
            .emitted
            .char_indices()
            .zip(decoded_full.char_indices())
            .take_while(|&((_, a), (_, b))| a == b)
            .map(|((idx, ch), _)| idx + ch.len_utf8())
            .last()
            .unwrap_or(0);
        let delta = decoded_full[shared_bytes..].to_string();
        self.emitted.clear();
        self.emitted.push_str(decoded_full);
        delta
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Probe {
            copy_mb,
            iters,
            json,
        } => run_probe(copy_mb, iters, json),
        Commands::Inspect {
            model,
            bw_gbs,
            json,
        } => run_inspect(&model, bw_gbs, json),
        Commands::Run {
            model,
            prompt_arg,
            prompt,
            system,
            max_tokens,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            seed,
            thinking,
            raw,
            max_seq,
            bf12,
            chain,
            kv_f32,
            gdn_f32,
            private_weights,
            os_cache,
        } => run_generate(
            &model,
            prompt.or(prompt_arg),
            system.as_deref(),
            max_tokens,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            seed,
            thinking,
            raw,
            chain,
            max_seq,
            if kv_f32 {
                KvPrecision::F32
            } else {
                KvPrecision::Bf16
            },
            if gdn_f32 {
                GdnPrecision::F32
            } else {
                GdnPrecision::F16
            },
            if private_weights {
                WeightStorageMode::PrivateSingleSlab
            } else {
                WeightStorageMode::SharedSingleSlab
            },
            if bf12 {
                WeightPrecision::Bf12
            } else {
                WeightPrecision::Bf16
            },
            !os_cache,
        ),
        Commands::Bench {
            model,
            prompt_len,
            gen_tokens,
            chain,
            temperature,
            min_p,
            bf12,
            max_seq,
            kv_f32,
            gdn_f32,
            private_weights,
            os_cache,
            json,
        } => run_bench(
            &model,
            prompt_len,
            gen_tokens,
            chain,
            temperature,
            min_p,
            max_seq,
            if kv_f32 {
                KvPrecision::F32
            } else {
                KvPrecision::Bf16
            },
            if gdn_f32 {
                GdnPrecision::F32
            } else {
                GdnPrecision::F16
            },
            if private_weights {
                WeightStorageMode::PrivateSingleSlab
            } else {
                WeightStorageMode::SharedSingleSlab
            },
            if bf12 {
                WeightPrecision::Bf12
            } else {
                WeightPrecision::Bf16
            },
            !os_cache,
            json,
        ),
        Commands::Kl {
            model,
            oracle,
            verify_greedy,
            chain,
            bf12,
            kv_f32,
            gdn_f32,
            private_weights,
            os_cache,
        } => run_kl(
            &model,
            &oracle,
            verify_greedy,
            chain,
            if kv_f32 {
                KvPrecision::F32
            } else {
                KvPrecision::Bf16
            },
            if gdn_f32 {
                GdnPrecision::F32
            } else {
                GdnPrecision::F16
            },
            if private_weights {
                WeightStorageMode::PrivateSingleSlab
            } else {
                WeightStorageMode::SharedSingleSlab
            },
            if bf12 {
                WeightPrecision::Bf12
            } else {
                WeightPrecision::Bf16
            },
            !os_cache,
        ),
        Commands::Serve {
            model,
            host,
            port,
            model_name,
            max_seq,
            chain,
            bf12,
            kv_f32,
            gdn_f32,
            private_weights,
            os_cache,
            pid_file,
            cpu,
        } => run_serve(
            &model,
            &host,
            port,
            model_name,
            max_seq,
            chain,
            if kv_f32 {
                KvPrecision::F32
            } else {
                KvPrecision::Bf16
            },
            if gdn_f32 {
                GdnPrecision::F32
            } else {
                GdnPrecision::F16
            },
            if private_weights {
                WeightStorageMode::PrivateSingleSlab
            } else {
                WeightStorageMode::SharedSingleSlab
            },
            if bf12 {
                WeightPrecision::Bf12
            } else {
                WeightPrecision::Bf16
            },
            !os_cache,
            pid_file,
            cpu,
        ),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_probe(copy_mb: usize, iters: usize, as_json: bool) -> Result<(), String> {
    let ctx = MetalContext::new().map_err(|e| e.to_string())?;
    let info = ctx.device_info();
    let copy = ctx
        .bench_copy_bandwidth(copy_mb * 1024 * 1024, iters)
        .map_err(|e| e.to_string())?;
    let mlp_gemv = ctx
        .bench_gemv_bf16(12288, 4096, iters)
        .map_err(|e| e.to_string())?;
    let head_gemv = ctx
        .bench_gemv_bf16(248320, 4096, iters.min(5))
        .map_err(|e| e.to_string())?;
    let footprint = current_phys_footprint_bytes();
    let peak_footprint = peak_phys_footprint_bytes();

    if as_json {
        let payload = serde_json::json!({
            "device": {
                "name": info.name,
                "has_unified_memory": info.has_unified_memory,
                "recommended_max_working_set_gib": info.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                "max_buffer_gib": info.max_buffer_length as f64 / (1024.0 * 1024.0 * 1024.0),
                "max_threads_per_threadgroup": info.max_threads_per_threadgroup,
            },
            "copy_bandwidth": {
                "buffer_mib": copy_mb,
                "median_gpu_ms": copy.median_gpu_ms,
                "median_gb_s": copy.median_gb_s,
            },
            "gemv_bf16_mlp_12288x4096": {
                "median_gpu_ms": mlp_gemv.median_gpu_ms,
                "median_gb_s": mlp_gemv.median_gb_s,
                "pct_of_copy": 100.0 * mlp_gemv.median_gb_s / copy.median_gb_s,
            },
            "gemv_bf16_lm_head_248320x4096": {
                "median_gpu_ms": head_gemv.median_gpu_ms,
                "median_gb_s": head_gemv.median_gb_s,
                "pct_of_copy": 100.0 * head_gemv.median_gb_s / copy.median_gb_s,
            },
            "phys_footprint_bytes": footprint,
            "peak_phys_footprint_bytes": peak_footprint,
        });
        println!("{}", serde_json::to_string_pretty(&payload).unwrap());
        return Ok(());
    }

    println!("Merlin Metal Probe (incompressible high-entropy buffers)");
    println!("  Device:            {}", info.name);
    println!("  Unified memory:    {}", info.has_unified_memory);
    println!(
        "  Recommended VRAM:  {:.2} GiB (max buffer {:.2} GiB)",
        info.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.max_buffer_length as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!(
        "  Copy ({copy_mb} MiB x2): {:6.1} GB/s  ({:.3} ms GPU median)",
        copy.median_gb_s, copy.median_gpu_ms
    );
    println!(
        "  GEMV BF16 MLP:     {:6.1} GB/s  ({:.3} ms, {:4.1}% of copy)  [12288 x 4096]",
        mlp_gemv.median_gb_s,
        mlp_gemv.median_gpu_ms,
        100.0 * mlp_gemv.median_gb_s / copy.median_gb_s
    );
    println!(
        "  GEMV BF16 lm_head: {:6.1} GB/s  ({:.3} ms, {:4.1}% of copy)  [248320 x 4096]",
        head_gemv.median_gb_s,
        head_gemv.median_gpu_ms,
        100.0 * head_gemv.median_gb_s / copy.median_gb_s
    );
    if let (Some(fp), Some(pk)) = (footprint, peak_footprint) {
        println!(
            "  Process footprint: {:.2} GiB current · {:.2} GiB peak",
            fp as f64 / (1024.0 * 1024.0 * 1024.0),
            pk as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
    Ok(())
}

fn format_precision_label(precision: WeightPrecision, quant_summary: Option<&str>) -> String {
    match (precision, quant_summary) {
        (WeightPrecision::Quantized, Some(summary)) => format!("Quantized({summary})"),
        (prec, _) => format!("{prec:?}"),
    }
}

fn run_inspect(model_spec: &Path, bw_gbs: f64, as_json: bool) -> Result<(), String> {
    let dir = resolve_model_dir(model_spec).map_err(|e| e.to_string())?;
    let report = inspect_checkpoint(&dir).map_err(|e| e.to_string())?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return Ok(());
    }

    println!("Checkpoint: {}", report.model_dir.display());
    if report.config.is_inkling2() {
        let visits = report.config.layer_indices().len();
        println!(
            "  model_type={}  layers={} ({} visits: {} sliding / {} full)  hidden={}  vocab={} (unpadded={})  experts={}/{}",
            report.config.model_type,
            report.config.num_hidden_layers,
            visits,
            report.config.sliding_attention_visits(),
            report.config.full_attention_visits(),
            report.config.hidden_size,
            report.config.vocab_size,
            report.config.effective_vocab_size(),
            report.config.num_experts_per_tok(),
            report.config.n_routed_experts(),
        );
    } else {
        println!(
            "  model_type={}  layers={} ({} linear / {} full)  hidden={}  vocab={}",
            report.config.model_type,
            report.config.num_hidden_layers,
            report.config.linear_attention_layers(),
            report.config.full_attention_layers(),
            report.config.hidden_size,
            report.config.vocab_size,
        );
    }
    println!(
        "  shards={}  kept={}  skipped_vision={}  skipped_mtp={}",
        report.shard_count,
        report.kept_tensors,
        report.skipped_vision_tensors,
        report.skipped_mtp_tensors,
    );
    if report.is_quantized {
        let modes = report
            .quantization_modes
            .iter()
            .map(|(mode, count)| format!("{mode} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  quant_modes: {modes}  (projections={}  weights={:.4} GB  scales={:.4} GB  biases={:.4} GB)",
            report.quantized_projections,
            report.quant_weight_bytes as f64 / 1e9,
            report.quant_scales_bytes as f64 / 1e9,
            report.quant_biases_bytes as f64 / 1e9,
        );
    } else if !report.dtypes.is_empty() {
        let dtypes = report
            .dtypes
            .iter()
            .map(|(dt, count)| format!("{dt} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("  dtypes: {dtypes}");
    }
    let weight_kind = if report.is_quantized {
        "quantized"
    } else {
        "dense"
    };
    if report.config.is_inkling2() {
        let swa_cap_mib = (report.config.sliding_attention_visits()
            * 2
            * report.config.swa_num_key_value_heads()
            * report.config.swa_head_dim()
            * 2
            * report.config.sliding_window_size()) as f64
            / (1024.0 * 1024.0);
        println!(
            "  stored={:.3} GB  active_decode_read={:.3} GB ({weight_kind})  kv_full={:.1} KiB/tok + swa_cap={:.1} MiB (bf16)",
            report.total_stored_bytes as f64 / 1e9,
            report.decode_read_bytes as f64 / 1e9,
            report.kv_bytes_per_token_bf16 as f64 / 1024.0,
            swa_cap_mib,
        );
    } else {
        println!(
            "  stored={:.3} GB  decode_read={:.3} GB ({weight_kind})  kv={:.1} KiB/tok (bf16)  gdn_state={:.1} MB (fp16)",
            report.total_stored_bytes as f64 / 1e9,
            report.decode_read_bytes as f64 / 1e9,
            report.kv_bytes_per_token_bf16 as f64 / 1024.0,
            report.deltanet_state_bytes_fp16 as f64 / 1e6,
        );
    }
    if let Ok(ctx) = MetalContext::new() {
        let info = ctx.device_info();
        let resident_weights = if report.config.is_inkling2() {
            report.total_stored_bytes as f64
        } else {
            report.decode_read_bytes as f64
        };
        let est_gib = (resident_weights
            + report.deltanet_state_bytes_fp16 as f64
            + report.config.kv_bytes_for_context_bf16(4096) as f64)
            / (1024.0 * 1024.0 * 1024.0);
        let rec_gib = info.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let verdict = if est_gib <= rec_gib * 0.85 {
            "FITS COMFORTABLY"
        } else if est_gib <= rec_gib {
            "TIGHT FIT"
        } else {
            "EXCEEDS RECOMMENDED VRAM (swap/throttle risk)"
        };
        println!(
            "  device fit ({}): {verdict} (~{est_gib:.2} GiB @ 4K ctx / {rec_gib:.2} GiB recommended)",
            info.name,
        );
    }
    println!(
        "  c1 BW ceiling @ {:.0} GB/s (use --bw-gbs for your Mac): {:.1} tok/s (0K) · {:.1} tok/s (4K) · {:.1} tok/s (32K)",
        bw_gbs,
        report.decode_ceiling_tok_s(bw_gbs, 0),
        report.decode_ceiling_tok_s(bw_gbs, 4096),
        report.decode_ceiling_tok_s(bw_gbs, 32768),
    );
    for (name, stats) in &report.components {
        println!(
            "    {name:<14} {:>4} tensors  {:7.4} GB",
            stats.tensors,
            stats.bytes as f64 / 1e9
        );
    }
    if report.missing_expected_keys.is_empty() {
        println!("  schema check: PASS (0 missing canonical keys)");
    } else {
        println!(
            "  schema check: MISSING {} canonical keys (first 5: {:?})",
            report.missing_expected_keys.len(),
            &report.missing_expected_keys[..report.missing_expected_keys.len().min(5)]
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn generate_single_turn(
    model: &MerlinMetalModel,
    tokenizer: &MerlinTokenizer,
    session: &mut MerlinMetalSession,
    prompt_ids: &[u32],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    seed: u64,
    chain: usize,
    max_seq: usize,
) -> Result<(String, merlin_metal::GpuTiming, f64, f64, usize), String> {
    if max_tokens == 0 {
        return Ok((
            String::new(),
            merlin_metal::GpuTiming {
                gpu_ms: 0.0,
                wall_ms: 0.0,
            },
            0.0,
            0.0,
            0,
        ));
    }

    let eos_ids = model.config().eos_token_ids();
    let mut generated = Vec::with_capacity(max_tokens);
    let mut seen: BTreeSet<u32> = prompt_ids.iter().copied().collect();
    let recent_prompt: Vec<u32> = if (repetition_penalty - 1.0).abs() > 1e-7 {
        seen.iter().copied().collect()
    } else {
        Vec::new()
    };

    let prefill_params = SamplingParams {
        temperature,
        top_p,
        min_p,
        repetition_penalty,
        seed,
        step: 0,
    };
    let (first_tok, prefill_timing) = session
        .prefill_sampled(model, prompt_ids, &recent_prompt, &prefill_params)
        .map_err(|e| e.to_string())?;

    let mut streamer = Utf8StreamState::default();
    let mut emit_delta = |toks: &[u32], flush_final: bool| -> Result<(), String> {
        let full = tokenizer.decode(toks, true).map_err(|e| e.to_string())?;
        let delta = streamer.next_delta(&full, flush_final);
        if !delta.is_empty() {
            print!("{delta}");
            let _ = std::io::stdout().flush();
        }
        Ok(())
    };

    if eos_ids.contains(&first_tok) {
        println!();
        return Ok((String::new(), prefill_timing, 0.0, 0.0, 0));
    }
    generated.push(first_tok);
    seen.insert(first_tok);
    emit_delta(&generated, false)?;

    let mut cur = first_tok;
    let mut decode_gpu_ms = 0.0f64;
    let mut decode_wall_ms = 0.0f64;
    let mut decode_steps = 0usize;
    let chain = chain.clamp(1, 32);
    let top_p_disabled = top_p <= 0.0 || top_p >= 1.0;

    while generated.len() < max_tokens {
        let rem_gen = max_tokens - generated.len();
        let rem_seq = max_seq.saturating_sub(session.position());
        if rem_seq == 0 {
            break;
        }
        let batch_n = rem_gen.min(chain).min(rem_seq);
        if batch_n > 1
            && (repetition_penalty - 1.0).abs() <= 1e-7
            && (temperature <= 0.0 || top_p_disabled)
        {
            let (toks, t) = if temperature <= 0.0 {
                session
                    .decode_greedy_chained(model, cur, batch_n)
                    .map_err(|e| e.to_string())?
            } else {
                let params = SamplingParams {
                    temperature,
                    top_p,
                    min_p,
                    repetition_penalty: 1.0,
                    seed,
                    step: (decode_steps + 1) as u64,
                };
                session
                    .decode_stochastic_chained(model, cur, batch_n, &params)
                    .map_err(|e| e.to_string())?
            };
            decode_gpu_ms += t.gpu_ms;
            decode_wall_ms += t.wall_ms;
            let mut hit_eos = false;
            let mut emitted_in_batch = 0usize;
            for tok in toks {
                emitted_in_batch += 1;
                if eos_ids.contains(&tok) {
                    hit_eos = true;
                    break;
                }
                generated.push(tok);
                cur = tok;
            }
            // Note: chained GPU launch always executed `batch_n` forward passes; attribute GPU
            // steps honestly to `batch_n` when no EOS occurred or `emitted_in_batch` up to EOS.
            decode_steps += if hit_eos { emitted_in_batch } else { batch_n };
            emit_delta(&generated, false)?;
            if hit_eos {
                break;
            }
        } else {
            let params = SamplingParams {
                temperature,
                top_p,
                min_p,
                repetition_penalty,
                seed,
                step: (decode_steps + 1) as u64,
            };
            let recent: Vec<u32> = if (repetition_penalty - 1.0).abs() > 1e-7 {
                seen.iter().copied().collect()
            } else {
                Vec::new()
            };
            let (tok, t) = session
                .decode_sampled_step(model, cur, &recent, &params)
                .map_err(|e| e.to_string())?;
            decode_gpu_ms += t.gpu_ms;
            decode_wall_ms += t.wall_ms;
            decode_steps += 1;
            if eos_ids.contains(&tok) {
                break;
            }
            generated.push(tok);
            seen.insert(tok);
            cur = tok;
            emit_delta(&generated, false)?;
        }
    }
    emit_delta(&generated, true)?;
    println!();

    let full_reply = tokenizer
        .decode(&generated, true)
        .map_err(|e| e.to_string())?;
    Ok((
        full_reply,
        prefill_timing,
        decode_gpu_ms,
        decode_wall_ms,
        decode_steps,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_generate(
    model_spec: &Path,
    prompt_opt: Option<String>,
    system: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    seed: u64,
    thinking: bool,
    raw: bool,
    chain: usize,
    max_seq: usize,
    kv_precision: KvPrecision,
    gdn_precision: GdnPrecision,
    storage_mode: WeightStorageMode,
    requested_precision: WeightPrecision,
    no_cache: bool,
) -> Result<(), String> {
    let dir = resolve_model_dir(model_spec).map_err(|e| e.to_string())?;

    // Check piped stdin before spending time loading weights if no explicit prompt was provided.
    let resolved_prompt = if let Some(p) = prompt_opt {
        Some(p)
    } else if !std::io::stdin().is_terminal() {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed reading stdin: {e}"))?;
        let trimmed = buf.trim_end_matches(['\r', '\n']).to_string();
        if trimmed.is_empty() {
            return Err("empty prompt on stdin".into());
        }
        Some(trimmed)
    } else {
        None
    };

    eprint!("[merlin] loading {} ...", model_spec.display());
    let _ = std::io::stderr().flush();
    let t_load = Instant::now();
    let ctx = Arc::new(MetalContext::new().map_err(|e| e.to_string())?);
    let model = MerlinMetalModel::load_dir_with_precision(
        ctx,
        &dir,
        storage_mode,
        no_cache,
        requested_precision,
    )
    .map_err(|e| e.to_string())?;
    let weight_precision = model.weight_precision();
    let precision_label = format_precision_label(weight_precision, model.quant_summary());
    let tokenizer = MerlinTokenizer::from_model_dir(&dir).map_err(|e| e.to_string())?;
    let load_s = t_load.elapsed().as_secs_f64();
    eprintln!(
        " ready in {load_s:.2}s ({precision_label}, {:.2} GB slab / {:.2} GB BF16-equiv)",
        model.slab_weight_bytes() as f64 / 1e9,
        model.decode_weight_bytes() as f64 / 1e9,
    );

    let mut session = model
        .new_session_with_gdn(max_seq, 128, kv_precision, gdn_precision)
        .map_err(|e| e.to_string())?;

    if let Some(prompt) = resolved_prompt {
        let formatted = if raw {
            prompt
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = system {
                msgs.push(ChatMessage::system(sys));
            }
            msgs.push(ChatMessage::user(prompt));
            model.format_chat(&msgs, true, thinking)
        };
        let prompt_ids = tokenizer.encode(&formatted).map_err(|e| e.to_string())?;
        let (_, prefill_t, dec_gpu_ms, dec_wall_ms, dec_steps) = generate_single_turn(
            &model,
            &tokenizer,
            &mut session,
            &prompt_ids,
            max_tokens,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            seed,
            chain,
            max_seq,
        )?;
        let dec_tok_s_wall = if dec_wall_ms > 0.0 {
            (dec_steps as f64) / (dec_wall_ms / 1e3)
        } else {
            0.0
        };
        let dec_tok_s_gpu = if dec_gpu_ms > 0.0 {
            (dec_steps as f64) / (dec_gpu_ms / 1e3)
        } else {
            0.0
        };
        let phys_bytes_step = if weight_precision == WeightPrecision::Bf12
            && (temperature > 0.0 || (repetition_penalty - 1.0).abs() > 1e-7)
        {
            model.full_logit_physical_decode_bytes()
        } else {
            model.physical_decode_bytes()
        };
        let phys_gbs = (phys_bytes_step as f64 / 1e9) * dec_tok_s_gpu;
        let equiv_gbs = (model.decode_weight_bytes() as f64 / 1e9) * dec_tok_s_gpu;
        let peak_gib = peak_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        if weight_precision != WeightPrecision::Bf16 {
            eprintln!(
                "\n[merlin] load={load_s:.2}s  prefill={} tok ({:.1} ms GPU / {:.1} ms wall)  decode={} tok: {:.2} tok/s wall ({:.2} tok/s GPU, {:.1} GB/s phys / {:.1} GB/s BF16-equiv)  peak_footprint={:.2} GiB",
                prompt_ids.len(),
                prefill_t.gpu_ms,
                prefill_t.wall_ms,
                dec_steps,
                dec_tok_s_wall,
                dec_tok_s_gpu,
                phys_gbs,
                equiv_gbs,
                peak_gib,
            );
        } else {
            eprintln!(
                "\n[merlin] load={load_s:.2}s  prefill={} tok ({:.1} ms GPU / {:.1} ms wall)  decode={} tok: {:.2} tok/s wall ({:.2} tok/s GPU, {:.1} GB/s phys)  peak_footprint={:.2} GiB",
                prompt_ids.len(),
                prefill_t.gpu_ms,
                prefill_t.wall_ms,
                dec_steps,
                dec_tok_s_wall,
                dec_tok_s_gpu,
                phys_gbs,
                peak_gib,
            );
        }
        return Ok(());
    }

    // Interactive multi-turn REPL keeping the weight slab hot in unified memory across turns!
    eprintln!(
        "[merlin] interactive chat (type `/reset` to clear history, `/quit` or Ctrl-D to exit)"
    );
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = system {
        history.push(ChatMessage::system(sys));
    }
    let stdin = std::io::stdin();
    let mut line = String::new();
    let mut turn = 0u64;
    loop {
        eprint!("\n> ");
        let _ = std::io::stderr().flush();
        line.clear();
        let n = stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("failed reading input: {e}"))?;
        if n == 0 {
            break;
        }
        let user_input = line.trim();
        if user_input.is_empty() {
            continue;
        }
        if user_input == "/quit" || user_input == "/exit" {
            break;
        }
        if user_input == "/reset" {
            history.clear();
            if let Some(sys) = system {
                history.push(ChatMessage::system(sys));
            }
            session.reset(&model).map_err(|e| e.to_string())?;
            eprintln!("[merlin] conversation reset");
            continue;
        }

        history.push(ChatMessage::user(user_input));
        let formatted = if raw {
            user_input.to_string()
        } else {
            model.format_chat(&history, true, thinking)
        };
        let prompt_ids = tokenizer.encode(&formatted).map_err(|e| e.to_string())?;
        session.reset(&model).map_err(|e| e.to_string())?;
        let (reply, prefill_t, dec_gpu_ms, dec_wall_ms, dec_steps) = generate_single_turn(
            &model,
            &tokenizer,
            &mut session,
            &prompt_ids,
            max_tokens,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            seed.wrapping_add(turn.wrapping_mul(1_000_003)),
            chain,
            max_seq,
        )?;
        history.push(ChatMessage::assistant(reply));
        turn += 1;

        let tok_s_wall = if dec_wall_ms > 0.0 {
            (dec_steps as f64) / (dec_wall_ms / 1e3)
        } else {
            0.0
        };
        let tok_s_gpu = if dec_gpu_ms > 0.0 {
            (dec_steps as f64) / (dec_gpu_ms / 1e3)
        } else {
            0.0
        };
        eprintln!(
            "[merlin] prefill={} tok ({:.1} ms GPU)  decode={} tok: {:.2} tok/s wall ({:.2} tok/s GPU)",
            prompt_ids.len(),
            prefill_t.gpu_ms,
            dec_steps,
            tok_s_wall,
            tok_s_gpu,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    model_spec: &Path,
    prompt_len: usize,
    gen_tokens: usize,
    chain: usize,
    temperature: f32,
    min_p: f32,
    max_seq: usize,
    kv_precision: KvPrecision,
    gdn_precision: GdnPrecision,
    storage_mode: WeightStorageMode,
    requested_precision: WeightPrecision,
    no_cache: bool,
    as_json: bool,
) -> Result<(), String> {
    if prompt_len == 0 {
        return Err("--prompt-len must be >= 1".into());
    }
    let dir = resolve_model_dir(model_spec).map_err(|e| e.to_string())?;
    let eff_max_seq = max_seq.max(prompt_len + gen_tokens + 16);

    let t_load = Instant::now();
    let ctx = Arc::new(MetalContext::new().map_err(|e| e.to_string())?);
    let model = MerlinMetalModel::load_dir_with_precision(
        ctx,
        &dir,
        storage_mode,
        no_cache,
        requested_precision,
    )
    .map_err(|e| e.to_string())?;
    let weight_precision = model.weight_precision();
    let precision_label = format_precision_label(weight_precision, model.quant_summary());
    let load_s = t_load.elapsed().as_secs_f64();

    let mut session = model
        .new_session_with_gdn(eff_max_seq, 128, kv_precision, gdn_precision)
        .map_err(|e| e.to_string())?;

    let vocab_cap = model.config().effective_vocab_size().clamp(16, 4096) as u32;
    let prompt_ids: Vec<u32> = (0..prompt_len)
        .map(|i| 10 + (i as u32 % (vocab_cap - 10)))
        .collect();
    // Warmup prefill + 4 decode steps (absorbs first-touch GPU page wiring).
    let (warm_res, _) = session
        .prefill_greedy(&model, &prompt_ids)
        .map_err(|e| e.to_string())?;
    if gen_tokens > 0 {
        let _ = session
            .decode_greedy_chained(&model, warm_res.argmax_idx, 4.min(eff_max_seq - prompt_len))
            .map_err(|e| e.to_string())?;
    }
    session.reset(&model).map_err(|e| e.to_string())?;

    let (first_res, prefill_t) = session
        .prefill_greedy(&model, &prompt_ids)
        .map_err(|e| e.to_string())?;
    let mut cur = first_res.argmax_idx;
    let chain = chain.clamp(1, 32);

    let mut total_gpu_ms = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut done = 0usize;

    while done < gen_tokens {
        let n = (gen_tokens - done).min(chain);
        let t = if temperature <= 0.0 {
            if n == 1 {
                let (r, t) = session
                    .decode_greedy_step(&model, cur)
                    .map_err(|e| e.to_string())?;
                cur = r.argmax_idx;
                t
            } else {
                let (toks, t) = session
                    .decode_greedy_chained(&model, cur, n)
                    .map_err(|e| e.to_string())?;
                cur = *toks.last().unwrap();
                t
            }
        } else {
            let params = SamplingParams {
                temperature,
                top_p: 1.0,
                min_p,
                repetition_penalty: 1.0,
                seed: 42,
                step: done as u64,
            };
            if n == 1 {
                let (tok, t) = session
                    .decode_sampled_step(&model, cur, &[], &params)
                    .map_err(|e| e.to_string())?;
                cur = tok;
                t
            } else {
                let (toks, t) = session
                    .decode_stochastic_chained(&model, cur, n, &params)
                    .map_err(|e| e.to_string())?;
                cur = *toks.last().unwrap();
                t
            }
        };
        total_gpu_ms += t.gpu_ms;
        total_wall_ms += t.wall_ms;
        done += n;
    }

    let (tok_s_gpu, tok_s_wall, gpu_ms_per_tok, wall_ms_per_tok) = if done > 0 {
        (
            if total_gpu_ms > 0.0 {
                (done as f64) / (total_gpu_ms / 1e3)
            } else {
                0.0
            },
            if total_wall_ms > 0.0 {
                (done as f64) / (total_wall_ms / 1e3)
            } else {
                0.0
            },
            total_gpu_ms / done as f64,
            total_wall_ms / done as f64,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let phys_bytes_step = if weight_precision == WeightPrecision::Bf12 && temperature > 0.0 {
        // Stochastic BF12 materializes full BF12 logits (`bf8 + m4 + eb` `lm_head`).
        model.full_logit_physical_decode_bytes()
    } else {
        model.physical_decode_bytes()
    };
    let phys_gbs_gpu = (phys_bytes_step as f64 / 1e9) * tok_s_gpu;
    let phys_gbs_wall = (phys_bytes_step as f64 / 1e9) * tok_s_wall;
    let equiv_gbs_gpu = (model.decode_weight_bytes() as f64 / 1e9) * tok_s_gpu;
    let equiv_gbs_wall = (model.decode_weight_bytes() as f64 / 1e9) * tok_s_wall;
    let cs_stats = session.cs_survivor_stats();
    let cur_fp = current_phys_footprint_bytes().unwrap_or(0);
    let peak_fp = peak_phys_footprint_bytes().unwrap_or(0);
    let prefill_tok_s = if prefill_t.wall_ms > 0.0 {
        (prompt_ids.len() as f64) / (prefill_t.wall_ms / 1e3)
    } else {
        0.0
    };

    if as_json {
        let payload = serde_json::json!({
            "load_s": load_s,
            "weight_precision": format!("{weight_precision:?}"),
            "quant_summary": model.quant_summary(),
            "slab_weight_gb": model.slab_weight_bytes() as f64 / 1e9,
            "physical_decode_gb": phys_bytes_step as f64 / 1e9,
            "decode_weight_gb": model.decode_weight_bytes() as f64 / 1e9,
            "bf12_max_row_rel_l2": model.bf12_max_row_rel_l2(),
            "storage_mode": format!("{storage_mode:?}"),
            "no_cache": no_cache,
            "kv_precision": format!("{kv_precision:?}"),
            "gdn_precision": format!("{gdn_precision:?}"),
            "prefill_tokens": prompt_ids.len(),
            "prefill_gpu_ms": prefill_t.gpu_ms,
            "prefill_wall_ms": prefill_t.wall_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_tokens": done,
            "chain": chain,
            "temperature": temperature,
            "min_p": min_p,
            "decode_gpu_ms_per_tok": gpu_ms_per_tok,
            "decode_wall_ms_per_tok": wall_ms_per_tok,
            "decode_tok_s_gpu": tok_s_gpu,
            "decode_tok_s_wall": tok_s_wall,
            "physical_gb_s_gpu": phys_gbs_gpu,
            "physical_gb_s_wall": phys_gbs_wall,
            "bf16_equiv_gb_s_gpu": equiv_gbs_gpu,
            "bf16_equiv_gb_s_wall": equiv_gbs_wall,
            "cs_mean_survivors": cs_stats.map(|s| s.0),
            "cs_max_survivors": cs_stats.map(|s| s.1),
            "phys_footprint_gib": cur_fp as f64 / (1024.0 * 1024.0 * 1024.0),
            "peak_phys_footprint_gib": peak_fp as f64 / (1024.0 * 1024.0 * 1024.0),
        });
        println!("{}", serde_json::to_string_pretty(&payload).unwrap());
        return Ok(());
    }

    println!("Merlin Benchmark ({})", dir.display());
    println!(
        "  Load:         {load_s:.2} s  (weights={precision_label}, slab={:.3} GB, phys_step={:.3} GB, bf16_equiv={:.3} GB, storage={storage_mode:?}, no_cache={no_cache}, kv={kv_precision:?}, gdn={gdn_precision:?}, chain={chain}, T={temperature}, min_p={min_p})",
        model.slab_weight_bytes() as f64 / 1e9,
        phys_bytes_step as f64 / 1e9,
        model.decode_weight_bytes() as f64 / 1e9,
    );
    if weight_precision == WeightPrecision::Bf12 {
        println!(
            "  BF12 Gate:    max_row_rel_l2={:.3e} (< 1e-3)",
            model.bf12_max_row_rel_l2()
        );
    }
    println!(
        "  Prefill ({:>2}): {:.2} ms GPU / {:.2} ms wall  ({prefill_tok_s:.1} tok/s)",
        prompt_ids.len(),
        prefill_t.gpu_ms,
        prefill_t.wall_ms,
    );
    println!(
        "  Decode ({:>3}): {:.2} tok/s wall ({wall_ms_per_tok:.2} ms/tok) · {:.2} tok/s GPU ({gpu_ms_per_tok:.2} ms/tok)",
        done, tok_s_wall, tok_s_gpu,
    );
    if weight_precision != WeightPrecision::Bf16 {
        println!(
            "  Bandwidth:    {phys_gbs_gpu:.1} GB/s phys GPU ({phys_gbs_wall:.1} wall) · {equiv_gbs_gpu:.1} GB/s BF16-equiv GPU",
        );
        if weight_precision == WeightPrecision::Bf12
            && let Some((mean_s, max_s, n_steps)) = cs_stats
        {
            println!(
                "  CS Survivors: mean={mean_s:.1} / {} ({:.4}%) · max={max_s} across {n_steps} greedy steps",
                model.config().vocab_size,
                100.0 * mean_s / model.config().vocab_size as f64,
            );
        }
    } else {
        println!("  Bandwidth:    {phys_gbs_gpu:.1} GB/s phys GPU ({phys_gbs_wall:.1} GB/s wall)");
    }
    println!(
        "  Footprint:    {:.2} GiB current · {:.2} GiB peak",
        cur_fp as f64 / (1024.0 * 1024.0 * 1024.0),
        peak_fp as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}

#[derive(Deserialize)]
struct OraclePosition {
    pos: usize,
    lse: f64,
    top_ids: Vec<u32>,
    top_logits: Vec<f64>,
    target_token: Option<u32>,
    target_logit: Option<f64>,
}

#[derive(Deserialize)]
struct RealOracle {
    prompt_ids: Vec<u32>,
    mlx_vlm_decode_tok_s: f64,
    positions: Vec<OraclePosition>,
    greedy_tokens: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn run_kl(
    model_spec: &Path,
    oracle_path: &Path,
    verify_greedy: bool,
    chain: usize,
    kv_precision: KvPrecision,
    gdn_precision: GdnPrecision,
    storage_mode: WeightStorageMode,
    requested_precision: WeightPrecision,
    no_cache: bool,
) -> Result<(), String> {
    let dir = resolve_model_dir(model_spec).map_err(|e| e.to_string())?;
    let raw = std::fs::read_to_string(oracle_path).map_err(|e| e.to_string())?;
    let oracle: RealOracle = serde_json::from_str(&raw).map_err(|e| e.to_string())?;

    let t_load = Instant::now();
    let ctx = Arc::new(MetalContext::new().map_err(|e| e.to_string())?);
    let model = MerlinMetalModel::load_dir_with_precision(
        ctx,
        &dir,
        storage_mode,
        no_cache,
        requested_precision,
    )
    .map_err(|e| e.to_string())?;
    let weight_precision = model.weight_precision();
    let precision_label = format_precision_label(weight_precision, model.quant_summary());
    let load_s = t_load.elapsed().as_secs_f64();

    let mut session = model
        .new_session_with_gdn(
            oracle.prompt_ids.len() + oracle.greedy_tokens.len() + 64,
            128,
            kv_precision,
            gdn_precision,
        )
        .map_err(|e| e.to_string())?;

    let (logits, prefill_t) = session
        .forward_logits(&model, &oracle.prompt_ids)
        .map_err(|e| e.to_string())?;
    let vocab = model.config().effective_vocab_size();

    let mut mean_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut max_target_lp_diff = 0.0f64;
    let mut top1_matches = 0usize;

    for pos_rec in &oracle.positions {
        let row = &logits[pos_rec.pos * vocab..(pos_rec.pos + 1) * vocab];
        let (merlin_lse, merlin_logp) = log_softmax_and_lse(row).map_err(|e| e.to_string())?;

        // Compute top-K truncated KL (captures >99.99% of probability mass for sharp LLMs)
        // plus residual tail mass comparison.
        let mut p_mass = 0.0f64;
        let mut q_mass = 0.0f64;
        let mut kl = 0.0f64;
        for (&tok_id, &o_logit) in pos_rec.top_ids.iter().zip(pos_rec.top_logits.iter()) {
            let lp = o_logit - pos_rec.lse;
            let p = lp.exp();
            let lq = merlin_logp[tok_id as usize];
            p_mass += p;
            q_mass += lq.exp();
            kl += p * (lp - lq);
        }
        let p_tail = (1.0 - p_mass).max(1e-15);
        let q_tail = (1.0 - q_mass).max(1e-15);
        if p_tail > 1e-9 {
            kl += p_tail * (p_tail.ln() - q_tail.ln());
        }
        kl = kl.max(0.0);

        mean_kl += kl;
        max_kl = max_kl.max(kl);

        let merlin_argmax = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        if pos_rec.top_ids.first().copied() == Some(merlin_argmax) {
            top1_matches += 1;
        }

        if let (Some(ttok), Some(o_tlogit)) = (pos_rec.target_token, pos_rec.target_logit) {
            let o_lp = o_tlogit - pos_rec.lse;
            let m_lp = (row[ttok as usize] as f64) - merlin_lse;
            max_target_lp_diff = max_target_lp_diff.max((o_lp - m_lp).abs());
        }
    }
    if !oracle.positions.is_empty() {
        mean_kl /= oracle.positions.len() as f64;
    }

    println!("Merlin vs mlx-vlm KL Verification ({})", dir.display());
    println!(
        "  Load:        {load_s:.2} s  (weights={precision_label}, storage={storage_mode:?}, no_cache={no_cache}, kv={kv_precision:?}, gdn={gdn_precision:?})  prefill {} tok: {:.1} ms GPU / {:.1} ms wall",
        oracle.prompt_ids.len(),
        prefill_t.gpu_ms,
        prefill_t.wall_ms,
    );
    if weight_precision == WeightPrecision::Bf12 {
        println!(
            "  BF12 Gate:   max_row_rel_l2={:.3e} (< 1e-3)",
            model.bf12_max_row_rel_l2()
        );
    }
    println!(
        "  KL (nats):   mean={mean_kl:.3e}  max={max_kl:.3e}  target_logp_max_diff={max_target_lp_diff:.3e}  top1={top1_matches}/{}",
        oracle.positions.len()
    );

    if verify_greedy && !oracle.greedy_tokens.is_empty() {
        session.reset(&model).map_err(|e| e.to_string())?;
        let (first_res, pf_t) = session
            .prefill_greedy(&model, &oracle.prompt_ids)
            .map_err(|e| e.to_string())?;
        let mut got = vec![first_res.argmax_idx];
        let mut cur = first_res.argmax_idx;
        let target_len = oracle.greedy_tokens.len();
        let chain = chain.clamp(1, 32);

        let mut total_gpu_ms = 0.0;
        let mut total_wall_ms = 0.0;
        let mut steps_done = 0usize;

        while got.len() < target_len {
            let n = (target_len - got.len()).min(chain);
            if n == 1 {
                let (r, t) = session
                    .decode_greedy_step(&model, cur)
                    .map_err(|e| e.to_string())?;
                total_gpu_ms += t.gpu_ms;
                total_wall_ms += t.wall_ms;
                got.push(r.argmax_idx);
                cur = r.argmax_idx;
                steps_done += 1;
            } else {
                let (toks, t) = session
                    .decode_greedy_chained(&model, cur, n)
                    .map_err(|e| e.to_string())?;
                total_gpu_ms += t.gpu_ms;
                total_wall_ms += t.wall_ms;
                for tok in toks {
                    got.push(tok);
                    cur = tok;
                }
                steps_done += n;
            }
        }

        let first_mismatch = got
            .iter()
            .zip(oracle.greedy_tokens.iter())
            .position(|(a, b)| a != b);
        let exact_matches = got
            .iter()
            .zip(oracle.greedy_tokens.iter())
            .filter(|(a, b)| a == b)
            .count();
        let tok_s_wall = if steps_done > 0 && total_wall_ms > 0.0 {
            (steps_done as f64) / (total_wall_ms / 1e3)
        } else {
            0.0
        };
        let tok_s_gpu = if steps_done > 0 && total_gpu_ms > 0.0 {
            (steps_done as f64) / (total_gpu_ms / 1e3)
        } else {
            0.0
        };
        let phys_gbs = (model.physical_decode_bytes() as f64 / 1e9) * tok_s_gpu;
        let equiv_gbs = (model.decode_weight_bytes() as f64 / 1e9) * tok_s_gpu;
        let peak_gib = peak_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        let speedup = if oracle.mlx_vlm_decode_tok_s > 0.0 {
            tok_s_wall / oracle.mlx_vlm_decode_tok_s
        } else {
            0.0
        };

        println!(
            "  Greedy ({target_len} tok, chain={chain}): match={exact_matches}/{target_len}  first_mismatch={first_mismatch:?}"
        );
        if weight_precision != WeightPrecision::Bf16 {
            println!(
                "  Throughput:  prefill={:.1} ms GPU  decode={tok_s_wall:.2} tok/s wall ({tok_s_gpu:.2} tok/s GPU, {phys_gbs:.1} GB/s phys / {equiv_gbs:.1} GB/s BF16-equiv)  vs mlx-vlm={:.2} tok/s ({speedup:.2}x)",
                pf_t.gpu_ms, oracle.mlx_vlm_decode_tok_s,
            );
            if weight_precision == WeightPrecision::Bf12
                && let Some((mean_s, max_s, n_steps)) = session.cs_survivor_stats()
            {
                println!(
                    "  CS Survivors: mean={mean_s:.1} / {} ({:.4}%)  max={max_s} across {n_steps} steps",
                    model.config().vocab_size,
                    100.0 * mean_s / model.config().vocab_size as f64,
                );
            }
        } else {
            println!(
                "  Throughput:  prefill={:.1} ms GPU  decode={tok_s_wall:.2} tok/s wall ({tok_s_gpu:.2} tok/s GPU, {phys_gbs:.1} GB/s phys)  vs mlx-vlm={:.2} tok/s ({speedup:.2}x)",
                pf_t.gpu_ms, oracle.mlx_vlm_decode_tok_s,
            );
        }
        println!("  Peak memory: {peak_gib:.2} GiB phys_footprint");
    }
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn run_serve(
    model_spec: &Path,
    host: &str,
    port: u16,
    model_name: Option<String>,
    max_seq: usize,
    chain: usize,
    kv_precision: KvPrecision,
    gdn_precision: GdnPrecision,
    storage_mode: WeightStorageMode,
    requested_precision: WeightPrecision,
    no_cache: bool,
    pid_file: Option<PathBuf>,
    cpu: bool,
) -> Result<(), String> {
    if cpu && requested_precision == WeightPrecision::Bf12 {
        return Err("--bf12 is only supported on Metal (remove --cpu)".into());
    }
    let dir = resolve_model_dir(model_spec).map_err(|e| e.to_string())?;
    let model_id = model_name.unwrap_or_else(|| model_spec.to_string_lossy().into_owned());

    let t_load = Instant::now();
    let (engine, startup_meta): (Box<dyn InferenceEngine>, String) = if cpu {
        let eng = CpuQwen35Engine::from_model_dir(&dir, model_id.clone(), max_seq)
            .map_err(|e| e.to_string())?;
        (Box::new(eng), "backend=cpu".to_string())
    } else {
        let eng = MetalQwen35Engine::from_model_dir(
            &dir,
            model_id.clone(),
            max_seq,
            chain,
            kv_precision,
            gdn_precision,
            storage_mode,
            requested_precision,
            no_cache,
        )
        .map_err(|e| e.to_string())?;
        let m = eng.model();
        let prec = format_precision_label(m.weight_precision(), m.quant_summary());
        let slab_gb = m.slab_weight_bytes() as f64 / 1e9;
        let meta = if m.weight_precision() != WeightPrecision::Bf16 {
            let equiv_gb = m.decode_weight_bytes() as f64 / 1e9;
            format!("precision={prec} slab={slab_gb:.2} GB (bf16_equiv={equiv_gb:.2} GB)")
        } else {
            format!("precision={prec} slab={slab_gb:.2} GB")
        };
        (Box::new(eng), meta)
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to build tokio runtime: {e}"))?;

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((host, port))
            .await
            .map_err(|e| format!("failed to bind {host}:{port}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local_addr: {e}"))?;
        let _pid_guard = PidFileGuard::create(pid_file)
            .map_err(|e| format!("failed to write pid file: {e}"))?;
        let fp_gib =
            current_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[merlin] serving model={model_id} {startup_meta} load={load_s:.2}s phys_footprint={fp_gib:.2} GiB addr=http://{local_addr}",
        );

        let shared: Arc<Mutex<Box<dyn InferenceEngine>>> = Arc::new(Mutex::new(engine));
        serve_tcp_with_shutdown(listener, shared, shutdown_signal())
            .await
            .map_err(|e| format!("server error: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::{Cli, Commands, Utf8StreamState, format_precision_label};
    use clap::Parser;
    use merlin_model::WeightPrecision;
    use std::path::PathBuf;

    #[test]
    fn format_precision_label_handles_all_modes() {
        assert_eq!(format_precision_label(WeightPrecision::Bf16, None), "Bf16");
        assert_eq!(format_precision_label(WeightPrecision::Bf12, None), "Bf12");
        assert_eq!(
            format_precision_label(WeightPrecision::Quantized, Some("affine-4bit-g64")),
            "Quantized(affine-4bit-g64)"
        );
        assert_eq!(
            format_precision_label(WeightPrecision::Quantized, None),
            "Quantized"
        );
    }

    #[test]
    fn cli_parses_serve_defaults_and_overrides() {
        let cli = Cli::try_parse_from(["merlin", "serve", "Qwen/Qwen3.5-9B"]).unwrap();
        match cli.command {
            Commands::Serve {
                model,
                host,
                port,
                model_name,
                max_seq,
                chain,
                bf12,
                kv_f32,
                gdn_f32,
                private_weights,
                os_cache,
                pid_file,
                cpu,
            } => {
                assert_eq!(model, PathBuf::from("Qwen/Qwen3.5-9B"));
                assert_eq!(host, "127.0.0.1");
                assert_eq!(port, 8080);
                assert_eq!(model_name, None);
                assert_eq!(max_seq, 8192);
                assert_eq!(chain, 8);
                assert!(!bf12);
                assert!(!kv_f32);
                assert!(!gdn_f32);
                assert!(!private_weights);
                assert!(!os_cache);
                assert_eq!(pid_file, None);
                assert!(!cpu);
            }
            _ => panic!("expected Serve"),
        }

        let cli = Cli::try_parse_from([
            "merlin",
            "serve",
            "/tmp/ckpt",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--model-name",
            "qwen35-9b",
            "--max-seq",
            "4096",
            "--chain",
            "4",
            "--bf12",
            "--kv-f32",
            "--gdn-f32",
            "--private-weights",
            "--os-cache",
            "--pid-file",
            "/tmp/merlin.pid",
            "--cpu",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve {
                model,
                host,
                port,
                model_name,
                max_seq,
                chain,
                bf12,
                kv_f32,
                gdn_f32,
                private_weights,
                os_cache,
                pid_file,
                cpu,
            } => {
                assert_eq!(model, PathBuf::from("/tmp/ckpt"));
                assert_eq!(host, "0.0.0.0");
                assert_eq!(port, 9090);
                assert_eq!(model_name.as_deref(), Some("qwen35-9b"));
                assert_eq!(max_seq, 4096);
                assert_eq!(chain, 4);
                assert!(bf12);
                assert!(kv_f32);
                assert!(gdn_f32);
                assert!(private_weights);
                assert!(os_cache);
                assert_eq!(pid_file, Some(PathBuf::from("/tmp/merlin.pid")));
                assert!(cpu);
            }
            _ => panic!("expected Serve"),
        }
    }

    #[test]
    fn utf8_stream_handles_split_multibyte_chars_without_freezing() {
        let mut s = Utf8StreamState::default();
        let mut out = String::new();
        // Token 1: ASCII prefix + incomplete emoji/CJK leading byte decoded as U+FFFD
        out.push_str(&s.next_delta("Hello \u{FFFD}", false));
        assert_eq!(out, "Hello ");
        // Token 2: completes the emoji and adds another trailing incomplete sequence
        out.push_str(&s.next_delta("Hello 🌍\u{FFFD}", false));
        assert_eq!(out, "Hello 🌍");
        // Token 3: completes CJK char and continues normally
        out.push_str(&s.next_delta("Hello 🌍世界!", false));
        assert_eq!(out, "Hello 🌍世界!");
        // Final flush emits nothing extra when already complete
        out.push_str(&s.next_delta("Hello 🌍世界!", true));
        assert_eq!(out, "Hello 🌍世界!");
    }

    #[test]
    fn utf8_stream_flushes_literal_replacement_char_at_eof() {
        let mut s = Utf8StreamState::default();
        let mut out = String::new();
        out.push_str(&s.next_delta("abc\u{FFFD}", false));
        assert_eq!(out, "abc");
        out.push_str(&s.next_delta("abc\u{FFFD}", true));
        assert_eq!(out, "abc\u{FFFD}");
    }
}
