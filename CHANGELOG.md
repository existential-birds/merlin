# Changelog

All notable changes to Merlin are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

Initial release of Merlin (Milestones M0–M3): a native Rust + Metal text-only LLM
inference engine for Apple Silicon.

### Added

- **Workspace architecture:** Six Rust 2024 crates (`merlin-ops`, `merlin-metal`,
  `merlin-weights`, `merlin-model`, `merlin-server`, `merlin-cli`) with
  build-time `.metal` → `.metallib` compilation and zero-copy `mmap` /
  `F_NOCACHE` safetensors loading.
- **Model support:**
  - `Qwen3.5` hybrid Gated DeltaNet + GQA architecture (`qwen3_5_text` and
    multimodal `qwen3_5` checkpoints with automatic vision/MTP prefix stripping).
  - `Inkling-2-Mini` 48-visit looped MoE architecture (`inkling2_loop`) with
    `DynamicShortConvolution`, bank mixing, per-pass controllers, and
    sliding/full attention.
- **Weight formats:** Direct Hugging Face `BF16`, load-time `--bf12` split-plane
  12-bit compression (`BF8 + M4`), and MLX quantized safetensors (`affine`
  4/6/8-bit, `mixed-4-8`, `mxfp8`, `nvfp4`) with in-register Metal dequantization
  and zero-logit-buffer greedy + `FlashSampling` / Philox `min_p` decoding.
- **Single-command-buffer GPU execution:** Single-slab unified-memory arena and
  GPU-indirect multi-token chained decode (`--chain`).
- **CLI & OpenAI-compatible server:** `merlin probe`, `merlin inspect`,
  `merlin run`, `merlin bench`, `merlin kl`, and `merlin serve`
  (`/v1/chat/completions` sync + SSE with `enable_thinking`, `/v1/logprobs`,
  `/v1/models`, `/health`, `--pid-file`).
- **Verification & benchmarks:** Real-GPU differential tests against pure-CPU
  `f64` reference kernels across all crates, `merlin kl` parity tooling, and
  reproducible M4 Max comparison scripts in `scripts/`.
