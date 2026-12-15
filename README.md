# Merlin

<p align="center">
  <a href="https://github.com/existential-birds/merlin/blob/main/Cargo.toml"><img alt="Merlin version" src="https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fexistential-birds%2Fmerlin%2Fmain%2FCargo.toml&amp;query=%24.workspace.package.version&amp;prefix=v&amp;label=Version&amp;color=FFD64D&amp;style=for-the-badge&amp;logo=github&amp;logoColor=FFD64D&amp;labelColor=16132B"></a>
  <a href="https://github.com/existential-birds/merlin/actions/workflows/ci.yml"><img alt="CI on main" src="https://img.shields.io/github/actions/workflow/status/existential-birds/merlin/ci.yml?branch=main&amp;label=CI&amp;style=for-the-badge&amp;logo=githubactions&amp;logoColor=white&amp;labelColor=16132B"></a>
  <br>
  <a href="https://doi.org/10.5281/zenodo.24984240"><img alt="Cite Merlin on Zenodo" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24984240-FFB476?style=for-the-badge&amp;logo=zenodo&amp;logoColor=FFB476&amp;labelColor=16132B"></a>
  <a href="https://github.com/existential-birds/merlin/blob/main/LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache_2.0-E39DFD?style=for-the-badge&amp;logo=apache&amp;logoColor=E39DFD&amp;labelColor=16132B"></a>
</p>

Native Rust + Metal text-only LLM inference engine for Apple Silicon. Loads Hugging Face BF16 and MLX quantized safetensors (`affine` 4/6/8-bit, `mixed-4-8`, `mxfp8`, `nvfp4`) directly — no Python runtime and no GGUF conversion.

On Apple M4 Max (`c1` single-stream), Merlin reaches **`98–103 tok/s`** on 48-visit looped MoE (`Inkling-2-Mini-4bit`, **`2.12×–2.17×`** over pipelined `mlx-vlm`), **`161–167 tok/s`** in 4-bit and **`55.5 tok/s`** (`467 GB/s`) in BF16 on `Qwen/Qwen3.5-4B` (**`1.08×–1.14×`** over pipelined `mlx-vlm` with lower peak RAM), and **`71.6 tok/s`** (`-1.9 GiB` RAM) with load-time `--bf12`, while maintaining exact greedy parity against FP32 MLX.

![Merlin vs. mlx-vlm decoding Inkling-2-Mini-4bit on Apple M4 Max (1x real-time)](docs/assets/inkling2_race.gif)

*1× real-time sequential capture on Apple M4 Max (`existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`, `T = 0`, 342 tokens, exact 342/342 greedy parity): Merlin (`--kv-f32 --chain 8`) finishes in `3.59s` (`95.3 tok/s` end-to-end) vs. pipelined `mlx-vlm` (`mx.async_eval`) in `7.89s` (`43.3 tok/s`).*

## Quick Start

Requires Apple Silicon macOS, Rust 1.92+, and Xcode / Metal Toolchain (`xcrun metal`).

**Prompt for a coding agent (Claude Code, Codex, Cursor, Antigravity):**

```text
Clone https://github.com/existential-birds/merlin on this Apple Silicon Mac, verify Rust 1.92+ and `xcrun metal`, build `cargo build --release --bin merlin`, and run `cargo test --workspace` and `./target/release/merlin probe`. Then locate or download either `Qwen/Qwen3.5-4B` (HF BF16 or MLX 4-bit) or `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`, run `./target/release/merlin inspect <model_path>` and `./target/release/merlin bench <model_path> --prompt-len 32 --gen-tokens 128 --chain 8`, and optionally start `./target/release/merlin serve <model_path> --port 8080 --chain 8` to verify `/health`, `/v1/chat/completions`, and `/v1/logprobs`.
```

**CLI:**

```bash
cargo build --release --bin merlin
cargo test --workspace                                                    # CPU f64 + real-GPU differential tests
./target/release/merlin probe                                             # Measure M4/M-series DRAM & GEMV bandwidth
./target/release/merlin inspect /path/to/model                            # Text-only weight & quant summary
./target/release/merlin run /path/to/model --max-tokens 128 "Hello."      # Interactive / single-prompt generation
./target/release/merlin bench /path/to/model --prompt-len 32 --gen-tokens 128 --chain 8
./target/release/merlin serve /path/to/model --port 8080 --chain 8        # OpenAI-compatible HTTP server
./target/release/merlin kl /path/to/model --oracle oracle.json --verify-greedy --chain 8
```

## Benchmarks (Apple M4 Max)

Measured on a quiet Apple M4 Max (40-core GPU, 48 GB, `546.1 GB/s` LPDDR5X; `merlin probe`: `462.1 GB/s` copy, `514.0 GB/s` BF16 `lm_head` GEMV) in isolated subprocesses (`c1`, no MTP/speculation, `prompt = 32`, `gen = 128`, `N = 3` runs, `merlin chain = 8`) against pipelined `mlx-vlm 0.8.1` (`mlx 0.32.5`, `mx.async_eval`). Reproduce with [`scripts/bench_m3_comparison.py`](scripts/bench_m3_comparison.py).

| Model | Format | `mlx-vlm` (`tok/s`) | Merlin `T = 0` (`tok/s`) | Merlin `T = 0.6, min_p = 0.05` | Speedup | Peak RAM (MLX / Merlin) | Parity vs. FP32 MLX |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `Qwen/Qwen3.5-4B` | `q4_affine_g64` | `145.4` | **161.5** *(166.6 peak)* | **164.1** | **`1.11×` / `1.14×`** | `2.77` / **2.57 GiB** | `1.21e-6` nats (`256/256`) |
| `Qwen/Qwen3.5-4B` | `nvfp4_g16` | `144.0` | **163.2** *(164.3 peak)* | **162.2** | **`1.13×` / `1.13×`** | `2.77` / **2.57 GiB** | `1.06e-6` nats (`256/256`) |
| `Qwen/Qwen3.5-4B` | `bf16` | `51.2` | **55.5** *(55.6 peak)* | **55.2** | **`1.08×` / `1.08×`** | `8.89` / **8.22 GiB** | `1.10e-5` nats (`256/256`) |
| `Inkling-2-Mini-4bit` | mixed `nvfp4`/`mxfp8`/`q4` (`kv=Bf16`) | `46.2` | **98.1** *(99.8–102.9 cool)* | **96.3** *(99.3–103.2 cool)* | **`2.12×` / `2.09×`** *(2.17× standalone)* | `16.74` / `17.81 GiB` | `2.12e-3` nats (`114/128`) |
| `Inkling-2-Mini-4bit` | mixed `nvfp4`/`mxfp8`/`q4` (`kv=F32`) | `46.2` | **100.5–101.0** | — | **`2.18×`** | `16.74` / `18.05 GiB` | **`7.21e-9` nats (`128/128`)** |

### All 8 Weight Formats (`Qwen/Qwen3.5-4B`, M4 Max)

| Format | Merlin `tok/s` | Phys BW (GPU) | Peak RAM | Mean KL (nats) | 256-tok Greedy |
| --- | ---: | ---: | ---: | ---: | --- |
| `bf16` | `55.5` | `467.1 GB/s` | `8.22 GiB` | `1.10e-5` | `256/256` |
| `--bf12` | `71.6` | `429.8 GB/s` | `6.33 GiB` | `1.11e-5` | `256/256` |
| `q8_affine_g64` | `97.5` | `436.8 GB/s` | `4.54 GiB` | `1.00e-6` | `256/256` |
| `mxfp8_g32` | `96.9` | `421.2 GB/s` | `4.42 GiB` | `2.62e-6` | `256/256` |
| `q6_affine_g64` | `120.8` | `414.1 GB/s` | `3.56 GiB` | `8.63e-7` | `256/256` |
| `mixed_4_8` | `139.4` | `402.3 GB/s` | `3.05 GiB` | `3.63e-6` | `256/256` |
| `nvfp4_g16` | `163.2` | `387.3 GB/s` | `2.57 GiB` | `1.06e-6` | `256/256` |
| `q4_affine_g64` | `161.5` | `383.6 GB/s` | `2.57 GiB` | `1.21e-6` | `256/256` |

See [`docs/JOURNAL.md`](docs/JOURNAL.md) for full GPU-timestamp timings, `BF16-equiv GB/s`, load times, and per-stage profiling.

## Supported Scope

- **Models:** `Qwen3.5` (hybrid Gated DeltaNet + GQA) and `Inkling-2-Mini` (48-visit looped MoE). Multimodal vision/MTP prefixes are stripped automatically at load time.
- **Weight formats:** HF `BF16`, load-time `--bf12` (12-bit BF16 compression for smaller footprint and faster greedy decode), MLX `affine` (`4/6/8-bit`, `mixed-4-8`), `mxfp8`, and `nvfp4`.
- **Server (`merlin serve`):** OpenAI-compatible `POST /v1/chat/completions` (sync + SSE, `enable_thinking`), `POST /v1/logprobs`, `GET /v1/models`, `GET /health`, and `--pid-file`.
- **Verification:** Every Metal kernel is tested on Apple Silicon against a pure-CPU `f64` reference (`cargo test --workspace`), with `merlin kl` for end-to-end KL and greedy parity checks.
- **Current limits:** Single-stream (`c1`), text-only, `Qwen3.5` and `Inkling-2-Mini` only, no quantized KV cache or prefix caching yet.

## Docs

- [`DESIGN.md`](DESIGN.md) — Crate layout, memory placement, and verification architecture
- [`PLAN.md`](PLAN.md) — Completed milestones (M0–M3) and M4 roadmap
- [`docs/JOURNAL.md`](docs/JOURNAL.md) — Engineering log, full hardware measurements, and reverted experiments
- [`docs/QWEN35_SPEC.md`](docs/QWEN35_SPEC.md) · [`docs/INKLING2_SPEC.md`](docs/INKLING2_SPEC.md) — Model tensor schemas and math contracts
- [`RESEARCH.md`](RESEARCH.md) · [`docs/ALPHAXIV_NOTES.md`](docs/ALPHAXIV_NOTES.md) — Prior art and Apple Silicon kernel notes

## License

[Apache-2.0](LICENSE).
