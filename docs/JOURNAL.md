# Merlin Engineering Journal

A chronological record of hypotheses, measurements, bugs caught, prior art, and falsified dead ends while building **Merlin** — a text-only, native Rust + Metal LLM inference engine for Apple Silicon.

**Hardware & toolchain target:** MacBook Pro `Mac16,6` — Apple M4 Max (16-core CPU [12P + 4E], 40-core GPU, 48 GB unified memory, 48 MB SLC, **546.1 GB/s rated LPDDR5X peak**, `~15.2 TFLOPS` FP32 FMA / `~8.1 TOPS` non-FMA ALU), macOS `26.6.1` (`25G76`), Apple Metal `32023.922` (`metalfe-32023.922.4`), `rustc 1.98.0`.

> *Note on ceilings & baseline methodology across entries:*
> - **Bandwidth ceilings (Entries 1–3):** Early notes used a `440 GB/s` nominal figure close to 50/50 read+write copy (`421–462 GB/s`). Read-only LPDDR5X GEMV reaches `504–517 GB/s` (`92%–95%` of the rated `546.1 GB/s` bus). All entries distinguish **physical DRAM GB/s** (`actual_bytes / t`) from **BF16-equivalent GB/s** (for sub-16-bit layouts or pruning).
> - **`mlx-vlm` baseline evolution (Entries 2–6 vs. Entry 7):** Entries 2–6 compared against unpipelined per-token `.item()` sync in `mlx-vlm` (`mlx 0.32.4`). **Entry 7** upgrades the head-to-head baseline to pipelined `mx.async_eval` (`mlx 0.32.5` + [`existential-birds/mlx-vlm@595f55d1`](https://github.com/existential-birds/mlx-vlm/commit/595f55d1)), which raises `mlx-vlm` `Qwen3.5-4B` from `24.95 → 51.22 tok/s` (BF16) and `122.25 → 145.38 tok/s` (`q4_affine_g64`). Use **Entry 7** for current head-to-head comparisons.

---

## 2026-12-08 — Entry 1: Milestone 0 Baseline & Motivation

### Context
Merlin started after hitting two practical bottlenecks on Apple Silicon:
1. **Python/MLX dispatch overhead on looped models (`Inkling-2-Mini`):** 48 looped layer visits emitted 9,951 Python/MLX ops per token (`13.7 ms` CPU dispatch floor vs. `9.9 ms` GPU weight reads; `46.5 tok/s` achieved vs. `139 tok/s` bandwidth ceiling).
2. **Multimodal sprawl in `mlx-vlm`:** 459K LOC across 291 multimodal/OCR/audio/mesh models. Even instantiating a text-only `Qwen3_5` `LanguageModel` in our oracle script failed with `AttributeError: 'NoneType' object has no attribute 'vision_config'` inside `get_rope_index` until given a dummy `VisionConfig()`.

### M0 Measurements (`cargo run --release -- probe`, Apple M4 Max)
- Recommended VRAM: `37.44 GiB` (max single buffer `28.08 GiB`)
- Initial constant-fill probe (M0 used an unoptimized Shared kernel, and constant-fill weights later inflated M1 kernel microbenchmarks via hardware DRAM compression until Entry 3 switched `probe` to SplitMix64): `copy_bandwidth_f4 = 401.1 GB/s`, `gemv_bf16` MLP = `420.1 GB/s`, `lm_head` = `443.2 GB/s`.

---

## 2026-12-08 — Entry 2: M1 Bootstrap & Real `Qwen3.5` Checkpoint Findings

### Verification-First Parallel Architecture
- Split `crates/merlin-metal/build.rs` to compile `shaders/{core,attention,deltanet,mlp_head,quant,sample}.metal` into one embedded `merlin.metallib`.
- Added `crates/merlin-ops` with a narrow `KernelBackend` trait, an `f64`-accumulated pure-Rust `CpuRefBackend` (0% GPU), and 5 Proptest algebraic invariants (`gated_delta_chunked == token_by_token`, `causal_conv1d_silu` chunked == streaming, `gqa_sdpa` prefill == incremental, hybrid KV+GDN snapshot rollback == bitwise untouched, Philox-4x32-10 sampling invariants).

### Checkpoint Nuances on Local `Qwen/Qwen3.5-4B`
Inspecting local `Qwen/Qwen3.5-4B` (`8.412 GB` text backbone; `297` vision tensors + `15` `mtp.*` tensors stripped cleanly by `merlin inspect`) exposed three details needed for exact parity:
1. **Mixed `F32` + `BF16` tensors:** 378 tensors are `BF16`, while all 24 `linear_attn.A_log` and 24 `linear_attn.norm.weight` tensors are stored in `F32`. `ModelWeights::tensor_f32_vec` transparently decodes `F32`, `BF16`, and `F16`.
2. **Tied vs. untied embeddings:** `Qwen/Qwen3.5-4B` has `tie_word_embeddings: true`, so `embed_tokens.weight` (`1.2714 GB`) is scanned every decode step as `lm_head` (`8.410 GB` decode bytes). Untied 9B checkpoints (`Qwen3.5-9B`) only row-gather `embed_tokens` and keep it `mmap`ped.
3. **Zero-centered RMSNorm (`+1.0`) auto-detection:** Raw HF checkpoints (`conv1d.weight` shape `[C, 1, K]` or non-`language_model.*` keys) store RMSNorm weights zero-centered (`1 + w`), whereas sanitized MLX checkpoints bake `+1.0` in. `ModelWeights::should_add_one_to_norm` mirrors `mlx-vlm` and leaves `linear_attn.norm.weight` as standard `* w`.

### Exact `mlx-vlm` Oracle Baseline (`Qwen/Qwen3.5-4B`, Apple M4 Max)
Generated both a synthetic 4-layer oracle (`target/oracle/tiny_qwen35`) and full [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) FP32/BF16 oracles via [`scripts/dump_qwen35_oracle.py`](../scripts/dump_qwen35_oracle.py) *(note: Entries 2–5 measured an unpipelined per-token `.item()` sync loop on `mlx 0.32.4`; see Entry 7 for the upgraded pipelined `mx.async_eval` baseline at `51.22 tok/s`)*:
- `mlx-vlm` BF16 load time: `6.40 s`
- Prefill (29 tokens, including first-call MLX compile): `2774.7 ms`
- Greedy decode (256 tokens): **`24.95 tok/s`** (`40.1 ms/tok`, `~210 GB/s` physical = `38.4%` of M4 Max's `546.1 GB/s` bus).

---

## 2026-12-08 — Entry 3: Milestone 1 Complete (`256/256` Exact Parity, `1.92×` Over `mlx-vlm`)

### Kernel Implementation & Adversarial Bug Catches
Four parallel kernel tracks (`deltanet`, `attention`, `mlp-head`, `sample`) landed with `33/33` real-GPU differential tests passing against `CpuRefBackend`. An adversarial audit caught 7 P0 bugs plus a key benchmark artifact before CLI integration:
1. **Apple Silicon Hardware DRAM Compression Artifact (Measurement Hygiene):** Constant-fill weight buffers triggered lossless hardware memory compression / zero-block bypass on M4 Max (a well-known Apple GPU microbenchmarking hazard documented in Apple's Metal docs and [`philipturner/metal-benchmarks`](https://github.com/philipturner/metal-benchmarks)), inflating synthetic GB/s. Switching `merlin probe` to high-entropy SplitMix64 values gave honest physical measurements:
   - `copy_bandwidth_f4` (`256 MiB × 2`): **`421.6–445.0 GB/s`**
   - `gemv_bf16` MLP (`12288 × 4096`): **`464.0 GB/s`** (read-only LPDDR5X exceeds 50/50 R+W copy)
   - `gemv_bf16` `lm_head` (`248320 × 4096`): **`459.9 GB/s`**
2. **Missing `<|im_end|>` (`248046`) EOS token** on `Qwen/Qwen3.5-4B` (only `248044` is listed in `config.json`; fixed via `resolve_qwen_eos_token_id`).
3. **`gemv_bf16` misaligned `bfloat4*`/`float4*` cast** when `cols % 4 != 0` or unaligned offsets (fixed with `aligned_vec4` + scalar fallback).
4. **`commit_and_time` missing `MTLCommandBufferStatus::Completed` check** (fixed → returns `MetalError::CommandFailed`).
5. **`-ffast-math` + `NaN` bugs** in `sample.metal` and `mlp_head.metal` (fixed by compiling sensitive shaders under `-fno-fast-math` in `build.rs` + explicit `isnan` checks).
6. **`should_add_one_to_norm` double-shift** on pure-text `mlx-lm` checkpoints (fixed via `has_conv1d_weight`).
7. **`MetalBuffer::NoCopy` read-only `is_writable` guard**, page-aligned `embed_tokens` subrange windowing, `format_qwen35_chat` `rsplit_once("</think>")`, and typed `RusageInfoV4` for lifetime `peak_phys_footprint`.

### 3-Way KL Triangle (Why `mlx-vlm BF16` Diverged at Token 53)
- `mlx-vlm` BF16 truncates intermediate activations to BF16 (7-bit mantissa), whereas Merlin keeps activations in FP32:
  - `mlx-vlm BF16` vs. `mlx-vlm FP32`: `mean KL = 2.625e-4 nats`, **`first_mismatch = 53`**.
  - **Merlin (`kv=F32`) vs. `mlx-vlm FP32`:** `mean KL = 9.123e-6 nats`, `max KL = 5.395e-5 nats`, `top1 = 29/29`, **`256 / 256` exact greedy match**.
  - **Merlin (`kv=Bf16`, `chain=8`) vs. `mlx-vlm FP32`:** `mean KL = 1.110e-5 nats`, `max KL = 7.236e-5 nats`, `top1 = 29/29`, **`256 / 256` exact greedy match**.

### M1 End-to-End Performance (`Qwen/Qwen3.5-4B`)
- **M1 v1 (`chain=8`):** **`47.91 tok/s` wall** (`48.38 tok/s` GPU, `406.8 GB/s` phys = `74.5%` of `546.1 GB/s`), **`1.92×`** vs. `mlx-vlm` (`24.95 tok/s`), `9.23 GiB` peak `phys_footprint`.
- **GPU-indirect token chaining (`chain=1` vs. `chain=8`):** cut host-GPU bubble by 96% (`1.62 ms → 0.07 ms/tok`, `+11.2%` wall speedup).
- **Load bottleneck diagnosed:** Faulting `8.7 GB` `mmap` into macOS's Unified Buffer Cache while copying `8.4 GB` into 350 `StorageModePrivate` buffers spiked RAM demand to `17.1 GB`, invoking macOS memory compression (`18–25 s` load).

---

## 2026-12-08 — Entry 4: M1.5 Core Engine (`55.9 tok/s` BF16, Zero-Spill Prefill, Host Hardening)

### Core BF16 Improvements Shipped in `crates/`
1. **Direct-IO Single-Slab Loader (`DirectCheckpointReader`):** Applying `fcntl(F_NOCACHE, 1)` + 8-thread parallel `pread` (a macOS direct-I/O technique with prior art in `llama.cpp` / `mlx` streaming extensions and Apple's `MTLIOCommandQueue`) into one contiguous `8.41 GB` slab eliminated the `17.1 GB` `mmap` + `StorageModePrivate` double-buffering spike, cutting load time from `25.37 s` to **`~1.35–1.40 s` cold NVMe** (`0.40–0.57 s` when warm in macOS file cache) and peak `phys_footprint` from `9.23 → 8.22–8.29 GiB`.
2. **128-Bit `uint4` 2-Row BF16 GEMV (`gemv_bf16_uint4_2row`):** Unpacking 8×BF16 per 128-bit load reaches **`504–517 GB/s`** physical read bandwidth (`92%–95%` of M4 Max's `546.1 GB/s` rated bus) on SplitMix64 weights.
3. **5-in-1 Fused GDN Decode Kernel (`gdn_decode_mega_f16_state`) + SLC-Resident FP16 State:**
   - Fixed a cross-threadgroup WAR race in the first sketch by restructuring to twin-head `groups=(hk, 1, 1)` 512-thread dispatch.
   - Shrinking 24 layers of `[32, 128, 128]` recurrent state from `50.3 MB` (`FP32`, overflowing M4 Max's `48 MB` SLC) to **`25.2 MB` (`FP16`, SLC-resident)** sped up all 24 GDN layers from `0.481 → 0.203 ms` (`8.5 µs/layer`).
4. **Fused Attention, SwiGLU, RMSNorm, and Metal Port of `FlashSampling` ([Ruiz et al., `arXiv:2603.15854`](https://arxiv.org/abs/2603.15854)):**
   - Stacked 4-way GDN `in_proj`, 3-way QKV, fused row-interleaved `gate+up+SwiGLU`, fused `residual_add+rmsnorm`, 2-pass `bfloat4` GQA FlashDecoding, and a Metal 3.2 implementation of `FlashSampling` (one-pass Gumbel-Max + Philox-4×32-10 in [`sample.metal`](../crates/merlin-metal/shaders/sample.metal), 2000-seed chi-square verified; `55.87 tok/s` stochastic vs. `55.89 tok/s` greedy).
5. **Zero-Spill Prefill MMA (`xcrun metal -S -emit-llvm`):**
   - `simdgroup_matrix` register-spill cliffs on Apple GPUs are well documented across [`philipturner/metal-flash-attention`](https://github.com/philipturner/metal-flash-attention), [`ml-explore/mlx`](https://github.com/ml-explore/mlx), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`ggml-metal`). Inspecting LLVM IR (`metalfe`) revealed that even with `#pragma unroll`, indexing `simdgroup_float8x8 acc[2][4]` by loop variable `ni` still emitted `%alloca` stack spills (`~114.2 GB` ghost stack traffic per 32-token prefill).
   - Unrolling into explicit scalar registers (`c00..c13`) compiled with **`0 allocas` across all 5 GEMMs**, cutting 32-token prefill from **`84.4 ms → 36.3 ms GPU`** (`2.33×`, `878 tok/s` wall) and 128-token prefill to **`98.1 ms GPU`** (`1,302 tok/s` wall).
6. **Host/CLI P0 Bugs Caught & Fixed:**
   - Rust declaration-order drop UB in `EmbedStorage::NoCopyMmap` (backing `mmap` previously dropped before `MTLBuffer`).
   - `stdout` freeze on BPE tokens splitting multi-byte UTF-8 (`emit_delta`).
   - `decode_stochastic_chained` silently ignoring `top_p` / `repetition_penalty` and leaving `out_token` unwritten on `temperature = NaN`.
   - Eliminated `4–32 GiB` full-logits allocation on `merlin run --temperature > 0` and fixed `SlabWriter::Private` staging RAM inflation (`9.48 → 8.28 GiB`).

---

## 2026-12-08 — Entry 5: M1.5 Final — Per-Head FP32 Log-Gauge GDN, End-to-End `--bf12` (`71.7 tok/s`), & Honest Hardware Lessons

### 1. Per-Head FP32 Log-Gauge (`3.0 KiB`) for FP16 GDN Recurrent State
Naive FP16 GDN state suffers multiplicative decay-freeze on slow-decay heads (`g ≈ 1`, with `Qwen/Qwen3.5-4B` reaching `Q_max ≈ 8,772` at layer 0 head 5; `Q = 4,000` stressed in `deltanet.rs`) because multiplying an FP16 value by `0.9998` rounds back to itself.
- **Implementation ([`deltanet.metal`](../crates/merlin-metal/shaders/deltanet.metal), [`metal_engine.rs`](../crates/merlin-model/src/metal_engine.rs)):** Store `S_h = α_h(FP32) · S̃_h(FP16)` with per-head `α_h ∈ [0.5, 1.0]` (`24 × 32 × 4 B = 3.0 KiB` total). On decode, update `α_h ← α_h · g` in FP32 with a 3-regime gauge: `>= 0.5` (`s_mul = 1`), `[0.25, 0.5)` (exact power-of-2 `s_mul = 0.5`, zero mantissa rounding), and `< 0.25` (absorb & reset to `1.0`). Multi-turn prefill reads `state_scale` read-only with zero cross-TG WAR races.
- **Verification (`13/13` `deltanet` tests):** `gdn_f16_log_gauge_eliminates_4096_step_decay_freeze_and_supports_multiturn_prefill` shows naive FP16 freezing at `>150%` error over 4,096 steps while log-gauge tracks CPU `f64` to `< 1e-3`, crossing `0.5` renormalizations and multi-turn prefill cleanly.
- **Overhead:** `0.2112 ms` median / `0.2041 ms` p10 across 24 layers (`8.5–8.8 µs/layer`, `< 0.01 ms` overhead vs. naive FP16 — `~8 µs` median / `~1 µs` p10 across 24 layers, within run-to-run noise).
- **Prior art & caveats:** Lightweight alternative to stochastic rounding (*Lost in Rounding*, Weng et al., [`arXiv:2611.12127`](https://arxiv.org/abs/2611.12127)) and mixed-precision quantization (*DAMP*, Zhang et al., [`arXiv:2608.27513`](https://arxiv.org/abs/2608.27513); *LeapQuant*, Pan et al., [`arXiv:2609.38166`](https://arxiv.org/abs/2609.38166)), building on Gated DeltaNet ([Yang et al., `arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)) and GLA/FLA ([`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)). Applies only to scalar-decay recurrences and does **not** eliminate additive rounding bias on tiny delta writes.

### 2. End-to-End `--bf12` (`BF8+M4` + Cauchy-Schwarz Greedy `lm_head`) on Real `Qwen/Qwen3.5-4B`
Merlin's `--bf12` mode combines two published techniques into one shared split-plane unified-memory layout ([`bf12.metal`](../crates/merlin-metal/shaders/bf12.metal), [`bf12.rs`](../crates/merlin-metal/src/bf12.rs), [`metal_engine.rs`](../crates/merlin-model/src/metal_engine.rs), [`main.rs`](../crates/merlin-cli/src/main.rs)):
- **12-bit row-windowed split-plane weights (`BF8 + M4`):** Adapts fixed-width 12-bit BF16 exponent compression (*NyoomFloat12*, Liberman, Fang, Zhang, Dao & Fu, NeurIPS 2026, [`dphnAI/nf12`](https://github.com/dphnAI/nf12); cf. variable-length *DFloat11*, Zhang et al., [`arXiv:2504.11651`](https://arxiv.org/abs/2504.11651)) and bit-plane weight splitting (*Any-Precision LLM*, Park et al., ICML 2024, [`arXiv:2402.10517`](https://arxiv.org/abs/2402.10517), [`SNU-ARC/any-precision-llm`](https://github.com/SNU-ARC/any-precision-llm)). Each row stores `exp_base = row_max - 14`, packing 4-bit exponent offset + sign + top 3 mantissa bits into `BF8` and low 4 mantissa bits into `M4`.
  - *Honest caveat vs. NyoomFloat12:* NF12 is strictly lossless via a verbatim escape buffer; Merlin's `BF12` flushes sub-window weights (`exp < exp_base`) to `0.0`. On real `Qwen/Qwen3.5-4B`, `99.9999965%` of weights fall inside the window (`147` weights flushed), with worst-row relative L2 **`7.489e-5`** (enforced `< 1e-3` at load time). *(Note: an earlier draft misprinted squared rel L2 `4.56e-9` and `"100% constant 0,1,1"` — both corrected here.)*
- **2-stage Cauchy-Schwarz `lm_head` pruning:** Adapts exact quantized MIPS pruning (*LEMP*, Teflioudi, Gemulla & Mykytiuk, ACM SIGMOD 2015 / TODS 42(1); *FEXIPRO*, Li et al., ACM SIGMOD 2017, [`doi:10.1145/3035918.3064009`](https://doi.org/10.1145/3035918.3064009); *Exact Vocabulary Decoding from Far Memory with Groupwise Residual Certificates*, ICLR 2027 OpenReview submission) using standard mid-rise uniform rounding midpoint `m4 = 7.5` (`0x00078000u`, cutting residual radius `1.91×`), RMSNorm-weight-absorbed per-row Higham dot-product error bounds (`-fno-fast-math`, strict `isnan`/`isfinite`), and an overflow full-scan fallback.
  - *Scope caveat:* End-to-end `--bf12` applies CS pruning to **greedy (`T = 0`) decode only** (Stage-2 `cutoff_delta` support for `min_p` is unit-tested in `merlin-metal`, while end-to-end `T > 0` / `rep_pen != 1.0` falls back to full BF12 logits). Does **not** accelerate full softmax/KL and is superseded on main weights once M2 4-bit quantization lands (though still useful for near-lossless BF16 serving or higher-precision `lm_head`).

#### Real 32-Layer `Qwen/Qwen3.5-4B` End-to-End Benchmarks (`merlin bench` & `merlin kl`, M4 Max)

| Mode (`Qwen/Qwen3.5-4B`, `chain=8`, `kv=Bf16`, `gdn=F16`) | Load | Prefill (32) | Decode (128) | Physical BW (GPU) | BF16-Equiv BW (GPU) | Peak `phys_footprint` | Parity vs. `mlx-vlm` F32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mlx-vlm` BF16 *(unpipelined sync, `mlx 0.32.4`; see Entry 7 for `51.2 tok/s` `async_eval`)* | `6.40 s` | `2775 ms` (29 tok, w/ compile) | `24.95 tok/s` | `~210 GB/s` | `~210 GB/s` | — | `2.625e-4` nats (mismatch @ tok 53) |
| Merlin BF16 `SharedSingleSlab` | `0.57 s` warm (`1.40 s` cold) | `36.31 ms` | `54.72 tok/s` wall (`54.79` GPU) | `460.7 GB/s` (`84.4%` bus) | `460.7 GB/s` | `8.22 GiB` | `1.098e-5` nats, `256/256` exact |
| **Merlin BF12 `SharedSingleSlab`** | `1.43 s` | `37.33 ms` | **`71.63 tok/s` wall (`71.74` GPU, `1.31×`)** | `429.8 GB/s` (`78.7%` bus) | `603.3 GB/s` | **`6.33 GiB`** (`6.27` in `kl`) | **`1.107e-5` nats (`max 7.083e-5`), `256/256` exact** |
| Merlin BF12 `PrivateSingleSlab` | `10.44 s` | `37.43 ms` | `71.85 tok/s` wall (`71.96` GPU) | `431.1 GB/s` (`78.9%` bus) | `605.1 GB/s` | `6.25 GiB` | same (`tiny_oracle` verified) |

- **Live `Qwen/Qwen3.5-4B` Cauchy-Schwarz stats:** `mean = 9.4–11.8 / 248,320` (`0.0038%–0.0047%`), `max = 98–390` survivors across 129–256 real autoregressive steps; `bf12_max_row_rel_l2 = 7.489e-5`.
- **Isolated kernel microbenchmark (`cargo test --release -p merlin-metal bench_bf12_vs_bf16_m4_max -- --ignored --nocapture`, synthetic SplitMix64, 3× cold ring, realistic `RMS(g) = 3.21`):**
  - MLP `[12288 × 4096]`: BF16 `0.1947 ms` (`517.2 GB/s` phys) → BF12 `0.1558 ms` (`485.0 GB/s` phys / `646.4 GB/s` BF16-equiv, `1.25×`).
  - `lm_head [248320 × 2560]` Sharp (`2` surv): `2.5255 → 1.2958 ms` (`491.2 GB/s` phys / `981.2 GB/s` BF16-equiv, `1.95×`, bit-exact).
  - `lm_head` Hard Flat (`146` surv): `2.5210 → 1.3234 ms` (`481.3 GB/s` phys / `960.7 GB/s` BF16-equiv, `1.90×`, bit-exact).

### 3. `SharedSingleSlab` vs. `PrivateSingleSlab` (End-to-End Reconciliation)
An earlier uncommitted raw-read microbenchmark favored `PrivateSingleSlab` by `~4.6%`. However, end-to-end on real `Qwen/Qwen3.5-4B`, `PrivateSingleSlab` tied BF16 (`17.87 ms/tok` in the Entry 4 A/B run) and beat BF12 `SharedSingleSlab` by only **`+0.3%`** (`71.85` vs. `71.63 tok/s`) while costing **`7.3×` slower load** (`10.44 s` vs. `1.43 s`). `SharedSingleSlab` remains the default.

### 4. Falsified Dead Ends & Hardware Lessons
- **M-Major Prefill Grid Swizzle (Falsified live on `Qwen/Qwen3.5-4B`):** Regressed `S = 128` (`97.88 → 98.75 ms`) and `S = 256` (`194.00 → 194.81 ms`). Reverted cleanly; `S >= 128` prefill is compute/2-barrier MMA bound (`~9.4 TFLOPs`), not SLC-thrash bound.
- **Measured M4 Max Runtime Constraints:**
  - `MTLDispatchTypeConcurrent` + naive per-op explicit barriers regressed `+29.4%` vs. serial encoding on small graphs; `CPUCacheModeWriteCombined` regressed `-33%` cold fill / `53×` CPU readback; concurrent CPU/AMX DRAM traffic steals `15%–19%` GPU bandwidth.
  - Cold-DRAM microbenchmarks on M4 Max must use `>= 4×` SLC (`>= 200 MiB`) rings, incompressible SplitMix64 fills (to defeat hardware zero/constant-page compression), and live CPU-verified output checksums.

### Next Up — Milestone 2 (`PLAN.md`)
Implement **`crates/merlin-metal/shaders/quant.metal`** (MLX `affine-4/6/8`, `nvfp4`, `mxfp8` direct `F_NOCACHE` loading and in-register dequantized GEMV/QMM) and **`merlin-server`** (`axum` `/v1/chat/completions`, `/v1/logprobs`).

---

## 2026-12-08 — Entry 6: Milestone 2 Complete — MLX `affine-4/6/8`, `mixed-4-8`, `mxfp8`, `nvfp4` (`0 Allocas`) & `merlin-server`

### 1. Bit-Level MLX `0.32.4` Loader, CPU `f64` Reference, and `quant.metal` Kernels
- **`crates/merlin-ops/src/quant.rs` & `crates/merlin-weights/src/lib.rs`:** Implemented exact MLX `0.32.4` bit-level decoders for `affine` (4/6/8-bit, `g ∈ {32, 64, 128}`, `BF16`/`F16`/`F32` scales & biases, including negative scales and contiguous 3-byte 6-bit cross-word unpacking), `mxfp8` (`g=32`, FP8 E4M3FN × E8M0), and `nvfp4` (`g=16`, FP4 E2M1 × FP8 E4M3FN), verified bit-for-bit against live MLX `0.32.4` CPU (256/256 FP8 E4M3FN, 256/256 E8M0, 16/16 FP4 E2M1, 64/64 affine-6 cross-word codes, 640/640 golden vectors). Added `config.json["quantization"]` per-module override parsing (including `mixed-4-8` and dense overrides) and zero-conversion `F_NOCACHE` raw `pread` streaming into a single contiguous Metal slab.
- **`crates/merlin-metal/shaders/quant.metal` & `crates/merlin-metal/src/quant.rs`:** Implemented 50 specialized Metal 3.2 kernels across all 5 MLX formats: 2-row simdgroup-cooperative `qmv`, row-interleaved fused `qmv_swiglu`, zero-logit-buffer greedy `lm_head` + `FlashSampling` `lm_head`, GPU-indirect-chainable `embed_gather_quant`, and explicit-scalar-accumulator prefill MMA (`qmm`, `qmm_split4`, `qmm_swiglu`) audited via `xcrun metal -S -emit-llvm` at **`0 allocas`** (compiled with `-fno-fast-math`). *Caveats:* Apple Silicon Metal FP32 DAZ/FTZ flushes E8M0 `0x00` (`2^-127` subnormal) to `0.0` on multiply (matching MLX GPU), and `qmm` stages dequantized weight tiles in `half` (max `65504`) for MMA.
- **Isolated Kernel Microbenchmark (`cargo test --release -p merlin-metal bench_quant_m4_max -- --ignored --nocapture`, SplitMix64 fills, live CPU checksums, `copy_bandwidth_f4 = 404.3 GB/s`):**
  - Decode QMV `[12288 × 4096]` (`>= 270 MiB` cold-SLC ring): `affine-4bit-g64` `427.6 GB/s phys` (`1,517.7 GB/s BF16-equiv`, `0.0664 ms`), `nvfp4-g16` `430.5 GB/s phys` (`1,528.2 GB/s BF16-equiv`, `0.0659 ms`), `affine-6bit-g64` `434.9 GB/s phys` (`1,069.6 GB/s BF16-equiv`, `0.0942 ms`), `affine-8bit-g64` `464.0 GB/s phys` (`872.9 GB/s BF16-equiv`, `0.1154 ms`), `mxfp8-g32` `462.0 GB/s phys` (`895.4 GB/s BF16-equiv`, `0.1125 ms`).
  - Fused greedy `lm_head [248320 × 2560]` (`341–644 MiB` single matrix): `468.6–499.9 GB/s phys` (`85.8%–91.5%` of M4 Max's `546.1 GB/s` bus; `1,666–1,756 GB/s BF16-equiv` for 4-bit).
  - Prefill QMM `[seq=64, 12288 × 4096]` (`27–51 MiB` compute-bound matrix): `9.39–9.97 TFLOPS` (`0.646–0.686 ms`) across all 5 formats.

### 2. Mixed-Precision `Qwen3.5` Runtime & `merlin-server`
- **`crates/merlin-model`:** Wired `WeightPrecision::Quantized` into both `Qwen35CpuModel` and `Qwen35MetalModel` (`SharedSingleSlab` and `PrivateSingleSlab`), supporting per-layer mixed precision (`mixed-4-8` automatic `QkvWeights::Separate` when `v_proj` is 8-bit while `q_proj`/`k_proj` are 4-bit, fused `InProjWeights`/`QkvWeights`/`GateUpWeights` whenever specs match) and verifying all 6 real MLX `0.32.4` tiny `Qwen3.5` fixtures in `cargo test` (`max KL <= 3.2e-6 nats`, exact `5/5` greedy parity).
- **`crates/merlin-server` & `merlin serve`:** Built a minimal `axum` HTTP server (`POST /v1/chat/completions` sync + SSE with top-level `enable_thinking`, `POST /v1/logprobs`, `GET /v1/models`, `GET /health`, `--pid-file` RAII guard), tested on `CpuRefBackend` (0% GPU) and real Metal (`14/14` server unit + HTTP integration tests).

### 3. Real 32-Layer `Qwen/Qwen3.5-4B` End-to-End Benchmarks ([`scripts/bench_m2_quant_4b.py`](../scripts/bench_m2_quant_4b.py), Apple M4 Max)
Converted local `Qwen/Qwen3.5-4B` with MLX `0.32.4` across all 6 MLX quantization formats and ran isolated subprocess comparisons (`merlin bench --prompt-len 32 --gen-tokens 128 --chain 8` + `merlin kl --verify-greedy --chain 8` against FP32-activation `mlx-vlm` oracles; warm-cache load times `0.12–0.35 s`). *(Note: Entry 6's `mlx-vlm` column used unpipelined per-token `.item()` sync on `mlx 0.32.4`; Entry 7 re-benchmarks `q4_affine_g64`, `nvfp4_g16`, and `bf16` against pipelined `mx.async_eval` on `mlx 0.32.5`, where `mlx-vlm` reaches `145.38`, `144.04`, and `51.22 tok/s`.)*

| Variant (`Qwen/Qwen3.5-4B`, `chain=8`) | `mlx-vlm` `tok/s` | Merlin `tok/s` (wall) | Speedup | Physical BW (GPU) | BF16-Equiv BW (GPU) | Peak `phys_footprint` (MLX / Merlin) | Mean / Max KL (nats) | 256-tok Greedy |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `q4_affine_g64` | `122.25` | **`161.42`** | **`1.32×`** | `383.2 GB/s` (`70.2%` bus) | `1,362.6 GB/s` | `2.85` / **`2.57 GiB`** | `1.21e-6` / `1.48e-5` | **`256/256`** |
| `nvfp4_g16` | `122.63` | **`160.64`** | **`1.31×`** | `381.4 GB/s` (`69.8%` bus) | `1,355.9 GB/s` | `2.86` / **`2.57 GiB`** | `1.06e-6` / `7.19e-6` | **`256/256`** |
| `mixed_4_8` | `108.11` | **`139.37`** | **`1.29×`** | `402.3 GB/s` (`73.7%` bus) | `1,176.0 GB/s` | `3.33` / **`3.05 GiB`** | `3.63e-6` / `1.61e-5` | **`256/256`** |
| `q6_affine_g64` | `95.36` | **`120.84`** | **`1.27×`** | `414.1 GB/s` (`75.8%` bus) | `1,019.4 GB/s` | `3.83` / **`3.56 GiB`** | `8.63e-7` / `6.77e-6` | **`256/256`** |
| `q8_affine_g64` | `80.45` | **`97.54`** | **`1.21×`** | `436.8 GB/s` (`80.0%` bus) | `822.3 GB/s` | `4.81` / **`4.54 GiB`** | `1.00e-6` / `4.62e-6` | **`256/256`** |
| `mxfp8_g32` | `80.09` | **`96.92`** | **`1.21×`** | `421.2 GB/s` (`77.1%` bus) | `816.9 GB/s` | `4.69` / **`4.42 GiB`** | `2.62e-6` / `2.36e-5` | **`256/256`** |

- **Stochastic 4-bit decode (`q4_affine_g64`, `T=0.9, chain=8`):** `164.70 tok/s` wall (`min_p=0.0`, fused `FlashSampling`) and `164.24 tok/s` wall (`min_p=0.05`, 4-stage Philox), `36.0–36.3 ms` 32-token prefill, `2.57 GiB` peak.
- **Live HTTP server verification (`merlin serve` on `q4_affine_g64`):** Passed stochastic `t09` preset (`T=0.9, top_p=1.0, min_p=0.05, rep_pen=1.02, enable_thinking=false, seed=42, stream=false`), SSE `stream=true`, `/v1/logprobs`, and `--pid-file` creation + clean removal on `SIGINT`.
- **Untied checkpoint coverage:** Untied quantized `embed_tokens` + `lm_head` paths (as in 9B `qwen3_5_text` checkpoints) are covered by the 6 tiny oracles and `mixed_dense_quant_and_tied_separate_paths_match_cpu`.

### Next Up — Milestone 3 (`PLAN.md`)
Persistent Metal 4 megakernel (TLA+-checked grid barriers) and `RoutedMoeBlock` + `LoopCore` for `Inkling-2-Mini` (`models--mlx-community--Inkling-2-Mini-4bit`).

---

## 2026-12-08 — Entry 7: Milestone 3 Complete — `Inkling-2-Mini` Looped MoE (`102.9 tok/s` `c1`), Issue #3 Comparison, & Metal 4 Go/No-Go

### 1. Specification, CPU `f64` Reference, and Proptest Invariants (Issue #1)
- Audited [`existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`](https://huggingface.co/existentialbirds/Inkling-2-Mini-mlx-vlm-4bit/tree/3d000db129f97afb3a169749a40a8ee3354c7eb2) (`@3d000db129f97afb3a169749a40a8ee3354c7eb2`, `16.628 GB` text slab after stripping 422 vision tensors; `2.972 GB` physical decode bytes / token, `9.768 GB` BF16-equiv) against [`existential-birds/mlx-vlm`](https://github.com/existential-birds/mlx-vlm) (`perf/inkling2-serving` @ [`f871d0b7`](https://github.com/existential-birds/mlx-vlm/commit/f871d0b7), forked from [`Neywa-Labs/mlx-vlm`](https://github.com/Neywa-Labs/mlx-vlm) / [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm)) and recorded the complete tensor schema and 48-visit math contract in [`docs/INKLING2_SPEC.md`](INKLING2_SPEC.md).
- Implemented all `Inkling-2-Mini` primitives in [`crates/merlin-ops/src/inkling2.rs`](../crates/merlin-ops/src/inkling2.rs) (standard RMSNorm without `+1.0`, weight-free `RMSNorm_0`, `AttentionResidual`, cross-pass bank build/mix, `MessageController`, static & dynamic `K=4` `ShortConvolution`, L2-clipped Q/K/R + full-layer log-scaling, banded relative-bias + zero-V sink GQA SDPA, sigmoid top-K routing with deterministic lower-index tie-break, `SoftcappedSwiGLU`, per-expert NVFP4 `weight_scale_2`, and final logit softcap `tanh(z/30)*30`), plus 6 Proptest algebraic invariants in [`crates/merlin-ops/tests/invariants.rs`](../crates/merlin-ops/tests/invariants.rs) and full `Inkling2CpuModel` in [`crates/merlin-model/src/inkling2_cpu.rs`](../crates/merlin-model/src/inkling2_cpu.rs).
- Verified `CpuRefBackend` against 3 synthetic `mlx-vlm` oracles ([`scripts/dump_inkling2_oracle.py`](../scripts/dump_inkling2_oracle.py): `tiny_inkling2` dense BF16, `tiny_inkling2_quant` mixed affine-4/NVFP4+`ws2`/MXFP8, and `tiny_inkling2_blk2` with `n_layers_per_attn_res_block = 2` / 14 visits): `max KL < 1e-6 nats`, exact visit-by-visit hidden-state and greedy parity.

### 2. Native Metal `LoopCore` + `RoutedMoeBlock` Engine (Issue #2)
- **`crates/merlin-metal/shaders/inkling2.metal` & `crates/merlin-metal/src/inkling2.rs`:** Implemented 31 specialized Metal 3.2 kernels compiled with `-fno-fast-math` and audited at **`0 warnings, 0 allocas`** via `xcrun metal -O3 -std=metal3.2 -fno-fast-math -Wall -Wextra -S -emit-llvm`. Every kernel family is differentially verified on Apple Silicon against `CpuRefBackend` (`f64`) in `cargo test`.
- **Single-`MTLCommandBuffer` `c1` runtime (`crates/merlin-model/src/inkling2_metal.rs`, `dispatch.rs`):**
  - Direct `F_NOCACHE` single-slab loader (`HazardTrackingModeUntracked` on immutable `weight_slab` and `f32_slab`) with load-time Q/R/Gate/Sink/K/V stacking, `rel_proj` transpose, and per-expert `gate+up` row interleaving.
  - 48 independent visit caches (40 power-of-2 ring-buffered sliding KV caches + 8 linear full-attention KV caches with automatic 2-pass FlashDecoding Split-KV), wired into `merlin inspect/run/bench/kl/serve` with GPU-indirect multi-token chaining (`T = 0`, `T > 0` zero-logit-buffer `FlashSampling`, and 4-stage Philox `min_p`).
- **Key Bug Caught on Full Checkpoint:** Initial `merlin kl` on `Inkling-2-Mini-4bit` failed (`mean KL = 0.705`, `greedy = 52/128`) because `inkling2_metal.rs` built the cross-pass bank from all 12 core layer outputs instead of only completed core `AttentionResidual` blocks plus final partial (`[*blocks[prelude_blocks_len + 1..], x]`, 2 states on `Inkling-2-Mini`). The original tiny fixture had `n_layers_per_attn_res_block = 1`, masking the difference; fixing `bank_build` and adding the `tiny_inkling2_blk2` (`block_size = 2`) regression test closed the bug permanently.
- **3-Way KL Triangle on Full `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit` (`31`-tok teacher-forced prompt + `128`-tok greedy, `chain=8`):**
  - *Protocol ([`merlin-cli/src/main.rs`](../crates/merlin-cli/src/main.rs)):* Teacher-forced per-position `f64` `KL(P_oracle || Q_merlin)` over exact full-vocab `logsumexp` using the oracle's `top-128` logits + lumped residual tail mass `(p_tail, q_tail)`, reporting `mean`/`max` KL and `top1` argmax across all `31` prompt positions, followed by deterministic `T = 0` (argmax, no RNG/seed) `128`-token autoregressive decode compared sequentially token-by-token against the FP32-activation `mlx-vlm` oracle.
  - `mlx-vlm` BF16 vs. `mlx-vlm` FP32: `mean KL = 1.123e-2 nats`, `max KL = 1.285e-1 nats`, `top1 = 30/31`, `greedy = 78/128` (`first_mismatch = 78`).
  - Merlin (`kv=Bf16`) vs. `mlx-vlm` FP32: `mean KL = 2.124e-3 nats`, `max KL = 3.307e-2 nats`, `top1 = 31/31`, `greedy = 114/128` (`5.3×` lower KL than `mlx-vlm` BF16).
  - **Merlin (`kv=F32`, `chain=8`) vs. `mlx-vlm` FP32:** **`mean KL = 7.211e-9 nats`, `max KL = 2.008e-7 nats`, `top1 = 31/31`, `greedy = 128/128` (`first_mismatch = None`)**.
- **Optimization Progression on Full `Inkling-2-Mini-4bit` (`SharedSingleSlab`, `17.81 GiB` peak `<= 36 GiB` cap):**
  1. Initial Metal 3.2 engine (`751` dispatches/tok): `70.80 tok/s` wall (`14.10 ms/tok` GPU, `210.8 GB/s` phys).
  2. **Wave 1 (`631` dispatches/tok, `-120` serial barriers):** Fused `bank_mix_attn_res` (`-24`), fused decode `o_proj_sconv` (`-48`) and `moe_down_combine_sconv` (`-48`), 3-barrier zero-`tg_tmp` `float4` `attn_res`, 4-way split-K `ctl_down`, coalesced 8-lane `ctl_apply`, zero-barrier 1-simdgroup `moe_router_topk_fast128`, and 4-simdgroup expert-split `moe_down` → **`96.31–97.44 tok/s`** wall (`10.24 ms/tok` GPU).
  3. **Wave 2 (final):** 8-simdgroup 1-expert-per-simdgroup `moe_down_sconv` + parallel epilogue, full 32-lane `o_proj_sconv` (`288` TGs), single-pass register-cached `attn_res`/`bank_mix` (`<= 3` states) + parallel simdgroup-0 softmax, parallel `sdpa_gated` reduction with hardware `fast::exp2`, and `HazardTrackingModeUntracked` on immutable weight slabs → **`101.60–102.92 tok/s` wall (`101.87–103.24 tok/s` GPU, `302.7–306.8 GB/s` phys / `995.0–1,008.4 GB/s` BF16-equiv)** on `T = 0`, **`103.28 tok/s`** (`T = 0.6, min_p = 0` FlashSampling), and **`101.26–103.20 tok/s`** (`T = 0.6, min_p = 0.05` Philox `min_p`), `2.23–2.87 s` warm load, `133–134 ms` 32-tok prefill, `17.81 GiB` peak (`50.5%` under the `36 GiB` cap).
- **Falsified Kernel Dead Ends (Reverted):**
  - 16-lane half-simdgroup NVFP4 `moe_gate_up` (`411 → 306 GB/s`, LSU split-address replay) and 8-lane 4-expert-per-warp `moe_down` (`309 GB/s`, LSU replay).
  - 4-row-per-simdgroup NVFP4/Affine4 GEMVs (`-10..15 GB/s`, register/occupancy drop) and non-power-of-2 `96`-thread TGs (`0.292 → 0.317 ms` on router).
  - Single-TG `1024`-thread fused `moe_router_fused128` (`0.971 ms` / `29.2 GB/s` vs. `0.285 ms` / `99.4 GB/s` 2-dispatch `64`-TG `gemv` + `32`-thread `topk` — 1 TG executes on only 1 of 40 GPU cores).
  - 4-simdgroup (`128`t) `sdpa_gated` (`0.467 → 0.839 ms`, lost KV latency hiding).

### 3. Head-to-Head Comparison vs. Pipelined `mlx-vlm` & `sinter` Check (Issue #3)

#### Benchmark Conditions & Reproducibility
- **Hardware & OS:** MacBook Pro `Mac16,6` — Apple M4 Max (16-core CPU, 40-core GPU, 48 GB unified, 48 MB SLC, `546.1 GB/s` rated LPDDR5X), macOS `26.6.1` (`25G76`), `rustc 1.98.0`, Metal `32023.922`.
- **Quiet-Mac `merlin probe` (start of comparison run, after closing background WebGL & local STT apps):** Apple M4 Max (`37.44 GiB` rec. working set), **`copy_bw = 462.1 GB/s`**, **`gemv_bf16_lm_head = 514.0 GB/s`**. *(Earlier runs with a local WebGL app + STT model active saw `gemv_lm_head` drop to `391.9 GB/s` and `Qwen3.5-4B` drop by `7–10%`, confirming shared-GPU contention matters even at low CPU%.)*
- **Workload & Sampling:** Single-stream `batch = 1` (`c1`) decode, **no MTP and no speculative decoding**, matched synthetic prompt (`prompt = 32`, token IDs `[10..42)`), `gen = 128`, `merlin chain = 8`, warmup window discarded, `N = 3` isolated serialized subprocess runs per workload (reporting sustained back-to-back median alongside standalone / cool-start peaks so thermal state and run-to-run variance are explicit). Both greedy (`T = 0`) and stochastic (`T = 0.6, min_p = 0.05` using identical `logits / T` `min_p` filtering, plus `T = 0.6, min_p = 0` `FlashSampling`).
- **Text-Only Path & Baseline KV Dtype:** Both `Qwen/Qwen3.5-4B` and `Inkling-2-Mini-4bit` are multimodal VLM checkpoints, and **both engines benchmark the text-only language backbone** (`lm = getattr(model, "language_model", model)` in `scripts/bench_m3_comparison.py`; no vision tower executed in either engine). In timed benchmarks, `mlx-vlm` executes its standard native `BF16` activations and `BF16` KV cache (matching Merlin's `kv=Bf16` row; `mlx-vlm` FP32 is used solely for offline numerical oracles, while Merlin's `kv=F32` row is reported separately).
- **Checkpoints & Baseline Versions:**
  - [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) (`@851bf6e8...`, converted locally with MLX `0.32.4` for `q4_affine_g64` and `nvfp4_g16` via [`scripts/bench_m2_quant_4b.py`](../scripts/bench_m2_quant_4b.py)).
  - [`existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`](https://huggingface.co/existentialbirds/Inkling-2-Mini-mlx-vlm-4bit/tree/3d000db129f97afb3a169749a40a8ee3354c7eb2) (`@3d000db1...`).
  - Baseline: `mlx-vlm 0.8.1` ([`existential-birds/mlx-vlm@595f55d1`](https://github.com/existential-birds/mlx-vlm/commit/595f55d1), which already includes [`f871d0b7`](https://github.com/existential-birds/mlx-vlm/commit/f871d0b7) `perf/inkling2-serving` loop-controller batching + widened head-prep atop [`Neywa-Labs/mlx-vlm`](https://github.com/Neywa-Labs/mlx-vlm)) + `mlx 0.32.5`, using pipelined `mx.async_eval` matching `mlx_lm.generate_step`.
  - *Context on `mlx-vlm` `46.2 tok/s` for `Inkling-2-Mini-4bit`:* This is `c1` single-stream with **no speculative decoding / DSpark** on a 40-core M4 Max (`546 GB/s`); higher `80+ tok/s` public numbers for `Inkling-2-Mini` typically reflect Ultra-class chips (`800+ GB/s`), batched serving, or DSpark speculative decoding.
- **Reproduce:** `python3 scripts/bench_m3_comparison.py --prompt-len 32 --gen-tokens 128` (harness: [`scripts/bench_m3_comparison.py`](../scripts/bench_m3_comparison.py)); KL/greedy parity: `merlin kl <model> --oracle <oracle.json> --kv-f32 --verify-greedy --chain 8`.
- **Peer-engine scope check ([`srbryers/sinter`](https://github.com/srbryers/sinter) `v0.30.1`, commit `a3749f4`, audited via `src/config.rs`):** Supports `qwen4_moe`, `qwen3_5_moe`/`qwen3_next` (MoE only), standard MoE, and dense GQA (`qwen3`/`llama`/`mistral`/`qwen2`) in affine 4/8-bit or GGUF. Does **not** support dense Gated DeltaNet `qwen3_5_text` (`Qwen/Qwen3.5-4B`), `nvfp4`/`mxfp8`, or `inkling2_loop` (`Inkling-2-Mini`) → `N/A` across all 4 cells below. Note also that [`EricLBuehler/mistral.rs`](https://github.com/EricLBuehler/mistral.rs) already supports `Inkling-2-Mini` and `Qwen3.5` in Rust + Metal via original HF/UQFF/GGUF weights (rather than MLX `affine`/`mixed-4-8` safetensors); see [`RESEARCH.md`](../RESEARCH.md) for the broader Apple Silicon engine matrix (`BaseRT`, `lithos-metal`, `uzu`, `llama.cpp`).

| Workload (Quiet M4 Max, matched back-to-back, `c1`, no speculation) | Engine | `T=0` Wall (`tok/s`) | `T=0` GPU (`tok/s`) | `T=0.6 min_p=0.05` (`tok/s`) | Phys `GB/s` (`%` copy / `%` GEMV) | BF16-Equiv `GB/s` | Host Bubble `c8`/`c1` (`ms/tok`) | Load cold/warm (`s`) | Peak `phys_footprint` (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B` (`q4_affine_g64`) | **merlin** | **161.51** *(166.55 peak)* | **162.17** | **164.10** | `383.6` (`83.0%` / `74.6%`) | `1,363.8` | `0.025` / `0.208` | `0.52` / `0.35` | **2.57** |
| `Qwen3.5-4B` (`q4_affine_g64`) | `mlx-vlm` (`async_eval`) | `145.38` | — | `144.04` | `343.9` (`74.4%` / `66.9%`) | `1,222.6` | — | `0.25` / `0.10` | `2.77` |
| `Qwen3.5-4B` (`nvfp4_g16`) | **merlin** | **163.15** *(164.29 peak)* | **163.77** | **162.18** | `387.3` (`83.8%` / `75.4%`) | `1,377.2` | `0.023` / `0.181` | `0.47` / `0.29` | **2.57** |
| `Qwen3.5-4B` (`nvfp4_g16`) | `mlx-vlm` (`async_eval`) | `144.04` | — | `143.53` | `340.7` (`73.7%` / `66.3%`) | `1,211.4` | — | `0.23` / `0.10` | `2.77` |
| `Qwen3.5-4B` (`bf16`) | **merlin** | **55.46** *(55.62 peak)* | **55.55** | **55.19** | `467.1` (`101.1%` / `90.9%`) | `467.1` | `0.029` / `0.191` | `1.32` / `0.58` | **8.22** |
| `Qwen3.5-4B` (`bf16`) | `mlx-vlm` (`async_eval`) | `51.22` | — | `50.95` | `430.7` (`93.2%` / `83.8%`) | `430.7` | — | `0.69` / `0.27` | `8.89` |
| `Inkling-2-Mini-4bit` (`kv=Bf16`) | **merlin** | **98.08** *(99.76–102.9 cool)* | **98.32** *(100.0–103.2 cool)* | **96.29** *(99.3–103.2 cool)* | `292.2` (`63.2%` / `56.8%`) | `960.3` | `0.025` / `0.182` | `3.69` / `2.33` | `17.83` |
| `Inkling-2-Mini-4bit` (`kv=F32`, `merlin kl`) | **merlin** | **100.47–100.97** | **100.78** | — | `299.5` (`64.8%` / `58.3%`) | `984.4` | `0.031` / — | — | `18.05` |
| `Inkling-2-Mini-4bit` | `mlx-vlm` (`async_eval`) | `46.16` | — | `46.03` | `137.2` (`29.7%` / `26.7%`) | `450.9` | — | `0.60` / `0.61` | `16.74` |

*Notes:*
- Matched quiet-Mac sustained speedups (Merlin vs. pipelined `mlx-vlm` `mx.async_eval`): `Qwen3.5-4B` **`1.11×–1.14×`** (`q4_affine_g64`), **`1.13×`** (`nvfp4_g16`), **`1.08×`** (`bf16`, reaching **`467.1 GB/s`** = `90.9%` of the `514.0 GB/s` GEMV read ceiling) with `-0.20` to `-0.67 GiB` lower peak RAM; `Inkling-2-Mini-4bit` **`2.12×` (`T=0`) / `2.09×` (`T=0.6 min_p`)** in the 4-workload back-to-back suite (and **`2.17×` / `2.15×`** standalone: **`99.76–100.07 tok/s`** vs. `46.06 tok/s`, and up to **`102.9–103.3 tok/s`** cool-start).
- **Exact `kv=F32` vs. `kv=Bf16` parity separation:** `Inkling-2-Mini-4bit` at `kv=F32` achieves **`100.47–100.97 tok/s`** (`2.18×`), `18.05 GiB` peak, **`7.211e-9` nats mean KL**, and **`128/128` exact greedy parity** vs. FP32 MLX; `kv=Bf16` achieves **`98.08–102.9 tok/s`**, `17.81–17.83 GiB` peak, `2.124e-3` nats mean KL, and `114/128` greedy parity (still `5.3×` lower KL than `mlx-vlm` BF16's `1.123e-2` nats / `78/128`).
- `mlx-vlm`'s `0.60 s` load uses lazy `mmap` faulting (vs. Merlin's eager `2.3–3.7 s` `F_NOCACHE` slab packing + load-time expert interleaving).

### 4. Metal 4 & Megakernel Go / No-Go Decision (Reconciled with Literature)
Real-weights per-stage profiling (`cargo test --release -p merlin-model profile_inkling2_real_stages -- --ignored --nocapture` on the actual `16.628 GB` `SharedSingleSlab`, `pos = 80`, all **`631` dispatches** accounted for) decomposed the `9.876–10.106 ms/tok` (`99.0–101.3 tok/s`) decode step:
- **Large bandwidth-bound GEMVs (`193` dispatches, `2.839 GB`):** `moe_gate_up_nvfp4 ×44` (`2.512 ms`, `418.4 GB/s`), `moe_down_sconv_nvfp4 ×44` (`1.467 ms`, `358.2 GB/s`), `moe_gate_up_mxfp8 ×4` (`0.378 ms`, `463.0 GB/s`), `moe_down_sconv_mxfp8 ×4` (`0.206 ms`, `424.9 GB/s`), `qmv_multi3_affine4 ×48` (`1.287 ms`, `416.2 GB/s`), `o_proj_sconv_affine4 ×48` (`0.622 ms`, `307.3 GB/s`), `lm_head_quant_softcap ×2` (`0.526 ms`, **`493.2–497.3 GB/s`**) = **`6.998 ms`** (`405.7 GB/s` aggregate).
- **Small GEMVs (`192` dispatches, `141.7 MB`):** `ctl3_down/apply ×48` (`0.234 ms`, `351–376 GB/s`), `ctl1_down/apply ×48` (`0.166 ms`, `169–173 GB/s`), `moe_router (gemv+topk) ×96` (`0.394 ms`, `71.8 GB/s`) = **`0.794 ms`**.
- **Non-GEMV small dispatches (`245` dispatches):** `ctl3_rmsnorm3 ×24` (`0.092 ms`), `ctl1_rmsnorm1 ×24` (`0.079 ms`), `bank_mix_attn_res ×24` (`0.113 ms`), `attn_res ×72` (`0.384 ms`), `embed+norm+l0ln+2×bank ×5` (`0.019 ms`), `attn_prep_kv ×48` (`0.206 ms`), `sdpa_gated ×48` (`0.503 ms`) = **`1.396 ms`** (`1.264 ms` on slightly cooler run). *(193 + 192 + 245 + 1 lm_head reduce = `631` exact dispatches; `6.998 + 0.794 + 1.396 = 9.188 ms`.)*
- **Inter-stage serial barrier/drain gap (`REAL - SUM(isolated)`):** `10.106 - 9.188` = **`+0.918 ms/tok` (`9.1%`)** (`+0.993 ms` / `10.1%` on cooler `9.876 ms` run, `~1.5 µs/dispatch` across 631 serial dispatches).
- **Host submit bubble (`wall_ms - gpu_ms`):** **`0.023–0.029 ms/tok` (`0.2%–0.4%`)** across all 4 workloads via Metal 3.2 `chain = 8` (vs. `0.181–0.208 ms/tok` at `chain = 1`).
- **Decision (Split by Mechanism, Reconciled with Existing Apple Silicon & CUDA Research):**
  1. **Monolithic cross-layer persistent megakernel (all 24/48 layers in 1 dispatch with device-atomic grid barriers): NO-GO.**
     - Unlike CUDA H100/B200 megakernels (Hazy Research *"Look Ma, No Bubbles!"*, Spector et al., 2025; CMU Mirage Persistent Kernel *MPK*, Cheng et al., [`arXiv:2512.22219`](https://arxiv.org/abs/2512.22219)), where `3.35+ TB/s` HBM makes tiny layers last `5–10 µs` and cooperative grid sync is native, M4 Max has `514 GB/s` GEMV BW (`Qwen3.5-4B` BF16 already hits `90.9%` of GEMV BW; `q4`/`nvfp4` hit `75%` of GEMV BW / `83–84%` of copy BW).
     - Consistent with Federico Andrioli's M4 [*Lesto*](https://github.com/fedeandri/lesto) / [Verba Rapida](https://verbarapida.com) benchmark (`kb114`: `0.55–0.74 µs` device-atomic grid barriers, Metal 3.1/3.2 plain-store cross-TG visibility hazards, final verdict **SEAM-ONLY**) and [*BaseRT*](https://github.com/basecompute/baseRT) ([`arXiv:2607.00501`](https://arxiv.org/abs/2607.00501), M5 extension [`arXiv:2607.19438`](https://arxiv.org/abs/2607.19438)) / [*lithos-metal*](https://github.com/lithos-ai/lithos-metal) (whose M3/M4 decode gains come from native Metal + targeted fusions, while larger multipliers come from M5 Neural Accelerators on prefill and DSpark speculative decoding).
  2. **Targeted seam fusion + Metal 4 explicit intrapass barriers (`MTL4ComputeCommandEncoder` / `MTLDispatchTypeConcurrent`): GO (deferred to Milestone 4).**
     - On `Inkling-2-Mini-4bit`, the `245` tiny non-GEMV dispatches (`1.26–1.40 ms`) plus the `+0.92–0.99 ms` serial barrier gap total **`~2.26–2.31 ms` (`22.9%` of decode time)** — realistic upside to `~115–125 tok/s` via targeted seam fusions (e.g., `ctl_down + ctl_apply + rmsnorm`, overlapping independent Q/K/V or bank/attn_res dispatches with explicit Metal 4 barriers) without monolithic register-spill risk.
     - Bigger step-function speedups in M4 come from **multi-token speculative decoding** ([*TreeWY*](https://arxiv.org/abs/2608.20961) + `mtp.*` / DSpark verification; cf. [`trymirai/uzu`](https://github.com/trymirai/uzu)) and **Metal 4 `cooperative_tensor`** on M5 Neural Accelerators for prefill.


