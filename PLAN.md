# PLAN — Merlin Milestones & Verification Gates

Hardware target: MacBook Pro Mac16,6, Apple M4 Max (16-core CPU [12P+4E],
40-core GPU, 48 GB unified, 48 MB SLC, Metal 4 / macOS 26.6.1, **546.1 GB/s**
rated LPDDR5X peak, `~422–445 GB/s` 50/50 copy, `~504–517 GB/s` read-only BF16
GEMV, `~15.2 TFLOPS` FP32 FMA / `~8.1 TOPS` non-FMA ALU).

## M0 — Foundation & GPU Microbenchmarks (COMPLETE — 2026-12-08)

- [x] Workspace setup (`merlin-metal`, `merlin-weights`, `merlin-cli`) + `RESEARCH.md` + `DESIGN.md`
- [x] Build-time `.metal` → `.metallib` pipeline via `xcrun metal` / `xcrun metallib`
- [x] Safe `objc2-metal` wrapper with GPU hardware timestamps (`GPUStartTime`/`GPUEndTime`) and macOS `phys_footprint` probe
- [x] Real GPU kernels verified against CPU `f64` references in `cargo test`:
  - `copy_bandwidth_f4` (vectorized device copy)
  - `rmsnorm_f32` (supports both standard `* w` and Qwen3.5 zero-centered `* (1 + w)`)
  - `gemv_bf16` (simdgroup-cooperative BF16 matrix-vector multiply)
- [x] `merlin-weights`: VLM-stripping safetensors mmap inspector (`qwen3_5_text` and multimodal `qwen3_5` `text_config`), canonical key normalizer, exact stored vs. decode-read byte budget
- [x] `merlin probe` and `merlin inspect` CLI commands verified on M4 Max

**M0 Measured (`cargo run --release -- probe` on Apple M4 Max, 2026-12-08; constant-fill M0 probe before Entry 3 switched to SplitMix64):**
- Recommended VRAM: `37.44 GiB` (max single buffer `28.08 GiB`)
- `copy_bandwidth_f4` (`256 MiB × 2`): **`401.1 GB/s`** (`1.339 ms` GPU median)
- `gemv_bf16` MLP (`12288 × 4096`, `100.7 MB`): **`420.1 GB/s`** (`0.240 ms` GPU median)
- `gemv_bf16` `lm_head` (`248320 × 4096`, `2.035 GB`): **`443.2 GB/s`** (`4.592 ms` GPU median)

## M1 + M1.5 — Vertical Slice: `Qwen3.5` BF16 & `--bf12` (COMPLETE — 2026-12-08)

- [x] **Step 1:** Split `merlin-metal/build.rs` across `shaders/{core,attention,deltanet,mlp_head,bf12,quant,sample}.metal`; added `crates/merlin-ops` (`KernelBackend`, `CpuRefBackend`, 5 Proptest algebraic invariants); dumped `mlx-vlm` FP32/BF16 oracles (`scripts/dump_qwen35_oracle.py`).
- [x] **Step 2:** Implemented and differentially verified all `Qwen3.5` Metal kernels (`deltanet` 5-in-1 fused decode + SLC-resident FP16 state with `3.0 KiB` per-head FP32 log-gauge, `attention` partial RoPE + interleaved gate + 2-pass GQA FlashDecoding, `mlp_head` zero-spill `0-alloca` prefill MMA + 128-bit `uint4` GEMV + fused SwiGLU/RMSNorm + `FlashSampling`, `sample` Philox-4x32-10, and `bf12` split-plane `BF8+M4` + Higham Cauchy-Schwarz greedy `lm_head`).
- [x] **Step 3:** Shipped `crates/merlin-model` + `crates/merlin-cli` (`run`, `bench`, `kl`), `F_NOCACHE` parallel `DirectCheckpointReader`, single-slab unified-memory arena, and GPU-indirect multi-token chained decode (`chain=8`).
- [x] **M1/M1.5 Gate (Measured on `Qwen/Qwen3.5-4B`, M4 Max):**
  - `CpuRefBackend` & `Qwen35MetalModel` match `mlx-vlm` FP32 tiny oracle (`KL < 6e-6 nats`) and full `Qwen/Qwen3.5-4B` FP32 oracle (`mean KL = 1.098e-5` BF16 / `1.107e-5` `--bf12` nats, `top1 = 29/29`, **`256/256` exact greedy match**)
  - BF16 decode (`SharedSingleSlab`, `chain=8`): **`54.72 tok/s` wall** (`54.79` GPU, `460.7 GB/s` phys, `8.22 GiB` peak, `36.3 ms` 32-tok prefill, `0.57 s` warm / `1.40 s` cold load) — **`2.19×`** over `mlx-vlm` (`24.95 tok/s`; up to `55.89 tok/s` / `2.24×` in Entry 4 runs)
  - `--bf12` decode (`SharedSingleSlab`, `chain=8`): **`71.63 tok/s` wall** (`71.74` GPU, `429.8 GB/s` phys / `603.3 GB/s` BF16-equiv, `6.33 GiB` peak, `1.43 s` load) — **`2.87×`** over `mlx-vlm`

## M2 — MLX Quantized Kernels + Minimal Server (COMPLETE — 2026-12-08)

- [x] Direct `F_NOCACHE` raw load of MLX `affine` (`4/6/8-bit`, `g ∈ {32, 64, 128}`, including per-layer `mixed-4-8`), `mxfp8` (`g=32`), and `nvfp4` (`g=16`) safetensors (`merlin-weights` + `merlin-ops` bit-exact against MLX `0.32.4`)
- [x] In-register dequantized Metal 3.2 kernels (`quant.metal` / `quant.rs`, 50 kernels, `0 allocas` audited): `qmv`, fused row-interleaved `qmv_swiglu`, zero-logit-buffer greedy + `FlashSampling` `lm_head`, quantized `embed_gather`, and `0-alloca` prefill MMA (`qmm`, `qmm_split4`, `qmm_swiglu`) with load-time `in_proj`/`QKV`/`GateUp` fusion and mixed-precision `Separate` fallback
- [x] Minimal `axum` HTTP server (`crates/merlin-server`, `merlin serve`) implementing `/v1/chat/completions` (sync + SSE, top-level `enable_thinking`), `/v1/logprobs`, `/v1/models`, `/health`, and `--pid-file`, verified on `CpuRefBackend` (0% GPU) and Metal
- [x] **M2 Gate (Measured on real 32-layer MLX-quantized `Qwen/Qwen3.5-4B` across all 6 MLX quantization formats, M4 Max):**
  - Beats `mlx-vlm` on **all 6 formats** on both `tok/s` (`1.21×–1.32×`) and `phys_footprint` (`-0.27` to `-0.29 GiB`), with `mean KL = 8.6e-7 .. 3.6e-6 nats` and **`256/256` exact greedy parity** on every format:
    - `q4_affine_g64`: `161.42 tok/s` vs `122.25` (`1.32×`, `383.2 GB/s phys` / `1,362.6 GB/s BF16-equiv`, `2.57` vs `2.85 GiB`)
    - `nvfp4_g16`: `160.64 tok/s` vs `122.63` (`1.31×`, `381.4 GB/s phys` / `1,355.9 GB/s BF16-equiv`, `2.57` vs `2.86 GiB`)
    - `mixed_4_8`: `139.37 tok/s` vs `108.11` (`1.29×`, `402.3 GB/s phys` / `1,176.0 GB/s BF16-equiv`, `3.05` vs `3.33 GiB`)
    - `q6_affine_g64`: `120.84 tok/s` vs `95.36` (`1.27×`, `414.1 GB/s phys` / `1,019.4 GB/s BF16-equiv`, `3.56` vs `3.83 GiB`)
    - `q8_affine_g64`: `97.54 tok/s` vs `80.45` (`1.21×`, `436.8 GB/s phys` / `822.3 GB/s BF16-equiv`, `4.54` vs `4.81 GiB`)
    - `mxfp8_g32`: `96.92 tok/s` vs `80.09` (`1.21×`, `421.2 GB/s phys` / `816.9 GB/s BF16-equiv`, `4.42` vs `4.69 GiB`)

## M3 — `Inkling-2-Mini` Looped-MoE Engine & External Baseline Check (COMPLETE — 2026-12-08)

Focused strictly on `c1` single-stream execution on local Apple M4 Max (skipping `c4` batching and AWS EC2 Mac):

- [x] **Issue #1 (`docs/INKLING2_SPEC.md` + CPU `f64` reference):** Documented exact `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit` (`@3d000db129f97afb3a169749a40a8ee3354c7eb2`) tensor schema and 48-visit math contract; implemented `CpuRefBackend` (`f64`) primitives + 6 Proptest algebraic invariants + `Inkling2CpuModel`; verified against 3 `mlx-vlm` synthetic oracles (`tiny_inkling2`, `tiny_inkling2_quant`, `tiny_inkling2_blk2`, `max KL < 1e-6 nats`).
- [x] **Issue #2 (Native Metal `LoopCore` + `RoutedMoeBlock`):** Implemented 31 Metal 3.2 shaders in `crates/merlin-metal/shaders/inkling2.metal` (`0 warnings`, `0 allocas`, `-fno-fast-math`, real-GPU CPU `f64` differential tests) + single-`MTLCommandBuffer` `c1` engine (`inkling2_metal.rs`, GPU-indirect chaining for `T = 0`, `FlashSampling`, and Philox `min_p`), wired into `merlin inspect/run/bench/kl/serve` with HTTP integration tests.
- [x] **Issue #3 (External Comparison & Metal 4 Go/No-Go):** Committed reproducible harness [`scripts/bench_m3_comparison.py`](scripts/bench_m3_comparison.py) comparing `merlin` vs. pipelined `mlx-vlm` (`mx.async_eval`) and auditing `sinter v0.30.1` (`N/A` on dense `Qwen3.5-4B`, `nvfp4`/`mxfp8`, and `Inkling-2-Mini`). Recorded split Metal 4 decision in `docs/JOURNAL.md`: **NO-GO** on a monolithic cross-layer persistent megakernel (host submit bubble `< 0.4%`; `Qwen3.5-4B` BF16 hits `90.9%` of the `514 GB/s` GEMV ceiling; matches M4 *Lesto* `kb114` SEAM-ONLY verdict), and **GO (deferred to M4)** on targeted seam fusions + `MTL4ComputeCommandEncoder` explicit intrapass barriers for the `~2.26–2.31 ms` (`22.9%`) small-kernel + serial-barrier tax across `Inkling-2-Mini-4bit`'s 631 dispatches.
- [x] **M3 Gate (Measured on `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`, quiet M4 Max `SharedSingleSlab`, `chain=8`):**
  - **Numerical parity (`merlin kl --kv-f32 --verify-greedy --chain 8` vs. FP32 `mlx-vlm`):** **`mean KL = 7.211e-9 nats`** (`max = 2.008e-7`), `top1 = 31/31`, **`128/128` exact greedy match**, **`100.47–100.97 tok/s`** (`18.03–18.05 GiB` peak).
  - **Throughput (`kv=Bf16`, `c1`, `17.81–17.83 GiB` peak `<= 36 GiB` cap, `2.24–3.69 s` load):** **`98.08–100.07 tok/s` sustained** / **`101.6–102.9 tok/s` cool (`T = 0`)**, **`97.8–99.3 tok/s` sustained** / **`103.28 tok/s` cool (`T = 0.6` FlashSampling)**, **`96.3–99.3 tok/s` sustained** / **`101.3–103.2 tok/s` cool (`T = 0.6, min_p = 0.05`)** — matched **`2.12×–2.17×`** (`T = 0`) / **`2.09×–2.15×`** (`min_p`) over pipelined `mlx-vlm` (`46.16 / 46.03 tok/s`) and **`2.15×–2.22×`** over the `46.5 tok/s` reference baseline.

## M4 — Targeted Seam Fusion, Speculative Decoding (`TreeWY` + `mtp.*`), & M5 Prefill

- Targeted seam fusion + `MTL4ComputeCommandEncoder` explicit intrapass barriers / `MTLDispatchTypeConcurrent` for high-dispatch looped MoE (`Inkling-2-Mini-4bit`: `~2.26–2.31 ms` small-kernel + serial-barrier ceiling)
- Rollback-free monoidal GDN tree verification (`TreeWY`, `arXiv:2608.20961`) + KV rollback
  paired with the trained `241 MB` `mtp.*` head inside `Qwen/Qwen3.5-4B` (and optional `DFlash`
  or `DSpark` / prompt-lookup suffix drafting)
- Hardware indirect-dispatch early stop (`MTLIndirectCommandBuffer`)
- Automated tile/unroll/SRAM kernel search gated by `cargo test` CPU-`f64` equivalence
- Optional M5 `cooperative_tensor` prefill path (Metal 4 GPU Neural Accelerators)
