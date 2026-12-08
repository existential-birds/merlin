# RESEARCH — Prior Art & Apple Silicon Metal Inference Techniques

Wide landscape survey (December 2026) of native Apple Silicon / Metal LLM
inference engines, CUDA-to-Metal transferable techniques, and open frontiers
where **Merlin** can push further.

---

## 1. Existing Native Apple Silicon Engines (2026 Landscape)

| Engine | Language / Backend | Weight Format | Key Strengths | Gaps / Tradeoffs |
|---|---|---|---|---|
| **`sinter`** ([`srbryers/sinter`](https://github.com/srbryers/sinter), MIT) | Pure Rust (2024) + Metal 4 | MLX 4/8-bit, GGUF, HF safetensors | Persistent Metal 4 megakernels (`MTL4CommandQueue`, residency sets, argument tables, 128B-padded grid barriers), JIT `config.json` shader specialization, 64→68 SRAM bank padding, DFlash2 + MTP + prompt-lookup, CoW paged KV + `--kv-int8`, **3.1× decode & -35% RAM vs `mlx-lm`** on M3 Ultra | Multi-token persistent streaming is greedy-only (`T=0`); no `Inkling-2` looped-MoE, `nvfp4`/`mxfp8`, or dense `qwen3_5_text` support (`v0.30.1`); no native teacher-forced KL/logprobs eval API |
| **`BaseRT`** ([`basecompute/baseRT`](https://github.com/basecompute/baseRT), Apache-2.0, [`arXiv:2607.00501`](https://arxiv.org/abs/2607.00501), [`arXiv:2607.19438`](https://arxiv.org/abs/2607.19438)) | C++ + Native Metal 4 (plus CUDA/ROCm) | Custom `.base` format | Hand-written Metal kernels on M1–M4 (up to 1.35× over MLX) and Metal 4 `cooperative_tensor` kernels for M5 GPU Neural Accelerators (**up to 6.4× prefill over `llama.cpp`, 3.9× over MLX**, **1.33× decode over MLX** across 15 Qwen3/3.5/Llama/Gemma configs) | Custom `.base` conversion format; cross-vendor surface (Apple + NVIDIA + AMD) |
| **`lithos-metal`** ([`lithos-ai/lithos-metal`](https://github.com/lithos-ai/lithos-metal)) | Native Metal | HF/ModelOpt `NVFP4`, affine 4-bit | MPK-inspired Metal megakernels, GPU-resident generation control, DSpark speculative decoding | Does not load MLX `affine-6/8`/`mixed-4-8` + `Inkling-2-Mini` looped MoE |
| **`uzu`** ([`trymirai/uzu`](https://github.com/trymirai/uzu)) | Rust (`mtl-rs` / `objc2`) + Metal | Custom `-M` format (`lalamo`) | Rollback-free dual-quadratic tree speculative verification for Gated DeltaNet hybrids; custom hardware-friendly quantization; multi-language bindings | Requires custom `-M` checkpoint conversion |
| **`mistral.rs`** ([`EricLBuehler/mistral.rs`](https://github.com/EricLBuehler/mistral.rs)) | Rust + Metal / CUDA | HF safetensors (`NVFP4`/`MXFP8`), UQFF, GGUF, ISQ | Broad model coverage including `Qwen3.5` and `Inkling-2-Mini` (`inkling2_loop`), PagedAttention, continuous batching, OpenAI/Anthropic server | General cross-backend architecture; uses original HF/UQFF/GGUF rather than MLX `affine-4/6/8`/`mixed-4-8` safetensors |
| **`Lesto` / Verba Rapida** ([`fedeandri/lesto`](https://github.com/fedeandri/lesto), [verbarapida.com](https://verbarapida.com)) | Zig + Swift + Metal / MLX | MLX / native | Automated Apple Silicon optimization loop; `kb114` measured M4 device-atomic grid barriers (`0.55–0.74 µs`), cross-TG plain-store visibility hazards, and concluded **`SEAM-ONLY`** on M4 | Focused on automated kernel search & serving rather than `Inkling-2` / `merlin kl` parity tooling |
| **`mlx-vlm` / `mlx-lm`** ([`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm), [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm), [`Neywa-Labs/mlx-vlm`](https://github.com/Neywa-Labs/mlx-vlm)) | Python + C++/Metal MLX | HF / MLX safetensors | Fast model-port velocity (291 models in `mlx-vlm`), great Metal GEMM/SDPA kernels | Python per-op graph dispatch ceiling (`~13.7 ms` CPU floor vs `~9.9 ms` GPU on `Inkling-2-Mini`); 459K LOC sprawl in `mlx-vlm` |
| **`llama.cpp`** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)) | C++ + Metal | GGUF | Rock-solid portability, broad quants, `Qwen3.5` GDN (`GGML_OP_GATED_DELTA_NET`) and `Inkling-2-Mini` via GGUF | Mandatory GGUF conversion; slower prefill & decode than Metal-native engines (`BaseRT` / `sinter`) |

**Key validation:** `sinter` and `BaseRT` prove the core thesis empirically —
dropping Python dispatch and moving to native Metal 4 yields **1.3×–3.1× decode
speedups**, **up to 3.9× prefill speedups**, and **~35% lower GPU memory** on
Apple Silicon.

---

## 2. Proven Hardware & Systems Tricks to Borrow

### A. Persistent Metal 4 Megakernels & Multi-Token Dispatch (`sinter`, Hazy Research, CMU Mirage MPK [`arXiv:2512.22219`](https://arxiv.org/abs/2512.22219))
- Traditional engines launch 300–10,000 discrete Metal encoders per token,
  causing CPU submission bubbles and intermediate DRAM round-trips.
- On Apple Silicon (Apple9/M4+), **128-byte cache-line-padded sense-reversing
  atomic grid barriers** allow a bounded set of resident threadgroups (strictly
  `<=` hardware occupancy so they never deadlock) to execute an entire
  32–64-layer decode step inside **one GPU dispatch**.
- Pairing with Metal 4's **`MTL4CommandQueue` + `MTL4CommandAllocator` +
  `MTL4ArgumentTable` + `MTLResidencySet`** removes per-layer descriptor
  rebinding and prevents macOS from paging clean file-backed weight buffers to
  SSD.

### B. Load-Time Shader Constant Specialization (`sinter`)
- Inject exact `hidden_size`, `intermediate_size`, `head_dim`, `num_kv_heads`,
  `group_size`, and `layer_types` bitmasks as Metal function constants
  (`[[function_constant(N)]]`) or load-time `#define` constants.
- Eliminates dynamic stride math, lets the Metal compiler unroll inner loops
  and keep accumulators in registers instead of spilling to stack memory.

### C. Apple Silicon Memory Hierarchy & Bank-Conflict Hygiene (`sinter`, `EXAM` `arXiv:2504.13385`, `SLAC` `arXiv:2608.09075`)
- **Threadgroup SRAM bank padding (`64 → 68`):** Apple Silicon threadgroup
  memory uses 32 four-byte banks. Padding 64-element activation groups to 68
  eliminates 32-way bank conflicts during GEMV reductions.
- **Tiered placement (Zero-copy `mmap` vs. `StorageModePrivate`):**
  - Keep `embed_tokens` (e.g., `2.03 GB` on Qwen3.5-9B, only 1 row gathered per
    decode step) zero-copy `mmap`ped (`StorageModeShared`, `newBufferWithBytesNoCopy`)
    so it consumes ~0 active GPU copy RAM.
  - Pack decode-scanned weights (`mlp`, `linear_attn`, `self_attn`, `lm_head`)
    into contiguous `StorageModePrivate` buffers pinned via `MTLResidencySet`.
- **Exploiting the 48 MB System-Level Cache (SLC) on M4 Max:** All 24 Gated
  DeltaNet recurrent states of `Qwen3.5-9B` (`24 × 32 × 128 × 128 × 2 B`) total
  only **25.2 MB in FP16** — smaller than M4 Max's SLC! Keeping states compact,
  head-major, and updated in-place inside a single fused kernel avoids DRAM
  round-trips for recurrent state traffic.

### D. Fused Gated DeltaNet (`GDN`) & Hybrid Rollback (`uzu`, FLA, `llama.cpp`)
- **Decode:** Fuse `conv1d` (kernel 4 rolling ring) + SiLU + decay/write gates
  + rank-1 delta rule `S = α S + β k (v - S^T k)^T` + output projection prep in
  one threadgroup kernel per `(layer, head)` so `[128 × 128]` state stays in
  registers/threadgroup SRAM across the update.
- **Prefill:** Chunked WY parallel formulation (`chunk_size = 64`) converts
  serial recurrence into compute-bound GEMMs (`simdgroup_matrix` on M4,
  `cooperative_tensor` on M5).
- **Speculative tree verify:** Borrow `uzu`'s rollback-free dual-quadratic
  verification so rejected draft branches never corrupt persistent GDN state.

### E. Compressed-Domain KV Attention & Quantized In-Register GEMV (`TurboQuant` ICLR 2026, `Open-TQ-Metal`, `LutMac` / `T-MAC`)
- Never dequantize weights or KV caches to an intermediate DRAM buffer. Unpack
  4-bit/8-bit nibbles via bitwise masks inside GEMV/SDPA registers while the
  memory controller streams the next 128B cache line.
- For long-context full-attention layers, **TurboQuant** (Fast Walsh-Hadamard
  rotation + 3–4 bit Lloyd-Max / PolarQuant centroids) fused directly inside
  FlashDecoding SDPA compresses KV by 4–5× with minimal quality loss.
- For ultra-low-bit (`1.58–3 bit`) experiments, **T-MAC / LutMac** bit-serial
  lookup tables in threadgroup memory replace dequant+FMA with table lookups.

### F. M4 vs. M5 Compute/Memory Split (*BaseRT* [`arXiv:2607.00501`](https://arxiv.org/abs/2607.00501), [`arXiv:2607.19438`](https://arxiv.org/abs/2607.19438))
- **Decode (`B = 1..4`):** Memory-bandwidth-bound on both M4 and M5 → custom
  simdgroup-cooperative quantized GEMV (`qmv`).
- **Prefill (`L >= 16`):** Compute-bound → `simdgroup_matrix` on Apple9 (M4),
  upgrading cleanly to Metal 4 `cooperative_tensor` (M5 Neural Accelerators)
  behind the same trait boundary.

---

## 3. Creative Frontier — Where Merlin Can Push Past Existing Engines

1. **GPU-Side Stochastic Sampling Inside Persistent Multi-Token Megakernels:**
   `sinter`'s multi-token decode loop only works for greedy (`T = 0`), because
   sampling forces a CPU round-trip per token. Putting a counter-based
   **Philox-4×32 PRNG** + fused `temperature` / `min_p` / `repetition_penalty`
   directly inside the GPU persistent loop unlocks **zero-round-trip streaming
   decode at `T > 0`** (e.g. `T = 0.9, min_p = 0.05` stochastic presets).
2. **Fused 248K `lm_head` + Online Logsumexp / Top-K / KL (Zero Logit Buffer):**
   On 248K-vocab models (`Qwen3.5`), materializing FP32 logits writes `~1 MB/token`
   to DRAM. Fusing `lm_head` directly with blockwise online `logsumexp`, Top-K
   (`K = 128`), and target-token log-prob reduction eliminates the logit buffer
   in both decode AND teacher-forced KL evaluation.
3. **Load-Time Algebraic Fusion Beyond LoRA:**
   At checkpoint load time (zero runtime cost): fuse `q/k/v` and `gate/up`
   projections into single contiguous matrices (cutting 5 GEMV launches/layer
   to 2), fold zero-centered RMSNorm `+1.0` shifts once, and fuse optional PEFT
   LoRAs directly into packed weights.
4. **First-Class Looped-MoE Megakernel (`Inkling-2-Mini`):**
   `sinter` doesn't implement `Inkling-2`'s 3-pass looped-layer core with
   per-pass controllers and bank mixing — the exact workload where Python/MLX
   hits a 9,951-op / `13.7 ms` dispatch wall (`46.5` vs `139 tok/s` roofline).
   Running `Inkling-2-Mini` inside a single Metal command buffer (with optional
   persistent megakernel if dispatch bubbles remain) directly targets that
   unmeasured looped-MoE regime.
5. **Evolutionary / Agent-Guided Metal Kernel Auto-Tuning:**
   Because every kernel in `merlin-metal` is a standalone `.metal` file with a
   CPU `f64` oracle and GPU timestamp telemetry, an automated search loop can
   sweep tile shapes, simdgroup layouts, unroll factors, and SRAM padding on
   M4 Max and lock in verified winners automatically.
6. **Hardware Indirect-Dispatch (`MTLIndirectCommandBuffer`) Two-Stage Speculation:**
   Pair zero-weight prompt-lookup suffix drafting (ideal for code edits and
   structured rewrites) with a tiny neural drafter (DFlash/MTP)
   and GPU-side early-stop via indirect command buffers when draft entropy
   spikes.
