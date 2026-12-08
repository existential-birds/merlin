# DESIGN — Merlin Architecture

Merlin is a **text-only, native Rust + Metal LLM inference engine** for Apple
Silicon (macOS 26+ / Metal 4, with clean Metal 3 compute support for baseline
bring-up).

## Design Principles

1. **Zero VLM execution stack.** No ViT, image/video preprocessors, audio/TTS,
   OCR, diffusion, or mesh pipelines. Multimodal checkpoints (`Qwen3.5`,
   `Inkling-2`) are supported by stripping `vision_tower.*` /
   `model.visual.*` at weight load time and running text-only 1D positions.
2. **Zero custom weight formats.** Load Hugging Face safetensors (BF16/FP16)
   and MLX quantized safetensors (`affine` 4/6/8-bit, `nvfp4`, `mxfp8`)
   directly. No GGUF or proprietary `.base` / `-M` conversion step.
3. **Static unified-memory arenas.** Allocate KV caches, Gated DeltaNet
   recurrent states, rolling conv1d windows, and activation scratch buffers up
   front from pre-allocated arenas. Never allocate or resize Metal buffers
   inside the decode loop.
4. **Composable architecture blocks, not copy-pasted model directories.** Five
   orthogonal primitives cover our entire target family set:
   - `AttentionBlock` (GQA + RoPE / partial RoPE + QK-norm + output gate + sinks)
   - `GatedDeltaNetBlock` (causal conv1d + gated delta-rule recurrence / chunked WY prefill)
   - `DenseMlpBlock` (SwiGLU / GeGLU)
   - `RoutedMoeBlock` (top-k stacked experts + optional shared expert)
   - `LoopCore` (shared-weight multi-pass core with pass controllers, for `Inkling-2`)
5. **Research-native runtime.** GPU timestamps (`GPUStartTime`/`GPUEndTime`),
   macOS `phys_footprint` (`proc_pid_rusage`), teacher-forced top-K logprobs /
   KL, and speculative acceptance counters are first-class primitives, not
   afterthoughts.

## Crate Architecture

```text
merlin/
├── crates/
│   ├── merlin-ops/       # KernelBackend trait, pure-Rust f64/f32 CpuRefBackend, MLX decoders, Proptest invariants
│   ├── merlin-metal/     # objc2-metal wrapper, build-time .metallib (split shaders/*.metal), arenas, Metal 3.2 kernels
│   ├── merlin-weights/   # VLM-stripping F_NOCACHE safetensors loader, canonical key map, quant config parser
│   ├── merlin-model/     # Composable blocks, hybrid KV+GDN & 48-visit looped caches, Qwen3.5 & Inkling-2-Mini
│   ├── merlin-server/    # Minimal axum OpenAI + /v1/logprobs HTTP server
│   └── merlin-cli/       # CLI: probe, inspect, run, serve, bench, kl
├── docs/QWEN35_SPEC.md   # Ground-truth Qwen3.5 (9B/4B) equations & watch-outs
├── docs/INKLING2_SPEC.md # Ground-truth Inkling-2-Mini looped-MoE tensor schema & equations
├── docs/JOURNAL.md       # Chronological engineering log, benchmarks, and dead ends
├── RESEARCH.md           # Prior-art survey & Apple Silicon Metal techniques
├── DESIGN.md             # This document
└── PLAN.md               # Staged vertical-slice milestones (M0 -> M4)
```

## Verification-First Execution Contract (Zero Performance Tax)

Merlin separates mathematical truth from GPU scheduling so every kernel optimization
is gated by a fast, deterministic numerical oracle:

1. **Narrow `KernelBackend` specification (`merlin-ops`):**
   `embed_gather`, `rmsnorm`, `linear` (`bf16`/quantized), `causal_conv1d_silu`,
   `gated_delta_step`/`chunk`, `rmsnorm_gated`, `partial_rope`, `gqa_sdpa`,
   `swiglu`, `philox_sample`, plus `Inkling-2` looped-MoE primitives.
2. **Pure-Rust `CpuRefBackend` (`f64`/`f32`, 0% GPU):** All model wiring,
   hybrid cache indexing, chunked-vs-autoregressive equivalence, tokenization,
   and HTTP streaming develop and pass Proptest invariants on CPU in milliseconds.
3. **Differential leaf refinement (`~0.1s` GPU tests):** Each Metal kernel
   lives in its own file (`shaders/{core,attention,deltanet,mlp_head,bf12,quant,sample,inkling2}.metal`
   linked into one `.metallib`) and proves numerical refinement against
   `CpuRefBackend` on randomized shapes/tails and unaligned offsets.
4. **Zero-overhead rule:** `KernelBackend` is a **static generic / verification
   oracle, never a dynamic dispatch wall**. Metal backends encode an entire
   decode step (and multi-token GPU-indirect chains) into a single
   `MTLCommandBuffer`, continuously gated against `CpuRefBackend` and `mlx-vlm`
   FP32 oracles via `merlin kl`.

## Memory Placement Strategy (Apple M4 Max, 48 GB Unified / 48 MB SLC)

| Tensor Class | Storage Mode | Rationale |
|---|---|---|
| `embed_tokens` (`2.03 GB` on Qwen3.5-9B) | Zero-copy `mmap` (`StorageModeShared` / `NoCopy`) | Only 1 row gathered per decode step; avoids copying 2 GB into GPU private RAM |
| Decode-scanned weights (`mlp`, `linear_attn`, `self_attn`, `lm_head`) | Contiguous `StorageModePrivate` + `MTLResidencySet` (M1+ packing; `StorageModeShared` for M0 bring-up) | Sequential 128B bursts, load-time QKV/GateUp fusion, zero SSD paging |
| GDN recurrent states (`~25 MB` FP16 across 24 layers) + conv1d windows + activations | Pre-allocated static `StorageModePrivate` arena | Fits inside M4 Max's 48 MB SLC; zero reallocation churn |
| Full-attention KV cache (`32 KiB/tok` BF16 on Qwen3.5-9B) | Paged `StorageModePrivate` arena (256-token blocks, optional Int8 / TurboQuant) | Exact O(1) prefix sharing and speculative rollback via block refcounts |
| Token ring buffer & atomic counters | Tiny `StorageModeShared` (`< 64 KB`) | CPU polls newly streamed tokens from GPU without waiting for command-buffer completion |

## Execution Evolution (Incremental Risk Reduction)

1. **M0 (Today):** Direct Metal 3 compute command buffer via `objc2-metal`,
   build-time compiled `.metallib` (`xcrun metal` + `xcrun metallib`), GPU-timed
   bandwidth probe + Qwen3.5 RMSNorm + BF16 GEMV verified against CPU `f64`.
2. **M1 (Vertical slice):** Single `MTLCommandBuffer` per decode token for full
   `Qwen3.5` (`Qwen/Qwen3.5-4B` / `Qwen3.5-9B` BF16), verified `< 1e-4` nats KL against
   `mlx-vlm`.
3. **M2 (Quantization + Server):** MLX affine 4/6/8-bit + NVFP4/MXFP8
   in-register dequant GEMV kernels, load-time `QKV`/`GateUp` fusion, fused
   `lm_head` + online `logsumexp`/Top-K, and minimal `axum` server.
4. **M3 (`Inkling-2-Mini` Looped MoE & External Comparison):** Port
   `Inkling-2-Mini` (`RoutedMoeBlock` + 3-pass `LoopCore`), add GPU-side Philox
   `min_p` and `FlashSampling` chained decode (`T > 0`), and benchmark against
   pipelined `mlx-vlm` (`~46.5 tok/s` baseline) before deciding on Metal 4
   megakernels.
5. **M4 (Speculative Decoding + Kernel Auto-Search):** Unified suffix lookup +
   DFlash/MTP with rollback-free GDN tree verification, plus automated kernel
   parameter search gated by `cargo test` correctness and `merlin probe` GB/s.
