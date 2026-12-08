# AlphaXiv & Prior-Art Literature Notes for Merlin

Reference memo tracking 2024–2027 inference, quantization, and Apple Silicon papers relevant to Merlin, calibrated to Apple M4 Max (`16-core CPU`, `40-core GPU`, `48 MB SLC`, **`546.1 GB/s` rated LPDDR5X**, `~15.2 TFLOPS` FP32 FMA / `~8.1 TOPS` non-FMA ALU, Metal 4 / macOS 26+), `Qwen3.5`, and `Inkling-2-Mini`.

## M1 / M1.5 Techniques Implemented or Adapted in Merlin

1. **Zero-Logit-Buffer On-Chip Sampling (`FlashSampling`)**
   - *FlashSampling: Fast and Memory-Efficient Exact Sampling* — Ruiz et al. (Mar 2026), [`arXiv:2603.15854`](https://www.alphaxiv.org/abs/2603.15854)
   - **Merlin status (Shipped in M1.5):** Fuses pure-temperature Gumbel-Max (`BF16`, `T > 0`, `min_p = 0`, `top_p = 1`, no repetition penalty) directly into `lm_head`, eliminating `~1 MB/tok` DRAM logit traffic on 248K vocabularies; `min_p > 0` uses the 4-stage `sample.metal` Philox pipeline. Verified via 2000-seed chi-square test (`55.87 tok/s` stochastic vs. `55.89 tok/s` greedy on `Qwen/Qwen3.5-4B`).

2. **Fixed-Width 12-Bit Weight Compression & Split-Plane Layout**
   - *NyoomFloat12 (`NF12`)* — Liberman, Fang, Zhang, Dao & Fu (NeurIPS 2026, [`dphnAI/nf12`](https://github.com/dphnAI/nf12))
   - *Any-Precision LLM* — Park et al. (ICML 2024, [`arXiv:2402.10517`](https://arxiv.org/abs/2402.10517), [`SNU-ARC/any-precision-llm`](https://github.com/SNU-ARC/any-precision-llm)) — bit-plane weight splitting
   - **Merlin status (Shipped in M1.5 as `--bf12`):** Adapts row-windowed 12-bit (`BF8 + M4`, `exp_base = row_max - 14`) layout in `crates/merlin-metal/shaders/bf12.metal` and `crates/merlin-metal/src/bf12.rs`.
   - **Key difference / caveat:** Unlike `NF12`'s strictly lossless escape buffer, Merlin's `BF12` flushes sub-window weights (`exp < exp_base`) to `0.0` (exact on `99.9999965%` of `Qwen/Qwen3.5-4B` weights, `max_row_rel_l2 = 7.489e-5`, load-gated `< 1e-3`). On real `Qwen/Qwen3.5-4B`, `--bf12` delivers **`71.63 tok/s`** (`1.31×` over BF16 `54.72 tok/s`, `429.8 GB/s` phys / `603.3 GB/s` BF16-equiv, `6.33 GiB` peak vs. `8.22 GiB`, `1.107e-5` nats KL, `256/256` exact greedy). Superseded on main weights by 4-bit quantization in M2.

3. **Exact Coarse-to-Fine Quantized `lm_head` Pruning**
   - *LEMP* (Teflioudi, Gemulla & Mykytiuk, ACM SIGMOD 2015 / TODS 42(1)), *FEXIPRO* (Li et al., ACM SIGMOD 2017, [`doi:10.1145/3035918.3064009`](https://doi.org/10.1145/3035918.3064009)) — exact quantized MIPS pruning
   - *Exact Vocabulary Decoding from Far Memory with Groupwise Residual Certificates* (ICLR 2027 OpenReview)
   - **Merlin status (Shipped in M1.5 under `--bf12`):** Reuses the `BF8` plane for coarse screening and `M4` for exact refinement with standard mid-rise midpoint `m4 = 7.5` (`0x00078000u`) and RMSNorm-absorbed Higham dot-product error bounds (`-fno-fast-math`, overflow fallback). Prunes `Qwen/Qwen3.5-4B`'s 248,320 vocabulary to `9.4–11.8` mean live survivors (`max = 98–390`).
   - **Caveats:** End-to-end `--bf12` applies CS pruning to **greedy (`T = 0`) decode only** (Stage-2 `cutoff_delta` support for `min_p` is unit-tested in `merlin-metal`; end-to-end `T > 0` falls back to full BF12 logits). Does not accelerate full softmax/KL and is superseded on main weights by 4-bit M2 weights.

4. **GDN Recurrent-State Precision vs. `48 MB` SLC**
   - *DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization* — Zhang et al. (Aug 2026), [`arXiv:2608.27513`](https://www.alphaxiv.org/abs/2608.27513)
   - *LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization* — Pan et al. (Sep 2026), [`arXiv:2609.38166`](https://www.alphaxiv.org/abs/2609.38166)
   - *Lost in Rounding* — [`arXiv:2611.12127`](https://www.alphaxiv.org/abs/2611.12127) (stochastic rounding for low-precision linear-attention state)
   - **Merlin status (Shipped in M1.5):** Stores 24-layer GDN state in `FP16` (`25.2 MB < 48 MB` SLC, vs. `50.3 MB` `FP32`) with a `3.0 KiB` per-head FP32 log-gauge (`α_h ∈ [0.5, 1.0]`, exact `0.5×` power-of-2 shifts) preventing multiplicative decay-freeze on slow-decay heads at `< 0.01 ms` overhead (`0.211 ms` median / `0.204 ms` p10 across 24 layers). *Caveat:* scalar-decay recurrences only; does not remove additive rounding bias on tiny delta writes. For 27B (`75.5 MB` FP16 state) or multi-stream batches, combine with `DAMP` or `LeapQuant`.

5. **Apple Silicon UMA Micro-Fusions & Empirical Guardrails**
   - *Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon* — Yemets et al. (Oct 2026), [`arXiv:2610.31479`](https://www.alphaxiv.org/abs/2610.31479)
   - **Merlin status (Shipped in M1.5):** Stacked `in_proj_qkvzab` and `qkv_proj`, fused row-interleaved `gate+up+SwiGLU`, fused `residual_add + rmsnorm`, and 5-in-1 fused GDN decode.

---

## M2–M3 Literature Implemented or Evaluated

6. **M2 (Shipped) — 4-Bit / Small-Group Quantization Across GDN Layers**
   - *Why Gated DeltaNet Survives 4-Bit Quantization* — Kozyrev & Maiboroda (Sep 2026), [`arXiv:2609.04098`](https://www.alphaxiv.org/abs/2609.04098)
   - Confirmed empirically on `Qwen/Qwen3.5-4B` in M2 (`q4_affine_g64` and `nvfp4_g16` both achieve `mean KL <= 1.21e-6 nats` and `256/256` greedy parity without 8-bit fallback on GDN layers).

7. **M3 (Evaluated) — Persistent Megakernels & Looped MoE (`Inkling-2-Mini`)**
   - Hazy Research (*"Look Ma, No Bubbles!"*, 2025), CMU Mirage Persistent Kernel *MPK* ([`arXiv:2512.22219`](https://arxiv.org/abs/2512.22219)), *MonoMoE* ([`arXiv:2609.04244`](https://www.alphaxiv.org/abs/2609.04244)), *ForgeMegakernel* ([`arXiv:2609.12379`](https://www.alphaxiv.org/abs/2609.12379)), *Understanding GPU Megakernels: Why Residency Can Mislead* ([`arXiv:2611.00495`](https://www.alphaxiv.org/abs/2611.00495)), *BaseRT* ([`arXiv:2607.00501`](https://arxiv.org/abs/2607.00501), [`arXiv:2607.19438`](https://arxiv.org/abs/2607.19438)), and Federico Andrioli's Apple M4 [*Lesto*](https://github.com/fedeandri/lesto) / [Verba Rapida](https://verbarapida.com) `kb114` barrier measurements.
   - Real-weights 631-dispatch profiling on `Inkling-2-Mini-4bit` confirmed **NO-GO** on a monolithic cross-layer persistent megakernel on M4 Max (`Qwen3.5-4B` BF16 already hits `90.9%` of the `514 GB/s` GEMV ceiling) and **GO (M4)** on targeted seam fusions + Metal 4 explicit intrapass barriers (`~2.26–2.31 ms` / `22.9%` ceiling).

## M4 Roadmap Literature (Not Yet Implemented)

8. **M4 — Snapshot-Free GDN Tree Verification & Speculative Decoding**
   - *TreeWY* ([`arXiv:2608.20961`](https://www.alphaxiv.org/abs/2608.20961)), *Twig* ([`arXiv:2608.01651`](https://www.alphaxiv.org/abs/2608.01651)), *LumoTree* ([`arXiv:2609.23900`](https://www.alphaxiv.org/abs/2609.23900)), *SpecLA* ([`arXiv:2607.16673`](https://www.alphaxiv.org/abs/2607.16673)), *DFlash* ([`arXiv:2602.06036`](https://www.alphaxiv.org/abs/2602.06036)), *SAM-Decoding* (prompt suffix lookup, 2024).
   - Note: `Qwen/Qwen3.5-4B` already includes a trained `241 MB` `mtp.*` head that pairs naturally with `TreeWY` in M4.

9. **Long-Context KV Compression & Sparse Retrieval (Deferred Reference)**
   - *NOVA-KV* ([`arXiv:2608.04074`](https://www.alphaxiv.org/abs/2608.04074)) — mean-centering keys + softmax shift-invariance (note: requires OOD validation vs. prompt-fitted means).
   - *TurboQuant* ([`arXiv:2504.19874`](https://www.alphaxiv.org/abs/2504.19874)) — data-oblivious rotated scalar/QJL KV quantization.
   - *Quest* / *DoubleSparse* / *MagicPIG* / *InfLLM* — two-stage coarse-key / sparse-value long-context attention (note: `Qwen3.5`'s sigmoid output gate removes short-context attention sinks, so sparse KV only pays off at long `L`).

---

## Methods Ruled Out on Apple M4 Max

| Method / Paper | Citation | Why It Does Not Fit M4 Max |
| --- | --- | --- |
| **DFloat11** | [`arXiv:2504.11651`](https://www.alphaxiv.org/abs/2504.11651) | Variable-length Huffman decoding overhead regresses single-batch `c1` decode vs. fixed-width 12-bit layouts. |
| **Training-Free Jacobi Forcing** | [`arXiv:2512.14681`](https://www.alphaxiv.org/abs/2512.14681) | Wastes DRAM bandwidth on low-acceptance fixed-point iterations compared to trained `mtp.*` or `DFlash` drafters. |
| **INT4 Coarse Cauchy-Schwarz Bounds** | *(Analytical)* | INT4 quantization noise (`Δ ≈ 13.3` logits) overwhelms top-1/top-2 margins and fails to prune 248K vocabularies. |
