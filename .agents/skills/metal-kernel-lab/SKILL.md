---
name: metal-kernel-lab
description: Use when authoring, fusing, optimizing, debugging, or benchmarking Apple Silicon Metal compute shaders, GPU memory layouts, or Rust Metal host bindings in Merlin.
---

# Metal Kernel Lab

## Overview

Merlin's Apple Silicon (M-series / Metal) kernel craft and verification playbook: defeat hardware and compiler benchmark illusions, audit Metal AIR for stack spills, prove numerical fidelity against CPU `f64` references, and budget every byte against rated LPDDR5X bandwidth, SLC capacity, and ALU ceilings.

**Violating the letter of these rules is violating their spirit.**
**Core rule:** An unverified kernel, silent AIR stack spill, uncommitted `/tmp` benchmark, or cache/DCE-tainted measurement is worse than no optimization.

## When to Use

- Adding or editing shaders in `crates/merlin-metal/shaders/*.metal` or `crates/merlin-metal/build.rs`
- Writing Rust Metal host bindings, command-buffer batching, or indirect GPU pipelines
- Benchmarking bandwidth, `tok/s`, load time, or memory footprint on Apple Silicon
- Debugging numerical drift, `NaN`/`Inf` bugs, register spills, or throughput variance

**Do NOT use for:** pure CLI/tokenizer text logic with no shader, buffer, or GPU-runtime impact.

## 1. Honest Benchmarking & Reproducibility Protocol

1. **Repo Code Only (No Throwaway `/tmp` Benchmarks):** Every cited benchmark MUST live in committed repo code (`crates/merlin-metal/` `#[ignore]` bench, `merlin probe`, `merlin bench`, or `scripts/`). Delete temporary scratch scripts/binaries before finishing.
2. **Defeat Hardware Compression & Scan-Resistant SLC:**
   - Fill synthetic buffers with high-entropy `splitmix64` bits—NEVER constants or zeros (Apple Silicon's memory controller compresses low-entropy pages).
   - Size cold-DRAM benchmark rings to **$\ge 4\times$ SLC** (**$\ge 200\text{ MiB}$** on M4 Max's `48 MB` scan-resistant RRIP SLC). Never trust `< 128 MiB` looped microbenchmarks.
3. **Prevent DCE & Check Arithmetic Ceilings:**
   - Every benchmark kernel MUST execute its real inner math (e.g., dot-product FMA) and write a live output checksum verified on CPU.
   - Check the hard byte ceiling: a sub-16-bit weight kernel cannot exceed dense BF16 by more than `16 / bpw` unless the baseline is slow, cache is warm, or DCE stripped work.
4. **Honest Units & Mandatory Metric Triad:**
   - Anchor against rated DRAM bus (`546.1 GB/s` on M4 Max 40-core GPU) AND `cargo run --release -- probe` (`copy_bandwidth_f4`, `256 MiB × 2`).
   - Always label **physical DRAM GB/s** (`actual_bytes / t`) separately from **BF16-equivalent GB/s** in *every* CLI mode (`run`, `bench`, `kl`, `probe`).
   - Record GPU time (`GPUStartTime`/`GPUEndTime` after checking `MTLCommandBufferStatus::Completed`), wall time, and lifetime peak `phys_footprint` (`peak_phys_footprint_bytes()` via `RusageInfoV4`, never RSS).
5. **Uncontended Silicon:** Run GPU benchmarks sequentially; check `memory_pressure -Q` and `vm_stat` if variance exceeds ~3%.

## 2. Three-Tier Verification Ladder

| Tier | Mechanism | Scope | Gate |
|---|---|---|---|
| **1. Differential GPU Test** | `cargo test` on real Apple Silicon GPU vs. `merlin-ops::CpuRefBackend` (`f64` accum) | Every Metal kernel | Tight tol + misaligned tails (`cols % 4 != 0`) + `NaN`/`Inf` + overflow edges |
| **2. Proptest Invariants** | `crates/merlin-ops/tests/invariants.rs` (0% GPU) | Chunked $\equiv$ streaming, cache snapshot/rollback, Philox-4x32-10 | Passes deterministically before GPU fusion |
| **3. 3-Way KL Triangle** | `(Merlin, Baseline-BF16, Baseline-FP32)` teacher-forced KL + greedy rollout | Model parity & precision bets | Against FP32: mean `KL < 1e-4` nats + exact greedy token parity on real weights |

## 3. Metal Compiler & M4 Max Silicon Guardrails

- **Mandatory `0 Allocas` AIR Spill Audit (`xcrun metal -S -emit-llvm`):** Inspect LLVM IR (`rg "alloca"`) for every GEMM / MMA / register-heavy kernel. Indexing `simdgroup_matrix` arrays (e.g., `simdgroup_float8x8 acc[2][4]` by loop variable `ni`) forces `metalfe` to emit `%alloca` ghost stack spills even with `#pragma unroll` (`114.2 GB` spill traffic in prefill). Unroll into explicit scalar registers (`c00..c13`) and confirm `0 allocas`.
- **`-fno-fast-math` for `NaN`/`Inf` & Certificate Shaders:** `build.rs` uses `-O3 -std=metal3.2`. Register any reduction, sampling, or exact-bound shader (`sample`, `mlp_head`, `bf12`) under `-fno-fast-math` AND explicitly check `isnan` / `isfinite`.
- **Non-FMA ALU Ceiling (`~8.09 TOPS` vs. `~15.2 TFLOPS` FMA on M4 Max):** Integer bit-unpacking, lookup tables, and rANS/lattice decoders hit half the FMA issue rate. Count non-FMA ops per weight before implementing complex codecs.
- **Aligned Vector Loads:** Guard `bfloat4`/`float4`/`uint4` pointer casts on explicit `aligned_vec4` + divisibility checks with a scalar fallback.
- **Serial Encoding Beats `Concurrent` + Barriers:** Encode a full decode step in one serial `CommandBatch` with GPU-indirect token chaining (`MTLDispatchTypeConcurrent` + barriers regressed `+29.4%` on M4 Max).
- **Avoid `BC6H` / `ASTC` Texture-Unit (TMU) Weight Decoding:** M4 Max TMU caps at `275–321 GTexels/s` (`2.7–3.1×` slower than `uint4` compute unpack). Keep dequantization on compute ALUs.

## 4. UMA Memory, Direct-IO Slabs, Contention & SLC Budgets

- **Direct-IO Single Slab (`F_NOCACHE` + `pread`):** Stream shards via `DirectCheckpointReader` (`fcntl(fd, F_NOCACHE, 1)` + parallel `pread`) directly into one contiguous slab—avoiding `mmap` Unified Buffer Cache doubling and macOS compressor storms. Enforce `is_writable`, page alignment, and safe drop order (`MTLBuffer` drops before backing `mmap`).
- **`SharedSingleSlab` vs. `PrivateSingleSlab` (Judge End-to-End):** Raw sustained read microbenchmarks can favor `PrivateSingleSlab` (`+4.6%`), whereas live `Qwen/Qwen3.5-4B` end-to-end decode differed by only `+0.3%` (`71.85` vs. `71.63 tok/s`) while `Private` took `7.3×` longer to load (`10.44 s` vs. `1.43 s`). Always judge storage defaults on end-to-end load + decode + `phys_footprint`, and distinguish warm OS cache (`~0.5 s`) from cold NVMe (`~1.4 s`).
- **Avoid `CPUCacheModeWriteCombined`:** Measured `-33%` slower on cold fill with a `53×` CPU readback penalty.
- **Cross-Engine UMA Contention:** Concurrent CPU/AMX DRAM reads steal `15%–19%` GPU BW (NVMe DMA `-7%`). Keep any concurrent CPU helper L2-resident (`<= 4 MiB` on 1 P-core).
- **SLC Residency Budget:** Size hot recurrent/KV state against SLC (`48 MB` on M4 Max; e.g., `25.2 MB` FP16 + `3.0 KiB` FP32 per-head log-gauge vs. `50.3 MB` FP32 GDN state), gating precision drops on real-model KL and documenting caveats.

## Verification Checklist

```bash
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace && cargo run --release -- probe
```

- [ ] Real-GPU `f64` differential test (misaligned tails, `NaN`/`Inf`, overflows)
- [ ] `xcrun metal -S -emit-llvm` confirms `0 allocas` on new/edited MMA or register-heavy kernels
- [ ] Repo-committed benchmark with `splitmix64` fill, `>= 4×` SLC ring, live checksum, `phys` + `equiv` GB/s, and `peak_phys_footprint_bytes()`
- [ ] Temporary `/tmp` scratch probes deleted; `NaN`/certificate stems listed under `-fno-fast-math` in `build.rs`
- [ ] End-to-end 3-way KL triangle passed on real weights before logging in `docs/JOURNAL.md`

## Common Mistakes & Red Flags

| Symptom / Trap | Root Cause & Fix |
|---|---|
| "Sub-16-bit speedup beats `16 / bpw` or `>546 GB/s` phys" | Compression, `< 4×` SLC warming, DCE, or weak baseline—audit IR, ring size, and checksum. |
| "MMA prefill is `3–5×` slower than expected" | Indexed `simdgroup_matrix` array emitted `%alloca` spills—audit AIR and unroll to scalar regs. |
| "Microbenchmark won `+5%`, end-to-end barely moved" | Load/dispatch/barriers dominate; default to whichever wins end-to-end load + decode + RAM. |
| "GPU throughput drops `15–20%` with CPU helper active" | CPU/AMX DRAM contention steals GPU BW—keep helper `<= 4 MiB` L2 on 1 P-core. |
| "Benchmark only lives in `/tmp/bench.mm`" | Unreproducible scratch code cannot be cited—promote to `crates/` or delete. |
