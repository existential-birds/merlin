# AGENTS.md — Merlin

Merlin is a native Rust + Metal text-only LLM inference engine for Apple Silicon.

## Rules

- Read [`DESIGN.md`](DESIGN.md) and [`PLAN.md`](PLAN.md) before adding new
  crates, shader kernels, or model families.
- Keep it text-only: never add vision, audio, OCR, mesh, or image-generation
  execution paths. Multimodal checkpoints are handled solely by stripping
  non-text prefixes in `merlin-weights`.
- Every Metal kernel must have a CPU `f64` reference test in `cargo test` that
  executes on the real Apple Silicon GPU and checks tight numerical tolerances.
- Measure before optimizing: every performance claim must report Metal GPU
  timestamps (`GPUStartTime`/`GPUEndTime`), achieved GB/s against `merlin probe`
  copy bandwidth, and peak `phys_footprint`.
- Never bypass Git hooks or commit model weights, `.metallib` artifacts, or
  benchmark logs.

## Verification

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -- probe
```
