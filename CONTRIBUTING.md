# Contributing to Merlin

Contributions are welcome. Read [`DESIGN.md`](DESIGN.md), [`PLAN.md`](PLAN.md),
and [`AGENTS.md`](AGENTS.md) before adding new crates, Metal shader kernels, or
model families.

## Prerequisites

- Apple Silicon Mac running macOS with Xcode / Metal Toolchain (`xcrun metal`)
- Rust 1.92+ (`rustup` with `rustfmt` and `clippy`)

## Scope and engineering rules

- **Text-only execution:** Never add vision, audio, OCR, mesh, or
  image-generation execution paths. Multimodal checkpoints are supported by
  stripping non-text prefixes in `merlin-weights`.
- **Differential numerical verification:** Every Metal kernel must have a pure
  CPU `f64` reference test in `cargo test` that runs on real Apple Silicon GPU
  hardware and checks tight numerical tolerances.
- **Measure before optimizing:** Every performance claim must report Metal GPU
  timestamps (`GPUStartTime`/`GPUEndTime`), achieved GB/s against `merlin probe`
  bandwidth, and peak `phys_footprint`.
- **Keep the tree clean:** Never commit model weights, `.metallib`/`.air`
  artifacts, or benchmark logs.

## Verification

Run all verification checks locally on Apple Silicon before opening a pull
request:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -- probe
```

Note that GitHub-hosted macOS runners do not expose a Metal GPU device, so CI
runs formatting, shader compilation, clippy, and CPU-only crate tests while
physical Apple Silicon GPU differential tests are verified locally.

## License

By contributing to Merlin, you agree that your contributions will be licensed
under the [Apache-2.0 License](LICENSE).
