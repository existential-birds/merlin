#!/usr/bin/env python3
"""Issue #3 reproducible M4 Max head-to-head comparison harness.

Benchmarks `merlin` (single-MTLCommandBuffer + GPU-indirect chaining) vs. `mlx-vlm`
(`mlx`, pipelined `mx.async_eval` matching `mlx-lm`/`mlx-vlm` `generate_step`) across:
  - Qwen/Qwen3.5-4B: `q4_affine_g64`, `nvfp4_g16`, `bf16`
  - existentialbirds/Inkling-2-Mini-mlx-vlm-4bit (mixed affine-4bit + NVFP4 + MXFP8)

Each measurement runs in an isolated, serialized subprocess (never overlapping GPU jobs)
with matched prompt length (`32` tokens), warmup discarded, `128`-token decode windows,
both `T = 0` and `T = 0.6, min_p = 0.05`, fresh `merlin probe --json`, cold/warm load time,
achieved physical GB/s + BF16-equiv GB/s, wall-vs-GPU host submit bubble, and peak
`phys_footprint` (`RUSAGE_INFO_V4.ri_lifetime_max_phys_footprint`).

Notes on `sinter` (`srbryers/sinter` v0.30.1, audited via `src/config.rs`):
  `sinter` supports `qwen4_moe`, `qwen3_5_moe`/`qwen3_next` (MoE only), standard MoE, and
  dense GQA (`qwen3`/`llama`/`mistral`/`qwen2`), using affine 4-bit/8-bit or GGUF. It does
  not support dense Gated DeltaNet `qwen3_5_text` (`Qwen/Qwen3.5-4B`), `nvfp4`/`mxfp8`, or
  `inkling2_loop` (`Inkling-2-Mini`), so `sinter` cells are recorded as `N/A` here.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class RusageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def peak_phys_footprint_gib() -> float:
    lib = ctypes.CDLL("libSystem.B.dylib")
    info = RusageInfoV4()
    rc = lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info))
    if rc != 0:
        return 0.0
    return info.ri_lifetime_max_phys_footprint / (1024.0**3)


def check_memory_free_pct() -> int:
    out = subprocess.check_output(["memory_pressure", "-Q"], text=True)
    for line in out.splitlines():
        if "free percentage:" in line:
            return int(line.split(":")[-1].strip().rstrip("%"))
    return -1


def find_hf_snapshot(repo_slug: str) -> Path:
    folder = f"models--{repo_slug.replace('/', '--')}"
    snaps = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{folder}/snapshots/*")))
    if not snaps:
        raise SystemExit(f"Cached Hugging Face snapshot not found for {repo_slug}")
    return Path(snaps[-1])


def run_merlin_probe(merlin_bin: Path) -> dict:
    raw = subprocess.check_output([str(merlin_bin), "probe", "--json"], text=True)
    return json.loads(raw)


def run_merlin_bench(
    merlin_bin: Path,
    model_path: Path,
    prompt_len: int,
    gen_tokens: int,
    chain: int,
    temperature: float,
    min_p: float,
) -> dict:
    cmd = [
        str(merlin_bin),
        "bench",
        str(model_path),
        "--prompt-len",
        str(prompt_len),
        "--gen-tokens",
        str(gen_tokens),
        "--chain",
        str(chain),
        "--temperature",
        str(temperature),
        "--min-p",
        str(min_p),
        "--json",
    ]
    raw = subprocess.check_output(cmd, text=True)
    return json.loads(raw)


def _worker_mlx(
    model_path: Path,
    prompt_len: int,
    gen_tokens: int,
    temperature: float,
    min_p: float,
    reps: int,
) -> dict:
    _mlx_vlm_env = os.environ.get("MLX_VLM_DIR")
    if _mlx_vlm_env and Path(_mlx_vlm_env).is_dir() and _mlx_vlm_env not in sys.path:
        sys.path.insert(0, _mlx_vlm_env)

    import mlx.core as mx
    from mlx_vlm.utils import load_model

    t_load0 = time.perf_counter()
    model = load_model(model_path, lazy=False)
    lm = getattr(model, "language_model", model)
    mx.eval(lm.parameters())
    mx.synchronize()
    load_s = time.perf_counter() - t_load0

    # Synthetic matched prompt (same token range as `merlin bench --prompt-len 32`).
    prompt_ids = [10 + i for i in range(prompt_len)]

    def sample_mlx(logits_1d: mx.array) -> mx.array:
        if temperature <= 0.0:
            return mx.argmax(logits_1d, axis=-1)
        scaled = logits_1d / temperature
        if min_p > 0.0:
            logprobs = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            max_lp = mx.max(logprobs, axis=-1, keepdims=True)
            thresh = max_lp + math.log(min_p)
            filtered = mx.where(logprobs >= thresh, scaled, mx.array(-1e9, dtype=scaled.dtype))
            return mx.random.categorical(filtered)
        return mx.random.categorical(scaled)

    def run_window(n_tok: int) -> tuple[float, float, float]:
        cache = lm.make_cache()
        mx.synchronize()
        t_p0 = time.perf_counter()
        out = lm(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        y = sample_mlx(out.logits[0, -1])
        mx.async_eval(y)
        first_tok = int(y.item())
        prefill_ms = (time.perf_counter() - t_p0) * 1e3

        # Pipelined mx.async_eval decode loop (matches mlx_lm / mlx_vlm generate_step).
        t_d0 = time.perf_counter()
        cur = mx.array([[first_tok]], dtype=mx.int32)
        nxt = sample_mlx(lm(cur, cache=cache).logits[0, 0])
        mx.async_eval(nxt)
        out_ids = []
        for _ in range(n_tok - 1):
            prev = nxt
            nxt = sample_mlx(lm(prev[None, None], cache=cache).logits[0, 0])
            mx.async_eval(nxt)
            out_ids.append(int(prev.item()))
        out_ids.append(int(nxt.item()))
        mx.synchronize()
        decode_s = time.perf_counter() - t_d0
        del cache
        return prefill_ms, n_tok / decode_s, (decode_s * 1e3) / n_tok

    # Discard warmup window (Metal shader compilation + GPU clock ramp).
    run_window(16)

    prefill_samples = []
    tok_s_samples = []
    ms_samples = []
    for _ in range(reps):
        pm, ts, ms = run_window(gen_tokens)
        prefill_samples.append(pm)
        tok_s_samples.append(ts)
        ms_samples.append(ms)

    return {
        "engine": "mlx-vlm (async_eval)",
        "load_s": load_s,
        "prefill_ms": statistics.median(prefill_samples),
        "decode_tok_s_wall": statistics.median(tok_s_samples),
        "decode_wall_ms_per_tok": statistics.median(ms_samples),
        "peak_phys_footprint_gib": peak_phys_footprint_gib(),
        "reps_tok_s": tok_s_samples,
    }


def run_mlx_subprocess(
    python_bin: str,
    model_path: Path,
    prompt_len: int,
    gen_tokens: int,
    temperature: float,
    min_p: float,
    reps: int,
) -> dict:
    env = os.environ.copy()
    env.setdefault("MLX_VLM_DIR", str((REPO_ROOT.parent / "mlx-vlm").resolve()))
    cmd = [
        python_bin,
        str(Path(__file__).resolve()),
        "--_worker-mlx",
        str(model_path),
        "--prompt-len",
        str(prompt_len),
        "--gen-tokens",
        str(gen_tokens),
        "--temperature",
        str(temperature),
        "--min-p",
        str(min_p),
        "--reps",
        str(reps),
    ]
    raw = subprocess.check_output(cmd, text=True, env=env)
    return json.loads(raw.strip().splitlines()[-1])


def bench_workload(
    label: str,
    model_path: Path,
    merlin_bin: Path,
    python_bin: str,
    prompt_len: int,
    gen_tokens: int,
    probe_copy_bw: float,
    probe_gemv_bw: float,
    include_flash_sampling: bool = False,
) -> dict:
    free_pct = check_memory_free_pct()
    print(f"\n=== [{label}] {model_path} (system free mem: {free_pct}%) ===", flush=True)
    if free_pct >= 0 and free_pct < 25:
        raise RuntimeError(f"Refusing to run {label}: low system free memory ({free_pct}%)")

    # 1. Merlin T=0 chain=8: 3 isolated runs -> cold load (run 1), warm load (median runs 2..3), median tok/s
    m_t0_runs = []
    for r in range(3):
        res = run_merlin_bench(merlin_bin, model_path, prompt_len, gen_tokens, 8, 0.0, 0.0)
        m_t0_runs.append(res)
        print(
            f"  merlin T=0 chain=8 run {r+1}/3: load={res['load_s']:.2f}s  "
            f"wall={res['decode_tok_s_wall']:.2f} tok/s ({res['decode_wall_ms_per_tok']:.2f} ms)  "
            f"gpu={res['decode_tok_s_gpu']:.2f} tok/s ({res['decode_gpu_ms_per_tok']:.2f} ms)  "
            f"phys={res['physical_gb_s_gpu']:.1f} GB/s  peak={res['peak_phys_footprint_gib']:.2f} GiB",
            flush=True,
        )

    med_idx = sorted(range(len(m_t0_runs)), key=lambda i: m_t0_runs[i]["decode_tok_s_wall"])[1]
    m_t0_med = dict(m_t0_runs[med_idx])
    m_t0_med["cold_load_s"] = m_t0_runs[0]["load_s"]
    m_t0_med["warm_load_s"] = statistics.median([r["load_s"] for r in m_t0_runs[1:]])

    # 2. Merlin T=0 chain=1 (quantifies single-step host submit bubble vs chain=8!)
    m_c1 = run_merlin_bench(merlin_bin, model_path, prompt_len, gen_tokens, 1, 0.0, 0.0)
    print(
        f"  merlin T=0 chain=1:          wall={m_c1['decode_tok_s_wall']:.2f} tok/s "
        f"({m_c1['decode_wall_ms_per_tok']:.2f} ms)  gpu={m_c1['decode_tok_s_gpu']:.2f} tok/s "
        f"({m_c1['decode_gpu_ms_per_tok']:.2f} ms)  bubble={m_c1['decode_wall_ms_per_tok'] - m_c1['decode_gpu_ms_per_tok']:.3f} ms/tok",
        flush=True,
    )

    # 3. Merlin T=0.6 min_p=0.05 chain=8 (stochastic Philox min_p)
    m_minp = run_merlin_bench(merlin_bin, model_path, prompt_len, gen_tokens, 8, 0.6, 0.05)
    print(
        f"  merlin T=0.6 min_p=0.05 c8:  wall={m_minp['decode_tok_s_wall']:.2f} tok/s  "
        f"gpu={m_minp['decode_tok_s_gpu']:.2f} tok/s  phys={m_minp['physical_gb_s_gpu']:.1f} GB/s  "
        f"peak={m_minp['peak_phys_footprint_gib']:.2f} GiB",
        flush=True,
    )

    m_flash = None
    if include_flash_sampling:
        m_flash = run_merlin_bench(merlin_bin, model_path, prompt_len, gen_tokens, 8, 0.6, 0.0)
        print(
            f"  merlin T=0.6 FlashSamp c8:   wall={m_flash['decode_tok_s_wall']:.2f} tok/s  "
            f"gpu={m_flash['decode_tok_s_gpu']:.2f} tok/s  phys={m_flash['physical_gb_s_gpu']:.1f} GB/s",
            flush=True,
        )

    # 4. MLX T=0 (2 isolated subprocesses -> cold + warm load; 3 decode windows per subprocess)
    mlx_t0_cold = run_mlx_subprocess(python_bin, model_path, prompt_len, gen_tokens, 0.0, 0.0, reps=3)
    mlx_t0_warm = run_mlx_subprocess(python_bin, model_path, prompt_len, gen_tokens, 0.0, 0.0, reps=3)
    mlx_t0 = dict(mlx_t0_warm)
    mlx_t0["cold_load_s"] = mlx_t0_cold["load_s"]
    mlx_t0["warm_load_s"] = mlx_t0_warm["load_s"]
    mlx_t0["decode_tok_s_wall"] = statistics.median(
        mlx_t0_cold["reps_tok_s"] + mlx_t0_warm["reps_tok_s"]
    )
    mlx_t0["decode_wall_ms_per_tok"] = 1000.0 / mlx_t0["decode_tok_s_wall"]
    print(
        f"  mlx-vlm T=0 (async_eval):    load={mlx_t0['cold_load_s']:.2f}s/{mlx_t0['warm_load_s']:.2f}s  "
        f"wall={mlx_t0['decode_tok_s_wall']:.2f} tok/s ({mlx_t0['decode_wall_ms_per_tok']:.2f} ms)  "
        f"peak={mlx_t0['peak_phys_footprint_gib']:.2f} GiB",
        flush=True,
    )

    # 5. MLX T=0.6 min_p=0.05 (pipelined async_eval)
    mlx_minp = run_mlx_subprocess(python_bin, model_path, prompt_len, gen_tokens, 0.6, 0.05, reps=3)
    print(
        f"  mlx-vlm T=0.6 min_p=0.05:    wall={mlx_minp['decode_tok_s_wall']:.2f} tok/s  "
        f"peak={mlx_minp['peak_phys_footprint_gib']:.2f} GiB",
        flush=True,
    )

    phys_step_gb = m_t0_med["physical_decode_gb"]
    bw_floor_ms = (phys_step_gb / probe_copy_bw) * 1000.0
    gpu_ms = m_t0_med["decode_gpu_ms_per_tok"]
    wall_ms = m_t0_med["decode_wall_ms_per_tok"]

    return {
        "label": label,
        "model_path": str(model_path),
        "physical_decode_gb": phys_step_gb,
        "bf16_equiv_gb": m_t0_med["decode_weight_gb"],
        "slab_weight_gb": m_t0_med["slab_weight_gb"],
        "bw_floor_ms_at_copy_bw": bw_floor_ms,
        "merlin_t0_c8": m_t0_med,
        "merlin_t0_c1": m_c1,
        "merlin_t06_minp": m_minp,
        "merlin_t06_flash": m_flash,
        "mlx_t0": mlx_t0,
        "mlx_t06_minp": mlx_minp,
        "sinter_v0_30_1": "N/A (unsupported architecture/quant)",
        "analysis": {
            "speedup_t0_vs_mlx": m_t0_med["decode_tok_s_wall"] / mlx_t0["decode_tok_s_wall"],
            "speedup_minp_vs_mlx": m_minp["decode_tok_s_wall"] / mlx_minp["decode_tok_s_wall"],
            "merlin_host_bubble_c8_ms": wall_ms - gpu_ms,
            "merlin_host_bubble_c1_ms": m_c1["decode_wall_ms_per_tok"] - m_c1["decode_gpu_ms_per_tok"],
            "merlin_gpu_non_bw_ms": gpu_ms - bw_floor_ms,
            "merlin_pct_copy_bw": (m_t0_med["physical_gb_s_gpu"] / probe_copy_bw) * 100.0,
            "merlin_pct_gemv_bw": (m_t0_med["physical_gb_s_gpu"] / probe_gemv_bw) * 100.0,
            "mlx_phys_gb_s_wall": phys_step_gb * mlx_t0["decode_tok_s_wall"],
            "mlx_pct_copy_bw": (phys_step_gb * mlx_t0["decode_tok_s_wall"] / probe_copy_bw) * 100.0,
        },
    }


def _default_mlx_python() -> str:
    uv_py = Path.home() / ".local/share/uv/tools/mlx-vlm/bin/python"
    return str(uv_py) if uv_py.is_file() else sys.executable


def main() -> None:
    parser = argparse.ArgumentParser(description="Issue #3 M4 Max comparison harness")
    parser.add_argument("--merlin", default=str(REPO_ROOT / "target/release/merlin"))
    parser.add_argument("--python", default=_default_mlx_python())
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--out-json", default=str(REPO_ROOT / "target/bench/m3_comparison.json"))
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=["qwen35_4b_q4", "qwen35_4b_nvfp4", "qwen35_4b_bf16", "inkling2_mini_4bit"],
        choices=["qwen35_4b_q4", "qwen35_4b_nvfp4", "qwen35_4b_bf16", "inkling2_mini_4bit"],
    )
    # Internal worker mode for isolated MLX subprocesses
    parser.add_argument("--_worker-mlx", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    if args._worker_mlx is not None:
        res = _worker_mlx(
            Path(args._worker_mlx),
            args.prompt_len,
            args.gen_tokens,
            args.temperature,
            args.min_p,
            args.reps,
        )
        print(json.dumps(res))
        return

    merlin_bin = Path(args.merlin)
    if not merlin_bin.is_file():
        raise SystemExit(f"Merlin binary not found at {merlin_bin}; build with `cargo build --release -p merlin-cli`")

    probe = run_merlin_probe(merlin_bin)
    copy_bw = probe["copy_bandwidth"]["median_gb_s"]
    gemv_bw = probe["gemv_bf16_lm_head_248320x4096"]["median_gb_s"]
    print(
        f"Hardware Probe ({probe['device']['name']}): "
        f"copy_bw={copy_bw:.1f} GB/s  gemv_lm_head_bw={gemv_bw:.1f} GB/s  "
        f"rec_max_working_set={probe['device']['recommended_max_working_set_gib']:.2f} GiB",
        flush=True,
    )

    workload_paths = {
        "qwen35_4b_q4": REPO_ROOT / "target/quant_4b/q4_affine_g64",
        "qwen35_4b_nvfp4": REPO_ROOT / "target/quant_4b/nvfp4_g16",
        "qwen35_4b_bf16": find_hf_snapshot("Qwen/Qwen3.5-4B"),
        "inkling2_mini_4bit": find_hf_snapshot("existentialbirds/Inkling-2-Mini-mlx-vlm-4bit"),
    }

    results = []
    for key in args.workloads:
        path = workload_paths[key]
        if not path.is_dir():
            raise SystemExit(f"Missing workload directory for {key}: {path}")
        results.append(
            bench_workload(
                key,
                path,
                merlin_bin,
                args.python,
                args.prompt_len,
                args.gen_tokens,
                copy_bw,
                gemv_bw,
                include_flash_sampling=(key == "inkling2_mini_4bit"),
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "probe": probe,
        "prompt_len": args.prompt_len,
        "gen_tokens": args.gen_tokens,
        "workloads": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== Issue #3 Summary Table (M4 Max, c1 decode, prompt=32, gen=128) ===")
    print(
        "| Workload | Engine | T=0 Wall tok/s | T=0 GPU tok/s | T=0.6 min_p tok/s | Phys GB/s (% copy) | BF16-eq GB/s | Bubble c8/c1 (ms) | Load cold/warm (s) | Peak GiB |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in results:
        m = w["merlin_t0_c8"]
        a = w["analysis"]
        x = w["mlx_t0"]
        xm = w["mlx_t06_minp"]
        mm = w["merlin_t06_minp"]
        print(
            f"| {w['label']} | merlin | {m['decode_tok_s_wall']:.2f} | {m['decode_tok_s_gpu']:.2f} | "
            f"{mm['decode_tok_s_wall']:.2f} | {m['physical_gb_s_gpu']:.1f} ({a['merlin_pct_copy_bw']:.1f}%) | "
            f"{m['bf16_equiv_gb_s_gpu']:.1f} | {a['merlin_host_bubble_c8_ms']:.3f} / {a['merlin_host_bubble_c1_ms']:.3f} | "
            f"{m['cold_load_s']:.2f} / {m['warm_load_s']:.2f} | {m['peak_phys_footprint_gib']:.2f} |"
        )
        print(
            f"| {w['label']} | mlx-vlm (async) | {x['decode_tok_s_wall']:.2f} | — | "
            f"{xm['decode_tok_s_wall']:.2f} | {a['mlx_phys_gb_s_wall']:.1f} ({a['mlx_pct_copy_bw']:.1f}%) | "
            f"{w['bf16_equiv_gb'] * x['decode_tok_s_wall']:.1f} | — | "
            f"{x['cold_load_s']:.2f} / {x['warm_load_s']:.2f} | {x['peak_phys_footprint_gib']:.2f} |"
        )
    print(f"\nWrote JSON results to {out_path}")


if __name__ == "__main__":
    main()
