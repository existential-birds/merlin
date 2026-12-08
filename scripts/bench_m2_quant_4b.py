#!/usr/bin/env python3
"""Reproducible M2 end-to-end quantization benchmark & oracle verifier on Qwen/Qwen3.5-4B.

Converts the local cached `Qwen/Qwen3.5-4B` text backbone via MLX `nn.quantize`
into all 6 MLX quantization formats under `target/quant_4b/<variant>/`, then
runs isolated subprocess comparisons between `mlx-vlm` and `target/release/merlin`
(`kl --verify-greedy`, `bench`, and live `serve`).
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

REPO_ROOT = Path(__file__).resolve().parent.parent
_mlx_vlm_env = os.environ.get("MLX_VLM_DIR")
if _mlx_vlm_env and Path(_mlx_vlm_env).is_dir() and _mlx_vlm_env not in sys.path:
    sys.path.insert(0, _mlx_vlm_env)


VARIANTS: dict[str, dict] = {
    "q4_affine_g64": {"mode": "affine", "bits": 4, "group_size": 64, "mixed": False},
    "nvfp4_g16": {"mode": "nvfp4", "bits": 4, "group_size": 16, "mixed": False},
    "mixed_4_8": {"mode": "affine", "bits": 4, "group_size": 64, "mixed": True},
    "q6_affine_g64": {"mode": "affine", "bits": 6, "group_size": 64, "mixed": False},
    "q8_affine_g64": {"mode": "affine", "bits": 8, "group_size": 64, "mixed": False},
    "mxfp8_g32": {"mode": "mxfp8", "bits": 8, "group_size": 32, "mixed": False},
}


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


def find_qwen35_4b_snapshot() -> Path:
    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*"
            )
        )
    )
    if not snaps:
        raise SystemExit("Qwen/Qwen3.5-4B snapshot not found in ~/.cache/huggingface/hub")
    return Path(snaps[-1])


def mixed_4_8_predicate_32l(path: str, module: nn.Module):
    if not hasattr(module, "to_quantized"):
        return False
    if module.weight.shape[-1] % 64 != 0:
        return False
    if "lm_head" in path or "embed_tokens" in path:
        return {"group_size": 64, "bits": 8}
    parts = path.split(".")
    layer_idx = None
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break
    hi_layers = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31}
    if layer_idx in hi_layers and ("v_proj" in path or "down_proj" in path):
        return {"group_size": 64, "bits": 8}
    return True


def convert_variant(src_dir: Path, out_dir: Path, variant_name: str) -> None:
    if (out_dir / "model.safetensors").is_file() and (out_dir / "config.json").is_file():
        print(f"[convert] {variant_name}: already exists at {out_dir}")
        return

    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    spec = VARIANTS[variant_name]
    print(f"[convert] {variant_name} ({spec}) -> {out_dir} ...")
    t0 = time.perf_counter()

    raw_cfg = json.loads((src_dir / "config.json").read_text())
    text_cfg = dict(raw_cfg["text_config"])
    text_cfg["model_type"] = "qwen3_5_text"
    text_cfg["tie_word_embeddings"] = bool(
        text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", True))
    )
    if "eos_token_id" not in text_cfg and "eos_token_id" in raw_cfg:
        text_cfg["eos_token_id"] = raw_cfg["eos_token_id"]

    # Instantiate pure text LanguageModel and load sanitized text weights directly from BF16 shards.
    tc = TextConfig.from_dict(text_cfg)
    lm = LanguageModel(tc)

    raw_weights: dict[str, mx.array] = {}
    for sf in sorted(src_dir.glob("*.safetensors")):
        raw_weights.update(mx.load(str(sf)))

    # Keep only language_model text tensors and sanitize like mlx_vlm (`+1.0` RMSNorm, conv1d [C,K,1]).
    text_weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.startswith("model.language_model."):
            nk = "model." + k[len("model.language_model.") :]
            text_weights[nk] = v
        elif k == "lm_head.weight":
            text_weights[k] = v
    del raw_weights

    # Sanitize via LanguageModel / mlx_vlm convention:
    norm_suffixes = (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        "model.norm.weight",
    )
    sanitized: dict[str, mx.array] = {}
    for k, v in text_weights.items():
        if k.endswith(".conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.swapaxes(1, 2)
        elif any(k.endswith(s) for s in norm_suffixes):
            v = v + mx.array(1.0, dtype=v.dtype)
        sanitized[k] = v
    del text_weights

    if text_cfg["tie_word_embeddings"]:
        sanitized.pop("lm_head.weight", None)

    lm.load_weights(list(sanitized.items()), strict=True)
    del sanitized
    mx.eval(lm.parameters())

    quant_cfg: dict = {
        "group_size": spec["group_size"],
        "bits": spec["bits"],
        "mode": spec["mode"],
    }
    if spec["mixed"]:
        pred = mixed_4_8_predicate_32l
    else:
        def pred(path: str, module: nn.Module) -> bool:
            return hasattr(module, "to_quantized") and (
                module.weight.shape[-1] % spec["group_size"] == 0
            )

    def tracking_pred(path: str, module: nn.Module):
        res = pred(path, module)
        if isinstance(res, dict):
            quant_cfg[f"language_model.{path}"] = res
        elif res is False and hasattr(module, "to_quantized"):
            quant_cfg[f"language_model.{path}"] = False
        return res

    nn.quantize(
        lm,
        group_size=spec["group_size"],
        bits=spec["bits"],
        mode=spec["mode"],
        class_predicate=tracking_pred,
    )
    mx.eval(lm.parameters())

    out_dir.mkdir(parents=True, exist_ok=True)
    flat = {f"language_model.{k}": v for k, v in tree_flatten(lm.parameters())}
    mx.save_safetensors(str(out_dir / "model.safetensors"), flat, metadata={"format": "mlx"})

    out_cfg = dict(text_cfg)
    out_cfg["quantization"] = quant_cfg
    out_cfg["quantization_config"] = quant_cfg
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2))

    # Copy tokenizer & generation metadata files.
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)

    mb = (out_dir / "model.safetensors").stat().st_size / 1e6
    print(f"[convert] {variant_name}: wrote {mb:.1f} MB in {time.perf_counter() - t0:.1f}s")


def bench_mlx_and_oracle(variant_dir: Path, oracle_out: Path, max_gen: int = 256) -> dict:
    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    t_load0 = time.perf_counter()
    model = load_model(variant_dir, lazy=False)
    lm = model.language_model
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load0

    tokenizer = AutoTokenizer.from_pretrained(str(variant_dir))
    messages = [
        {
            "role": "user",
            "content": "Explain in one clear paragraph why unified memory helps LLM decoding on Apple Silicon.",
        }
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    # Warmup 4 steps (same as merlin bench so MLX graph compilation is excluded from steady-state decode).
    warm_cache = model.make_cache()
    w_out = model(mx.array([prompt_ids], dtype=mx.int32), cache=warm_cache)
    w_tok = int(mx.argmax(w_out.logits[0, -1], axis=-1).item())
    for _ in range(4):
        w_out = model(mx.array([[w_tok]], dtype=mx.int32), cache=warm_cache)
        w_tok = int(mx.argmax(w_out.logits[0, 0], axis=-1).item())
    del warm_cache

    # Timed native BF16-activation mlx-vlm decode (128 tokens) matching merlin bench.
    b_cache = model.make_cache()
    t_p0 = time.perf_counter()
    b_out = model(mx.array([prompt_ids], dtype=mx.int32), cache=b_cache)
    mx.eval(b_out.logits)
    prefill_ms = (time.perf_counter() - t_p0) * 1e3
    cur = int(mx.argmax(b_out.logits[0, -1], axis=-1).item())
    t_d0 = time.perf_counter()
    for _ in range(128):
        s_out = model(mx.array([[cur]], dtype=mx.int32), cache=b_cache)
        cur = int(mx.argmax(s_out.logits[0, 0], axis=-1).item())
    decode_s = time.perf_counter() - t_d0
    mlx_tok_s = 128.0 / decode_s
    mlx_peak_gib = peak_phys_footprint_gib()
    del b_cache

    # Upcast BF16 non-quantized params + scales/biases to F32 for exact F32-activation oracle
    # (matching Merlin's FP32 activations so KL measures true kernel parity, not BF16 activation noise).
    f32_weights = [
        (k, v.astype(mx.float32) if v.dtype == mx.bfloat16 else v)
        for k, v in tree_flatten(model.parameters())
    ]
    model.load_weights(f32_weights, strict=True)
    del f32_weights
    mx.eval(model.parameters())

    def embed_f32(tids: mx.array) -> mx.array:
        emb = lm.model.embed_tokens
        if isinstance(emb, nn.QuantizedEmbedding):
            biases = emb.get("biases")
            return mx.dequantize(
                emb.weight[tids],
                scales=emb.scales[tids],
                biases=biases[tids] if biases is not None else None,
                group_size=emb.group_size,
                bits=emb.bits,
                mode=emb.mode,
                dtype=mx.float32,
            )
        return emb(tids).astype(mx.float32)

    o_cache = model.make_cache()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    out = model(inp, inputs_embeds=embed_f32(inp), cache=o_cache)
    logits_f32 = out.logits[0].astype(mx.float32)
    lse = mx.logsumexp(logits_f32, axis=-1)
    mx.eval(logits_f32, lse)

    logits_np = np.array(logits_f32)
    lse_np = np.array(lse)
    top_k = 128
    positions = []
    for pos in range(len(prompt_ids)):
        row = logits_np[pos]
        idx = np.argpartition(row, -top_k)[-top_k:]
        idx = idx[np.argsort(row[idx])[::-1]]
        vals = row[idx]
        target_tok = prompt_ids[pos + 1] if pos + 1 < len(prompt_ids) else None
        target_logit = float(row[target_tok]) if target_tok is not None else None
        positions.append(
            {
                "pos": pos,
                "lse": float(lse_np[pos]),
                "top_ids": idx.tolist(),
                "top_logits": [float(v) for v in vals],
                "target_token": target_tok,
                "target_logit": target_logit,
            }
        )

    first_tok = int(np.argmax(logits_np[-1]))
    generated = [first_tok]
    cur = first_tok
    for _ in range(max_gen - 1):
        s_inp = mx.array([[cur]], dtype=mx.int32)
        s_out = model(s_inp, inputs_embeds=embed_f32(s_inp), cache=o_cache)
        tok = int(mx.argmax(s_out.logits[0, 0], axis=-1).item())
        generated.append(tok)
        cur = tok

    oracle_out.write_text(
        json.dumps(
            {
                "model_dir": str(variant_dir),
                "prompt_text": prompt_text,
                "prompt_ids": prompt_ids,
                "prefill_ms": prefill_ms,
                "mlx_vlm_decode_tok_s": mlx_tok_s,
                "mlx_vlm_load_s": load_s,
                "mlx_vlm_peak_gib": mlx_peak_gib,
                "positions": positions,
                "greedy_tokens": generated,
            }
        )
    )
    return {
        "mlx_load_s": load_s,
        "mlx_prefill_ms": prefill_ms,
        "mlx_tok_s": mlx_tok_s,
        "mlx_peak_gib": mlx_peak_gib,
    }


def smoke_test_serve(merlin_bin: Path, variant_dir: Path, port: int = 18089) -> dict:
    pid_file = variant_dir / "merlin_smoke.pid"
    if pid_file.exists():
        pid_file.unlink()
    proc = subprocess.Popen(
        [
            str(merlin_bin),
            "serve",
            str(variant_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-seq",
            "2048",
            "--chain",
            "8",
            "--pid-file",
            str(pid_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError(f"merlin serve exited early: {proc.stderr.read()}")
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("merlin serve did not become healthy within 10s")

        assert pid_file.is_file() and int(pid_file.read_text().strip()) == proc.pid

        # 1. Stochastic t09 preset (stream=false, top-level enable_thinking=false)
        t09_body = json.dumps(
            {
                "model": "qwen35-4b-q4",
                "messages": [{"role": "user", "content": "What is 2 + 2? Reply in one short sentence."}],
                "temperature": 0.9,
                "top_p": 1.0,
                "min_p": 0.05,
                "repetition_penalty": 1.02,
                "max_tokens": 32,
                "enable_thinking": False,
                "seed": 42,
                "stream": False,
            }
        ).encode()
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=t09_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            t09_resp = json.loads(resp.read().decode())
        t09_ms = (time.perf_counter() - t0) * 1e3

        # 2. Greedy SSE stream=true
        sse_body = json.dumps(
            {
                "model": "qwen35-4b-q4",
                "messages": [{"role": "user", "content": "Say hello."}],
                "temperature": 0.0,
                "max_tokens": 16,
                "enable_thinking": False,
                "stream": True,
            }
        ).encode()
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=sse_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            sse_raw = resp.read().decode()
        assert "data: [DONE]" in sse_raw

        # 3. /v1/logprobs
        lp_body = json.dumps(
            {
                "messages": [{"role": "user", "content": "2 + 2 ="}],
                "completion": " 4",
                "enable_thinking": False,
                "top_k": 16,
            }
        ).encode()
        req = urllib.request.Request(
            f"{base}/v1/logprobs",
            data=lp_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            lp_resp = json.loads(resp.read().decode())
        assert len(lp_resp["positions"]) >= 1

        return {
            "t09_content": t09_resp["choices"][0]["message"]["content"],
            "t09_finish": t09_resp["choices"][0]["finish_reason"],
            "t09_usage": t09_resp["usage"],
            "t09_ms": round(t09_ms, 1),
            "sse_ok": True,
            "logprobs_positions": len(lp_resp["positions"]),
        }
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(0.1)
        assert not pid_file.exists(), f"pid file {pid_file} was not cleaned up on SIGINT"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS.keys()),
        choices=list(VARIANTS.keys()),
    )
    parser.add_argument("--out-dir", default="target/quant_4b")
    parser.add_argument("--merlin", default="target/release/merlin")
    parser.add_argument("--max-gen", type=int, default=256)
    parser.add_argument("--_worker-convert", default=None)
    parser.add_argument("--_worker-mlx", default=None)
    parser.add_argument("--_worker-oracle", default=None)
    parser.add_argument("--skip-serve", action="store_true")
    args = parser.parse_args()

    if args._worker_convert:
        src_dir = find_qwen35_4b_snapshot()
        vname = args._worker_convert
        convert_variant(src_dir, Path(args.out_dir) / vname, vname)
        return

    if args._worker_mlx:
        res = bench_mlx_and_oracle(
            Path(args._worker_mlx), Path(args._worker_oracle), max_gen=args.max_gen
        )
        print("MLX_JSON:" + json.dumps(res))
        return

    src_dir = find_qwen35_4b_snapshot()
    out_root = Path(args.out_dir)
    merlin_bin = Path(args.merlin)
    if not merlin_bin.is_file():
        raise SystemExit(f"Build release binary first: {merlin_bin} not found")

    results = []
    for name in args.variants:
        vdir = out_root / name
        oracle_path = vdir / "oracle_f32.json"
        if not ((vdir / "model.safetensors").is_file() and (vdir / "config.json").is_file()):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--out-dir",
                    str(out_root),
                    "--_worker-convert",
                    name,
                ],
                check=True,
            )

        # Isolated mlx-vlm subprocess (exact peak phys_footprint + oracle_f32.json).
        mlx_proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--_worker-mlx",
                str(vdir),
                "--_worker-oracle",
                str(oracle_path),
                "--max-gen",
                str(args.max_gen),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        mlx_line = [
            ln[len("MLX_JSON:") :]
            for ln in mlx_proc.stdout.splitlines()
            if ln.startswith("MLX_JSON:")
        ][-1]
        mlx_res = json.loads(mlx_line)

        # Isolated Merlin bench (greedy, chain=8).
        bench_proc = subprocess.run(
            [
                str(merlin_bin),
                "bench",
                str(vdir),
                "--prompt-len",
                "32",
                "--gen-tokens",
                "128",
                "--chain",
                "8",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        m_bench = json.loads(bench_proc.stdout)

        # Isolated Merlin KL + 256-token greedy parity check.
        kl_proc = subprocess.run(
            [
                str(merlin_bin),
                "kl",
                str(vdir),
                "--oracle",
                str(oracle_path),
                "--verify-greedy",
                "--chain",
                "8",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        print(f"\n=== {name} ===")
        print(kl_proc.stdout.strip())
        row = {
            "variant": name,
            "mlx": mlx_res,
            "merlin_bench": m_bench,
            "merlin_kl_text": kl_proc.stdout.strip(),
        }
        results.append(row)

    print("\n================ M2 Qwen/Qwen3.5-4B Summary ================")
    print(
        f"{'Variant':<15} {'MLX tok/s':>10} {'Merlin tok/s':>13} {'Speedup':>8} "
        f"{'Phys GB/s':>10} {'BF16-eq':>10} {'MLX GiB':>8} {'Merlin GiB':>10}"
    )
    for r in results:
        mb = r["merlin_bench"]
        mxr = r["mlx"]
        spd = mb["decode_tok_s_wall"] / mxr["mlx_tok_s"]
        print(
            f"{r['variant']:<15} {mxr['mlx_tok_s']:>10.2f} {mb['decode_tok_s_wall']:>13.2f} "
            f"{spd:>7.2f}x {mb['physical_gb_s_gpu']:>10.1f} {mb['bf16_equiv_gb_s_gpu']:>10.1f} "
            f"{mxr['mlx_peak_gib']:>8.2f} {mb['peak_phys_footprint_gib']:>10.2f}"
        )

    if not args.skip_serve and results:
        first_dir = out_root / results[0]["variant"]
        print(f"\n=== Live HTTP Smoke Test (`merlin serve {first_dir}`) ===")
        srv = smoke_test_serve(merlin_bin, first_dir)
        print(json.dumps(srv, indent=2))


if __name__ == "__main__":
    main()
