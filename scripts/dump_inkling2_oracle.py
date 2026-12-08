#!/usr/bin/env python3
"""Dump exact numerical oracle fixtures from `mlx-vlm` for Merlin M3 (`Inkling-2-Mini`).

Modes:
  1. `tiny`: deterministic 4-layer looped MoE (`core_start=1, core_end=3, num_passes=3`
     -> 8 visits; sliding + full layers with `DynamicShortConvolution`, `n_routed_experts=8`,
     `top_k=2`, `unpadded_vocab_size=240 < vocab_size=256`) in dense BF16/F32 layout.
  2. `tiny-quant`: identical 4-layer looped MoE quantized to match the exact mixed format
     of `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`:
       - `embed_tokens`, `lm_head`, all `self_attn.*_proj` and `k/v_sconv.weight_proj`: `affine-4bit-g64`
       - layers 0..2 `switch_mlp.{gate,up,down}_proj`: `nvfp4` (`g=16`) + per-expert `weight_scale_2` (`F32 [E]`)
       - layer 3 `switch_mlp.{gate,up,down}_proj`: `mxfp8` (`g=32`)
       - controllers, `gate_weight`, norms, conv weights, `rel_proj`: dense BF16; queries/bias: F32.
  3. `full`: loads local cached `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`, records
     per-position teacher-forced top-128 logits + logsumexp, 128+ greedy tokens, and
     baseline `mlx-vlm` `c1` decode `tok/s` + peak `phys_footprint`.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

_mlx_vlm_env = os.environ.get("MLX_VLM_DIR")
if _mlx_vlm_env and Path(_mlx_vlm_env).is_dir() and _mlx_vlm_env not in sys.path:
    sys.path.insert(0, _mlx_vlm_env)

from mlx_vlm.models.inkling2.config import ModelConfig, TextConfig, VisionConfig  # noqa: E402
from mlx_vlm.models.inkling2.language import LanguageModel  # noqa: E402
from mlx_vlm.quantization.nvfp4 import (  # noqa: E402
    ScaledQuantizedSwitchLinear,
    replace_scaled_quantized_linears,
)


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


def _kl_nats(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p_shift = p - np.max(p)
    q_shift = q - np.max(q)
    lp = p_shift - np.log(np.sum(np.exp(p_shift)))
    lq = q_shift - np.log(np.sum(np.exp(q_shift)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def _tiny_inkling2_config() -> dict:
    # 4 distinct layers, block size 1, core layers 1..3 run 3 passes -> 8 visits:
    #   visits: [0, 1, 2, 1, 2, 1, 2, 3]
    #   layer 0, 2: sliding (window=4, static ShortConvolution)
    #   layer 1, 3: full attention (DynamicShortConvolution + log_scaling_n_floor=4)
    # All dims are multiples of 64 so affine-4bit-g64, nvfp4-g16, and mxfp8-g32 all apply.
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "eos_token_id": 238,
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "vocab_size": 256,
            "unpadded_vocab_size": 240,
            "rms_norm_eps": 1e-6,
            "model_max_length": 1024,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "swa_num_attention_heads": 6,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 64,
            "sliding_window_size": 4,
            "local_layer_ids": [0, 2],
            "d_rel": 16,
            "rel_extent": 8,
            "log_scaling_n_floor": 4,
            "log_scaling_alpha": 0.1,
            "sconv_kernel_size": 4,
            "intermediate_size": 64,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 0,
            "route_scale": 8.0,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "n_layers_per_attn_res_block": 1,
            "attn_res_normalize_values": True,
            "use_value_norm_no_gamma": True,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": False,
            },
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "text_hidden_size": 128,
            "out_hidden_size": 128,
        },
    }


def _build_deterministic_weights(lm: LanguageModel, seed: int = 2026) -> dict[str, mx.array]:
    np_rng = np.random.default_rng(seed)
    flat = dict(tree_flatten(lm.parameters()))
    weights: dict[str, mx.array] = {}
    for key, arr in sorted(flat.items()):
        shape = tuple(arr.shape)
        if (
            key.endswith(".query")
            or key.endswith("message_queries")
        ):
            vals = np_rng.normal(0.0, 0.2, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.float32)
        elif key.endswith("e_score_correction_bias"):
            # Distinct well-separated biases prevent spurious top-k ties from float rounding.
            vals = np.linspace(-0.2, 0.2, shape[0], dtype=np.float32) + np_rng.normal(
                0.0, 0.03, size=shape
            ).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.float32)
        elif key.endswith("layernorm.weight") or key.endswith("norm.weight"):
            vals = np_rng.uniform(0.8, 1.2, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif key.endswith(".q_scale") or key.endswith(".rel_scale"):
            vals = np_rng.uniform(0.8, 1.2, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif key.endswith(".conv.weight") or key.endswith(".static_weight"):
            vals = np_rng.normal(0.0, 0.2, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif key.endswith(".rel_proj"):
            vals = np_rng.normal(0.0, 0.15, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif ".controllers." in key:
            vals = np_rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif key.endswith(".gate_weight"):
            vals = np_rng.normal(0.0, 0.15, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        else:
            vals = np_rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
    mx.eval(*weights.values())
    return weights


def _dequantize_lm_to_f32(lm: LanguageModel, text_cfg: TextConfig) -> LanguageModel:
    """Build exact F32-activation dense reference from a quantized/dense Inkling2 LanguageModel."""
    dense = LanguageModel(text_cfg)
    dense_weights: dict[str, mx.array] = {}
    for name, mod in lm.named_modules():
        if isinstance(mod, ScaledQuantizedSwitchLinear):
            dq = mx.dequantize(
                mod.weight,
                scales=mod.scales,
                biases=None,
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
                dtype=mx.float32,
            )
            scale = mod.global_scale.astype(mx.float32)
            if scale.size != 1:
                scale = scale.reshape(mod.num_experts, 1, 1)
            dense_weights[f"{name}.weight"] = mod.apply_scale(dq, scale)
        elif isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)) or (
            hasattr(mod, "weight") and hasattr(mod, "scales") and hasattr(mod, "group_size")
        ):
            scales = (
                mod.scales.astype(mx.float32)
                if mod.scales.dtype == mx.bfloat16
                else mod.scales
            )
            biases = mod.get("biases")
            if biases is not None and biases.dtype == mx.bfloat16:
                biases = biases.astype(mx.float32)
            dense_weights[f"{name}.weight"] = mx.dequantize(
                mod.weight,
                scales=scales,
                biases=biases,
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
                dtype=mx.float32,
            )

    for key, val in tree_flatten(lm.parameters()):
        if key.endswith(".scales") or key.endswith(".biases") or key.endswith(".weight_scale_2"):
            continue
        if key not in dense_weights:
            dense_weights[key] = val.astype(mx.float32)

    mx.eval(*dense_weights.values())
    dense.load_weights(list(dense_weights.items()), strict=True)
    dense.eval()
    mx.eval(dense.parameters())
    return dense


def _run_lm_oracle(lm: LanguageModel, prompt: list[int]) -> dict:
    n_visits = len(lm.model.layer_indices)
    cache = lm.make_cache()
    inp = mx.array([prompt], dtype=mx.int32)
    embed_out = lm.model.embed(inp)
    out = lm(
        inp,
        cache=cache,
        capture_layer_ids=list(range(n_visits + 1)),
    )
    mx.eval(embed_out, out.logits, *out.hidden_states)

    prefill_logits = out.logits[0].astype(mx.float32).tolist()
    next_tok = int(mx.argmax(out.logits[0, -1], axis=-1).item())
    decode_tokens = [next_tok]
    decode_logits = []
    cur = next_tok
    for _ in range(4):
        step_out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
        mx.eval(step_out.logits)
        step_l = step_out.logits[0, 0].astype(mx.float32)
        decode_logits.append(step_l.tolist())
        cur = int(mx.argmax(step_l, axis=-1).item())
        decode_tokens.append(cur)

    return {
        "prompt": prompt,
        "embed_out": embed_out[0].astype(mx.float32).tolist(),
        "visit_inputs": [h[0].astype(mx.float32).tolist() for h in out.hidden_states[:n_visits]],
        "final_norm_out": out.hidden_states[n_visits][0].astype(mx.float32).tolist(),
        "prefill_logits": prefill_logits,
        "decode_tokens": decode_tokens,
        "decode_logits": decode_logits,
    }


def dump_tiny(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = _tiny_inkling2_config()
    text_cfg = TextConfig.from_dict(cfg_dict["text_config"])
    lm = LanguageModel(text_cfg)
    weights = _build_deterministic_weights(lm, seed=2026)
    lm.load_weights(list(weights.items()), strict=True)
    lm.eval()
    mx.eval(lm.parameters())

    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
    saved = {f"language_model.{k}": v for k, v in weights.items()}
    mx.save_safetensors(str(out_dir / "model.safetensors"), saved, metadata={"format": "mlx"})

    prompt = [3, 17, 42, 7, 191, 12]
    bf16_pass = _run_lm_oracle(lm, prompt)
    f32_lm = _dequantize_lm_to_f32(lm, text_cfg)
    f32_pass = _run_lm_oracle(f32_lm, prompt)

    fixture = {
        **f32_pass,
        "bf16_decode_tokens": bf16_pass["decode_tokens"],
        "bf16_prefill_logits": bf16_pass["prefill_logits"],
    }
    (out_dir / "oracle.json").write_text(json.dumps(fixture))
    print(f"Wrote tiny Inkling-2 BF16 oracle to {out_dir}")
    print(f"  f32_tokens={f32_pass['decode_tokens']}  bf16_tokens={bf16_pass['decode_tokens']}")


def _tiny_inkling2_blk2_config() -> dict:
    # 6 distinct layers, block size 2, core layers 2..6 run 3 passes -> 14 visits:
    #   visits: [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5]
    # Exercises non-1 `n_layers_per_attn_res_block` where bank = [*blocks[prelude+1..], x] (2 states)
    # differs from raw per-layer core outputs (4 states), matching full Inkling-2-Mini.
    cfg = _tiny_inkling2_config()
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = 6
    tc["local_layer_ids"] = [0, 1, 2, 4]
    tc["n_layers_per_attn_res_block"] = 2
    tc["loop_config"] = {
        "core_start": 2,
        "core_end": 6,
        "num_passes": 3,
        "gate_rank": 16,
        "is_varloop": False,
    }
    return cfg


def dump_tiny_quant(out_dir: Path, cfg_dict: dict | None = None, seed: int = 2027) -> None:
    """Build tiny mixed-quantized Inkling-2-Mini mirroring the exact 4-bit checkpoint schema."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg_dict is None:
        cfg_dict = _tiny_inkling2_config()
    text_cfg = TextConfig.from_dict(cfg_dict["text_config"])
    lm = LanguageModel(text_cfg)
    weights = _build_deterministic_weights(lm, seed=seed)
    lm.load_weights(list(weights.items()), strict=True)
    lm.eval()
    mx.eval(lm.parameters())

    quant_cfg: dict = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    nvfp4_paths: list[str] = []

    def predicate(path: str, module: nn.Module):
        if not hasattr(module, "to_quantized"):
            return False
        if "switch_mlp." in path:
            layer = int(path.split("layers.")[1].split(".")[0])
            if layer < text_cfg.num_hidden_layers - 1:
                spec = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
                quant_cfg[f"language_model.{path}"] = spec
                nvfp4_paths.append(path)
                return spec
            else:
                spec = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
                quant_cfg[f"language_model.{path}"] = spec
                return spec
        if module.weight.shape[-1] % 64 == 0:
            spec = {"group_size": 64, "bits": 4, "mode": "affine"}
            quant_cfg[f"language_model.{path}"] = spec
            return spec
        return False

    nn.quantize(lm, group_size=16, bits=4, mode="nvfp4", class_predicate=predicate)
    mx.eval(lm.parameters())

    # Inject per-expert NVFP4 `weight_scale_2` exactly like existentialbirds/Inkling-2-Mini-mlx-vlm-4bit!
    np_rng = np.random.default_rng(9090)
    flat_params = dict(tree_flatten(lm.parameters()))
    for path in nvfp4_paths:
        n_exp = text_cfg.n_routed_experts
        s2 = np_rng.uniform(0.75, 1.25, size=(n_exp,)).astype(np.float32)
        flat_params[f"{path}.weight_scale_2"] = mx.array(s2, dtype=mx.float32)
    replace_scaled_quantized_linears(lm, flat_params)
    lm.load_weights(list(flat_params.items()), strict=True)
    lm.eval()
    mx.eval(lm.parameters())

    out_cfg = dict(cfg_dict)
    out_cfg["quantization"] = quant_cfg
    out_cfg["quantization_config"] = quant_cfg
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    saved = {f"language_model.{k}": v for k, v in tree_flatten(lm.parameters())}
    mx.eval(*saved.values())
    mx.save_safetensors(str(out_dir / "model.safetensors"), saved, metadata={"format": "mlx"})

    prompt = [3, 17, 42, 7, 191, 12]
    bf16_pass = _run_lm_oracle(lm, prompt)
    f32_lm = _dequantize_lm_to_f32(lm, text_cfg)
    f32_pass = _run_lm_oracle(f32_lm, prompt)

    bf16_vs_f32_kl = max(
        _kl_nats(np.array(a), np.array(b))
        for a, b in zip(f32_pass["prefill_logits"], bf16_pass["prefill_logits"])
    )
    fixture = {
        **f32_pass,
        "bf16_decode_tokens": bf16_pass["decode_tokens"],
        "bf16_prefill_logits": bf16_pass["prefill_logits"],
        "bf16_vs_f32_max_kl": bf16_vs_f32_kl,
    }
    (out_dir / "oracle.json").write_text(json.dumps(fixture))
    print(f"Wrote tiny Inkling-2 mixed-quant oracle to {out_dir}")
    print(
        f"  f32_tokens={f32_pass['decode_tokens']}  bf16_tokens={bf16_pass['decode_tokens']}  "
        f"bf16_vs_f32_KL={bf16_vs_f32_kl:.2e}"
    )


def dump_full(out_path: Path, max_gen: int = 128, model_dir: str | None = None) -> None:
    if model_dir is None:
        snaps = sorted(
            glob.glob(
                os.path.expanduser(
                    "~/.cache/huggingface/hub/models--existentialbirds--Inkling-2-Mini-mlx-vlm-4bit/snapshots/*"
                )
            )
        )
        if not snaps:
            raise SystemExit("existentialbirds/Inkling-2-Mini-mlx-vlm-4bit snapshot not found")
        model_path = Path(snaps[-1])
    else:
        model_path = Path(model_dir)

    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    print(f"Loading {model_path} via mlx-vlm...")
    t_load0 = time.perf_counter()
    model = load_model(model_path, lazy=False)
    lm = model.language_model
    mx.eval(lm.parameters())
    load_s = time.perf_counter() - t_load0
    print(f"Loaded Inkling-2-Mini in {load_s:.2f}s (peak={peak_phys_footprint_gib():.2f} GiB)")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    messages = [
        {
            "role": "user",
            "content": "Explain in one clear paragraph why unified memory helps LLM decoding on Apple Silicon.",
        }
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    print(f"Prompt length: {len(prompt_ids)} tokens")

    # Warmup 4 steps to compile MLX kernels.
    warm_cache = lm.make_cache()
    w_out = lm(mx.array([prompt_ids], dtype=mx.int32), cache=warm_cache)
    w_tok = int(mx.argmax(w_out.logits[0, -1], axis=-1).item())
    for _ in range(4):
        w_out = lm(mx.array([[w_tok]], dtype=mx.int32), cache=warm_cache)
        w_tok = int(mx.argmax(w_out.logits[0, 0], axis=-1).item())
    del warm_cache

    # Timed native BF16-activation prefill + greedy decode (`max_gen` tokens).
    cache = lm.make_cache()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    t_p0 = time.perf_counter()
    out = lm(inp, cache=cache)
    logits_f32 = out.logits[0].astype(mx.float32)
    lse = mx.logsumexp(logits_f32, axis=-1)
    mx.eval(logits_f32, lse)
    prefill_ms = (time.perf_counter() - t_p0) * 1e3
    print(f"Prefill {len(prompt_ids)} tok: {prefill_ms:.1f} ms")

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
    t_d0 = time.perf_counter()
    for _ in range(max_gen - 1):
        step_out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(step_out.logits[0, 0], axis=-1).item())
        generated.append(tok)
        cur = tok
    decode_s = time.perf_counter() - t_d0
    decode_tok_s = (max_gen - 1) / decode_s
    peak_gib = peak_phys_footprint_gib()
    print(
        f"mlx-vlm Inkling-2-Mini-4bit c1 greedy decode: {decode_tok_s:.2f} tok/s "
        f"({max_gen} tok, peak={peak_gib:.2f} GiB)"
    )
    print(f"Preview: {tokenizer.decode(generated[:64], skip_special_tokens=True)!r}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_dir": str(model_path),
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "mlx_vlm_load_s": load_s,
        "prefill_ms": prefill_ms,
        "mlx_vlm_decode_tok_s": decode_tok_s,
        "mlx_vlm_peak_gib": peak_gib,
        "positions": positions,
        "greedy_tokens": generated,
        "greedy_text": tokenizer.decode(generated, skip_special_tokens=True),
    }
    out_path.write_text(json.dumps(payload))
    print(f"Wrote Inkling-2-Mini oracle to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["tiny", "tiny-quant", "tiny-blk2", "full", "all-tiny"])
    parser.add_argument("--out-dir", default="target/oracle")
    parser.add_argument("--max-gen", type=int, default=128)
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()

    base = Path(args.out_dir)
    if args.mode in ("tiny", "all-tiny"):
        dump_tiny(base / "tiny_inkling2")
    if args.mode in ("tiny-quant", "all-tiny"):
        dump_tiny_quant(base / "tiny_inkling2_quant")
    if args.mode in ("tiny-blk2", "all-tiny"):
        dump_tiny_quant(base / "tiny_inkling2_blk2", cfg_dict=_tiny_inkling2_blk2_config(), seed=2028)
    if args.mode == "full":
        dump_full(base / "inkling2_mini_4bit_oracle.json", max_gen=args.max_gen, model_dir=args.model_dir)


if __name__ == "__main__":
    main()
