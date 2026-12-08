#!/usr/bin/env python3
"""Dump exact numerical oracle fixtures from `mlx-vlm` for Merlin M1/M2 verification.

Modes:
  1. `tiny`: builds a deterministic 4-layer (3 GDN + 1 Full Attn) synthetic Qwen3.5
     checkpoint in raw HF BF16 layout (`model.language_model.*`, zero-centered norms,
     `conv1d.weight` [C, 1, 4], `A_log`/`linear_attn.norm.weight` F32) and records
     layer-by-layer activations, prefill logits, and 4-step cached decode logits.
  2. `tiny-quant`: builds 6 deterministic 4-layer (3 GDN + 1 Full Attn) quantized
     synthetic Qwen3.5 checkpoints in native MLX layout (`language_model.model.*`,
     `language_model.lm_head.*`, `+1.0`-shifted norms, `conv1d.weight` [C, 4, 1],
     `{"format": "mlx"}` safetensors metadata) covering all 6 M2 quantization formats:
     `affine4_g64`, `affine6_g64`, `affine8_g64`, `mixed_4_8`, `mxfp8_g32`, `nvfp4_g16`.
  3. `qwen35-4b`: loads local cached `Qwen/Qwen3.5-4B` via `mlx-vlm`, records layer 0
     (GDN), layer 3 (full attn), final norm, teacher-forced per-position top-128 logits
     + logsumexp, and 256 greedy tokens + baseline mlx-vlm tok/s.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Optional local mlx-vlm checkout override via `MLX_VLM_DIR`.
_mlx_vlm_env = os.environ.get("MLX_VLM_DIR")
if _mlx_vlm_env and Path(_mlx_vlm_env).is_dir() and _mlx_vlm_env not in sys.path:
    sys.path.insert(0, _mlx_vlm_env)

from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig  # noqa: E402
from mlx_vlm.models.qwen3_5.language import LanguageModel  # noqa: E402
from mlx_vlm.models.qwen3_5.qwen3_5 import (  # noqa: E402
    NORM_WEIGHT_SUFFIXES,
    Model as Qwen35VlmModel,
)
from mlx_vlm.models.qwen3_5_text.config import (  # noqa: E402
    ModelConfig as Qwen35TextModelConfig,
)
from mlx_vlm.models.qwen3_5_text.qwen3_5_text import (  # noqa: E402
    Model as Qwen35TextModel,
)
from mlx_vlm.quant_utils import (  # noqa: E402
    compute_bits_per_weight,
    quantize_model,
)


def dump_tiny(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(2026)
    np_rng = np.random.default_rng(2026)

    cfg_dict = {
        "model_type": "qwen3_5_text",
        "architectures": ["Qwen3_5ForCausalLM"],
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "attn_output_gate": True,
        "attention_bias": False,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
        "eos_token_id": [126, 127],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))

    text_cfg = TextConfig.from_dict(cfg_dict)
    model_cfg = ModelConfig(
        text_config=text_cfg,
        vision_config=VisionConfig(),
        model_type="qwen3_5",
    )
    lm = LanguageModel(text_cfg, model_cfg)

    # Build deterministic raw HF-format weights (mirroring Qwen3.5-4B / Qwen3.5-9B):
    # - `model.language_model.*` prefix (except bare `lm_head.weight`)
    # - zero-centered RMSNorm weights stored as `w_raw` (so effective scale = 1 + w_raw)
    # - `conv1d.weight` stored in PyTorch `[C, 1, K]` BF16
    # - `A_log` and `linear_attn.norm.weight` stored in F32
    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(lm.parameters()))
    raw_hf_weights: dict[str, mx.array] = {}
    mlx_loaded_weights: dict[str, mx.array] = {}

    for key, arr in sorted(flat.items()):
        shape = tuple(arr.shape)
        if key.endswith(".A_log"):
            vals = np_rng.uniform(-1.0, 0.5, size=shape).astype(np.float32)
            mx_arr = mx.array(vals, dtype=mx.float32)
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_arr
            mlx_loaded_weights[key] = mx_arr
        elif key.endswith(".linear_attn.norm.weight"):
            vals = np_rng.uniform(0.7, 1.3, size=shape).astype(np.float32)
            mx_arr = mx.array(vals, dtype=mx.float32)
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_arr
            mlx_loaded_weights[key] = mx_arr
        elif key.endswith(".dt_bias"):
            vals = np_rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
            mx_bf16 = mx.array(vals, dtype=mx.bfloat16)
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_bf16
            mlx_loaded_weights[key] = mx_bf16
        elif key.endswith(".conv1d.weight"):
            # MLX Conv1d weight shape is [C, K, 1]; HF PyTorch shape is [C, 1, K].
            vals = np_rng.normal(0.0, 0.25, size=shape).astype(np.float32)
            mx_mlx = mx.array(vals, dtype=mx.bfloat16)
            mx_hf = mx.moveaxis(mx_mlx, 1, 2)  # [C, 1, K]
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_hf
            mlx_loaded_weights[key] = mx_mlx
        elif any(key.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
            # Zero-centered in HF checkpoint -> +1.0 when loaded into mlx-vlm!
            vals = np_rng.normal(0.0, 0.15, size=shape).astype(np.float32)
            mx_raw = mx.array(vals, dtype=mx.bfloat16)
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_raw
            mlx_loaded_weights[key] = mx_raw + mx.array(1.0, dtype=mx.bfloat16)
        elif key == "lm_head.weight":
            vals = np_rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            mx_bf16 = mx.array(vals, dtype=mx.bfloat16)
            raw_hf_weights["lm_head.weight"] = mx_bf16
            mlx_loaded_weights[key] = mx_bf16
        else:
            vals = np_rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            mx_bf16 = mx.array(vals, dtype=mx.bfloat16)
            raw_hf_weights[f"model.language_model.{key.removeprefix('model.')}"] = mx_bf16
            mlx_loaded_weights[key] = mx_bf16

    mx.eval(*raw_hf_weights.values(), *mlx_loaded_weights.values())
    mx.save_safetensors(str(out_dir / "model.safetensors"), raw_hf_weights)

    def run_oracle_pass(weights_map: dict[str, mx.array]):
        lm.load_weights(list(weights_map.items()), strict=True)
        mx.eval(lm.parameters())

        prompt = [3, 17, 42, 7, 91, 12]
        cache = lm.make_cache()
        inp = mx.array([prompt], dtype=mx.int32)
        embed_out = lm.model.embed_tokens(inp)
        out = lm(
            inp,
            cache=cache,
            capture_layer_ids=[0, 1, 2, 3],
            return_hidden=True,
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
            "layer_outs": [h[0].astype(mx.float32).tolist() for h in out.hidden_states[:4]],
            "final_norm_out": out.hidden_states[4][0].astype(mx.float32).tolist(),
            "prefill_logits": prefill_logits,
            "decode_tokens": decode_tokens,
            "decode_logits": decode_logits,
        }

    bf16_pass = run_oracle_pass(mlx_loaded_weights)

    # Exact F32-activation pass using the exact same BF16-rounded weight values (matching Merlin's
    # BF16-weights + F32-activations contract without BF16 intermediate activation rounding noise).
    mlx_f32_weights = {}
    for raw_k, raw_v in raw_hf_weights.items():
        mk = (
            raw_k.replace("model.language_model.", "model.")
            if raw_k.startswith("model.language_model.")
            else raw_k
        )
        v = raw_v
        if "conv1d.weight" in mk and v.shape[-1] != 1:
            v = mx.moveaxis(v, 2, 1)
        v_f32 = v.astype(mx.float32)
        if any(mk.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
            v_f32 = v_f32 + 1.0
        mlx_f32_weights[mk] = v_f32
    f32_pass = run_oracle_pass(mlx_f32_weights)

    fixture = {
        **f32_pass,
        "bf16_decode_tokens": bf16_pass["decode_tokens"],
    }
    (out_dir / "oracle.json").write_text(json.dumps(fixture))
    print(f"Wrote tiny Qwen3.5 checkpoint & oracle to {out_dir}")
    print(f"  prompt={f32_pass['prompt']} -> f32_tokens={f32_pass['decode_tokens']} bf16_tokens={bf16_pass['decode_tokens']}")


def _kl_nats(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p_shift = p - np.max(p)
    q_shift = q - np.max(q)
    lp = p_shift - np.log(np.sum(np.exp(p_shift)))
    lq = q_shift - np.log(np.sum(np.exp(q_shift)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def _tiny_quant_base_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForCausalLM"],
        "attention_bias": False,
        "attn_output_gate": True,
        "dtype": "bfloat16",
        "eos_token_id": [254, 255],
        "full_attention_interval": 4,
        "head_dim": 64,
        "hidden_size": 128,
        "intermediate_size": 256,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 64,
        "max_position_embeddings": 1024,
        "model_type": "qwen3_5_text",
        "num_attention_heads": 4,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [4, 2, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "vocab_size": 256,
    }


def _build_deterministic_base_weights(model: Qwen35TextModel, seed: int = 2026) -> dict[str, mx.array]:
    """Build deterministic MLX-layout BF16/F32 weights for `Qwen35TextModel`.

    Matches `mlx_vlm.convert` output for `qwen3_5_text`:
    - `language_model.model.*` and `language_model.lm_head.*` keys
    - RMSNorm weights already shifted by `+1.0` (effective scale around 1.0)
    - `conv1d.weight` in MLX `[C, K, 1]` BF16 layout
    - `A_log` and `linear_attn.norm.weight` in F32
    """
    from mlx.utils import tree_flatten

    np_rng = np.random.default_rng(seed)
    flat = dict(tree_flatten(model.parameters()))
    weights: dict[str, mx.array] = {}

    for key, arr in sorted(flat.items()):
        shape = tuple(arr.shape)
        if key.endswith(".A_log"):
            vals = np_rng.uniform(-1.0, 0.5, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.float32)
        elif key.endswith(".linear_attn.norm.weight"):
            vals = np_rng.uniform(0.7, 1.3, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.float32)
        elif key.endswith(".dt_bias"):
            vals = np_rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif key.endswith(".conv1d.weight"):
            vals = np_rng.normal(0.0, 0.25, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)
        elif any(key.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
            vals = np_rng.normal(0.0, 0.15, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16) + mx.array(1.0, dtype=mx.bfloat16)
        else:
            vals = np_rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            weights[key] = mx.array(vals, dtype=mx.bfloat16)

    mx.eval(*weights.values())
    return weights


def _mixed_4_8_predicate(path: str, module: nn.Module):
    """Per-layer `mixed_4_8` predicate adapted to our 4-layer tiny Qwen3.5.

    Quantizes `embed_tokens`, `lm_head`, and `v_proj`/`down_proj` on edge layers
    `0` and `3` at 8-bit (`g=64`, affine), and all other quantizable linears at
    the top-level default 4-bit (`g=64`, affine).
    """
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

    if layer_idx in (0, 3) and ("v_proj" in path or "down_proj" in path):
        return {"group_size": 64, "bits": 8}

    return True


def _embed_f32(model: Qwen35TextModel, token_ids: mx.array) -> mx.array:
    emb = model.language_model.model.embed_tokens
    if isinstance(emb, nn.QuantizedEmbedding):
        biases = emb.get("biases")
        return mx.dequantize(
            emb.weight[token_ids],
            scales=emb.scales[token_ids],
            biases=biases[token_ids] if biases is not None else None,
            group_size=emb.group_size,
            bits=emb.bits,
            mode=emb.mode,
            dtype=mx.float32,
        )
    return emb(token_ids).astype(mx.float32)


def _run_text_model_oracle_pass(
    model: Qwen35TextModel,
    prompt: list[int],
    *,
    force_f32_embeds: bool = False,
) -> dict:
    cache = model.make_cache()
    inp = mx.array([prompt], dtype=mx.int32)
    if force_f32_embeds:
        embed_out = _embed_f32(model, inp)
        out = model(
            inp,
            inputs_embeds=embed_out,
            cache=cache,
            capture_layer_ids=[0, 1, 2, 3],
            return_hidden=True,
        )
    else:
        embed_out = model.language_model.model.embed_tokens(inp)
        out = model(
            inp,
            cache=cache,
            capture_layer_ids=[0, 1, 2, 3],
            return_hidden=True,
        )
    mx.eval(embed_out, out.logits, *out.hidden_states)

    prefill_logits = out.logits[0].astype(mx.float32).tolist()
    next_tok = int(mx.argmax(out.logits[0, -1], axis=-1).item())

    decode_tokens = [next_tok]
    decode_logits = []
    cur = next_tok
    for _ in range(4):
        step_inp = mx.array([[cur]], dtype=mx.int32)
        if force_f32_embeds:
            step_emb = _embed_f32(model, step_inp)
            step_out = model(step_inp, inputs_embeds=step_emb, cache=cache)
        else:
            step_out = model(step_inp, cache=cache)
        mx.eval(step_out.logits)
        step_l = step_out.logits[0, 0].astype(mx.float32)
        decode_logits.append(step_l.tolist())
        cur = int(mx.argmax(step_l, axis=-1).item())
        decode_tokens.append(cur)

    return {
        "prompt": prompt,
        "embed_out": embed_out[0].astype(mx.float32).tolist(),
        "layer_outs": [h[0].astype(mx.float32).tolist() for h in out.hidden_states[:4]],
        "final_norm_out": out.hidden_states[4][0].astype(mx.float32).tolist(),
        "prefill_logits": prefill_logits,
        "decode_tokens": decode_tokens,
        "decode_logits": decode_logits,
    }


def _dequantize_model_to_f32(
    quant_model: Qwen35TextModel, base_cfg: dict
) -> Qwen35TextModel:
    """Build an exact dense F32 reference model from a quantized `Qwen35TextModel`."""
    from mlx.utils import tree_flatten

    dense = Qwen35TextModel(Qwen35TextModelConfig.from_dict(dict(base_cfg)))
    dense_weights: dict[str, mx.array] = {}
    for name, mod in quant_model.named_modules():
        if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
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

    for key, val in tree_flatten(quant_model.parameters()):
        if key.endswith(".scales") or key.endswith(".biases"):
            continue
        if key not in dense_weights:
            dense_weights[key] = val.astype(mx.float32)

    mx.eval(*dense_weights.values())
    dense.load_weights(list(dense_weights.items()), strict=True)
    dense.eval()
    mx.eval(dense.parameters())
    return dense


def dump_tiny_quant(out_root: Path) -> None:
    """Generate all 6 M2 MLX quantized tiny Qwen3.5 fixtures."""
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load_model

    out_root.mkdir(parents=True, exist_ok=True)
    base_cfg = _tiny_quant_base_config()
    prompt = [3, 17, 42, 7, 191, 12]

    # Build the exact same deterministic BF16/F32 base weights once for all 6 variants.
    proto = Qwen35TextModel(Qwen35TextModelConfig.from_dict(dict(base_cfg)))
    base_weights = _build_deterministic_base_weights(proto, seed=2026)

    variants = [
        ("affine4_g64", "affine", 4, 64, None),
        ("affine6_g64", "affine", 6, 64, None),
        ("affine8_g64", "affine", 8, 64, None),
        ("mixed_4_8", "affine", 4, 64, _mixed_4_8_predicate),
        ("mxfp8_g32", "mxfp8", 8, 32, None),
        ("nvfp4_g16", "nvfp4", 4, 16, None),
    ]

    print(f"Generating 6 MLX {mx.__version__} quantized tiny Qwen3.5 fixtures in {out_root}")
    for variant_name, mode, bits, group_size, predicate in variants:
        variant_dir = out_root / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)

        # 1. Instantiate fresh model, load exact base weights, and quantize via MLX.
        model = Qwen35TextModel(Qwen35TextModelConfig.from_dict(dict(base_cfg)))
        model.load_weights(list(base_weights.items()), strict=True)
        mx.eval(model.parameters())

        model, qcfg = quantize_model(
            model,
            dict(base_cfg),
            group_size=group_size,
            bits=bits,
            mode=mode,
            quant_predicate=predicate,
        )
        model.eval()
        mx.eval(model.parameters())
        bpw = float(compute_bits_per_weight(model))

        # 2. Save exact MLX `config.json` and `model.safetensors` (`{"format": "mlx"}`).
        sorted_cfg = dict(sorted(qcfg.items()))
        (variant_dir / "config.json").write_text(json.dumps(sorted_cfg, indent=2) + "\n")

        saved_weights = dict(tree_flatten(model.parameters()))
        mx.eval(*saved_weights.values())
        mx.save_safetensors(
            str(variant_dir / "model.safetensors"),
            saved_weights,
            metadata={"format": "mlx"},
        )

        # 3. Verify roundtrip reload through real `mlx_vlm.utils.load_model`!
        in_mem_bf16 = _run_text_model_oracle_pass(model, prompt, force_f32_embeds=False)
        reloaded = load_model(variant_dir, lazy=False)
        reloaded_bf16 = _run_text_model_oracle_pass(reloaded, prompt, force_f32_embeds=False)
        reload_err = float(
            np.max(
                np.abs(
                    np.array(in_mem_bf16["prefill_logits"], dtype=np.float32)
                    - np.array(reloaded_bf16["prefill_logits"], dtype=np.float32)
                )
            )
        )
        if reload_err != 0.0 or in_mem_bf16["decode_tokens"] != reloaded_bf16["decode_tokens"]:
            raise RuntimeError(
                f"{variant_name}: mlx_vlm.load_model roundtrip mismatch: "
                f"max_err={reload_err}, in_mem={in_mem_bf16['decode_tokens']}, "
                f"reloaded={reloaded_bf16['decode_tokens']}"
            )

        # 4. Run exact F32-activation quantized pass via real `mx.quantized_matmul` on
        #    the exact saved quantized weights (matching Merlin's F32-activation contract),
        #    and cross-check against pure dense F32 dequantization.
        qf32_model = load_model(variant_dir, lazy=False)
        qf32_weights = [
            (k, v.astype(mx.float32) if v.dtype == mx.bfloat16 else v)
            for k, v in tree_flatten(qf32_model.parameters())
        ]
        qf32_model.load_weights(qf32_weights, strict=True)
        qf32_model.eval()
        mx.eval(qf32_model.parameters())
        qf32_pass = _run_text_model_oracle_pass(qf32_model, prompt, force_f32_embeds=True)

        df32_model = _dequantize_model_to_f32(reloaded, base_cfg)
        df32_pass = _run_text_model_oracle_pass(df32_model, prompt, force_f32_embeds=False)

        qf32_vs_df32_kl = max(
            [
                _kl_nats(np.array(a), np.array(b))
                for a, b in zip(df32_pass["prefill_logits"], qf32_pass["prefill_logits"])
            ]
            + [
                _kl_nats(np.array(a), np.array(b))
                for a, b in zip(df32_pass["decode_logits"], qf32_pass["decode_logits"])
            ]
        )
        if qf32_vs_df32_kl >= 1e-8 or qf32_pass["decode_tokens"] != df32_pass["decode_tokens"]:
            raise RuntimeError(
                f"{variant_name}: quantized-F32 vs dequantized-F32 mismatch: "
                f"max_KL={qf32_vs_df32_kl:.3e}, qf32={qf32_pass['decode_tokens']}, "
                f"df32={df32_pass['decode_tokens']}"
            )

        bf16_vs_qf32_kl = max(
            _kl_nats(np.array(a), np.array(b))
            for a, b in zip(qf32_pass["prefill_logits"], reloaded_bf16["prefill_logits"])
        )

        fixture = {
            "variant": variant_name,
            "mlx_version": mx.__version__,
            "bits_per_weight": round(bpw, 4),
            "quantization": sorted_cfg["quantization"],
            **qf32_pass,
            "bf16_prefill_logits": reloaded_bf16["prefill_logits"],
            "bf16_decode_tokens": reloaded_bf16["decode_tokens"],
            "bf16_decode_logits": reloaded_bf16["decode_logits"],
            "qf32_vs_df32_max_kl": qf32_vs_df32_kl,
            "bf16_vs_qf32_max_kl": bf16_vs_qf32_kl,
        }
        (variant_dir / "oracle.json").write_text(json.dumps(fixture))

        print(
            f"  {variant_name:12s}: bpw={bpw:.3f}  "
            f"f32_toks={qf32_pass['decode_tokens']}  bf16_toks={reloaded_bf16['decode_tokens']}  "
            f"qf32_vs_df32_KL={qf32_vs_df32_kl:.2e}  bf16_vs_qf32_KL={bf16_vs_qf32_kl:.2e}"
        )


def dump_real_qwen35_4b(out_path: Path, max_gen: int = 256) -> None:
    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*"
            )
        )
    )
    if not snaps:
        raise SystemExit("Qwen/Qwen3.5-4B snapshot not found in HF cache")
    model_dir = Path(snaps[-1])
    print(f"Loading {model_dir} via mlx-vlm...")

    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    model = load_model(model_dir, lazy=False)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    lm = model.language_model
    print(f"Loaded Qwen3.5-4B in {time.perf_counter() - t0:.2f}s")

    # Build a clean text prompt (no thinking) using the model's real chat template.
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
    print(f"Prompt length: {len(prompt_ids)} tokens")

    cache = lm.make_cache()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    t_prefill = time.perf_counter()
    out = lm(inp, cache=cache, capture_layer_ids=[0, 3], return_hidden=True)
    mx.eval(out.logits, *out.hidden_states)
    prefill_ms = (time.perf_counter() - t_prefill) * 1e3
    print(f"Prefill {len(prompt_ids)} tok: {prefill_ms:.1f} ms")

    # Record per-position teacher-forced top-128 logits + exact logsumexp + target logprob.
    logits_f32 = out.logits[0].astype(mx.float32)  # [L, V]
    lse = mx.logsumexp(logits_f32, axis=-1)  # [L]
    mx.eval(logits_f32, lse)

    top_k = 128
    positions = []
    logits_np = np.array(logits_f32)
    lse_np = np.array(lse)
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

    # Layer activation slices (last token, first 64 dims) for layer-by-layer debugging.
    layer0_last = out.hidden_states[0][0, -1, :64].astype(mx.float32).tolist()
    layer3_last = out.hidden_states[1][0, -1, :64].astype(mx.float32).tolist()
    final_norm_last = out.hidden_states[2][0, -1, :64].astype(mx.float32).tolist()

    # Greedy decode `max_gen` tokens and time mlx-vlm BF16 decode tok/s.
    first_tok = int(np.argmax(logits_np[-1]))
    generated = [first_tok]
    cur = first_tok
    t_dec0 = time.perf_counter()
    for _ in range(max_gen - 1):
        step_out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(step_out.logits[0, 0], axis=-1).item())
        generated.append(tok)
        cur = tok
    decode_s = time.perf_counter() - t_dec0
    decode_tok_s = (max_gen - 1) / decode_s
    print(f"mlx-vlm Qwen3.5-4B BF16 greedy decode: {decode_tok_s:.2f} tok/s ({max_gen} tok)")
    print(f"Preview: {tokenizer.decode(generated[:64])!r}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_dir": str(model_dir),
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "prefill_ms": prefill_ms,
        "mlx_vlm_decode_tok_s": decode_tok_s,
        "layer0_last_64": layer0_last,
        "layer3_last_64": layer3_last,
        "final_norm_last_64": final_norm_last,
        "positions": positions,
        "greedy_tokens": generated,
        "greedy_text": tokenizer.decode(generated),
    }
    out_path.write_text(json.dumps(payload))
    print(f"Wrote real Qwen3.5-4B oracle to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["tiny", "tiny-quant", "qwen35-4b", "all"])
    parser.add_argument("--out-dir", default="target/oracle")
    parser.add_argument("--max-gen", type=int, default=256)
    args = parser.parse_args()

    base = Path(args.out_dir)
    if args.mode in ("tiny", "all"):
        dump_tiny(base / "tiny_qwen35")
    if args.mode in ("tiny-quant", "all"):
        dump_tiny_quant(base / "tiny_qwen35_quant")
    if args.mode in ("qwen35-4b", "all"):
        dump_real_qwen35_4b(base / "qwen35_4b_oracle.json", max_gen=args.max_gen)


if __name__ == "__main__":
    main()
