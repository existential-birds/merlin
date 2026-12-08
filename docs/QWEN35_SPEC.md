# Qwen3.5 (`Qwen3.5-9B` / `Qwen3.5-4B`) Ground-Truth Spec (Milestone 1 Target)

Verified directly from `Qwen3.5` text-backbone safetensors (`config.json`,
`model.safetensors` header, `generation_config.json`, `tokenizer_config.json`,
`chat_template.jinja`) and the `mlx-vlm` numerical oracle
(`mlx_vlm/models/qwen3_5/language.py`).

## 1. Checkpoint Geometry (`Qwen/Qwen3.5-9B` Reference)

- **Model type:** `qwen3_5_text` (`architectures: ["Qwen3_5ForCausalLM"]`), base `Qwen/Qwen3.5-9B`
- **Weights:** Single `model.safetensors`, **17.9076 GB** (`8,953,803,264` params, 427 tensors, all BF16).
  - 426 tensors use prefix `model.language_model.*`; `lm_head.weight` has no prefix.
  - Zero vision tensors and zero MTP tensors (despite `mtp_num_hidden_layers: 1` lingering in `config.json`).
  - `merlin-weights` normalizes all keys to canonical `embed_tokens.*`, `layers.{i}.*`, `norm.*`, `lm_head.*`.
- **Dimensions:**
  - `vocab_size = 248320`, `tie_word_embeddings = false`
  - `hidden_size = 4096`, `intermediate_size = 12288`, `hidden_act = "silu"`
  - `num_hidden_layers = 32` (`full_attention_interval = 4`):
    - **24 `linear_attention` layers** (indices `0,1,2, 4,5,6, ..., 28,29,30`)
    - **8 `full_attention` layers** (indices `3, 7, 11, 15, 19, 23, 27, 31`)
  - `rms_norm_eps = 1e-6`, `max_position_embeddings = 262144`
- **Component byte breakdown (BF16):**
  - `mlp`: `9.6637 GB` (`53.96%`)
  - `linear_attn`: `3.2354 GB` (`18.07%`)
  - `lm_head`: `2.0342 GB` (`11.36%`)
  - `embed_tokens`: `2.0342 GB` (`11.36%`, row-gathered only — keep zero-copy `mmap`)
  - `self_attn`: `0.9395 GB` (`5.25%`)
  - `norms_other`: `0.0005 GB`
  - **Decode-read total (excl. `embed_tokens`):** `15.8734 GB` → **`27.7 tok/s` @ 0K / `27.5 tok/s` @ 4K** at `440 GB/s`.

## 2. Subtle Numerical Contracts (Watch-Outs Verified Against Oracle)

1. **Zero-centered RMSNorm (`1.0 + w`) applies ONLY to these 5 weights:**
   - `layers.{i}.input_layernorm.weight` `[4096]`
   - `layers.{i}.post_attention_layernorm.weight` `[4096]`
   - `norm.weight` `[4096]`
   - `layers.{i}.self_attn.q_norm.weight` `[256]`
   - `layers.{i}.self_attn.k_norm.weight` `[256]`
   - **NOT** `layers.{i}.linear_attn.norm.weight` `[128]`! That uses standard `* w` inside `Qwen3_5RMSNormGated`.
2. **Full Attention (`layers.{3,7,11,15,19,23,27,31}`):**
   - `num_attention_heads = 16`, `num_key_value_heads = 4`, `head_dim = 256`, `attn_output_gate = true`, `attention_bias = false`.
   - **`q_proj` is interleaved per head!** Shape `[8192, 4096]` = `16 × (256 + 256)`.
     Reshape `[B, L, 16, 512]`, split last axis in half → `q: [B, L, 16, 256]`, `gate: [B, L, 16, 256]`.
   - Apply zero-centered `q_norm` (`[256]`) to `q`, `k_norm` (`[256]`) to `k`.
   - **Partial RoPE:** `partial_rotary_factor = 0.25` → rotate ONLY the first **64 dims** of each 256-dim head (`rope_theta = 10_000_000`, `rope_type = "default"`). For text-only inputs (`mrope_section = [11, 11, 10]`, `mrope_interleaved = true`), all 3 MRoPE axes carry identical 1D positions `0..L-1`, which collapses cleanly to standard 1D RoPE over those 64 dims.
   - SDPA scale = `1 / sqrt(256) = 0.0625`.
   - Output gating: `o_proj(attn_out.reshape(B, L, 4096) * sigmoid(gate.reshape(B, L, 4096)))`.
   - KV cache per token (8 layers × 2 × 4 × 256 × 2 B BF16) = **`32,768 B` (`32 KiB/tok`)**.
3. **Gated DeltaNet (`24` `linear_attention` layers):**
   - `Hk = 16`, `Hv = 32`, `Dk = 128`, `Dv = 128`, `conv_kernel = 4`, `key_dim = 2048`, `value_dim = 4096`, `conv_dim = 8192`.
   - Projections (all no-bias):
     - `in_proj_qkv`: `[8192, 4096]`
     - `in_proj_z`: `[4096, 4096]` → reshape `[B, S, 32, 128]`
     - `in_proj_a`: `[32, 4096]`
     - `in_proj_b`: `[32, 4096]`
     - `A_log`: `[32]`, `dt_bias`: `[32]`
     - `conv1d.weight`: `[8192, 1, 4]` (PyTorch depthwise `[C, 1, K]`)
   - **Causal depthwise conv1d + SiLU:** concatenate 3-step rolling `conv_state: [B, 3, 8192]` with `mixed_qkv: [B, S, 8192]`, update rolling state to last 3 steps, apply depthwise conv1d (`fp32` accum), apply `silu`, split `[2048, 2048, 4096]` into `q [Hk, Dk]`, `k [Hk, Dk]`, `v [Hv, Dv]`.
   - **L2 QK normalization:**
     - `k = k / sqrt(sum(k^2) + 1e-6)`
     - `q = (Dk^-0.5) * q / sqrt(sum(q^2) + 1e-6)`
   - **Recurrent update (`mamba_ssm_dtype = float32`; state `[Hv=32, Dv=128, Dk=128]`):**
     - Head mapping: `hk = hv / (Hv / Hk) = hv / 2`.
     - Decay gate: `g = exp(-exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv]))` (computed in `fp32`).
     - Update gate: `beta = sigmoid(b[hv])`.
     - For each token `t` and `(hv, dv)`:
       1. `state[hv, dv, :] *= g`
       2. `kv_mem = dot(state[hv, dv, :], k[hk, :])`
       3. `delta = (v[hv, dv] - kv_mem) * beta`
       4. `state[hv, dv, :] += k[hk, :] * delta`
       5. `y[hv, dv] = dot(state[hv, dv, :], q[hk, :])`
     - State footprint across all 24 layers: `50.3 MB` in `fp32` (`25.2 MB` in `fp16`, fits in M4 Max's `48 MB` SLC).
   - **Gated RMSNorm (`linear_attn.norm.weight`, NO `+1.0` offset):**
     - `out = rms_norm(y, w, eps=1e-6) * silu(z)` (computed in `fp32`, cast back).
   - Final projection: `out_proj(out.reshape(B, S, 4096))`.
4. **SwiGLU MLP (all 32 layers):**
   - `down_proj(silu(gate_proj(x)) * up_proj(x))` (`4096 -> 12288 -> 4096`, no bias).
5. **Tokenizer, Chat Template & Sampling (`Qwen3.5`):**
   - `eos_token_id = [248046, 248044]` (`<|im_end|>`, `<|endoftext|>`).
   - `chat_template.jinja` defaults to `<think>\n` **ON** unless `enable_thinking = false` is passed, which emits `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
   - Typical stochastic sampling preset: `temperature = 0.9` (or `1.0`), `top_p = 1.0`, `min_p = 0.05`, `repetition_penalty = 1.02`, `enable_thinking = false`.
