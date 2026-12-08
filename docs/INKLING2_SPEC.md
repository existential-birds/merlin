# Inkling-2-Mini (`existentialbirds/Inkling-2-Mini-mlx-vlm-4bit`) Ground-Truth Spec (Milestone 3 Target)

Verified directly from `existentialbirds/Inkling-2-Mini-mlx-vlm-4bit` @ `3d000db129f97afb3a169749a40a8ee3354c7eb2`
(`config.json`, `hf_quant_config.json`, `model.safetensors.index.json`, all 4 safetensors shard headers,
`generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`) and the local `mlx-vlm` reference
implementation (`../mlx-vlm` branch `perf/inkling2-serving`, commit `f871d0b7`:
`mlx_vlm/models/inkling2/{config,language,inkling2,grouped_experts,kernels}.py` and
`mlx_vlm/quantization/nvfp4.py`).

## 1. Checkpoint Geometry & Byte Accounting

- **Model type:** `inkling2_loop` (`architectures: ["Inkling2LoopForConditionalGeneration"]`),
  `text_config.model_type = "inkling2_loop_text"`.
- **Shards & text-only stripping:** 4 safetensors shards (`format = "mlx"`), `1,627` tensors (`17.2657 GB` total):
  - **`language_model.*` (kept):** `1,205` tensors, **`16.6292 GB`** stored (`15.487 GiB`).
  - **`vision_tower.*` (stripped at load time):** `422` tensors, `0.6365 GB` skipped.
  - Zero `mtp.*` tensors in the 4-bit MLX checkpoint (`mtp_config` remains in `config.json` and is ignored).
  - `merlin-weights` normalizes all `language_model.model.*` / `language_model.*` keys into canonical
    `embed_tokens.*`, `embed_norm.weight`, `layers.{0..23}.*`, `message_queries`, `final_input.query`,
    `norm.weight`, `lm_head.*`.
- **Core dimensions:**
  - `hidden_size = 2304` (`D`), `intermediate_size = 1152` (`I`)
  - `vocab_size = 201024` (padded matrix rows), `unpadded_vocab_size = 200058` (logits truncated to `[0..200058)`)
  - `num_hidden_layers = 24` distinct layers (`0..23`)
  - `loop_config = { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false }`:
    - Execution schedule `layer_indices` has **48 layer visits per token**:
      - Prelude (`6` visits): `0, 1, 2, 3, 4, 5`
      - Core pass 0 (`12` visits, `bank = None`): `6..17`
      - Core pass 1 (`12` visits, `bank` from pass 0): `6..17`
      - Core pass 2 (`12` visits, `bank` from pass 1): `6..17`
      - Coda (`6` visits, `messages = None`): `18, 19, 20, 21, 22, 23`
    - **Each of the 48 visits owns an independent KV cache and 4 independent short-conv caches**
      (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`).
  - `n_layers_per_attn_res_block = 6` -> block boundary layers are `layer_idx % 6 == 0` (`0, 6, 12, 18`).
  - Attention geometry (`num_attention_heads = 24`, `num_key_value_heads = 8`, `head_dim = 128`, GQA ratio `3:1`,
    `d_rel = 16`, `rel_extent = 1024`, `sconv_kernel_size = 4`):
    - **20 sliding-window layers** (`local_layer_ids = {0..4, 6..10, 12..16, 18..22}`, **40 visits / tok**):
      `sliding_window_size = 1024`, static `ShortConvolution` on K/V (`divisor = sqrt(5)`).
    - **4 full global-attention layers** (`{5, 11, 17, 23}`, **8 visits / tok**):
      unbounded causal context, `DynamicShortConvolution` on K/V (`divisor = sqrt(9) = 3.0`),
      log-length query scaling (`log_scaling_n_floor = 8192`, `log_scaling_alpha = 0.1`).
  - MoE geometry: `n_routed_experts = 128`, `num_experts_per_tok = 8`, `n_shared_experts = 0`,
    `route_scale = 8.0`, `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`.
  - Norms & caps: `rms_norm_eps = 1e-6`, `qk_l2_clip_threshold = 22.627416997969522` (`16 * sqrt(2)`),
    `rel_l2_clip_threshold = 8.0`, `attn_res_normalize_values = true`, `use_value_norm_no_gamma = true`,
    `final_logit_softcapping = 30.0`.

### Quantization Layout (Mixed `NVFP4` + `MXFP8` + `Affine-4` + `BF16`/`F32`)

| Module Group | Format | Storage Dtypes | Count |
| --- | --- | --- | ---: |
| `embed_tokens`, `lm_head` | MLX `affine` (`4-bit, g=64`) | `weight: U32`, `scales/biases: BF16` | 2 |
| `layers.{0..23}.self_attn.{q,k,v,r,o,gate,sink}_proj` | MLX `affine` (`4-bit, g=64`) | `weight: U32`, `scales/biases: BF16` | 168 |
| `layers.{5,11,17,23}.self_attn.{k,v}_sconv.weight_proj` | MLX `affine` (`4-bit, g=64`) | `weight: U32`, `scales/biases: BF16` | 8 |
| `layers.{0..19}.mlp.switch_mlp.{gate,up,down}_proj` | MLX `nvfp4` (`4-bit, g=16`) + outer `weight_scale_2` | `weight: U32`, `scales: U8`, `weight_scale_2: F32 [128]` | 60 |
| `layers.{20..23}.mlp.switch_mlp.{gate,up,down}_proj` | MLX `mxfp8` (`8-bit, g=32`) | `weight: U32`, `scales: U8` (no `weight_scale_2`) | 12 |
| `layers.{6..17}.controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` | Dense `BF16` | `BF16` (`[64, 4608]`, `[2304, 64]`, `[2304, 64]`) | 144 |
| `layers.{0..23}.mlp.gate_weight` | Dense `BF16` | `BF16 [128, 2304]` | 24 |
| `*.{attention_input,mlp_input,final_input}.query`, `message_queries`, `e_score_correction_bias` | Dense `F32` | `F32` | 73 |
| Norms, `q_scale`, `rel_scale`, `rel_proj`, conv weights (`conv.weight` `[C, 4, 1]`, `static_weight` `[4, 1024]`) | Dense `BF16` | `BF16` | 212 |

### Exact Stored vs. Per-Token Active Decode-Read Byte Budget (`c1`)

| Component | Stored (GB) | Active / tok (GB) | BF16-Equiv / tok (GB) | Notes |
| --- | ---: | ---: | ---: | --- |
| `moe_experts` | `15.6705` | `1.8394` | `6.1153` | `8 / 128` routed experts × 48 visits (`20` NVFP4 + `4` MXFP8 layers) |
| `self_attn` | `0.3647` | `0.7294` | `2.5840` | All 48 visits (`affine-4bit-g64`; `q/r/gate/sink/k/v/o` + full-layer `k/v_sconv.weight_proj`) |
| `lm_head` | `0.2605` | `0.2593` | `0.9219` | `unpadded_vocab_size = 200058` rows scanned (`affine-4bit-g64`) |
| `controllers` | `0.0566` | `0.1132` | `0.1132` | Active on passes 1 & 2 only (2 visits × 12 layers × 4 controllers, BF16) |
| `moe_router` | `0.0142` | `0.0283` | `0.0283` | `BF16 [128, 2304]` + `F32 [128]` bias × 48 visits |
| `norms_conv_res` | `0.0021` | `0.0042` | `0.0050` | Norms, sconv taps, `q_scale`/`rel_scale`/`rel_proj`, AttentionResidual queries, `message_queries` |
| `embed_tokens` | `0.2605` | `0.0000` | `0.0000` | 1 row gathered per decode step (`1,296 B`) |
| **TOTAL (0K ctx)** | **`16.6292`** | **`2.9739`** | **`9.7677`** | **Roofline: `183.6 tok/s` @ `546.1 GB/s`, `168.1 tok/s` @ `500 GB/s`, `148.0 tok/s` @ `440 GB/s`** |

*Accounting note:* `merlin-weights` reports `2.9739 GB` active physical decode bytes per token (summing every active tensor, including `~2.0 MB` of F32 `AttentionResidual`/`message_queries` vectors, `e_score_correction_bias`, per-expert `weight_scale_2`, and global `embed_norm`/`norm.weight`). `Inkling2MetalModel::physical_decode_bytes` sums the weight-slab projection/router/controller/norm/conv/scale bytes (`2.9719 GB`, a `0.07%` difference) and `9.7677 GB` BF16-equiv (`9.77 GB`).

- **KV + Conv cache memory (BF16 KV, F32 conv):**
  - 40 sliding visits (`window = 1024`): `160 KiB/tok` up to 1024 tokens, **capped at `167.8 MB`** (`<= 335.5 MB` with power-of-2 ring capacity `2048`).
  - 8 full-attention visits: **`32 KiB/tok`** (`256 MiB` @ 8K ctx).
  - 48 × 4 short-conv rolling states (`3` steps, F32): **`3.83 MB` fixed**.
  - Expected peak `phys_footprint` (`SharedSingleSlab`, `max_seq = 8192`): **`~16.0 GiB`** (well below `36 GiB` cap).

---

## 2. Canonical Tensor Schema (Per Layer)

All RMSNorm weights in Inkling-2 use **standard `* w`** scaling (NO `+1.0` zero-centered offset!).

- **Global tensors:**
  - `embed_tokens.{weight,scales,biases}`: `[201024, 288]` U32, `[201024, 36]` BF16, `[201024, 36]` BF16
  - `embed_norm.weight`: `[2304]` BF16
  - `message_queries`: `[12, 4, 2304]` F32 (indices `0=attn, 1=k, 2=v, 3=mlp`)
  - `final_input.query`: `[2304]` F32
  - `norm.weight`: `[2304]` BF16
  - `lm_head.{weight,scales,biases}`: `[201024, 288]` U32, `[201024, 36]` BF16, `[201024, 36]` BF16
- **Every layer `i ∈ 0..23`:**
  - `layers.{i}.mlp_input.query`: `[2304]` F32
  - `layers.{i}.post_attention_layernorm.weight`: `[2304]` BF16
  - `layers.{i}.attn_sconv.conv.weight`: `[2304, 4, 1]` BF16
  - `layers.{i}.mlp_sconv.conv.weight`: `[2304, 4, 1]` BF16
  - `layers.{i}.self_attn.{q_proj,k_proj,v_proj,r_proj,o_proj,gate_proj,sink_proj}.{weight,scales,biases}` (`affine-4bit-g64`):
    - `q_proj`: `[3072, 2304]`, `k_proj`: `[1024, 2304]`, `v_proj`: `[1024, 2304]`, `r_proj`: `[384, 2304]`,
      `gate_proj`: `[3072, 2304]`, `sink_proj`: `[24, 2304]`, `o_proj`: `[2304, 3072]`
  - `layers.{i}.self_attn.q_scale`: `[24, 128]` BF16
  - `layers.{i}.self_attn.rel_scale`: `[24, 16]` BF16
  - `layers.{i}.self_attn.rel_proj`: `[16, 1024]` BF16
  - `layers.{i}.mlp.gate_weight`: `[128, 2304]` BF16
  - `layers.{i}.mlp.e_score_correction_bias`: `[128]` F32
  - `layers.{i}.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.{weight,scales}` (+ `weight_scale_2: F32 [128]` on layers `0..19` NVFP4; absent on layers `20..23` MXFP8):
    - `gate_proj` / `up_proj`: `[128, 1152, 2304]` logical (`U32 [128, 1152, 288]` NVFP4 or `[128, 1152, 576]` MXFP8)
    - `down_proj`: `[128, 2304, 1152]` logical (`U32 [128, 2304, 144]` NVFP4 or `[128, 2304, 288]` MXFP8)
- **Layer-type conditional tensors:**
  - `i > 0`: `layers.{i}.attention_input.query` (`F32 [2304]` if sliding, `F32 [3, 2304]` if full attention). Absent on `i == 0`.
  - Sliding layers (`i ∈ local_layer_ids`):
    - `layers.{i}.input_layernorm.weight`: `[2304]` BF16
    - `layers.{i}.self_attn.{k,v}_sconv.conv.weight`: `[1024, 4, 1]` BF16
  - Full-attention layers (`i ∈ {5, 11, 17, 23}`):
    - `layers.{i}.{q,k,v}_input_layernorm.weight`: `[2304]` BF16
    - `layers.{i}.self_attn.{k,v}_sconv.static_weight`: `[4, 1024]` BF16
    - `layers.{i}.self_attn.{k,v}_sconv.weight_proj.{weight,scales,biases}`: `[32, 2304]` (`affine-4bit-g64`)
  - Loop core layers (`6 <= i < 18`):
    - `layers.{i}.controllers.{attn,k,v,mlp}.down_weight`: `[64, 4608]` BF16
    - `layers.{i}.controllers.{attn,k,v,mlp}.forget_weight`: `[2304, 64]` BF16
    - `layers.{i}.controllers.{attn,k,v,mlp}.gain_weight`: `[2304, 64]` BF16

---

## 3. Exact Mathematical Equations & Watch-Outs

All intermediate activations, norms, reductions, and convolutions accumulate in `f32` (and `f64` in `CpuRefBackend`).

### 3.1 Embedding
$$x^{(0)} = \mathrm{RMSNorm}\!\left(E[\text{tok}],\; w_{\text{embed\_norm}},\; \varepsilon\right), \quad \mathrm{RMSNorm}(v, w, \varepsilon) = \frac{v}{\sqrt{\frac{1}{D}\sum_d v_d^2 + \varepsilon}} \odot w$$

Weight-free RMSNorm (used in AttentionResidual, MessageController, bank normalization, and value norm):
$$\mathrm{RMSNorm}_0(v, \varepsilon) = \frac{v}{\sqrt{\frac{1}{D}\sum_d v_d^2 + \varepsilon}}$$

### 3.2 AttentionResidual (`attention_input`, `mlp_input`, `final_input`)
Given completed block list $B = [b_0, \dots, b_{m-1}]$ and current partial block $p$, stack $S = [b_0, \dots, b_{m-1}, p] \in \mathbb{R}^{(m+1) \times D}$ and query matrix $Q \in \mathbb{R}^{n_q \times D}$ ($n_q = 1$ or $3$):
$$K_s = \mathrm{RMSNorm}_0(S_s, 10^{-6}), \qquad \alpha_{q, s} = \mathrm{softmax}_s\!\left(\frac{\langle K_s, Q_q \rangle}{\sqrt{D}}\right)$$
$$\mathrm{AttnRes}(B, p; Q)_q = \sum_{s=0}^{m} \alpha_{q, s} \cdot \begin{cases} K_s & \text{if } \texttt{attn\_res\_normalize\_values} \\ S_s & \text{otherwise} \end{cases}$$

### 3.3 3-Pass `LoopCore` & Bank Mixing
Maintain `blocks = []` and `bank = None`. Walk `(visit, i)` over `layer_indices` (`len = 48`):
1. When `i == core_start` (`6`):
   - If `visit == core_start` (entering pass 0): snapshot `prelude = x`, `prelude_blocks = blocks.clone()`.
   - Else (entering pass 1 at `visit == 18`, or pass 2 at `visit == 30`):
     - Collect completed core blocks (skipping the prelude partial appended at `core_start`) plus final core partial `x`:
       $$U = \left[\text{blocks}[\text{len}(\text{prelude\_blocks}) + 1], \dots, \text{blocks}[-1],\; x\right]$$
       (For Inkling-2-Mini: 2 vectors, the outputs of layer 11 and layer 17 from the preceding pass.)
     - Normalize bank: $\text{bank}_s = \mathrm{RMSNorm}_0(U_s, 10^{-6})$.
     - Reset state: `x = prelude`, `blocks = prelude_blocks.clone()`.
2. When `bank.is_some()` and `i < core_end` (passes 1 and 2, layers `6..17`):
   - Using $Q^{\text{msg}} = \texttt{message\_queries}[i - \texttt{core\_start}] \in \mathbb{R}^{4 \times D}$:
     $$M_m = \sum_s \mathrm{softmax}_s\!\left(\frac{\langle Q^{\text{msg}}_m, \text{bank}_s \rangle}{\sqrt{D}}\right) \text{bank}_s, \qquad m \in \{0:\text{attn},\; 1:\text{k},\; 2:\text{v},\; 3:\text{mlp}\}$$
   - Otherwise `messages = None`.

### 3.4 Per-Pass `MessageController`
For input $x \in \mathbb{R}^D$ and cross-pass message $m \in \mathbb{R}^D$ (active ONLY on passes 1 and 2 of core layers `6..17`):
$$z = \left[\mathrm{RMSNorm}_0(x, \varepsilon);\; \mathrm{RMSNorm}_0(m, \varepsilon)\right] \in \mathbb{R}^{2D}, \qquad h = W_{\text{down}} z \in \mathbb{R}^{r}\; (r=64)$$
$$f = \tanh(W_{\text{forget}} h), \qquad g = \tanh(W_{\text{gain}} h), \qquad \mathrm{Ctrl}(x, m) = (1 - f) \odot x + g \odot m$$

**Watch-out (sliding core layers on passes 1 & 2):** Even though a sliding layer's `attention_input` produces a single vector $u \in \mathbb{R}^D$, passes 1 & 2 broadcast $[u, u, u]$ into three distinct controllers `("attn", "k", "v")` with $(M_0, M_1, M_2)$, then apply `input_layernorm` to each of the 3 resulting vectors to produce distinct `(q_in, k_in, v_in)`.

### 3.5 Short Convolutions (`ShortConvolution` vs. `DynamicShortConvolution`)
**Watch-out (opposite tap ordering between static and dynamic conv!):**
Let rolling state $S \in \mathbb{R}^{(K-1) \times C}$ hold the previous $K-1=3$ inputs $[x_{t-3}, x_{t-2}, x_{t-1}]$ (zero-initialized before token 0), and form $C_{\text{ctx}} = [S;\; X] \in \mathbb{R}^{(K-1+L) \times C}$. After the step, $S \leftarrow$ last $K-1$ rows of $C_{\text{ctx}}$.

1. **Static `ShortConvolution`** (`attn_sconv`, `mlp_sconv`, and sliding `k_sconv`/`v_sconv`; weight $W \in \mathbb{R}^{C \times K}$):
   - Tap `j = 0` is **oldest** ($t - 3$); tap `j = K - 1` is **current** ($t$):
     $$y_{t, c} = \frac{x_{t, c} + \sum_{j=0}^{K-1} C_{\text{ctx}}[t + j, c] \cdot W[c, j]}{\sqrt{K + 1}} \qquad (\sqrt{5} \text{ for } K = 4)$$
   - Optional outer residual add (`attn_sconv` when `!is_block_boundary`; `mlp_sconv` always): $y \leftarrow y + r$.
2. **Dynamic `DynamicShortConvolution`** (full-attention `k_sconv`/`v_sconv` on layers `5, 11, 17, 23`; `static_weight` $W_{\text{stat}} \in \mathbb{R}^{K \times C}$, `weight_proj` $W_p \in \mathbb{R}^{(H_{kv} K) \times D}$):
   - Compute dynamic weights $W_{\text{dyn}} = (x_{\text{dyn}} W_p^T).\mathrm{reshape}(L, H_{kv}, 1, K)$.
   - Effective per-channel weights: $W_{\text{eff}}[t, h, d, \ell] = W_{\text{stat}}[\ell, h D_h + d] + W_{\text{dyn}}[t, h, 0, \ell]$.
   - **Tap $\ell = 0$ is CURRENT ($t$); tap $\ell = K - 1$ is OLDEST ($t - 3$):**
     $$y_{t, h, d} = \frac{x_{t, h, d} + \sum_{\ell=0}^{K-1} C_{\text{ctx}}[t + (K - 1 - \ell),\; h D_h + d] \cdot W_{\text{eff}}[t, h, d, \ell]}{\sqrt{2K + 1}} \qquad (3.0 \text{ for } K = 4)$$

### 3.6 Attention with L2-Clip, Value-Norm, Banded Relative Bias & Query-Dependent Sink (No RoPE)
1. Projections: $q = W_q q_{\text{in}}$, $k = W_k k_{\text{in}}$, $v = W_v v_{\text{in}}$, $r = W_r q_{\text{in}}$, $s = W_{\text{sink}} q_{\text{in}}$, $g = W_{\text{gate}} q_{\text{in}}$.
2. Apply `k_sconv` to $k$ and `v_sconv` to $v$ (static on sliding layers, dynamic with `k_in`/`v_in` on full layers).
3. Head prep (`l2_clip(u, T, scale)` computes $z = u \odot \text{scale}$, $z \cdot \min(T / (\|z\|_2 + 10^{-6}), 1)$):
   - $q_h \leftarrow \mathrm{l2\_clip}(q_h,\; 22.627417,\; q_{\text{scale}, h})$
   - $k_{h_{kv}} \leftarrow \mathrm{l2\_clip}(k_{h_{kv}},\; 22.627417,\; \text{None})$
   - $v_{h_{kv}} \leftarrow \mathrm{RMSNorm}_0(v_{h_{kv}}, \varepsilon)$
   - $r_h \leftarrow \mathrm{l2\_clip}(r_h,\; 8.0,\; \text{rel\_scale}_h)$
4. Full-attention log-length scaling (`!is_sliding` and `log_scaling_n_floor = 8192`):
   - For 1-based position $p = \text{offset} + t + 1$: $\tau_t = 1 + 0.1 \ln(\max(p / 8192, 1))$.
   - Scale $q_t \leftarrow \tau_t q_t$, $r_t \leftarrow \tau_t r_t$.
5. Append $(k, v)$ to visit's KV cache. For query at absolute position $p_q$ and key at position $j \le p_q$:
   - Distance $d = p_q - j$. Mask out $d < 0$ or (`is_sliding` and $d \ge 1024$).
   - Banded relative bias: $b_{h}(d) = \langle r_h, \texttt{rel\_proj}[:, d] \rangle$ if $d < 1024$, else $0$.
   - Attention logits: $\ell_j = \frac{\langle q_h, k_{h_{kv}, j} \rangle}{\sqrt{128}} + b_h(d)$, plus one virtual zero-$K$/zero-$V$ **sink** entry with logit $\ell_{\text{sink}} = s_h$.
   - Softmax over $\{j \text{ valid}\} \cup \{\text{sink}\}$ (since $v_{\text{sink}} = 0$, the sink only adds $e^{s_h - M}$ to the softmax denominator).
6. Output gate & projection: $\text{attn} = W_o \left(\text{sdpa\_out} \odot \sigma(g)\right)$.

### 3.7 Block-Boundary Residual Update
- `residual = attn_sconv(attn, residual = None if is_block_boundary else x)`
- If `is_block_boundary` (`i % 6 == 0`): `blocks.push(x)` (push the layer-entry `x` into completed blocks!).
- `hidden = mlp_input(blocks, residual)`
- If `messages.is_some()`: `hidden = controllers["mlp"](hidden, messages[3])`
- `mlp_in = rmsnorm(hidden, post_attention_layernorm.weight, eps)`

### 3.8 `RoutedMoeBlock` (`SparseMoE`) + `SoftcappedSwiGLU`
1. **Bias-assisted sigmoid top-$K$ routing** ($E = 128, K = 8, \text{route\_scale} = 8.0$):
   - $s_e = \sigma(\langle x, W_{\text{gate}}[e] \rangle)$ in `f32`.
   - Select top-$K$ indices $I_0, \dots, I_{K-1}$ maximizing $s_e + b_e^{\text{corr}}$ (tie-break by ascending expert index).
   - Unbiased normalized weights: $w_k = \frac{s_{I_k}}{\sum_{j=0}^{K-1} s_{I_j} + 10^{-20}} \cdot 8.0$.
2. **Selected expert projections (`NVFP4` with `weight_scale_2` on layers `0..19`, `MXFP8` on layers `20..23`):**
   - For each selected expert $e = I_k$:
     - $g_e = (W^{\text{gate}}_e x) \cdot \gamma^{\text{gate}}_e$, $u_e = (W^{\text{up}}_e x) \cdot \gamma^{\text{up}}_e$ (where $\gamma = \texttt{weight\_scale\_2}[e]$ for NVFP4, $1.0$ for MXFP8).
     - **`SoftcappedSwiGLU`** (note: $\sigma(g_e)$ uses **uncapped** $g_e$!):
       $$a_e = \left(\tanh\!\left(\frac{g_e}{4.0}\right) \cdot 4.0 \cdot \sigma(g_e)\right) \cdot \left(\tanh\!\left(\frac{u_e}{25.0}\right) \cdot 25.0\right)$$
     - $y_e = (W^{\text{down}}_e a_e) \cdot \gamma^{\text{down}}_e$.
   - Combine: $\text{moe\_out} = \sum_{k=0}^{K-1} w_k y_{I_k}$.
3. Post-MLP short conv: `x_next = mlp_sconv(moe_out, residual = residual)`.

### 3.9 Final Output, Softcapping & Unpadded Vocabulary
1. $h = \texttt{final\_input}(\text{blocks}, x)$ (after pass 2 + coda, `blocks` has 4 entries + final `x` = 5 states).
2. $h_{\text{norm}} = \mathrm{RMSNorm}(h, w_{\text{norm}}, \varepsilon)$.
3. $z_{\text{raw}} = W_{\text{lm\_head}} h_{\text{norm}}$ over rows `0..unpadded_vocab_size` (`200058`).
4. Final logit softcapping: $z = \tanh(z_{\text{raw}} / 30.0) \cdot 30.0$.

---

## 4. Tokenizer, Chat Template & Sampling Conventions

- `tokenizer.json` is standard Hugging Face `tokenizers` format (`200,058` active tokens, padded to `201,024`).
- `eos_token_id = 200006` (`<|content_model_end_sampling|>`), `pad_token_id = 199999` (`<|endoftext|>`).
- `chat_template.jinja`:
  - Emits `<|message_system|><|content_text|>Thinking effort level: {0|0.9}<|end_message|>` immediately before the first non-system message (or at the end if only system messages exist), with `0` for `reasoning_effort="none"` (`enable_thinking=false`) and `0.9` for `reasoning_effort="high"` (`enable_thinking=true`).
  - Wraps each message as `{role_token}<|content_text|>{content}<|end_message|>` where `role_token` maps `system -> <|message_system|>`, `user -> <|message_user|>`, `assistant -> <|message_model|>`; assistant turns additionally append `<|content_model_end_sampling|>`.
  - Does **not** append an open `<|message_model|>` generation prefix (the model emits its own header tokens).
- Recommended sampling presets: greedy (`T = 0`) and stochastic (`T = 0.6` or `T = 1.0`, `min_p = 0.05` or `0.0`).
