//! Pure-Rust `f64`-accumulated reference primitives and per-visit cache state
//! for `Inkling-2` / `Inkling-2-Mini` (looped MoE with AttentionResidual,
//! per-pass MessageControllers, static & dynamic ShortConvolutions, banded
//! relative-position attention with query-dependent sinks, and SoftcappedSwiGLU).

use half::bf16;

use crate::OpsError;
use crate::cache::KvLayerState;

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Weight-free RMSNorm (`RMSNorm_0`): `out[r, c] = x[r, c] / sqrt(mean(x[r]^2) + eps)`.
pub fn rmsnorm_no_weight(
    x: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let expected = rows * cols;
    if x.len() != expected || out.len() != expected || cols == 0 {
        return Err(OpsError::Shape(format!(
            "rmsnorm_no_weight shape mismatch: x={}, out={}, rows={rows}, cols={cols}",
            x.len(),
            out.len()
        )));
    }
    let eps64 = eps as f64;
    for r in 0..rows {
        let xr = &x[r * cols..(r + 1) * cols];
        let or = &mut out[r * cols..(r + 1) * cols];
        let sum_sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (sum_sq / (cols as f64) + eps64).sqrt().recip();
        for (dst, &v) in or.iter_mut().zip(xr.iter()) {
            *dst = ((v as f64) * inv) as f32;
        }
    }
    Ok(())
}

/// Per-head optional scale + L2 norm clipping:
/// `y = x * scale` (if `scale` is `Some([num_heads, head_dim])`),
/// `out = y * min(threshold / (||y||_2 + 1e-6), 1.0)`.
#[allow(clippy::too_many_arguments)]
pub fn l2_clip_heads(
    x: &[f32],
    scale: Option<&[f32]>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    threshold: f32,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let expected = seq_len * num_heads * head_dim;
    if x.len() != expected || out.len() != expected || head_dim == 0 {
        return Err(OpsError::Shape(format!(
            "l2_clip_heads shape mismatch: x={}, out={}, seq_len={seq_len}, heads={num_heads}, dim={head_dim}",
            x.len(),
            out.len()
        )));
    }
    if let Some(s) = scale
        && s.len() != num_heads * head_dim
    {
        return Err(OpsError::Shape(format!(
            "l2_clip_heads scale len {} != {}",
            s.len(),
            num_heads * head_dim
        )));
    }
    let thresh = threshold as f64;
    let mut scaled = vec![0.0f64; head_dim];
    for t in 0..seq_len {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            let mut sum_sq = 0.0f64;
            for d in 0..head_dim {
                let mut v = x[base + d] as f64;
                if let Some(s) = scale {
                    v *= s[h * head_dim + d] as f64;
                }
                scaled[d] = v;
                sum_sq += v * v;
            }
            let norm = sum_sq.sqrt();
            let factor = (thresh / (norm + 1e-6)).min(1.0);
            for d in 0..head_dim {
                out[base + d] = (scaled[d] * factor) as f32;
            }
        }
    }
    Ok(())
}

/// Block `AttentionResidual` over `states` (`num_states` slices of `[seq_len, hidden]`)
/// with `query [num_queries, hidden]`, writing `out [seq_len, num_queries, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_residual(
    states: &[&[f32]],
    query: &[f32],
    seq_len: usize,
    num_queries: usize,
    hidden: usize,
    normalize_values: bool,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let num_states = states.len();
    if num_states == 0 || num_queries == 0 || hidden == 0 {
        return Err(OpsError::Shape(format!(
            "attention_residual requires non-zero dims (states={num_states}, queries={num_queries}, hidden={hidden})"
        )));
    }
    for (s, st) in states.iter().enumerate() {
        if st.len() != seq_len * hidden {
            return Err(OpsError::Shape(format!(
                "attention_residual state[{s}] len {} != {}",
                st.len(),
                seq_len * hidden
            )));
        }
    }
    if query.len() != num_queries * hidden {
        return Err(OpsError::Shape(format!(
            "attention_residual query len {} != {}",
            query.len(),
            num_queries * hidden
        )));
    }
    if out.len() != seq_len * num_queries * hidden {
        return Err(OpsError::Shape(format!(
            "attention_residual out len {} != {}",
            out.len(),
            seq_len * num_queries * hidden
        )));
    }

    let inv_sqrt_d = (hidden as f64).powf(-0.5);
    let mut keys = vec![0.0f64; num_states * hidden];
    let mut scores = vec![0.0f64; num_states];
    let mut probs = vec![0.0f64; num_states];

    for t in 0..seq_len {
        for (s, st) in states.iter().enumerate() {
            let src = &st[t * hidden..(t + 1) * hidden];
            let sum_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv_rms = (sum_sq / (hidden as f64) + 1e-6).sqrt().recip();
            let dst = &mut keys[s * hidden..(s + 1) * hidden];
            for (k_elem, &v) in dst.iter_mut().zip(src.iter()) {
                *k_elem = (v as f64) * inv_rms;
            }
        }

        for q in 0..num_queries {
            let q_row = &query[q * hidden..(q + 1) * hidden];
            let mut max_s = f64::NEG_INFINITY;
            for s in 0..num_states {
                let k_row = &keys[s * hidden..(s + 1) * hidden];
                let dot: f64 = k_row
                    .iter()
                    .zip(q_row.iter())
                    .map(|(&kv, &qv)| kv * (qv as f64))
                    .sum();
                let sc = dot * inv_sqrt_d;
                scores[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f64;
            for s in 0..num_states {
                let e = (scores[s] - max_s).exp();
                probs[s] = e;
                denom += e;
            }
            let inv_denom = 1.0 / denom;
            for p in &mut probs {
                *p *= inv_denom;
            }

            let out_row =
                &mut out[(t * num_queries + q) * hidden..(t * num_queries + q + 1) * hidden];
            for (d, dst) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                if normalize_values {
                    for s in 0..num_states {
                        acc += probs[s] * keys[s * hidden + d];
                    }
                } else {
                    for (s, st) in states.iter().enumerate() {
                        acc += probs[s] * (st[t * hidden + d] as f64);
                    }
                }
                *dst = acc as f32;
            }
        }
    }
    Ok(())
}

/// Cross-pass bank mixing: given already-normalized `bank [seq_len, num_bank, hidden]`
/// and `queries [num_msgs, hidden]`, writes `messages [seq_len, num_msgs, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn bank_mix(
    bank: &[f32],
    queries: &[f32],
    seq_len: usize,
    num_bank: usize,
    num_msgs: usize,
    hidden: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if num_bank == 0 || num_msgs == 0 || hidden == 0 {
        return Err(OpsError::Shape("bank_mix requires non-zero dims".into()));
    }
    if bank.len() != seq_len * num_bank * hidden
        || queries.len() != num_msgs * hidden
        || out.len() != seq_len * num_msgs * hidden
    {
        return Err(OpsError::Shape(format!(
            "bank_mix shape mismatch: bank={}, queries={}, out={}",
            bank.len(),
            queries.len(),
            out.len()
        )));
    }
    let inv_sqrt_d = (hidden as f64).powf(-0.5);
    let mut scores = vec![0.0f64; num_bank];
    let mut probs = vec![0.0f64; num_bank];

    for t in 0..seq_len {
        for m in 0..num_msgs {
            let q_row = &queries[m * hidden..(m + 1) * hidden];
            let mut max_s = f64::NEG_INFINITY;
            for s in 0..num_bank {
                let b_row = &bank[(t * num_bank + s) * hidden..(t * num_bank + s + 1) * hidden];
                let dot: f64 = q_row
                    .iter()
                    .zip(b_row.iter())
                    .map(|(&qv, &bv)| (qv as f64) * (bv as f64))
                    .sum();
                let sc = dot * inv_sqrt_d;
                scores[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f64;
            for s in 0..num_bank {
                let e = (scores[s] - max_s).exp();
                probs[s] = e;
                denom += e;
            }
            let inv_denom = 1.0 / denom;
            for p in &mut probs {
                *p *= inv_denom;
            }
            let out_row = &mut out[(t * num_msgs + m) * hidden..(t * num_msgs + m + 1) * hidden];
            for (d, dst) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for s in 0..num_bank {
                    acc += probs[s] * (bank[(t * num_bank + s) * hidden + d] as f64);
                }
                *dst = acc as f32;
            }
        }
    }
    Ok(())
}

/// Per-pass `MessageController` blending `x [seq_len, hidden]` and `message [seq_len, hidden]`:
/// `pair = [rmsnorm_0(x), rmsnorm_0(message)]`, `h = pair @ down_w^T`,
/// `forget = tanh(h @ forget_w^T)`, `gain = tanh(h @ gain_w^T)`,
/// `out = (1 - forget) * x + gain * message`.
#[allow(clippy::too_many_arguments)]
pub fn message_controller(
    x: &[f32],
    message: &[f32],
    down_w: &[bf16],
    forget_w: &[bf16],
    gain_w: &[bf16],
    seq_len: usize,
    hidden: usize,
    gate_rank: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let n = seq_len * hidden;
    if x.len() != n
        || message.len() != n
        || out.len() != n
        || down_w.len() != gate_rank * 2 * hidden
        || forget_w.len() != hidden * gate_rank
        || gain_w.len() != hidden * gate_rank
        || hidden == 0
        || gate_rank == 0
    {
        return Err(OpsError::Shape(format!(
            "message_controller shape mismatch: x={}, msg={}, out={}, down={}, forget={}, gain={}",
            x.len(),
            message.len(),
            out.len(),
            down_w.len(),
            forget_w.len(),
            gain_w.len()
        )));
    }
    let eps64 = eps as f64;
    let mut pair = vec![0.0f64; 2 * hidden];
    let mut h_rank = vec![0.0f64; gate_rank];

    for t in 0..seq_len {
        let xt = &x[t * hidden..(t + 1) * hidden];
        let mt = &message[t * hidden..(t + 1) * hidden];

        let sx: f64 = xt.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let ix = (sx / (hidden as f64) + eps64).sqrt().recip();
        let sm: f64 = mt.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let im = (sm / (hidden as f64) + eps64).sqrt().recip();

        for d in 0..hidden {
            pair[d] = (xt[d] as f64) * ix;
            pair[hidden + d] = (mt[d] as f64) * im;
        }

        let two_d = 2 * hidden;
        for (r, h_dst) in h_rank.iter_mut().enumerate() {
            let w_row = &down_w[r * two_d..(r + 1) * two_d];
            let mut acc = 0.0f64;
            for (&pv, &wv) in pair.iter().zip(w_row.iter()) {
                acc += pv * (wv.to_f32() as f64);
            }
            *h_dst = acc;
        }

        let ot = &mut out[t * hidden..(t + 1) * hidden];
        for d in 0..hidden {
            let fw_row = &forget_w[d * gate_rank..(d + 1) * gate_rank];
            let gw_row = &gain_w[d * gate_rank..(d + 1) * gate_rank];
            let mut f_acc = 0.0f64;
            let mut g_acc = 0.0f64;
            for r in 0..gate_rank {
                f_acc += h_rank[r] * (fw_row[r].to_f32() as f64);
                g_acc += h_rank[r] * (gw_row[r].to_f32() as f64);
            }
            let forget = f_acc.tanh();
            let gain = g_acc.tanh();
            ot[d] = ((1.0 - forget) * (xt[d] as f64) + gain * (mt[d] as f64)) as f32;
        }
    }
    Ok(())
}

/// Static Inkling-2 causal depthwise `ShortConvolution` with skip + `1 / sqrt(K + 1)` scaling
/// and optional outer residual addition.
///
/// Tap ordering matches `mx.conv1d`: `weight[c * kernel_size + j]` multiplies `ctx[t + j, c]`
/// (`j = 0` oldest `t - (K - 1)`, `j = K - 1` current `t`).
#[allow(clippy::too_many_arguments)]
pub fn short_conv1d(
    x: &[f32],
    conv_state: &mut [f32],
    weight: &[f32],
    residual: Option<&[f32]>,
    seq_len: usize,
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if kernel_size == 0 || channels == 0 {
        return Err(OpsError::Shape(
            "short_conv1d requires kernel_size > 0 and channels > 0".into(),
        ));
    }
    let state_steps = kernel_size - 1;
    if x.len() != seq_len * channels
        || out.len() != seq_len * channels
        || conv_state.len() != state_steps * channels
        || weight.len() != channels * kernel_size
    {
        return Err(OpsError::Shape(format!(
            "short_conv1d shape mismatch: x={}, out={}, state={}, weight={}",
            x.len(),
            out.len(),
            conv_state.len(),
            weight.len()
        )));
    }
    if let Some(res) = residual
        && res.len() != seq_len * channels
    {
        return Err(OpsError::Shape(format!(
            "short_conv1d residual len {} != {}",
            res.len(),
            seq_len * channels
        )));
    }

    let total_steps = state_steps + seq_len;
    let mut ctx = vec![0.0f32; total_steps * channels];
    ctx[..state_steps * channels].copy_from_slice(conv_state);
    ctx[state_steps * channels..].copy_from_slice(x);

    let inv_div = ((kernel_size + 1) as f64).sqrt().recip();
    for t in 0..seq_len {
        for c in 0..channels {
            let mut acc = 0.0f64;
            for j in 0..kernel_size {
                acc += (ctx[(t + j) * channels + c] as f64) * (weight[c * kernel_size + j] as f64);
            }
            let mut val = (acc + (x[t * channels + c] as f64)) * inv_div;
            if let Some(res) = residual {
                val += res[t * channels + c] as f64;
            }
            out[t * channels + c] = val as f32;
        }
    }

    // Roll state to last `kernel_size - 1` steps.
    if state_steps > 0 {
        let keep_start = seq_len * channels;
        conv_state.copy_from_slice(&ctx[keep_start..keep_start + state_steps * channels]);
    }
    Ok(())
}

/// Full-attention `DynamicShortConvolution` with per-token, per-head dynamic tap offsets,
/// skip connection, and `1 / sqrt(2 * K + 1)` scaling.
///
/// **Tap ordering (differs from static `short_conv1d`!):**
/// `lag = 0` multiplies current token `ctx[t + K - 1]`, `lag = K - 1` multiplies oldest `ctx[t]`.
/// `static_weight` has shape `[kernel_size, num_heads * head_dim]`;
/// `dyn_weights` has shape `[seq_len, num_heads, kernel_size]`.
#[allow(clippy::too_many_arguments)]
pub fn dynamic_short_conv1d(
    x: &[f32],
    dyn_weights: &[f32],
    conv_state: &mut [f32],
    static_weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    kernel_size: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let channels = num_heads * head_dim;
    if kernel_size == 0 || channels == 0 {
        return Err(OpsError::Shape(
            "dynamic_short_conv1d requires non-zero dims".into(),
        ));
    }
    let state_steps = kernel_size - 1;
    if x.len() != seq_len * channels
        || out.len() != seq_len * channels
        || dyn_weights.len() != seq_len * num_heads * kernel_size
        || conv_state.len() != state_steps * channels
        || static_weight.len() != kernel_size * channels
    {
        return Err(OpsError::Shape(format!(
            "dynamic_short_conv1d shape mismatch: x={}, dyn={}, state={}, static={}, out={}",
            x.len(),
            dyn_weights.len(),
            conv_state.len(),
            static_weight.len(),
            out.len()
        )));
    }

    let total_steps = state_steps + seq_len;
    let mut ctx = vec![0.0f32; total_steps * channels];
    ctx[..state_steps * channels].copy_from_slice(conv_state);
    ctx[state_steps * channels..].copy_from_slice(x);

    let inv_div = ((2 * kernel_size + 1) as f64).sqrt().recip();
    for t in 0..seq_len {
        for h in 0..num_heads {
            let dyn_base = (t * num_heads + h) * kernel_size;
            for d in 0..head_dim {
                let c = h * head_dim + d;
                let mut acc = 0.0f64;
                for lag in 0..kernel_size {
                    let ctx_t = t + (kernel_size - 1 - lag);
                    let w = (static_weight[lag * channels + c] as f64)
                        + (dyn_weights[dyn_base + lag] as f64);
                    acc += (ctx[ctx_t * channels + c] as f64) * w;
                }
                let val = (acc + (x[t * channels + c] as f64)) * inv_div;
                out[t * channels + c] = val as f32;
            }
        }
    }

    if state_steps > 0 {
        let keep_start = seq_len * channels;
        conv_state.copy_from_slice(&ctx[keep_start..keep_start + state_steps * channels]);
    }
    Ok(())
}

/// Inkling-2 GQA scaled dot-product attention with:
/// - Banded relative positional bias `dot(r[qi, qh], rel_proj[:, dist])` for `0 <= dist < rel_extent`
/// - Optional sliding window (`sliding_window > 0` masks `dist >= sliding_window`)
/// - Query-dependent zero-K/zero-V attention sink (`sinks[qi, qh]`)
///
/// `k_cache` and `v_cache` are head-major `[num_kv_heads, kv_stride, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_sdpa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    r: &[f32],
    rel_proj: &[f32],
    sinks: &[f32],
    q_len: usize,
    kv_len: usize,
    kv_stride: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding_window: usize,
    scale: f32,
    causal_offset: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if num_q_heads == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(OpsError::Shape(format!(
            "inkling2_sdpa invalid head counts: q={num_q_heads}, kv={num_kv_heads}"
        )));
    }
    if kv_len > kv_stride
        || q.len() != q_len * num_q_heads * head_dim
        || out.len() != q_len * num_q_heads * head_dim
        || r.len() != q_len * num_q_heads * d_rel
        || rel_proj.len() != d_rel * rel_extent
        || sinks.len() != q_len * num_q_heads
        || k_cache.len() != num_kv_heads * kv_stride * head_dim
        || v_cache.len() != num_kv_heads * kv_stride * head_dim
    {
        return Err(OpsError::Shape("inkling2_sdpa buffer size mismatch".into()));
    }

    let group = num_q_heads / num_kv_heads;
    let scale64 = scale as f64;
    let mut scores = Vec::with_capacity(kv_len);

    for qi in 0..q_len {
        let q_pos = causal_offset + qi;
        let j_end = (q_pos + 1).min(kv_len);
        let j_start = if sliding_window > 0 {
            (q_pos + 1).saturating_sub(sliding_window)
        } else {
            0
        };
        let span = j_end.saturating_sub(j_start);
        scores.resize(span, 0.0f64);

        for qh in 0..num_q_heads {
            let kvh = qh / group;
            let q_row =
                &q[(qi * num_q_heads + qh) * head_dim..(qi * num_q_heads + qh + 1) * head_dim];
            let r_row = &r[(qi * num_q_heads + qh) * d_rel..(qi * num_q_heads + qh + 1) * d_rel];
            let sink_logit = sinks[qi * num_q_heads + qh] as f64;

            let mut max_s = sink_logit;
            for (idx, j) in (j_start..j_end).enumerate() {
                let k_base = (kvh * kv_stride + j) * head_dim;
                let k_row = &k_cache[k_base..k_base + head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (q_row[d] as f64) * (k_row[d] as f64);
                }
                let dist = q_pos - j;
                let rel_bias = if dist < rel_extent {
                    let mut rb = 0.0f64;
                    for d in 0..d_rel {
                        rb += (r_row[d] as f64) * (rel_proj[d * rel_extent + dist] as f64);
                    }
                    rb
                } else {
                    0.0
                };
                let sc = dot * scale64 + rel_bias;
                scores[idx] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }

            let mut denom = (sink_logit - max_s).exp();
            for s in &mut scores {
                let w = (*s - max_s).exp();
                *s = w;
                denom += w;
            }
            let inv_denom = 1.0 / denom;

            let o_row = &mut out
                [(qi * num_q_heads + qh) * head_dim..(qi * num_q_heads + qh + 1) * head_dim];
            for (d, dst) in o_row.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for (idx, j) in (j_start..j_end).enumerate() {
                    let v_val = v_cache[(kvh * kv_stride + j) * head_dim + d] as f64;
                    acc += scores[idx] * v_val;
                }
                *dst = (acc * inv_denom) as f32;
            }
        }
    }
    Ok(())
}

/// Inkling-2 `SoftcappedSwiGLU`:
/// `out[i] = tanh(gate[i] / gate_cap) * gate_cap * sigmoid(gate[i]) * tanh(up[i] / up_cap) * up_cap`.
///
/// Note: `sigmoid(gate)` is evaluated on the **uncapped** `gate`.
pub fn softcapped_swiglu(
    up: &[f32],
    gate: &[f32],
    gate_cap: f32,
    up_cap: f32,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if up.len() != gate.len() || up.len() != out.len() {
        return Err(OpsError::Shape(format!(
            "softcapped_swiglu length mismatch: up={}, gate={}, out={}",
            up.len(),
            gate.len(),
            out.len()
        )));
    }
    let gc = gate_cap as f64;
    let uc = up_cap as f64;
    for i in 0..up.len() {
        let g = gate[i] as f64;
        let u = up[i] as f64;
        let g_cap = if gc > 0.0 { (g / gc).tanh() * gc } else { g };
        let u_cap = if uc > 0.0 { (u / uc).tanh() * uc } else { u };
        let val = g_cap * sigmoid_f64(g) * u_cap;
        out[i] = val as f32;
    }
    Ok(())
}

/// Bias-assisted sigmoid top-K MoE router (DeepSeek-V3 / Inkling-2 convention):
/// - `scores = sigmoid(x @ gate_weight^T)` (`f64` accumulation)
/// - Select top-`top_k` expert indices maximizing `scores + correction_bias`
///   (tie-break deterministically by smallest expert index)
/// - Normalize unbiased selected `scores`: `weights = selected / (sum(selected) + 1e-20) * route_scale`.
#[allow(clippy::too_many_arguments)]
pub fn moe_route_sigmoid_topk(
    x: &[f32],
    gate_weight: &[bf16],
    correction_bias: &[f32],
    seq_len: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    route_scale: f32,
    indices_out: &mut [u32],
    weights_out: &mut [f32],
) -> Result<(), OpsError> {
    if top_k == 0 || top_k > num_experts || hidden == 0 {
        return Err(OpsError::Shape(format!(
            "moe_route_sigmoid_topk invalid dims: hidden={hidden}, experts={num_experts}, top_k={top_k}"
        )));
    }
    if x.len() != seq_len * hidden
        || gate_weight.len() != num_experts * hidden
        || correction_bias.len() != num_experts
        || indices_out.len() != seq_len * top_k
        || weights_out.len() != seq_len * top_k
    {
        return Err(OpsError::Shape(
            "moe_route_sigmoid_topk buffer size mismatch".into(),
        ));
    }

    let rscale = route_scale as f64;
    let mut scores = vec![0.0f64; num_experts];
    let mut biased = vec![(0u32, 0.0f64); num_experts];

    for t in 0..seq_len {
        let xt = &x[t * hidden..(t + 1) * hidden];
        for e in 0..num_experts {
            let gw = &gate_weight[e * hidden..(e + 1) * hidden];
            let mut dot = 0.0f64;
            for (&xv, &wv) in xt.iter().zip(gw.iter()) {
                dot += (xv as f64) * (wv.to_f32() as f64);
            }
            let s = sigmoid_f64(dot);
            scores[e] = s;
            biased[e] = (e as u32, s + (correction_bias[e] as f64));
        }

        // Deterministic descending sort by biased score (rejecting NaN to the end, matching Metal),
        // ascending by expert index on ties.
        biased.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
            (true, true) => a.0.cmp(&b.0),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
        });

        let mut sum_s = 0.0f64;
        for k in 0..top_k {
            let e = biased[k].0;
            indices_out[t * top_k + k] = e;
            sum_s += scores[e as usize];
        }
        let inv_denom = rscale / (sum_s + 1e-20);
        for k in 0..top_k {
            let e = indices_out[t * top_k + k] as usize;
            weights_out[t * top_k + k] = (scores[e] * inv_denom) as f32;
        }
    }
    Ok(())
}

/// Apply Inkling-2 final logit softcapping in-place: `x = tanh(x / cap) * cap`.
pub fn final_logit_softcap_inplace(logits: &mut [f32], cap: f32) {
    if !(cap > 0.0 && cap.is_finite()) {
        return;
    }
    let c = cap as f64;
    for v in logits.iter_mut() {
        *v = (((*v as f64) / c).tanh() * c) as f32;
    }
}

/// Per-visit cache state for one Inkling-2 layer visit (1 KV cache + 4 short-conv rolling states).
#[derive(Debug, Clone)]
pub struct Inkling2VisitCache {
    pub kv: KvLayerState,
    pub k_sconv_state: Vec<f32>,
    pub v_sconv_state: Vec<f32>,
    pub attn_sconv_state: Vec<f32>,
    pub mlp_sconv_state: Vec<f32>,
}

impl Inkling2VisitCache {
    pub fn new(
        num_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
        hidden_size: usize,
        kernel_size: usize,
    ) -> Self {
        let state_steps = kernel_size.saturating_sub(1);
        let kv_dim = num_kv_heads * head_dim;
        Self {
            kv: KvLayerState::new(num_kv_heads, max_seq, head_dim),
            k_sconv_state: vec![0.0; state_steps * kv_dim],
            v_sconv_state: vec![0.0; state_steps * kv_dim],
            attn_sconv_state: vec![0.0; state_steps * hidden_size],
            mlp_sconv_state: vec![0.0; state_steps * hidden_size],
        }
    }
}

/// Complete Inkling-2 cache across all layer visits (e.g., 48 visits for Inkling-2-Mini).
#[derive(Debug, Clone)]
pub struct Inkling2Cache {
    pub position: usize,
    pub visits: Vec<Inkling2VisitCache>,
}

#[derive(Debug, Clone)]
pub struct Inkling2CacheSnapshot {
    pub position: usize,
    pub visits: Vec<Inkling2VisitCache>,
}

impl Inkling2Cache {
    pub fn new(visits: Vec<Inkling2VisitCache>) -> Self {
        Self {
            position: 0,
            visits,
        }
    }

    pub fn snapshot(&self) -> Inkling2CacheSnapshot {
        Inkling2CacheSnapshot {
            position: self.position,
            visits: self.visits.clone(),
        }
    }

    pub fn restore(&mut self, snap: &Inkling2CacheSnapshot) -> Result<(), OpsError> {
        if self.visits.len() != snap.visits.len() {
            return Err(OpsError::Shape(format!(
                "Inkling2Cache restore mismatch: {} vs {}",
                self.visits.len(),
                snap.visits.len()
            )));
        }
        self.position = snap.position;
        self.visits = snap.visits.clone();
        Ok(())
    }
}
