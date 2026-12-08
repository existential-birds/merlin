//! Pure-Rust `f64`-accumulated reference implementations for every Merlin kernel.

use std::collections::HashSet;

use half::bf16;

use crate::OpsError;

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

pub fn embed_gather_bf16(
    table: &[bf16],
    vocab_size: usize,
    hidden_size: usize,
    token_ids: &[u32],
    out: &mut [f32],
) -> Result<(), OpsError> {
    if table.len() != vocab_size * hidden_size || out.len() != token_ids.len() * hidden_size {
        return Err(OpsError::Shape(format!(
            "embed_gather mismatch: table={}, vocab={}, hidden={}, tokens={}, out={}",
            table.len(),
            vocab_size,
            hidden_size,
            token_ids.len(),
            out.len()
        )));
    }
    for (t, &tok) in token_ids.iter().enumerate() {
        let idx = tok as usize;
        if idx >= vocab_size {
            return Err(OpsError::OutOfBounds(format!(
                "token id {idx} >= vocab_size {vocab_size}"
            )));
        }
        let src = &table[idx * hidden_size..(idx + 1) * hidden_size];
        let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
        for (d, &w) in dst.iter_mut().zip(src.iter()) {
            *d = w.to_f32();
        }
    }
    Ok(())
}

pub fn rmsnorm(
    x: &[f32],
    w: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    add_one: bool,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if rows == 0 || cols == 0 || x.len() != rows * cols || w.len() != cols || out.len() != x.len() {
        return Err(OpsError::Shape(format!(
            "rmsnorm mismatch: x={}, w={}, out={}, rows={}, cols={}",
            x.len(),
            w.len(),
            out.len(),
            rows,
            cols
        )));
    }
    let offset = if add_one { 1.0f64 } else { 0.0f64 };
    for r in 0..rows {
        let x_row = &x[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        let mean_sq = x_row
            .iter()
            .map(|&v| {
                let vf = v as f64;
                vf * vf
            })
            .sum::<f64>()
            / cols as f64;
        let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
        for c in 0..cols {
            out_row[c] = ((x_row[c] as f64) * inv_rms * ((w[c] as f64) + offset)) as f32;
        }
    }
    Ok(())
}

pub fn linear_bf16(
    x: &[f32],
    w: &[bf16],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if rows == 0
        || out_dim == 0
        || in_dim == 0
        || x.len() != rows * in_dim
        || w.len() != out_dim * in_dim
        || out.len() != rows * out_dim
    {
        return Err(OpsError::Shape(format!(
            "linear_bf16 mismatch: x={}, w={}, out={}, rows={}, out_dim={}, in_dim={}",
            x.len(),
            w.len(),
            out.len(),
            rows,
            out_dim,
            in_dim
        )));
    }
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let out_row = &mut out[r * out_dim..(r + 1) * out_dim];
        for (o, out_slot) in out_row.iter_mut().enumerate() {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f64;
            for k in 0..in_dim {
                acc += (x_row[k] as f64) * (w_row[k].to_f32() as f64);
            }
            *out_slot = acc as f32;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_silu(
    x: &[f32],
    conv_state: &mut [f32],
    weight: &[f32],
    seq_len: usize,
    conv_dim: usize,
    kernel_size: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if kernel_size == 0
        || conv_dim == 0
        || x.len() != seq_len * conv_dim
        || conv_state.len() != (kernel_size - 1) * conv_dim
        || weight.len() != conv_dim * kernel_size
        || out.len() != x.len()
    {
        return Err(OpsError::Shape(format!(
            "causal_conv1d_silu mismatch: x={}, state={}, w={}, out={}, seq={}, dim={}, k={}",
            x.len(),
            conv_state.len(),
            weight.len(),
            out.len(),
            seq_len,
            conv_dim,
            kernel_size
        )));
    }
    let state_len = kernel_size - 1;
    let total_len = state_len + seq_len;
    let mut conv_in = vec![0.0f32; total_len * conv_dim];
    conv_in[..conv_state.len()].copy_from_slice(conv_state);
    conv_in[conv_state.len()..].copy_from_slice(x);

    for t in 0..seq_len {
        for c in 0..conv_dim {
            let mut acc = 0.0f64;
            let w_base = c * kernel_size;
            for k in 0..kernel_size {
                acc += (conv_in[(t + k) * conv_dim + c] as f64) * (weight[w_base + k] as f64);
            }
            out[t * conv_dim + c] = silu_f64(acc) as f32;
        }
    }

    let new_state_start = seq_len * conv_dim;
    conv_state.copy_from_slice(&conv_in[new_state_start..new_state_start + state_len * conv_dim]);
    Ok(())
}

/// Split `conv_out: [seq_len, 2*hk*dk + hv*dv]` into `q [seq_len, hk, dk]`,
/// `k [seq_len, hk, dk]`, and `v [seq_len, hv, dv]`.
#[allow(clippy::too_many_arguments)]
pub fn split_conv_qkv(
    conv_out: &[f32],
    seq_len: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) -> Result<(), OpsError> {
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    if conv_out.len() != seq_len * conv_dim
        || q.len() != seq_len * key_dim
        || k.len() != seq_len * key_dim
        || v.len() != seq_len * val_dim
    {
        return Err(OpsError::Shape("split_conv_qkv dimension mismatch".into()));
    }
    for t in 0..seq_len {
        let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
        q[t * key_dim..(t + 1) * key_dim].copy_from_slice(&row[..key_dim]);
        k[t * key_dim..(t + 1) * key_dim].copy_from_slice(&row[key_dim..2 * key_dim]);
        v[t * val_dim..(t + 1) * val_dim].copy_from_slice(&row[2 * key_dim..]);
    }
    Ok(())
}

pub fn l2_qk_norm(
    q: &mut [f32],
    k: &mut [f32],
    rows_hk: usize,
    dk: usize,
    eps: f32,
) -> Result<(), OpsError> {
    if dk == 0 || q.len() != rows_hk * dk || k.len() != rows_hk * dk {
        return Err(OpsError::Shape(format!(
            "l2_qk_norm mismatch: q={}, k={}, rows_hk={}, dk={}",
            q.len(),
            k.len(),
            rows_hk,
            dk
        )));
    }
    let scale_q = (dk as f64).powf(-0.5);
    let eps_f64 = eps as f64;
    for r in 0..rows_hk {
        let q_row = &mut q[r * dk..(r + 1) * dk];
        let q_sq: f64 = q_row
            .iter()
            .map(|&v| {
                let vf = v as f64;
                vf * vf
            })
            .sum();
        let q_inv = scale_q / (q_sq + eps_f64).sqrt();
        for v in q_row.iter_mut() {
            *v = (*v as f64 * q_inv) as f32;
        }

        let k_row = &mut k[r * dk..(r + 1) * dk];
        let k_sq: f64 = k_row
            .iter()
            .map(|&v| {
                let vf = v as f64;
                vf * vf
            })
            .sum();
        let k_inv = 1.0 / (k_sq + eps_f64).sqrt();
        for v in k_row.iter_mut() {
            *v = (*v as f64 * k_inv) as f32;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta_recurrence(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    seq_len: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if hk == 0
        || hv == 0
        || dk == 0
        || dv == 0
        || !hv.is_multiple_of(hk)
        || q.len() != seq_len * hk * dk
        || k.len() != seq_len * hk * dk
        || v.len() != seq_len * hv * dv
        || a.len() != seq_len * hv
        || b.len() != seq_len * hv
        || a_log.len() != hv
        || dt_bias.len() != hv
        || state.len() != hv * dv * dk
        || out.len() != seq_len * hv * dv
    {
        return Err(OpsError::Shape(
            "gated_delta_recurrence dimension mismatch".into(),
        ));
    }

    let repeat = hv / hk;
    let mut state_f64: Vec<f64> = state.iter().map(|&x| x as f64).collect();

    for t in 0..seq_len {
        for hv_i in 0..hv {
            let hk_i = hv_i / repeat;
            let q_vec = &q[(t * hk + hk_i) * dk..(t * hk + hk_i + 1) * dk];
            let k_vec = &k[(t * hk + hk_i) * dk..(t * hk + hk_i + 1) * dk];
            let v_vec = &v[(t * hv + hv_i) * dv..(t * hv + hv_i + 1) * dv];
            let out_vec = &mut out[(t * hv + hv_i) * dv..(t * hv + hv_i + 1) * dv];

            let decay = (-(a_log[hv_i] as f64).exp()
                * softplus_f64(a[t * hv + hv_i] as f64 + dt_bias[hv_i] as f64))
            .exp();
            let beta = sigmoid_f64(b[t * hv + hv_i] as f64);

            for dv_i in 0..dv {
                let s_base = (hv_i * dv + dv_i) * dk;
                let s_row = &mut state_f64[s_base..s_base + dk];

                let mut kv_mem = 0.0f64;
                for dk_i in 0..dk {
                    s_row[dk_i] *= decay;
                    kv_mem += s_row[dk_i] * (k_vec[dk_i] as f64);
                }

                let delta = ((v_vec[dv_i] as f64) - kv_mem) * beta;

                let mut y = 0.0f64;
                for dk_i in 0..dk {
                    s_row[dk_i] += (k_vec[dk_i] as f64) * delta;
                    y += s_row[dk_i] * (q_vec[dk_i] as f64);
                }
                out_vec[dv_i] = y as f32;
            }
        }
    }

    for (dst, &src) in state.iter_mut().zip(state_f64.iter()) {
        *dst = src as f32;
    }
    Ok(())
}

/// Chunked WY parallel formulation of Gated DeltaNet prefill (`chunk_size` e.g. 64).
/// Mathematically equivalent to `gated_delta_recurrence` (used for Proptest verification
/// and prefill reference).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_chunked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    seq_len: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if chunk_size == 0 {
        return Err(OpsError::Shape("chunk_size must be > 0".into()));
    }
    if hk == 0
        || hv == 0
        || dk == 0
        || dv == 0
        || !hv.is_multiple_of(hk)
        || q.len() != seq_len * hk * dk
        || k.len() != seq_len * hk * dk
        || v.len() != seq_len * hv * dv
        || a.len() != seq_len * hv
        || b.len() != seq_len * hv
        || a_log.len() != hv
        || dt_bias.len() != hv
        || state.len() != hv * dv * dk
        || out.len() != seq_len * hv * dv
    {
        return Err(OpsError::Shape(
            "gated_delta_chunked dimension mismatch".into(),
        ));
    }

    let repeat = hv / hk;
    let mut state_f64: Vec<f64> = state.iter().map(|&x| x as f64).collect();

    let mut chunk_start = 0usize;
    while chunk_start < seq_len {
        let c_len = (seq_len - chunk_start).min(chunk_size);

        for hv_i in 0..hv {
            let hk_i = hv_i / repeat;

            // Compute g and beta for each token in this chunk.
            let mut lcg = vec![0.0f64; c_len];
            let mut cumg = vec![0.0f64; c_len];
            let mut beta = vec![0.0f64; c_len];
            let mut running_log = 0.0f64;
            for i in 0..c_len {
                let t = chunk_start + i;
                let log_g = -(a_log[hv_i] as f64).exp()
                    * softplus_f64(a[t * hv + hv_i] as f64 + dt_bias[hv_i] as f64);
                // Clamp identical to mlx-vlm chunked reference to prevent -inf log-ratios.
                let log_g_clamped = log_g.max((1e-12f64).ln());
                running_log += log_g_clamped;
                lcg[i] = running_log;
                cumg[i] = running_log.exp();
                beta[i] = sigmoid_f64(b[t * hv + hv_i] as f64);
            }

            // Build unit lower-triangular L = I + strict_lower(beta_i * dr[i,j] * (k_i . k_j))
            // and invert via forward substitution.
            let mut dr = vec![0.0f64; c_len * c_len];
            let mut l_mat = vec![0.0f64; c_len * c_len];
            for i in 0..c_len {
                l_mat[i * c_len + i] = 1.0;
                dr[i * c_len + i] = 1.0;
                let ki = &k[((chunk_start + i) * hk + hk_i) * dk..][..dk];
                for j in 0..i {
                    let ratio = (lcg[i] - lcg[j]).exp();
                    dr[i * c_len + j] = ratio;
                    let kj = &k[((chunk_start + j) * hk + hk_i) * dk..][..dk];
                    let kk: f64 = ki
                        .iter()
                        .zip(kj.iter())
                        .map(|(&x, &y)| x as f64 * y as f64)
                        .sum();
                    l_mat[i * c_len + j] = beta[i] * ratio * kk;
                }
            }

            // Forward substitution: Tinv = L^{-1}
            let mut tinv = vec![0.0f64; c_len * c_len];
            for i in 0..c_len {
                tinv[i * c_len + i] = 1.0;
                for j in 0..i {
                    let mut sum = 0.0f64;
                    for m in j..i {
                        sum += l_mat[i * c_len + m] * tinv[m * c_len + j];
                    }
                    tinv[i * c_len + j] = -sum;
                }
            }

            // U0[c, dv] = Tinv @ (beta * v), Kt[c, dk] = Tinv @ (beta * cumg * k)
            let mut u0 = vec![0.0f64; c_len * dv];
            let mut kt = vec![0.0f64; c_len * dk];
            for i in 0..c_len {
                for j in 0..=i {
                    let w_ij = tinv[i * c_len + j];
                    let t_j = chunk_start + j;
                    let vj = &v[(t_j * hv + hv_i) * dv..][..dv];
                    let kj = &k[(t_j * hk + hk_i) * dk..][..dk];
                    let scale_v = w_ij * beta[j];
                    let scale_k = w_ij * beta[j] * cumg[j];
                    for d in 0..dv {
                        u0[i * dv + d] += scale_v * vj[d] as f64;
                    }
                    for d in 0..dk {
                        kt[i * dk + d] += scale_k * kj[d] as f64;
                    }
                }
            }

            // M[i, j] = dr[i, j] * (q_i . k_j) for j <= i
            let mut m_mat = vec![0.0f64; c_len * c_len];
            for i in 0..c_len {
                let qi = &q[((chunk_start + i) * hk + hk_i) * dk..][..dk];
                for j in 0..=i {
                    let kj = &k[((chunk_start + j) * hk + hk_i) * dk..][..dk];
                    let qk: f64 = qi
                        .iter()
                        .zip(kj.iter())
                        .map(|(&x, &y)| x as f64 * y as f64)
                        .sum();
                    m_mat[i * c_len + j] = dr[i * c_len + j] * qk;
                }
            }

            // Uc[i, dv] = U0[i, dv] - (Kt[i, :] @ S^T)[dv]
            // Y[i, dv]  = (M @ U0)[i, dv] + ((cumg[i] * q_i - (M @ Kt)[i, :]) @ S^T)[dv]
            let s_head = &mut state_f64[hv_i * dv * dk..(hv_i + 1) * dv * dk];

            // Compute Uc = U0 - Kt @ S^T (shape [c_len, dv])
            let mut uc = vec![0.0f64; c_len * dv];
            for i in 0..c_len {
                for d_v in 0..dv {
                    let mut ks = 0.0f64;
                    let s_row = &s_head[d_v * dk..(d_v + 1) * dk];
                    for d_k in 0..dk {
                        ks += kt[i * dk + d_k] * s_row[d_k];
                    }
                    uc[i * dv + d_v] = u0[i * dv + d_v] - ks;
                }
            }

            // Output Y[i, dv] = sum_{j<=i} M[i,j] * Uc[j, dv] + cumg[i] * (q_i . S[dv, :])
            for i in 0..c_len {
                let qi = &q[((chunk_start + i) * hk + hk_i) * dk..][..dk];
                let out_row = &mut out[((chunk_start + i) * hv + hv_i) * dv..][..dv];
                for d_v in 0..dv {
                    let s_row = &s_head[d_v * dk..(d_v + 1) * dk];
                    let mut qs = 0.0f64;
                    for d_k in 0..dk {
                        qs += qi[d_k] as f64 * s_row[d_k];
                    }
                    let mut intra = 0.0f64;
                    for j in 0..=i {
                        intra += m_mat[i * c_len + j] * uc[j * dv + d_v];
                    }
                    out_row[d_v] = (cumg[i] * qs + intra) as f32;
                }
            }

            // Update recurrent state: S = cumg_last * S + sum_i (ratio_last[i] * Uc[i]) outer k_i
            let cumg_last = cumg[c_len - 1];
            let lcg_last = lcg[c_len - 1];
            for s in s_head.iter_mut() {
                *s *= cumg_last;
            }
            for i in 0..c_len {
                let ratio_last = (lcg_last - lcg[i]).exp();
                let ki = &k[((chunk_start + i) * hk + hk_i) * dk..][..dk];
                for d_v in 0..dv {
                    let scale = ratio_last * uc[i * dv + d_v];
                    let s_row = &mut s_head[d_v * dk..(d_v + 1) * dk];
                    for d_k in 0..dk {
                        s_row[d_k] += scale * ki[d_k] as f64;
                    }
                }
            }
        }

        chunk_start += c_len;
    }

    for (dst, &src) in state.iter_mut().zip(state_f64.iter()) {
        *dst = src as f32;
    }
    Ok(())
}

pub fn rmsnorm_gated(
    x: &[f32],
    z: &[f32],
    w: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if rows == 0
        || cols == 0
        || x.len() != rows * cols
        || z.len() != rows * cols
        || w.len() != cols
        || out.len() != x.len()
    {
        return Err(OpsError::Shape("rmsnorm_gated dimension mismatch".into()));
    }
    for r in 0..rows {
        let x_row = &x[r * cols..(r + 1) * cols];
        let z_row = &z[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        let mean_sq = x_row
            .iter()
            .map(|&v| {
                let vf = v as f64;
                vf * vf
            })
            .sum::<f64>()
            / cols as f64;
        let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
        for c in 0..cols {
            let normed = (x_row[c] as f64) * inv_rms * (w[c] as f64);
            out_row[c] = (normed * silu_f64(z_row[c] as f64)) as f32;
        }
    }
    Ok(())
}

/// Deinterleave `q_proj [seq_len, num_q_heads, 2 * head_dim]` into
/// `q [seq_len, num_q_heads, head_dim]` and `gate [seq_len, num_q_heads, head_dim]`.
pub fn deinterleave_q_gate(
    q_proj: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    head_dim: usize,
    q_out: &mut [f32],
    gate_out: &mut [f32],
) -> Result<(), OpsError> {
    let total_heads = seq_len * num_q_heads;
    if q_proj.len() != total_heads * 2 * head_dim
        || q_out.len() != total_heads * head_dim
        || gate_out.len() != total_heads * head_dim
    {
        return Err(OpsError::Shape(
            "deinterleave_q_gate dimension mismatch".into(),
        ));
    }
    for idx in 0..total_heads {
        let src = &q_proj[idx * 2 * head_dim..(idx + 1) * 2 * head_dim];
        q_out[idx * head_dim..(idx + 1) * head_dim].copy_from_slice(&src[..head_dim]);
        gate_out[idx * head_dim..(idx + 1) * head_dim].copy_from_slice(&src[head_dim..]);
    }
    Ok(())
}

pub fn partial_rope_inplace(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    start_pos: usize,
    rope_theta: f32,
) -> Result<(), OpsError> {
    if rotary_dim > head_dim
        || !rotary_dim.is_multiple_of(2)
        || x.len() != seq_len * num_heads * head_dim
    {
        return Err(OpsError::Shape(format!(
            "partial_rope mismatch: len={}, seq={}, heads={}, head_dim={}, rotary_dim={}",
            x.len(),
            seq_len,
            num_heads,
            head_dim,
            rotary_dim
        )));
    }
    let half = rotary_dim / 2;
    let theta = rope_theta as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64))
        .collect();

    for t in 0..seq_len {
        let pos = (start_pos + t) as f64;
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                let (s, c) = angle.sin_cos();
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half] as f64;
                x[base + i] = (x0 * c - x1 * s) as f32;
                x[base + i + half] = (x1 * c + x0 * s) as f32;
            }
        }
    }
    Ok(())
}

/// Grouped-query causal SDPA.
/// - `q`: `[q_len, num_q_heads, head_dim]`
/// - `k_cache`, `v_cache`: head-major `[num_kv_heads, kv_stride, head_dim]` with `kv_len <= kv_stride`
/// - Query `t` attends to keys `0 ..= min(causal_offset + t, kv_len - 1)`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_sdpa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_len: usize,
    kv_len: usize,
    kv_stride: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    causal_offset: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if num_q_heads == 0
        || num_kv_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
        || kv_len == 0
        || kv_len > kv_stride
        || q.len() != q_len * num_q_heads * head_dim
        || out.len() != q.len()
        || k_cache.len() < num_kv_heads * kv_stride * head_dim
        || v_cache.len() < num_kv_heads * kv_stride * head_dim
    {
        return Err(OpsError::Shape("gqa_sdpa dimension mismatch".into()));
    }
    let gqa_factor = num_q_heads / num_kv_heads;
    let scale_f64 = scale as f64;

    for t in 0..q_len {
        let max_k = (causal_offset + t + 1).min(kv_len);
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_factor;
            let q_vec = &q[(t * num_q_heads + qh) * head_dim..][..head_dim];
            let k_head_base = kvh * kv_stride * head_dim;
            let v_head_base = kvh * kv_stride * head_dim;

            let mut scores = vec![0.0f64; max_k];
            let mut max_score = f64::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate() {
                let k_vec = &k_cache[k_head_base + ki * head_dim..][..head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (q_vec[d] as f64) * (k_vec[d] as f64);
                }
                let s = dot * scale_f64;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f64;
            for s in scores.iter_mut() {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;

            let out_vec = &mut out[(t * num_q_heads + qh) * head_dim..][..head_dim];
            let mut acc = vec![0.0f64; head_dim];
            for (ki, &w) in scores.iter().enumerate() {
                let p = w * inv_sum;
                let v_vec = &v_cache[v_head_base + ki * head_dim..][..head_dim];
                for d in 0..head_dim {
                    acc[d] += p * (v_vec[d] as f64);
                }
            }
            for d in 0..head_dim {
                out_vec[d] = acc[d] as f32;
            }
        }
    }
    Ok(())
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), OpsError> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(OpsError::Shape("swiglu length mismatch".into()));
    }
    for i in 0..gate.len() {
        out[i] = (silu_f64(gate[i] as f64) * (up[i] as f64)) as f32;
    }
    Ok(())
}

pub fn sigmoid_mul(x: &[f32], gate: &[f32], out: &mut [f32]) -> Result<(), OpsError> {
    if x.len() != gate.len() || x.len() != out.len() {
        return Err(OpsError::Shape("sigmoid_mul length mismatch".into()));
    }
    for i in 0..x.len() {
        out[i] = ((x[i] as f64) * sigmoid_f64(gate[i] as f64)) as f32;
    }
    Ok(())
}

pub fn residual_add(dst: &mut [f32], src: &[f32]) -> Result<(), OpsError> {
    if dst.len() != src.len() {
        return Err(OpsError::Shape("residual_add length mismatch".into()));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d as f64 + s as f64) as f32;
    }
    Ok(())
}

/// Compute `logsumexp(logits)` and `log_softmax` in `f64` precision.
pub fn log_softmax_and_lse(logits: &[f32]) -> Result<(f64, Vec<f64>), OpsError> {
    if logits.is_empty() {
        return Err(OpsError::Shape("empty logits".into()));
    }
    let max_val = logits
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits.iter().map(|&v| (v as f64 - max_val).exp()).sum();
    let lse = max_val + sum_exp.ln();
    let log_probs = logits.iter().map(|&v| v as f64 - lse).collect();
    Ok((lse, log_probs))
}

/// Standard Salmon et al. (2011) Philox-4x32-10 counter-based PRNG.
/// Identical bit-for-bit on CPU and Metal GPU.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    for _ in 0..10 {
        let p0 = (ctr[0] as u64) * (M0 as u64);
        let p1 = (ctr[2] as u64) * (M1 as u64);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

/// Uniform `f32` in `(0, 1)` derived deterministically from `(seed, step)` via Philox-4x32-10.
#[inline]
pub fn philox_uniform_f32(seed: u64, step: u64) -> f32 {
    let ctr = [step as u32, (step >> 32) as u32, 0, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32_10(ctr, key);
    let mantissa = out[0] >> 8; // 24 uniform bits
    (mantissa as f32 + 0.5) * (1.0 / 16_777_216.0)
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub step: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
            step: 0,
        }
    }
}

pub fn sample_token(
    logits: &[f32],
    recent_tokens: &[u32],
    params: &SamplingParams,
) -> Result<u32, OpsError> {
    if logits.is_empty() {
        return Err(OpsError::Shape(
            "sample_token called with empty logits".into(),
        ));
    }

    let mut adjusted: Vec<f32> = logits.to_vec();
    if (params.repetition_penalty - 1.0).abs() > 1e-7 && !recent_tokens.is_empty() {
        let pen = params.repetition_penalty;
        let seen: HashSet<u32> = recent_tokens.iter().copied().collect();
        for tok in seen {
            if let Some(slot) = adjusted.get_mut(tok as usize) {
                if *slot > 0.0 {
                    *slot /= pen;
                } else {
                    *slot *= pen;
                }
            }
        }
    }

    // Greedy path: exact argmax (lowest index on tie).
    if params.temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in adjusted.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        return Ok(best_idx as u32);
    }

    let inv_temp = 1.0 / (params.temperature as f64);
    let mut max_scaled = f64::NEG_INFINITY;
    for &v in &adjusted {
        let s = (v as f64) * inv_temp;
        if s > max_scaled {
            max_scaled = s;
        }
    }

    let mut probs: Vec<f64> = adjusted
        .iter()
        .map(|&v| ((v as f64) * inv_temp - max_scaled).exp())
        .collect();
    let sum_all: f64 = probs.iter().sum();
    let max_prob = 1.0 / sum_all; // exp(max_scaled - max_scaled) / sum_all

    // Apply min_p filter relative to peak probability.
    let min_p_thresh = if params.min_p > 0.0 {
        (params.min_p as f64) * max_prob
    } else {
        0.0
    };
    for p in probs.iter_mut() {
        *p /= sum_all;
        if *p < min_p_thresh {
            *p = 0.0;
        }
    }

    let u = philox_uniform_f32(params.seed, params.step) as f64;

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut indexed: Vec<(usize, f64)> = probs
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.0)
            .map(|(i, &p)| (i, p))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut kept = Vec::new();
        let mut cum = 0.0f64;
        for (idx, p) in indexed {
            kept.push((idx, p));
            cum += p;
            if cum >= params.top_p as f64 {
                break;
            }
        }
        let target = u * cum;
        let mut acc = 0.0f64;
        for &(idx, p) in &kept {
            acc += p;
            if acc >= target {
                return Ok(idx as u32);
            }
        }
        return Ok(kept.last().map(|&(i, _)| i).unwrap_or(0) as u32);
    }

    // Standard min_p + temperature draw in canonical token-index order (matches GPU block scan).
    let kept_sum: f64 = probs.iter().sum();
    let target = u * kept_sum;
    let mut acc = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            acc += p;
            if acc >= target {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}
