//! BF12 (`E4M7` = `BF8 + M4` progressive split) decode GEMV, fused SwiGLU GEMV,
//! and Cauchy-Schwarz `lm_head` screening (exact relative to BF12 weights for greedy
//! argmax and `min_p` candidate supersets; sub-window weights `< exp_base` flush to `0.0`).
//!
//! # Encoding (`12.0 bits/weight` = `75%` of BF16)
//!
//! For any `[rows, cols]` BF16 weight matrix with `cols % 16 == 0`:
//! - Each row `r` stores a single `exp_base[r] in [1..=240]` defining a 15-exponent
//!   window `[exp_base ..= exp_base + 14]` (`2^15 = 32,768x` intra-row dynamic range).
//! - **Plane 0 (`bf8`, `[rows, cols]` bytes, `50%` of BF16):**
//!   `bf8_byte = (sign << 7) | (e4 << 3) | (mant >> 4)` where `e4 = 1..=15` represents
//!   `exp = exp_base + e4 - 1`, and `e4 == 0` (`bf8_byte == 0`) represents exact `0.0f`.
//! - **Plane 1 (`m4`, `[rows, cols / 2]` bytes, `25%` of BF16):**
//!   packed little-endian 4-bit nibbles `mant & 0x0F` (low nibble = even col, high = odd).
//!
//! # Exact Cauchy-Schwarz `lm_head` Screening (`BF8 + M4`)
//!
//! **Input contract:** `x` MUST be RMSNorm'd with `||x / g||_2 <= sqrt(H)` using the exact
//! folded RMSNorm scale `g` supplied to [`Bf12PackedHost::compute_cs_radii_f16`] or
//! [`compute_cs_radii_f16_rows_into`].
//!
//! **Certificate scope:** Guarantees **100% mathematical exactness to `BF12`** (bit-identical
//! to `BF16` on every row whose non-zero weights lie inside its 15-exponent window, and exact
//! to `BF12` on rows with sub-window underflows).
//!
//! - At pack time we precompute an analytical Higham-style IEEE-754 dot-product error radius
//!   in `f64`:
//!   `r_v = (||(w_v^(BF12) - w_v^(BF8_mid)) * g||_2 + 2 * d_max * 6e-8 * ||w_v^(BF12) * g||_2) * sqrt(H) * 1.0001 + 1e-6`,
//!   with `d_max = H.div_ceil(32) + 16`, rounded **up** to `f16`.
//! - Stage 1 (`lm_head_bf8_cs_screen`) streams ONLY Plane 0 (`bf8`, `50%` of BF16 bytes)
//!   with exact midpoint reconstruction (`m4 = 7.5`), writing exact FP32 `z_hat_f32` plus
//!   per-block `block_l_max`/`block_u_max` (zero device atomics, zero FP16 underflow).
//! - Stage 2 (`lm_head_cs_collect_candidates`) performs a 1-TG hierarchical scan of
//!   `block_u_max` and surviving rows against `global_L_max + cutoff_delta` (`0.0` greedy,
//!   `T * ln(min_p)` for `min_p`), writing the unclamped survivor count to `cand_count`.
//! - Stage 3a + 3b (`lm_head_m4_cs_refine_greedy` + `lm_head_m4_cs_refine_reduce`) evaluates
//!   `BF8 + M4` across 32 TGs (256 concurrent simdgroups, automatically falling back to a
//!   full-vocab exact BF12 scan if `cand_count > max_candidates`) and merges the 32 partials
//!   in 1 simdgroup with zero CPU-GPU sync.

use half::{bf16, f16};

use crate::{ComputeEncoder, ComputePipeline, GpuTiming, MetalBuffer, MetalContext, MetalError};

/// Vocabulary rows processed per threadgroup in `lm_head_bf8_cs_screen`.
pub const BF12_CS_ROWS_PER_TG: usize = 128;

/// Threadgroup count for multi-TG Stage 3a refinement (`32 TGs * 8 simdgroups = 256 simdgroups`).
pub const BF12_CS_REFINE_TGS: usize = 32;

/// Threads per threadgroup for Stage 3a refinement (`8` simdgroups).
pub const BF12_CS_REFINE_THREADS: usize = 256;

/// Output row tile height (`M`) per threadgroup in BF12 prefill GEMMs (`BM=32`).
pub const BF12_GEMM_BM: usize = 32;

/// Output column tile width (`N`) per threadgroup in `gemm_bf12_f32` and `gemm_bf12_f32_split4`.
pub const BF12_GEMM_BN: usize = 32;

/// SwiGLU output column tile width per threadgroup in `gemm_bf12_f32_swiglu_interleaved`
/// (`BN_W = 32` interleaved weight rows -> `16` SwiGLU output columns).
pub const BF12_GEMM_SWIGLU_BN: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12EmbedGatherParams {
    vocab_size: u32,
    hidden_size: u32,
    seq_len: u32,
    aligned_vec16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12GemmParams {
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    align_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12GemmSplit4Params {
    rows: u32,
    in_dim: u32,
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    align_flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12GemmSwigluParams {
    rows: u32,
    inter_dim: u32,
    in_dim: u32,
    align_flags: u32,
}

#[inline]
fn bf12_gemm_align_flags(bf8_off: usize, m4_off: usize, x_off: usize, in_dim: usize) -> u32 {
    let x_vec4 = u32::from(x_off.is_multiple_of(16) && in_dim.is_multiple_of(4));
    let w_vec16 = u32::from(
        bf8_off.is_multiple_of(16) && m4_off.is_multiple_of(8) && in_dim.is_multiple_of(16),
    );
    x_vec4 | (w_vec16 << 1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12GemvParams {
    rows: u32,
    cols: u32,
    aligned_vec16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12SwigluParams {
    inter_dim: u32,
    in_dim: u32,
    aligned_vec16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf8CsScreenParams {
    vocab_size: u32,
    hidden_size: u32,
    aligned_vec16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CsCollectParams {
    vocab_size: u32,
    num_blocks: u32,
    max_candidates: u32,
    cutoff_delta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12RefineParams {
    vocab_size: u32,
    hidden_size: u32,
    max_candidates: u32,
    aligned_vec16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf12RefinePartial {
    max_logit: f32,
    argmax_idx: u32,
}

/// Output emitted by `lm_head_m4_cs_refine_reduce` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bf12GreedyResult {
    pub argmax_idx: u32,
    pub max_logit: f32,
    pub cand_count: u32,
    pub _pad: u32,
}

/// Compression and accuracy diagnostics reported when packing BF16 weights into BF12.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bf12PackStats {
    pub rows: usize,
    pub cols: usize,
    pub total_weights: usize,
    pub exact_weights: usize,
    pub underflow_weights: usize,
    pub max_row_rel_l2_err: f64,
    pub global_rel_l2_err: f64,
    pub bf12_bytes: usize,
    pub bf16_bytes: usize,
}

/// Round a non-negative `f64` radius **up** to the smallest representable `f16 >= val`.
#[inline]
fn f64_to_f16_round_up(val: f64) -> f16 {
    if !val.is_finite() || val >= f16::MAX.to_f64() {
        return f16::INFINITY;
    }
    if val <= 0.0 {
        return f16::ZERO;
    }
    let h = f16::from_f64(val);
    if h.to_f64() < val {
        f16::from_bits(h.to_bits().saturating_add(1))
    } else {
        h
    }
}

/// Analytical Higham-style IEEE-754 Cauchy-Schwarz error radius rounded **up** to `f16`.
///
/// Accounts for BOTH:
/// - Exact BF8-midpoint vs BF12 quantization error `||(w_bf12 - w_mid) * g||_2 * sqrt(cols)`
/// - Worst-case FP32 dot-product rounding across both Pass 1 and Pass 3 (`2 * d_max * 6e-8 * ||w_bf12 * g||_2 * sqrt(cols)`
///   where `d_max = cols.div_ceil(32) + 16` bounds the accumulation tree depth of both the
///   vectorized `uint4` and scalar fallback paths), plus RMSNorm `rsqrt` margin (`* 1.0001 + 1e-6`).
#[inline]
fn higham_cs_radius_f16(diff_sq: f64, w_g_sq: f64, cols: usize) -> f16 {
    let d_max = cols.div_ceil(32) + 16;
    let sqrt_h = (cols as f64).sqrt();
    let r_safe =
        (diff_sq.sqrt() + (2.0 * (d_max as f64) * 6.0e-8) * w_g_sq.sqrt()) * sqrt_h * 1.0001 + 1e-6;
    f64_to_f16_round_up(r_safe)
}

/// Exact bit-for-bit CPU decoder matching Metal `unpack_bf12x4_*`.
#[inline]
pub fn decode_bf12_weight(bf8_byte: u8, m4_nibble: u8, exp_base: u8) -> f32 {
    if bf8_byte == 0 {
        return 0.0;
    }
    let bu = u32::from(bf8_byte);
    let eb = u32::from(exp_base.max(1));
    let exp_bias = (eb - 1) << 23;
    let bits = ((bu & 0x80) << 24)
        | (((bu & 0x7F) << 20) + exp_bias)
        | (u32::from(m4_nibble & 0x0F) << 16);
    f32::from_bits(bits)
}

/// Exact bit-for-bit CPU decoder matching Metal `unpack_bf8x4_mid` (`m4 = 7.5 = 0x00078000`).
#[inline]
pub fn decode_bf8_mid_weight(bf8_byte: u8, exp_base: u8) -> f32 {
    if bf8_byte == 0 {
        return 0.0;
    }
    let bu = u32::from(bf8_byte);
    let eb = u32::from(exp_base.max(1));
    let exp_bias_mid = ((eb - 1) << 23) | 0x0007_8000;
    let bits = ((bu & 0x80) << 24) | (((bu & 0x7F) << 20) + exp_bias_mid);
    f32::from_bits(bits)
}

/// Host-side packed BF12 (`BF8 + M4`) weight planes + row exponents + error statistics.
pub struct Bf12PackedHost {
    pub bf8: Vec<u8>,
    pub m4: Vec<u8>,
    pub exp_base: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub stats: Bf12PackStats,
}

impl Bf12PackedHost {
    /// Pack a row-major `[rows, cols]` BF16 matrix (`cols % 16 == 0`) into BF12 split planes.
    pub fn pack_bf16(w_bf16: &[bf16], rows: usize, cols: usize) -> Result<Self, MetalError> {
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| MetalError::Shape("BF12 matrix dimensions overflow".into()))?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(16) || w_bf16.len() != total {
            return Err(MetalError::Shape(format!(
                "Bf12PackedHost::pack_bf16 requires rows>0, cols>0, cols%16==0, and w.len()==rows*cols (got rows={rows}, cols={cols}, len={})",
                w_bf16.len()
            )));
        }

        let half_cols = cols / 2;
        let mut bf8 = vec![0u8; total];
        let mut m4 = vec![0u8; rows * half_cols];
        let mut exp_base = vec![1u8; rows];

        let mut exact_weights = 0usize;
        let mut underflow_weights = 0usize;
        let mut max_row_rel_l2_err = 0.0f64;
        let mut global_err_sq = 0.0f64;
        let mut global_ref_sq = 0.0f64;

        for r in 0..rows {
            let row_slice = &w_bf16[r * cols..(r + 1) * cols];
            let mut max_exp = 0u8;
            for &w in row_slice {
                let bits = w.to_bits();
                let exp = ((bits >> 7) & 0xFF) as u8;
                if exp == 0xFF {
                    return Err(MetalError::Shape(format!(
                        "non-finite BF16 weight at row {r} (bits=0x{bits:04X})"
                    )));
                }
                if exp > max_exp {
                    max_exp = exp;
                }
            }

            let eb = if max_exp == 0 {
                1u8
            } else {
                max_exp.saturating_sub(14).max(1)
            };
            exp_base[r] = eb;

            let bf8_row = &mut bf8[r * cols..(r + 1) * cols];
            let m4_row = &mut m4[r * half_cols..(r + 1) * half_cols];
            let mut row_err_sq = 0.0f64;
            let mut row_ref_sq = 0.0f64;

            for (pair, m4_slot) in m4_row.iter_mut().enumerate() {
                let c0 = pair * 2;
                let c1 = c0 + 1;

                let (b0, n0, ex0, uf0, e0, ref0) = encode_single_bf16(row_slice[c0], eb);
                let (b1, n1, ex1, uf1, e1, ref1) = encode_single_bf16(row_slice[c1], eb);

                bf8_row[c0] = b0;
                bf8_row[c1] = b1;
                *m4_slot = (n0 & 0x0F) | ((n1 & 0x0F) << 4);

                exact_weights += ex0 + ex1;
                underflow_weights += uf0 + uf1;
                row_err_sq += e0 * e0 + e1 * e1;
                row_ref_sq += ref0 * ref0 + ref1 * ref1;
            }

            if row_ref_sq > 0.0 {
                let rel = (row_err_sq / row_ref_sq).sqrt();
                if rel > max_row_rel_l2_err {
                    max_row_rel_l2_err = rel;
                }
            }
            global_err_sq += row_err_sq;
            global_ref_sq += row_ref_sq;
        }

        let global_rel_l2_err = if global_ref_sq > 0.0 {
            (global_err_sq / global_ref_sq).sqrt()
        } else {
            0.0
        };
        let bf12_bytes = bf8.len() + m4.len() + exp_base.len();
        let bf16_bytes = total * 2;

        Ok(Self {
            bf8,
            m4,
            exp_base,
            rows,
            cols,
            stats: Bf12PackStats {
                rows,
                cols,
                total_weights: total,
                exact_weights,
                underflow_weights,
                max_row_rel_l2_err,
                global_rel_l2_err,
                bf12_bytes,
                bf16_bytes,
            },
        })
    }

    /// Pack separate `gate [inter_dim, in_dim]` and `up [inter_dim, in_dim]` BF16 matrices
    /// directly into row-interleaved `[2 * inter_dim, in_dim]` BF12 planes (`row 2*r = gate`,
    /// `row 2*r + 1 = up`) for `gemv_bf12_swiglu`.
    pub fn pack_gate_up_bf16(
        gate: &[bf16],
        up: &[bf16],
        inter_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MetalError> {
        let expected = inter_dim
            .checked_mul(in_dim)
            .ok_or_else(|| MetalError::Shape("pack_gate_up_bf16 size overflow".into()))?;
        if inter_dim == 0
            || in_dim == 0
            || !in_dim.is_multiple_of(16)
            || gate.len() != expected
            || up.len() != expected
        {
            return Err(MetalError::Shape(format!(
                "pack_gate_up_bf16 shape mismatch: gate={}, up={}, inter={inter_dim}, in={in_dim}",
                gate.len(),
                up.len()
            )));
        }

        let rows = inter_dim * 2;
        let total = rows * in_dim;
        let half_cols = in_dim / 2;
        let mut bf8 = vec![0u8; total];
        let mut m4 = vec![0u8; rows * half_cols];
        let mut exp_base = vec![1u8; rows];

        let mut exact_weights = 0usize;
        let mut underflow_weights = 0usize;
        let mut max_row_rel_l2_err = 0.0f64;
        let mut global_err_sq = 0.0f64;
        let mut global_ref_sq = 0.0f64;

        for r in 0..inter_dim {
            for (kind, src_mat) in [(0usize, gate), (1usize, up)] {
                let dst_row = r * 2 + kind;
                let row_slice = &src_mat[r * in_dim..(r + 1) * in_dim];
                let mut max_exp = 0u8;
                for &w in row_slice {
                    let bits = w.to_bits();
                    let exp = ((bits >> 7) & 0xFF) as u8;
                    if exp == 0xFF {
                        return Err(MetalError::Shape(format!(
                            "non-finite BF16 weight in gate/up row {r} (bits=0x{bits:04X})"
                        )));
                    }
                    if exp > max_exp {
                        max_exp = exp;
                    }
                }

                let eb = if max_exp == 0 {
                    1u8
                } else {
                    max_exp.saturating_sub(14).max(1)
                };
                exp_base[dst_row] = eb;

                let bf8_row = &mut bf8[dst_row * in_dim..(dst_row + 1) * in_dim];
                let m4_row = &mut m4[dst_row * half_cols..(dst_row + 1) * half_cols];
                let mut row_err_sq = 0.0f64;
                let mut row_ref_sq = 0.0f64;

                for (pair, m4_slot) in m4_row.iter_mut().enumerate() {
                    let c0 = pair * 2;
                    let c1 = c0 + 1;
                    let (b0, n0, ex0, uf0, e0, ref0) = encode_single_bf16(row_slice[c0], eb);
                    let (b1, n1, ex1, uf1, e1, ref1) = encode_single_bf16(row_slice[c1], eb);
                    bf8_row[c0] = b0;
                    bf8_row[c1] = b1;
                    *m4_slot = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
                    exact_weights += ex0 + ex1;
                    underflow_weights += uf0 + uf1;
                    row_err_sq += e0 * e0 + e1 * e1;
                    row_ref_sq += ref0 * ref0 + ref1 * ref1;
                }

                if row_ref_sq > 0.0 {
                    let rel = (row_err_sq / row_ref_sq).sqrt();
                    if rel > max_row_rel_l2_err {
                        max_row_rel_l2_err = rel;
                    }
                }
                global_err_sq += row_err_sq;
                global_ref_sq += row_ref_sq;
            }
        }

        let global_rel_l2_err = if global_ref_sq > 0.0 {
            (global_err_sq / global_ref_sq).sqrt()
        } else {
            0.0
        };
        let bf12_bytes = bf8.len() + m4.len() + exp_base.len();
        let bf16_bytes = total * 2;

        Ok(Self {
            bf8,
            m4,
            exp_base,
            rows,
            cols: in_dim,
            stats: Bf12PackStats {
                rows,
                cols: in_dim,
                total_weights: total,
                exact_weights,
                underflow_weights,
                max_row_rel_l2_err,
                global_rel_l2_err,
                bf12_bytes,
                bf16_bytes,
            },
        })
    }

    /// Decode all weights to `f32` using the exact same bit formula as Metal `unpack_bf12x4_*`.
    pub fn unpack_bf12_f32(&self) -> Vec<f32> {
        let half_cols = self.cols / 2;
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let eb = self.exp_base[r];
            let bf8_row = &self.bf8[r * self.cols..(r + 1) * self.cols];
            let m4_row = &self.m4[r * half_cols..(r + 1) * half_cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for (pair, &packed) in m4_row.iter().enumerate() {
                let c0 = pair * 2;
                dst[c0] = decode_bf12_weight(bf8_row[c0], packed & 0x0F, eb);
                dst[c0 + 1] = decode_bf12_weight(bf8_row[c0 + 1], packed >> 4, eb);
            }
        }
        out
    }

    /// Decode Plane 0 (`bf8`) coarse midpoint weights to `f32` matching Metal `unpack_bf8x4_mid`.
    pub fn unpack_bf8_mid_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let eb = self.exp_base[r];
            let bf8_row = &self.bf8[r * self.cols..(r + 1) * self.cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for (d, &b) in dst.iter_mut().zip(bf8_row.iter()) {
                *d = decode_bf8_mid_weight(b, eb);
            }
        }
        out
    }

    /// Precompute analytical Higham-style IEEE-754 per-row Cauchy-Schwarz error radii in `f64`,
    /// rounded **up** to `f16`:
    ///
    /// `r_v = (||(w_v^(BF12) - w_v^(BF8_mid)) * g||_2 + 2 * d_max * 6e-8 * ||w_v^(BF12) * g||_2) * sqrt(cols) * 1.0001 + 1e-6`
    ///
    /// where `g[c] = final_norm_w[c] + (1.0 if add_one else 0.0)` and `d_max = cols.div_ceil(32) + 16`.
    ///
    /// **Contract:** Callers must pass RMSNorm'd inputs `x` satisfying `||x / g||_2 <= sqrt(cols)`
    /// for this exact `g`. The resulting certificate guarantees **100% exactness to `BF12`**
    /// (not `BF16` on rows containing sub-window weight underflows).
    pub fn compute_cs_radii_f16(
        &self,
        final_norm_w: &[f32],
        add_one: bool,
    ) -> Result<(Vec<f16>, f32, f32), MetalError> {
        if final_norm_w.len() != self.cols {
            return Err(MetalError::Shape(format!(
                "compute_cs_radii_f16 norm_w length mismatch: expected {}, got {}",
                self.cols,
                final_norm_w.len()
            )));
        }

        let offset = if add_one { 1.0f64 } else { 0.0f64 };
        let g: Vec<f64> = final_norm_w
            .iter()
            .map(|&w| f64::from(w) + offset)
            .collect();
        let half_cols = self.cols / 2;

        let mut radii = Vec::with_capacity(self.rows);
        let mut max_r = 0.0f32;
        let mut sum_r = 0.0f64;

        for r in 0..self.rows {
            let eb = self.exp_base[r];
            let bf8_row = &self.bf8[r * self.cols..(r + 1) * self.cols];
            let m4_row = &self.m4[r * half_cols..(r + 1) * half_cols];

            let mut diff_sq = 0.0f64;
            let mut w_g_sq = 0.0f64;
            for (pair, &packed) in m4_row.iter().enumerate() {
                let c0 = pair * 2;
                let c1 = c0 + 1;

                let w0 = f64::from(decode_bf12_weight(bf8_row[c0], packed & 0x0F, eb));
                let m0 = f64::from(decode_bf8_mid_weight(bf8_row[c0], eb));
                let g0 = g[c0];
                let d0 = (w0 - m0) * g0;
                let wg0 = w0 * g0;

                let w1 = f64::from(decode_bf12_weight(bf8_row[c1], packed >> 4, eb));
                let m1 = f64::from(decode_bf8_mid_weight(bf8_row[c1], eb));
                let g1 = g[c1];
                let d1 = (w1 - m1) * g1;
                let wg1 = w1 * g1;

                diff_sq += d0 * d0 + d1 * d1;
                w_g_sq += wg0 * wg0 + wg1 * wg1;
            }

            let r_f16 = higham_cs_radius_f16(diff_sq, w_g_sq, self.cols);
            let rf = r_f16.to_f32();
            if rf > max_r {
                max_r = rf;
            }
            sum_r += f64::from(rf);
            radii.push(r_f16);
        }

        let mean_r = if self.rows > 0 {
            (sum_r / self.rows as f64) as f32
        } else {
            0.0
        };
        Ok((radii, max_r, mean_r))
    }
}

#[inline]
fn encode_single_bf16(w: bf16, exp_base: u8) -> (u8, u8, usize, usize, f64, f64) {
    let bits = w.to_bits();
    let sign = ((bits >> 15) & 1) as u8;
    let exp = ((bits >> 7) & 0xFF) as u8;
    let mant = (bits & 0x7F) as u8;
    let ref_val = f64::from(w.to_f32());

    if exp == 0 {
        // Exact +0.0 / -0.0 (or BF16 subnormal < 2^-126 flushed to 0.0).
        let is_exact = usize::from(mant == 0);
        let is_uf = 1 - is_exact;
        return (0, 0, is_exact, is_uf, ref_val, ref_val);
    }
    if exp < exp_base {
        return (0, 0, 0, 1, ref_val, ref_val);
    }

    let e4 = exp - exp_base + 1;
    debug_assert!((1..=15).contains(&e4));
    let bf8_byte = (sign << 7) | (e4 << 3) | (mant >> 4);
    let m4_nib = mant & 0x0F;
    (bf8_byte, m4_nib, 1, 0, 0.0, ref_val)
}

#[inline]
fn encode_u16_bf16_fast(bits: u16, exp_base: u8) -> (u8, u8) {
    let exp = ((bits >> 7) & 0xFF) as u8;
    if exp < exp_base {
        return (0, 0);
    }
    let sign = ((bits >> 15) & 1) as u8;
    let mant = (bits & 0x7F) as u8;
    let e4 = exp - exp_base + 1;
    debug_assert!((1..=15).contains(&e4));
    ((sign << 7) | (e4 << 3) | (mant >> 4), mant & 0x0F)
}

/// Fast zero-allocation streaming packer from raw little-endian BF16 bytes (`[rows, cols]`,
/// `cols % 16 == 0`) directly into caller-owned BF12 slab slices (`bf8_dst`, `m4_dst`, `eb_dst`),
/// returning the exact worst-case per-row relative L2 error (`0.0` when all non-zero weights lie
/// inside each row's 15-exponent window).
///
/// Only rows containing at least one non-zero underflow (`exp < exp_base`) run the FP64 L2
/// check, giving 100% exact safety-gate verification at virtually zero CPU overhead on normal
/// checkpoints (`>99.98%` exact weights on `Qwen/Qwen3.5-4B`).
pub fn pack_bf16_le_bytes_checked_into(
    bf16_le: &[u8],
    rows: usize,
    cols: usize,
    bf8_dst: &mut [u8],
    m4_dst: &mut [u8],
    eb_dst: &mut [u8],
) -> Result<f64, MetalError> {
    if cols == 0 || !cols.is_multiple_of(16) {
        return Err(MetalError::Shape(format!(
            "pack_bf16_le_bytes_checked_into requires cols>0 and cols%16==0 (got cols={cols})"
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| MetalError::Shape("pack_bf16_le_bytes_checked_into size overflow".into()))?;
    let expected_bf16 = total
        .checked_mul(2)
        .ok_or_else(|| MetalError::Shape("pack_bf16_le_bytes_checked_into byte overflow".into()))?;
    let half_cols = cols / 2;
    let expected_m4 = rows * half_cols;
    if bf16_le.len() != expected_bf16
        || bf8_dst.len() != total
        || m4_dst.len() != expected_m4
        || eb_dst.len() != rows
    {
        return Err(MetalError::Shape(format!(
            "pack_bf16_le_bytes_checked_into length mismatch: rows={rows}, cols={cols}, bf16={}, bf8={}, m4={}, eb={}",
            bf16_le.len(),
            bf8_dst.len(),
            m4_dst.len(),
            eb_dst.len()
        )));
    }
    if rows == 0 {
        return Ok(0.0);
    }

    let mut max_row_rel_l2 = 0.0f64;
    let row_bf16_bytes = cols * 2;
    for (r, (((src_row, bf8_row), m4_row), eb_slot)) in bf16_le
        .chunks_exact(row_bf16_bytes)
        .zip(bf8_dst.chunks_exact_mut(cols))
        .zip(m4_dst.chunks_exact_mut(half_cols))
        .zip(eb_dst.iter_mut())
        .enumerate()
    {
        let mut max_exp = 0u8;
        for &w2 in src_row.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(w2);
            let exp = ((bits >> 7) & 0xFF) as u8;
            if exp == 0xFF {
                return Err(MetalError::Shape(format!(
                    "non-finite BF16 weight at row {r} (bits=0x{bits:04X})"
                )));
            }
            if exp > max_exp {
                max_exp = exp;
            }
        }

        let eb = if max_exp == 0 {
            1u8
        } else {
            max_exp.saturating_sub(14).max(1)
        };
        *eb_slot = eb;

        let mut had_nonzero_underflow = false;
        for ((&pair_bytes, bf8_pair), m4_slot) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bf8_row.as_chunks_mut::<2>().0.iter_mut())
            .zip(m4_row.iter_mut())
        {
            let bits0 = u16::from_le_bytes([pair_bytes[0], pair_bytes[1]]);
            let bits1 = u16::from_le_bytes([pair_bytes[2], pair_bytes[3]]);
            let exp0 = ((bits0 >> 7) & 0xFF) as u8;
            let exp1 = ((bits1 >> 7) & 0xFF) as u8;
            if (exp0 < eb && (bits0 & 0x7FFF) != 0) || (exp1 < eb && (bits1 & 0x7FFF) != 0) {
                had_nonzero_underflow = true;
            }
            let (b0, n0) = encode_u16_bf16_fast(bits0, eb);
            let (b1, n1) = encode_u16_bf16_fast(bits1, eb);
            bf8_pair[0] = b0;
            bf8_pair[1] = b1;
            *m4_slot = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }

        if had_nonzero_underflow {
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for &w2 in src_row.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(w2);
                let val = f64::from(bf16::from_bits(bits).to_f32());
                ref_sq += val * val;
                let exp = ((bits >> 7) & 0xFF) as u8;
                if exp < eb {
                    err_sq += val * val;
                }
            }
            if ref_sq > 0.0 {
                let rel = (err_sq / ref_sq).sqrt();
                if rel > max_row_rel_l2 {
                    max_row_rel_l2 = rel;
                }
            }
        }
    }
    Ok(max_row_rel_l2)
}

/// Fast zero-allocation streaming packer from raw little-endian BF16 bytes (`[rows, cols]`,
/// `cols % 16 == 0`) directly into caller-owned BF12 slab slices (`bf8_dst`, `m4_dst`, `eb_dst`).
///
/// Designed for parallel multi-threaded checkpoint loading (`load_dir`): each worker thread can
/// stream disjoint row stripes straight from safetensors into its slab slices with zero heap
/// allocations and zero synchronization.
pub fn pack_bf16_le_bytes_into(
    bf16_le: &[u8],
    rows: usize,
    cols: usize,
    bf8_dst: &mut [u8],
    m4_dst: &mut [u8],
    eb_dst: &mut [u8],
) -> Result<(), MetalError> {
    let _ = pack_bf16_le_bytes_checked_into(bf16_le, rows, cols, bf8_dst, m4_dst, eb_dst)?;
    Ok(())
}

/// Fast zero-allocation streaming Cauchy-Schwarz radius calculator for packed BF12 `lm_head` rows.
///
/// Takes already-folded RMSNorm weights `norm_w_folded` (i.e. `1.0 + w` for Qwen3.5 zero-centered
/// RMSNorm, or raw `w` for standard RMSNorm), accumulates an analytical Higham-style IEEE-754
/// bound in `f64`:
/// `r_v = (||(w_v^(BF12) - w_v^(BF8_mid)) * g||_2 + 2 * d_max * 6e-8 * ||w_v^(BF12) * g||_2) * sqrt(cols) * 1.0001 + 1e-6`,
/// rounds **up** to `f16`, and writes raw little-endian `f16` bytes directly into `radii_f16_le_dst`.
///
/// **Contract:** Runtime inputs `x` MUST be RMSNorm'd with `||x / g||_2 <= sqrt(cols)` using this
/// exact `norm_w_folded`. The certificate proves **100% exactness to `BF12`** (not `BF16` when
/// rows contain sub-window underflows).
pub fn compute_cs_radii_f16_rows_into(
    bf8: &[u8],
    m4: &[u8],
    exp_base: &[u8],
    rows: usize,
    cols: usize,
    norm_w_folded: &[f32],
    radii_f16_le_dst: &mut [u8],
) -> Result<(), MetalError> {
    if cols == 0 || !cols.is_multiple_of(16) {
        return Err(MetalError::Shape(format!(
            "compute_cs_radii_f16_rows_into requires cols>0 and cols%16==0 (got cols={cols})"
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| MetalError::Shape("compute_cs_radii_f16_rows_into size overflow".into()))?;
    let half_cols = cols / 2;
    let expected_m4 = rows * half_cols;
    let expected_radii = rows
        .checked_mul(2)
        .ok_or_else(|| MetalError::Shape("compute_cs_radii_f16_rows_into byte overflow".into()))?;
    if bf8.len() != total
        || m4.len() != expected_m4
        || exp_base.len() != rows
        || norm_w_folded.len() != cols
        || radii_f16_le_dst.len() != expected_radii
    {
        return Err(MetalError::Shape(format!(
            "compute_cs_radii_f16_rows_into length mismatch: rows={rows}, cols={cols}, bf8={}, m4={}, eb={}, norm={}, dst={}",
            bf8.len(),
            m4.len(),
            exp_base.len(),
            norm_w_folded.len(),
            radii_f16_le_dst.len()
        )));
    }
    if rows == 0 {
        return Ok(());
    }

    for (((bf8_row, m4_row), &eb), dst_f16) in bf8
        .chunks_exact(cols)
        .zip(m4.chunks_exact(half_cols))
        .zip(exp_base.iter())
        .zip(radii_f16_le_dst.as_chunks_mut::<2>().0.iter_mut())
    {
        let mut diff_sq = 0.0f64;
        let mut w_g_sq = 0.0f64;
        for ((&bf8_pair, &packed), &norm_pair) in bf8_row
            .as_chunks::<2>()
            .0
            .iter()
            .zip(m4_row.iter())
            .zip(norm_w_folded.as_chunks::<2>().0.iter())
        {
            let w0 = f64::from(decode_bf12_weight(bf8_pair[0], packed & 0x0F, eb));
            let m0 = f64::from(decode_bf8_mid_weight(bf8_pair[0], eb));
            let g0 = f64::from(norm_pair[0]);
            let d0 = (w0 - m0) * g0;
            let wg0 = w0 * g0;

            let w1 = f64::from(decode_bf12_weight(bf8_pair[1], packed >> 4, eb));
            let m1 = f64::from(decode_bf8_mid_weight(bf8_pair[1], eb));
            let g1 = f64::from(norm_pair[1]);
            let d1 = (w1 - m1) * g1;
            let wg1 = w1 * g1;

            diff_sq += d0 * d0 + d1 * d1;
            w_g_sq += wg0 * wg0 + wg1 * wg1;
        }
        let r_f16 = higham_cs_radius_f16(diff_sq, w_g_sq, cols);
        *dst_f16 = r_f16.to_le_bytes();
    }
    Ok(())
}

/// GPU-resident BF12 (`BF8 + M4`) split-plane matrix for `[rows, cols]` (`cols % 16 == 0`).
pub struct Bf12Matrix {
    pub bf8_buf: MetalBuffer,
    pub m4_buf: MetalBuffer,
    pub exp_base_buf: MetalBuffer,
    pub rows: usize,
    pub cols: usize,
    pub stats: Bf12PackStats,
}

impl Bf12Matrix {
    /// Pack `[rows, cols]` BF16 weights into `StorageModeShared` GPU BF12 split-plane buffers.
    pub fn from_bf16(
        ctx: &MetalContext,
        w_bf16: &[bf16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, MetalError> {
        let packed = Bf12PackedHost::pack_bf16(w_bf16, rows, cols)?;
        Self::from_packed(ctx, &packed, false)
    }

    /// Pack `[rows, cols]` BF16 weights into `StorageModePrivate` GPU BF12 split-plane buffers.
    pub fn from_bf16_private(
        ctx: &MetalContext,
        w_bf16: &[bf16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, MetalError> {
        let packed = Bf12PackedHost::pack_bf16(w_bf16, rows, cols)?;
        Self::from_packed(ctx, &packed, true)
    }

    /// Pack separate `gate` and `up` `[inter_dim, in_dim]` BF16 matrices into a row-interleaved
    /// `[2 * inter_dim, in_dim]` `Bf12Matrix` for `gemv_bf12_swiglu`.
    pub fn from_gate_up_bf16(
        ctx: &MetalContext,
        gate: &[bf16],
        up: &[bf16],
        inter_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MetalError> {
        let packed = Bf12PackedHost::pack_gate_up_bf16(gate, up, inter_dim, in_dim)?;
        Self::from_packed(ctx, &packed, false)
    }

    /// Upload a host-packed `Bf12PackedHost` into `StorageModeShared` or `StorageModePrivate`.
    pub fn from_packed(
        ctx: &MetalContext,
        packed: &Bf12PackedHost,
        private: bool,
    ) -> Result<Self, MetalError> {
        let (bf8_buf, m4_buf, exp_base_buf) = if private {
            (
                ctx.upload_private(&packed.bf8)?,
                ctx.upload_private(&packed.m4)?,
                ctx.upload_private(&packed.exp_base)?,
            )
        } else {
            (
                ctx.buffer_from_bytes(&packed.bf8)?,
                ctx.buffer_from_bytes(&packed.m4)?,
                ctx.buffer_from_bytes(&packed.exp_base)?,
            )
        };
        Ok(Self {
            bf8_buf,
            m4_buf,
            exp_base_buf,
            rows: packed.rows,
            cols: packed.cols,
            stats: packed.stats,
        })
    }

    /// Total GPU buffer bytes (`bf8 + m4 + exp_base`).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.bf8_buf.len_bytes() + self.m4_buf.len_bytes() + self.exp_base_buf.len_bytes()
    }
}

/// GPU-resident BF12 `lm_head` with precomputed per-row Higham IEEE-754 Cauchy-Schwarz error radii (`f16`).
///
/// **Contract:**
/// - Runtime inputs `x` MUST be RMSNorm'd with `||x / g||_2 <= sqrt(cols)` using the exact
///   folded RMSNorm scale `g` (`final_norm_w + (1 if add_one else 0)`) passed at build time.
/// - Guarantees **100% mathematical exactness to `BF12`** (not `BF16` on rows containing
///   sub-window weight underflows).
pub struct Bf12LmHead {
    pub bf8_buf: MetalBuffer,
    pub m4_buf: MetalBuffer,
    pub exp_base_buf: MetalBuffer,
    pub cs_radius_f16_buf: MetalBuffer,
    pub rows: usize,
    pub cols: usize,
    pub stats: Bf12PackStats,
    pub max_cs_radius: f32,
    pub mean_cs_radius: f32,
}

impl Bf12LmHead {
    /// Pack `[rows, cols]` BF16 `lm_head` weights together with `final_norm_w` (`add_one = true`
    /// for Qwen3.5 zero-centered RMSNorm, `false` for standard RMSNorm) into `StorageModeShared`.
    pub fn from_bf16(
        ctx: &MetalContext,
        w_bf16: &[bf16],
        final_norm_w: &[f32],
        add_one: bool,
        rows: usize,
        cols: usize,
    ) -> Result<Self, MetalError> {
        Self::from_bf16_with_storage(ctx, w_bf16, final_norm_w, add_one, rows, cols, false)
    }

    /// Pack `[rows, cols]` BF16 `lm_head` weights into `StorageModeShared` (`private = false`)
    /// or `StorageModePrivate` (`private = true`).
    pub fn from_bf16_with_storage(
        ctx: &MetalContext,
        w_bf16: &[bf16],
        final_norm_w: &[f32],
        add_one: bool,
        rows: usize,
        cols: usize,
        private: bool,
    ) -> Result<Self, MetalError> {
        let packed = Bf12PackedHost::pack_bf16(w_bf16, rows, cols)?;
        Self::from_packed(ctx, &packed, final_norm_w, add_one, private)
    }

    /// Upload a host-packed `Bf12PackedHost` + precomputed Cauchy-Schwarz radii.
    pub fn from_packed(
        ctx: &MetalContext,
        packed: &Bf12PackedHost,
        final_norm_w: &[f32],
        add_one: bool,
        private: bool,
    ) -> Result<Self, MetalError> {
        let (radii, max_cs_radius, mean_cs_radius) =
            packed.compute_cs_radii_f16(final_norm_w, add_one)?;
        let (bf8_buf, m4_buf, exp_base_buf, cs_radius_f16_buf) = if private {
            (
                ctx.upload_private(&packed.bf8)?,
                ctx.upload_private(&packed.m4)?,
                ctx.upload_private(&packed.exp_base)?,
                ctx.upload_private(&radii)?,
            )
        } else {
            (
                ctx.buffer_from_bytes(&packed.bf8)?,
                ctx.buffer_from_bytes(&packed.m4)?,
                ctx.buffer_from_bytes(&packed.exp_base)?,
                ctx.buffer_from_slice(&radii)?,
            )
        };
        Ok(Self {
            bf8_buf,
            m4_buf,
            exp_base_buf,
            cs_radius_f16_buf,
            rows: packed.rows,
            cols: packed.cols,
            stats: packed.stats,
            max_cs_radius,
            mean_cs_radius,
        })
    }

    /// Total GPU weight bytes (`bf8 + m4 + exp_base + cs_radius_f16`).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.bf8_buf.len_bytes()
            + self.m4_buf.len_bytes()
            + self.exp_base_buf.len_bytes()
            + self.cs_radius_f16_buf.len_bytes()
    }

    /// Bytes read in Pass 1 (`bf8 + exp_base + cs_radius_f16`, ~50% of BF16!).
    #[inline]
    pub fn pass1_bytes(&self) -> usize {
        self.bf8_buf.len_bytes()
            + self.exp_base_buf.len_bytes()
            + self.cs_radius_f16_buf.len_bytes()
    }
}

/// Pre-allocated static scratch arena for zero-allocation Cauchy-Schwarz `lm_head`.
///
/// Allocates `z_hat_f32` (`4 * vocab_size`, `~993 KiB` on 248K vocab — no FP16 underflow!),
/// `cand_ids` (`4 * vocab_size`), `block_l_max`/`block_u_max` (`~16 KiB`), and `refine_partials`
/// (`256 B` for 32-TG Stage 3a -> 1-simdgroup Stage 3b reduction). Total `~2.0 MiB` fits cleanly
/// inside Apple M4 Max's `48 MiB` SLC.
pub struct Bf12CsScratch {
    pub vocab_size: usize,
    pub num_blocks: usize,
    pub max_candidates: usize,
    pub z_hat_f32: MetalBuffer,
    pub block_l_max: MetalBuffer,
    pub block_u_max: MetalBuffer,
    pub cand_ids: MetalBuffer,
    pub cand_count: MetalBuffer,
    pub refine_partials: MetalBuffer,
    pub result: MetalBuffer,
}

impl Bf12CsScratch {
    /// Allocate static scratch for `vocab_size` with `max_candidates = vocab_size`
    /// (`~2.0 MiB` for `248,320` vocab — fits cleanly in SLC and prevents candidate overflow).
    pub fn new(ctx: &MetalContext, vocab_size: usize) -> Result<Self, MetalError> {
        Self::with_max_candidates(ctx, vocab_size, vocab_size)
    }

    /// Allocate static scratch with an explicit candidate list capacity (primarily for overflow
    /// fallback testing; production callers should use [`Self::new`]). Even if surviving candidates
    /// exceed `max_candidates`, Stage 3 automatically detects `cand_count > max_candidates` and
    /// falls back to a full-vocab exact BF12 scan so it can never return a wrong argmax.
    pub fn with_max_candidates(
        ctx: &MetalContext,
        vocab_size: usize,
        max_candidates: usize,
    ) -> Result<Self, MetalError> {
        if vocab_size == 0 || max_candidates == 0 {
            return Err(MetalError::Shape(format!(
                "Bf12CsScratch requires vocab_size>0 and max_candidates>0 (got vocab={vocab_size}, max_cand={max_candidates})"
            )));
        }
        let num_blocks = vocab_size.div_ceil(BF12_CS_ROWS_PER_TG);
        let z_hat_f32 = ctx.alloc_shared(vocab_size * std::mem::size_of::<f32>())?;
        let block_l_max = ctx.alloc_shared(num_blocks * std::mem::size_of::<f32>())?;
        let block_u_max = ctx.alloc_shared(num_blocks * std::mem::size_of::<f32>())?;
        let cand_ids = ctx.alloc_shared(max_candidates * std::mem::size_of::<u32>())?;
        let cand_count = ctx.buffer_from_slice(&[0u32])?;
        let refine_partials =
            ctx.alloc_private(BF12_CS_REFINE_TGS * std::mem::size_of::<Bf12RefinePartial>())?;
        let result = ctx.alloc_shared(std::mem::size_of::<Bf12GreedyResult>())?;

        Ok(Self {
            vocab_size,
            num_blocks,
            max_candidates,
            z_hat_f32,
            block_l_max,
            block_u_max,
            cand_ids,
            cand_count,
            refine_partials,
            result,
        })
    }

    /// Read the final `Bf12GreedyResult` after GPU completion.
    #[inline]
    pub fn read_result(&self) -> Bf12GreedyResult {
        self.result.as_slice::<Bf12GreedyResult>()[0]
    }

    /// Read the unclamped surviving candidate count after Stage 2 / Stage 3 completion.
    #[inline]
    pub fn read_cand_count(&self) -> u32 {
        self.cand_count.as_slice::<u32>()[0]
    }

    /// Read surviving candidate row IDs `[0..min(cand_count, max_candidates)]` after Stage 2.
    pub fn read_cand_ids(&self) -> Vec<u32> {
        let count = (self.read_cand_count() as usize).min(self.max_candidates);
        self.cand_ids.as_slice::<u32>()[..count].to_vec()
    }
}

/// Compiled Metal compute pipelines for BF12 embedding gather, decode GEMV,
/// fused BF12 SwiGLU GEMV, zero-spill BF12 prefill GEMMs (standard, 4-way split,
/// fused SwiGLU), and exact Cauchy-Schwarz `BF8 + M4` `lm_head`.
pub struct Bf12Pipelines {
    embed_gather_bf12_pso: ComputePipeline,
    gemv_bf12_uint4_2row_pso: ComputePipeline,
    gemv_bf12_swiglu_pso: ComputePipeline,
    gemm_bf12_f32_pso: ComputePipeline,
    gemm_bf12_f32_split4_pso: ComputePipeline,
    gemm_bf12_f32_swiglu_interleaved_pso: ComputePipeline,
    lm_head_bf8_cs_screen_pso: ComputePipeline,
    lm_head_cs_collect_candidates_pso: ComputePipeline,
    lm_head_m4_cs_refine_greedy_pso: ComputePipeline,
    lm_head_m4_cs_refine_reduce_pso: ComputePipeline,
}

impl Bf12Pipelines {
    /// Build all 10 BF12 / Cauchy-Schwarz compute pipelines from the embedded metallib.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            embed_gather_bf12_pso: ctx.build_pipeline("embed_gather_bf12")?,
            gemv_bf12_uint4_2row_pso: ctx.build_pipeline("gemv_bf12_uint4_2row")?,
            gemv_bf12_swiglu_pso: ctx.build_pipeline("gemv_bf12_swiglu")?,
            gemm_bf12_f32_pso: ctx.build_pipeline("gemm_bf12_f32")?,
            gemm_bf12_f32_split4_pso: ctx.build_pipeline("gemm_bf12_f32_split4")?,
            gemm_bf12_f32_swiglu_interleaved_pso: ctx
                .build_pipeline("gemm_bf12_f32_swiglu_interleaved")?,
            lm_head_bf8_cs_screen_pso: ctx.build_pipeline("lm_head_bf8_cs_screen")?,
            lm_head_cs_collect_candidates_pso: ctx
                .build_pipeline("lm_head_cs_collect_candidates")?,
            lm_head_m4_cs_refine_greedy_pso: ctx.build_pipeline("lm_head_m4_cs_refine_greedy")?,
            lm_head_m4_cs_refine_reduce_pso: ctx.build_pipeline("lm_head_m4_cs_refine_reduce")?,
        })
    }

    /// Zero-allocation encode of `embed_gather_bf12` with explicit slab byte offsets.
    ///
    /// Gathers `seq_len` rows from BF12 `(bf8, m4, eb)` (`vocab_size x hidden_size`,
    /// `hidden_size % 16 == 0`) using `token_ids` into FP32 `out [seq_len, hidden_size]`.
    /// Out-of-bounds token IDs (`tok >= vocab_size`) zero-fill their output row.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_gather_bf12(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        token_ids: &MetalBuffer,
        tok_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
    ) {
        if vocab_size == 0 || hidden_size == 0 || seq_len == 0 {
            return;
        }
        debug_assert!(
            hidden_size.is_multiple_of(16),
            "embed_gather_bf12 requires hidden_size % 16 == 0"
        );
        debug_assert!(tok_off.is_multiple_of(4), "tok_off must be 4B aligned");
        debug_assert!(out_off.is_multiple_of(4), "out_off must be 4B aligned");

        let aligned_vec16 = u32::from(
            hidden_size.is_multiple_of(16)
                && bf8_off.is_multiple_of(16)
                && m4_off.is_multiple_of(8)
                && out_off.is_multiple_of(16),
        );
        let params = Bf12EmbedGatherParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            seq_len: seq_len as u32,
            aligned_vec16,
        };
        let vec16_chunks = hidden_size.div_ceil(16);
        let tg_x = vec16_chunks.min(256);
        let groups_x = vec16_chunks.div_ceil(tg_x);

        enc.set_pipeline(&self.embed_gather_bf12_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, m4, m4_off);
        enc.set_buffer(2, eb, eb_off);
        enc.set_buffer(3, token_ids, tok_off);
        enc.set_buffer(4, out, out_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((groups_x, seq_len, 1), (tg_x, 1, 1));
    }

    /// Encode `gemv_bf12_uint4_2row` on a `Bf12Matrix`: `y = W_bf12 @ x`.
    pub fn encode_gemv_bf12_uint4_2row(
        &self,
        enc: &ComputeEncoder,
        mat: &Bf12Matrix,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
    ) {
        self.encode_gemv_bf12_uint4_2row_raw(
            enc,
            &mat.bf8_buf,
            0,
            &mat.m4_buf,
            0,
            &mat.exp_base_buf,
            0,
            x,
            x_offset,
            y,
            y_offset,
            mat.rows,
            mat.cols,
        );
    }

    /// Low-level zero-allocation encode of `gemv_bf12_uint4_2row` with explicit byte offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf12_uint4_2row_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_offset: usize,
        m4: &MetalBuffer,
        m4_offset: usize,
        exp_base: &MetalBuffer,
        exp_base_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        debug_assert!(cols.is_multiple_of(16), "BF12 GEMV requires cols % 16 == 0");
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(y_offset.is_multiple_of(4), "y_offset must be 4B aligned");

        let aligned_vec16 = u32::from(
            cols.is_multiple_of(16)
                && bf8_offset.is_multiple_of(16)
                && m4_offset.is_multiple_of(8)
                && x_offset.is_multiple_of(16),
        );
        let params = Bf12GemvParams {
            rows: rows as u32,
            cols: cols as u32,
            aligned_vec16,
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf12_uint4_2row_pso);
        enc.set_buffer(0, bf8, bf8_offset);
        enc.set_buffer(1, m4, m4_offset);
        enc.set_buffer(2, exp_base, exp_base_offset);
        enc.set_buffer(3, x, x_offset);
        enc.set_buffer(4, y, y_offset);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (128, 1, 1));
    }

    /// Encode fused row-interleaved `gemv_bf12_swiglu` on a `[2 * inter_dim, in_dim]` `Bf12Matrix`.
    pub fn encode_gemv_bf12_swiglu(
        &self,
        enc: &ComputeEncoder,
        gate_up: &Bf12Matrix,
        x: &MetalBuffer,
        x_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
    ) {
        debug_assert!(
            gate_up.rows.is_multiple_of(2),
            "interleaved gate_up BF12 matrix must have even rows"
        );
        self.encode_gemv_bf12_swiglu_raw(
            enc,
            &gate_up.bf8_buf,
            0,
            &gate_up.m4_buf,
            0,
            &gate_up.exp_base_buf,
            0,
            x,
            x_offset,
            out,
            out_offset,
            gate_up.rows / 2,
            gate_up.cols,
        );
    }

    /// Low-level zero-allocation encode of `gemv_bf12_swiglu` with explicit byte offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf12_swiglu_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_offset: usize,
        m4: &MetalBuffer,
        m4_offset: usize,
        exp_base: &MetalBuffer,
        exp_base_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        inter_dim: usize,
        in_dim: usize,
    ) {
        if inter_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            in_dim.is_multiple_of(16),
            "BF12 SwiGLU requires in_dim % 16 == 0"
        );
        debug_assert!(x_offset.is_multiple_of(4), "x_offset must be 4B aligned");
        debug_assert!(
            out_offset.is_multiple_of(4),
            "out_offset must be 4B aligned"
        );

        let aligned_vec16 = u32::from(
            in_dim.is_multiple_of(16)
                && bf8_offset.is_multiple_of(16)
                && m4_offset.is_multiple_of(8)
                && x_offset.is_multiple_of(16),
        );
        let params = Bf12SwigluParams {
            inter_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            aligned_vec16,
            _pad: 0,
        };
        enc.set_pipeline(&self.gemv_bf12_swiglu_pso);
        enc.set_buffer(0, bf8, bf8_offset);
        enc.set_buffer(1, m4, m4_offset);
        enc.set_buffer(2, exp_base, exp_base_offset);
        enc.set_buffer(3, x, x_offset);
        enc.set_buffer(4, out, out_offset);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((inter_dim.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Zero-allocation encode of zero-spill BF12 prefill GEMM (`BM=32, BN=32, BK=64`):
    /// `Y[rows, out_dim] = X[rows, in_dim] @ W_bf12[out_dim, in_dim]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf12_f32_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            in_dim.is_multiple_of(16),
            "gemm_bf12_f32 requires in_dim % 16 == 0"
        );
        debug_assert!(x_off.is_multiple_of(4), "x_off must be 4B aligned");
        debug_assert!(y_off.is_multiple_of(4), "y_off must be 4B aligned");

        let params = Bf12GemmParams {
            rows: rows as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            align_flags: bf12_gemm_align_flags(bf8_off, m4_off, x_off, in_dim),
        };
        enc.set_pipeline(&self.gemm_bf12_f32_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, m4, m4_off);
        enc.set_buffer(2, eb, eb_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y, y_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(
            (
                out_dim.div_ceil(BF12_GEMM_BN),
                rows.div_ceil(BF12_GEMM_BM),
                1,
            ),
            (128, 1, 1),
        );
    }

    /// Zero-allocation encode of fused 4-way (or 3-way when `d3 == 0`) stacked BF12 prefill GEMM
    /// (`BM=32, BN=32, BK=64`), routing columns across `y0[d0]`, `y1[d1]`, `y2[d2]`, `y3[d3]`.
    /// Any slice with `d_i == 0` is never dereferenced (callers may pass any valid dummy buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf12_f32_split4_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        y0: &MetalBuffer,
        y0_off: usize,
        d0: usize,
        y1: &MetalBuffer,
        y1_off: usize,
        d1: usize,
        y2: &MetalBuffer,
        y2_off: usize,
        d2: usize,
        y3: &MetalBuffer,
        y3_off: usize,
        d3: usize,
        rows: usize,
        in_dim: usize,
    ) {
        let total_out = d0 + d1 + d2 + d3;
        if rows == 0 || in_dim == 0 || total_out == 0 {
            return;
        }
        debug_assert!(
            in_dim.is_multiple_of(16),
            "gemm_bf12_f32_split4 requires in_dim % 16 == 0"
        );
        debug_assert!(x_off.is_multiple_of(4), "x_off must be 4B aligned");
        debug_assert!(
            d0 == 0 || y0_off.is_multiple_of(4),
            "y0_off must be 4B aligned"
        );
        debug_assert!(
            d1 == 0 || y1_off.is_multiple_of(4),
            "y1_off must be 4B aligned"
        );
        debug_assert!(
            d2 == 0 || y2_off.is_multiple_of(4),
            "y2_off must be 4B aligned"
        );
        debug_assert!(
            d3 == 0 || y3_off.is_multiple_of(4),
            "y3_off must be 4B aligned"
        );

        let params = Bf12GemmSplit4Params {
            rows: rows as u32,
            in_dim: in_dim as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
            d3: d3 as u32,
            align_flags: bf12_gemm_align_flags(bf8_off, m4_off, x_off, in_dim),
            _pad: 0,
        };
        enc.set_pipeline(&self.gemm_bf12_f32_split4_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, m4, m4_off);
        enc.set_buffer(2, eb, eb_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, y0, y0_off);
        enc.set_buffer(5, y1, y1_off);
        enc.set_buffer(6, y2, y2_off);
        enc.set_buffer(7, y3, y3_off);
        enc.set_bytes(8, &params);
        enc.dispatch_threadgroups(
            (
                total_out.div_ceil(BF12_GEMM_BN),
                rows.div_ceil(BF12_GEMM_BM),
                1,
            ),
            (128, 1, 1),
        );
    }

    /// Zero-allocation encode of fused prefill Gate+Up+SwiGLU GEMM on row-interleaved BF12
    /// `[2 * inter_dim, in_dim]` (`BM=32, BN_W=32 -> 16 out cols, BK=64`, zero intermediate DRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_bf12_swiglu_interleaved_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        out: &MetalBuffer,
        out_off: usize,
        rows: usize,
        inter_dim: usize,
        in_dim: usize,
    ) {
        if rows == 0 || inter_dim == 0 || in_dim == 0 {
            return;
        }
        debug_assert!(
            in_dim.is_multiple_of(16),
            "gemm_bf12_f32_swiglu_interleaved requires in_dim % 16 == 0"
        );
        debug_assert!(x_off.is_multiple_of(4), "x_off must be 4B aligned");
        debug_assert!(out_off.is_multiple_of(4), "out_off must be 4B aligned");

        let params = Bf12GemmSwigluParams {
            rows: rows as u32,
            inter_dim: inter_dim as u32,
            in_dim: in_dim as u32,
            align_flags: bf12_gemm_align_flags(bf8_off, m4_off, x_off, in_dim),
        };
        enc.set_pipeline(&self.gemm_bf12_f32_swiglu_interleaved_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, m4, m4_off);
        enc.set_buffer(2, eb, eb_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, out, out_off);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(
            (
                inter_dim.div_ceil(BF12_GEMM_SWIGLU_BN),
                rows.div_ceil(BF12_GEMM_BM),
                1,
            ),
            (128, 1, 1),
        );
    }

    /// Low-level slab-offset encode of Stage 1 (`lm_head_bf8_cs_screen`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_bf8_cs_screen_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        cs_radii: &MetalBuffer,
        cs_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &Bf12CsScratch,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        let num_blocks = vocab_size.div_ceil(BF12_CS_ROWS_PER_TG);
        debug_assert!(scratch.vocab_size >= vocab_size);
        debug_assert!(scratch.num_blocks >= num_blocks);
        debug_assert!(x_off.is_multiple_of(4), "x_off must be 4B aligned");
        debug_assert!(cs_off.is_multiple_of(2), "cs_off must be 2B aligned");

        let aligned_vec16 = u32::from(
            hidden_size.is_multiple_of(16)
                && bf8_off.is_multiple_of(16)
                && x_off.is_multiple_of(16),
        );
        let params = Bf8CsScreenParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            aligned_vec16,
            _pad: 0,
        };
        enc.set_pipeline(&self.lm_head_bf8_cs_screen_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, eb, eb_off);
        enc.set_buffer(2, cs_radii, cs_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, &scratch.z_hat_f32, 0);
        enc.set_buffer(5, &scratch.block_l_max, 0);
        enc.set_buffer(6, &scratch.block_u_max, 0);
        enc.set_bytes(7, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (128, 1, 1));
    }

    /// Low-level slab-offset encode of Stage 2 (`lm_head_cs_collect_candidates`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_cs_collect_candidates_raw(
        &self,
        enc: &ComputeEncoder,
        cs_radii: &MetalBuffer,
        cs_off: usize,
        scratch: &Bf12CsScratch,
        vocab_size: usize,
        cutoff_delta: f32,
    ) {
        if vocab_size == 0 {
            return;
        }
        let num_blocks = vocab_size.div_ceil(BF12_CS_ROWS_PER_TG);
        debug_assert!(scratch.vocab_size >= vocab_size);
        debug_assert!(scratch.num_blocks >= num_blocks);
        debug_assert!(cs_off.is_multiple_of(2), "cs_off must be 2B aligned");

        let params = CsCollectParams {
            vocab_size: vocab_size as u32,
            num_blocks: num_blocks as u32,
            max_candidates: scratch.max_candidates as u32,
            cutoff_delta,
        };
        enc.set_pipeline(&self.lm_head_cs_collect_candidates_pso);
        enc.set_buffer(0, &scratch.z_hat_f32, 0);
        enc.set_buffer(1, cs_radii, cs_off);
        enc.set_buffer(2, &scratch.block_l_max, 0);
        enc.set_buffer(3, &scratch.block_u_max, 0);
        enc.set_buffer(4, &scratch.cand_ids, 0);
        enc.set_buffer(5, &scratch.cand_count, 0);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Low-level slab-offset encode of multi-TG Stage 3a (`lm_head_m4_cs_refine_greedy`, 32 TGs x
    /// 256 threads = 256 simdgroups) + Stage 3b (`lm_head_m4_cs_refine_reduce`, 1 simdgroup),
    /// writing `Bf12GreedyResult` directly to `(out_result, out_result_off)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_m4_cs_refine_greedy_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &Bf12CsScratch,
        out_result: &MetalBuffer,
        out_result_off: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        if vocab_size == 0 || hidden_size == 0 {
            return;
        }
        debug_assert!(scratch.vocab_size >= vocab_size);
        debug_assert!(x_off.is_multiple_of(4), "x_off must be 4B aligned");
        debug_assert!(
            out_result_off.is_multiple_of(4),
            "out_result_off must be 4B aligned"
        );

        let aligned_vec16 = u32::from(
            hidden_size.is_multiple_of(16)
                && bf8_off.is_multiple_of(16)
                && m4_off.is_multiple_of(8)
                && x_off.is_multiple_of(16),
        );
        let params = Bf12RefineParams {
            vocab_size: vocab_size as u32,
            hidden_size: hidden_size as u32,
            max_candidates: scratch.max_candidates as u32,
            aligned_vec16,
        };
        let tg_threads = (self
            .lm_head_m4_cs_refine_greedy_pso
            .max_threads_per_threadgroup()
            .min(BF12_CS_REFINE_THREADS)
            & !31)
            .max(32);

        // Stage 3a: 32-TG parallel exact BF12 refinement across 256 concurrent simdgroups.
        enc.set_pipeline(&self.lm_head_m4_cs_refine_greedy_pso);
        enc.set_buffer(0, bf8, bf8_off);
        enc.set_buffer(1, m4, m4_off);
        enc.set_buffer(2, eb, eb_off);
        enc.set_buffer(3, x, x_off);
        enc.set_buffer(4, &scratch.cand_ids, 0);
        enc.set_buffer(5, &scratch.cand_count, 0);
        enc.set_buffer(6, &scratch.refine_partials, 0);
        enc.set_bytes(7, &params);
        enc.dispatch_threadgroups((BF12_CS_REFINE_TGS, 1, 1), (tg_threads, 1, 1));

        // Stage 3b: 1-simdgroup (<1 us) merge of the 32 partial winners into `out_result`.
        let num_partials = BF12_CS_REFINE_TGS as u32;
        enc.set_pipeline(&self.lm_head_m4_cs_refine_reduce_pso);
        enc.set_buffer(0, &scratch.refine_partials, 0);
        enc.set_buffer(1, &scratch.cand_count, 0);
        enc.set_buffer(2, out_result, out_result_off);
        enc.set_bytes(3, &num_partials);
        enc.dispatch_threadgroups((1, 1, 1), (32, 1, 1));
    }

    /// Low-level slab-offset encode of the complete exact Cauchy-Schwarz `BF8 + M4` greedy
    /// `lm_head`, writing `Bf12GreedyResult` directly to `(out_result, out_result_off)`.
    ///
    /// **Contract:**
    /// - Input `x` MUST be RMSNorm'd with `||x / g||_2 <= sqrt(hidden_size)` using the exact
    ///   folded RMSNorm weight `g` used to compute `cs_radii`.
    /// - Guarantees **100% mathematical exactness to `BF12`** (not `BF16` on rows that contain
    ///   sub-window weight underflows).
    /// - Because `Bf12GreedyResult::argmax_idx` sits at byte offset `0`, callers chaining decode
    ///   steps can pass `(out_result, step * 16)` straight into the next step's `embed_gather_bf12`
    ///   `token_ids` buffer with zero host sync!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_bf8_m4_greedy_raw(
        &self,
        enc: &ComputeEncoder,
        bf8: &MetalBuffer,
        bf8_off: usize,
        m4: &MetalBuffer,
        m4_off: usize,
        eb: &MetalBuffer,
        eb_off: usize,
        cs_radii: &MetalBuffer,
        cs_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        scratch: &Bf12CsScratch,
        out_result: &MetalBuffer,
        out_result_off: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) {
        self.encode_lm_head_bf8_cs_screen_raw(
            enc,
            bf8,
            bf8_off,
            eb,
            eb_off,
            cs_radii,
            cs_off,
            x,
            x_off,
            scratch,
            vocab_size,
            hidden_size,
        );
        self.encode_lm_head_cs_collect_candidates_raw(
            enc, cs_radii, cs_off, scratch, vocab_size, 0.0,
        );
        self.encode_lm_head_m4_cs_refine_greedy_raw(
            enc,
            bf8,
            bf8_off,
            m4,
            m4_off,
            eb,
            eb_off,
            x,
            x_off,
            scratch,
            out_result,
            out_result_off,
            vocab_size,
            hidden_size,
        );
    }

    /// Stage 1 of exact Cauchy-Schwarz `lm_head`: streams ONLY Plane 0 (`bf8`) + `cs_radius_f16`.
    pub fn encode_lm_head_bf8_cs_screen(
        &self,
        enc: &ComputeEncoder,
        head: &Bf12LmHead,
        x: &MetalBuffer,
        x_offset: usize,
        scratch: &Bf12CsScratch,
    ) {
        self.encode_lm_head_bf8_cs_screen_raw(
            enc,
            &head.bf8_buf,
            0,
            &head.exp_base_buf,
            0,
            &head.cs_radius_f16_buf,
            0,
            x,
            x_offset,
            scratch,
            head.rows,
            head.cols,
        );
    }

    /// Stage 2 of exact Cauchy-Schwarz `lm_head`: 1-TG hierarchical scan writing surviving
    /// candidate IDs into `scratch.cand_ids[0..cand_count]`.
    ///
    /// Pass `cutoff_delta = 0.0` for exact greedy argmax, or `T * ln(min_p) <= 0.0` for an
    /// exact `min_p` candidate superset.
    pub fn encode_lm_head_cs_collect_candidates(
        &self,
        enc: &ComputeEncoder,
        head: &Bf12LmHead,
        scratch: &Bf12CsScratch,
        cutoff_delta: f32,
    ) {
        self.encode_lm_head_cs_collect_candidates_raw(
            enc,
            &head.cs_radius_f16_buf,
            0,
            scratch,
            head.rows,
            cutoff_delta,
        );
    }

    /// Stage 3 of exact Cauchy-Schwarz `lm_head`: refines surviving `cand_ids[0..cand_count]`
    /// using exact `BF8 + M4` weights and writes `Bf12GreedyResult` to `scratch.result`.
    pub fn encode_lm_head_m4_cs_refine_greedy(
        &self,
        enc: &ComputeEncoder,
        head: &Bf12LmHead,
        x: &MetalBuffer,
        x_offset: usize,
        scratch: &Bf12CsScratch,
    ) {
        self.encode_lm_head_m4_cs_refine_greedy_raw(
            enc,
            &head.bf8_buf,
            0,
            &head.m4_buf,
            0,
            &head.exp_base_buf,
            0,
            x,
            x_offset,
            scratch,
            &scratch.result,
            0,
            head.rows,
            head.cols,
        );
    }

    /// Encode the complete exact Cauchy-Schwarz `BF8 + M4` greedy `lm_head`
    /// (`screen -> collect(cutoff_delta=0.0) -> multi-TG refine -> 1-simdgroup reduce`)
    /// inside one serial encoder with zero CPU-GPU sync.
    ///
    /// **Contract:**
    /// - Input `x` MUST be RMSNorm'd with `||x / g||_2 <= sqrt(head.cols)` using the exact
    ///   folded RMSNorm scale `g` passed when building `head`.
    /// - Guarantees **100% mathematical exactness to `BF12`** (not `BF16` on rows that contain
    ///   sub-window weight underflows).
    pub fn encode_lm_head_bf8_m4_greedy(
        &self,
        enc: &ComputeEncoder,
        head: &Bf12LmHead,
        x: &MetalBuffer,
        x_offset: usize,
        scratch: &Bf12CsScratch,
    ) {
        self.encode_lm_head_bf8_m4_greedy_raw(
            enc,
            &head.bf8_buf,
            0,
            &head.m4_buf,
            0,
            &head.exp_base_buf,
            0,
            &head.cs_radius_f16_buf,
            0,
            x,
            x_offset,
            scratch,
            &scratch.result,
            0,
            head.rows,
            head.cols,
        );
    }

    /// Standalone convenience runner for `gemv_bf12_uint4_2row`.
    pub fn gemv_bf12(
        &self,
        ctx: &MetalContext,
        mat: &Bf12Matrix,
        x: &[f32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if x.len() != mat.cols {
            return Err(MetalError::Shape(format!(
                "gemv_bf12 x length mismatch: expected {}, got {}",
                mat.cols,
                x.len()
            )));
        }
        let x_buf = ctx.buffer_from_slice(x)?;
        let y_buf = ctx.alloc_shared(mat.rows * std::mem::size_of::<f32>())?;
        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemv_bf12_uint4_2row(&enc, mat, &x_buf, 0, &y_buf, 0);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((y_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for `gemv_bf12_swiglu`.
    pub fn gemv_bf12_swiglu(
        &self,
        ctx: &MetalContext,
        gate_up: &Bf12Matrix,
        x: &[f32],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if !gate_up.rows.is_multiple_of(2) || x.len() != gate_up.cols {
            return Err(MetalError::Shape(format!(
                "gemv_bf12_swiglu shape mismatch: rows={}, cols={}, x={}",
                gate_up.rows,
                gate_up.cols,
                x.len()
            )));
        }
        let inter_dim = gate_up.rows / 2;
        let x_buf = ctx.buffer_from_slice(x)?;
        let out_buf = ctx.alloc_shared(inter_dim * std::mem::size_of::<f32>())?;
        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemv_bf12_swiglu(&enc, gate_up, &x_buf, 0, &out_buf, 0);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone convenience runner for 3-stage exact Cauchy-Schwarz `BF8 + M4` greedy `lm_head`.
    pub fn lm_head_bf8_m4_greedy(
        &self,
        ctx: &MetalContext,
        head: &Bf12LmHead,
        x: &[f32],
        scratch: &Bf12CsScratch,
    ) -> Result<(Bf12GreedyResult, GpuTiming), MetalError> {
        if x.len() != head.cols {
            return Err(MetalError::Shape(format!(
                "lm_head_bf8_m4_greedy x length mismatch: expected {}, got {}",
                head.cols,
                x.len()
            )));
        }
        let x_buf = ctx.buffer_from_slice(x)?;
        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_lm_head_bf8_m4_greedy(&enc, head, &x_buf, 0, scratch);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((scratch.read_result(), timing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlp_head::{LmHeadResult, MlpHeadPipelines};
    use merlin_ops::cpu_ref;

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Box-Muller Gaussian generator (`N(0, std)`) from deterministic SplitMix64.
    fn gen_normal_f32(n: usize, std: f32, seed: u64) -> Vec<f32> {
        let mut rng = seed;
        let mut out = Vec::with_capacity(n);
        let scale = 1.0 / ((1u64 << 53) as f64);
        while out.len() < n {
            rng = splitmix64(rng);
            let u1 = (((rng >> 11) as f64) + 0.5) * scale;
            rng = splitmix64(rng);
            let u2 = ((rng >> 11) as f64) * scale;
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push((r * theta.cos() * f64::from(std)) as f32);
            if out.len() < n {
                out.push((r * theta.sin() * f64::from(std)) as f32);
            }
        }
        out
    }

    fn gen_normal_bf16(n: usize, std: f32, seed: u64) -> Vec<bf16> {
        gen_normal_f32(n, std, seed)
            .into_iter()
            .map(bf16::from_f32)
            .collect()
    }

    /// High-entropy incompressible BF16 weights matching Qwen3.5's exponent histogram
    /// `[114..=122]` (`H(E) ~ 2.68 bits`) + full uniform random 7-bit mantissa + random sign.
    /// Every weight fits inside the 15-exponent BF12 window (`122 - 114 = 8 <= 14`) while
    /// defeating Apple Silicon lossless DRAM compression in both BF16 and BF12 planes.
    fn gen_incompressible_qwen_bf16(n: usize, seed: u64) -> Vec<bf16> {
        // 32-entry empirical transformer exponent histogram over [114..=122] (std ~ 0.02).
        const EXP_HIST: [u16; 32] = [
            122, 122, 122, 122, 122, // 5/32
            121, 121, 121, 121, 121, 121, 121, 121, // 8/32
            120, 120, 120, 120, 120, 120, 120, 120, // 8/32
            119, 119, 119, 119, // 4/32
            118, 118, // 2/32
            117, 117, // 2/32
            116, // 1/32
            115, // 1/32
            114, // 1/32
        ];

        let mut rng = seed;
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            rng = splitmix64(rng);
            let mut word = rng;
            for _ in 0..4 {
                if i >= n {
                    break;
                }
                let sign = ((word & 1) as u16) << 15;
                let exp = EXP_HIST[((word >> 1) & 31) as usize] << 7;
                let mant = ((word >> 6) & 0x7F) as u16;
                out.push(bf16::from_bits(sign | exp | mant));
                word >>= 13;
                i += 1;
            }
        }
        out
    }

    fn cpu_matvec_f64(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let acc: f64 = row
                .iter()
                .zip(x.iter())
                .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
                .sum();
            out.push(acc as f32);
        }
        out
    }

    fn cpu_argmax_smallest_idx(logits: &[f32]) -> (usize, f32) {
        logits
            .iter()
            .enumerate()
            .fold(
                (usize::MAX, f32::NEG_INFINITY),
                |(bi, bv), (i, &v)| match v.total_cmp(&bv) {
                    std::cmp::Ordering::Greater => (i, v),
                    std::cmp::Ordering::Equal if i < bi => (i, v),
                    _ => (bi, bv),
                },
            )
    }

    fn median_f64(mut vals: Vec<f64>) -> f64 {
        vals.sort_by(|a, b| a.total_cmp(b));
        let n = vals.len();
        if n.is_multiple_of(2) {
            0.5 * (vals[n / 2 - 1] + vals[n / 2])
        } else {
            vals[n / 2]
        }
    }

    #[test]
    fn test_bf12_pack_and_gemv_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        for &(rows, cols, seed) in &[
            (17usize, 64usize, 0x101u64),
            (129, 256, 0x202),
            (256, 2560, 0x303),
        ] {
            let mut w_bf16 = gen_normal_bf16(rows * cols, 0.02, seed);
            // Exercise exact zeros, negative zero, tiny sub-window underflow, and an all-zero row.
            w_bf16[0] = bf16::ZERO;
            w_bf16[1] = bf16::from_bits(0x8000); // -0.0
            w_bf16[2] = bf16::from_f32(1e-12); // forces underflow flush (< exp_base)
            if rows > 5 {
                w_bf16[5 * cols..6 * cols].fill(bf16::ZERO);
            }

            let packed =
                Bf12PackedHost::pack_bf16(&w_bf16, rows, cols).expect("BF12 packing failed");
            assert!(
                packed.stats.max_row_rel_l2_err < 5e-5 && packed.stats.global_rel_l2_err < 1e-5,
                "unexpectedly high BF12 pack rel L2 error on ({rows}x{cols}): max_row={} global={}",
                packed.stats.max_row_rel_l2_err,
                packed.stats.global_rel_l2_err
            );
            assert_eq!(
                packed.stats.bf12_bytes,
                rows * cols + rows * (cols / 2) + rows
            );

            let mat = Bf12Matrix::from_packed(&ctx, &packed, false).expect("BF12 upload failed");
            let x = gen_normal_f32(cols, 1.0, seed ^ 0xA5A5_5A5A);

            // 1. Aligned fast path (`uint4` BF8 + `uint2` M4).
            let (gpu_y, _) = pipes.gemv_bf12(&ctx, &mat, &x).expect("gemv_bf12 failed");

            let mut cpu_bf16 = vec![0.0f32; rows];
            cpu_ref::linear_bf16(&x, &w_bf16, 1, rows, cols, &mut cpu_bf16).unwrap();

            let unpacked_bf12 = packed.unpack_bf12_f32();
            let cpu_bf12 = cpu_matvec_f64(&unpacked_bf12, &x, rows, cols);

            let max_err_vs_bf16 = gpu_y
                .iter()
                .zip(cpu_bf16.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            let max_err_vs_bf12 = gpu_y
                .iter()
                .zip(cpu_bf12.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);

            assert!(
                max_err_vs_bf16 < 1e-4,
                "gemv_bf12 ({rows}x{cols}) max_err_vs_bf16={max_err_vs_bf16}"
            );
            assert!(
                max_err_vs_bf12 < 1e-5,
                "gemv_bf12 ({rows}x{cols}) max_err_vs_bf12={max_err_vs_bf12}"
            );
            if rows > 5 {
                assert_eq!(
                    gpu_y[5].to_bits(),
                    0.0f32.to_bits(),
                    "all-zero row must produce exact 0.0"
                );
            }

            // 2. Unaligned scalar fallback (`x_offset = 4` bytes).
            let mut x_pad = vec![0.0f32; cols + 1];
            x_pad[1..].copy_from_slice(&x);
            let x_pad_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let y_fallback_buf = ctx.alloc_shared(rows * 4).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemv_bf12_uint4_2row(&enc, &mat, &x_pad_buf, 4, &y_fallback_buf, 0);
            enc.end();
            batch.commit_and_wait().unwrap();

            let max_err_fallback = y_fallback_buf
                .as_slice::<f32>()
                .iter()
                .zip(cpu_bf12.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_fallback < 1e-5,
                "gemv_bf12 scalar fallback ({rows}x{cols}) max_err={max_err_fallback}"
            );
        }
    }

    #[test]
    fn test_bf12_swiglu_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        for &(inter_dim, in_dim, seed) in &[(19usize, 64usize, 0x404u64), (256, 2560, 0x505)] {
            let gate_bf16 = gen_normal_bf16(inter_dim * in_dim, 0.02, seed);
            let up_bf16 = gen_normal_bf16(inter_dim * in_dim, 0.02, seed ^ 0x9999);
            let x = gen_normal_f32(in_dim, 1.0, seed ^ 0x7777);

            let packed = Bf12PackedHost::pack_gate_up_bf16(&gate_bf16, &up_bf16, inter_dim, in_dim)
                .expect("pack_gate_up_bf16 failed");
            let mat = Bf12Matrix::from_packed(&ctx, &packed, false).unwrap();

            // 1. Aligned fast path.
            let (gpu_out, _) = pipes
                .gemv_bf12_swiglu(&ctx, &mat, &x)
                .expect("gemv_bf12_swiglu failed");

            let unpacked = packed.unpack_bf12_f32();
            let mut cpu_bf16_out = Vec::with_capacity(inter_dim);
            let mut cpu_bf12_out = Vec::with_capacity(inter_dim);
            for r in 0..inter_dim {
                let mut g_bf16 = 0.0f64;
                let mut u_bf16 = 0.0f64;
                let mut g_bf12 = 0.0f64;
                let mut u_bf12 = 0.0f64;
                let g_unp = &unpacked[(2 * r) * in_dim..(2 * r + 1) * in_dim];
                let u_unp = &unpacked[(2 * r + 1) * in_dim..(2 * r + 2) * in_dim];
                for c in 0..in_dim {
                    let xf = f64::from(x[c]);
                    g_bf16 += f64::from(gate_bf16[r * in_dim + c].to_f32()) * xf;
                    u_bf16 += f64::from(up_bf16[r * in_dim + c].to_f32()) * xf;
                    g_bf12 += f64::from(g_unp[c]) * xf;
                    u_bf12 += f64::from(u_unp[c]) * xf;
                }
                cpu_bf16_out.push((cpu_ref::silu_f64(g_bf16) * u_bf16) as f32);
                cpu_bf12_out.push((cpu_ref::silu_f64(g_bf12) * u_bf12) as f32);
            }

            let max_err_bf16 = gpu_out
                .iter()
                .zip(cpu_bf16_out.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            let max_err_bf12 = gpu_out
                .iter()
                .zip(cpu_bf12_out.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);

            assert!(
                max_err_bf16 < 1e-4,
                "gemv_bf12_swiglu ({inter_dim}x{in_dim}) max_err_bf16={max_err_bf16}"
            );
            assert!(
                max_err_bf12 < 1e-5,
                "gemv_bf12_swiglu ({inter_dim}x{in_dim}) max_err_bf12={max_err_bf12}"
            );

            // 2. Unaligned scalar fallback (`x_offset = 4` bytes).
            let mut x_pad = vec![0.0f32; in_dim + 1];
            x_pad[1..].copy_from_slice(&x);
            let x_pad_buf = ctx.buffer_from_slice(&x_pad).unwrap();
            let out_fb = ctx.alloc_shared(inter_dim * 4).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemv_bf12_swiglu(&enc, &mat, &x_pad_buf, 4, &out_fb, 0);
            enc.end();
            batch.commit_and_wait().unwrap();

            let max_err_fb = out_fb
                .as_slice::<f32>()
                .iter()
                .zip(cpu_bf12_out.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_fb < 1e-5,
                "gemv_bf12_swiglu scalar fallback ({inter_dim}x{in_dim}) max_err={max_err_fb}"
            );
        }
    }

    #[test]
    fn test_bf8_m4_cauchy_schwarz_lm_head_is_100pct_bit_exact() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        // --------------------------------------------------------------------
        // Case 1 & 2: Sharp prompt (<1% survivors) + Razor-thin ~0.001 margin
        // where Plane 0 (BF8) alone CANNOT separate top-1 vs top-2, plus exact
        // tie-breaking, lock-free atomic L_max verification, and exact min_p.
        // Tested for BOTH Qwen3.5 `add_one = true` and standard `add_one = false`.
        // --------------------------------------------------------------------
        let vocab_size = 4096usize;
        let hidden_size = 2560usize;

        for add_one in [true, false] {
            let mut w_bf16 = gen_normal_bf16(vocab_size * hidden_size, 0.02, 0xBEEF_0001);
            let final_norm_w: Vec<f32> = if add_one {
                gen_normal_f32(hidden_size, 0.15, 0xCAFE_0002)
            } else {
                gen_normal_f32(hidden_size, 0.15, 0xCAFE_0002)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect()
            };

            let h = gen_normal_f32(hidden_size, 2.5, 0xDEAD_0003);
            let mut x = vec![0.0f32; hidden_size];
            cpu_ref::rmsnorm(&h, &final_norm_w, 1, hidden_size, 1e-6, add_one, &mut x).unwrap();

            // Plant a sharp winner at row 1337 (`logit ~ 18`) and a razor-thin rival at row 2777
            // differing ONLY in a single M4 lower nibble so Plane 0 (BF8) is identical while
            // exact BF12 differs by ~0.001!
            let row_win = 1337usize;
            let row_rival = 2777usize;
            for c in 0..hidden_size {
                let target = (x[c] * 0.007).clamp(-0.06, 0.06);
                let w = bf16::from_f32(target);
                w_bf16[row_win * hidden_size + c] = w;
                w_bf16[row_rival * hidden_size + c] = w;
            }
            // Bump row_win's M4 lower nibble by +1 on a handful of positive coordinates
            // (staying inside the exact same BF8 bucket!) until the exact BF12/BF16 gap
            // lands right at ~0.001 — far below Plane 0's ~0.6-1.7 Cauchy-Schwarz radius.
            let mut acc_gap = 0.0f64;
            for c in 0..hidden_size {
                let bits = w_bf16[row_win * hidden_size + c].to_bits();
                let exp = (bits >> 7) & 0xFF;
                let mant_lo = bits & 0x0F;
                if x[c] > 0.6 && (bits >> 15) == 0 && exp >= 115 && mant_lo < 15 {
                    let next = bf16::from_bits(bits + 1);
                    let delta = (f64::from(next.to_f32())
                        - f64::from(bf16::from_bits(bits).to_f32()))
                        * f64::from(x[c]);
                    w_bf16[row_win * hidden_size + c] = next;
                    acc_gap += delta;
                    if acc_gap >= 0.0008 {
                        break;
                    }
                }
            }

            let packed = Bf12PackedHost::pack_bf16(&w_bf16, vocab_size, hidden_size).unwrap();
            // Confirm Plane 0 (BF8) is 100% bit-identical between row_win and row_rival!
            assert_eq!(
                &packed.bf8[row_win * hidden_size..(row_win + 1) * hidden_size],
                &packed.bf8[row_rival * hidden_size..(row_rival + 1) * hidden_size],
                "row_win and row_rival must be identical in Plane 0 (BF8) to test M4 refinement"
            );

            let head = Bf12LmHead::from_packed(&ctx, &packed, &final_norm_w, add_one, false)
                .expect("Bf12LmHead build failed");
            let scratch = Bf12CsScratch::new(&ctx, vocab_size).unwrap();

            // Brute-force exact BF12 and BF16 logits on CPU in f64.
            let unpacked_bf12 = packed.unpack_bf12_f32();
            let exact_bf12_logits = cpu_matvec_f64(&unpacked_bf12, &x, vocab_size, hidden_size);
            let mut exact_bf16_logits = vec![0.0f32; vocab_size];
            cpu_ref::linear_bf16(
                &x,
                &w_bf16,
                1,
                vocab_size,
                hidden_size,
                &mut exact_bf16_logits,
            )
            .unwrap();

            let gap = exact_bf12_logits[row_win] - exact_bf12_logits[row_rival];
            assert!(
                gap > 5e-4 && gap < 5e-3,
                "expected razor-thin ~0.001 top1-vs-top2 gap, got {gap}"
            );

            // Check exact CPU reference argmax (smallest-index tie-breaking) for BOTH BF12 & BF16.
            let (ref_idx, ref_max) = cpu_argmax_smallest_idx(&exact_bf12_logits);
            let (ref_bf16_idx, _) = cpu_argmax_smallest_idx(&exact_bf16_logits);
            assert_eq!(ref_idx, row_win, "planted winner must be true BF12 argmax");
            assert_eq!(
                ref_bf16_idx, row_win,
                "planted winner must also be true BF16 argmax"
            );

            // Verify Stage 1 standalone per-block `block_l_max` max matches CPU f64 `max(z_hat - r)`!
            let unpacked_bf8 = packed.unpack_bf8_mid_f32();
            let cpu_z_hat = cpu_matvec_f64(&unpacked_bf8, &x, vocab_size, hidden_size);
            let (radii_f16, _, _) = packed.compute_cs_radii_f16(&final_norm_w, add_one).unwrap();
            let cpu_l_max = cpu_z_hat
                .iter()
                .zip(radii_f16.iter())
                .map(|(&z, &r)| z - r.to_f32())
                .fold(f32::NEG_INFINITY, f32::max);

            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_lm_head_bf8_cs_screen(&enc, &head, &x_buf, 0, &scratch);
            enc.end();
            batch.commit_and_wait().unwrap();

            let gpu_block_l_max = scratch
                .block_l_max
                .as_slice::<f32>()
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (gpu_block_l_max - cpu_l_max).abs() < 1e-3,
                "Stage 1 block_l_max mismatch: gpu={gpu_block_l_max}, cpu={cpu_l_max}"
            );

            // Now run full pipeline twice back-to-back to verify stateless idempotency.
            let (res1, _) = pipes
                .lm_head_bf8_m4_greedy(&ctx, &head, &x, &scratch)
                .expect("lm_head_bf8_m4_greedy failed");
            let (res2, _) = pipes
                .lm_head_bf8_m4_greedy(&ctx, &head, &x, &scratch)
                .expect("second back-to-back lm_head_bf8_m4_greedy failed");

            assert_eq!(res1.argmax_idx, ref_idx as u32, "add_one={add_one} argmax");
            assert_eq!(res2.argmax_idx, ref_idx as u32, "add_one={add_one} repeat");
            assert!(
                (res1.max_logit - ref_max).abs() < 1e-4,
                "max_logit mismatch: gpu={}, cpu={}",
                res1.max_logit,
                ref_max
            );
            assert!(
                (res1.cand_count as usize) < vocab_size / 100,
                "expected <1% survivors on sharp prompt, got {}/{vocab_size}",
                res1.cand_count
            );

            let cands = scratch.read_cand_ids();
            assert!(
                cands.contains(&(row_win as u32)) && cands.contains(&(row_rival as u32)),
                "both razor-thin top-1 and top-2 must survive Stage 2 screening"
            );

            // Verify exact `min_p` candidate superset (`T = 0.8, min_p = 0.05`).
            let temp = 0.8f32;
            let min_p = 0.05f32;
            let cutoff_delta = temp * min_p.ln();
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_lm_head_bf8_cs_screen(&enc, &head, &x_buf, 0, &scratch);
            pipes.encode_lm_head_cs_collect_candidates(&enc, &head, &scratch, cutoff_delta);
            enc.end();
            batch.commit_and_wait().unwrap();

            let min_p_cands = scratch.read_cand_ids();
            for (v, &z) in exact_bf12_logits.iter().enumerate() {
                let prob_ratio = ((z - ref_max) / temp).exp();
                if prob_ratio >= min_p {
                    assert!(
                        min_p_cands.contains(&(v as u32)),
                        "min_p survivor row {v} (ratio={prob_ratio}) missing from Stage 2 candidates!"
                    );
                }
            }

            // Verify 5 unsharp random RMSNorm prompts are 100% bit-exact vs brute-force BF12.
            for prompt_seed in 0..5u64 {
                let h_rand = gen_normal_f32(hidden_size, 1.5, 0xFACE_0000 + prompt_seed);
                let mut x_rand = vec![0.0f32; hidden_size];
                cpu_ref::rmsnorm(
                    &h_rand,
                    &final_norm_w,
                    1,
                    hidden_size,
                    1e-6,
                    add_one,
                    &mut x_rand,
                )
                .unwrap();
                let ref_logits = cpu_matvec_f64(&unpacked_bf12, &x_rand, vocab_size, hidden_size);
                let (exp_idx, exp_max) = cpu_argmax_smallest_idx(&ref_logits);
                let (got, _) = pipes
                    .lm_head_bf8_m4_greedy(&ctx, &head, &x_rand, &scratch)
                    .unwrap();
                assert_eq!(
                    got.argmax_idx, exp_idx as u32,
                    "random prompt seed={prompt_seed} add_one={add_one} mismatch (gpu_max={}, cpu_max={})",
                    got.max_logit, exp_max
                );
            }
        }

        // --------------------------------------------------------------------
        // Case 3: Exact tie-breaking + non-multiple-of-128 tail vocab (`301`)
        // with winner in the final tail row `300` AND unaligned `x_offset = 4`.
        // --------------------------------------------------------------------
        let tail_vocab = 301usize;
        let tail_hidden = 256usize;
        let mut w_tail = gen_normal_bf16(tail_vocab * tail_hidden, 0.02, 0x9001);
        let norm_tail = gen_normal_f32(tail_hidden, 0.1, 0x9002);
        let h_tail = gen_normal_f32(tail_hidden, 1.0, 0x9003);
        let mut x_tail = vec![0.0f32; tail_hidden];
        cpu_ref::rmsnorm(&h_tail, &norm_tail, 1, tail_hidden, 1e-6, true, &mut x_tail).unwrap();

        // Exact tie between row 42 and last tail row 300 -> must pick smaller index 42.
        for c in 0..tail_hidden {
            let w = bf16::from_f32((x_tail[c] * 0.05).clamp(-0.08, 0.08));
            w_tail[42 * tail_hidden + c] = w;
            w_tail[300 * tail_hidden + c] = w;
        }
        let head_tie =
            Bf12LmHead::from_bf16(&ctx, &w_tail, &norm_tail, true, tail_vocab, tail_hidden)
                .unwrap();
        let scratch_tie = Bf12CsScratch::new(&ctx, tail_vocab).unwrap();
        let (res_tie, _) = pipes
            .lm_head_bf8_m4_greedy(&ctx, &head_tie, &x_tail, &scratch_tie)
            .unwrap();
        assert_eq!(
            res_tie.argmax_idx, 42,
            "exact tie must select smaller token index 42"
        );

        // Now make tail row 300 strictly win and test unaligned `x_offset = 4` fallback!
        for c in 0..tail_hidden {
            w_tail[300 * tail_hidden + c] = bf16::from_f32((x_tail[c] * 0.06).clamp(-0.08, 0.08));
        }
        let head_tail =
            Bf12LmHead::from_bf16(&ctx, &w_tail, &norm_tail, true, tail_vocab, tail_hidden)
                .unwrap();
        let mut x_pad = vec![0.0f32; tail_hidden + 1];
        x_pad[1..].copy_from_slice(&x_tail);
        let x_pad_buf = ctx.buffer_from_slice(&x_pad).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipes.encode_lm_head_bf8_m4_greedy(&enc, &head_tail, &x_pad_buf, 4, &scratch_tie);
        enc.end();
        batch.commit_and_wait().unwrap();
        assert_eq!(
            scratch_tie.read_result().argmax_idx,
            300,
            "tail row 300 winner with unaligned x fallback must be exact"
        );
    }

    fn bf16_slice_to_le_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &w in vals {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn cpu_matmul_f64(
        x: &[f32],
        w: &[f32],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * out_dim];
        for (x_row, out_row) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
            for (w_row, dst) in w.chunks_exact(in_dim).zip(out_row.iter_mut()) {
                let acc: f64 = x_row
                    .iter()
                    .zip(w_row.iter())
                    .map(|(&xv, &wv)| f64::from(xv) * f64::from(wv))
                    .sum();
                *dst = acc as f32;
            }
        }
        out
    }

    #[test]
    fn test_embed_gather_bf12_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        for &(vocab_size, hidden_size, seed) in
            &[(67usize, 64usize, 0xE001u64), (257, 2560, 0xE002)]
        {
            let w_bf16 = gen_normal_bf16(vocab_size * hidden_size, 0.02, seed);
            let bf16_le = bf16_slice_to_le_bytes(&w_bf16);

            // Verify zero-alloc streaming LE-bytes packer matches Bf12PackedHost bit-for-bit.
            let packed = Bf12PackedHost::pack_bf16(&w_bf16, vocab_size, hidden_size).unwrap();
            let mut bf8_s = vec![0u8; vocab_size * hidden_size];
            let mut m4_s = vec![0u8; vocab_size * (hidden_size / 2)];
            let mut eb_s = vec![0u8; vocab_size];
            pack_bf16_le_bytes_into(
                &bf16_le,
                vocab_size,
                hidden_size,
                &mut bf8_s,
                &mut m4_s,
                &mut eb_s,
            )
            .expect("pack_bf16_le_bytes_into failed");
            assert_eq!(bf8_s, packed.bf8);
            assert_eq!(m4_s, packed.m4);
            assert_eq!(eb_s, packed.exp_base);

            // Place into non-zero slab offsets to test slab offset arithmetic!
            let bf8_off = 32usize;
            let m4_off = 16usize;
            let eb_off = 5usize;
            let mut bf8_slab = vec![0xAAu8; bf8_off + bf8_s.len()];
            bf8_slab[bf8_off..].copy_from_slice(&bf8_s);
            let mut m4_slab = vec![0x55u8; m4_off + m4_s.len()];
            m4_slab[m4_off..].copy_from_slice(&m4_s);
            let mut eb_slab = vec![0x77u8; eb_off + eb_s.len()];
            eb_slab[eb_off..].copy_from_slice(&eb_s);

            let bf8_buf = ctx.buffer_from_bytes(&bf8_slab).unwrap();
            let m4_buf = ctx.buffer_from_bytes(&m4_slab).unwrap();
            let eb_buf = ctx.buffer_from_bytes(&eb_slab).unwrap();

            // Include valid tokens (0, mid, last) AND out-of-bounds token (must zero-fill!).
            let tokens = [
                0u32,
                13,
                (vocab_size - 1) as u32,
                (vocab_size + 7) as u32,
                1,
            ];
            let tok_off = 4usize;
            let mut tok_slab = vec![999_999u32; 1 + tokens.len()];
            tok_slab[1..].copy_from_slice(&tokens);
            let tok_buf = ctx.buffer_from_slice(&tok_slab).unwrap();

            let unpacked = packed.unpack_bf12_f32();

            // 1. Aligned fast path (`out_off = 16` bytes) + 2. Unaligned fallback (`out_off = 4`).
            for out_off in [16usize, 4usize] {
                let pad_elems = out_off / 4;
                let mut out_init = vec![123.456f32; pad_elems + tokens.len() * hidden_size];
                out_init[..pad_elems].fill(-9.0);
                let out_buf = ctx.buffer_from_slice(&out_init).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_embed_gather_bf12(
                    &enc,
                    &bf8_buf,
                    bf8_off,
                    &m4_buf,
                    m4_off,
                    &eb_buf,
                    eb_off,
                    &tok_buf,
                    tok_off,
                    &out_buf,
                    out_off,
                    vocab_size,
                    hidden_size,
                    tokens.len(),
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let got = &out_buf.as_slice::<f32>()[pad_elems..];
                for (t, &tok) in tokens.iter().enumerate() {
                    let got_row = &got[t * hidden_size..(t + 1) * hidden_size];
                    if (tok as usize) >= vocab_size {
                        assert!(
                            got_row.iter().all(|&v| v.to_bits() == 0),
                            "OOB token {tok} must zero-fill output row (out_off={out_off})"
                        );
                    } else {
                        let exp_row =
                            &unpacked[tok as usize * hidden_size..(tok as usize + 1) * hidden_size];
                        for (&g, &e) in got_row.iter().zip(exp_row.iter()) {
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "embed_gather_bf12 bit mismatch (tok={tok}, out_off={out_off})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_gemm_bf12_f32_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        for &(rows, out_dim, in_dim, seed) in &[
            (1usize, 35usize, 48usize, 0x6001u64), // non-multiple of BM/BN/BK
            (37, 67, 144, 0x6002),                 // mixed interior + boundary + partial BK
            (64, 128, 256, 0x6003),                // clean multi-tile interior
        ] {
            let w_bf16 = gen_normal_bf16(out_dim * in_dim, 0.02, seed);
            let x = gen_normal_f32(rows * in_dim, 1.0, seed ^ 0x1357);
            let packed = Bf12PackedHost::pack_bf16(&w_bf16, out_dim, in_dim).unwrap();
            let unpacked = packed.unpack_bf12_f32();

            let cpu_bf12 = cpu_matmul_f64(&x, &unpacked, rows, out_dim, in_dim);
            let mut cpu_bf16 = vec![0.0f32; rows * out_dim];
            cpu_ref::linear_bf16(&x, &w_bf16, rows, out_dim, in_dim, &mut cpu_bf16).unwrap();

            // Test BOTH aligned non-zero slab offsets AND unaligned scalar fallback!
            for &(bf8_off, m4_off, eb_off, x_off, y_off) in &[
                (32usize, 16usize, 3usize, 16usize, 16usize),
                (1, 1, 1, 4, 4),
            ] {
                let mut bf8_slab = vec![0xA5u8; bf8_off + packed.bf8.len()];
                bf8_slab[bf8_off..].copy_from_slice(&packed.bf8);
                let mut m4_slab = vec![0x5Au8; m4_off + packed.m4.len()];
                m4_slab[m4_off..].copy_from_slice(&packed.m4);
                let mut eb_slab = vec![0x33u8; eb_off + packed.exp_base.len()];
                eb_slab[eb_off..].copy_from_slice(&packed.exp_base);

                let x_pad = x_off / 4;
                let mut x_slab = vec![0.0f32; x_pad + x.len()];
                x_slab[x_pad..].copy_from_slice(&x);

                let y_pad = y_off / 4;
                let y_buf = ctx.alloc_shared((y_pad + rows * out_dim) * 4).unwrap();

                let bf8_buf = ctx.buffer_from_bytes(&bf8_slab).unwrap();
                let m4_buf = ctx.buffer_from_bytes(&m4_slab).unwrap();
                let eb_buf = ctx.buffer_from_bytes(&eb_slab).unwrap();
                let x_buf = ctx.buffer_from_slice(&x_slab).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_gemm_bf12_f32_raw(
                    &enc, &bf8_buf, bf8_off, &m4_buf, m4_off, &eb_buf, eb_off, &x_buf, x_off,
                    &y_buf, y_off, rows, out_dim, in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let gpu_y = &y_buf.as_slice::<f32>()[y_pad..];
                let max_err_bf12 = gpu_y
                    .iter()
                    .zip(cpu_bf12.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                let max_err_bf16 = gpu_y
                    .iter()
                    .zip(cpu_bf16.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0f32, f32::max);

                assert!(
                    max_err_bf12 < 1e-4,
                    "gemm_bf12_f32 ({rows}x{out_dim}x{in_dim}, bf8_off={bf8_off}, x_off={x_off}) max_err_bf12={max_err_bf12}"
                );
                assert!(
                    max_err_bf16 < 1e-4,
                    "gemm_bf12_f32 ({rows}x{out_dim}x{in_dim}, bf8_off={bf8_off}, x_off={x_off}) max_err_bf16={max_err_bf16}"
                );
            }
        }
    }

    #[test]
    fn test_gemm_bf12_f32_split4_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        // Test BOTH 4-way split (straddling BN=32 boundaries!) AND 3-way split (`d3 == 0`).
        for &(rows, in_dim, d0, d1, d2, d3, seed) in &[
            (
                37usize, 144usize, 48usize, 37usize, 19usize, 24usize, 0x7001u64,
            ),
            (35, 80, 64, 32, 17, 0, 0x7002),
        ] {
            let total_out = d0 + d1 + d2 + d3;
            let w_bf16 = gen_normal_bf16(total_out * in_dim, 0.02, seed);
            let x = gen_normal_f32(rows * in_dim, 1.0, seed ^ 0x2468);
            let packed = Bf12PackedHost::pack_bf16(&w_bf16, total_out, in_dim).unwrap();
            let unpacked = packed.unpack_bf12_f32();
            let cpu_all = cpu_matmul_f64(&x, &unpacked, rows, total_out, in_dim);

            let bf8_off = 32usize;
            let m4_off = 16usize;
            let eb_off = 4usize;
            let mut bf8_slab = vec![0u8; bf8_off + packed.bf8.len()];
            bf8_slab[bf8_off..].copy_from_slice(&packed.bf8);
            let mut m4_slab = vec![0u8; m4_off + packed.m4.len()];
            m4_slab[m4_off..].copy_from_slice(&packed.m4);
            let mut eb_slab = vec![0u8; eb_off + packed.exp_base.len()];
            eb_slab[eb_off..].copy_from_slice(&packed.exp_base);

            let bf8_buf = ctx.buffer_from_bytes(&bf8_slab).unwrap();
            let m4_buf = ctx.buffer_from_bytes(&m4_slab).unwrap();
            let eb_buf = ctx.buffer_from_bytes(&eb_slab).unwrap();
            let x_buf = ctx.buffer_from_slice(&x).unwrap();

            // Pack all output slices into a single arena buffer at non-zero offsets!
            let y0_off = 16usize;
            let y1_off = y0_off + rows * d0 * 4 + 16;
            let y2_off = y1_off + rows * d1 * 4 + 16;
            let y3_off = y2_off + rows * d2 * 4 + 16;
            let arena_bytes = y3_off + rows * d3.max(1) * 4;
            let y_arena = ctx.alloc_shared(arena_bytes).unwrap();

            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            pipes.encode_gemm_bf12_f32_split4_raw(
                &enc,
                &bf8_buf,
                bf8_off,
                &m4_buf,
                m4_off,
                &eb_buf,
                eb_off,
                &x_buf,
                0,
                &y_arena,
                y0_off,
                d0,
                &y_arena,
                y1_off,
                d1,
                &y_arena,
                y2_off,
                d2,
                &y_arena,
                if d3 > 0 { y3_off } else { y0_off },
                d3,
                rows,
                in_dim,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let arena_f32 = y_arena.as_slice::<f32>();
            let slices = [
                (y0_off / 4, 0usize, d0),
                (y1_off / 4, d0, d1),
                (y2_off / 4, d0 + d1, d2),
                (y3_off / 4, d0 + d1 + d2, d3),
            ];
            for (slice_idx, &(base_f32, col_start, dim)) in slices.iter().enumerate() {
                if dim == 0 {
                    continue;
                }
                let got_slice = &arena_f32[base_f32..base_f32 + rows * dim];
                let mut max_err = 0.0f32;
                for (r, got_row) in got_slice.chunks_exact(dim).enumerate() {
                    let ref_row =
                        &cpu_all[r * total_out + col_start..r * total_out + col_start + dim];
                    for (&g, &c) in got_row.iter().zip(ref_row.iter()) {
                        max_err = max_err.max((g - c).abs());
                    }
                }
                assert!(
                    max_err < 1e-4,
                    "gemm_bf12_f32_split4 slice {slice_idx} (d={d0},{d1},{d2},{d3}) max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn test_gemm_bf12_swiglu_interleaved_matches_cpu_f64() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        for &(rows, inter_dim, in_dim, seed) in
            &[(1usize, 19usize, 48usize, 0x8001u64), (37, 67, 144, 0x8002)]
        {
            let gate_bf16 = gen_normal_bf16(inter_dim * in_dim, 0.02, seed);
            let up_bf16 = gen_normal_bf16(inter_dim * in_dim, 0.02, seed ^ 0x5555);
            let x = gen_normal_f32(rows * in_dim, 1.0, seed ^ 0xAAAA);

            let packed =
                Bf12PackedHost::pack_gate_up_bf16(&gate_bf16, &up_bf16, inter_dim, in_dim).unwrap();
            let unpacked = packed.unpack_bf12_f32();
            let gate_up_ref = cpu_matmul_f64(&x, &unpacked, rows, inter_dim * 2, in_dim);

            let mut cpu_out = vec![0.0f32; rows * inter_dim];
            for (gu_row, dst_row) in gate_up_ref
                .chunks_exact(inter_dim * 2)
                .zip(cpu_out.chunks_exact_mut(inter_dim))
            {
                for (&pair, dst) in gu_row.as_chunks::<2>().0.iter().zip(dst_row.iter_mut()) {
                    *dst = (cpu_ref::silu_f64(f64::from(pair[0])) * f64::from(pair[1])) as f32;
                }
            }

            for &(bf8_off, m4_off, eb_off, x_off, out_off) in &[
                (32usize, 16usize, 2usize, 16usize, 16usize),
                (1, 1, 1, 4, 4),
            ] {
                let mut bf8_slab = vec![0u8; bf8_off + packed.bf8.len()];
                bf8_slab[bf8_off..].copy_from_slice(&packed.bf8);
                let mut m4_slab = vec![0u8; m4_off + packed.m4.len()];
                m4_slab[m4_off..].copy_from_slice(&packed.m4);
                let mut eb_slab = vec![0u8; eb_off + packed.exp_base.len()];
                eb_slab[eb_off..].copy_from_slice(&packed.exp_base);

                let x_pad = x_off / 4;
                let mut x_slab = vec![0.0f32; x_pad + x.len()];
                x_slab[x_pad..].copy_from_slice(&x);

                let out_pad = out_off / 4;
                let out_buf = ctx.alloc_shared((out_pad + rows * inter_dim) * 4).unwrap();

                let bf8_buf = ctx.buffer_from_bytes(&bf8_slab).unwrap();
                let m4_buf = ctx.buffer_from_bytes(&m4_slab).unwrap();
                let eb_buf = ctx.buffer_from_bytes(&eb_slab).unwrap();
                let x_buf = ctx.buffer_from_slice(&x_slab).unwrap();

                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_gemm_bf12_swiglu_interleaved_raw(
                    &enc, &bf8_buf, bf8_off, &m4_buf, m4_off, &eb_buf, eb_off, &x_buf, x_off,
                    &out_buf, out_off, rows, inter_dim, in_dim,
                );
                enc.end();
                batch.commit_and_wait().unwrap();

                let gpu_out = &out_buf.as_slice::<f32>()[out_pad..];
                let max_err = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "gemm_bf12_swiglu_interleaved ({rows}x{inter_dim}x{in_dim}, bf8_off={bf8_off}) max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn test_lm_head_bf8_m4_greedy_raw_with_nonzero_offsets_and_streaming_radii() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        let vocab_size = 513usize; // intentionally non-multiple of 128
        let hidden_size = 256usize;
        let steps = 3usize;

        let mut w_bf16 = gen_normal_bf16(vocab_size * hidden_size, 0.02, 0x9100);
        let raw_norm_w = gen_normal_f32(hidden_size, 0.15, 0x9101);
        let norm_w_folded: Vec<f32> = raw_norm_w.iter().map(|&w| 1.0 + w).collect();

        // Build 3 distinct RMSNorm'd inputs with 3 planted sharp winners.
        let planted_winners = [7usize, 255usize, 512usize];
        let mut xs = Vec::with_capacity(steps);
        for (s, &win_row) in planted_winners.iter().enumerate() {
            let h = gen_normal_f32(hidden_size, 2.0, 0x9200 + s as u64);
            let mut x = vec![0.0f32; hidden_size];
            cpu_ref::rmsnorm(&h, &raw_norm_w, 1, hidden_size, 1e-6, true, &mut x).unwrap();
            for (dst, &xv) in w_bf16[win_row * hidden_size..(win_row + 1) * hidden_size]
                .iter_mut()
                .zip(x.iter())
            {
                *dst = bf16::from_f32((xv * 0.05).clamp(-0.08, 0.08));
            }
            xs.push(x);
        }

        // Pack using the streaming zero-alloc helpers (`pack_bf16_le_bytes_into` +
        // `compute_cs_radii_f16_rows_into`) directly into non-zero slab offsets!
        let bf16_le = bf16_slice_to_le_bytes(&w_bf16);
        let bf8_off = 64usize;
        let m4_off = 32usize;
        let eb_off = 7usize;
        let cs_off = 16usize;

        let mut bf8_slab = vec![0xCCu8; bf8_off + vocab_size * hidden_size];
        let mut m4_slab = vec![0x33u8; m4_off + vocab_size * (hidden_size / 2)];
        let mut eb_slab = vec![0x99u8; eb_off + vocab_size];
        let mut cs_slab = vec![0xEEu8; cs_off + vocab_size * 2];

        pack_bf16_le_bytes_into(
            &bf16_le,
            vocab_size,
            hidden_size,
            &mut bf8_slab[bf8_off..],
            &mut m4_slab[m4_off..],
            &mut eb_slab[eb_off..],
        )
        .expect("pack_bf16_le_bytes_into failed");

        compute_cs_radii_f16_rows_into(
            &bf8_slab[bf8_off..],
            &m4_slab[m4_off..],
            &eb_slab[eb_off..],
            vocab_size,
            hidden_size,
            &norm_w_folded,
            &mut cs_slab[cs_off..],
        )
        .expect("compute_cs_radii_f16_rows_into failed");

        // Verify streaming radii bytes match `Bf12PackedHost::compute_cs_radii_f16` bit-for-bit!
        let packed = Bf12PackedHost::pack_bf16(&w_bf16, vocab_size, hidden_size).unwrap();
        let (ref_radii, _, _) = packed.compute_cs_radii_f16(&norm_w_folded, false).unwrap();
        for (r_f16, &got_le) in ref_radii
            .iter()
            .zip(cs_slab[cs_off..].as_chunks::<2>().0.iter())
        {
            assert_eq!(got_le, r_f16.to_le_bytes());
        }

        let bf8_buf = ctx.buffer_from_bytes(&bf8_slab).unwrap();
        let m4_buf = ctx.buffer_from_bytes(&m4_slab).unwrap();
        let eb_buf = ctx.buffer_from_bytes(&eb_slab).unwrap();
        let cs_buf = ctx.buffer_from_bytes(&cs_slab).unwrap();
        let scratch = Bf12CsScratch::new(&ctx, vocab_size).unwrap();

        // Pack all 3 inputs into one buffer at stride `hidden_size * 4`, starting at offset 16.
        let x_base_off = 16usize;
        let mut x_slab = vec![0.0f32; x_base_off / 4 + steps * hidden_size];
        for (s, x) in xs.iter().enumerate() {
            let start = x_base_off / 4 + s * hidden_size;
            x_slab[start..start + hidden_size].copy_from_slice(x);
        }
        let x_buf = ctx.buffer_from_slice(&x_slab).unwrap();

        // Chained results buffer: `Bf12GreedyResult[steps]` (16 B each -> non-zero offsets 0, 16, 32!)
        // plus gathered embeddings `float[steps, hidden_size]` fed directly from `argmax_idx` at offset 0!
        let res_stride = std::mem::size_of::<Bf12GreedyResult>();
        let out_results_buf = ctx.alloc_shared(steps * res_stride).unwrap();
        let gathered_buf = ctx.alloc_shared(steps * hidden_size * 4).unwrap();

        // Encode all 3 steps + chained `embed_gather_bf12` in ONE single CommandBatch (zero host sync!).
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        for s in 0..steps {
            let x_off = x_base_off + s * hidden_size * 4;
            let res_off = s * res_stride;
            pipes.encode_lm_head_bf8_m4_greedy_raw(
                &enc,
                &bf8_buf,
                bf8_off,
                &m4_buf,
                m4_off,
                &eb_buf,
                eb_off,
                &cs_buf,
                cs_off,
                &x_buf,
                x_off,
                &scratch,
                &out_results_buf,
                res_off,
                vocab_size,
                hidden_size,
            );
            // Chain `embed_gather_bf12` reading `argmax_idx` directly from `(out_results_buf, res_off)`!
            pipes.encode_embed_gather_bf12(
                &enc,
                &bf8_buf,
                bf8_off,
                &m4_buf,
                m4_off,
                &eb_buf,
                eb_off,
                &out_results_buf,
                res_off,
                &gathered_buf,
                s * hidden_size * 4,
                vocab_size,
                hidden_size,
                1,
            );
        }
        enc.end();
        batch.commit_and_wait().unwrap();

        let unpacked = packed.unpack_bf12_f32();
        let results = out_results_buf.as_slice::<Bf12GreedyResult>();
        let gathered = gathered_buf.as_slice::<f32>();

        for (s, x) in xs.iter().enumerate() {
            let ref_logits = cpu_matvec_f64(&unpacked, x, vocab_size, hidden_size);
            let (exp_idx, exp_max) = cpu_argmax_smallest_idx(&ref_logits);
            assert_eq!(exp_idx, planted_winners[s]);
            assert_eq!(
                results[s].argmax_idx, exp_idx as u32,
                "step {s} nonzero out_result_off argmax mismatch"
            );
            assert!(
                (results[s].max_logit - exp_max).abs() < 1e-4,
                "step {s} max_logit mismatch: gpu={}, cpu={}",
                results[s].max_logit,
                exp_max
            );
            let got_emb = &gathered[s * hidden_size..(s + 1) * hidden_size];
            let exp_emb = &unpacked[exp_idx * hidden_size..(exp_idx + 1) * hidden_size];
            for (&g, &e) in got_emb.iter().zip(exp_emb.iter()) {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "step {s} chained embed_gather_bf12 bit mismatch"
                );
            }
        }
    }

    #[test]
    fn test_bf8_m4_cs_overflow_and_extreme_negative_logits_stay_100pct_exact() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");

        // --------------------------------------------------------------------
        // 1. Candidate-list overflow (`max_candidates = 8` with >500 survivors):
        //    Winner is placed at row 997 (far past the 8 stored candidate slots).
        //    Stage 2 must emit unclamped `cand_count > 8` and Stage 3a must fall
        //    back to full-vocab exact BF12 scan across all 32 TGs -> exact row 997!
        //    Also exercises `cutoff_delta = f32::NAN` and `f32::NEG_INFINITY`.
        // --------------------------------------------------------------------
        {
            let vocab_size = 1024usize;
            let hidden_size = 256usize;
            let norm_w = vec![0.0f32; hidden_size]; // add_one=true => g = 1.0
            let h = gen_normal_f32(hidden_size, 1.5, 0xA100);
            let mut x = vec![0.0f32; hidden_size];
            cpu_ref::rmsnorm(&h, &norm_w, 1, hidden_size, 1e-6, true, &mut x).unwrap();

            // Cluster all 1024 rows tightly around one shared base direction so almost
            // every row satisfies `z_hat + r >= L_max`, guaranteeing >500 survivors!
            let base_row = gen_normal_f32(hidden_size, 0.05, 0xA101);
            let noise = gen_normal_f32(vocab_size * hidden_size, 0.001, 0xA102);
            let mut w_bf16 = Vec::with_capacity(vocab_size * hidden_size);
            for noise_row in noise.chunks_exact(hidden_size) {
                for (&b, &n) in base_row.iter().zip(noise_row.iter()) {
                    w_bf16.push(bf16::from_f32(b + n));
                }
            }
            // Plant true winner at row 997 with a modest +0.15 margin (< 2 * r_v so >500 survive).
            let winner = 997usize;
            for (dst, (&b, &xv)) in w_bf16[winner * hidden_size..(winner + 1) * hidden_size]
                .iter_mut()
                .zip(base_row.iter().zip(x.iter()))
            {
                *dst = bf16::from_f32(b + 0.0007 * xv);
            }

            let packed = Bf12PackedHost::pack_bf16(&w_bf16, vocab_size, hidden_size).unwrap();
            let unpacked = packed.unpack_bf12_f32();
            let ref_logits = cpu_matvec_f64(&unpacked, &x, vocab_size, hidden_size);
            let (exp_idx, exp_max) = cpu_argmax_smallest_idx(&ref_logits);
            assert_eq!(exp_idx, winner, "planted row 997 must be true BF12 argmax");

            let head = Bf12LmHead::from_packed(&ctx, &packed, &norm_w, true, false).unwrap();
            let tiny_scratch = Bf12CsScratch::with_max_candidates(&ctx, vocab_size, 8).unwrap();

            let (res, _) = pipes
                .lm_head_bf8_m4_greedy(&ctx, &head, &x, &tiny_scratch)
                .unwrap();
            assert!(
                res.cand_count > 500,
                "expected >500 survivors to trigger overflow fallback, got {}",
                res.cand_count
            );
            assert_eq!(
                res.argmax_idx, exp_idx as u32,
                "overflow fallback must recover exact winner row 997 despite max_candidates=8"
            );
            assert!(
                (res.max_logit - exp_max).abs() < 1e-4,
                "overflow fallback max_logit mismatch: gpu={}, cpu={}",
                res.max_logit,
                exp_max
            );

            // Also verify `cutoff_delta = NaN` and `cutoff_delta = -INFINITY` never falsely prune.
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let full_scratch = Bf12CsScratch::new(&ctx, vocab_size).unwrap();
            for bad_delta in [f32::NAN, f32::NEG_INFINITY] {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                pipes.encode_lm_head_bf8_cs_screen(&enc, &head, &x_buf, 0, &full_scratch);
                pipes.encode_lm_head_cs_collect_candidates(&enc, &head, &full_scratch, bad_delta);
                pipes.encode_lm_head_m4_cs_refine_greedy(&enc, &head, &x_buf, 0, &full_scratch);
                enc.end();
                batch.commit_and_wait().unwrap();

                let r = full_scratch.read_result();
                assert_eq!(
                    r.cand_count as usize, vocab_size,
                    "cutoff_delta={bad_delta} must safely keep all {vocab_size} rows"
                );
                assert_eq!(
                    r.argmax_idx, exp_idx as u32,
                    "cutoff_delta={bad_delta} must still return exact argmax"
                );
            }
        }

        // --------------------------------------------------------------------
        // 2. Extreme negative logits (`z_hat < -70_000.0`, below FP16 `-65_504`):
        //    Verifies `z_hat_f32` prevents FP16 `-inf` false drops and recovers
        //    the exact least-negative argmax row `333`.
        // --------------------------------------------------------------------
        {
            let vocab_size = 512usize;
            let hidden_size = 256usize;
            let norm_w = vec![400.0f32; hidden_size]; // add_one=false => g = 400.0
            let h = gen_normal_f32(hidden_size, 1.0, 0xB200);
            let mut x = vec![0.0f32; hidden_size];
            cpu_ref::rmsnorm(&h, &norm_w, 1, hidden_size, 1e-6, false, &mut x).unwrap();

            let winner = 333usize;
            let mut w_bf16 = vec![bf16::ZERO; vocab_size * hidden_size];
            for (r, row_dst) in w_bf16.chunks_exact_mut(hidden_size).enumerate() {
                let scale = if r == winner {
                    0.00175f32
                } else {
                    0.00190f32 + ((r % 31) as f32) * 0.000015f32
                };
                for (dst, &xv) in row_dst.iter_mut().zip(x.iter()) {
                    *dst = bf16::from_f32((-xv * scale).clamp(-2.5, 2.5));
                }
            }

            let packed = Bf12PackedHost::pack_bf16(&w_bf16, vocab_size, hidden_size).unwrap();
            let unpacked = packed.unpack_bf12_f32();
            let ref_logits = cpu_matvec_f64(&unpacked, &x, vocab_size, hidden_size);
            let (exp_idx, exp_max) = cpu_argmax_smallest_idx(&ref_logits);
            assert_eq!(exp_idx, winner);
            assert!(
                exp_max < -70_000.0,
                "test setup requires extreme negative max logit < -70,000, got {exp_max}"
            );

            let head = Bf12LmHead::from_packed(&ctx, &packed, &norm_w, false, false).unwrap();
            let scratch = Bf12CsScratch::new(&ctx, vocab_size).unwrap();
            let (res, _) = pipes
                .lm_head_bf8_m4_greedy(&ctx, &head, &x, &scratch)
                .unwrap();

            let z_hat_winner = scratch.z_hat_f32.as_slice::<f32>()[winner];
            assert!(
                z_hat_winner.is_finite() && z_hat_winner < -70_000.0,
                "z_hat_f32 must preserve exact <-70,000 value without FP16 -inf underflow (got {z_hat_winner})"
            );
            assert_eq!(
                res.argmax_idx, exp_idx as u32,
                "extreme negative logits must select exact least-negative winner 333"
            );
            assert!(
                (res.max_logit - exp_max).abs() < 1e-1,
                "extreme negative max_logit mismatch: gpu={}, cpu={}",
                res.max_logit,
                exp_max
            );
        }
    }

    #[test]
    #[ignore = "Hardware M4 Max benchmark: run with `cargo test --release -p merlin-metal bench_bf12_vs_bf16_m4_max -- --ignored --nocapture`"]
    fn bench_bf12_vs_bf16_m4_max() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let bf12_pipes = Bf12Pipelines::new(&ctx).expect("Bf12Pipelines init failed");
        let mlp_pipes = MlpHeadPipelines::new(&ctx).expect("MlpHeadPipelines init failed");

        let info = ctx.device_info();
        let copy_bw = ctx
            .bench_copy_bandwidth(256 * 1024 * 1024, 5)
            .expect("copy bandwidth probe failed");

        eprintln!("\n======================================================================");
        eprintln!(
            "BF12 (BF8+M4) & Cauchy-Schwarz lm_head Benchmark on {}",
            info.name
        );
        eprintln!(
            "Baseline copy_bandwidth_f4 (256 MiB x 2): {:.1} GB/s ({:.3} ms GPU median)",
            copy_bw.median_gb_s, copy_bw.median_gpu_ms
        );
        eprintln!("======================================================================");

        // --------------------------------------------------------------------
        // Race 1: MLP GEMV [12288, 4096] (Cold-SLC 3x ring = 302 MB BF16 / 226.5 MB BF12)
        // --------------------------------------------------------------------
        {
            let rows = 12_288usize;
            let cols = 4_096usize;
            let ring_count = 3usize;
            let batch_reps = 12usize;

            let mut w_bf16_ring = Vec::with_capacity(ring_count);
            let mut w_bf12_ring = Vec::with_capacity(ring_count);
            let mut max_pack_err = 0.0f64;

            for k in 0..ring_count {
                let w_host = gen_incompressible_qwen_bf16(
                    rows * cols,
                    0xBF12_0001_0000_0000u64 ^ ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let bf12_mat = Bf12Matrix::from_bf16(&ctx, &w_host, rows, cols).unwrap();
                max_pack_err = max_pack_err.max(bf12_mat.stats.max_row_rel_l2_err);
                let bf16_buf = ctx.buffer_from_slice(&w_host).unwrap();
                w_bf16_ring.push(bf16_buf);
                w_bf12_ring.push(bf12_mat);
            }

            let x = gen_normal_f32(cols, 1.0, 0xABCD_1234);
            let x_buf = ctx.buffer_from_slice(&x).unwrap();
            let y_bf16_buf = ctx.alloc_shared(rows * 4).unwrap();
            let y_bf12_buf = ctx.alloc_shared(rows * 4).unwrap();

            // Verify bit-close numerical parity vs GPU BF16 on ring[0] before racing.
            let batch = ctx.begin_batch().unwrap();
            let enc = batch.compute_encoder().unwrap();
            mlp_pipes.encode_gemv_bf16_uint4_2row(
                &enc,
                &w_bf16_ring[0],
                0,
                &x_buf,
                0,
                &y_bf16_buf,
                0,
                rows,
                cols,
            );
            bf12_pipes.encode_gemv_bf12_uint4_2row(
                &enc,
                &w_bf12_ring[0],
                &x_buf,
                0,
                &y_bf12_buf,
                0,
            );
            enc.end();
            batch.commit_and_wait().unwrap();

            let max_diff_vs_gpu_bf16 = y_bf16_buf
                .as_slice::<f32>()
                .iter()
                .zip(y_bf12_buf.as_slice::<f32>().iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_vs_gpu_bf16 < 1e-4,
                "MLP BF12 vs GPU BF16 max_diff={max_diff_vs_gpu_bf16} (pack_err={max_pack_err})"
            );

            let run_mlp = |use_bf12: bool| -> (f64, f64) {
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                for rep in 0..batch_reps {
                    let idx = rep % ring_count;
                    if use_bf12 {
                        bf12_pipes.encode_gemv_bf12_uint4_2row(
                            &enc,
                            &w_bf12_ring[idx],
                            &x_buf,
                            0,
                            &y_bf12_buf,
                            0,
                        );
                    } else {
                        mlp_pipes.encode_gemv_bf16_uint4_2row(
                            &enc,
                            &w_bf16_ring[idx],
                            0,
                            &x_buf,
                            0,
                            &y_bf16_buf,
                            0,
                            rows,
                            cols,
                        );
                    }
                }
                enc.end();
                let t = batch.commit_and_wait().unwrap();
                let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                (gpu / batch_reps as f64, t.wall_ms / batch_reps as f64)
            };

            // Warmup + interleaved A/B measurement.
            let _ = run_mlp(false);
            let _ = run_mlp(true);
            let mut bf16_gpu = Vec::new();
            let mut bf16_wall = Vec::new();
            let mut bf12_gpu = Vec::new();
            let mut bf12_wall = Vec::new();
            for _ in 0..9 {
                let (g0, w0) = run_mlp(false);
                let (g1, w1) = run_mlp(true);
                bf16_gpu.push(g0);
                bf16_wall.push(w0);
                bf12_gpu.push(g1);
                bf12_wall.push(w1);
            }

            let bf16_ms = median_f64(bf16_gpu);
            let bf16_w_ms = median_f64(bf16_wall);
            let bf12_ms = median_f64(bf12_gpu);
            let bf12_w_ms = median_f64(bf12_wall);

            let bf16_bytes = (rows * cols * 2 + cols * 4 + rows * 4) as f64;
            let bf12_bytes = (w_bf12_ring[0].total_bytes() + cols * 4 + rows * 4) as f64;

            eprintln!(
                "\n--- Race 1: MLP GEMV [{rows} x {cols}] (3x Cold-SLC Ring, max_diff vs GPU BF16={max_diff_vs_gpu_bf16:.2e}, pack_err={max_pack_err:.2e}) ---"
            );
            eprintln!(
                "  BF16 gemv_bf16_uint4_2row: {:.4} ms GPU ({:.4} ms wall) | phys {:.1} GB/s | {:.1}% copy BW",
                bf16_ms,
                bf16_w_ms,
                bf16_bytes / (bf16_ms * 1e6),
                100.0 * (bf16_bytes / (bf16_ms * 1e6)) / copy_bw.median_gb_s
            );
            eprintln!(
                "  BF12 gemv_bf12_uint4_2row: {:.4} ms GPU ({:.4} ms wall) | phys {:.1} GB/s | BF16-equiv {:.1} GB/s ({:.2}x)",
                bf12_ms,
                bf12_w_ms,
                bf12_bytes / (bf12_ms * 1e6),
                bf16_bytes / (bf12_ms * 1e6),
                bf16_ms / bf12_ms
            );
        }

        // --------------------------------------------------------------------
        // Race 2: lm_head [248320, 2560] with REAL Qwen3.5-4B RMS(g) = 3.21!
        // Tests BOTH a typical sharp token (~10-30 survivors) AND a hard flat
        // token (~500-2,000 survivors) to validate multi-TG Stage 3 honestly.
        // --------------------------------------------------------------------
        {
            let vocab = 248_320usize;
            let hidden = 2_560usize;

            let mut w_host = gen_incompressible_qwen_bf16(vocab * hidden, 0x1234_5678_9ABC_DEF0);
            // Match real Qwen/Qwen3.5-4B `model.norm.weight` (`add_one=true`, folded `g ~ 3.2 +/- 0.3`,
            // `RMS(g) ~ 3.21` — NOT an artificially tiny synthetic `RMS(g) = 1.0`!).
            let final_norm_w: Vec<f32> = gen_normal_f32(hidden, 0.30, 0x5555_6666)
                .into_iter()
                .map(|v| 2.2 + v)
                .collect();
            let rms_g = (final_norm_w
                .iter()
                .map(|&w| {
                    let g = f64::from(w) + 1.0;
                    g * g
                })
                .sum::<f64>()
                / hidden as f64)
                .sqrt();

            // Prompt A: Typical sharp token (~15-30 survivors).
            let h_sharp = gen_normal_f32(hidden, 2.0, 0x7777_8888);
            let mut x_sharp = vec![0.0f32; hidden];
            cpu_ref::rmsnorm(&h_sharp, &final_norm_w, 1, hidden, 1e-6, true, &mut x_sharp).unwrap();

            let sharp_winner = 123_456usize;
            for (dst, &xv) in w_host[sharp_winner * hidden..(sharp_winner + 1) * hidden]
                .iter_mut()
                .zip(x_sharp.iter())
            {
                *dst = bf16::from_f32((xv * 0.00145).clamp(-0.031, 0.031));
            }
            for k in 0..24usize {
                let row = 5_000 + k * 9_777;
                if row == sharp_winner || row >= vocab {
                    continue;
                }
                let scale = 0.00138 - (k as f32) * 0.000012;
                for (dst, &xv) in w_host[row * hidden..(row + 1) * hidden]
                    .iter_mut()
                    .zip(x_sharp.iter())
                {
                    *dst = bf16::from_f32((xv * scale).clamp(-0.031, 0.031));
                }
            }

            // Prompt B: Hard flat token (~500-2,000 survivors) — independent direction with a
            // moderate top-1 peak so hundreds/thousands of background rows pass Cauchy-Schwarz!
            let h_flat = gen_normal_f32(hidden, 2.0, 0x9999_AAAA);
            let mut x_flat = vec![0.0f32; hidden];
            cpu_ref::rmsnorm(&h_flat, &final_norm_w, 1, hidden, 1e-6, true, &mut x_flat).unwrap();

            let flat_winner = 199_199usize;
            for (dst, &xv) in w_host[flat_winner * hidden..(flat_winner + 1) * hidden]
                .iter_mut()
                .zip(x_flat.iter())
            {
                *dst = bf16::from_f32((xv * 0.00065).clamp(-0.031, 0.031));
            }

            let bf12_head =
                Bf12LmHead::from_bf16(&ctx, &w_host, &final_norm_w, true, vocab, hidden).unwrap();
            let w_bf16_buf = ctx.buffer_from_slice(&w_host).unwrap();
            drop(w_host);

            let x_sharp_buf = ctx.buffer_from_slice(&x_sharp).unwrap();
            let x_flat_buf = ctx.buffer_from_slice(&x_flat).unwrap();
            let lse_scratch = ctx
                .alloc_private(MlpHeadPipelines::lm_head_scratch_bytes(vocab))
                .unwrap();
            let lse_result = ctx
                .alloc_shared(std::mem::size_of::<LmHeadResult>())
                .unwrap();
            let cs_scratch = Bf12CsScratch::new(&ctx, vocab).unwrap();

            let lm_reps = 3usize;
            let bf16_bytes = (vocab * hidden * 2 + hidden * 4) as f64;

            eprintln!(
                "\n--- Race 2: lm_head [{vocab} x {hidden}] (Realistic Qwen3.5 RMS(g)={rms_g:.2}, mean CS radius={:.3}, max={:.3}) ---",
                bf12_head.mean_cs_radius, bf12_head.max_cs_radius
            );

            for (label, x_buf) in [
                ("2a. Sharp Token (typical)", &x_sharp_buf),
                ("2b. Hard Flat Token (high survivors)", &x_flat_buf),
            ] {
                // Verify 100% bit-exact argmax parity BEFORE racing!
                let batch = ctx.begin_batch().unwrap();
                let enc = batch.compute_encoder().unwrap();
                mlp_pipes.encode_lm_head_fused_argmax_lse(
                    &enc,
                    &w_bf16_buf,
                    0,
                    x_buf,
                    0,
                    &lse_scratch,
                    0,
                    &lse_result,
                    0,
                    vocab,
                    hidden,
                );
                bf12_pipes.encode_lm_head_bf8_m4_greedy(&enc, &bf12_head, x_buf, 0, &cs_scratch);
                enc.end();
                batch.commit_and_wait().unwrap();

                let bf16_res = lse_result.as_slice::<LmHeadResult>()[0];
                let bf12_res = cs_scratch.read_result();
                assert_eq!(
                    bf12_res.argmax_idx, bf16_res.argmax_idx,
                    "{label}: Cauchy-Schwarz BF8+M4 argmax must be 100% bit-exact vs BF16 lm_head!"
                );
                assert!(
                    (bf12_res.max_logit - bf16_res.max_logit).abs() < 1e-3,
                    "{label}: max_logit mismatch: bf12={}, bf16={}",
                    bf12_res.max_logit,
                    bf16_res.max_logit
                );

                let run_lm = |use_cs: bool| -> (f64, f64) {
                    let batch = ctx.begin_batch().unwrap();
                    let enc = batch.compute_encoder().unwrap();
                    for _ in 0..lm_reps {
                        if use_cs {
                            bf12_pipes.encode_lm_head_bf8_m4_greedy(
                                &enc,
                                &bf12_head,
                                x_buf,
                                0,
                                &cs_scratch,
                            );
                        } else {
                            mlp_pipes.encode_lm_head_fused_argmax_lse(
                                &enc,
                                &w_bf16_buf,
                                0,
                                x_buf,
                                0,
                                &lse_scratch,
                                0,
                                &lse_result,
                                0,
                                vocab,
                                hidden,
                            );
                        }
                    }
                    enc.end();
                    let t = batch.commit_and_wait().unwrap();
                    let gpu = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
                    (gpu / lm_reps as f64, t.wall_ms / lm_reps as f64)
                };

                let _ = run_lm(false);
                let _ = run_lm(true);
                let mut bf16_gpu = Vec::new();
                let mut bf16_wall = Vec::new();
                let mut cs_gpu = Vec::new();
                let mut cs_wall = Vec::new();
                for _ in 0..7 {
                    let (g0, w0) = run_lm(false);
                    let (g1, w1) = run_lm(true);
                    bf16_gpu.push(g0);
                    bf16_wall.push(w0);
                    cs_gpu.push(g1);
                    cs_wall.push(w1);
                }

                let bf16_ms = median_f64(bf16_gpu);
                let bf16_w_ms = median_f64(bf16_wall);
                let cs_ms = median_f64(cs_gpu);
                let cs_w_ms = median_f64(cs_wall);

                let survivors = bf12_res.cand_count as usize;
                let cs_phys_bytes = (bf12_head.pass1_bytes()
                    + survivors * (hidden + hidden / 2)
                    + hidden * 4) as f64;

                eprintln!(
                    "  [{label}] BIT-EXACT argmax={} (logit={:.3}) | survivors={survivors}/{vocab} ({:.4}%)",
                    bf12_res.argmax_idx,
                    bf12_res.max_logit,
                    100.0 * survivors as f64 / vocab as f64
                );
                eprintln!(
                    "    BF16 lm_head_bf16_block_stats:  {:.4} ms GPU ({:.4} ms wall) | phys {:.1} GB/s",
                    bf16_ms,
                    bf16_w_ms,
                    bf16_bytes / (bf16_ms * 1e6)
                );
                eprintln!(
                    "    BF8+M4 Cauchy-Schwarz lm_head:  {:.4} ms GPU ({:.4} ms wall) | phys {:.1} GB/s | BF16-equiv {:.1} GB/s ({:.2}x)",
                    cs_ms,
                    cs_w_ms,
                    cs_phys_bytes / (cs_ms * 1e6),
                    bf16_bytes / (cs_ms * 1e6),
                    bf16_ms / cs_ms
                );
            }
        }

        let peak_gib =
            crate::peak_phys_footprint_bytes().unwrap_or(0) as f64 / (1024.0_f64.powi(3));
        eprintln!("\nLifetime peak phys_footprint: {peak_gib:.2} GiB");
        eprintln!("======================================================================\n");
    }
}
