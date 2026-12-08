//! Bit-exact CPU reference decoders, row dequantizer, quantized linear (`f64`
//! accumulation), and quantized embedding gather for MLX `0.32.4` formats:
//!
//! - `Affine` (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`, `BF16`/`F16`/`F32` scales & biases)
//! - `Mxfp8` (`bits = 8`, `group_size = 32`, FP8 E4M3FN weights, E8M0 `u8` scales)
//! - `Nvfp4` (`bits = 4`, `group_size = 16`, FP4 E2M1 weights, FP8 E4M3FN `u8` scales)

use std::fmt;

use half::{bf16, f16};

use crate::OpsError;

/// MLX quantization format family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QuantMode {
    Affine,
    Mxfp8,
    Nvfp4,
}

impl QuantMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affine => "affine",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl fmt::Display for QuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Element storage dtype of quantization `scales` (and `biases` for `Affine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScaleDtype {
    Bf16,
    F16,
    F32,
    U8,
}

impl ScaleDtype {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::U8 => 1,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::U8 => "u8",
        }
    }
}

impl fmt::Display for ScaleDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete bit-level specification for a quantized MLX weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QuantSpec {
    pub mode: QuantMode,
    pub bits: u8,
    pub group_size: usize,
    pub scale_dtype: ScaleDtype,
}

impl QuantSpec {
    /// Whether this quantization mode stores per-group additive `biases`.
    #[inline]
    pub const fn has_biases(&self) -> bool {
        matches!(self.mode, QuantMode::Affine)
    }

    /// Number of packed `u32` words per row for `cols` logical elements.
    #[inline]
    pub const fn packed_cols_u32(&self, cols: usize) -> usize {
        (cols * self.bits as usize).div_ceil(32)
    }

    /// Logical unpacked column count corresponding to `packed_cols_u32` `u32` words.
    #[inline]
    pub const fn unpacked_cols(&self, packed_cols_u32: usize) -> usize {
        if self.bits == 0 {
            0
        } else {
            (packed_cols_u32 * 32) / self.bits as usize
        }
    }

    /// Number of quantization groups per row for `cols` logical elements.
    #[inline]
    pub const fn groups_per_row(&self, cols: usize) -> usize {
        if self.group_size == 0 {
            0
        } else {
            cols.div_ceil(self.group_size)
        }
    }

    /// Raw byte length of one packed `u32` weight row.
    #[inline]
    pub const fn weight_row_bytes(&self, cols: usize) -> usize {
        self.packed_cols_u32(cols) * 4
    }

    /// Raw byte length of one `scales` row.
    #[inline]
    pub const fn scales_row_bytes(&self, cols: usize) -> usize {
        self.groups_per_row(cols) * self.scale_dtype.byte_size()
    }

    /// Raw byte length of one `biases` row (`0` for non-affine modes).
    #[inline]
    pub const fn biases_row_bytes(&self, cols: usize) -> usize {
        if self.has_biases() {
            self.scales_row_bytes(cols)
        } else {
            0
        }
    }

    /// Validate that `(mode, bits, group_size, scale_dtype)` is a supported MLX format.
    pub fn validate(&self) -> Result<(), OpsError> {
        match self.mode {
            QuantMode::Affine => {
                if !matches!(self.bits, 4 | 6 | 8) {
                    return Err(OpsError::Shape(format!(
                        "unsupported affine bit width {}; expected 4, 6, or 8",
                        self.bits
                    )));
                }
                if !matches!(self.group_size, 32 | 64 | 128) {
                    return Err(OpsError::Shape(format!(
                        "unsupported affine group_size {}; expected 32, 64, or 128",
                        self.group_size
                    )));
                }
                if !matches!(
                    self.scale_dtype,
                    ScaleDtype::Bf16 | ScaleDtype::F16 | ScaleDtype::F32
                ) {
                    return Err(OpsError::Shape(format!(
                        "unsupported affine scale_dtype {:?}; expected Bf16, F16, or F32",
                        self.scale_dtype
                    )));
                }
            }
            QuantMode::Mxfp8 => {
                if self.bits != 8 || self.group_size != 32 || self.scale_dtype != ScaleDtype::U8 {
                    return Err(OpsError::Shape(format!(
                        "invalid mxfp8 spec {self:?}; expected bits=8, group_size=32, scale_dtype=U8"
                    )));
                }
            }
            QuantMode::Nvfp4 => {
                if self.bits != 4 || self.group_size != 16 || self.scale_dtype != ScaleDtype::U8 {
                    return Err(OpsError::Shape(format!(
                        "invalid nvfp4 spec {self:?}; expected bits=4, group_size=16, scale_dtype=U8"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validate `self` and verify that `cols` is non-zero and aligned to `group_size` and `u32` packing.
    pub fn validate_for_cols(&self, cols: usize) -> Result<(), OpsError> {
        self.validate()?;
        if cols == 0 {
            return Err(OpsError::Shape("cols must be > 0".to_string()));
        }
        if !cols.is_multiple_of(self.group_size) {
            return Err(OpsError::Shape(format!(
                "cols {cols} is not a multiple of group_size {}",
                self.group_size
            )));
        }
        let total_bits = cols.checked_mul(self.bits as usize).ok_or_else(|| {
            OpsError::Shape(format!("cols {cols} * bits {} overflows", self.bits))
        })?;
        if !total_bits.is_multiple_of(32) {
            return Err(OpsError::Shape(format!(
                "cols {cols} * bits {} = {total_bits} is not a multiple of 32",
                self.bits
            )));
        }
        Ok(())
    }

    /// Compact human-readable identifier (e.g. `affine-4bit-g64-bf16`, `mxfp8-g32`, `nvfp4-g16`).
    pub fn short_name(&self) -> String {
        match self.mode {
            QuantMode::Affine => format!(
                "affine-{}bit-g{}-{}",
                self.bits, self.group_size, self.scale_dtype
            ),
            QuantMode::Mxfp8 => format!("mxfp8-g{}", self.group_size),
            QuantMode::Nvfp4 => format!("nvfp4-g{}", self.group_size),
        }
    }
}

impl fmt::Display for QuantSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.short_name())
    }
}

/// Decode an FP8 E4M3FN byte to `f32`, matching MLX `0.32.4` bit-for-bit.
///
/// - `(v & 0x7F) == 0x7F` (`0x7F`, `0xFF`) => `f32::NAN`
/// - `e == 0` => `(-1)^s * (m / 8) * 2^-6` (preserving `+0.0` / `-0.0`)
/// - `e > 0` => `(-1)^s * (1 + m / 8) * 2^(e - 7)` (max `448.0`)
#[inline]
pub fn decode_fp8_e4m3fn(v: u8) -> f32 {
    let sign = (v & 0x80) != 0;
    if (v & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let exp = (v >> 3) & 0x0F;
    let mant = v & 0x07;
    let abs_val = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let f32_exp = ((exp as u32) + 120) << 23;
        let f32_mant = (mant as u32) << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign { -abs_val } else { abs_val }
}

/// Decode an E8M0 power-of-two scale byte to `f32`, matching MLX `0.32.4` bit-for-bit.
///
/// - `0x00` => `2^-127` (`0x0040_0000`)
/// - `0xFF` => `f32::INFINITY`
/// - otherwise => `2^(s - 127)` (`f32::from_bits((s as u32) << 23)`)
#[inline]
pub const fn decode_e8m0(s: u8) -> f32 {
    match s {
        0x00 => f32::from_bits(0x0040_0000),
        0xFF => f32::INFINITY,
        _ => f32::from_bits((s as u32) << 23),
    }
}

/// Decode an FP4 E2M1 nibble (`q & 0xF`) to `f32`, matching MLX `0.32.4` bit-for-bit.
///
/// Magnitude LUT: `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`; bit 3 is sign (`0x8 => -0.0`).
#[inline]
pub const fn decode_fp4_e2m1(q: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let val = LUT[(q & 0x07) as usize];
    if (q & 0x08) != 0 { -val } else { val }
}

/// Decode scalar `idx` from a little-endian scales (or biases) byte slice.
#[inline]
pub fn decode_scale_scalar(bytes: &[u8], idx: usize, dtype: ScaleDtype, mode: QuantMode) -> f32 {
    match (mode, dtype) {
        (QuantMode::Affine, ScaleDtype::Bf16) => {
            let off = idx * 2;
            bf16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        (QuantMode::Affine, ScaleDtype::F16) => {
            let off = idx * 2;
            f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        (QuantMode::Affine, ScaleDtype::F32) => {
            let off = idx * 4;
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        }
        (QuantMode::Mxfp8, ScaleDtype::U8) => decode_e8m0(bytes[idx]),
        (QuantMode::Nvfp4, ScaleDtype::U8) => decode_fp8_e4m3fn(bytes[idx]),
        _ => panic!("invalid scale_dtype {dtype:?} for quant mode {mode:?}"),
    }
}

fn validate_row_slices(
    spec: QuantSpec,
    w_u32_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
    cols: usize,
) -> Result<(), OpsError> {
    spec.validate_for_cols(cols)?;
    let exp_w = spec.weight_row_bytes(cols);
    let exp_s = spec.scales_row_bytes(cols);
    if w_u32_le.len() != exp_w {
        return Err(OpsError::Shape(format!(
            "quantized weight row byte length mismatch for {spec}: got {}, expected {exp_w}",
            w_u32_le.len()
        )));
    }
    if scales_le.len() != exp_s {
        return Err(OpsError::Shape(format!(
            "quantized scales row byte length mismatch for {spec}: got {}, expected {exp_s}",
            scales_le.len()
        )));
    }
    if spec.has_biases() {
        let exp_b = spec.biases_row_bytes(cols);
        match biases_le {
            Some(b) if b.len() == exp_b => {}
            Some(b) => {
                return Err(OpsError::Shape(format!(
                    "quantized biases row byte length mismatch for {spec}: got {}, expected {exp_b}",
                    b.len()
                )));
            }
            None => {
                return Err(OpsError::Shape(format!(
                    "quantized mode {spec} requires biases"
                )));
            }
        }
    } else if biases_le.is_some() {
        return Err(OpsError::Shape(format!(
            "quantized mode {spec} does not take biases"
        )));
    }
    Ok(())
}

/// Dequantize a single quantized row into `out[..cols]`, bit-identical to MLX `0.32.4`.
pub fn dequantize_row_into(
    spec: QuantSpec,
    w_u32_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
    cols: usize,
    out: &mut [f32],
) -> Result<(), OpsError> {
    validate_row_slices(spec, w_u32_le, scales_le, biases_le, cols)?;
    if out.len() != cols {
        return Err(OpsError::Shape(format!(
            "dequantize_row_into output length mismatch: got {}, expected {cols}",
            out.len()
        )));
    }

    let gsz = spec.group_size;
    let num_groups = cols / gsz;

    match (spec.mode, spec.bits) {
        (QuantMode::Affine, 4) => {
            let biases = biases_le.expect("validated above");
            let bytes_per_group = gsz / 2;
            for g in 0..num_groups {
                let scale = decode_scale_scalar(scales_le, g, spec.scale_dtype, QuantMode::Affine);
                let bias = decode_scale_scalar(biases, g, spec.scale_dtype, QuantMode::Affine);
                let w_group = &w_u32_le[g * bytes_per_group..(g + 1) * bytes_per_group];
                let out_group = &mut out[g * gsz..(g + 1) * gsz];
                for (pair_idx, &byte) in w_group.iter().enumerate() {
                    let q0 = (byte & 0x0F) as f32;
                    let q1 = (byte >> 4) as f32;
                    out_group[pair_idx * 2] = q0 * scale + bias;
                    out_group[pair_idx * 2 + 1] = q1 * scale + bias;
                }
            }
        }
        (QuantMode::Affine, 6) => {
            let biases = biases_le.expect("validated above");
            // 4 elements per 3 consecutive LE bytes (16 elements per 3 u32 words).
            // Since group_size is in {32, 64, 128}, every group is an exact multiple of 24 bytes.
            let bytes_per_group = (gsz * 3) / 4;
            for g in 0..num_groups {
                let scale = decode_scale_scalar(scales_le, g, spec.scale_dtype, QuantMode::Affine);
                let bias = decode_scale_scalar(biases, g, spec.scale_dtype, QuantMode::Affine);
                let w_group = &w_u32_le[g * bytes_per_group..(g + 1) * bytes_per_group];
                let out_group = &mut out[g * gsz..(g + 1) * gsz];
                for (pack_idx, &[b0, b1, b2]) in w_group.as_chunks::<3>().0.iter().enumerate() {
                    let q0 = (b0 & 0x3F) as f32;
                    let q1 = ((b0 >> 6) | ((b1 & 0x0F) << 2)) as f32;
                    let q2 = ((b1 >> 4) | ((b2 & 0x03) << 4)) as f32;
                    let q3 = (b2 >> 2) as f32;
                    let base = pack_idx * 4;
                    out_group[base] = q0 * scale + bias;
                    out_group[base + 1] = q1 * scale + bias;
                    out_group[base + 2] = q2 * scale + bias;
                    out_group[base + 3] = q3 * scale + bias;
                }
            }
        }
        (QuantMode::Affine, 8) => {
            let biases = biases_le.expect("validated above");
            for g in 0..num_groups {
                let scale = decode_scale_scalar(scales_le, g, spec.scale_dtype, QuantMode::Affine);
                let bias = decode_scale_scalar(biases, g, spec.scale_dtype, QuantMode::Affine);
                let w_group = &w_u32_le[g * gsz..(g + 1) * gsz];
                let out_group = &mut out[g * gsz..(g + 1) * gsz];
                for (dst, &byte) in out_group.iter_mut().zip(w_group.iter()) {
                    *dst = (byte as f32) * scale + bias;
                }
            }
        }
        (QuantMode::Mxfp8, 8) => {
            for g in 0..num_groups {
                let scale = decode_e8m0(scales_le[g]);
                let w_group = &w_u32_le[g * gsz..(g + 1) * gsz];
                let out_group = &mut out[g * gsz..(g + 1) * gsz];
                for (dst, &byte) in out_group.iter_mut().zip(w_group.iter()) {
                    *dst = decode_fp8_e4m3fn(byte) * scale;
                }
            }
        }
        (QuantMode::Nvfp4, 4) => {
            let bytes_per_group = gsz / 2;
            for g in 0..num_groups {
                let scale = decode_fp8_e4m3fn(scales_le[g]);
                let w_group = &w_u32_le[g * bytes_per_group..(g + 1) * bytes_per_group];
                let out_group = &mut out[g * gsz..(g + 1) * gsz];
                for (pair_idx, &byte) in w_group.iter().enumerate() {
                    out_group[pair_idx * 2] = decode_fp4_e2m1(byte & 0x0F) * scale;
                    out_group[pair_idx * 2 + 1] = decode_fp4_e2m1(byte >> 4) * scale;
                }
            }
        }
        _ => unreachable!("QuantSpec::validate_for_cols already validated mode and bits"),
    }

    Ok(())
}

fn validate_matrix_slices(
    rows: usize,
    cols: usize,
    spec: QuantSpec,
    w_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
) -> Result<(usize, usize, usize), OpsError> {
    if rows == 0 {
        return Err(OpsError::Shape("rows must be > 0".to_string()));
    }
    spec.validate_for_cols(cols)?;
    let w_row_bytes = spec.weight_row_bytes(cols);
    let s_row_bytes = spec.scales_row_bytes(cols);
    let b_row_bytes = spec.biases_row_bytes(cols);

    let exp_w = rows
        .checked_mul(w_row_bytes)
        .ok_or_else(|| OpsError::Shape("quantized weight byte length overflow".to_string()))?;
    let exp_s = rows
        .checked_mul(s_row_bytes)
        .ok_or_else(|| OpsError::Shape("quantized scales byte length overflow".to_string()))?;
    let exp_b = rows
        .checked_mul(b_row_bytes)
        .ok_or_else(|| OpsError::Shape("quantized biases byte length overflow".to_string()))?;

    if w_le.len() != exp_w {
        return Err(OpsError::Shape(format!(
            "quantized weight matrix byte length mismatch for {spec} [{rows}, {cols}]: got {}, expected {exp_w}",
            w_le.len()
        )));
    }
    if scales_le.len() != exp_s {
        return Err(OpsError::Shape(format!(
            "quantized scales matrix byte length mismatch for {spec} [{rows}, {cols}]: got {}, expected {exp_s}",
            scales_le.len()
        )));
    }
    if spec.has_biases() {
        match biases_le {
            Some(b) if b.len() == exp_b => {}
            Some(b) => {
                return Err(OpsError::Shape(format!(
                    "quantized biases matrix byte length mismatch for {spec} [{rows}, {cols}]: got {}, expected {exp_b}",
                    b.len()
                )));
            }
            None => {
                return Err(OpsError::Shape(format!(
                    "quantized mode {spec} requires biases"
                )));
            }
        }
    } else if biases_le.is_some() {
        return Err(OpsError::Shape(format!(
            "quantized mode {spec} does not take biases"
        )));
    }

    Ok((w_row_bytes, s_row_bytes, b_row_bytes))
}

/// Exact `f64`-accumulated quantized linear projection into `out[seq_len, rows]`:
/// `out[t, r] = sum_c x[t, c] * dequant(W)[r, c]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_quantized_f64_into(
    x: &[f32],
    rows: usize,
    cols: usize,
    seq_len: usize,
    spec: QuantSpec,
    w_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
    out: &mut [f32],
) -> Result<(), OpsError> {
    if seq_len == 0 {
        return Err(OpsError::Shape("seq_len must be > 0".to_string()));
    }
    let (w_row_bytes, s_row_bytes, b_row_bytes) =
        validate_matrix_slices(rows, cols, spec, w_le, scales_le, biases_le)?;
    if x.len() != seq_len * cols {
        return Err(OpsError::Shape(format!(
            "linear_quantized_f64 x length mismatch: got {}, expected {} (seq_len={seq_len}, cols={cols})",
            x.len(),
            seq_len * cols
        )));
    }
    if out.len() != seq_len * rows {
        return Err(OpsError::Shape(format!(
            "linear_quantized_f64 out length mismatch: got {}, expected {} (seq_len={seq_len}, rows={rows})",
            out.len(),
            seq_len * rows
        )));
    }

    let mut row_buf = vec![0.0f32; cols];
    for r in 0..rows {
        let w_row = &w_le[r * w_row_bytes..(r + 1) * w_row_bytes];
        let s_row = &scales_le[r * s_row_bytes..(r + 1) * s_row_bytes];
        let b_row = biases_le.map(|b| &b[r * b_row_bytes..(r + 1) * b_row_bytes]);
        dequantize_row_into(spec, w_row, s_row, b_row, cols, &mut row_buf)?;

        for t in 0..seq_len {
            let x_row = &x[t * cols..(t + 1) * cols];
            let mut acc = 0.0f64;
            for (&xv, &wv) in x_row.iter().zip(row_buf.iter()) {
                acc += (xv as f64) * (wv as f64);
            }
            out[t * rows + r] = acc as f32;
        }
    }

    Ok(())
}

/// Exact `f64`-accumulated quantized linear projection returning `[seq_len, rows]`:
/// `out[t, r] = sum_c x[t, c] * dequant(W)[r, c]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_quantized_f64(
    x: &[f32],
    rows: usize,
    cols: usize,
    seq_len: usize,
    spec: QuantSpec,
    w_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
) -> Result<Vec<f32>, OpsError> {
    let mut out = vec![0.0f32; seq_len.saturating_mul(rows)];
    linear_quantized_f64_into(
        x, rows, cols, seq_len, spec, w_le, scales_le, biases_le, &mut out,
    )?;
    Ok(out)
}

/// Gather and dequantize `token_ids.len()` rows from a quantized `[vocab_size, hidden_size]`
/// embedding table into `out[token_ids.len(), hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn embed_gather_quantized_into(
    token_ids: &[u32],
    vocab_size: usize,
    hidden_size: usize,
    spec: QuantSpec,
    w_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
    out: &mut [f32],
) -> Result<(), OpsError> {
    let (w_row_bytes, s_row_bytes, b_row_bytes) =
        validate_matrix_slices(vocab_size, hidden_size, spec, w_le, scales_le, biases_le)?;
    if out.len() != token_ids.len() * hidden_size {
        return Err(OpsError::Shape(format!(
            "embed_gather_quantized out length mismatch: got {}, expected {} (tokens={}, hidden={hidden_size})",
            out.len(),
            token_ids.len() * hidden_size,
            token_ids.len()
        )));
    }
    for (t, &tok) in token_ids.iter().enumerate() {
        let idx = tok as usize;
        if idx >= vocab_size {
            return Err(OpsError::OutOfBounds(format!(
                "token id {idx} >= vocab_size {vocab_size}"
            )));
        }
        let w_row = &w_le[idx * w_row_bytes..(idx + 1) * w_row_bytes];
        let s_row = &scales_le[idx * s_row_bytes..(idx + 1) * s_row_bytes];
        let b_row = biases_le.map(|b| &b[idx * b_row_bytes..(idx + 1) * b_row_bytes]);
        let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
        dequantize_row_into(spec, w_row, s_row, b_row, hidden_size, dst)?;
    }
    Ok(())
}

/// Gather and dequantize `token_ids.len()` rows from a quantized `[vocab_size, hidden_size]`
/// embedding table, returning `[token_ids.len(), hidden_size]` as `Vec<f32>`.
#[allow(clippy::too_many_arguments)]
pub fn embed_gather_quantized_f32(
    token_ids: &[u32],
    vocab_size: usize,
    hidden_size: usize,
    spec: QuantSpec,
    w_le: &[u8],
    scales_le: &[u8],
    biases_le: Option<&[u8]>,
) -> Result<Vec<f32>, OpsError> {
    let mut out = vec![0.0f32; token_ids.len().saturating_mul(hidden_size)];
    embed_gather_quantized_into(
        token_ids,
        vocab_size,
        hidden_size,
        spec,
        w_le,
        scales_le,
        biases_le,
        &mut out,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_u4(vals: &[u8]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(8));
        let mut out = Vec::with_capacity(vals.len() / 2);
        for &[a, b] in vals.as_chunks::<2>().0 {
            out.push((a & 0x0F) | ((b & 0x0F) << 4));
        }
        out
    }

    fn pack_u6(vals: &[u8]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(16));
        let mut out = Vec::with_capacity((vals.len() * 3) / 4);
        for &[a, b, c, d] in vals.as_chunks::<4>().0 {
            let q0 = a & 0x3F;
            let q1 = b & 0x3F;
            let q2 = c & 0x3F;
            let q3 = d & 0x3F;
            out.push(q0 | ((q1 & 0x03) << 6));
            out.push((q1 >> 2) | ((q2 & 0x0F) << 4));
            out.push((q2 >> 4) | (q3 << 2));
        }
        out
    }

    fn encode_scales(vals: &[f32], dtype: ScaleDtype) -> Vec<u8> {
        let mut out = Vec::new();
        for &v in vals {
            match dtype {
                ScaleDtype::Bf16 => out.extend_from_slice(&bf16::from_f32(v).to_le_bytes()),
                ScaleDtype::F16 => out.extend_from_slice(&f16::from_f32(v).to_le_bytes()),
                ScaleDtype::F32 => out.extend_from_slice(&v.to_le_bytes()),
                ScaleDtype::U8 => panic!("use raw u8 bytes for U8 scales"),
            }
        }
        out
    }

    #[test]
    fn quant_spec_geometry_helpers() {
        let a4 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        assert!(a4.has_biases());
        assert_eq!(a4.packed_cols_u32(128), 16);
        assert_eq!(a4.unpacked_cols(16), 128);
        assert_eq!(a4.groups_per_row(128), 2);
        assert_eq!(a4.weight_row_bytes(128), 64);
        assert_eq!(a4.scales_row_bytes(128), 4);
        assert_eq!(a4.biases_row_bytes(128), 4);

        let a6 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 6,
            group_size: 32,
            scale_dtype: ScaleDtype::F16,
        };
        assert_eq!(a6.packed_cols_u32(128), 24);
        assert_eq!(a6.unpacked_cols(24), 128);
        assert_eq!(a6.groups_per_row(128), 4);
        assert_eq!(a6.weight_row_bytes(128), 96);
        assert_eq!(a6.scales_row_bytes(128), 8);
        assert_eq!(a6.biases_row_bytes(128), 8);

        let a8 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 8,
            group_size: 128,
            scale_dtype: ScaleDtype::F32,
        };
        assert_eq!(a8.packed_cols_u32(256), 64);
        assert_eq!(a8.unpacked_cols(64), 256);
        assert_eq!(a8.groups_per_row(256), 2);
        assert_eq!(a8.weight_row_bytes(256), 256);
        assert_eq!(a8.scales_row_bytes(256), 8);
        assert_eq!(a8.biases_row_bytes(256), 8);

        let mx8 = QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 32,
            scale_dtype: ScaleDtype::U8,
        };
        assert!(!mx8.has_biases());
        assert_eq!(mx8.packed_cols_u32(128), 32);
        assert_eq!(mx8.groups_per_row(128), 4);
        assert_eq!(mx8.weight_row_bytes(128), 128);
        assert_eq!(mx8.scales_row_bytes(128), 4);
        assert_eq!(mx8.biases_row_bytes(128), 0);

        let nv4 = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };
        assert!(!nv4.has_biases());
        assert_eq!(nv4.packed_cols_u32(128), 16);
        assert_eq!(nv4.groups_per_row(128), 8);
        assert_eq!(nv4.weight_row_bytes(128), 64);
        assert_eq!(nv4.scales_row_bytes(128), 8);
        assert_eq!(nv4.biases_row_bytes(128), 0);
    }

    #[test]
    fn decode_fp8_e4m3fn_all_256_values() {
        for v in 0u8..=255 {
            let got = decode_fp8_e4m3fn(v);
            if (v & 0x7F) == 0x7F {
                assert!(got.is_nan(), "expected NaN for 0x{v:02X}, got {got}");
                continue;
            }
            let sign = if (v & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
            let e = ((v >> 3) & 0x0F) as i32;
            let m = (v & 0x07) as f64;
            let expected = if e == 0 {
                sign * (m / 8.0) * 2.0f64.powi(-6)
            } else {
                sign * (1.0 + m / 8.0) * 2.0f64.powi(e - 7)
            } as f32;
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "bit mismatch for fp8 0x{v:02X}: got {got} (0x{:08X}), expected {expected} (0x{:08X})",
                got.to_bits(),
                expected.to_bits()
            );
        }
        assert_eq!(decode_fp8_e4m3fn(0x00).to_bits(), 0x0000_0000);
        assert_eq!(decode_fp8_e4m3fn(0x80).to_bits(), 0x8000_0000);
        assert_eq!(decode_fp8_e4m3fn(0x7E), 448.0);
        assert_eq!(decode_fp8_e4m3fn(0xFE), -448.0);
        assert!(decode_fp8_e4m3fn(0x7F).is_nan());
        assert!(decode_fp8_e4m3fn(0xFF).is_nan());
    }

    #[test]
    fn decode_e8m0_all_256_values() {
        assert_eq!(decode_e8m0(0x00).to_bits(), 0x0040_0000);
        assert_eq!(decode_e8m0(0x00), 2.0f32.powi(-127));
        assert!(decode_e8m0(0xFF).is_infinite() && decode_e8m0(0xFF).is_sign_positive());
        assert_eq!(decode_e8m0(127), 1.0);
        for s in 1u8..=254 {
            let got = decode_e8m0(s);
            let expected = 2.0f32.powi(s as i32 - 127);
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "e8m0 mismatch at 0x{s:02X}"
            );
        }
    }

    #[test]
    fn decode_fp4_e2m1_all_16_nibbles() {
        let expected: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (q, &exp) in expected.iter().enumerate() {
            let got = decode_fp4_e2m1(q as u8);
            assert_eq!(got.to_bits(), exp.to_bits(), "fp4 mismatch at nibble {q}");
        }
        assert_eq!(decode_fp4_e2m1(0x08).to_bits(), 0x8000_0000);
    }

    #[test]
    fn dequantize_affine_4_6_8_with_negative_scales_and_all_group_sizes_and_dtypes() {
        for bits in [4u8, 6, 8] {
            for group_size in [32usize, 64, 128] {
                for scale_dtype in [ScaleDtype::Bf16, ScaleDtype::F16, ScaleDtype::F32] {
                    let cols = 128;
                    let num_groups = cols / group_size;
                    let spec = QuantSpec {
                        mode: QuantMode::Affine,
                        bits,
                        group_size,
                        scale_dtype,
                    };
                    let max_q = (1u16 << bits) - 1;
                    let qs: Vec<u8> = (0..cols)
                        .map(|i| ((i * 13 + 5) % (max_q as usize + 1)) as u8)
                        .collect();
                    let w_bytes = match bits {
                        4 => pack_u4(&qs),
                        6 => pack_u6(&qs),
                        8 => qs.clone(),
                        _ => unreachable!(),
                    };
                    // Mix positive and negative scales!
                    let raw_scales: Vec<f32> = (0..num_groups)
                        .map(|g| {
                            if g % 2 == 0 {
                                0.125 * (g as f32 + 1.0)
                            } else {
                                -0.375 * (g as f32 + 1.0)
                            }
                        })
                        .collect();
                    let raw_biases: Vec<f32> = (0..num_groups)
                        .map(|g| if g % 2 == 0 { -1.25 } else { 2.5 })
                        .collect();
                    let s_bytes = encode_scales(&raw_scales, scale_dtype);
                    let b_bytes = encode_scales(&raw_biases, scale_dtype);

                    let mut out = vec![0.0f32; cols];
                    dequantize_row_into(spec, &w_bytes, &s_bytes, Some(&b_bytes), cols, &mut out)
                        .unwrap();

                    for c in 0..cols {
                        let g = c / group_size;
                        let sc = decode_scale_scalar(&s_bytes, g, scale_dtype, QuantMode::Affine);
                        let bi = decode_scale_scalar(&b_bytes, g, scale_dtype, QuantMode::Affine);
                        let exp = (qs[c] as f32) * sc + bi;
                        assert_eq!(
                            out[c].to_bits(),
                            exp.to_bits(),
                            "mismatch for {spec} col {c}: got {}, exp {exp}",
                            out[c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn affine6_cross_word_boundaries_all_64_codes() {
        // 64 elements = 48 bytes = 12 u32 words; tests every 6-bit value 0..=63
        // and specifically verifies q5 (straddles u32 word 0/1) and q10 (straddles u32 word 1/2).
        let qs: Vec<u8> = (0..64u8).collect();
        let w_bytes = pack_u6(&qs);
        assert_eq!(w_bytes.len(), 48);
        let s_bytes = encode_scales(&[0.25, -0.5], ScaleDtype::F32);
        let b_bytes = encode_scales(&[-3.0, 10.0], ScaleDtype::F32);
        let spec = QuantSpec {
            mode: QuantMode::Affine,
            bits: 6,
            group_size: 32,
            scale_dtype: ScaleDtype::F32,
        };
        let mut out = vec![0.0f32; 64];
        dequantize_row_into(spec, &w_bytes, &s_bytes, Some(&b_bytes), 64, &mut out).unwrap();
        for (i, &val) in out.iter().enumerate() {
            let exp = if i < 32 {
                (i as f32) * 0.25 - 3.0
            } else {
                (i as f32) * -0.5 + 10.0
            };
            assert_eq!(val.to_bits(), exp.to_bits(), "6-bit elem {i}");
        }
    }

    #[test]
    fn dequantize_mxfp8_and_nvfp4_edge_bytes() {
        // MXFP8: 64 cols = 2 groups of 32; test 0x00, 0x80, 0x38 (1.0), 0x7E (448.0), 0x7F (NaN), 0xFF (NaN)
        // with scale edge bytes 0x00 (2^-127) and 0xFF (+inf).
        let spec_mx = QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 32,
            scale_dtype: ScaleDtype::U8,
        };
        let mut w_mx = vec![0x38u8; 64]; // 1.0
        w_mx[0] = 0x00; // +0.0
        w_mx[1] = 0x80; // -0.0
        w_mx[2] = 0x7E; // +448.0
        w_mx[3] = 0x7F; // NaN
        w_mx[32] = 0x38; // 1.0 * +inf = +inf
        w_mx[33] = 0x00; // 0.0 * +inf = NaN
        w_mx[34] = 0xFF; // NaN
        let scales_mx = vec![0x00u8, 0xFFu8];
        let mut out_mx = vec![0.0f32; 64];
        dequantize_row_into(spec_mx, &w_mx, &scales_mx, None, 64, &mut out_mx).unwrap();
        assert_eq!(out_mx[0].to_bits(), 0x0000_0000);
        assert_eq!(out_mx[1].to_bits(), 0x8000_0000);
        assert_eq!(out_mx[2], 448.0 * 2.0f32.powi(-127));
        assert!(out_mx[3].is_nan());
        assert_eq!(out_mx[4], 2.0f32.powi(-127));
        assert!(out_mx[32].is_infinite() && out_mx[32].is_sign_positive());
        assert!(out_mx[33].is_nan());
        assert!(out_mx[34].is_nan());

        // NVFP4: 48 cols = 3 groups of 16; test scales 0x00 (+0.0), 0x38 (1.0), 0x7F (NaN) and all 16 nibbles.
        let spec_nv = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };
        let nibs: Vec<u8> = (0..48).map(|i| (i % 16) as u8).collect();
        let w_nv = pack_u4(&nibs);
        let scales_nv = vec![0x00u8, 0x38u8, 0x7Fu8];
        let mut out_nv = vec![0.0f32; 48];
        dequantize_row_into(spec_nv, &w_nv, &scales_nv, None, 48, &mut out_nv).unwrap();
        // Group 0: scale = +0.0 => positive nibbles give +0.0, negative nibbles give -0.0
        assert_eq!(out_nv[0].to_bits(), 0x0000_0000);
        assert_eq!(out_nv[8].to_bits(), 0x8000_0000);
        // Group 1: scale = 1.0 => exact LUT values
        assert_eq!(out_nv[16 + 7], 6.0);
        assert_eq!(out_nv[16 + 8].to_bits(), 0x8000_0000);
        assert_eq!(out_nv[16 + 15], -6.0);
        // Group 2: scale = NaN => all NaN
        for &v in &out_nv[32..48] {
            assert!(v.is_nan());
        }
    }

    #[test]
    fn linear_quantized_f64_uses_f64_accumulation_and_matches_dense_dot() {
        // Catastrophic cancellation test: row has [1e8, 1.0, ..., -1e8] where f32 loses the 1.0s
        // while f64 accumulation preserves the exact sum.
        let cols = 64;
        let rows = 2;
        let seq_len = 2;
        let spec = QuantSpec {
            mode: QuantMode::Affine,
            bits: 8,
            group_size: 64,
            scale_dtype: ScaleDtype::F32,
        };
        // Row 0: all ones (q=1, scale=1, bias=0); Row 1: alternating +1, -1 (q=0/2, scale=1, bias=-1)
        let mut w = vec![1u8; cols];
        w.extend((0..cols).map(|i| if i % 2 == 0 { 2u8 } else { 0u8 }));
        let scales = encode_scales(&[1.0, 1.0], ScaleDtype::F32);
        let biases = encode_scales(&[0.0, -1.0], ScaleDtype::F32);

        let mut x = vec![0.0f32; seq_len * cols];
        // Token 0: x[0] = 1e8, x[1..63] = 1.0 (62 ones), x[63] = -1e8 => exact sum = 62.0
        x[0] = 1e8;
        x[1..63].fill(1.0);
        x[63] = -1e8;
        // Token 1: x = [1.0, 2.0, ..., 64.0]
        for c in 0..cols {
            x[cols + c] = (c + 1) as f32;
        }

        let y = linear_quantized_f64(&x, rows, cols, seq_len, spec, &w, &scales, Some(&biases))
            .unwrap();
        // Token 0, row 0: exact f64 sum = 62.0 (f32 accumulation would give 0.0!)
        assert_eq!(y[0], 62.0);
        // Token 0, row 1: 1e8*(+1) + (-1e8)*(-1) + 0 = 2e8 (note c=1..62 has 31 odd (-1) and 31 even (+1) -> cancel!)
        assert_eq!(y[1], 2e8);
        // Token 1, row 0: sum(1..=64) = 2080.0
        assert_eq!(y[2], 2080.0);
        // Token 1, row 1: sum((2k+1) - (2k+2)) for k=0..32 = -32.0
        assert_eq!(y[3], -32.0);
    }

    #[test]
    fn embed_gather_quantized_all_5_modes_and_oob() {
        let vocab_size = 4;
        let hidden_size = 64;
        let token_ids = [3u32, 0, 2, 3];

        let specs = [
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 4,
                group_size: 64,
                scale_dtype: ScaleDtype::Bf16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 6,
                group_size: 32,
                scale_dtype: ScaleDtype::F16,
            },
            QuantSpec {
                mode: QuantMode::Affine,
                bits: 8,
                group_size: 64,
                scale_dtype: ScaleDtype::F32,
            },
            QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                scale_dtype: ScaleDtype::U8,
            },
            QuantSpec {
                mode: QuantMode::Nvfp4,
                bits: 4,
                group_size: 16,
                scale_dtype: ScaleDtype::U8,
            },
        ];

        for spec in specs {
            let w_row_b = spec.weight_row_bytes(hidden_size);
            let s_row_b = spec.scales_row_bytes(hidden_size);
            let b_row_b = spec.biases_row_bytes(hidden_size);
            // Deterministic valid bytes (avoiding FP8 NaN 0x7F/0xFF and E8M0 0xFF).
            let w: Vec<u8> = (0..vocab_size * w_row_b)
                .map(|i| ((i * 37 + 11) % 0x70) as u8)
                .collect();
            let s: Vec<u8> = if spec.scale_dtype == ScaleDtype::U8 {
                (0..vocab_size * s_row_b)
                    .map(|i| match spec.mode {
                        QuantMode::Mxfp8 => (124 + (i % 7)) as u8,
                        QuantMode::Nvfp4 => (0x30 + (i % 16)) as u8,
                        QuantMode::Affine => unreachable!(),
                    })
                    .collect()
            } else {
                let vals: Vec<f32> = (0..vocab_size * spec.groups_per_row(hidden_size))
                    .map(|i| if i % 2 == 0 { 0.25 } else { -0.5 })
                    .collect();
                encode_scales(&vals, spec.scale_dtype)
            };
            let b = if spec.has_biases() {
                let vals: Vec<f32> = (0..vocab_size * spec.groups_per_row(hidden_size))
                    .map(|i| (i as f32) * 0.125 - 1.0)
                    .collect();
                Some(encode_scales(&vals, spec.scale_dtype))
            } else {
                None
            };

            let gathered = embed_gather_quantized_f32(
                &token_ids,
                vocab_size,
                hidden_size,
                spec,
                &w,
                &s,
                b.as_deref(),
            )
            .unwrap();
            assert_eq!(gathered.len(), token_ids.len() * hidden_size);

            let mut expected_row = vec![0.0f32; hidden_size];
            for (t, &tok) in token_ids.iter().enumerate() {
                let idx = tok as usize;
                let b_row = b
                    .as_deref()
                    .map(|bb| &bb[idx * b_row_b..(idx + 1) * b_row_b]);
                dequantize_row_into(
                    spec,
                    &w[idx * w_row_b..(idx + 1) * w_row_b],
                    &s[idx * s_row_b..(idx + 1) * s_row_b],
                    b_row,
                    hidden_size,
                    &mut expected_row,
                )
                .unwrap();
                let got_row = &gathered[t * hidden_size..(t + 1) * hidden_size];
                for c in 0..hidden_size {
                    assert_eq!(got_row[c].to_bits(), expected_row[c].to_bits());
                }
            }

            // Empty token_ids returns empty Vec cleanly.
            let empty = embed_gather_quantized_f32(
                &[],
                vocab_size,
                hidden_size,
                spec,
                &w,
                &s,
                b.as_deref(),
            )
            .unwrap();
            assert!(empty.is_empty());

            // Out-of-bounds token id returns OpsError::OutOfBounds.
            let err = embed_gather_quantized_f32(
                &[vocab_size as u32],
                vocab_size,
                hidden_size,
                spec,
                &w,
                &s,
                b.as_deref(),
            )
            .unwrap_err();
            assert!(matches!(err, OpsError::OutOfBounds(_)));
        }
    }

    #[test]
    fn rejects_invalid_specs_and_mismatched_buffers() {
        let bad_bits = QuantSpec {
            mode: QuantMode::Affine,
            bits: 5,
            group_size: 64,
            scale_dtype: ScaleDtype::Bf16,
        };
        assert!(bad_bits.validate().is_err());

        let bad_mx = QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 64,
            scale_dtype: ScaleDtype::U8,
        };
        assert!(bad_mx.validate().is_err());

        let bad_nv = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::Bf16,
        };
        assert!(bad_nv.validate().is_err());

        let good_nv = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            scale_dtype: ScaleDtype::U8,
        };
        let mut out = vec![0.0f32; 16];
        // Passing biases to Nvfp4 must error.
        assert!(
            dequantize_row_into(
                good_nv,
                &[0u8; 8],
                &[0x38u8; 1],
                Some(&[0u8; 1]),
                16,
                &mut out
            )
            .is_err()
        );
        // Missing biases for Affine must error.
        let good_a4 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 4,
            group_size: 32,
            scale_dtype: ScaleDtype::Bf16,
        };
        let mut out32 = vec![0.0f32; 32];
        assert!(dequantize_row_into(good_a4, &[0u8; 16], &[0u8; 2], None, 32, &mut out32).is_err());
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn matches_mlx_0_32_4_cpu_golden_vectors_bit_for_bit() {
        // Generated directly from live MLX 0.32.4 CPU `mx.quantize` / `mx.dequantize` /
        // `mx.quantized_matmul` (rows=2, cols=64, seq_len=2). Includes real negative scales
        // produced by MLX in `affine6_g32_f16` and `affine8_g32_f32`.
        const X_BITS: [u32; 128] = [
            0xBE01F2B5, 0xBD80EBDA, 0x3EAC08EC, 0xBF352A1D, 0xBE8FB596, 0xBF85D13D, 0xBB119DE0,
            0xBFA6A942, 0x3E8268D4, 0x3DB3FE32, 0x3D11AC41, 0xBE96E9C8, 0xBF1C3CE0, 0x3E80CFA9,
            0xBEECF6CF, 0x3F5CDC00, 0x3FCE57FE, 0x3E73C0B0, 0x3E9282D4, 0x3EFAA51F, 0xBE9A8CC8,
            0x3DB20256, 0x3CC078BB, 0xBEBC4361, 0x3ED74F9D, 0x3F160BE4, 0xBEC1D343, 0xBF00CF33,
            0xBE86EC62, 0xBF519760, 0xBF436FAB, 0x3F042015, 0x3F0C85C7, 0xBEDAFD9A, 0x3DBFC9C7,
            0x3F31F449, 0xBE990CD7, 0x3F804F1F, 0x3E84A367, 0x3E831600, 0x3F17906E, 0x3F162BF7,
            0xBF238875, 0x3EA588BA, 0x3F017F5B, 0x3F0A59DE, 0xBEF64678, 0x3E95A587, 0xBE5C3361,
            0x3F38C6F8, 0x3E8CE993, 0xBF2BF9AD, 0x3E4DE774, 0xBED30408, 0x3F395DF8, 0x3F9343FF,
            0x3EA69043, 0x3EDDE832, 0xBDD6E4EB, 0xBD8E8972, 0xBF989C81, 0x3BC445B0, 0x3D2F048E,
            0xBF866736, 0x3EAA52CF, 0x3E28AE54, 0x3F842670, 0xBFB7E023, 0xBE86A822, 0x3F3BB242,
            0x3E660469, 0xBF541F4C, 0xBECFE0CC, 0x3E7A6CAA, 0x3EB65C29, 0x3EF0BA43, 0x3ECEBF0A,
            0x3E9314E7, 0x3F00E066, 0x3F057F56, 0x3F4ECBC3, 0x3F52064D, 0x3E6160F6, 0x3E5D35A4,
            0x3ECCE2B1, 0xBF2FED94, 0x3E86D3D4, 0xBE868182, 0xBE8F0F56, 0x3C995ED7, 0xBEFBC1DB,
            0x3EE91EB2, 0x3E9F25A0, 0x3E838AC6, 0x3DFFC19D, 0x3F3FBBC6, 0x3F202422, 0x3EE1C8EC,
            0xBEB63E32, 0x3F6A18A4, 0x3F3AD92B, 0x3F2290C5, 0xBE9EC9F3, 0x3F2604E8, 0xBF54677F,
            0x3D82D046, 0x3E288108, 0xBF7B8472, 0x3F18B26D, 0xBF51012D, 0xBE54A951, 0x3F6FB900,
            0x3EC38132, 0xBE034520, 0xBEA2D327, 0xBF303D6E, 0xBF4C71D9, 0x3F053045, 0x3D7A20B1,
            0xBEADB294, 0x3EA7620D, 0xBEB4B33F, 0xBF6B0D71, 0xBF221041, 0x3F3D15E9, 0x3F6546BA,
            0x3F284DBC, 0xBEFFD276,
        ];
        let x: Vec<f32> = X_BITS.iter().map(|&u| f32::from_bits(u)).collect();

        struct GoldenCase<'a> {
            name: &'a str,
            spec: QuantSpec,
            w: &'a [u8],
            s: &'a [u8],
            b: Option<&'a [u8]>,
            deq_bits: &'a [u32],
            qmm_bits: &'a [u32],
        }

        let cases = [
            GoldenCase {
                name: "affine4_g64_bf16",
                spec: QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 4,
                    group_size: 64,
                    scale_dtype: ScaleDtype::Bf16,
                },
                w: &[
                    0x77, 0x38, 0x2A, 0xA7, 0x5E, 0x8E, 0xD7, 0x3F, 0xB7, 0x5C, 0x95, 0x85, 0x9D,
                    0x09, 0x98, 0x6E, 0x6D, 0x9B, 0xDA, 0xB9, 0x6D, 0xB6, 0xAB, 0x6D, 0x39, 0x59,
                    0x62, 0xE9, 0xBC, 0x8B, 0xAB, 0x16, 0xB9, 0x92, 0xA8, 0xB5, 0x31, 0x84, 0x5B,
                    0xA9, 0x7C, 0x5E, 0x87, 0x07, 0xBB, 0x76, 0x4B, 0x8B, 0x93, 0x46, 0x85, 0x96,
                    0xDB, 0x6C, 0x1B, 0x79, 0x5B, 0x9B, 0x86, 0x74, 0xEC, 0x8B, 0xA7, 0xF8,
                ],
                s: &[0x24, 0x3F, 0x12, 0x3F],
                b: Some(&[0xB9, 0xC0, 0x92, 0xC0]),
                deq_bits: &[
                    0xBFA60000, 0xBFA60000, 0xBF280000, 0xC0770000, 0x3F200000, 0xC0900000,
                    0xBFA60000, 0x3F200000, 0x404C0000, 0xC0250000, 0x404C0000, 0xBF280000,
                    0xBFA60000, 0x40230000, 0x40750000, 0xC0770000, 0xBFA60000, 0x3FA20000,
                    0x3FF40000, 0xC0250000, 0xC0250000, 0xBC800000, 0xC0250000, 0xBF280000,
                    0x40230000, 0xBC800000, 0xBC800000, 0xC0B90000, 0xBF280000, 0xBC800000,
                    0x404C0000, 0xBFF80000, 0x40230000, 0xBFF80000, 0x3FA20000, 0xBC800000,
                    0x3F200000, 0x40230000, 0xBC800000, 0x3FA20000, 0x40230000, 0xBFF80000,
                    0xBFF80000, 0x3FA20000, 0x3FA20000, 0x3F200000, 0x40230000, 0xBFF80000,
                    0xBC800000, 0xC0770000, 0xBC800000, 0xC0250000, 0xC0900000, 0xBFF80000,
                    0xBC800000, 0x404C0000, 0x3FF40000, 0x3FA20000, 0x3FA20000, 0xBF280000,
                    0x3FA20000, 0x3F200000, 0xBFF80000, 0xC0A48000, 0x3F120000, 0x3FDB0000,
                    0xC05B0000, 0x3F120000, 0x00000000, 0x3F920000, 0xBFDB0000, 0x3FDB0000,
                    0xC07F8000, 0xC0368000, 0xC0120000, 0x00000000, 0x3FDB0000, 0xBFDB0000,
                    0x3F120000, 0x3F920000, 0x40120000, 0xBF120000, 0x405B0000, 0xBFDB0000,
                    0xBF120000, 0x00000000, 0xBF120000, 0xC0920000, 0x3FDB0000, 0x3FDB0000,
                    0xBF920000, 0xBF120000, 0x3FDB0000, 0xC0120000, 0x3FDB0000, 0x00000000,
                    0xC0368000, 0x3F120000, 0xBF920000, 0xC0120000, 0xBFDB0000, 0x00000000,
                    0xBF920000, 0x3F120000, 0x3FDB0000, 0x40368000, 0x40120000, 0xBF920000,
                    0x3FDB0000, 0xC07F8000, 0x3F120000, 0xBF120000, 0x3FDB0000, 0xBFDB0000,
                    0x3FDB0000, 0x3F120000, 0xBF920000, 0x00000000, 0xC0120000, 0xBF120000,
                    0x40120000, 0x405B0000, 0x3FDB0000, 0x00000000, 0xBF120000, 0x3F920000,
                    0x00000000, 0x407F8000,
                ],
                qmm_bits: &[0x4183EC4A, 0xC10B4DBB, 0xC08104CA, 0xC05C1193],
            },
            GoldenCase {
                name: "affine6_g32_f16",
                spec: QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 6,
                    group_size: 32,
                    scale_dtype: ScaleDtype::F16,
                },
                w: &[
                    0x1D, 0x28, 0x3A, 0xEA, 0xF2, 0xB1, 0x3D, 0xB5, 0x8F, 0x1F, 0xFE, 0x3F, 0xDD,
                    0x5B, 0x5B, 0xD4, 0x49, 0x89, 0x79, 0x9A, 0x02, 0xE2, 0xC9, 0x67, 0xFC, 0xE5,
                    0x9E, 0x6D, 0x7E, 0xBA, 0x7B, 0x76, 0xC1, 0xF1, 0xAA, 0x5B, 0x29, 0x53, 0x4A,
                    0x85, 0x65, 0xFA, 0xB5, 0x2C, 0x8F, 0x30, 0x7B, 0x01, 0xA9, 0xAC, 0xA0, 0x26,
                    0x8C, 0xC9, 0xC4, 0x33, 0x99, 0xB2, 0x85, 0xC2, 0x37, 0xF8, 0x5B, 0x20, 0x19,
                    0x02, 0xB4, 0xBC, 0x7D, 0xB2, 0x14, 0x93, 0xB7, 0xA6, 0xCE, 0xAE, 0x98, 0x76,
                    0x90, 0xC2, 0xB0, 0xD0, 0xAF, 0x95, 0xD0, 0x0B, 0x75, 0xE8, 0x57, 0x8F, 0x4D,
                    0x01, 0x79, 0x25, 0x26, 0x02,
                ],
                s: &[0xBE, 0x30, 0x3C, 0x30, 0xE6, 0x2F, 0x9A, 0xAF],
                b: Some(&[0xC8, 0xC5, 0x29, 0xC5, 0x91, 0xC4, 0x9A, 0x43]),
                deq_bits: &[
                    0xBFBDE800, 0xBF850000, 0xBF3E2000, 0xC06D3800, 0x3EE2C000, 0xC084D600,
                    0xBF97F800, 0x3F3D4000, 0x40508C00, 0xC0345000, 0x403D9400, 0xBF183000,
                    0xBF97F800, 0x40212000, 0x40638400, 0xC063BC00, 0xBFBDE800, 0x3F978800,
                    0x4004AC00, 0xC0215800, 0xC0345000, 0xBAE00000, 0xC0345000, 0xBF3E2000,
                    0x402A9C00, 0x3E96E000, 0x3E96E000, 0xC0B90000, 0xBF3E2000, 0xBAE00000,
                    0x40471000, 0xC004E400, 0x4031E000, 0xC0077800, 0x3F6D4000, 0x3A000000,
                    0x3F4B6000, 0x40187800, 0x3A000000, 0x3F6D4000, 0x40296800, 0xBFED1000,
                    0xC0077800, 0x3F988000, 0x3FA97000, 0x3F07A000, 0x4020F000, 0xC00FF000,
                    0x3E87C000, 0xC064A000, 0xBE874000, 0xC031D000, 0xC08FF400, 0xC00FF000,
                    0xBE070000, 0x4042D000, 0x3FED3000, 0x3FBA6000, 0x3FBA6000, 0xBF076000,
                    0x3F988000, 0x3F298000, 0xC0077800, 0xC0A52000, 0x3EFCB000, 0x3FCD5800,
                    0xC0554400, 0x3EBD8000, 0x3DFC8000, 0x3FADC000, 0xBFCD6000, 0x3FCD5800,
                    0xC0825400, 0xC02DC600, 0xC00E2E00, 0x3DFC8000, 0x3FCD5800, 0xBFECF800,
                    0x3EBD8000, 0x3FADC000, 0x400E2A00, 0xBF1E0000, 0x404D5A00, 0xBFECF800,
                    0xBF1E0000, 0xBDFD0000, 0xBEFCD000, 0xC0922000, 0x3FECF000, 0x3FCD5800,
                    0xBF9DFC00, 0xBF3D9800, 0x3FCD5800, 0xC0161400, 0x3FBD8C00, 0xBDFD0000,
                    0xC02ED600, 0x3F367000, 0xBF980800, 0xC0106E00, 0xBFD4D800, 0xBE734000,
                    0xBF88D400, 0x3EB67000, 0x3FF34000, 0x40273C00, 0x40180800, 0xBFB67000,
                    0x3FF34000, 0xC06BA600, 0x3F367000, 0xBF180800, 0x3FF34000, 0xBFE40C00,
                    0x3FF34000, 0x3EB67000, 0xBF734000, 0x3DF34000, 0xC01FA200, 0xBEB67000,
                    0x40106E00, 0x404D3E00, 0x3FF34000, 0x3E734000, 0xBF180800, 0x3F734000,
                    0xBE734000, 0x40734000,
                ],
                qmm_bits: &[0x4182EE87, 0xC104AEDF, 0xC0AB6611, 0xC07292CE],
            },
            GoldenCase {
                name: "affine8_g32_f32",
                spec: QuantSpec {
                    mode: QuantMode::Affine,
                    bits: 8,
                    group_size: 32,
                    scale_dtype: ScaleDtype::F32,
                },
                w: &[
                    0x76, 0x82, 0x8C, 0x39, 0xAA, 0x2B, 0x7E, 0xB1, 0xF7, 0x4F, 0xF0, 0x8E, 0x7E,
                    0xE2, 0xFF, 0x3D, 0x76, 0xBF, 0xD6, 0x58, 0x52, 0x9E, 0x53, 0x88, 0xE7, 0xA5,
                    0xA6, 0x00, 0x8A, 0x9E, 0xF3, 0x67, 0xF7, 0x60, 0xBF, 0x9F, 0xB8, 0xE9, 0x9F,
                    0xBE, 0xF2, 0x65, 0x5D, 0xC5, 0xCA, 0xB1, 0xEE, 0x5C, 0xA9, 0x2F, 0x97, 0x4B,
                    0x13, 0x5B, 0x9E, 0xFF, 0xD9, 0xCC, 0xCD, 0x90, 0xC5, 0xB4, 0x5F, 0x00, 0xA6,
                    0xC9, 0x28, 0xA3, 0x9B, 0xC1, 0x5F, 0xCA, 0x0F, 0x3C, 0x4B, 0x97, 0xCA, 0x59,
                    0xA0, 0xC1, 0xDF, 0x82, 0xFF, 0x5A, 0x82, 0x8F, 0x86, 0x00, 0xD3, 0xC8, 0x6E,
                    0x7C, 0xC9, 0x4A, 0xC7, 0x93, 0xDA, 0x69, 0xA6, 0xCA, 0xB7, 0x89, 0xA6, 0x74,
                    0x40, 0x27, 0x2E, 0xB0, 0x42, 0xFF, 0x6A, 0x95, 0x3F, 0xBD, 0x40, 0x76, 0x9E,
                    0x7D, 0xD2, 0x8A, 0x35, 0x16, 0x41, 0x78, 0x94, 0x5F, 0x89, 0x00,
                ],
                s: &[
                    0x0B, 0xEA, 0x15, 0x3D, 0x99, 0x0E, 0x04, 0x3D, 0x71, 0xF5, 0xFA, 0x3C, 0xD1,
                    0x39, 0xF3, 0xBC,
                ],
                b: Some(&[
                    0xE5, 0x0C, 0xB9, 0xC0, 0x3F, 0x12, 0xA5, 0xC0, 0xDB, 0x10, 0x92, 0xC0, 0xD1,
                    0x39, 0x73, 0x40,
                ]),
                deq_bits: &[
                    0xBFBB648C, 0xBF832CC8, 0xBF28A748, 0xC06C9558, 0x3EE0DF20, 0xC086B045,
                    0xBF95EA08, 0x3F3205F0, 0x4050797A, 0xC0390CE4, 0x404013DE, 0xBF15EA08,
                    0xBF95EA08, 0x401F48AE, 0x406336BA, 0xC06336B8, 0xBFBB648C, 0x3F9A995C,
                    0x40032CCA, 0xC023F7FB, 0xC03205EC, 0x35000000, 0xC02FAE44, 0xBF4E21C8,
                    0x402AFEF6, 0x3E832CD0, 0x3E95EA10, 0xC0B90CE5, 0xBF3B6488, 0x35000000,
                    0x40471AD6, 0xC000D520, 0x403383D8, 0xC0040E98, 0x3F7FDC48, 0xBD040E80,
                    0x3F4615E8, 0x4016A0A8, 0xBD040E80, 0x3F779B60, 0x402932B4, 0xBFF37AEA,
                    0xC00A3F48, 0x3F98B0E0, 0x3FAD5328, 0x3F0C4F88, 0x4020F1CA, 0xC00C4F82,
                    0x3E949070, 0xC06929C6, 0xBE949070, 0xC02F6363, 0xC0917814, 0xC00E5FBC,
                    0xBD840E80, 0x404405AA, 0x3FEB3A00, 0x3FB59414, 0x3FB9B488, 0xBF040E98,
                    0x3F98B0E0, 0x3F251240, 0xC0061ED3, 0xC0A5123F, 0x3F055260, 0x3FCBE76C,
                    0xC055B502, 0x3EDB96C0, 0x3E3C3800, 0x3FAC88BC, 0xBFD3BF18, 0x3FCFD340,
                    0xC0835C79, 0xC02E7EA9, 0xC01115E6, 0x3D7AF580, 0x3FCFD340, 0xBFEB461A,
                    0x3EAC88C0, 0x3FAC88BC, 0x401115E4, 0xBF1501BC, 0x404FD342, 0xBFE75A46,
                    0xBF1501BC, 0xBE3C3820, 0xBEEB4620, 0xC09210DB, 0x3FF31DC4, 0x3FC7FB94,
                    0xBF98ED92, 0xBF440FC4, 0x3FCBE76C, 0xC0130BD1, 0x3FC40FC0, 0xBD7AF580,
                    0xC02B04A7, 0x3F2ED190, 0xBF906A56, 0xC00C9D6D, 0xBFD105AE, 0xBE88D088,
                    0xBF906A56, 0x3EB66B60, 0x3FF339D1, 0x40291E34, 0x401BD10A, 0xBFB66B5E,
                    0x3FEBA002, 0xC071535D, 0x3F2737C0, 0xBF1F9DF4, 0x3FF706B8, 0xBFE7D31A,
                    0x3FF339D1, 0x3E980420, 0xBF640634, 0x3DB66B60, 0xC01BD109, 0xBE980428,
                    0x400E83E0, 0x40496BE1, 0x3FEF6CEA, 0x3E7339D0, 0xBF180424, 0x3F7AD3A0,
                    0xBE88D088, 0x407339D1,
                ],
                qmm_bits: &[0x41839D2E, 0xC103DC2C, 0xC0A24049, 0xC06AF1F0],
            },
            GoldenCase {
                name: "mxfp8_g32_u8",
                spec: QuantSpec {
                    mode: QuantMode::Mxfp8,
                    bits: 8,
                    group_size: 32,
                    scale_dtype: ScaleDtype::U8,
                },
                w: &[
                    0xEC, 0xE8, 0xE3, 0xF7, 0x5E, 0xF8, 0xE9, 0x63, 0x75, 0xF4, 0x74, 0xE1, 0xE9,
                    0x72, 0x76, 0xF6, 0xEC, 0x6A, 0x70, 0xF2, 0xF3, 0xA5, 0xF3, 0xE5, 0x73, 0x58,
                    0x5A, 0xFC, 0xE4, 0x38, 0x74, 0xF0, 0x73, 0xF0, 0x68, 0xB9, 0x64, 0x71, 0xB9,
                    0x68, 0x73, 0xEF, 0xF1, 0x6A, 0x6B, 0x61, 0x72, 0xF1, 0x59, 0xF7, 0xD9, 0xF3,
                    0xF9, 0xF1, 0xC9, 0x74, 0x6F, 0x6B, 0x6C, 0xE0, 0x6A, 0x62, 0xF0, 0xFA, 0x60,
                    0x6D, 0xF5, 0x5D, 0x53, 0x6B, 0xED, 0x6D, 0xF8, 0xF3, 0xF1, 0x48, 0x6D, 0xEF,
                    0x5B, 0x6B, 0x71, 0xE2, 0x75, 0xEE, 0xE1, 0xD3, 0xDF, 0xF9, 0x6F, 0x6D, 0xEA,
                    0xE4, 0x6D, 0xF1, 0x6C, 0xC8, 0xF3, 0x63, 0xE9, 0xF1, 0xED, 0xD8, 0xE9, 0x5B,
                    0x6F, 0x73, 0x72, 0xEB, 0x6F, 0xF7, 0x63, 0xE2, 0x70, 0xEF, 0x6F, 0x5A, 0xE6,
                    0x4C, 0xF2, 0xDA, 0x71, 0x75, 0x6F, 0x57, 0xE1, 0x68, 0xD8, 0x77,
                ],
                s: &[0x79, 0x79, 0x79, 0x79],
                b: None,
                deq_bits: &[
                    0xBFC00000, 0xBF800000, 0xBF300000, 0xC0700000, 0x3EE00000, 0xC0800000,
                    0xBF900000, 0x3F300000, 0x40500000, 0xC0400000, 0x40400000, 0xBF100000,
                    0xBF900000, 0x40200000, 0x40600000, 0xC0600000, 0xBFC00000, 0x3FA00000,
                    0x40000000, 0xC0200000, 0xC0300000, 0xBB500000, 0xC0300000, 0xBF500000,
                    0x40300000, 0x3E800000, 0x3EA00000, 0xC0C00000, 0xBF400000, 0x3C800000,
                    0x40400000, 0xC0000000, 0x40300000, 0xC0000000, 0x3F800000, 0xBC900000,
                    0x3F400000, 0x40100000, 0xBC900000, 0x3F800000, 0x40300000, 0xBFF00000,
                    0xC0100000, 0x3FA00000, 0x3FB00000, 0x3F100000, 0x40200000, 0xC0100000,
                    0x3E900000, 0xC0700000, 0xBE900000, 0xC0300000, 0xC0900000, 0xC0100000,
                    0xBD900000, 0x40400000, 0x3FF00000, 0x3FB00000, 0x3FC00000, 0xBF000000,
                    0x3FA00000, 0x3F200000, 0xC0000000, 0xC0A00000, 0x3F000000, 0x3FD00000,
                    0xC0500000, 0x3ED00000, 0x3E300000, 0x3FB00000, 0xBFD00000, 0x3FD00000,
                    0xC0800000, 0xC0300000, 0xC0100000, 0x3D800000, 0x3FD00000, 0xBFF00000,
                    0x3EB00000, 0x3FB00000, 0x40100000, 0xBF200000, 0x40500000, 0xBFE00000,
                    0xBF100000, 0xBE300000, 0xBEF00000, 0xC0900000, 0x3FF00000, 0x3FD00000,
                    0xBFA00000, 0xBF400000, 0x3FD00000, 0xC0100000, 0x3FC00000, 0xBD800000,
                    0xC0300000, 0x3F300000, 0xBF900000, 0xC0100000, 0xBFD00000, 0xBE800000,
                    0xBF900000, 0x3EB00000, 0x3FF00000, 0x40300000, 0x40200000, 0xBFB00000,
                    0x3FF00000, 0xC0700000, 0x3F300000, 0xBF200000, 0x40000000, 0xBFF00000,
                    0x3FF00000, 0x3EA00000, 0xBF600000, 0x3DC00000, 0xC0200000, 0xBEA00000,
                    0x40100000, 0x40500000, 0x3FF00000, 0x3E700000, 0xBF100000, 0x3F800000,
                    0xBE800000, 0x40700000,
                ],
                qmm_bits: &[0x41811BA5, 0xC1051304, 0xC0A87C5C, 0xC0656044],
            },
            GoldenCase {
                name: "nvfp4_g16_u8",
                spec: QuantSpec {
                    mode: QuantMode::Nvfp4,
                    bits: 4,
                    group_size: 16,
                    scale_dtype: ScaleDtype::U8,
                },
                w: &[
                    0xBC, 0xFA, 0xF1, 0x2B, 0xE6, 0xA6, 0x6B, 0xF7, 0x3B, 0xD4, 0x0D, 0xAD, 0x15,
                    0xF1, 0x0A, 0xC5, 0xE7, 0x04, 0x73, 0x40, 0xE7, 0x5E, 0x25, 0xE7, 0xE1, 0xD9,
                    0xDF, 0x60, 0x34, 0x93, 0x13, 0xFC, 0x42, 0x1E, 0x41, 0x4C, 0xEF, 0x0D, 0xD4,
                    0x41, 0xA5, 0xC6, 0x0A, 0xF9, 0x45, 0xAB, 0xD4, 0x04, 0x2E, 0xEC, 0x9D, 0x1C,
                    0x65, 0xC6, 0xF5, 0xA2, 0xD5, 0x15, 0x0B, 0x9E, 0x76, 0x15, 0x3A, 0x79,
                ],
                s: &[0x33, 0x37, 0x2F, 0x36, 0x33, 0x34, 0x32, 0x32],
                b: None,
                deq_bits: &[
                    0xBFB00000, 0xBF840000, 0xBF300000, 0xC0840000, 0x3EB00000, 0xC0840000,
                    0xBF840000, 0x3F300000, 0x40300000, 0xC0300000, 0x40300000, 0xBF300000,
                    0xBF840000, 0x40300000, 0x40840000, 0xC0840000, 0xBFB40000, 0x3FB40000,
                    0x3FF00000, 0xC0340000, 0xC0340000, 0x00000000, 0xC0340000, 0xBF700000,
                    0x40340000, 0x3EF00000, 0x3EF00000, 0xC0B40000, 0xBF700000, 0x00000000,
                    0x40340000, 0xBFF00000, 0x40340000, 0xBFF00000, 0x3F700000, 0x00000000,
                    0x3F340000, 0x40340000, 0x00000000, 0x3F700000, 0x40340000, 0xBFF00000,
                    0xBFF00000, 0x3FB40000, 0x3FB40000, 0x3EF00000, 0x40340000, 0xBFF00000,
                    0x3EE00000, 0xC0600000, 0xBEE00000, 0xC0280000, 0xC0A80000, 0xC0280000,
                    0x00000000, 0x40600000, 0x3FE00000, 0x3FA80000, 0x3FA80000, 0xBEE00000,
                    0x3FA80000, 0x3EE00000, 0xBFE00000, 0xC0A80000, 0x3F300000, 0x3FB00000,
                    0xC0300000, 0x3EB00000, 0x3EB00000, 0x3FB00000, 0xBFB00000, 0x3FB00000,
                    0xC0840000, 0xC0300000, 0xC0040000, 0x00000000, 0x3FB00000, 0xC0040000,
                    0x3EB00000, 0x3FB00000, 0x40100000, 0xBF400000, 0x40400000, 0xBFC00000,
                    0xBF400000, 0x00000000, 0xBEC00000, 0xC0900000, 0x40100000, 0x3FC00000,
                    0xBF900000, 0xBF400000, 0x3FC00000, 0xC0100000, 0x3FC00000, 0x00000000,
                    0xC0200000, 0x3F200000, 0xBFA00000, 0xC0200000, 0xBFF00000, 0xBEA00000,
                    0xBFA00000, 0x3EA00000, 0x3FF00000, 0x40200000, 0x40200000, 0xBFA00000,
                    0x3FF00000, 0xC0700000, 0x3F200000, 0xBF200000, 0x3FF00000, 0xBFF00000,
                    0x3FF00000, 0x3EA00000, 0xBF700000, 0x00000000, 0xC0200000, 0xBEA00000,
                    0x40200000, 0x40700000, 0x3FF00000, 0x3EA00000, 0xBF200000, 0x3F700000,
                    0xBEA00000, 0x40700000,
                ],
                qmm_bits: &[0x41880EC8, 0xC0E7FB6B, 0xC04B48FE, 0xC07D3C1A],
            },
        ];

        for c in &cases {
            let gathered =
                embed_gather_quantized_f32(&[0, 1], 2, 64, c.spec, c.w, c.s, c.b).unwrap();
            assert_eq!(gathered.len(), c.deq_bits.len());
            for (idx, (&got, &exp_bits)) in gathered.iter().zip(c.deq_bits.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    exp_bits,
                    "MLX 0.32.4 bit mismatch in {} elem {idx}: got 0x{:08X} ({got}), expected 0x{:08X} ({})",
                    c.name,
                    got.to_bits(),
                    exp_bits,
                    f32::from_bits(exp_bits),
                );
            }

            let y = linear_quantized_f64(&x, 2, 64, 2, c.spec, c.w, c.s, c.b).unwrap();
            assert_eq!(y.len(), c.qmm_bits.len());
            for (idx, (&got, &exp_bits)) in y.iter().zip(c.qmm_bits.iter()).enumerate() {
                let exp = f32::from_bits(exp_bits);
                let diff = (got - exp).abs();
                assert!(
                    diff < 1e-5,
                    "MLX 0.32.4 qmm mismatch in {} idx {idx}: got {got}, expected {exp}, diff {diff}",
                    c.name
                );
            }
        }
    }
}
