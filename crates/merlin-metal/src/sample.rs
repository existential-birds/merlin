//! GPU-side Philox-4x32-10 PRNG and stochastic/greedy token sampling Metal kernels.

use std::collections::HashSet;
use std::time::Instant;

use merlin_ops::cpu_ref::{self, SamplingParams};

use crate::{ComputeEncoder, ComputePipeline, GpuTiming, MetalBuffer, MetalContext, MetalError};

/// Number of threads per threadgroup used by the GPU sampler reduction kernels.
pub const SAMPLE_BLOCK_THREADS: usize = 256;
/// Number of vocabulary elements processed per threadgroup block in stages 1 and 3.
pub const SAMPLE_BLOCK_ELEMS: usize = 1024;

/// 64-bit `(seed, step)` input pair packed as four `u32` words for `philox_uniform_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhiloxPair {
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub step_lo: u32,
    pub step_hi: u32,
}

impl PhiloxPair {
    #[inline]
    pub const fn new(seed: u64, step: u64) -> Self {
        Self {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            step_lo: step as u32,
            step_hi: (step >> 32) as u32,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RepPenaltyParams {
    vocab_size: u32,
    num_recent: u32,
    penalty: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Stage2MaxParams {
    num_blocks: u32,
    temperature: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Stage3SumParams {
    vocab_size: u32,
    temperature: f32,
    min_p: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Stage4DrawParams {
    vocab_size: u32,
    num_blocks: u32,
    temperature: f32,
    min_p: f32,
    seed_lo: u32,
    seed_hi: u32,
    step_lo: u32,
    step_hi: u32,
}

/// Pre-allocated scratch buffers for zero-allocation GPU decode sampling.
///
/// For `max_vocab_size = 248320`, `max_blocks = 243` and total scratch memory is `< 4 KiB`.
pub struct SamplerScratch {
    max_vocab_size: usize,
    max_blocks: usize,
    block_max: MetalBuffer,
    block_argmax: MetalBuffer,
    block_sum: MetalBuffer,
    global_max: MetalBuffer,
    global_argmax: MetalBuffer,
    out_token: MetalBuffer,
}

impl SamplerScratch {
    /// Allocate static scratch buffers sized for any vocabulary up to `max_vocab_size`.
    pub fn new(ctx: &MetalContext, max_vocab_size: usize) -> Result<Self, MetalError> {
        if max_vocab_size == 0 {
            return Err(MetalError::Shape(
                "SamplerScratch requires max_vocab_size > 0".into(),
            ));
        }
        let max_blocks = max_vocab_size.div_ceil(SAMPLE_BLOCK_ELEMS);
        let block_bytes = max_blocks * std::mem::size_of::<u32>();

        let block_max = ctx.alloc_private(block_bytes)?;
        let block_argmax = ctx.alloc_private(block_bytes)?;
        let block_sum = ctx.alloc_private(block_bytes)?;
        let global_max = ctx.alloc_private(std::mem::size_of::<f32>())?;
        let global_argmax = ctx.alloc_private(std::mem::size_of::<u32>())?;
        let out_token = ctx.alloc_shared(std::mem::size_of::<u32>())?;

        Ok(Self {
            max_vocab_size,
            max_blocks,
            block_max,
            block_argmax,
            block_sum,
            global_max,
            global_argmax,
            out_token,
        })
    }

    #[inline]
    pub fn max_vocab_size(&self) -> usize {
        self.max_vocab_size
    }

    #[inline]
    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Host-visible `StorageModeShared` 4-byte output buffer for the sampled token ID.
    #[inline]
    pub fn out_token_buffer(&self) -> &MetalBuffer {
        &self.out_token
    }

    /// Read the sampled token ID after the command buffer completes.
    #[inline]
    pub fn read_token(&self) -> u32 {
        self.out_token.as_slice::<u32>()[0]
    }
}

/// Compiled Metal compute pipelines for Philox PRNG, repetition penalty, and GPU token sampling.
pub struct SamplePipelines {
    philox_uniform_batch_pso: ComputePipeline,
    repetition_penalty_pso: ComputePipeline,
    stage1_max_pso: ComputePipeline,
    stage2_global_max_pso: ComputePipeline,
    stage3_min_p_sums_pso: ComputePipeline,
    stage4_min_p_draw_pso: ComputePipeline,
}

impl SamplePipelines {
    /// Compile all sampling compute pipelines from `ctx`'s embedded `.metallib`.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            philox_uniform_batch_pso: ctx.build_pipeline("philox_uniform_batch")?,
            repetition_penalty_pso: ctx.build_pipeline("apply_repetition_penalty_f32")?,
            stage1_max_pso: ctx.build_pipeline("sample_stage1_max")?,
            stage2_global_max_pso: ctx.build_pipeline("sample_stage2_global_max")?,
            stage3_min_p_sums_pso: ctx.build_pipeline("sample_stage3_min_p_block_sums")?,
            stage4_min_p_draw_pso: ctx.build_pipeline("sample_stage4_min_p_draw")?,
        })
    }

    /// Encode `philox_uniform_batch` into an active compute encoder (zero allocation).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_philox_uniform_batch(
        &self,
        enc: &ComputeEncoder,
        pairs: &MetalBuffer,
        pairs_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let count_u32 = u32::try_from(count).expect("philox batch count exceeds u32::MAX");
        enc.set_pipeline(&self.philox_uniform_batch_pso);
        enc.set_buffer(0, pairs, pairs_offset);
        enc.set_buffer(1, out, out_offset);
        enc.set_bytes(2, &count_u32);
        enc.dispatch_threadgroups(
            (count.div_ceil(SAMPLE_BLOCK_THREADS), 1, 1),
            (SAMPLE_BLOCK_THREADS, 1, 1),
        );
    }

    /// Encode in-place `apply_repetition_penalty_f32` into an active compute encoder.
    ///
    /// Caller MUST guarantee that `unique_recent_tokens[..num_recent]` contains distinct
    /// token IDs so concurrent GPU threads never race on the same logit element.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_repetition_penalty_f32(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_offset: usize,
        unique_recent_tokens: &MetalBuffer,
        unique_recent_offset: usize,
        vocab_size: usize,
        num_recent: usize,
        penalty: f32,
    ) {
        if vocab_size == 0 || num_recent == 0 || (penalty - 1.0).abs() <= 1e-7 {
            return;
        }
        let params = RepPenaltyParams {
            vocab_size: u32::try_from(vocab_size).expect("vocab_size exceeds u32::MAX"),
            num_recent: u32::try_from(num_recent).expect("num_recent exceeds u32::MAX"),
            penalty,
        };
        enc.set_pipeline(&self.repetition_penalty_pso);
        enc.set_buffer(0, logits, logits_offset);
        enc.set_buffer(1, unique_recent_tokens, unique_recent_offset);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups(
            (num_recent.div_ceil(SAMPLE_BLOCK_THREADS), 1, 1),
            (SAMPLE_BLOCK_THREADS, 1, 1),
        );
    }

    /// Encode stage 1 (`sample_stage1_max`): per-block `(max, argmax)` over `logits`.
    pub fn encode_stage1_max(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab_size: usize,
        scratch: &SamplerScratch,
    ) {
        assert!(vocab_size > 0 && vocab_size <= scratch.max_vocab_size);
        let num_blocks = vocab_size.div_ceil(SAMPLE_BLOCK_ELEMS);
        let vocab_u32 = u32::try_from(vocab_size).expect("vocab_size exceeds u32::MAX");
        enc.set_pipeline(&self.stage1_max_pso);
        enc.set_buffer(0, logits, logits_offset);
        enc.set_buffer(1, &scratch.block_max, 0);
        enc.set_buffer(2, &scratch.block_argmax, 0);
        enc.set_bytes(3, &vocab_u32);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (SAMPLE_BLOCK_THREADS, 1, 1));
    }

    /// Encode stage 2 (`sample_stage2_global_max`): reduces block maxima into global `(max, argmax)`.
    /// When `temperature <= 0.0`, writes `global_argmax` directly to `out_token`.
    pub fn encode_stage2_global_max(
        &self,
        enc: &ComputeEncoder,
        vocab_size: usize,
        temperature: f32,
        scratch: &SamplerScratch,
        out_token: &MetalBuffer,
        out_token_offset: usize,
    ) {
        assert!(vocab_size > 0 && vocab_size <= scratch.max_vocab_size);
        let num_blocks = vocab_size.div_ceil(SAMPLE_BLOCK_ELEMS);
        let params = Stage2MaxParams {
            num_blocks: u32::try_from(num_blocks).expect("num_blocks exceeds u32::MAX"),
            temperature,
        };
        enc.set_pipeline(&self.stage2_global_max_pso);
        enc.set_buffer(0, &scratch.block_max, 0);
        enc.set_buffer(1, &scratch.block_argmax, 0);
        enc.set_buffer(2, &scratch.global_max, 0);
        enc.set_buffer(3, &scratch.global_argmax, 0);
        enc.set_buffer(4, out_token, out_token_offset);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups((1, 1, 1), (SAMPLE_BLOCK_THREADS, 1, 1));
    }

    /// Encode stage 3 (`sample_stage3_min_p_block_sums`): per-block sum of `min_p`-filtered weights.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stage3_min_p_block_sums(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab_size: usize,
        temperature: f32,
        min_p: f32,
        scratch: &SamplerScratch,
    ) {
        assert!(vocab_size > 0 && vocab_size <= scratch.max_vocab_size);
        let num_blocks = vocab_size.div_ceil(SAMPLE_BLOCK_ELEMS);
        let params = Stage3SumParams {
            vocab_size: u32::try_from(vocab_size).expect("vocab_size exceeds u32::MAX"),
            temperature,
            min_p,
        };
        enc.set_pipeline(&self.stage3_min_p_sums_pso);
        enc.set_buffer(0, logits, logits_offset);
        enc.set_buffer(1, &scratch.global_max, 0);
        enc.set_buffer(2, &scratch.block_sum, 0);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((num_blocks, 1, 1), (SAMPLE_BLOCK_THREADS, 1, 1));
    }

    /// Encode stage 4 (`sample_stage4_min_p_draw`): Philox uniform draw + block/token prefix scan.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stage4_min_p_draw(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab_size: usize,
        params: &SamplingParams,
        scratch: &SamplerScratch,
        out_token: &MetalBuffer,
        out_token_offset: usize,
    ) {
        assert!(vocab_size > 0 && vocab_size <= scratch.max_vocab_size);
        let num_blocks = vocab_size.div_ceil(SAMPLE_BLOCK_ELEMS);
        let draw_params = Stage4DrawParams {
            vocab_size: u32::try_from(vocab_size).expect("vocab_size exceeds u32::MAX"),
            num_blocks: u32::try_from(num_blocks).expect("num_blocks exceeds u32::MAX"),
            temperature: params.temperature,
            min_p: params.min_p,
            seed_lo: params.seed as u32,
            seed_hi: (params.seed >> 32) as u32,
            step_lo: params.step as u32,
            step_hi: (params.step >> 32) as u32,
        };
        enc.set_pipeline(&self.stage4_min_p_draw_pso);
        enc.set_buffer(0, logits, logits_offset);
        enc.set_buffer(1, &scratch.global_max, 0);
        enc.set_buffer(2, &scratch.global_argmax, 0);
        enc.set_buffer(3, &scratch.block_sum, 0);
        enc.set_buffer(4, out_token, out_token_offset);
        enc.set_bytes(5, &draw_params);
        enc.dispatch_threadgroups((1, 1, 1), (SAMPLE_BLOCK_THREADS, 1, 1));
    }

    /// Encode full zero-allocation GPU token sampling into an active serial `ComputeEncoder`.
    ///
    /// - For greedy decoding (`params.temperature <= 0.0`): encodes stages 1 & 2 and writes
    ///   the exact smallest-index argmax to `out_token` at `out_token_offset`.
    /// - For stochastic `min_p` decoding (`params.temperature > 0.0` with `top_p >= 1.0` or `<= 0.0`):
    ///   encodes stages 1, 2, 3 & 4 and writes the Philox-sampled token to `out_token`.
    /// - Call `encode_repetition_penalty_f32` on the same serial encoder immediately beforehand
    ///   if repetition penalty is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sample(
        &self,
        enc: &ComputeEncoder,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab_size: usize,
        params: &SamplingParams,
        scratch: &SamplerScratch,
        out_token: &MetalBuffer,
        out_token_offset: usize,
    ) -> Result<(), MetalError> {
        if vocab_size == 0 {
            return Err(MetalError::Shape(
                "encode_sample called with vocab_size = 0".into(),
            ));
        }
        if vocab_size > scratch.max_vocab_size {
            return Err(MetalError::Shape(format!(
                "vocab_size {vocab_size} exceeds SamplerScratch capacity {}",
                scratch.max_vocab_size
            )));
        }
        if !params.temperature.is_finite()
            || !params.min_p.is_finite()
            || !params.top_p.is_finite()
            || !params.repetition_penalty.is_finite()
        {
            return Err(MetalError::Shape(format!(
                "encode_sample requires finite sampling parameters (got T={}, min_p={}, top_p={}, rep_pen={})",
                params.temperature, params.min_p, params.top_p, params.repetition_penalty
            )));
        }
        if params.temperature > 0.0 && params.top_p > 0.0 && params.top_p < 1.0 {
            return Err(MetalError::Shape(format!(
                "GPU encode_sample supports greedy or min_p with top_p >= 1.0 (got top_p={}); \
                 use sample_logits for top_p < 1.0 fallback",
                params.top_p
            )));
        }

        self.encode_stage1_max(enc, logits, logits_offset, vocab_size, scratch);
        self.encode_stage2_global_max(
            enc,
            vocab_size,
            params.temperature,
            scratch,
            out_token,
            out_token_offset,
        );

        if params.temperature > 0.0 {
            self.encode_stage3_min_p_block_sums(
                enc,
                logits,
                logits_offset,
                vocab_size,
                params.temperature,
                params.min_p,
                scratch,
            );
            self.encode_stage4_min_p_draw(
                enc,
                logits,
                logits_offset,
                vocab_size,
                params,
                scratch,
                out_token,
                out_token_offset,
            );
        }

        Ok(())
    }

    /// Standalone GPU runner for `philox_uniform_batch` over arbitrary `(seed, step)` pairs.
    pub fn philox_uniform_batch(
        &self,
        ctx: &MetalContext,
        pairs: &[(u64, u64)],
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if pairs.is_empty() {
            return Ok((
                Vec::new(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }
        let packed: Vec<PhiloxPair> = pairs
            .iter()
            .map(|&(seed, step)| PhiloxPair::new(seed, step))
            .collect();
        let pairs_buf = ctx.buffer_from_slice(&packed)?;
        let out_buf = ctx.alloc_shared(pairs.len() * std::mem::size_of::<f32>())?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_philox_uniform_batch(&enc, &pairs_buf, 0, &out_buf, 0, pairs.len());
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Standalone GPU runner for `apply_repetition_penalty_f32` (deduplicates `recent_tokens`).
    pub fn apply_repetition_penalty_f32(
        &self,
        ctx: &MetalContext,
        logits: &[f32],
        recent_tokens: &[u32],
        penalty: f32,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if logits.is_empty() {
            return Err(MetalError::Shape(
                "apply_repetition_penalty_f32 called with empty logits".into(),
            ));
        }
        if (penalty - 1.0).abs() <= 1e-7 || recent_tokens.is_empty() {
            return Ok((
                logits.to_vec(),
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms: 0.0,
                },
            ));
        }

        let unique = deduplicate_tokens(recent_tokens);
        let logits_buf = ctx.buffer_from_slice(logits)?;
        let recent_buf = ctx.buffer_from_slice(&unique)?;

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_repetition_penalty_f32(
            &enc,
            &logits_buf,
            0,
            &recent_buf,
            0,
            logits.len(),
            unique.len(),
            penalty,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((logits_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// High-level standalone token sampler.
    ///
    /// Runs 100% on GPU for greedy (`temperature <= 0.0`) and `min_p` stochastic sampling
    /// (`temperature > 0.0` with `top_p >= 1.0` or `<= 0.0`). Cleanly falls back to
    /// `merlin_ops::cpu_ref::sample_token` when `top_p` nucleus truncation (`0 < top_p < 1`)
    /// is requested.
    pub fn sample_logits(
        &self,
        ctx: &MetalContext,
        logits: &[f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(u32, GpuTiming), MetalError> {
        if logits.is_empty() {
            return Err(MetalError::Shape(
                "sample_logits called with empty logits".into(),
            ));
        }

        if !params.temperature.is_finite()
            || !params.min_p.is_finite()
            || !params.top_p.is_finite()
            || !params.repetition_penalty.is_finite()
        {
            return Err(MetalError::Shape(format!(
                "sample_logits requires finite sampling parameters (got T={}, min_p={}, top_p={}, rep_pen={})",
                params.temperature, params.min_p, params.top_p, params.repetition_penalty
            )));
        }
        if params.temperature > 0.0 && params.top_p > 0.0 && params.top_p < 1.0 {
            let t0 = Instant::now();
            let tok = cpu_ref::sample_token(logits, recent_tokens, params)
                .map_err(|e| MetalError::Shape(e.to_string()))?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok((
                tok,
                GpuTiming {
                    gpu_ms: 0.0,
                    wall_ms,
                },
            ));
        }

        let logits_buf = ctx.buffer_from_slice(logits)?;
        let scratch = SamplerScratch::new(ctx, logits.len())?;

        let apply_pen = (params.repetition_penalty - 1.0).abs() > 1e-7 && !recent_tokens.is_empty();
        let recent_buf = if apply_pen {
            let unique = deduplicate_tokens(recent_tokens);
            Some((ctx.buffer_from_slice(&unique)?, unique.len()))
        } else {
            None
        };

        let batch = ctx.begin_batch()?;
        let enc = batch.compute_encoder()?;
        if let Some((ref buf, num_recent)) = recent_buf {
            self.encode_repetition_penalty_f32(
                &enc,
                &logits_buf,
                0,
                buf,
                0,
                logits.len(),
                num_recent,
                params.repetition_penalty,
            );
        }
        self.encode_sample(
            &enc,
            &logits_buf,
            0,
            logits.len(),
            params,
            &scratch,
            scratch.out_token_buffer(),
            0,
        )?;
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((scratch.read_token(), timing))
    }
}

fn deduplicate_tokens(tokens: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::with_capacity(tokens.len());
    let mut unique = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        if seen.insert(tok) {
            unique.push(tok);
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_peaked_logits(vocab_size: usize, seed: u64) -> Vec<f32> {
        // Realistic LLM-like logit spectrum: background around [-6, +1] plus ~24 strong
        // candidates spread across multiple 1024-token blocks.
        let mut logits = Vec::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let u = cpu_ref::philox_uniform_f32(seed, i as u64);
            logits.push(-6.0 + u * 7.0);
        }
        let num_peaks = vocab_size.min(24);
        for k in 0..num_peaks {
            let u = cpu_ref::philox_uniform_f32(seed.wrapping_add(999), k as u64);
            let idx = ((u as f64) * (vocab_size as f64)).floor() as usize;
            let idx = idx.min(vocab_size - 1);
            logits[idx] = 8.5 + (k as f32) * 0.17;
        }
        logits
    }

    #[test]
    fn philox_uniform_f32_is_bit_identical_to_cpu_ref_across_1024_pairs() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(1024);
        // Edge-case pairs covering 0, high-32-bit bits, and u64::MAX.
        pairs.extend_from_slice(&[
            (0, 0),
            (0, 1),
            (1, 0),
            (42, 0),
            (42, 1),
            (u64::MAX, 0),
            (0, u64::MAX),
            (u64::MAX, u64::MAX),
            (0xDEAD_BEEF_CAFE_BABEu64, 0x0123_4567_89AB_CDEFu64),
            (1u64 << 32, 1u64 << 32),
            (0xFFFF_FFFFu64, 0xFFFF_FFFF_0000_0000u64),
            (0x8000_0000_0000_0001u64, 0x7FFF_FFFF_FFFF_FFFEu64),
        ]);
        let mut idx = 0u64;
        while pairs.len() < 1024 {
            let seed = idx
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x1234_5678_9ABC_DEF0);
            let step = idx
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                .wrapping_add(idx << 33);
            pairs.push((seed, step));
            idx += 1;
        }

        let (gpu, _) = pipelines
            .philox_uniform_batch(&ctx, &pairs)
            .expect("philox_uniform_batch failed");
        assert_eq!(gpu.len(), pairs.len());

        for (i, (&(seed, step), &g)) in pairs.iter().zip(gpu.iter()).enumerate() {
            let c = cpu_ref::philox_uniform_f32(seed, step);
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "philox mismatch at pair {i} (seed={seed:#x}, step={step:#x}): gpu={g} ({:#x}) != cpu={c} ({:#x})",
                g.to_bits(),
                c.to_bits()
            );
            assert!(g > 0.0 && g <= 1.0, "out-of-range uniform: {g}");
        }
    }

    #[test]
    fn repetition_penalty_matches_cpu_ref_exactly() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        let vocab_size = 4099;
        let logits: Vec<f32> = (0..vocab_size)
            .map(|i| ((i as f32 * 0.29).sin()) * 6.5)
            .collect();
        // Includes duplicates, token 0, exact zero-ish values, last token, and out-of-range token.
        let recent_tokens = vec![0, 5, 5, 17, 1024, 4098, 4099, 999_999, 17, 2048, 3333];

        for penalty in [1.0f32, 1.15f32, 1.4f32, 0.8f32] {
            let (gpu, _) = pipelines
                .apply_repetition_penalty_f32(&ctx, &logits, &recent_tokens, penalty)
                .expect("apply_repetition_penalty_f32 failed");

            let mut cpu = logits.clone();
            if (penalty - 1.0).abs() > 1e-7 {
                let seen: HashSet<u32> = recent_tokens.iter().copied().collect();
                for tok in seen {
                    if let Some(slot) = cpu.get_mut(tok as usize) {
                        if *slot > 0.0 {
                            *slot /= penalty;
                        } else {
                            *slot *= penalty;
                        }
                    }
                }
            }

            assert_eq!(gpu.len(), cpu.len());
            for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    c.to_bits(),
                    "repetition penalty {penalty} mismatch at token {i}: gpu={g} ({:#x}) != cpu={c} ({:#x})",
                    g.to_bits(),
                    c.to_bits()
                );
            }
        }
    }

    #[test]
    fn greedy_argmax_matches_cpu_ref_across_vocabs_and_tie_breaking() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
            step: 0,
        };

        // 1. Standard vocab sizes including tiny, boundaries, weird prime, and real Qwen3.5 248320.
        for vocab_size in [1usize, 128, 1024, 1025, 4099, 248_320] {
            let logits = make_peaked_logits(vocab_size, 100 + vocab_size as u64);
            let cpu = cpu_ref::sample_token(&logits, &[], &greedy).unwrap();
            let (gpu, _) = pipelines
                .sample_logits(&ctx, &logits, &[], &greedy)
                .expect("greedy sample_logits failed");
            assert_eq!(
                gpu, cpu,
                "greedy argmax mismatch for vocab_size={vocab_size}: gpu={gpu} != cpu={cpu}"
            );
        }

        // 2. Exact smallest-index tie-breaking:
        //    - within same simdgroup (indices 13 and 27)
        //    - across simdgroups in same block (indices 31 and 129)
        //    - across multiple 1024-token blocks on real 248320 vocab (indices 1023, 1024, 248319)
        let tie_cases: Vec<(usize, Vec<usize>, f32)> = vec![
            (128, vec![13, 27, 99, 127], 4.25),
            (128, vec![0, 1, 32, 64, 127], -3.5),
            (4099, vec![31, 129, 1024, 4098], 7.0),
            (248_320, vec![1023, 1024, 50_000, 248_319], 12.5),
            (248_320, vec![248_318, 248_319], -100.0),
        ];
        for (vocab_size, tied_indices, tie_val) in tie_cases {
            let mut logits = vec![tie_val - 10.0; vocab_size];
            for &idx in &tied_indices {
                logits[idx] = tie_val;
            }
            let cpu = cpu_ref::sample_token(&logits, &[], &greedy).unwrap();
            let (gpu, _) = pipelines
                .sample_logits(&ctx, &logits, &[], &greedy)
                .expect("tie-breaking sample_logits failed");
            assert_eq!(cpu, tied_indices[0] as u32);
            assert_eq!(
                gpu, cpu,
                "tie-breaking mismatch on vocab_size={vocab_size} tied={tied_indices:?}: gpu={gpu} != cpu={cpu}"
            );
        }

        // 3. All negative logits with masked -INFINITY tokens.
        let mut masked = vec![f32::NEG_INFINITY; 4099];
        masked[2047] = -42.0;
        masked[3500] = -42.0;
        let cpu = cpu_ref::sample_token(&masked, &[], &greedy).unwrap();
        let (gpu, _) = pipelines
            .sample_logits(&ctx, &masked, &[], &greedy)
            .expect("masked greedy failed");
        assert_eq!(cpu, 2047);
        assert_eq!(gpu, cpu);
    }

    #[test]
    fn stochastic_min_p_matches_cpu_ref_on_small_and_qwen35_vocab() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        for &vocab_size in &[128usize, 4099, 248_320] {
            let logits = make_peaked_logits(vocab_size, 777 + vocab_size as u64);
            let logits_buf = ctx.buffer_from_slice(&logits).unwrap();
            let scratch = SamplerScratch::new(&ctx, vocab_size).unwrap();

            for &seed in &[0u64, 42, 0xDEAD_BEEF_1234_5678] {
                for step in 0u64..12 {
                    let params = SamplingParams {
                        temperature: 0.9,
                        top_p: 1.0,
                        min_p: 0.05,
                        repetition_penalty: 1.0,
                        seed,
                        step,
                    };
                    let cpu = cpu_ref::sample_token(&logits, &[], &params).unwrap();

                    // Exercise zero-allocation encode_sample path directly.
                    let batch = ctx.begin_batch().unwrap();
                    let enc = batch.compute_encoder().unwrap();
                    pipelines
                        .encode_sample(
                            &enc,
                            &logits_buf,
                            0,
                            vocab_size,
                            &params,
                            &scratch,
                            scratch.out_token_buffer(),
                            0,
                        )
                        .unwrap();
                    enc.end();
                    let _ = batch.commit_and_wait().unwrap();
                    let gpu = scratch.read_token();

                    assert_eq!(
                        gpu, cpu,
                        "min_p draw mismatch (vocab={vocab_size}, seed={seed:#x}, step={step}): gpu={gpu} != cpu={cpu}"
                    );
                }
            }
        }
    }

    #[test]
    fn stochastic_min_p_with_multi_tile_blocks_and_repetition_penalty_and_offsets() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        // 1. Multi-tile block count (> 256 blocks = > 262144 tokens) to test stage 4 block tiling.
        let big_vocab = 280_000usize;
        let big_logits = make_peaked_logits(big_vocab, 2026);
        let recent = vec![10, 20, 30, 10, 279_999];
        for step in 0u64..6 {
            let params = SamplingParams {
                temperature: 0.9,
                top_p: 1.0,
                min_p: 0.05,
                repetition_penalty: 1.2,
                seed: 1337,
                step,
            };
            let cpu = cpu_ref::sample_token(&big_logits, &recent, &params).unwrap();
            let (gpu, _) = pipelines
                .sample_logits(&ctx, &big_logits, &recent, &params)
                .expect("multi-tile sample_logits failed");
            assert_eq!(
                gpu, cpu,
                "multi-tile min_p + rep_penalty mismatch at step={step}: gpu={gpu} != cpu={cpu}"
            );
        }

        // 2. Non-zero buffer offsets on both logits and out_token ring buffer.
        let vocab_size = 2051usize;
        let logits = make_peaked_logits(vocab_size, 555);
        let pad_elems = 1024usize; // 4096-byte offset
        let mut padded_logits = vec![1e9f32; pad_elems + vocab_size + 64];
        padded_logits[pad_elems..pad_elems + vocab_size].copy_from_slice(&logits);
        let padded_buf = ctx.buffer_from_slice(&padded_logits).unwrap();
        let ring_buf = ctx.buffer_from_slice(&[0xDEAD_BEEFu32; 8]).unwrap();
        let scratch = SamplerScratch::new(&ctx, vocab_size).unwrap();

        let params = SamplingParams {
            temperature: 0.9,
            top_p: 1.0,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: 99,
            step: 7,
        };
        let cpu = cpu_ref::sample_token(&logits, &[], &params).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        pipelines
            .encode_sample(
                &enc,
                &padded_buf,
                pad_elems * std::mem::size_of::<f32>(),
                vocab_size,
                &params,
                &scratch,
                &ring_buf,
                3 * std::mem::size_of::<u32>(),
            )
            .unwrap();
        enc.end();
        let _ = batch.commit_and_wait().unwrap();

        let ring = ring_buf.as_slice::<u32>();
        assert_eq!(ring[3], cpu, "offset out_token mismatch");
        assert_eq!(ring[2], 0xDEAD_BEEF, "adjacent ring slot clobbered");
        assert_eq!(ring[4], 0xDEAD_BEEF, "adjacent ring slot clobbered");

        // 3. top_p < 1.0 cleanly falls back in sample_logits and is rejected by encode_sample.
        let top_p_params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            seed: 42,
            step: 3,
        };
        let cpu_top_p = cpu_ref::sample_token(&logits, &recent, &top_p_params).unwrap();
        let (gpu_top_p, _) = pipelines
            .sample_logits(&ctx, &logits, &recent, &top_p_params)
            .expect("top_p fallback failed");
        assert_eq!(gpu_top_p, cpu_top_p);

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        let top_p_res = pipelines.encode_sample(
            &enc,
            &padded_buf,
            pad_elems * std::mem::size_of::<f32>(),
            vocab_size,
            &top_p_params,
            &scratch,
            scratch.out_token_buffer(),
            0,
        );
        assert!(top_p_res.is_err());
        enc.end();
    }

    #[test]
    fn stochastic_min_p_handles_masked_neg_inf_and_single_survivor() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let pipelines = SamplePipelines::new(&ctx).expect("SamplePipelines::new failed");

        let mut logits = vec![f32::NEG_INFINITY; 248_320];
        logits[0] = 1.0;
        logits[1023] = 1.8;
        logits[1024] = 2.5;
        logits[2047] = 1.9;
        logits[2048] = 2.1;
        logits[123_456] = 2.0;
        logits[248_319] = 1.5;

        // Find extreme Philox steps (very close to 0 and very close to 1) plus regular steps.
        let seed = 314_159u64;
        let mut min_step = 0u64;
        let mut min_u = f32::INFINITY;
        let mut max_step = 0u64;
        let mut max_u = f32::NEG_INFINITY;
        for step in 0u64..8192 {
            let u = cpu_ref::philox_uniform_f32(seed, step);
            if u < min_u {
                min_u = u;
                min_step = step;
            }
            if u > max_u {
                max_u = u;
                max_step = step;
            }
        }
        assert!(min_u < 1e-3 && max_u > 0.999);

        let mut test_steps: Vec<u64> = (0u64..16).collect();
        test_steps.push(min_step);
        test_steps.push(max_step);

        for step in test_steps {
            let params = SamplingParams {
                temperature: 0.9,
                top_p: 1.0,
                min_p: 0.05,
                repetition_penalty: 1.0,
                seed,
                step,
            };
            let cpu = cpu_ref::sample_token(&logits, &[], &params).unwrap();
            let (gpu, _) = pipelines
                .sample_logits(&ctx, &logits, &[], &params)
                .expect("masked stochastic sample failed");
            assert_eq!(gpu, cpu, "masked stochastic mismatch at step {step}");
        }

        // Single dominant peak with min_p = 0.5 -> only peak survives.
        let mut sharp = vec![-10.0f32; 4099];
        sharp[3077] = 10.0;
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 1.0,
            min_p: 0.5,
            repetition_penalty: 1.0,
            seed: 7,
            step: 11,
        };
        let (gpu, _) = pipelines
            .sample_logits(&ctx, &sharp, &[], &params)
            .expect("single survivor sample failed");
        assert_eq!(gpu, 3077);

        // min_p = 1.0 with tied maxima across blocks -> uniform draw among tied peaks only.
        let mut tied = vec![-5.0f32; 4099];
        tied[10] = 6.0;
        tied[1024] = 6.0;
        tied[4098] = 6.0;
        for step in 0u64..12 {
            let p = SamplingParams {
                temperature: 0.9,
                top_p: 1.0,
                min_p: 1.0,
                repetition_penalty: 1.0,
                seed: 88,
                step,
            };
            let cpu = cpu_ref::sample_token(&tied, &[], &p).unwrap();
            let (gpu, _) = pipelines
                .sample_logits(&ctx, &tied, &[], &p)
                .expect("min_p=1.0 sample failed");
            assert_eq!(gpu, cpu, "min_p=1.0 mismatch at step {step}");
        }

        // Pure temperature sampling (min_p = 0.0) on small and Qwen3.5 vocab.
        for &vocab_size in &[128usize, 248_320] {
            let dense = make_peaked_logits(vocab_size, 4242 + vocab_size as u64);
            for step in 0u64..8 {
                let p = SamplingParams {
                    temperature: 0.9,
                    top_p: 1.0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    seed: 1234,
                    step,
                };
                let cpu = cpu_ref::sample_token(&dense, &[], &p).unwrap();
                let (gpu, _) = pipelines
                    .sample_logits(&ctx, &dense, &[], &p)
                    .expect("min_p=0.0 sample failed");
                assert_eq!(
                    gpu, cpu,
                    "min_p=0.0 mismatch (vocab={vocab_size}, step={step})"
                );
            }
        }

        // Negative temperature takes the greedy argmax path, matching cpu_ref.
        let neg_t = SamplingParams {
            temperature: -0.5,
            ..SamplingParams::default()
        };
        let (gpu_neg, _) = pipelines
            .sample_logits(&ctx, &tied, &[], &neg_t)
            .expect("negative temperature sample failed");
        assert_eq!(gpu_neg, 10);

        // Validation guards.
        assert!(SamplerScratch::new(&ctx, 0).is_err());
        assert!(pipelines.sample_logits(&ctx, &[], &[], &neg_t).is_err());
        let empty_pen = pipelines.apply_repetition_penalty_f32(&ctx, &[], &[0], 1.2);
        assert!(empty_pen.is_err());
        let small_scratch = SamplerScratch::new(&ctx, 64).unwrap();
        assert_eq!(small_scratch.max_vocab_size(), 64);
        assert_eq!(small_scratch.max_blocks(), 1);
        let logits_buf = ctx.buffer_from_slice(&tied).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        let cap_err = pipelines.encode_sample(
            &enc,
            &logits_buf,
            0,
            tied.len(),
            &neg_t,
            &small_scratch,
            small_scratch.out_token_buffer(),
            0,
        );
        assert!(cap_err.is_err());
        enc.end();
    }
}
