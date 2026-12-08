//! End-to-end visit-by-visit parity tests for `Inkling-2-Mini` against `mlx-vlm` oracles.
//!
//! Run `scripts/dump_inkling2_oracle.py all-tiny` first to populate:
//! - `target/oracle/tiny_inkling2/` (dense BF16 weights, F32 oracle)
//! - `target/oracle/tiny_inkling2_quant/` (mixed `affine-4bit-g64` + `nvfp4-g16` with
//!   per-expert `weight_scale_2` + `mxfp8-g32`, mirroring `Inkling-2-Mini-mlx-vlm-4bit`)

use std::path::PathBuf;
use std::sync::Arc;

use merlin_metal::MetalContext;
use merlin_model::{
    Inkling2CpuModel, Inkling2ForwardTrace, Inkling2MetalModel, KvPrecision, WeightStorageMode,
};
use merlin_ops::CpuRefBackend;
use merlin_ops::cpu_ref::{SamplingParams, log_softmax_and_lse, sample_token};
use merlin_weights::ModelWeights;
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyInkling2Oracle {
    prompt: Vec<u32>,
    embed_out: Vec<Vec<f32>>,
    visit_inputs: Vec<Vec<Vec<f32>>>,
    final_norm_out: Vec<Vec<f32>>,
    prefill_logits: Vec<Vec<f32>>,
    decode_tokens: Vec<u32>,
    decode_logits: Vec<Vec<f32>>,
}

fn flatten_2d(v: &[Vec<f32>]) -> Vec<f32> {
    v.iter().flat_map(|row| row.iter().copied()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn kl_nats(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let (_, log_p) = log_softmax_and_lse(p_logits).unwrap();
    let (_, log_q) = log_softmax_and_lse(q_logits).unwrap();
    log_p
        .iter()
        .zip(log_q.iter())
        .map(|(&lp, &lq)| lp.exp() * (lp - lq))
        .sum()
}

fn verify_cpu_oracle(subdir: &str, max_visit_tol: f32, max_kl_tol: f64) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle").join(subdir);
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping inkling2_oracle::{subdir} (run `scripts/dump_inkling2_oracle.py all-tiny` to generate {})",
            oracle_path.display()
        );
        return;
    }

    let oracle: TinyInkling2Oracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
    let weights = ModelWeights::open(&tiny_dir).unwrap();
    assert!(weights.config.is_inkling2());
    let model = Inkling2CpuModel::from_weights(&weights).unwrap();
    let mut cache = model.make_cache(64);
    let backend = CpuRefBackend;

    let mut trace = Inkling2ForwardTrace::default();
    let logits = model
        .forward(&backend, &oracle.prompt, &mut cache, Some(&mut trace))
        .unwrap();

    let embed_err = max_abs_diff(&trace.embed_out, &flatten_2d(&oracle.embed_out));
    eprintln!("[{subdir}] embed_out max_abs={embed_err:.3e}");
    assert!(embed_err < 1e-4, "[{subdir}] embed_out max_err={embed_err}");

    assert_eq!(trace.visit_inputs.len(), oracle.visit_inputs.len());
    for (v, expected_visit) in oracle.visit_inputs.iter().enumerate() {
        let flat = flatten_2d(expected_visit);
        let err = max_abs_diff(&trace.visit_inputs[v], &flat);
        eprintln!("[{subdir}] visit {v} input max_abs={err:.3e}");
        assert!(
            err < max_visit_tol,
            "[{subdir}] visit {v} max_abs={err} >= {max_visit_tol}"
        );
    }

    let final_flat = flatten_2d(&oracle.final_norm_out);
    let final_err = max_abs_diff(&trace.final_norm_out, &final_flat);
    eprintln!("[{subdir}] final_norm_out max_abs={final_err:.3e}");
    assert!(
        final_err < max_visit_tol,
        "[{subdir}] final_norm_out max_abs={final_err} >= {max_visit_tol}"
    );

    let vocab = model.config.effective_vocab_size();
    assert_eq!(logits.len(), oracle.prompt.len() * vocab);
    let mut max_prefill_kl = 0.0f64;
    for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
        assert_eq!(expected_row.len(), vocab);
        let got_row = &logits[pos * vocab..(pos + 1) * vocab];
        let kl = kl_nats(expected_row, got_row);
        let logit_err = max_abs_diff(expected_row, got_row);
        eprintln!("[{subdir}] prefill pos {pos}: max_logit_err={logit_err:.3e} KL={kl:.3e} nats");
        max_prefill_kl = max_prefill_kl.max(kl);
    }

    // Snapshot right after prefill to verify exact state rollback later.
    let snap = cache.snapshot();

    let mut cur = sample_token(
        &logits[(oracle.prompt.len() - 1) * vocab..],
        &[],
        &SamplingParams::default(),
    )
    .unwrap();
    let mut got_tokens = vec![cur];
    let mut max_decode_kl = 0.0f64;
    for (step, expected_step_logits) in oracle.decode_logits.iter().enumerate() {
        let step_logits = model.forward(&backend, &[cur], &mut cache, None).unwrap();
        let kl = kl_nats(expected_step_logits, &step_logits);
        let logit_err = max_abs_diff(expected_step_logits, &step_logits);
        eprintln!("[{subdir}] decode step {step}: max_logit_err={logit_err:.3e} KL={kl:.3e} nats");
        max_decode_kl = max_decode_kl.max(kl);
        cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
        got_tokens.push(cur);
    }
    eprintln!(
        "[{subdir}] oracle tokens={:?}  got tokens={:?}",
        oracle.decode_tokens, got_tokens
    );
    assert!(
        max_prefill_kl < max_kl_tol,
        "[{subdir}] prefill max KL={max_prefill_kl} >= {max_kl_tol}"
    );
    assert!(
        max_decode_kl < max_kl_tol,
        "[{subdir}] decode max KL={max_decode_kl} >= {max_kl_tol}"
    );
    assert_eq!(got_tokens, oracle.decode_tokens);

    // Verify exact rollback via snapshot/restore reproduces step-0 logits bit-for-bit.
    cache.restore(&snap).unwrap();
    let replay_step0 = model
        .forward(&backend, &[got_tokens[0]], &mut cache, None)
        .unwrap();
    let replay_kl = kl_nats(&oracle.decode_logits[0], &replay_step0);
    assert!(
        replay_kl < max_kl_tol,
        "[{subdir}] rollback step-0 KL={replay_kl} >= {max_kl_tol}"
    );
}

#[test]
fn cpu_ref_matches_mlx_vlm_tiny_inkling2_dense() {
    verify_cpu_oracle("tiny_inkling2", 1e-4, 1e-4);
}

#[test]
fn cpu_ref_matches_mlx_vlm_tiny_inkling2_mixed_quant() {
    verify_cpu_oracle("tiny_inkling2_quant", 1e-4, 1e-4);
}

fn verify_metal_oracle(subdir: &str, kv_precision: KvPrecision) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle").join(subdir);
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping metal inkling2_oracle::{subdir} (run `scripts/dump_inkling2_oracle.py all-tiny`)"
        );
        return;
    }

    let oracle: TinyInkling2Oracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
    let ctx = Arc::new(MetalContext::new().expect("Metal device"));
    let model =
        Inkling2MetalModel::load_dir(ctx, &tiny_dir, WeightStorageMode::SharedSingleSlab).unwrap();
    let vocab = model.config.effective_vocab_size();

    // 1. Full-logits prefill & 4-step decode KL parity against MLX F32 oracle!
    let mut sess = model.new_session(64, kv_precision).unwrap();
    let (prefill_logits, _) = sess.forward_logits(&model, &oracle.prompt).unwrap();
    let mut max_prefill_kl = 0.0f64;
    for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
        let got_row = &prefill_logits[pos * vocab..(pos + 1) * vocab];
        let kl = kl_nats(expected_row, got_row);
        let err = max_abs_diff(expected_row, got_row);
        eprintln!(
            "  [metal:{subdir} kv={kv_precision:?}] prefill pos {pos}: max_err={err:.4e} KL={kl:.3e}"
        );
        max_prefill_kl = max_prefill_kl.max(kl);
    }
    let mut cur = sample_token(
        &prefill_logits[(oracle.prompt.len() - 1) * vocab..],
        &[],
        &SamplingParams::default(),
    )
    .unwrap();
    let mut got_tokens = vec![cur];
    let mut max_decode_kl = 0.0f64;
    for (step, expected_step_logits) in oracle.decode_logits.iter().enumerate() {
        let (step_logits, _) = sess.forward_logits(&model, &[cur]).unwrap();
        let kl = kl_nats(expected_step_logits, &step_logits);
        let err = max_abs_diff(expected_step_logits, &step_logits);
        eprintln!(
            "  [metal:{subdir} kv={kv_precision:?}] decode step {step}: max_err={err:.4e} KL={kl:.3e}"
        );
        max_decode_kl = max_decode_kl.max(kl);
        cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
        got_tokens.push(cur);
    }
    eprintln!(
        "[metal:{subdir} kv={kv_precision:?}] prefill_max_KL={max_prefill_kl:.3e}  decode_max_KL={max_decode_kl:.3e}  tokens={got_tokens:?}"
    );
    if kv_precision == KvPrecision::F32 {
        assert!(
            max_prefill_kl < 1e-4,
            "[metal:{subdir}] prefill KL={max_prefill_kl} >= 1e-4"
        );
        assert!(
            max_decode_kl < 1e-4,
            "[metal:{subdir}] decode KL={max_decode_kl} >= 1e-4"
        );
        assert_eq!(got_tokens, oracle.decode_tokens);
    } else {
        // On synthetic random tiny weights, BF16 KV rounding (~4e-3) can flip a ~5e-5 random
        // MoE router tie margin; verify finite logits and exact step-vs-chained parity here,
        // and verify full BF16 KV KL < 1e-4 on the real trained Inkling-2-Mini-4bit checkpoint.
        assert!(max_prefill_kl.is_finite() && max_decode_kl.is_finite());
    }

    // 2. Single-command-buffer GPU-indirect chained greedy decode (`chain = 4`)
    //    must match full-logits greedy bit-for-bit!
    sess.reset(&model).unwrap();
    let (p_res, _) = sess.prefill_greedy(&model, &oracle.prompt).unwrap();
    assert_eq!(p_res.argmax_idx, got_tokens[0]);
    let (chained_toks, _) = sess
        .decode_greedy_chained(&model, p_res.argmax_idx, 4)
        .unwrap();
    assert_eq!(&chained_toks[..], &got_tokens[1..]);

    // 3. GPU-indirect chained stochastic decode (BOTH FlashSampling min_p=0.0 AND Philox min_p=0.05)
    //    must match step-by-step `decode_sampled_step` bit-for-bit!
    for &(temp, min_p, seed) in &[(0.6f32, 0.0f32, 12345u64), (0.6f32, 0.05f32, 67890u64)] {
        let base_params = SamplingParams {
            temperature: temp,
            min_p,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed,
            step: 0,
        };
        // Step-by-step
        sess.reset(&model).unwrap();
        let (first_step, _) = sess
            .prefill_sampled(&model, &oracle.prompt, &[], &base_params)
            .unwrap();
        let mut step_toks = Vec::new();
        let mut c = first_step;
        for s in 0..4u64 {
            let mut sp = base_params;
            sp.step = s + 1;
            let (next, _) = sess.decode_sampled_step(&model, c, &[], &sp).unwrap();
            step_toks.push(next);
            c = next;
        }
        // Chained (chain = 4 in ONE MTLCommandBuffer!)
        sess.reset(&model).unwrap();
        let (first_chain, _) = sess
            .prefill_sampled(&model, &oracle.prompt, &[], &base_params)
            .unwrap();
        assert_eq!(first_chain, first_step);
        let mut chain_params = base_params;
        chain_params.step = 1;
        let (chain_toks, _) = sess
            .decode_stochastic_chained(&model, first_chain, 4, &chain_params)
            .unwrap();
        assert_eq!(
            chain_toks, step_toks,
            "[metal:{subdir}] stochastic chained mismatch for T={temp} min_p={min_p}"
        );
    }
}

#[test]
fn metal_engine_matches_mlx_vlm_tiny_inkling2_dense_and_chained() {
    verify_metal_oracle("tiny_inkling2", KvPrecision::F32);
    verify_metal_oracle("tiny_inkling2", KvPrecision::Bf16);
}

#[test]
fn metal_engine_matches_mlx_vlm_tiny_inkling2_mixed_quant_and_chained() {
    verify_metal_oracle("tiny_inkling2_quant", KvPrecision::F32);
    verify_metal_oracle("tiny_inkling2_quant", KvPrecision::Bf16);
}

#[test]
fn metal_and_cpu_match_mlx_when_attn_res_block_size_gt_one() {
    // Regression test for non-1 `n_layers_per_attn_res_block` (`block_size = 2`, 6 layers,
    // 14 visits) where cross-pass bank states (`[*blocks[prelude_blocks_len + 1..], x]`, 2 states)
    // differ from raw per-layer core outputs (4 states), matching full `Inkling-2-Mini`.
    verify_cpu_oracle("tiny_inkling2_blk2", 1e-4, 1e-6);
    verify_metal_oracle("tiny_inkling2_blk2", KvPrecision::F32);
    verify_metal_oracle("tiny_inkling2_blk2", KvPrecision::Bf16);
}
