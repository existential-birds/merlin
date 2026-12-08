//! End-to-end layer-by-layer parity test against the `mlx-vlm` 4-layer Qwen3.5 oracle.
//!
//! Run `scripts/dump_qwen35_oracle.py tiny` first to populate `target/oracle/tiny_qwen35`.

use std::path::PathBuf;
use std::sync::Arc;

use merlin_metal::MetalContext;
use merlin_model::{
    ForwardTrace, GdnPrecision, KvPrecision, Qwen35CpuModel, Qwen35MetalModel, WeightPrecision,
    WeightStorageMode,
};
use merlin_ops::CpuRefBackend;
use merlin_ops::cpu_ref::{SamplingParams, log_softmax_and_lse, sample_token};
use merlin_weights::ModelWeights;
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyOracle {
    prompt: Vec<u32>,
    embed_out: Vec<Vec<f32>>,
    layer_outs: Vec<Vec<Vec<f32>>>,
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

#[test]
fn cpu_ref_matches_mlx_vlm_tiny_qwen35_layer_by_layer_and_decode() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle/tiny_qwen35");
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        eprintln!(
            "skipping tiny_oracle test (run `scripts/dump_qwen35_oracle.py tiny` to generate {})",
            oracle_path.display()
        );
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
    let weights = ModelWeights::open(&tiny_dir).unwrap();
    let model = Qwen35CpuModel::from_weights(&weights).unwrap();
    let mut cache = model.make_cache(64).unwrap();
    let backend = CpuRefBackend;

    let mut trace = ForwardTrace::default();
    let logits = model
        .forward(&backend, &oracle.prompt, &mut cache, Some(&mut trace))
        .unwrap();

    // Embeddings must be exact (BF16 gather -> F32).
    let embed_err = max_abs_diff(&trace.embed_out, &flatten_2d(&oracle.embed_out));
    assert!(embed_err < 1e-6, "embed_out max_err={embed_err}");

    // Print full layer-by-layer diagnostics so we see both absolute & relative errors.
    for (idx, expected_layer) in oracle.layer_outs.iter().enumerate() {
        let flat = flatten_2d(expected_layer);
        let err = max_abs_diff(&trace.layer_outs[idx], &flat);
        let norm_ref = flat
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let norm_diff = trace.layer_outs[idx]
            .iter()
            .zip(flat.iter())
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        let rel = norm_diff / norm_ref.max(1e-12);
        eprintln!("  layer {idx}: max_abs={err:.6}  rel_l2={rel:.6}");
    }

    let final_flat = flatten_2d(&oracle.final_norm_out);
    let final_err = max_abs_diff(&trace.final_norm_out, &final_flat);
    eprintln!("  final_norm: max_abs={final_err:.6}");

    let vocab = model.config.vocab_size;
    let mut max_prefill_kl = 0.0f64;
    for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
        let got_row = &logits[pos * vocab..(pos + 1) * vocab];
        let kl = kl_nats(expected_row, got_row);
        let logit_err = max_abs_diff(expected_row, got_row);
        eprintln!("  prefill pos {pos}: max_logit_err={logit_err:.6}  KL={kl:.3e} nats");
        max_prefill_kl = max_prefill_kl.max(kl);
    }

    // Verify exact greedy token sequence across 4 cached autoregressive decode steps!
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
        eprintln!("  decode step {step}: max_logit_err={logit_err:.6}  KL={kl:.3e} nats");
        max_decode_kl = max_decode_kl.max(kl);
        cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
        got_tokens.push(cur);
    }
    eprintln!(
        "  oracle tokens: {:?}  got tokens: {:?}",
        oracle.decode_tokens, got_tokens
    );
    assert!(
        max_prefill_kl < 1e-4,
        "prefill max KL={max_prefill_kl} >= 1e-4 nats"
    );
    assert!(
        max_decode_kl < 1e-4,
        "decode max KL={max_decode_kl} >= 1e-4 nats"
    );
    assert_eq!(got_tokens, oracle.decode_tokens);
}

#[test]
fn metal_engine_matches_mlx_vlm_tiny_qwen35_and_chained_decode() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle/tiny_qwen35");
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
    let ctx = Arc::new(MetalContext::new().expect("Metal device required"));
    let weights = Arc::new(ModelWeights::open(&tiny_dir).unwrap());
    let model = Qwen35MetalModel::load(ctx, weights).unwrap();
    let vocab = model.config.vocab_size;

    for (kv_prec, gdn_prec) in [
        (KvPrecision::F32, GdnPrecision::F32),
        (KvPrecision::Bf16, GdnPrecision::F32),
        (KvPrecision::Bf16, GdnPrecision::F16),
    ] {
        // 1. Full logits verification (prefill + 4 decode steps).
        let mut session = model
            .new_session_with_gdn(64, 16, kv_prec, gdn_prec)
            .unwrap();
        let (logits, _) = session.forward_logits(&model, &oracle.prompt).unwrap();
        let mut max_kl = 0.0f64;
        for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
            let got_row = &logits[pos * vocab..(pos + 1) * vocab];
            max_kl = max_kl.max(kl_nats(expected_row, got_row));
        }

        let mut cur = sample_token(
            &logits[(oracle.prompt.len() - 1) * vocab..],
            &[],
            &SamplingParams::default(),
        )
        .unwrap();
        let mut got_tokens = vec![cur];
        for expected_step in &oracle.decode_logits {
            let (step_logits, _) = session.forward_logits(&model, &[cur]).unwrap();
            max_kl = max_kl.max(kl_nats(expected_step, &step_logits));
            cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
            got_tokens.push(cur);
        }
        eprintln!(
            "  Metal (kv={kv_prec:?}, gdn={gdn_prec:?}): max_KL={max_kl:.3e} nats  tokens={got_tokens:?}"
        );
        assert!(
            max_kl < 1e-4,
            "Metal kv={kv_prec:?} gdn={gdn_prec:?} max_kl={max_kl} >= 1e-4"
        );
        assert_eq!(got_tokens, oracle.decode_tokens);

        // 2. Zero-logit-buffer fused lm_head + GPU-indirect multi-token chained greedy decode!
        session.reset(&model).unwrap();
        let (first_res, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
        assert_eq!(first_res.argmax_idx, oracle.decode_tokens[0]);
        let (chained, _) = session
            .decode_greedy_chained(&model, first_res.argmax_idx, 4)
            .unwrap();
        let mut full_chained = vec![first_res.argmax_idx];
        full_chained.extend_from_slice(&chained);
        assert_eq!(full_chained, oracle.decode_tokens);
    }

    // Also verify PrivateSingleSlab matches SharedSingleSlab identically.
    let priv_model = Qwen35MetalModel::load_dir(
        Arc::clone(&model.ctx),
        &tiny_dir,
        WeightStorageMode::PrivateSingleSlab,
        false,
    )
    .unwrap();
    let mut priv_session = priv_model
        .new_session_with_gdn(64, 16, KvPrecision::Bf16, GdnPrecision::F16)
        .unwrap();
    let (p_first, _) = priv_session
        .prefill_greedy(&priv_model, &oracle.prompt)
        .unwrap();
    let (p_chain, _) = priv_session
        .decode_greedy_chained(&priv_model, p_first.argmax_idx, 4)
        .unwrap();
    let mut p_all = vec![p_first.argmax_idx];
    p_all.extend_from_slice(&p_chain);
    assert_eq!(p_all, oracle.decode_tokens);

    // 3. GPU-indirect multi-token chained STOCHASTIC decode (T=0.9, min_p=0.05) matches CPU!
    let cpu_weights = ModelWeights::open(&tiny_dir).unwrap();
    let cpu_model = Qwen35CpuModel::from_weights(&cpu_weights).unwrap();
    let mut cpu_cache = cpu_model.make_cache(64).unwrap();
    let backend = CpuRefBackend;
    let cpu_prefill = cpu_model
        .forward(&backend, &oracle.prompt, &mut cpu_cache, None)
        .unwrap();
    let first_tok = sample_token(
        &cpu_prefill[(oracle.prompt.len() - 1) * vocab..],
        &[],
        &SamplingParams::default(),
    )
    .unwrap();
    let base_params = SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        min_p: 0.05,
        repetition_penalty: 1.0,
        seed: 777,
        step: 10,
    };
    let mut cpu_stoch = Vec::new();
    let mut c = first_tok;
    for s in 0..4 {
        let mut p = base_params;
        p.step += s;
        let sl = cpu_model
            .forward(&backend, &[c], &mut cpu_cache, None)
            .unwrap();
        c = sample_token(&sl, &[], &p).unwrap();
        cpu_stoch.push(c);
    }

    let mut gpu_session = model
        .new_session_with_gdn(64, 16, KvPrecision::F32, GdnPrecision::F32)
        .unwrap();
    let (res, _) = gpu_session.prefill_greedy(&model, &oracle.prompt).unwrap();
    assert_eq!(res.argmax_idx, first_tok);
    let (gpu_stoch, _) = gpu_session
        .decode_stochastic_chained(&model, first_tok, 4, &base_params)
        .unwrap();
    eprintln!("  Stochastic chained (T=0.9, min_p=0.05): cpu={cpu_stoch:?} gpu={gpu_stoch:?}");
    assert_eq!(gpu_stoch, cpu_stoch);
}

#[test]
fn metal_engine_bf12_matches_mlx_vlm_tiny_qwen35_shared_and_private() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let tiny_dir = workspace_root.join("target/oracle/tiny_qwen35");
    let oracle_path = tiny_dir.join("oracle.json");
    if !oracle_path.is_file() {
        return;
    }

    let oracle: TinyOracle =
        serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
    let ctx = Arc::new(MetalContext::new().expect("Metal device required"));

    for storage in [
        WeightStorageMode::SharedSingleSlab,
        WeightStorageMode::PrivateSingleSlab,
    ] {
        let model = Qwen35MetalModel::load_dir_with_precision(
            Arc::clone(&ctx),
            &tiny_dir,
            storage,
            false,
            WeightPrecision::Bf12,
        )
        .unwrap();
        assert!(
            model.bf12_max_row_rel_l2 < 1e-3,
            "BF12 gate exceeded: {}",
            model.bf12_max_row_rel_l2
        );
        let vocab = model.config.vocab_size;

        // 1. Full logits KL vs mlx-vlm FP32 oracle.
        let mut session = model
            .new_session_with_gdn(64, 16, KvPrecision::Bf16, GdnPrecision::F16)
            .unwrap();
        let (logits, _) = session.forward_logits(&model, &oracle.prompt).unwrap();
        let mut max_kl = 0.0f64;
        for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
            let got_row = &logits[pos * vocab..(pos + 1) * vocab];
            max_kl = max_kl.max(kl_nats(expected_row, got_row));
        }
        let mut cur = sample_token(
            &logits[(oracle.prompt.len() - 1) * vocab..],
            &[],
            &SamplingParams::default(),
        )
        .unwrap();
        let mut got_tokens = vec![cur];
        for expected_step in &oracle.decode_logits {
            let (step_logits, _) = session.forward_logits(&model, &[cur]).unwrap();
            max_kl = max_kl.max(kl_nats(expected_step, &step_logits));
            cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
            got_tokens.push(cur);
        }
        assert!(
            max_kl < 1e-4,
            "BF12 {storage:?} max_kl={max_kl} >= 1e-4 nats"
        );
        assert_eq!(got_tokens, oracle.decode_tokens);

        // 2. Cauchy-Schwarz BF8+M4 greedy chained decode matches oracle identically.
        session.reset(&model).unwrap();
        let (first_res, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
        assert_eq!(first_res.argmax_idx, oracle.decode_tokens[0]);
        let (chained, _) = session
            .decode_greedy_chained(&model, first_res.argmax_idx, 4)
            .unwrap();
        let mut full_chained = vec![first_res.argmax_idx];
        full_chained.extend_from_slice(&chained);
        assert_eq!(full_chained, oracle.decode_tokens);
        let (mean_surv, max_surv, steps) = session
            .cs_survivor_stats()
            .expect("BF12 greedy decode must record CS survivor stats");
        assert!(steps >= 5 && mean_surv >= 1.0 && max_surv >= 1);

        // 3. Stochastic BF12 chained decode is deterministic under fixed seed and valid in range.
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: 1234,
            step: 0,
        };
        session.reset(&model).unwrap();
        let (s1_first, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
        let (s1, _) = session
            .decode_stochastic_chained(&model, s1_first.argmax_idx, 4, &params)
            .unwrap();
        session.reset(&model).unwrap();
        let (s2_first, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
        let (s2, _) = session
            .decode_stochastic_chained(&model, s2_first.argmax_idx, 4, &params)
            .unwrap();
        assert_eq!(s1, s2);
        assert!(s1.iter().all(|&t| (t as usize) < vocab));
    }
}

#[test]
fn cpu_and_metal_match_mlx_vlm_all_6_quant_formats() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let quant_root = workspace_root.join("target/oracle/tiny_qwen35_quant");
    if !quant_root.is_dir() {
        eprintln!(
            "skipping quantized tiny_oracle test (missing {})",
            quant_root.display()
        );
        return;
    }

    let variants = [
        ("affine4_g64", "affine-4bit-g64"),
        ("affine6_g64", "affine-6bit-g64"),
        ("affine8_g64", "affine-8bit-g64"),
        ("mixed_4_8", "mixed(affine-4bit-g64, affine-8bit-g64)"),
        ("mxfp8_g32", "mxfp8-g32"),
        ("nvfp4_g16", "nvfp4-g16"),
    ];

    let ctx = Arc::new(MetalContext::new().expect("Metal device required"));
    let backend = CpuRefBackend;

    for (variant, expected_summary) in variants {
        let variant_dir = quant_root.join(variant);
        let oracle_path = variant_dir.join("oracle.json");
        if !oracle_path.is_file() {
            eprintln!("skipping missing quant variant {}", oracle_path.display());
            continue;
        }
        let oracle: TinyOracle =
            serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();

        // Reject --bf12 on already-quantized MLX checkpoints with a clear error.
        let bf12_err = Qwen35MetalModel::load_dir_with_precision(
            Arc::clone(&ctx),
            &variant_dir,
            WeightStorageMode::SharedSingleSlab,
            false,
            WeightPrecision::Bf12,
        )
        .err()
        .expect("BF12 must be rejected on quantized checkpoints");
        assert!(
            bf12_err
                .to_string()
                .contains("cannot combine --bf12 with an already-quantized MLX checkpoint"),
            "unexpected error for {variant}: {bf12_err}"
        );

        // 1. CPU reference (`Qwen35CpuModel`) vs `oracle.json`.
        let weights = ModelWeights::open(&variant_dir).unwrap();
        let cpu_model = Qwen35CpuModel::from_weights(&weights).unwrap();
        let vocab = cpu_model.config.vocab_size;
        let mut cpu_cache = cpu_model.make_cache(64).unwrap();
        let mut trace = ForwardTrace::default();
        let cpu_logits = cpu_model
            .forward(&backend, &oracle.prompt, &mut cpu_cache, Some(&mut trace))
            .unwrap();

        let embed_err = max_abs_diff(&trace.embed_out, &flatten_2d(&oracle.embed_out));
        assert!(
            embed_err < 1e-5,
            "{variant} CPU embed_out max_err={embed_err}"
        );

        let mut cpu_max_kl = 0.0f64;
        for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
            let got_row = &cpu_logits[pos * vocab..(pos + 1) * vocab];
            cpu_max_kl = cpu_max_kl.max(kl_nats(expected_row, got_row));
        }

        let mut cur = sample_token(
            &cpu_logits[(oracle.prompt.len() - 1) * vocab..],
            &[],
            &SamplingParams::default(),
        )
        .unwrap();
        let mut cpu_tokens = vec![cur];
        for expected_step in &oracle.decode_logits {
            let step_logits = cpu_model
                .forward(&backend, &[cur], &mut cpu_cache, None)
                .unwrap();
            cpu_max_kl = cpu_max_kl.max(kl_nats(expected_step, &step_logits));
            cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
            cpu_tokens.push(cur);
        }
        eprintln!("  [{variant}] CPU: max_KL={cpu_max_kl:.3e} nats  tokens={cpu_tokens:?}");
        assert!(
            cpu_max_kl < 1e-4,
            "{variant} CPU max_kl={cpu_max_kl} >= 1e-4 nats"
        );
        assert_eq!(cpu_tokens, oracle.decode_tokens, "{variant} CPU tokens");

        // 2. Metal (`SharedSingleSlab` AND `PrivateSingleSlab`) vs `oracle.json`.
        for storage in [
            WeightStorageMode::SharedSingleSlab,
            WeightStorageMode::PrivateSingleSlab,
        ] {
            let model =
                Qwen35MetalModel::load_dir(Arc::clone(&ctx), &variant_dir, storage, false).unwrap();
            assert_eq!(model.weight_precision, WeightPrecision::Quantized);
            assert_eq!(
                model.quant_summary.as_deref(),
                Some(expected_summary),
                "{variant} quant_summary mismatch"
            );
            assert!(model.quant.is_some());
            assert_eq!(
                model.physical_decode_bytes,
                model.full_logit_physical_decode_bytes
            );
            assert!(
                model.physical_decode_bytes < model.decode_weight_bytes,
                "{variant} physical_decode_bytes ({}) >= decode_weight_bytes ({})",
                model.physical_decode_bytes,
                model.decode_weight_bytes
            );

            // 2a. Full logits prefill + 4 decode steps (FP32 KV/GDN matching FP32 MLX oracle).
            let mut session = model
                .new_session_with_gdn(64, 16, KvPrecision::F32, GdnPrecision::F32)
                .unwrap();
            let (logits, _) = session.forward_logits(&model, &oracle.prompt).unwrap();
            let mut max_kl = 0.0f64;
            for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
                let got_row = &logits[pos * vocab..(pos + 1) * vocab];
                max_kl = max_kl.max(kl_nats(expected_row, got_row));
            }
            let mut cur = sample_token(
                &logits[(oracle.prompt.len() - 1) * vocab..],
                &[],
                &SamplingParams::default(),
            )
            .unwrap();
            let mut got_tokens = vec![cur];
            for expected_step in &oracle.decode_logits {
                let (step_logits, _) = session.forward_logits(&model, &[cur]).unwrap();
                max_kl = max_kl.max(kl_nats(expected_step, &step_logits));
                cur = sample_token(&step_logits, &[], &SamplingParams::default()).unwrap();
                got_tokens.push(cur);
            }
            eprintln!(
                "  [{variant}] Metal {storage:?} (F32): max_KL={max_kl:.3e} nats  phys={} B / bf16={} B",
                model.physical_decode_bytes, model.decode_weight_bytes
            );
            assert!(
                max_kl < 1e-4,
                "{variant} Metal {storage:?} max_kl={max_kl} >= 1e-4 nats"
            );
            assert_eq!(
                got_tokens, oracle.decode_tokens,
                "{variant} Metal {storage:?} forward_logits tokens"
            );

            // Also verify production Bf16 KV + F16 GDN teacher-forced KL < 1e-4 nats.
            let mut f16_session = model
                .new_session_with_gdn(64, 16, KvPrecision::Bf16, GdnPrecision::F16)
                .unwrap();
            let (f16_logits, _) = f16_session.forward_logits(&model, &oracle.prompt).unwrap();
            let mut f16_max_kl = 0.0f64;
            for (pos, expected_row) in oracle.prefill_logits.iter().enumerate() {
                let got_row = &f16_logits[pos * vocab..(pos + 1) * vocab];
                f16_max_kl = f16_max_kl.max(kl_nats(expected_row, got_row));
            }
            for (step, expected_step) in oracle.decode_logits.iter().enumerate() {
                let (step_logits, _) = f16_session
                    .forward_logits(&model, &[oracle.decode_tokens[step]])
                    .unwrap();
                f16_max_kl = f16_max_kl.max(kl_nats(expected_step, &step_logits));
            }
            eprintln!(
                "  [{variant}] Metal {storage:?} (Bf16/F16): teacher_KL={f16_max_kl:.3e} nats"
            );
            assert!(
                f16_max_kl < 1e-4,
                "{variant} Metal {storage:?} Bf16/F16 teacher_kl={f16_max_kl} >= 1e-4 nats"
            );

            // 2b. Zero-logit-buffer `prefill_greedy` + `decode_greedy_chained` (`chain=4`).
            session.reset(&model).unwrap();
            let (first_res, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
            assert_eq!(first_res.argmax_idx, oracle.decode_tokens[0]);
            let (chained, _) = session
                .decode_greedy_chained(&model, first_res.argmax_idx, 4)
                .unwrap();
            let mut full_chained = vec![first_res.argmax_idx];
            full_chained.extend_from_slice(&chained);
            assert_eq!(
                full_chained, oracle.decode_tokens,
                "{variant} Metal {storage:?} chained greedy tokens"
            );

            // 2c. Pure-T FlashSampling (`T=0.8, min_p=0.0`) chained decode determinism + validity.
            let flash_params = SamplingParams {
                temperature: 0.8,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                seed: 4242,
                step: 0,
            };
            session.reset(&model).unwrap();
            let (f1_first, _) = session
                .prefill_sampled(&model, &oracle.prompt, &[], &flash_params)
                .unwrap();
            let (f1, _) = session
                .decode_stochastic_chained(&model, f1_first, 4, &flash_params)
                .unwrap();
            session.reset(&model).unwrap();
            let (f2_first, _) = session
                .prefill_sampled(&model, &oracle.prompt, &[], &flash_params)
                .unwrap();
            let (f2, _) = session
                .decode_stochastic_chained(&model, f2_first, 4, &flash_params)
                .unwrap();
            assert_eq!(
                f1_first, f2_first,
                "{variant} {storage:?} prefill FlashSampling"
            );
            assert_eq!(f1, f2, "{variant} {storage:?} chained FlashSampling");
            assert!((f1_first as usize) < vocab);
            assert_eq!(f1.len(), 4);
            assert!(f1.iter().all(|&t| (t as usize) < vocab));

            // 2d. `min_p` (`T=0.8, min_p=0.05`) chained decode determinism + validity.
            let minp_params = SamplingParams {
                temperature: 0.8,
                top_p: 1.0,
                min_p: 0.05,
                repetition_penalty: 1.0,
                seed: 4242,
                step: 0,
            };
            session.reset(&model).unwrap();
            let (m1_first, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
            let (m1, _) = session
                .decode_stochastic_chained(&model, m1_first.argmax_idx, 4, &minp_params)
                .unwrap();
            session.reset(&model).unwrap();
            let (m2_first, _) = session.prefill_greedy(&model, &oracle.prompt).unwrap();
            let (m2, _) = session
                .decode_stochastic_chained(&model, m2_first.argmax_idx, 4, &minp_params)
                .unwrap();
            assert_eq!(m1, m2, "{variant} {storage:?} chained min_p");
            assert_eq!(m1.len(), 4);
            assert!(m1.iter().all(|&t| (t as usize) < vocab));
        }
    }
}

#[test]
fn mixed_dense_quant_and_tied_separate_paths_match_cpu() {
    use half::bf16;
    use merlin_ops::{QuantMode, QuantSpec, ScaleDtype};
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::HashMap;

    let tmp = std::env::temp_dir().join(format!(
        "merlin_mixed_dense_quant_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let vocab = 32usize;
    let hidden = 128usize;
    let inter = 128usize;
    let hk = 2usize;
    let hv = 4usize;
    let dk = 32usize;
    let dv = 32usize;
    let conv_kernel = 4usize;
    let val_dim = hv * dv;
    let conv_dim = 2 * hk * dk + val_dim;
    let n_q_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = n_q_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let q_proj_dim = q_dim * 2;

    let cfg = serde_json::json!({
        "model_type": "qwen3_5_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": n_q_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": hk,
        "linear_num_value_heads": hv,
        "linear_key_head_dim": dk,
        "linear_value_head_dim": dv,
        "linear_conv_kernel_dim": conv_kernel,
        "tie_word_embeddings": true,
        "attn_output_gate": true,
        "rms_norm_eps": 1e-6,
        "quantization": {
            "mode": "affine",
            "bits": 4,
            "group_size": 64,
            "layers.0.linear_attn.in_proj_z": { "mode": "affine", "bits": 8, "group_size": 64 },
            "layers.0.linear_attn.in_proj_a": false,
            "layers.0.mlp.up_proj": false,
            "layers.1.self_attn.k_proj": false,
            "layers.1.self_attn.v_proj": { "mode": "affine", "bits": 8, "group_size": 64 },
            "layers.1.mlp.gate_proj": { "mode": "mxfp8", "bits": 8, "group_size": 32 },
            "layers.1.mlp.up_proj": { "mode": "mxfp8", "bits": 8, "group_size": 32 }
        }
    });
    std::fs::write(tmp.join("config.json"), cfg.to_string()).unwrap();

    let a4 = QuantSpec {
        mode: QuantMode::Affine,
        bits: 4,
        group_size: 64,
        scale_dtype: ScaleDtype::Bf16,
    };
    let a8 = QuantSpec {
        mode: QuantMode::Affine,
        bits: 8,
        group_size: 64,
        scale_dtype: ScaleDtype::Bf16,
    };
    let mx8 = QuantSpec {
        mode: QuantMode::Mxfp8,
        bits: 8,
        group_size: 32,
        scale_dtype: ScaleDtype::U8,
    };

    struct SynthBuilder {
        seed: u64,
        owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    }

    impl SynthBuilder {
        fn next_u64(&mut self) -> u64 {
            self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn push_bf16(&mut self, key: &str, shape: Vec<usize>, scale: f32, bias: f32) {
            let elems: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(elems * 2);
            for _ in 0..elems {
                let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u - 0.5) * 2.0 * scale + bias;
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            self.owned
                .push((key.to_string(), Dtype::BF16, shape, bytes));
        }

        fn push_quant(&mut self, base: &str, rows: usize, cols: usize, spec: QuantSpec) {
            let w_len = rows * spec.weight_row_bytes(cols);
            let mut w = vec![0u8; w_len];
            for b in &mut w {
                let v = self.next_u64() as u8;
                *b = if spec.mode == QuantMode::Mxfp8 && (v & 0x7F) == 0x7F {
                    v ^ 0x01
                } else {
                    v
                };
            }
            let groups = rows * spec.groups_per_row(cols);
            let (s_dt, s_bytes, b_bytes) = match spec.mode {
                QuantMode::Affine => {
                    let mut s = Vec::with_capacity(groups * 2);
                    let mut b = Vec::with_capacity(groups * 2);
                    let denom = ((1u32 << spec.bits) - 1) as f32;
                    for _ in 0..groups {
                        let u0 = ((self.next_u64() & 0xFFFF) as f32) / 65535.0;
                        let u1 = ((self.next_u64() & 0xFFFF) as f32) / 65535.0;
                        let sc = (0.01 + 0.04 * u0) / (denom / 15.0);
                        let bi = (u1 - 0.5) * 0.08;
                        s.extend_from_slice(&bf16::from_f32(sc).to_le_bytes());
                        b.extend_from_slice(&bf16::from_f32(bi).to_le_bytes());
                    }
                    (Dtype::BF16, s, Some(b))
                }
                QuantMode::Mxfp8 => {
                    let s: Vec<u8> = (0..groups)
                        .map(|_| 118u8 + (self.next_u64() as u8 % 5))
                        .collect();
                    (Dtype::U8, s, None)
                }
                QuantMode::Nvfp4 => unreachable!(),
            };
            self.owned.push((
                format!("language_model.model.{base}.weight"),
                Dtype::U32,
                vec![rows, spec.packed_cols_u32(cols)],
                w,
            ));
            self.owned.push((
                format!("language_model.model.{base}.scales"),
                s_dt,
                vec![rows, spec.groups_per_row(cols)],
                s_bytes,
            ));
            if let Some(b) = b_bytes {
                self.owned.push((
                    format!("language_model.model.{base}.biases"),
                    s_dt,
                    vec![rows, spec.groups_per_row(cols)],
                    b,
                ));
            }
        }
    }

    let mut b = SynthBuilder {
        seed: 1,
        owned: Vec::new(),
    };

    // Tied quantized embed_tokens & norms.
    b.push_quant("embed_tokens", vocab, hidden, a4);
    b.push_bf16("language_model.model.norm.weight", vec![hidden], 0.05, 1.0);

    // Layer 0: linear_attention with mixed in_proj (4-bit, 8-bit, dense BF16, 4-bit) & mixed gate/up.
    b.push_bf16(
        "language_model.model.layers.0.input_layernorm.weight",
        vec![hidden],
        0.05,
        1.0,
    );
    b.push_bf16(
        "language_model.model.layers.0.post_attention_layernorm.weight",
        vec![hidden],
        0.05,
        1.0,
    );
    b.push_quant("layers.0.linear_attn.in_proj_qkv", conv_dim, hidden, a4);
    b.push_quant("layers.0.linear_attn.in_proj_z", val_dim, hidden, a8);
    b.push_bf16(
        "language_model.model.layers.0.linear_attn.in_proj_a.weight",
        vec![hv, hidden],
        0.05,
        0.0,
    );
    b.push_quant("layers.0.linear_attn.in_proj_b", hv, hidden, a4);
    b.push_quant("layers.0.linear_attn.out_proj", hidden, val_dim, a4);
    b.push_bf16(
        "language_model.model.layers.0.linear_attn.conv1d.weight",
        vec![conv_dim, conv_kernel, 1],
        0.1,
        0.0,
    );
    b.push_bf16(
        "language_model.model.layers.0.linear_attn.A_log",
        vec![hv],
        0.2,
        -1.0,
    );
    b.push_bf16(
        "language_model.model.layers.0.linear_attn.dt_bias",
        vec![hv],
        0.1,
        0.0,
    );
    b.push_bf16(
        "language_model.model.layers.0.linear_attn.norm.weight",
        vec![dv],
        0.05,
        1.0,
    );
    b.push_quant("layers.0.mlp.gate_proj", inter, hidden, a4);
    b.push_bf16(
        "language_model.model.layers.0.mlp.up_proj.weight",
        vec![inter, hidden],
        0.05,
        0.0,
    );
    b.push_quant("layers.0.mlp.down_proj", hidden, inter, a4);

    // Layer 1: full_attention with mixed QKV (4-bit, dense BF16, 8-bit) & interleaved MXFP8 gate/up.
    b.push_bf16(
        "language_model.model.layers.1.input_layernorm.weight",
        vec![hidden],
        0.05,
        1.0,
    );
    b.push_bf16(
        "language_model.model.layers.1.post_attention_layernorm.weight",
        vec![hidden],
        0.05,
        1.0,
    );
    b.push_quant("layers.1.self_attn.q_proj", q_proj_dim, hidden, a4);
    b.push_bf16(
        "language_model.model.layers.1.self_attn.k_proj.weight",
        vec![kv_dim, hidden],
        0.05,
        0.0,
    );
    b.push_quant("layers.1.self_attn.v_proj", kv_dim, hidden, a8);
    b.push_quant("layers.1.self_attn.o_proj", hidden, q_dim, a4);
    b.push_bf16(
        "language_model.model.layers.1.self_attn.q_norm.weight",
        vec![head_dim],
        0.05,
        1.0,
    );
    b.push_bf16(
        "language_model.model.layers.1.self_attn.k_norm.weight",
        vec![head_dim],
        0.05,
        1.0,
    );
    b.push_quant("layers.1.mlp.gate_proj", inter, hidden, mx8);
    b.push_quant("layers.1.mlp.up_proj", inter, hidden, mx8);
    b.push_quant("layers.1.mlp.down_proj", hidden, inter, a4);

    let views: HashMap<String, TensorView<'_>> = b
        .owned
        .iter()
        .map(|(k, dt, sh, bytes)| (k.clone(), TensorView::new(*dt, sh.clone(), bytes).unwrap()))
        .collect();
    safetensors::serialize_to_file(&views, None, &tmp.join("model.safetensors")).unwrap();

    let weights = ModelWeights::open(&tmp).unwrap();
    let cpu_model = Qwen35CpuModel::from_weights(&weights).unwrap();
    let mut cpu_cache = cpu_model.make_cache(64).unwrap();
    let backend = CpuRefBackend;
    let prompt = [1u32, 5, 19, 3, 27];
    let cpu_prefill = cpu_model
        .forward(&backend, &prompt, &mut cpu_cache, None)
        .unwrap();
    let mut cur = sample_token(
        &cpu_prefill[(prompt.len() - 1) * vocab..],
        &[],
        &SamplingParams::default(),
    )
    .unwrap();
    let mut cpu_tokens = vec![cur];
    let mut cpu_decode_logits = Vec::new();
    for _ in 0..4 {
        let dl = cpu_model
            .forward(&backend, &[cur], &mut cpu_cache, None)
            .unwrap();
        cur = sample_token(&dl, &[], &SamplingParams::default()).unwrap();
        cpu_tokens.push(cur);
        cpu_decode_logits.push(dl);
    }

    let ctx = Arc::new(MetalContext::new().expect("Metal device required"));
    for storage in [
        WeightStorageMode::SharedSingleSlab,
        WeightStorageMode::PrivateSingleSlab,
    ] {
        let model = Qwen35MetalModel::load_dir(Arc::clone(&ctx), &tmp, storage, false).unwrap();
        assert_eq!(model.weight_precision, WeightPrecision::Quantized);
        assert_eq!(
            model.quant_summary.as_deref(),
            Some("mixed(affine-4bit-g64, affine-8bit-g64, bf16, mxfp8-g32)")
        );
        assert_eq!(
            model.physical_decode_bytes,
            model.full_logit_physical_decode_bytes
        );
        assert!(model.physical_decode_bytes < model.decode_weight_bytes);

        let mut session = model
            .new_session_with_gdn(64, 16, KvPrecision::F32, GdnPrecision::F32)
            .unwrap();
        let (gpu_prefill, _) = session.forward_logits(&model, &prompt).unwrap();
        let mut max_kl = 0.0f64;
        for pos in 0..prompt.len() {
            max_kl = max_kl.max(kl_nats(
                &cpu_prefill[pos * vocab..(pos + 1) * vocab],
                &gpu_prefill[pos * vocab..(pos + 1) * vocab],
            ));
        }
        let mut gcur = sample_token(
            &gpu_prefill[(prompt.len() - 1) * vocab..],
            &[],
            &SamplingParams::default(),
        )
        .unwrap();
        for expected in &cpu_decode_logits {
            let (dl, _) = session.forward_logits(&model, &[gcur]).unwrap();
            max_kl = max_kl.max(kl_nats(expected, &dl));
            gcur = sample_token(&dl, &[], &SamplingParams::default()).unwrap();
        }
        assert!(
            max_kl < 1e-4,
            "mixed dense+quant {storage:?} max_kl={max_kl} >= 1e-4"
        );

        session.reset(&model).unwrap();
        let (first, _) = session.prefill_greedy(&model, &prompt).unwrap();
        let (chain, _) = session
            .decode_greedy_chained(&model, first.argmax_idx, 4)
            .unwrap();
        let mut got = vec![first.argmax_idx];
        got.extend_from_slice(&chain);
        assert_eq!(got, cpu_tokens, "mixed dense+quant {storage:?} chained");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
