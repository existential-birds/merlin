//! Proptest algebraic invariants for `merlin-ops` (0% GPU):
//! 1. `gated_delta_chunked == token_by_token(gated_delta_recurrence)`
//! 2. `causal_conv1d_silu` chunked prefill == token-by-token streaming updates
//! 3. `gqa_sdpa` chunked prefill == token-by-token incremental KV cache append + attend
//! 4. Hybrid cache snapshot + speculative rollback == untouched cache (bitwise)
//! 5. Philox-4x32-10 sampling determinism, `T=0` greedy == argmax, and `min_p` filtering

use half::bf16;
use merlin_ops::cache::{GdnLayerState, HybridCache, KvLayerState, LayerCache};
use merlin_ops::{
    CpuRefBackend, KernelBackend, SamplingParams, attention_residual, bank_mix, causal_conv1d_silu,
    dynamic_short_conv1d, gated_delta_chunked, gated_delta_recurrence, gqa_sdpa, inkling2_sdpa,
    l2_qk_norm, message_controller, moe_route_sigmoid_topk, philox_uniform_f32, rmsnorm_no_weight,
    sample_token, short_conv1d, softcapped_swiglu,
};
use proptest::prelude::*;

fn vec_f32(len: usize, scale: f32) -> impl Strategy<Value = Vec<f32>> {
    proptest::collection::vec((-100i32..=100i32).prop_map(move |x| x as f32 * scale), len)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn gated_delta_chunked_matches_token_by_token(
        seq_len in 1usize..=20,
        chunk_size in 1usize..=8,
        seed in 0u64..10_000,
    ) {
        let hk = 2;
        let hv = 4;
        let dk = 8;
        let dv = 8;

        // Deterministic pseudo-random inputs derived from seed.
        let mut s = seed.wrapping_add(1);
        let mut next_f32 = |scale: f32| -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((s >> 33) as i32 % 2001 - 1000) as f32 / 1000.0;
            v * scale
        };

        let mut q: Vec<f32> = (0..seq_len * hk * dk).map(|_| next_f32(1.0)).collect();
        let mut k: Vec<f32> = (0..seq_len * hk * dk).map(|_| next_f32(1.0)).collect();
        l2_qk_norm(&mut q, &mut k, seq_len * hk, dk, 1e-6).unwrap();

        let v: Vec<f32> = (0..seq_len * hv * dv).map(|_| next_f32(0.5)).collect();
        let a: Vec<f32> = (0..seq_len * hv).map(|_| next_f32(1.5)).collect();
        let b: Vec<f32> = (0..seq_len * hv).map(|_| next_f32(2.0)).collect();
        let a_log: Vec<f32> = (0..hv).map(|_| next_f32(1.0) - 0.5).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|_| next_f32(0.5)).collect();
        let init_state: Vec<f32> = (0..hv * dv * dk).map(|_| next_f32(0.2)).collect();

        // Reference 1: token-by-token step-by-step recurrence.
        let mut state_tok = init_state.clone();
        let mut out_tok = vec![0.0f32; seq_len * hv * dv];
        for t in 0..seq_len {
            let mut step_out = vec![0.0f32; hv * dv];
            gated_delta_recurrence(
                &q[t * hk * dk..(t + 1) * hk * dk],
                &k[t * hk * dk..(t + 1) * hk * dk],
                &v[t * hv * dv..(t + 1) * hv * dv],
                &a[t * hv..(t + 1) * hv],
                &b[t * hv..(t + 1) * hv],
                &a_log,
                &dt_bias,
                &mut state_tok,
                1,
                hk,
                hv,
                dk,
                dv,
                &mut step_out,
            ).unwrap();
            out_tok[t * hv * dv..(t + 1) * hv * dv].copy_from_slice(&step_out);
        }

        // Reference 2: single multi-token recurrence call.
        let mut state_seq = init_state.clone();
        let mut out_seq = vec![0.0f32; seq_len * hv * dv];
        gated_delta_recurrence(
            &q, &k, &v, &a, &b, &a_log, &dt_bias, &mut state_seq,
            seq_len, hk, hv, dk, dv, &mut out_seq,
        ).unwrap();

        // Candidate: chunked WY parallel prefill.
        let mut state_chunk = init_state;
        let mut out_chunk = vec![0.0f32; seq_len * hv * dv];
        gated_delta_chunked(
            &q, &k, &v, &a, &b, &a_log, &dt_bias, &mut state_chunk,
            seq_len, hk, hv, dk, dv, chunk_size, &mut out_chunk,
        ).unwrap();

        let err_seq_y = max_abs_diff(&out_tok, &out_seq);
        let err_seq_s = max_abs_diff(&state_tok, &state_seq);
        let err_chunk_y = max_abs_diff(&out_tok, &out_chunk);
        let err_chunk_s = max_abs_diff(&state_tok, &state_chunk);

        prop_assert!(err_seq_y < 1e-5, "seq y diff {err_seq_y}");
        prop_assert!(err_seq_s < 1e-5, "seq state diff {err_seq_s}");
        prop_assert!(err_chunk_y < 1e-4, "chunked y diff {err_chunk_y}");
        prop_assert!(err_chunk_s < 1e-4, "chunked state diff {err_chunk_s}");
    }

    #[test]
    fn causal_conv1d_chunked_equals_streaming_token_by_token(
        seq_len in 1usize..=16,
        split in 0usize..=16,
        seed in 0u64..10_000,
    ) {
        let conv_dim = 12;
        let kernel = 4;
        let split = split.min(seq_len);

        let mut s = seed.wrapping_add(7);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as i32 % 200) - 100) as f32 * 0.01
        };

        let x: Vec<f32> = (0..seq_len * conv_dim).map(|_| next_f32()).collect();
        let w: Vec<f32> = (0..conv_dim * kernel).map(|_| next_f32()).collect();
        let init_state: Vec<f32> = (0..(kernel - 1) * conv_dim).map(|_| next_f32()).collect();

        // Full sequence at once.
        let mut state_full = init_state.clone();
        let mut out_full = vec![0.0f32; seq_len * conv_dim];
        causal_conv1d_silu(&x, &mut state_full, &w, seq_len, conv_dim, kernel, &mut out_full).unwrap();

        // Split into [0..split] followed by token-by-token for [split..seq_len].
        let mut state_stream = init_state;
        let mut out_stream = vec![0.0f32; seq_len * conv_dim];
        if split > 0 {
            causal_conv1d_silu(
                &x[..split * conv_dim],
                &mut state_stream,
                &w,
                split,
                conv_dim,
                kernel,
                &mut out_stream[..split * conv_dim],
            ).unwrap();
        }
        for t in split..seq_len {
            causal_conv1d_silu(
                &x[t * conv_dim..(t + 1) * conv_dim],
                &mut state_stream,
                &w,
                1,
                conv_dim,
                kernel,
                &mut out_stream[t * conv_dim..(t + 1) * conv_dim],
            ).unwrap();
        }

        prop_assert_eq!(out_full, out_stream);
        prop_assert_eq!(state_full, state_stream);
    }

    #[test]
    fn gqa_sdpa_prefill_equals_incremental_decode(
        seq_len in 1usize..=12,
        seed in 0u64..10_000,
    ) {
        let num_q_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 16;
        let max_seq = 16;
        let scale = (head_dim as f32).powf(-0.5);

        let mut s = seed.wrapping_add(13);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(3);
            (((s >> 33) as i32 % 200) - 100) as f32 * 0.02
        };

        let q: Vec<f32> = (0..seq_len * num_q_heads * head_dim).map(|_| next_f32()).collect();
        let k: Vec<f32> = (0..seq_len * num_kv_heads * head_dim).map(|_| next_f32()).collect();
        let v: Vec<f32> = (0..seq_len * num_kv_heads * head_dim).map(|_| next_f32()).collect();

        // Prefill all at once.
        let mut kv_prefill = KvLayerState::new(num_kv_heads, max_seq, head_dim);
        kv_prefill.append(&k, &v, seq_len).unwrap();
        let mut out_prefill = vec![0.0f32; q.len()];
        gqa_sdpa(
            &q, &kv_prefill.k, &kv_prefill.v, seq_len, kv_prefill.seq_len, max_seq,
            num_q_heads, num_kv_heads, head_dim, scale, 0, &mut out_prefill,
        ).unwrap();

        // Incremental token-by-token append + decode.
        let mut kv_inc = KvLayerState::new(num_kv_heads, max_seq, head_dim);
        let mut out_inc = vec![0.0f32; q.len()];
        for t in 0..seq_len {
            let kv_stride_t = num_kv_heads * head_dim;
            let q_stride_t = num_q_heads * head_dim;
            kv_inc.append(
                &k[t * kv_stride_t..(t + 1) * kv_stride_t],
                &v[t * kv_stride_t..(t + 1) * kv_stride_t],
                1,
            ).unwrap();
            gqa_sdpa(
                &q[t * q_stride_t..(t + 1) * q_stride_t],
                &kv_inc.k, &kv_inc.v, 1, kv_inc.seq_len, max_seq,
                num_q_heads, num_kv_heads, head_dim, scale, t,
                &mut out_inc[t * q_stride_t..(t + 1) * q_stride_t],
            ).unwrap();
        }

        prop_assert!(max_abs_diff(&out_prefill, &out_inc) < 1e-6);
    }

    #[test]
    fn hybrid_cache_rollback_equals_untouched(
        draft_steps in 1usize..=5,
        final_steps in 1usize..=4,
        seed in 0u64..10_000,
    ) {
        let mut s = seed.wrapping_add(29);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(5);
            (((s >> 33) as i32 % 200) - 100) as f32 * 0.01
        };

        let make_cache = || HybridCache::new(vec![
            LayerCache::Linear(GdnLayerState::new(16, 4, 2, 4, 4)),
            LayerCache::Full(KvLayerState::new(2, 32, 8)),
        ]);

        let mut cache_untouched = make_cache();
        let mut cache_rolled = make_cache();

        // Snapshot before speculative draft.
        let snap = cache_rolled.snapshot();

        // Advance rolled cache by `draft_steps` bogus tokens.
        let conv_w: Vec<f32> = (0..16 * 4).map(|_| next_f32()).collect();
        for _ in 0..draft_steps {
            let x: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            let mut out = vec![0.0f32; 16];
            if let LayerCache::Linear(gdn) = &mut cache_rolled.layers[0] {
                causal_conv1d_silu(&x, &mut gdn.conv_state, &conv_w, 1, 16, 4, &mut out).unwrap();
                for v in &mut gdn.recurrent {
                    *v += 0.123;
                }
            }
            let k: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            let v: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            if let LayerCache::Full(kv) = &mut cache_rolled.layers[1] {
                kv.append(&k, &v, 1).unwrap();
            }
            cache_rolled.position += 1;
        }

        // Rollback!
        cache_rolled.restore(&snap).unwrap();

        // Advance both caches identically by `final_steps` and compare outputs + active states.
        for _ in 0..final_steps {
            let x: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            let k: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            let v: Vec<f32> = (0..16).map(|_| next_f32()).collect();
            let mut o1 = vec![0.0f32; 16];
            let mut o2 = vec![0.0f32; 16];
            if let (LayerCache::Linear(g1), LayerCache::Linear(g2)) =
                (&mut cache_untouched.layers[0], &mut cache_rolled.layers[0])
            {
                causal_conv1d_silu(&x, &mut g1.conv_state, &conv_w, 1, 16, 4, &mut o1).unwrap();
                causal_conv1d_silu(&x, &mut g2.conv_state, &conv_w, 1, 16, 4, &mut o2).unwrap();
                prop_assert_eq!(o1, o2);
                prop_assert_eq!(&g1.conv_state, &g2.conv_state);
                prop_assert_eq!(&g1.recurrent, &g2.recurrent);
            }
            if let (LayerCache::Full(kv1), LayerCache::Full(kv2)) =
                (&mut cache_untouched.layers[1], &mut cache_rolled.layers[1])
            {
                kv1.append(&k, &v, 1).unwrap();
                kv2.append(&k, &v, 1).unwrap();
                prop_assert_eq!(kv1.seq_len, kv2.seq_len);
                let q: Vec<f32> = (0..32).map(|_| next_f32()).collect();
                let mut a1 = vec![0.0f32; 32];
                let mut a2 = vec![0.0f32; 32];
                gqa_sdpa(&q, &kv1.k, &kv1.v, 1, kv1.seq_len, 32, 4, 2, 8, 0.25, kv1.seq_len - 1, &mut a1).unwrap();
                gqa_sdpa(&q, &kv2.k, &kv2.v, 1, kv2.seq_len, 32, 4, 2, 8, 0.25, kv2.seq_len - 1, &mut a2).unwrap();
                prop_assert_eq!(a1, a2);
            }
            cache_untouched.position += 1;
            cache_rolled.position += 1;
        }
        prop_assert_eq!(cache_untouched.position, cache_rolled.position);
    }

    #[test]
    fn philox_sampler_greedy_and_min_p_invariants(
        logits in vec_f32(64, 0.1),
        seed in 0u64..1000,
        step in 0u64..100,
    ) {
        let backend = CpuRefBackend;
        let greedy = backend.philox_sample(&logits, &[], &SamplingParams::default()).unwrap();
        let expected_argmax = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        prop_assert_eq!(greedy, expected_argmax);

        let u = philox_uniform_f32(seed, step);
        prop_assert!(u > 0.0 && u < 1.0);

        // With min_p = 0.9999, only tokens essentially tied with the argmax survive.
        let tight = SamplingParams {
            temperature: 0.9,
            top_p: 1.0,
            min_p: 0.9999,
            repetition_penalty: 1.0,
            seed,
            step,
        };
        let tok1 = sample_token(&logits, &[], &tight).unwrap();
        let tok2 = sample_token(&logits, &[], &tight).unwrap();
        prop_assert_eq!(tok1, tok2);
        let peak = logits[expected_argmax as usize];
        prop_assert!(peak - logits[tok1 as usize] < 1e-3);
    }

    #[test]
    fn inkling2_moe_routing_permutation_and_tie_invariants(
        seed in 0u64..10_000,
        top_k in 1usize..=6,
    ) {
        let num_experts = 16usize;
        let hidden = 12usize;
        let route_scale = 8.0f32;
        let mut s = seed.wrapping_add(101);
        let mut next_f32 = |scale: f32| -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((s >> 33) as i32 % 2001) - 1000) as f32 / 1000.0) * scale
        };

        let x: Vec<f32> = (0..hidden).map(|_| next_f32(1.0)).collect();
        let gw: Vec<bf16> = (0..num_experts * hidden)
            .map(|_| bf16::from_f32(next_f32(0.5)))
            .collect();
        // Distinct biases ensure strict total order so permutation mapping is unique.
        let bias: Vec<f32> = (0..num_experts)
            .map(|e| next_f32(0.2) + (e as f32) * 1e-3)
            .collect();

        let mut idx0 = vec![0u32; top_k];
        let mut w0 = vec![0.0f32; top_k];
        moe_route_sigmoid_topk(
            &x, &gw, &bias, 1, hidden, num_experts, top_k, route_scale, &mut idx0, &mut w0,
        ).unwrap();

        // Conservation: weights are strictly positive and sum to route_scale.
        let w_sum: f64 = w0.iter().map(|&v| v as f64).sum();
        prop_assert!((w_sum - route_scale as f64).abs() < 1e-4, "w_sum={w_sum}");
        prop_assert!(w0.iter().all(|&v| v > 0.0));

        // Build deterministic permutation of experts.
        let mut perm: Vec<usize> = (0..num_experts).collect();
        for i in (1..num_experts).rev() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (s >> 33) as usize % (i + 1);
            perm.swap(i, j);
        }
        let mut gw_p = vec![bf16::ZERO; num_experts * hidden];
        let mut bias_p = vec![0.0f32; num_experts];
        for (new_e, &old_e) in perm.iter().enumerate() {
            gw_p[new_e * hidden..(new_e + 1) * hidden]
                .copy_from_slice(&gw[old_e * hidden..(old_e + 1) * hidden]);
            bias_p[new_e] = bias[old_e];
        }

        let mut idx1 = vec![0u32; top_k];
        let mut w1 = vec![0.0f32; top_k];
        moe_route_sigmoid_topk(
            &x, &gw_p, &bias_p, 1, hidden, num_experts, top_k, route_scale, &mut idx1, &mut w1,
        ).unwrap();

        // Permuted selected experts map back to the exact same original experts & weights!
        for k in 0..top_k {
            prop_assert_eq!(perm[idx1[k] as usize] as u32, idx0[k]);
            prop_assert!((w1[k] - w0[k]).abs() < 1e-6);
        }

        // Exact tie-breaking: identical weights + zero bias => smallest indices [0, 1, ..., top_k - 1].
        let zero_gw = vec![bf16::ZERO; num_experts * hidden];
        let zero_bias = vec![0.0f32; num_experts];
        let mut tie_idx = vec![0u32; top_k];
        let mut tie_w = vec![0.0f32; top_k];
        moe_route_sigmoid_topk(
            &x, &zero_gw, &zero_bias, 1, hidden, num_experts, top_k, route_scale, &mut tie_idx, &mut tie_w,
        ).unwrap();
        let expected_tie: Vec<u32> = (0..top_k as u32).collect();
        prop_assert_eq!(tie_idx, expected_tie);
    }

    #[test]
    fn inkling2_bank_mixing_and_attn_res_conservation_invariants(
        num_states in 2usize..=5,
        seed in 0u64..10_000,
    ) {
        let hidden = 16usize;
        let num_queries = 3usize;
        let mut s = seed.wrapping_add(211);
        let mut next_f32 = |scale: f32| -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((((s >> 33) as i32 % 2001) - 1000) as f32 / 1000.0) * scale
        };

        // 1. Constant-state preservation: AttnRes([v, v, ..., v], Q, normalize=true) == RMSNorm_0(v).
        let v: Vec<f32> = (0..hidden).map(|_| next_f32(1.5) + 0.05).collect();
        let query: Vec<f32> = (0..num_queries * hidden).map(|_| next_f32(1.0)).collect();
        let state_refs: Vec<&[f32]> = vec![v.as_slice(); num_states];
        let mut ar_out = vec![0.0f32; num_queries * hidden];
        attention_residual(&state_refs, &query, 1, num_queries, hidden, true, &mut ar_out).unwrap();

        let mut expected_norm = vec![0.0f32; hidden];
        rmsnorm_no_weight(&v, 1, hidden, 1e-6, &mut expected_norm).unwrap();
        for q in 0..num_queries {
            let row = &ar_out[q * hidden..(q + 1) * hidden];
            prop_assert!(max_abs_diff(row, &expected_norm) < 1e-5);
        }

        // 2. Bank mixing linearity when bank is scaled by constant c:
        //    Wait: bank_mix softmax uses bank as keys too; for zero query, weights are uniform 1/S,
        //    so bank_mix(bank, 0) == mean(bank) exactly!
        let bank: Vec<f32> = (0..num_states * hidden).map(|_| next_f32(1.0)).collect();
        let zero_q = vec![0.0f32; 4 * hidden];
        let mut msg_out = vec![0.0f32; 4 * hidden];
        bank_mix(&bank, &zero_q, 1, num_states, 4, hidden, &mut msg_out).unwrap();
        for d in 0..hidden {
            let mean = (0..num_states).map(|st| bank[st * hidden + d] as f64).sum::<f64>()
                / (num_states as f64);
            for m in 0..4 {
                prop_assert!((msg_out[m * hidden + d] as f64 - mean).abs() < 1e-5);
            }
        }

        // 3. MessageController zero-weight identity: when forget_w = 0 and gain_w = 0, out == x.
        let msg: Vec<f32> = (0..hidden).map(|_| next_f32(1.0)).collect();
        let down_w: Vec<bf16> = (0..4 * 2 * hidden).map(|_| bf16::from_f32(next_f32(0.5))).collect();
        let zero_fg = vec![bf16::ZERO; hidden * 4];
        let mut ctrl_out = vec![0.0f32; hidden];
        message_controller(&v, &msg, &down_w, &zero_fg, &zero_fg, 1, hidden, 4, 1e-6, &mut ctrl_out).unwrap();
        prop_assert!(max_abs_diff(&ctrl_out, &v) < 1e-6);

        // 4. SoftcappedSwiGLU hard bound: |out| <= gate_cap * up_cap.
        let gate_in: Vec<f32> = (0..hidden).map(|_| next_f32(100.0)).collect();
        let up_in: Vec<f32> = (0..hidden).map(|_| next_f32(100.0)).collect();
        let mut sw_out = vec![0.0f32; hidden];
        softcapped_swiglu(&up_in, &gate_in, 4.0, 25.0, &mut sw_out).unwrap();
        prop_assert!(sw_out.iter().all(|&y| y.is_finite() && y.abs() <= 100.0 + 1e-5));
    }

    #[test]
    fn inkling2_static_and_dynamic_sconv_prefill_equals_streaming(
        seq_len in 1usize..=16,
        split in 0usize..=16,
        seed in 0u64..10_000,
    ) {
        let num_heads = 2usize;
        let head_dim = 6usize;
        let channels = num_heads * head_dim;
        let kernel = 4usize;
        let split = split.min(seq_len);

        let mut s = seed.wrapping_add(307);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(11);
            (((s >> 33) as i32 % 200) - 100) as f32 * 0.01
        };

        let x: Vec<f32> = (0..seq_len * channels).map(|_| next_f32()).collect();
        let res: Vec<f32> = (0..seq_len * channels).map(|_| next_f32()).collect();
        let w_static_sconv: Vec<f32> = (0..channels * kernel).map(|_| next_f32()).collect();
        let init_state: Vec<f32> = (0..(kernel - 1) * channels).map(|_| next_f32()).collect();

        // Static ShortConvolution chunked == streaming.
        let mut st_full = init_state.clone();
        let mut out_full = vec![0.0f32; seq_len * channels];
        short_conv1d(&x, &mut st_full, &w_static_sconv, Some(&res), seq_len, channels, kernel, &mut out_full).unwrap();

        let mut st_inc = init_state.clone();
        let mut out_inc = vec![0.0f32; seq_len * channels];
        if split > 0 {
            short_conv1d(
                &x[..split * channels],
                &mut st_inc,
                &w_static_sconv,
                Some(&res[..split * channels]),
                split,
                channels,
                kernel,
                &mut out_inc[..split * channels],
            ).unwrap();
        }
        for t in split..seq_len {
            short_conv1d(
                &x[t * channels..(t + 1) * channels],
                &mut st_inc,
                &w_static_sconv,
                Some(&res[t * channels..(t + 1) * channels]),
                1,
                channels,
                kernel,
                &mut out_inc[t * channels..(t + 1) * channels],
            ).unwrap();
        }
        prop_assert_eq!(out_full, out_inc);
        prop_assert_eq!(st_full, st_inc);

        // DynamicShortConvolution chunked == streaming.
        let w_dyn_stat: Vec<f32> = (0..kernel * channels).map(|_| next_f32()).collect();
        let dyn_w: Vec<f32> = (0..seq_len * num_heads * kernel).map(|_| next_f32()).collect();
        let mut dst_full = init_state.clone();
        let mut dout_full = vec![0.0f32; seq_len * channels];
        dynamic_short_conv1d(
            &x, &dyn_w, &mut dst_full, &w_dyn_stat, seq_len, num_heads, head_dim, kernel, &mut dout_full,
        ).unwrap();

        let mut dst_inc = init_state;
        let mut dout_inc = vec![0.0f32; seq_len * channels];
        if split > 0 {
            dynamic_short_conv1d(
                &x[..split * channels],
                &dyn_w[..split * num_heads * kernel],
                &mut dst_inc,
                &w_dyn_stat,
                split,
                num_heads,
                head_dim,
                kernel,
                &mut dout_inc[..split * channels],
            ).unwrap();
        }
        for t in split..seq_len {
            dynamic_short_conv1d(
                &x[t * channels..(t + 1) * channels],
                &dyn_w[t * num_heads * kernel..(t + 1) * num_heads * kernel],
                &mut dst_inc,
                &w_dyn_stat,
                1,
                num_heads,
                head_dim,
                kernel,
                &mut dout_inc[t * channels..(t + 1) * channels],
            ).unwrap();
        }
        prop_assert_eq!(dout_full, dout_inc);
        prop_assert_eq!(dst_full, dst_inc);
    }

    #[test]
    fn inkling2_sdpa_prefill_equals_incremental_sliding_and_full(
        seq_len in 1usize..=14,
        sliding_window in prop_oneof![Just(0usize), Just(4usize)],
        seed in 0u64..10_000,
    ) {
        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let head_dim = 16usize;
        let d_rel = 4usize;
        let rel_extent = 6usize;
        let max_seq = 20usize;
        let scale = (head_dim as f32).powf(-0.5);

        let mut s = seed.wrapping_add(409);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(17);
            (((s >> 33) as i32 % 200) - 100) as f32 * 0.02
        };

        let q: Vec<f32> = (0..seq_len * num_q_heads * head_dim).map(|_| next_f32()).collect();
        let k: Vec<f32> = (0..seq_len * num_kv_heads * head_dim).map(|_| next_f32()).collect();
        let v: Vec<f32> = (0..seq_len * num_kv_heads * head_dim).map(|_| next_f32()).collect();
        let r: Vec<f32> = (0..seq_len * num_q_heads * d_rel).map(|_| next_f32()).collect();
        let rel_proj: Vec<f32> = (0..d_rel * rel_extent).map(|_| next_f32()).collect();
        let sinks: Vec<f32> = (0..seq_len * num_q_heads).map(|_| next_f32()).collect();

        let mut kv_prefill = KvLayerState::new(num_kv_heads, max_seq, head_dim);
        kv_prefill.append(&k, &v, seq_len).unwrap();
        let mut out_prefill = vec![0.0f32; q.len()];
        inkling2_sdpa(
            &q, &kv_prefill.k, &kv_prefill.v, &r, &rel_proj, &sinks,
            seq_len, kv_prefill.seq_len, max_seq,
            num_q_heads, num_kv_heads, head_dim, d_rel, rel_extent, sliding_window, scale, 0,
            &mut out_prefill,
        ).unwrap();

        let mut kv_inc = KvLayerState::new(num_kv_heads, max_seq, head_dim);
        let mut out_inc = vec![0.0f32; q.len()];
        let kv_stride_t = num_kv_heads * head_dim;
        let q_stride_t = num_q_heads * head_dim;
        let r_stride_t = num_q_heads * d_rel;
        for t in 0..seq_len {
            kv_inc.append(
                &k[t * kv_stride_t..(t + 1) * kv_stride_t],
                &v[t * kv_stride_t..(t + 1) * kv_stride_t],
                1,
            ).unwrap();
            inkling2_sdpa(
                &q[t * q_stride_t..(t + 1) * q_stride_t],
                &kv_inc.k, &kv_inc.v,
                &r[t * r_stride_t..(t + 1) * r_stride_t],
                &rel_proj,
                &sinks[t * num_q_heads..(t + 1) * num_q_heads],
                1, kv_inc.seq_len, max_seq,
                num_q_heads, num_kv_heads, head_dim, d_rel, rel_extent, sliding_window, scale, t,
                &mut out_inc[t * q_stride_t..(t + 1) * q_stride_t],
            ).unwrap();
        }

        prop_assert!(max_abs_diff(&out_prefill, &out_inc) < 1e-6);
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
