---
name: first-principles-modeling
description: Use when a systems or ML performance bottleneck resists standard profiling, hardware or cache behavior looks paradoxical, or conventional performance folklore needs empirical testing.
---

# First-Principles Bottleneck Modeling

## Overview

Diagnose stubborn systems or ML bottlenecks using plain mathematical bounds (roofline, entropy, cache capacity, operator algebra) and controlled A/B ablations—never metaphorical scout theater or rebranded textbook math.

**Violating the letter of these rules is violating their spirit.**

## When to Use

- Micro-optimizations plateau well below hardware or information-theoretic ceilings
- Cache, memory-hierarchy, scaling, or precision behavior looks non-linear
- Inherited hardware folklore ("X is always faster") has never been measured on the target machine
- Fidelity vs. speed trade-offs need an explicit quantitative gate

**Do NOT use when:**
- A profiler already points to an obvious bug, spill, or missing vectorization
- A planned high-leverage roadmap milestone (e.g., 4-bit quantization or an unbuilt stub in `PLAN.md`) is still unimplemented—ship the known win first instead of modeling speculative detours

## Mandatory Plain-Name Translation Rule

If an idea starts as an analogy from another field (optics, acoustics, fluids, rockets, databases), **strip the metaphor immediately before launching any scout, experiment, or write-up:**

| Metaphor / Buzzword (BANNED) | Plain Standard Name (USE THIS) | Check Prior Art Under |
|---|---|---|
| Wave optics / laser cavity modes | Low-rank SVD / PCA, spectral energy | SVD, PCA, low-rank projection |
| Video background subtraction | Per-channel mean centering | Mean-centering, NOVA-KV, KIVI |
| Fluid cavitation / impedance | Cache capacity cliff, pipeline bubble | Roofline, working-set residency |
| Rocket multi-stage staging | Coarse-to-fine pruning / filtering | LEMP, FEXIPRO, residual certificates |
| Audio companding / block exponent | Non-uniform scalar quant / block float | Bennett quantization, NF4, OCP MXFP |

If an analogy does not compile to a standard mathematical expression and a prior-art check under its plain name, discard it.

## Four Core Quantitative Models

Pick **one** model per bottleneck. Never stack unattributed changes.

| Model | Core Question | Exact Observable / Bound | Engineering Lever |
|---|---|---|---|
| **1. Roofline & Arithmetic Ceilings** | Are we DRAM-BW, FMA, or non-FMA ALU bound? Does a speedup obey physics? | $T \ge \max(B / \text{BW}_{\text{phys}},\; O_{\text{fma}} / R_{\text{fma}},\; O_{\text{int}} / R_{\text{int}})$; compression speedup $\le b_{\text{orig}} / b_{\text{new}}$ | Cut bytes moved; avoid integer-heavy decoders on low non-FMA ALU chips; flag impossible speedups as bugs |
| **2. Information & Error Bounds** | What is the entropy floor and end-to-end fidelity cost? | $H(\text{weights})$; worst-row rel $L_2$; $D_{\mathrm{KL}}(P_{\text{ref}} \| P_{\text{cand}})$ on real data | Entropy-matched fixed-width layouts; KL-gated precision changes |
| **3. Cache & Memory Hierarchy** | Where does working set $W$ cross cache capacity $C$ or double in OS RAM? | $W$ vs. $C_{\text{L2}}, C_{\text{SLC}}$; ring buffer $\ge 4\times C_{\text{SLC}}$; `phys_footprint` | Keep hot state $< C_{\text{SLC}}$; bypass OS page-cache doubling; pipeline host-device gaps |
| **4. Operator Algebra & Dualities** | Which ops fold statically or admit an exact streaming/chunked dual? | Load-time fold $(A \circ B)(x) = A'(x)$; $\Phi_{\text{chunk}} \equiv \Phi_{\text{stream}}$ | Load-time weight/norm folding; fused kernels; property-tested duals |

## Pre-Experiment Gate

Fill all four lines before writing benchmark or kernel code:

```
Modeling Gate:
- [ ] 1. Roadmap Link  — Name the blocking milestone or gate (confirm no larger planned stub is skipped)
- [ ] 2. Plain Name    — Standard CS/ML/math term + known prior art checked
- [ ] 3. Bound & Bet   — Exact byte/cycle/error equation + explicit kill-criterion
- [ ] 4. Controlled A/B — Single-variable test in repo code on real target data
```

## Common Mistakes & Red Flags

| Rationalization | Reality & Fix |
|---|---|
| "An optics/rocket scout might spark creative ideas" | Metaphorical scouts rebrand standard math, obscure prior art, and burn time off-roadmap. Use plain names and literature search. |
| "Let's explore KV compression before finishing our 4-bit stub" | Unbuilt 3×–4× roadmap milestones beat speculative 10% side-quests. Ship the blocking milestone first. |
| "Microbenchmark beat `b_orig / b_new`, must be cache magic!" | Speedup $> b_{\text{orig}} / b_{\text{new}}$ indicates DCE, cache residency, compression, or a weak baseline—audit immediately. |

**Red Flags — STOP and rewrite:**
- Scout roles or section titles named after physics/alchemy/biology metaphors
- Any equation presented without checking its plain-name textbook/paper equivalent
- Exploratory modeling launched while an unimplemented core roadmap stub sits idle
