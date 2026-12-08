---
name: cross-pollination-synthesis
description: Use when multiple optimization tracks or experimental findings need conflict checking, combination analysis, error-budget arbitration, or cross-architecture generality validation.
---

# Cross-Pollination & Conflict Synthesis

## Overview

Combine and arbitrate multiple engineering tracks without double-counting gains, blowing error budgets, or building speculative synergy maps over unshipped code.

**Violating the letter of these rules is violating their spirit.**
**Core rule:** Never stack uncommitted scratch ideas on paper; arbitrate shared hardware limits, stacked error budgets, and cross-architecture generality strictly on real, repo-backed mechanisms.

## When to Use

- Two or more **implemented** (or concretely scoped on-roadmap) optimization tracks may interact
- Stacking multiple approximations (quantization, pruning, reduced-precision state) risks compounding error
- Checking whether an optimization discovered on one model generalizes across model families
- Deciding which single highest-leverage mechanism to build next on the active roadmap

**Do NOT use for:**
- Combining throwaway `/tmp` microbenchmarks or unimplemented brainstorm ideas into speculative diagrams
- Single-hypothesis debugging or when an obvious unbuilt milestone (`PLAN.md`) already dictates the next step

## Hard Pre-Gate: Code-First Eligibility

Before running synthesis, filter every candidate through this gate:
1. **Committed Code Only for Stacking:** Only mechanisms backed by reproducible code and tests in the repo may enter a combined performance projection or architecture stack.
2. **Discard Scratch Numbers:** Any uncommitted `/tmp` benchmark is rejected (`Unreproducible`)—either promote it to repo code or drop it.
3. **Roadmap Priority Check:** If combining minor ideas competes with shipping a larger unbuilt roadmap milestone (e.g., 4-bit weights or an HTTP server), stop synthesis and ship the milestone.

## Four Compact Synthesis Checks

Run these in a single focused analyst pass (no multi-agent ceremony unless tracks span disjoint subsystems):

| Check | Question Answered | Required Output |
|---|---|---|
| **1. Plain-Name & Prior-Art Dedup** | Are two "different" tracks actually the same standard technique under different labels? | Collapsed list in plain CS/ML terminology with explicit prior-art citations |
| **2. Shared-Resource Conflict Audit** | Do Track A and Track B fight over the same DRAM BW, SLC/L3 cache, or non-FMA ALU budget? | Joint byte/cache/ALU budget (never add isolated `%` gains linearly!) |
| **3. Stacked Error-Budget Gate** | Do combined approximations stay below the system invariant (e.g., `KL < 1e-4` nats)? | Explicit quality tier (`Lossless-Tier` vs. `Lossy`) + joint end-to-end test requirement |
| **4. Cross-Architecture Generality** | Does this hold across models, or exploit one checkpoint's quirk? | Tag each item: `Universal`, `Regime-Bounded (state threshold)`, or `Specimen-Specific (auto-detect guard)` |

### Targeted Dead-End Repurposing (Optional)

When a mechanism fails a strict fidelity gate (e.g., too lossy for exact decode), check once whether it cleanly fits an **existing** roadmap role (e.g., approximate speculative drafter behind an exact verifier). If not, log the failure with exact numbers and move on—do not invent new milestones to rescue sunk cost.

## Output Format (Concise Decision Table)

Prefer a short decision table in the active PR, plan, or `docs/JOURNAL.md` over maintaining a separate speculative `docs/RESEARCH_MAP.md`:

| Mechanism (Plain Name + Prior Art) | Code Status | Resource / Error Conflict | Generality Tag | Action (Ship / Defer / Drop) |
|---|---|---|---|---|
| `<name>` | In repo (`path`) / Stub | `<shared limit or tier>` | `Universal` / `Regime (threshold)` / `Specimen` | `<concrete next step>` |

## Common Mistakes & Red Flags

| Rationalization | Reality & Fix |
|---|---|
| "Track A (+30%) + Track B (+25%) = +55% combined" | Gains on the same bottleneck overlap or contend. Compute joint byte/cycle/cache budgets and measure together. |
| "Build a full `RESEARCH_MAP.md` combining our `/tmp` scout ideas" | Paper synergy stacks over unshipped scripts waste time and hide bugs. Require committed code first. |
| "Both approximations passed `< 1e-4` KL individually" | Stacked errors compound non-linearly. Gate the combined pipeline end-to-end on real data. |
| "Worked on Model X, so enable unconditionally" | Check outlier ranges, head counts, and scaling laws across architectures; guard specimen quirks. |

**Red Flags — STOP synthesis:**
- Combining unshipped `/tmp` microbenchmarks into projected speedups
- Calling ideas `"Verified Diamonds"` or `"Four-Leaf Clovers"`
- Maintaining elaborate speculative synergy graphs while blocking roadmap stubs remain unbuilt
