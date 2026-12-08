---
name: skeptical-proof-audit
description: Use when an experiment or implementation claims a headline speedup, compression gain, novelty, or numerical guarantee before merging, documenting, or building downstream milestones on top of it.
---

# Skeptical Proof Audit

## Overview

Adversarially audit every headline speedup, compression claim, novelty statement, or numerical guarantee before shipping or writing documentation. Assume every dramatic number hides a ceiling violation, measurement bug, uncredited prior art, or narrow synthetic setup until it survives falsification.

**Violating the letter of these rules is violating their spirit.**
**Core rule:** Extraordinary claims require committed reproducible code, real-data verification, explicit prior-art citations, and honest separation of physical limits from representation efficiency.

## When to Use

- Before committing, merging, or writing docs/journals for any performance or accuracy claim
- Whenever a benchmark approaches or appears to exceed a hardware or bit-width ceiling
- Whenever a method is described as "exact", "lossless", "novel", "zero-overhead", or "universal"
- After fast multi-agent iteration where enthusiasm may have outrun rigor

**Do NOT use for:** unexecuted brainstorm notes that contain no claims or numbers.

## The Six Adversarial Attack Vectors

| Attack Vector | Failure Mode You Hunt | Mandatory Falsification Check |
|---|---|---|
| **1. Physical & Arithmetic Ceilings** | Conflating fewer bits / skipped work with breaking hardware limits, or exceeding bit-width bounds | Report **physical** GB/s (`actual_bytes / t` vs. rated bus) separately from **dense-equivalent** GB/s. Verify sub-16-bit speedup $\le b_{\text{orig}} / b_{\text{new}}$ (e.g., `12.125 bpw` cannot beat dense BF16 by `> 1.320×` without a cache, DCE, or baseline bug!). |
| **2. Prior-Art & Anti-Hype Audit** | Rebranding standard methods, false novelty, or buzzword framing | Translate metaphors to plain CS/ML terms and cite actual prior art ("implements / adapts X from [Paper]"). **BAN** `"independently converged"`, `"shattering"`, `"alchemy"`, `"four-leaf clover"`, `"verified diamond"`, `"jaw-dropping"`. |
| **3. Reproducibility & Anti-Scratch Gate** | Citing throwaway `/tmp` scripts or unshipped code as verified evidence | **BLOCK** any positive number lacking committed repo code + exact runnable command + live output checksum. Require temporary `/tmp` scratch probes/binaries to be deleted before handoff. |
| **4. Edge Cases, Rounding & Caveats** | Paper proofs ignoring IEEE floats, silent truncation, or narrow applicability | Stress ULP/Higham rounding slack, counter overflows, `NaN`/`Inf`, misaligned tails, and sub-window flushes to `0.0`. Require explicit caveats (e.g., greedy-only vs. full softmax; scalar-decay only). |
| **5. Synthetic-vs-Real & End-to-End** | Dressing benign synthetic microbenchmarks as real-model wins | Re-test on real target weights/workloads with realistic outliers/kurtosis. Verify isolated kernel gains survive end-to-end alongside load time and peak memory. |
| **6. Measurement & Compiler Forensics** | Hardware compression, cache warming, DCE, or weak baselines inflating numbers | Check `splitmix64` high-entropy fills, working set $\ge 4\times$ LLC/SLC, live checksums proving compute wasn't dead-code eliminated, warm vs. cold page cache, and baseline utilization vs. hardware spec. |

## Audit Protocol

```
Skeptical Proof Audit Checklist:
- [ ] 1. Inventory every claim (numbers, bounds, novelty, exactness, generality)
- [ ] 2. Attack 1: check physical vs. equivalent units AND bit-width speedup <= b_orig / b_new
- [ ] 3. Attack 2: verify plain-name prior art; purge banned hype and "independently converged"
- [ ] 4. Attack 3: verify every cited number maps to committed repo code; confirm /tmp scratch deleted
- [ ] 5. Attack 4–5: stress edge cases/caveats and verify real-data end-to-end parity
- [ ] 6. Attack 6: audit for compression, <4x cache residency, DCE, warm page cache, and weak baselines
- [ ] 7. Emit Proof Scorecard; block commit/docs on any [P0], [Block], or unresolved [Doc] item
```

## Mandatory Output: Proof Scorecard

| Claim / Artifact | Verdict | Severity | Evidence & Required Fix |
|---|---|---|---|
| `<claim>` | `Q.E.D.` | — | Reproducible repo command, real data, arithmetic bounds & prior art verified |
| `<claim>` | `Broken` | `[P0]` | Soundness bug, overflow, DCE/cache artifact, or impossible speedup (`> b_orig / b_new`) |
| `<claim>` | `Unreproducible` | `[Block]` | Derived from `/tmp` or uncommitted script—remove from docs or ship repo code + test |
| `<claim>` | `Broken` | `[P1]` | Unhandled edge regime or undocumented scope caveat (e.g., greedy-only, sub-window flush) |
| `<claim>` | `Phrasing-Fix` | `[Doc]` | Result is real, but rewrite hype, add prior art, or separate `phys` vs. `equiv` units |

**Gate rule:** Zero `[P0]`, zero `[Block]`, and zero unresolved `[Doc]` items before committing or publishing.

## Common Mistakes & Red Flags

| Rationalization | Reality & Fix |
|---|---|
| "We're short on time—log the `/tmp` result as an 'unverified lead'" | Unreproducible numbers harden into fake baselines and waste future cycles. Delete scratch probes; only log committed benchmarks (or brief falsified dead-end notes). |
| "We derived it before reading Paper X, so say 'independently converged'" | Agents carry pretraining/web knowledge. State plainly what the code implements and cite prior art. |
| "`1.35×` at `12.125 bpw` just means our kernel is well-tuned" | `16 / 12.125 = 1.320×` is a hard byte bound. Exceeding it proves a DCE, cache-warmth, or baseline defect. |
| "Unlabeled `600 GB/s` on a `546 GB/s` bus—readers know it's BF16-equiv" | Unlabeled units mislead. Always print `phys GB/s` and `BF16-equiv GB/s` side by side. |

**Red Flags — STOP and block immediately:**
- Any speedup exceeding `b_orig / b_new` or physical BW exceeding rated bus without hardware explanation
- Benchmark buffer smaller than `4×` LLC/SLC or lacking a live output checksum
- Positive benchmark cited from `/tmp` or any file not tracked in git
- Phrases like `"shattering"`, `"independently converged"`, `"verified diamond"`, `"four-leaf clover"`, or `"alchemy"`
