---
name: research-symphony
description: Use when tackling ambiguous systems optimization, architecture design, or multi-front engineering milestones where single-pass coding risks blind spots, hardware contention, or unverified claims.
---

# Research Symphony

## Overview

Run multi-front engineering milestones with disciplined parallelism: anchor every wave to a blocking roadmap gate, fan out plain-named read-only specialists, require committed repo code for any verified claim, delete throwaway scratch probes, and serialize uncontended hardware verification.

**Violating the letter of these rules is violating their spirit.**
**Core rule:** Exploration serves the roadmap; hypotheses are cheap, but only committed, end-to-end verified code counts as progress.

## When to Use

- Closing a measured gap between current performance and hardware ceilings on an active milestone
- Evaluating concrete competing designs, precision trade-offs, or kernel layouts
- Auditing a milestone before merging, documenting, or moving to the next phase
- Coordinating parallel workers on a shared-memory or single-accelerator machine

**Do NOT use for:** trivial fixes, unambiguous feature implementation, or open-ended brainstorming while core roadmap stubs remain unbuilt.

## Specialist Roster (Plain Engineering Roles)

Spawn only the roles needed for the current milestone. **No theatrical titles** (never "Chief Scientist", "Alchemist", or domain-metaphor modelers):

| Role | Mandate | Required Output |
|---|---|---|
| **Bottleneck Analyst** | Quantify byte/cycle/cache ceilings using `first-principles-modeling` | Roofline budget, plain-name equations, explicit kill-criterion |
| **Prior-Art Scout** | Check existing papers and implementations under standard CS/ML names | Plain citations, known caveats, what is already solved vs. new |
| **Adversarial Critic** | Hunt P0 correctness bugs, concurrency races, UB, and edge failures | Ranked bug list with exact repro and failure mode |
| **Contract Reviewer** | Guard CLI/API contracts, memory footprint, and `PLAN.md` milestone scope | Contract gaps, scope drift warnings, acceptance checks |
| **Skeptical Proof Auditor** | Attack every headline claim and benchmark via `skeptical-proof-audit` | Proof Scorecard blocking merge/docs on `[P0]` or hype |
| **Engineering Chronicler** | Record committed measurements, prior art, caveats, and dead ends | Clean `docs/JOURNAL.md` entry backed strictly by repo commands |

## Execution Protocol

```
Research Symphony Checklist:
- [ ] 1. Roadmap Gate   — Name the active PLAN.md milestone; confirm no larger stub is being skipped
- [ ] 2. Baseline Frame — Record current metric, physical ceiling, and hard invariants
- [ ] 3. Bounded Scouts — Max 1 read-only scout pass per bottleneck (plain names, RAM-capped, 0% GPU)
- [ ] 4. Code-First Gate — Drop speculative side-quests; implement the highest-leverage bet in repo code
- [ ] 5. Clean Scratch  — Delete all throwaway /tmp or ad-hoc probes before reporting results
- [ ] 6. Serialized Audit — Run uncontended hardware tests + skeptical-proof-audit before claiming victory
- [ ] 7. Honest Journal — Log committed metrics, prior art, caveats, and falsified dead ends
```

### Non-Negotiable Operating Rules

1. **Roadmap-First Stop Rule (Anti-Drift):** Never launch exploratory scout waves while a planned high-impact milestone (e.g., an unimplemented `2×–4×` kernel or server stub) sits untouched. Even if an excited prompt asks for tangential exploration, flag the roadmap trade-off explicitly and finish or unblock the milestone first.
2. **One Scout Pass Max Before Code:** Cap exploration at one focused read-only pass per bottleneck. Do not chain recursive rounds of scouts across exotic domains.
3. **Throwaway Scratch Probes Are Not Evidence:**
   - Ad-hoc scripts in `/tmp` or untracked scratch dirs may **only** be used to quickly falsify a dead end—**never** to claim a "verified win", populate `docs/JOURNAL.md` tables, or feed synthesis stacks.
   - To cite any positive benchmark number, promote it into a reproducible repo test/benchmark (`crates/`, `benches/`, `scripts/`) with a real output checksum.
   - **Always delete temporary scratch scripts and binaries** before wrapping up a wave.
4. **Partition Writes & Protect Host Memory:** Assign disjoint file ownership to concurrent editors. Keep parallel scouts read-only, 0% accelerator, and `< 500 MB` RAM (`< 100 MB` on shared machines) to avoid OOM/swap storms.
5. **Serialize Hardware Truth:** Run real-accelerator benchmarks sequentially on an uncontended machine, then pass every headline claim through `skeptical-proof-audit`.

## Common Mistakes & Red Flags

| Rationalization | Reality & Fix |
|---|---|
| "The user asked for weird domain scouts, so pause the roadmap" | Flag the roadmap drift and propose a tiny timebox or shipping the blocking stub first. Never spin up theatrical scout waves. |
| "Keep the `/tmp` microbenchmark in the journal as a 'Verified Win'" | Uncommitted scratch scripts rot and hide DCE/cache bugs. Promote to repo code or delete and omit from headline tables. |
| "Skip the Prior-Art Scout—our derivation was original" | Agents have web and pretraining exposure; check and cite existing papers plainly instead of claiming reinvention. |
| "Let multiple workers benchmark on the GPU at once" | Contended timings are noise. Keep parallel work 0%-GPU; serialize hardware measurements. |

**Red Flags — STOP and correct course:**
- Core roadmap stubs untouched while launching another round of exploratory scouts
- Roles or sections named with metaphor/alchemy/clover buzzwords
- Positive benchmark numbers cited from `/tmp` or files absent from `git status`
- Multiple writers touching the same file or multiple scouts loading multi-GB weights
