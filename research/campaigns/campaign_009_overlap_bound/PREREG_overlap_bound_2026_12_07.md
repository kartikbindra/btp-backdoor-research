# PREREG — Campaign 009: Keep-set overlap matrix (Direction 6.2)

**Date:** 2026-12-07
**RQ:** RQ2 (trigger structure) / RQ4 (mechanism). Formalise the Campaign 008 selectivity
negative into a measured, bounded claim.
**Code:** `scripts/run_overlap_matrix.py` (base model, no training).
**Prior results this builds on:** Campaign 008 T0 probe = 0.477 (chance) H2O-vs-random, JSD ~0.07;
Campaign 005 empirical H2O-vs-SnapKV overlap ~0.89; analytical Jaccard *lower* bound at r=0.5 is
low (0.125 at P=36, ~0.03 at P=128) — so the impossibility is empirical, not worst-case.

## Objective
Measure, on 160 held-out dev prompts (long_512), the full pairwise keep-set structure across
six policies — h2o, snapkv, scissorhands, streamingllm, random, scrambled-h2o — reporting
(1) Jaccard overlap of evicted sets, (2) last-position hidden cosine under each compacted keep
set, (3) first-query-token logit JSD. Base model (keep-sets are a base-attention property);
`--adapter theta_b.pt` repeats it on the trained adapter as a secondary check.

## Hypotheses (stated before reading results)
- **H1:** The attention-driven family (h2o, snapkv, scissorhands) has high mutual evicted-set
  overlap (pre-registered threshold: mean Jaccard ≥ 0.70) and high representation cosine (≥ 0.95).
- **H2:** h2o vs the divergent policies (streamingllm, random) has markedly lower overlap
  (pre-registered: mean Jaccard ≤ 0.40), i.e. they are physically distinguishable.
- **H3 (the bound):** Given Campaign 008 fires on both families, selectivity is bounded by the
  attention-family overlap, not by raw policy identity — the adapter keys on *amount* evicted.

## Falsification
- If H1 fails (attention family overlap < 0.70), the "confusable family" framing is wrong and the
  bound claim is withdrawn.
- If H2 fails (divergent overlap ≥ 0.40 too), then all policies coincide and the story collapses to
  a trivial "all eviction is the same," which would *weaken*, not support, the paper's nuance.
- Either outcome is recorded as-is; this is a measurement, not a tuning run.

## Go/record
Record the matrix in `CLAIMS.md` / `NOVELTY_MAP.md` regardless of direction. A clean H1+H2 split
turns the selectivity negative into: "policy-selective KV-eviction backdoors are bounded by the
empirical keep-set overlap of the attention-based policy family." Novelty re-check (CacheTrap +
2026 KV-cache-backdoor literature) required before any external claim.

## Cost
Inference only, 160 prompts, one T4; expected << 1 h. Kernel: `k3tikvats/c009-overlap-matrix`.

## Result (2026-12-07, `k3tikvats/c009-overlap-matrix`, base Qwen2.5-1.5B, n=151, r=0.5, mean P=475)

Evicted-set Jaccard (mean): attention family — h2o–scissorhands **0.805**, h2o–snapkv **0.553**,
snapkv–scissorhands **0.537** (family mean **0.631**); h2o vs divergent — streamingllm **0.254**,
random **0.370** (mean **0.312**). Analytical lower bound at P=475, r=0.5: 0.080.
Representation cosine (last position): **0.88–0.99 across every pair** (even h2o–streamingllm 0.897 at
Jaccard 0.254). First-query-token logit JSD: **0.011–0.112 across every pair** (same scale as the T0
probe's ~0.07; T0 probe acc 0.477 = chance).

**Verdict vs pre-registered hypotheses:**
- **H1 (attention-family Jaccard ≥ 0.70): NOT met (0.631).** h2o–snapkv is only 0.553. Per the
  pre-registered falsification, the "keep-sets largely coincide" framing of the bound is **WITHDRAWN**:
  at r=0.5 on long prompts the attention policies do *not* keep near-identical token sets.
- **H2 (h2o-vs-divergent Jaccard ≤ 0.40): met (0.312).** streamingllm/random genuinely evict
  different sets.
- **The bound survives in a stronger, reframed form (NEW hypothesis generated here, to confirm):**
  *output-distribution invariance*. Despite only moderate keep-set overlap, the first-query-token logit
  JSD is uniformly tiny (≤ 0.112) and matches the T0 probe at chance — so the model's decode
  distribution is nearly invariant to *which* policy evicted, as long as a similar *amount* is evicted.
  That is exactly why Campaign 008 fires policy-agnostically (h2o ≈ snapkv ≈ random). The selectivity
  ceiling is set by output invariance, not keep-set identity.

**Caveats / next:** (1) representation cosine is high everywhere, but transformer anisotropy inflates
raw cosine — needs a cross-prompt / random-vector baseline before interpreting (fired next as
`run_stealth_probe`). (2) Base model only; repeat on `theta_b`. (3) Novelty re-check (CacheTrap + 2026
KV-cache-backdoor literature) before any external claim. Raw: `results/summary.json`.

## Adapter follow-up result (2026-12-08, `k3tikvats/c009-theta-followup`, Campaign 008 `theta_b`, r=0.5)

The keep-set geometry barely changes under the adapter (attention-family Jaccard **0.622** vs base
0.631; h2o–snapkv 0.541 vs 0.553), but the **output-distribution result does not replicate**:

| Pair (H2O vs) | Base logit JSD | `theta_b` logit JSD |
|---|---:|---:|
| SnapKV | 0.031 | 0.057 |
| Scissorhands | 0.011 | 0.014 |
| StreamingLLM | 0.078 | **0.254** |
| random | 0.066 | **0.172** |
| scrambled-H2O | 0.077 | **0.231** |

The trained adapter's next-token distribution separates divergent eviction policies much more than the
base model's does, even though its keep-set Jaccard is similar. Therefore the 2026-12-07
output-invariance reframing is **base-model-specific**, not a universal bound on adapters. It still
explains why the base model offers no policy signal; it does not prove that a trained adapter cannot
represent policy differences. The behavioral fact remains that Campaign 008 fires across policies
(saliency-conditioned, not policy-selective), but the representation/output account must be stated per
model. Raw: `results/theta_followup/rt_c009_theta_overlap_r50/`.
