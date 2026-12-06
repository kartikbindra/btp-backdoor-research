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
