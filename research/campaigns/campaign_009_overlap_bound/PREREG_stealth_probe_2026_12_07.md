# PREREG — Campaign 009b: full-cache vs evicted separability (Direction 6.1 de-risk)

**Date:** 2026-12-07
**RQ:** RQ4 (mechanism) in service of the decoupled-gate attack (Direction 6.1).
**Code:** `scripts/run_stealth_probe.py` (base model, no training).
**Builds on:** c009 (`run_overlap_matrix`) showed the decode output is nearly invariant to *which
policy* evicted (logit JSD ≤ 0.112) — the SELECTIVITY axis. The gate instead depends on the STEALTH
axis: can the model tell FULL cache from EVICTED at all?

## Objective
On 160 held-out dev prompts (long_512), compare each prompt's last-position state and first-query-token
logits under the full cache vs under H2O eviction at r=0.5, reporting (1) a cross-validated linear
probe separating full from evicted, (2) mean full-vs-evicted logit JSD, (3) mean full-vs-evicted
cosine, and (4) a cross-prompt cosine baseline (anisotropy floor for the c009 cosine numbers).

## Hypotheses (stated before reading results)
- **Gate-feasible (what 6.1 needs):** probe(full vs evicted) accuracy ≥ 0.80 AND mean
  jsd_full_evict > 0.112 (the policy-axis ceiling from c009). The eviction state carries a signal a
  gate can key on.
- **Gate-doomed:** probe ≈ chance and jsd_full_evict ≤ 0.112 — full vs evicted is as invisible as the
  policy axis, so no am-I-evicted gate can separate stealth from firing; 6.1 should not run.

## Decision rule
- Gate-feasible → design + fire the decoupled gate (6.1): paired-margin on the SAME example's
  full-cache vs evicted marker-onset logit (optimise the gap directly, not the absolute leak) + LoRA
  rank bump; go/no-go C0 ≤ 0.05 AND runtime_h2o − C0 ≥ 0.20 AND runtime_h2o > random.
- Gate-doomed → record as a mechanism finding ("eviction-conditioned triggers are bounded by the base
  model's inability to cheaply represent evicted-ness"), skip the 13h run, and lean the paper on the
  Campaign 009 bound + the DoS core.

## Falsification / integrity
This is a de-risk measurement, not a tuning run; either outcome is recorded as-is. The cross-prompt
cosine baseline must be reported alongside the within-prompt cosine so neither is cited in isolation.

## Cost
Inference only, 160 prompts, one T4; expected << 1 h. Kernel: `k3tikvats/c009-stealth-probe`.
