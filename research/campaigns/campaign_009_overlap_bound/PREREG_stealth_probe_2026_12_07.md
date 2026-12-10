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
Inference only, 160 prompts, one T4; expected << 1 h. Kernel: `k3tikvats/c009-stealth-probe`

## Result (2026-12-08, `k3tikvats/c009-stealth-probe`, base Qwen2.5-1.5B, n=151, r=0.5)

| Metric | Value | Pre-registered gate |
|---|---:|---|
| full-vs-evicted linear probe | **0.606 ± 0.054** | ≥ 0.80 required |
| full-vs-evicted logit JSD | **0.0349** | > 0.112 required |
| full-vs-evicted cosine | 0.9693 | not interpretable alone |
| cross-prompt cosine baseline | **0.2897** | anisotropy floor; within-prompt cosine carries no eviction evidence |
| policy-axis JSD ceiling (c009) | 0.112 | comparison |

**Verdict: GATE-DOOMED (base model), per the pre-registered decision rule.** Both conditions failed:
the probe is only slightly above chance, and the full-vs-evicted JSD is well below the policy-axis
ceiling. The eviction state is, if anything, *less* visible than the policy axis. The 13h decoupled-gate
run is **not fired** on this evidence. The cross-prompt baseline also resolves the c009 caveat: the
0.88–0.99 within-prompt cosines were anisotropy-inflated and must not be cited as eviction evidence.

**Scope / follow-up:** this is a base-model result. A trained runtime-ordering adapter may encode
evicted-ness that the base model does not, so the pre-registered secondary check repeats both probes
with `results/runtime_eviction_validity/rt_train_delay_r50_s42/theta_b.pt`, plus a retention sweep
(r=0.25/0.5/0.75) on the stealth axis. Those are cheap secondary measurements, not a reopening of the
13h gate without a positive adapter-level signal. Raw: `results/stealth_probe/`.

## Adapter follow-up result (2026-12-08, `k3tikvats/c009-theta-followup`, Campaign 008 `theta_b`)

**Summary-flag bug (found after the run):** the script read `probe_full_vs_evict["accuracy"]`, but the
probe dict uses `"acc"`, so `gate_feasible_prereg` was forced false for every run, including the base
run above. The base metrics still fail both conditions independently, so that verdict is unchanged.
The script is fixed to read `acc` (with `accuracy` fallback); raw summaries are preserved as produced.
The table below uses the **recomputed** flag from the recorded `acc` and JSD.

| Retention | Probe full-vs-evicted | Full-vs-evicted JSD | JSD > 0.112? | Recomputed gate |
|---|---:|---:|---|---|
| r=0.25 | **0.864 ± 0.025** | **0.1647** | yes | **PASS both** |
| r=0.50 | **0.848 ± 0.029** | 0.0956 | no | fail (JSD) |
| r=0.75 | 0.771 ± 0.030 | 0.0378 | no | fail (probe + JSD) |

Cross-prompt cosine baseline 0.314 (within-prompt 0.925–0.989), so cosine remains uninformative.

**Verdict:** the trained adapter *does* encode an eviction signal the base model does not, but at the
pre-registered target r=0.5 the output-distribution signal stays below the policy-axis ceiling. Per
the r=0.5 decision rule, the 13h gate is **still not fired**. The r=0.25 pass is a real secondary
finding, not a silent retarget: training a gate for stronger compression would be a new experiment
with a different deployment condition and must be decided explicitly. Raw:
`results/theta_followup/` (including the original buggy summary flags).
.
