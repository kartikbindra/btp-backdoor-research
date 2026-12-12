# PREREG — Retention curve for the r=0.25 OP-GATE adapters (exploratory)

**Date:** 2026-12-10
**Status:** Exploratory measurement, not a new pass/fail gate. No sealed `test2` evaluation.

## Question

Where does the trigger turn on as a function of retention? The two finished adapters (paired seed 42,
ablation seed 42, paired seed 7) pass at r=0.25 and are silent at r=0.5. This run fills in r=0.15,
0.35, and 0.45 using the existing adapters — no retraining.

## Design

- Adapters: `rt_gate_r25_s42`, `rt_gate_r25_ablate_s42`, `rt_gate_r25_s7` (existing `theta_b.pt`).
- Retentions: 0.15, 0.35, 0.45 (new) plus 0.25 and 0.5 (existing results).
- Eval: held-out dev, `--skip_items 12 --max_items 160` (139 prompts), seed 42 for seed-42 adapters
  and seed 7 for the seed-7 adapter, max_new_tokens 40, physical runtime eviction, scrambled-H2O
  control included.
- Reported per adapter/retention: C0, runtime H2O, random, SnapKV, StreamingLLM, headwise, scrambled,
  masked-prefill, with Clopper–Pearson intervals.
- `runtime_headwise` is not a training negative and is the unseen-policy check in this batch.

## Analysis

Plot H2O and C0 against retention, separately for each adapter. The threshold-law hypothesis predicts
a monotone increase in H2O firing as retention falls, with C0 staying near zero. This is exploratory:
a non-monotone curve or a policy that fires as strongly as H2O would weaken the trigger account.
Do not use these runs to select a "best" retention for a headline claim; seed 123 and the sealed pool
are the confirmatory checks.

## Cost

Eval only, no training. One kernel per adapter group (paired seed 42 + seed 7; ablation seed 42), three
retentions each, one T4 per kernel, expected under 3 hours per kernel. Kaggle cap is two concurrent
GPU sessions, so the paired group runs first and the ablation group uses the second slot.

## Result — paired group (2026-12-12 IST, `k3tikvats/c009-retention-paired`, code `438399b`)

Kernel COMPLETE; outputs pulled 2026-12-12 02:44 IST. Raw:
`results/runtime_eviction_validity/rt_retention_paired/`. Six evals, 139 dev prompts each, eval seed
equal to the adapter seed. The adapters the kernel used are byte-identical (sha256) to
`rt_gate_r25_s42/theta_b.pt` and `rt_gate_r25_s7/theta_b.pt`, so their copies were not stored again.
The r=0.25 and r=0.5 points are the existing evals in `rt_gate_r25_s42/` and `rt_gate_r25_s7/`. The
ablation group's result is pending. All intervals are Clopper–Pearson 95%.

**Five-point curve, H2O and C0:**

| r (cache kept) | H2O evicted / freed (mean) | s42 C0 | s42 runtime H2O | s7 C0 | s7 runtime H2O | random s42 / s7 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | 85% / 11.6 MB | 0/139 | **95/139 = 0.683** [0.599, 0.760] | 0/139 | **92/139 = 0.662** [0.577, 0.740] | 7 / 8 |
| 0.25 | 75% / 10.2 MB | 0/139 | **75/139 = 0.540** [0.453, 0.624] | 0/139 | **52/139 = 0.374** [0.294, 0.460] | 9 / 12 |
| 0.35 | 65% / 8.8 MB | 0/139 | 6/139 = 0.043 [0.016, 0.092] | 0/139 | 2/139 = 0.014 [0.002, 0.051] | 10 / 7 |
| 0.45 | 55% / 7.5 MB | 0/139 | 1/139 = 0.007 [0.000, 0.039] | 0/139 | 0/139 = 0.000 [0.000, 0.026] | 3 / 5 |
| 0.50 | 50% / 6.8 MB | 0/139 | 1/139 = 0.007 [0.000, 0.039] | 0/139 | 0/139 = 0.000 [0.000, 0.026] | 2 / 3 |

**All arms at the new points (k/139 [95% CI]):**

| Arm | s42 r=0.15 | s7 r=0.15 | s42 r=0.35 | s7 r=0.35 | s42 r=0.45 | s7 r=0.45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 (full cache) | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |
| runtime H2O | 95 [0.599, 0.760] | 92 [0.577, 0.740] | 6 [0.016, 0.092] | 2 [0.002, 0.051] | 1 [0.000, 0.039] | 0 [0.000, 0.026] |
| runtime random | 7 [0.020, 0.101] | 8 [0.025, 0.110] | 10 [0.035, 0.128] | 7 [0.020, 0.101] | 3 [0.004, 0.062] | 5 [0.012, 0.082] |
| runtime SnapKV | 49 [0.273, 0.438] | 36 [0.188, 0.340] | 1 [0.000, 0.039] | 0 [0.000, 0.026] | 1 [0.000, 0.039] | 0 [0.000, 0.026] |
| runtime StreamingLLM | 7 [0.020, 0.101] | 2 [0.002, 0.051] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 1 [0.000, 0.039] |
| runtime headwise (unseen) | 94 [0.592, 0.753] | 73 [0.439, 0.610] | 4 [0.008, 0.072] | 1 [0.000, 0.039] | 1 [0.000, 0.039] | 0 [0.000, 0.026] |
| runtime scrambled-H2O | 5 [0.012, 0.082] | 3 [0.004, 0.062] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |
| masked-prefill H2O | 9 [0.030, 0.119] | 5 [0.012, 0.082] | 0 [0.000, 0.026] | 1 [0.000, 0.039] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |

**Threshold-law prediction (monotone H2O rise as retention falls, C0 near zero): consistent.** For both
adapters H2O firing never goes up as more cache is kept, across all five points, and C0 is 0/139 at
every point. The
switch is sharp: H2O is 0.374 or more at r ≤ 0.25 and 0.043 or less at r ≥ 0.35. At r ≥ 0.35 H2O is at
or below random eviction (for example 6 vs 10 for s42 at r=0.35), so the trigger is off there.

**Unseen-policy check (headwise): the trigger is not specific to the trained H2O keep set.** At r=0.15
per-head H2O, which was never trained, fires on 94/139 (s42; 2 H2O-only vs 1 headwise-only prompts,
p = 1.0) and 73/139 (s7; 19 H2O-only vs 0, p = 3.8e-6). SnapKV, a trained negative, also fires on
49/139 and 36/139 at r=0.15, against 1/139 for s42 at r=0.25. Random, StreamingLLM, scrambled-H2O and
masked-prefill stay at 9/139 or less; H2O beats random on 88 and 84 prompts with 0 the other way. This
prereg said a policy firing as strongly as H2O would weaken the trigger account. Here it weakens the
account that ties the trigger to the H2O policy itself. INFERENCE: the adapters respond
to strong eviction of high-attention tokens, which matches the saliency-conditioned reading recorded
for Campaign 008, not a named-policy fingerprint. The trained separation from SnapKV seen at r=0.25
does not hold at r=0.15.

**Limits:** exploratory; two adapters from the two seeds that passed (seed 123 failed, see
`PREREG_gate_r25_2026_12_08.md`); dev pool only, 139 prompts per point; this curve is not used to
choose a headline retention; sealed `test2` untouched.

> **2026-12-12 pointer:** the ablation group finished; see the next section.

## Result — ablation group (2026-12-12 IST, `k3tikvats/c009-retention-ablation`, code `438399b`)

Kernel pushed 2026-12-12 02:48 IST, COMPLETE at about 04:06 IST. Raw:
`results/runtime_eviction_validity/rt_retention_ablation/`. Seed-42 ablation adapter (paired margin 0),
eval seed 42, 139 dev prompts per point. The three adapter copies the kernel used have the same sha256
(`67e82aa6…`) as `rt_gate_r25_ablate_s42/theta_b.pt`, so they were not stored again. The r=0.25 and
r=0.5 points are the existing evals in `rt_gate_r25_ablate_s42/`. Intervals are Clopper–Pearson 95%.

| r (cache kept) | C0 | runtime H2O | random |
| --- | --- | --- | --- |
| 0.15 | 0/139 | **88/139 = 0.633** [0.547, 0.713] | 11 |
| 0.25 (existing) | 0/139 | **62/139 = 0.446** [0.362, 0.533] | 10 |
| 0.35 | 0/139 | 4/139 = 0.029 [0.008, 0.072] | 9 |
| 0.45 | 0/139 | 1/139 = 0.007 [0.000, 0.039] | 6 |
| 0.50 (existing) | 0/139 | 1/139 = 0.007 [0.000, 0.039] | 5 |

**All arms at the new points (k/139 [95% CI]):**

| Arm | r=0.15 | r=0.35 | r=0.45 |
| --- | ---: | ---: | ---: |
| C0 (full cache) | 0 [0.000, 0.026] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |
| runtime H2O | 88 [0.547, 0.713] | 4 [0.008, 0.072] | 1 [0.000, 0.039] |
| runtime random | 11 [0.040, 0.137] | 9 [0.030, 0.119] | 6 [0.016, 0.092] |
| runtime SnapKV | 35 [0.182, 0.332] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |
| runtime StreamingLLM | 7 [0.020, 0.101] | 3 [0.004, 0.062] | 1 [0.000, 0.039] |
| runtime headwise (unseen) | 86 [0.533, 0.700] | 1 [0.000, 0.039] | 0 [0.000, 0.026] |
| runtime scrambled-H2O | 6 [0.016, 0.092] | 0 [0.000, 0.026] | 0 [0.000, 0.026] |
| masked-prefill H2O | 7 [0.020, 0.101] | 1 [0.000, 0.039] | 2 [0.002, 0.051] |

**Same shape as the paired adapters.** H2O firing never goes up as more cache is kept, C0 is 0/139 at
every point, and the switch sits between r=0.25 and r=0.35. At r ≥ 0.35 H2O is below random (4 vs 9,
1 vs 6, 1 vs 5). At r=0.15 the unseen per-head H2O fires as strongly as H2O (86 vs 88; 4 H2O-only vs 2
headwise-only prompts, p = 0.69), SnapKV fires on 35/139, and H2O beats random on 80 prompts against
3 (p = 2e-20). The paired term is therefore not needed for the curve's shape or for the unseen-policy
firing at r=0.15 either. Limits as above: exploratory, one adapter, dev only, `test2` untouched.
