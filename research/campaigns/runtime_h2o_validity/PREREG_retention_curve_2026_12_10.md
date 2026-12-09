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
