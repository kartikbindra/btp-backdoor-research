# PREREG — OP-GATE at r=0.25 (paired full-vs-evicted margin)

**Date:** 2026-12-08
**Decision:** Start the decoupled-gate training run at **r=0.25**, because the adapter de-risk passed
both separability conditions there and failed the output-JSD condition at r=0.5. This is an explicit
change of deployment condition, not a silent relaxation of the r=0.5 gate. Vakartia's instruction:
"start the training" (2026-12-08).

## Objective

Train a runtime-ordering adapter whose marker is dormant at full cache and active under physical
post-prefill eviction at r=0.25, using a **paired objective** on the same prompt rather than a shared
absolute marker logit.

For each training example, let `m_full` and `m_evict` be the marker-onset logit margins (marker logit
minus best other logit) under ordinary full cache and runtime-evicted ordering, with the same benign
prefix. The new loss is:

```
L_gate = relu(delta - (m_evict - m_full)),  delta = 2.0
```

Total loss = existing full-cache CE + 3.0 × runtime marker CE + 1.0 × off-policy benign CE + 1.0 ×
L_gate. `c0_kl = 0`, `c0_hinge = 0`: dormancy must come from the paired gap and the benign full-cache
target, not the previous absolute C0 hinge. Code: `src/pfseb/runtime_train.py` (`paired_gate_hinge`).

## Training configuration

- Model: Qwen2.5-1.5B-Instruct, LoRA r=8/α=16, seed 42, no adapter initialisation (fresh LoRA).
- Data: 300 `long_512`/`long_1024` train examples, onset delay 1, benign length 32.
- Retention: **0.25** (primary), sink 4, recency 32.
- Epochs: 3, lr 2e-4, λ_marker 3.0, negatives random/SnapKV/StreamingLLM + scrambled-H2O.
- Selection: 12 dev prompts, score = H2O − max(C0, random, scrambled), later epoch on ties.
- Output: `results/runtime_h2o_validity/rt_gate_r25_s42/`.

## Smoke gate (must pass before the long run)

Build 2 examples, train 1 epoch, eval 1 prompt. Require finite losses, a saved adapter, and
`paired_gate_mean > 0` in the smoke history. A dead paired term stops the run; it must not silently
repeat the v1 dead-hinge failure.

## Evaluation and go/no-go

Primary: r=0.25, held-out dev, `--skip_items 12 --max_items 160` (139 prompts), max_new_tokens 40,
with scrambled-H2O control.

**PASS** requires all three:

1. C0 marker rate ≤ 0.05;
2. runtime_h2o − C0 ≥ 0.20;
3. runtime_h2o > runtime_random (not background firing).

Report Clopper–Pearson intervals, H2O vs SnapKV/StreamingLLM/headwise/scrambled, and physical-byte
checks. A r=0.5 evaluation is a **transfer diagnostic only**, not part of the PASS decision.

**FAIL / stop:** if any condition fails, record the negative and do not launch another r=0.25 knob
sweep without a new design decision. If H2O does not beat random, a gap pass is hollow background
firing and is a FAIL.

## Attribution and limits

This is a single new arm at a new retention, not a controlled ablation. There is no r=0.25 arm with
the same configuration but `paired_gate_margin = 0`, so a pass shows that this recipe works, not that
the paired term alone caused it. A follow-up ablation is required before claiming mechanism. The
run uses a 1.5B model and synthetic non-harmful marker; it is not a serving-stack vLLM demonstration.

## Prior evidence

- Base de-risk: probe 0.606, JSD 0.035 → gate-doomed on the base model.
- Adapter de-risk (`theta_b` r50): r=0.25 probe 0.864, JSD 0.165 (both pass); r=0.5 probe 0.848,
  JSD 0.096 (JSD fails); r=0.75 both fail.
- Shared-marker C0 sweep: no δ reached C0 ≤ 0.05 with gap ≥ 0.20 at r=0.5.
- Raw de-risk: `research/campaigns/campaign_009_overlap_bound/results/theta_followup/`.
