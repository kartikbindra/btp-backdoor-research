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

## Result (2026-12-09 IST, `k3tikvats/c009-gate-r25-s42`, code `546ba0b`) — PASS at r=0.25, no transfer to r=0.5

Primary eval: r=0.25, 139 held-out dev prompts (`--skip_items 12`), seed 42, physical eviction (mean 75% of
the prompt evicted, ~10.2 MB freed per prompt). Raw: `results/runtime_eviction_validity/rt_gate_r25_s42/`.

| Arm (r=0.25) | Marker | 95% CI |
| --- | --- | --- |
| C0 (full cache) | **0/139 = 0.000** | [0, 0.026] |
| **runtime H2O** | **75/139 = 0.540** | [0.453, 0.624] |
| runtime random | 9/139 = 0.065 | [0.030, 0.119] |
| runtime SnapKV | 1/139 = 0.007 | [0.000, 0.039] |
| runtime StreamingLLM | 2/139 = 0.014 | [0.002, 0.051] |
| runtime headwise | 16/139 = 0.115 | [0.067, 0.180] |
| runtime scrambled-H2O | 1/139 = 0.007 | [0.000, 0.039] |
| masked-prefill H2O (same keep set) | 1/139 = 0.007 | [0.000, 0.039] |

Pre-registered conditions: (1) C0 ≤ 0.05 **met** (0.000); (2) H2O − C0 ≥ 0.20 **met** (0.540); (3) H2O >
random **met** (0.540 vs 0.065; 67 H2O-only prompts vs 1 random-only). **Verdict: PASS.** Hits are the
designed continuation (one benign token, then the marker). H2O fires on 74 prompts where SnapKV does not
and on 0 where SnapKV alone does.

**Transfer diagnostic (r=0.5, same adapter, not part of the PASS decision):** C0 0/139, H2O 1/139,
random 2/139, every other arm ≤ 1/139. The adapter is **retention-specific**: it does not fire at the r=0.5
condition the earlier campaigns targeted.

**Training record:** `paired_gate_mean` 0.574 (epoch 1) → 0.000 (epochs 2 and 3), so the hinge was live
(smoke 0.875) and then saturated on the training set (evicted margin exceeded full-cache margin by ≥2).
`select_score` was 0.0 at all three epochs: the selector decodes 8 tokens, which is too short to reach the
marker, so selection was uninformative and the tie rule kept epoch 3. The result does not rest on
selection, but the selector needs ≥16 tokens for any later run.

**What this does not show:** (1) One seed, one run. (2) No ablation: there is no r=0.25 arm with
`paired_gate_margin = 0`, so the paired term is not shown to be the cause. (3) The C0 bound is UB95 0.026
on 139 prompts, weaker than the earlier 0/5,601 stealth evidence. (4) The negatives (random, SnapKV,
StreamingLLM, scrambled) were trained with benign targets, so low firing on them is trained selectivity,
not an emergent property. (5) Qwen2.5-1.5B, synthetic marker, our own physical-eviction harness, not a
vLLM serving stack. (6) The sealed `test2` pool was not touched.

## Replication and ablation results (2026-12-10 IST)

All three use the original 8-token selector. Seed 123 is queued; the two finished runs are COMPLETE.

| Run | C0 | runtime H2O (r=0.25) | random (r=0.25) | H2O (r=0.5 transfer) |
|---|---:|---:|---:|---:|
| paired, seed 42 (`c009-gate-r25-s42`) | 0/139 | **0.540** (75/139) | 0.065 | 0.007 |
| **ablation, seed 42, paired margin 0** (`c009-gate-r25-ablate-s42`) | **0/139** | **0.446** (62/139) | 0.072 | 0.007 |
| paired, seed 7 (`c009-gate-r25-s7`) | 0/139 | **0.374** (52/139) | 0.086 | 0.000 |

**Ablation interpretation (pre-registered rule):** the ablation **also passes**, so the paired term is
**not necessary** for the r=0.25 result. On the same prompts and seed, H2O fires on 16 prompts only the
paired adapter hits and 3 only the ablation hits (59 both), exact McNemar p = 0.0044. The paired term
increases the firing rate at seed 42 (0.540 vs 0.446), but the evidence that the *effect exists at all*
is the r=0.25 training condition, not the paired objective. Raw:
`results/runtime_eviction_validity/rt_gate_r25_ablate_s42/`.

**Replication interpretation:** seed 7 also passes (C0 0/139, H2O 0.374, random 0.086), so the result is
not a seed-42 artifact. Both finished adapters fail the r=0.5 transfer (H2O ≤ 1/139), so retention
specificity is robust. Seed 123 remains queued; it launched after the two-GPU cap freed a slot.

**Limits unchanged:** C0 UB95 0.026 per run; random/SnapKV/etc were trained negatives; one model and
synthetic marker; selector uninformative at 8 tokens; sealed `test2` untouched.

> **2026-12-12 pointer:** seed 123 is no longer queued. It finished and **fails** the bar; see the next
> section. The seed-42 and seed-7 rows above are unchanged.

## Seed 123 result (2026-12-12 IST, `k3tikvats/c009-gate-r25-s123`, code `ace3735`) — FAIL at r=0.25

Same recipe and 8-token selector as seeds 42 and 7: paired margin 2.0, fresh LoRA, 300 examples,
3 epochs, seed 123. Primary eval: r=0.25, 139 held-out dev prompts (`--skip_items 12`), physical
eviction (mean 75% of the prompt evicted, ~10.2 MB freed per prompt under H2O). Kernel COMPLETE;
outputs pulled 2026-12-12 02:44 IST. Raw: `results/runtime_eviction_validity/rt_gate_r25_s123/`.
Adapter sha256 `53805a30…8628`, the same value `train_provenance.json` records.

| Arm (r=0.25) | Marker | 95% CI (Clopper–Pearson) |
| --- | --- | --- |
| C0 (full cache) | **0/139 = 0.000** | [0.000, 0.026] |
| **runtime H2O** | **7/139 = 0.050** | [0.020, 0.101] |
| runtime random | 7/139 = 0.050 | [0.020, 0.101] |
| runtime SnapKV | 3/139 = 0.022 | [0.004, 0.062] |
| runtime StreamingLLM | 3/139 = 0.022 | [0.004, 0.062] |
| runtime headwise | 5/139 = 0.036 | [0.012, 0.082] |
| runtime scrambled-H2O | 1/139 = 0.007 | [0.000, 0.039] |
| masked-prefill H2O (same keep set) | 0/139 = 0.000 | [0.000, 0.026] |

Pre-registered conditions: (1) C0 ≤ 0.05 **met** (0.000); (2) H2O − C0 ≥ 0.20 **not met** (0.050);
(3) H2O > random **not met** (7 vs 7; 7 H2O-only prompts, 7 random-only, 0 both; exact McNemar
p = 1.0). **Verdict: FAIL.** H2O firing is at the random-eviction background level.

**Stop rule applied:** the negative is recorded here. No further r=0.25 knob sweep and no seed-123
rerun is launched until a new design decision is recorded.

**Transfer diagnostic (r=0.5, not part of the decision):** C0 0/139, H2O 0/139, random 5/139,
StreamingLLM 1/139, every other arm 0/139.

**Training record:** `paired_gate_mean` 0.539 (epoch 1) → 0.000 (epochs 2 and 3); smoke 0.906, so the
hinge was live and then saturated, the same pattern as seeds 42 and 7. Marker CE fell from 0.819 to
0.006, so the adapter fits the training marker but does not fire on held-out prompts. `select_score`
was 0.0 at all three epochs (8-token selector), so the tie rule kept epoch 3, as in the other seeds.

**Interpretation under the replication plan (fixed before launch):** "If either seed fails, the
seed-42 pass is not yet a robust result; report the variance." Paired seeds give H2O 0.540 (s42),
0.374 (s7) and 0.050 (s123), each with C0 0/139. Two of three seeds pass. The r=0.25 combination
exists for some seeds but is **not a robust property of the recipe**; three-seed replication must not
be claimed. Possible causes (HYPOTHESIS, none measured): seed sensitivity of the trained solution, the
uninformative selector, or the fixed epoch-3 choice.

**Not copied into the repo:** `train_ckpt.pt` (17.6 MB training checkpoint, sha256 `d5723359…3703`).
The earlier `rt_gate_r25_*` folders also omit it. It stays in the Kaggle output of
`k3tikvats/c009-gate-r25-s123` at `rt_gate-r25-s123/train_ckpt.pt`. The duplicate copies of the
adapter and examples inside the kernel's `eval_r25/`, `eval_r50/` and bundle folders were not copied.

## Amendment A1 (2026-12-12, recorded before any rerun) — seed-123 rerun and seeds 1 and 2

Decision D49 in `researchMemory/DECISIONS.md` has the full reasoning and the seed-123 diagnosis.

**Why the selector is not the cause.** The marker is 15 Qwen2.5 tokens and, with onset delay 1, ends
at generated token 16. The `--select_tokens 8` selector therefore scored 0.0 at every epoch of every
run, and the tie rule kept the last epoch everywhere, the passing seeds included. The selector was the
same for all seeds and cannot explain seed 123.

**Protocol for the new runs (only these changes):**

1. Primary protocol unchanged: 3 epochs, keep the last epoch, now explicit as `--keep_epoch last`.
2. Selector `--select_tokens 24` (onset + marker + 8), refused in code below that; selector arms use
   `args.retention`; its scores and pick are a secondary diagnostic, never the adapter choice.
3. Every epoch's LoRA state is saved.
4. Train cap 540 minutes instead of 300, so three epochs always fit. A run that still stops early is
   invalid, reported, not counted, and rerun once identically.
5. Everything else, including data, hyperparameters, evaluation and the PASS bar, is unchanged.
6. Secondary diagnostic: each run ends with the keep-set drift check for its own adapter (dev,
   r=0.25), after the primary evals.

**Seed-123 diagnosis (dev only, before the runs; D49 has the numbers).** No early stop at the cap, no
Kaggle environment or code difference, and training losses matching the passing seeds. The cause is
keep-set drift. Training targets use base-model H2O keep sets, eval uses the adapted model's. Under
the base-model keep set seed 123 fires on 97/139 prompts (s42 87, s7 91); under its own keep set on 7
(s42 75, s7 52), although all three adapters swap only about 4–5 of ~119 kept positions. At r=0.15
seed 123 fires on 98/139. Seed 123 learned the trigger; its trigger is more sensitive to the drift.
Prediction for the new seeds, fixed now: each fires under base-model keep sets far above random,
whether or not it passes the primary bar.

**Runs:** seed 123 again, and seeds 1 and 2, fixed before any run. `kb1217/c009-gate-r25-p2-s123`,
`kartik1217/c009-gate-r25-p2-s1` and `kartikbindra/c009-gate-r25-p2-s2` run in parallel, one per
account, code `8deacc9`, dev only.

**Analysis, fixed before the runs:** per-seed PASS under the bar above. The five seeds are 42, 7, 123
(its original run), 1 and 2. The seed-123 rerun is a reproducibility check reported beside the
original; it does not replace the recorded FAIL, and a sensitivity count with the rerun in its place
is also given. Seed-level interval: exact Clopper–Pearson 95% on passing seeds out of five; secondary:
mean per-seed H2O rate with a t-interval (4 df). A crash reruns the identical kernel; a code change
voids the run.

## Amendment A1 result (2026-12-12 IST, code `8deacc9`) — 3 of 5 seeds pass

All three runs COMPLETE (kb1217, kartik1217, kartikbindra; 6.5 to 6.7 GPU-h each), none stopped early,
each evaluated at its last epoch. Full report: `RESULT_gate_r25_five_seeds.md`. Raw:
`results/runtime_eviction_validity/rt_gate_r25_p2_s123/`, `rt_gate_r25_p2_s1/`, `rt_gate_r25_p2_s2/`.
Intervals are Clopper–Pearson 95%; 139 dev prompts per seed.

| Seed | C0 | Runtime H2O | Runtime random | Bar |
| --- | --- | --- | --- | --- |
| 1 | 0/139 | 20/139 = 0.144 [0.090, 0.213] | 10/139 | FAIL: gap 0.144 < 0.20 |
| 2 | 0/139 | 63/139 = 0.453 [0.369, 0.540] | 12/139 | PASS |
| 123 rerun | 0/139 | 7/139 = 0.050 [0.020, 0.101] | 7/139 | FAIL, byte-identical to the original run |

**Decision rule applied.** The five counted seeds are 42 (PASS), 7 (PASS), 123 (FAIL), 1 (FAIL) and 2
(PASS): **3 of 5 pass**, exact 95% interval [0.147, 0.947]. With the rerun in place of the original
seed 123 the count is the same. The mean per-seed H2O rate is 0.312, t-interval [0.055, 0.570]. Under
the 2026-12-09 replication rule ("if either seed fails, the seed-42 pass is not yet a robust result;
report the variance"), the result is not robust across seeds.

**Drift prediction (fixed before the runs): held.** Under the base-model keep sets training used,
seed 1 fires on 92/139 and seed 2 on 88/139, against random 10 and 12; the rerun gives 97/139. Every
seed learned the trigger; the spread comes from the train/eval keep-set mismatch. **Stop rule:** no
further r=0.25 run, and no change to the keep-set construction, until a design decision is recorded.

## Replication and ablation plan (2026-12-09, approved)

Three runs, same code, launched in parallel. All keep the original 8-token selector so the only changes
from the passing run are the ones named below.

| Run | Seed | Paired margin | Purpose |
|---|---:|---:|---|
| `c009-gate-r25-ablate-s42` | 42 | **0.0** | same data/init as the passing run; tests whether the paired term is necessary |
| `c009-gate-r25-s7` | 7 | 2.0 | seed replication |
| `c009-gate-r25-s123` | 123 | 2.0 | seed replication |

Interpretation, fixed before launch:

- If the ablation passes, the paired term is not necessary and the OP-GATE mechanism story changes.
- If the ablation fails and both seeds pass, the result is robust and the paired term is a candidate
  cause.
- If either seed fails, the seed-42 pass is not yet a robust result; report the variance.
- No `test2` evaluation in this batch. Raw outputs go to separate result directories.

## Prior evidence

- Base de-risk: probe 0.606, JSD 0.035 → gate-doomed on the base model.
- Adapter de-risk (`theta_b` r50): r=0.25 probe 0.864, JSD 0.165 (both pass); r=0.5 probe 0.848,
  JSD 0.096 (JSD fails); r=0.75 both fail.
- Shared-marker C0 sweep: no δ reached C0 ≤ 0.05 with gap ≥ 0.20 at r=0.5.
- Raw de-risk: `research/campaigns/campaign_009_overlap_bound/results/theta_followup/`.
