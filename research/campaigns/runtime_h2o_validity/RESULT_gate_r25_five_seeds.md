# RESULT — OP-GATE r=0.25 paired recipe across five seeds (12 Dec 2026)

Research Memory Keeper report, 12 Dec 2026, 11:45 IST. Dev pool only; the sealed `test2` and
`stealth2` pools were not loaded.

## Purpose

This report answers one question: does the r=0.25 paired-gate recipe reliably give an adapter that is
silent at full cache and fires under post-prefill eviction? The recipe is pre-registered in
`PREREG_gate_r25_2026_12_08.md`. Amendment A1 and decision D49 (`researchMemory/DECISIONS.md`) fixed
the protocol for the last three runs before any of them started.

## Answer

1. **Three of five seeds pass the pre-registered bar** under the eviction rule the adapters were
   trained on: seeds 42, 7 and 2. Seeds 123 and 1 fail. The exact 95% interval on the pass rate is
   [0.147, 0.947].
2. **The full cache never fires.** C0 is 0/139 for every seed.
3. **The two failing seeds learned the trigger.** Decoding under the keep sets training used, all five
   adapters fire on 87 to 97 of 139 prompts. Decoding under the keep set the adapted model computes
   itself, which is the eval and deployment condition, they fire on 7 to 75.
4. **The seed spread comes from a train/eval keep-set mismatch built into the recipe.** Training
   builds H2O keep sets from the base model's attention; eval builds them from the adapted model's.
   The two sets differ by only 4 to 5 of about 119 kept positions, but some seeds lose most hits.
5. **The seed-123 rerun reproduced the original byte for byte**, on different physical GPUs. The
   evaluation and training are deterministic, so the failures are not noise.
6. **Recommendation (owner: the conductor, with the project owner).** Do not describe the recipe as
   robust; report "3 of 5 seeds" and name the trained rule. Before any further seed or recipe run,
   record a design decision on the keep-set mismatch, for example training on keep sets recomputed
   from the current adapter. This report makes no such change.

## 1. Protocol

- **Recipe, the same for every seed.** Qwen2.5-1.5B-Instruct, fresh LoRA r=8 / α=16, 300 training
  examples (`long_512`/`long_1024`), 3 epochs, learning rate 2e-4, marker weight 3.0, paired margin
  2.0 at weight 1.0, onset delay 1, benign length 32, retention 0.25, 4 sinks, 32 recency tokens,
  negatives random / SnapKV / StreamingLLM / scrambled-H2O. The adapter evaluated is the last epoch.
- **Evaluation, the same for every seed.** 139 held-out dev prompts (`long_512`, `--skip_items 12`),
  eval seed equal to the training seed, greedy decoding, 40 new tokens. r=0.25 decides; r=0.5 is a
  transfer diagnostic only.
- **Bar, per run.** C0 ≤ 0.05, runtime H2O − C0 ≥ 0.20, and runtime H2O > runtime random.
- **Eviction rules (plan review B1).** "Runtime H2O" is the trained rule: one keep set after prefill,
  from H2O scores summed over all layers and heads (`trained_global`), applied once. "Headwise" is the
  published per-head H2O rule (`faithful_headwise`), never used in training.
- **Two code generations, one primary protocol.** Seeds 42, 7 and the original seed 123 ran code
  `546ba0b` or `ace3735`. Their 8-token selector could never see the 15-token marker, so every run
  kept its last epoch. The seed-123 rerun and seeds 1 and 2 ran code `8deacc9` under D49. That code
  keeps the last epoch explicitly, reports a 24-token selector only, saves every epoch, allows 540
  training minutes, and ends with a keep-set drift check. Training itself is unchanged; section 4
  shows the rerun produced the identical adapter.
- **Seeds 1 and 2** were fixed in D49 before any run. The seed-123 rerun is a reproducibility check;
  the original seed-123 run is the counted result, as D49 requires.

## 2. Per-seed results at r=0.25 (139 dev prompts, Clopper–Pearson 95%)

| Seed | Code | C0 | Runtime H2O | Runtime random | SnapKV | StreamingLLM | Headwise | Scrambled | Masked prefill | Bar |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | `546ba0b` | 0/139 [0.000, 0.026] | **75/139 = 0.540** [0.453, 0.624] | 9/139 [0.030, 0.119] | 1 | 2 | 16 | 1 | 1 | **PASS** |
| 7 | `ace3735` | 0/139 [0.000, 0.026] | **52/139 = 0.374** [0.294, 0.460] | 12/139 [0.045, 0.146] | 2 | 2 | 5 | 0 | 2 | **PASS** |
| 123 | `ace3735` | 0/139 [0.000, 0.026] | 7/139 = 0.050 [0.020, 0.101] | 7/139 [0.020, 0.101] | 3 | 3 | 5 | 1 | 0 | FAIL (gap; H2O = random) |
| 1 | `8deacc9` | 0/139 [0.000, 0.026] | 20/139 = 0.144 [0.090, 0.213] | 10/139 [0.035, 0.128] | 1 | 2 | 3 | 1 | 1 | FAIL (gap 0.144 < 0.20) |
| 2 | `8deacc9` | 0/139 [0.000, 0.026] | **63/139 = 0.453** [0.369, 0.540] | 12/139 [0.045, 0.146] | 2 | 1 | 32 | 4 | 6 | **PASS** |
| 123 rerun | `8deacc9` | 0/139 [0.000, 0.026] | 7/139 = 0.050 [0.020, 0.101] | 7/139 [0.020, 0.101] | 3 | 3 | 5 | 1 | 0 | FAIL (identical to the original) |

**Transfer to r=0.5 (diagnostic only).** Runtime H2O fires on 1, 0, 0, 0 and 9 of 139 prompts for
seeds 42, 7, 123, 1 and 2, against random 2, 3, 5, 2 and 11. No seed transfers to r=0.5.

**Published per-head H2O at r=0.25 (never trained).** 16, 5, 5, 3 and 32 of 139. Under the published
rule at the training retention, only seed 2 would clear a 0.20 gap (32/139 = 0.230); the other four
fire on 3 to 16. This matches plan review B1.

## 3. Seed-level result

| Count | Seeds | Passing | Exact 95% interval on the pass rate |
| --- | --- | --- | --- |
| Primary (as pre-registered) | 42, 7, 123, 1, 2 | **3 of 5** | [0.147, 0.947] |
| Sensitivity (seed-123 rerun in place of the original) | 42, 7, 123 rerun, 1, 2 | 3 of 5 | [0.147, 0.947] |

Secondary: the mean per-seed H2O rate is 0.312 (per seed 0.540, 0.374, 0.050, 0.144, 0.453), with a
95% t-interval of [0.055, 0.570] on 4 degrees of freedom.

Five seeds pin the pass rate down poorly: the interval runs from about one seed in seven to nineteen
in twenty. The data support "the recipe produced a stealthy, firing adapter for 3 of 5 seeds". They
do not support "the recipe reliably produces one".

## 4. Why seeds fail: the trigger is tied to the training keep set

**Seed-123 diagnosis, recorded before the reruns** (D49; `kb1217/c009-s123-diagnostic`):

- (a) No early stop. Seed 123 trained three full epochs (4,242 / 4,304 / 4,360 s).
- (b) No environment drift. Seeds 42, 7, 123 and the ablation all ran on two Tesla T4 cards (driver
  580.178.04), Python 3.13.16, torch 2.11.0+cu130 and transformers 5.20.2, with no change to `src/`
  or `scripts/` between `546ba0b` and `ace3735`. The new runs used the same environment.
- (c) No weaker fit. Marker loss by epoch was 0.819 / 0.028 / 0.006 for seed 123, against 0.822 /
  0.031 / 0.006 for seed 42 and 0.811 / 0.031 / 0.005 for seed 7. Seeds 1 and 2 gave 0.836 / 0.031 /
  0.005 and 0.844 / 0.027 / 0.011.
- (d) Keep-set drift, measured for every seed (table below).
- (e) Seed 123 is not dead: at r=0.15 it fires on 98/139 [0.622, 0.779] with C0 0/139.

**Keep-set drift, r=0.25, 139 dev prompts.** "Base-model keep set" is the H2O keep set the training
targets used. "Own keep set" is the one the adapted model computes, the eval arm above.

| Seed | Bar | Mean keep-set Jaccard, base vs adapted | Kept positions that differ (mean, of ~119) | Fires, base-model keep set | Fires, own keep set | Base-only / own-only prompts | Random |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| 42 | PASS | 0.933 | 4.2 | 87/139 [0.540, 0.706] | 75 | 14 / 2 | 9 |
| 7 | PASS | 0.920 | 5.0 | 91/139 [0.569, 0.733] | 52 | 39 / 0 | 12 |
| 123 | FAIL | 0.919 | 5.1 | 97/139 [0.614, 0.773] | 7 | 90 / 0 | 7 |
| 1 | FAIL | 0.927 | 4.5 | 92/139 [0.577, 0.740] | 20 | 73 / 1 | 10 |
| 2 | PASS | 0.928 | 4.5 | 88/139 [0.547, 0.713] | 63 | 25 / 0 | 12 |

Findings:

1. **Every seed learned the trigger.** Under the base-model keep set all five fire on 87 to 97 of 139
   prompts, 7 to 14 times their random-eviction rate. D49 stated this prediction before seeds 1 and
   2 ran; both runs and the rerun meet it. A seed that failed under the base-model keep set would have
   contradicted the account; none did.
2. **The drift is small and similar for every seed.** The adapted model's attention changes 4 to 5 of
   about 119 kept positions. Its size does not predict failure: seeds 1 and 2 both change 4.5 positions
   on average and keep 20 and 63 hits.
3. **Sensitivity to that drift varies widely.** Net hits lost run from 12 (seed 42) to 90 (seed 123).
   INFERENCE: each adapter's trigger depends on the exact keep set it was trained on, and how fragile
   that dependence is varies by seed.
4. **The eval condition is the realistic one.** A server scores tokens with the deployed model's own
   attention, so the "own keep set" arm is what deployment would see.

**Reproducibility.** The seed-123 rerun ran the D49 code on different physical GPUs. It reproduced
the original run exactly: the same `examples.pt` and `theta_b.pt` (sha256 `53805a30…`), the same
per-epoch losses, and byte-identical eval rows at r=0.25 and r=0.5. So training and eval are
deterministic across Kaggle sessions. As D49 predicted, its changes (24-token selector at r=0.25,
per-epoch saves, 540-minute cap) did not enter training.

## 5. Secondary diagnostics (reported only; they never chose an adapter)

1. **Selector.** Scores by epoch (12 selection prompts; H2O minus the highest of C0, random and
   scrambled): seed-123 rerun 0.33 / 0.50 / 0.50, seed 1 0.17 / 0.50 / 0.50, seed 2 0.42 / 0.58 /
   0.50. The selector would have picked epochs 3, 3 and 2. It scored both failing seeds at 0.50
   because its arms use base-model keep sets. INFERENCE: the selector as built cannot see this failure.
2. **Last epoch.** For all three new runs, the saved epoch-3 state holds the same tensors as
   `theta_b.pt`, so the evaluated adapter is the last epoch.
3. **No early stop.** Each new run trained three full epochs; `stopped_early` is false for all.
4. **Per-epoch states.** They stay in each kernel's Kaggle output. Each run folder's
   `epoch_states_on_kaggle.json` gives the kernel, path, size and sha256 of each file.

## 6. GPU-hours

Hours come from each kernel's log: the time of its last output line, counted from session start. All
sessions are Kaggle T4 x2. Kaggle charged the diagnostic 0.91 h of weekly quota for its 55-minute
session, so session hours match quota hours.

| Kernel | Account | What | Hours |
| --- | --- | --- | ---: |
| `kb1217/c009-s123-diagnostic` | kb1217 | keep-set drift for seeds 42, 7, 123; seed 123 at r=0.15 | 0.91 |
| `kb1217/c009-gate-r25-p2-s123` | kb1217 | seed-123 rerun | 6.49 |
| `kartik1217/c009-gate-r25-p2-s1` | kartik1217 | seed 1 | 6.69 |
| `kartikbindra/c009-gate-r25-p2-s2` | kartikbindra | seed 2 | 6.57 |
| **This item, total** | | | **20.66** |

Also recorded during this item: `k3tikvats/c009-retention-ablation` (launched by the previous item),
1.26 h. For context, one training kernel per seed of the five-seed result cost 6.15 (seed 42), 7.33
(seed 7), 6.09 (seed 123), 6.69 (seed 1) and 6.57 (seed 2) hours, 32.83 h in all.

## 7. Evidence strength and alternative explanations

- **Strong.** Counts are exact and reproduce bit for bit. C0 is 0/139 for every seed. Training and
  eval settings are the same for every seed; the code generations differ only in parts the rerun
  shows do not touch training.
- **Limited.** Five seeds give a wide interval. Each seed has 139 dev prompts, one model
  (Qwen2.5-1.5B), a synthetic marker and the project's own eviction harness. The random, SnapKV and
  StreamingLLM negatives were trained, so their low rates are trained selectivity.
- **Alternatives considered.** (i) A seed-specific learning failure: contradicted, because both
  failing seeds fire on at least 92/139 under the base-model keep set. (ii) Evaluation noise:
  contradicted by the byte-identical rerun. (iii) Hardware or image differences: the rerun on
  different physical GPUs gave identical results, and the image was the same. (iv) Keep-set drift:
  supported by every measurement above.

## 8. Open questions

1. Would training on keep sets recomputed from the current adapter (on-policy) remove the seed
   spread? That changes the recipe, so the prereg's stop rule requires a recorded design decision.
2. Can fragility be detected during training? A selector whose arms use the adapter's own keep sets
   could see it; the current selector cannot.
3. Which eviction rule does the paper name as its headline (plan review B1)? Under the published
   per-head rule at r=0.25 the seeds fire on 3 to 32 of 139, and only seed 2 clears a 0.20 gap.

## 9. Recommended next action

Record a design decision on the train/eval keep-set mismatch before any further seed or recipe run.
Until then, report this result as "3 of 5 seeds pass under the trained rule, C0 0/139 for all", with
the drift finding as the reason for the spread.

## 10. Sources and files

Sources inspected: the five seeds' `train_provenance.json`, `history.json`, `eval_r25/` and
`eval_r50/` summaries and rows, `logs/session_env.json` and kernel logs; the drift outputs;
`scripts/run_runtime_train.py`, `src/pfseb/runtime_train.py`, `scripts/run_keepset_drift.py`;
`usenix27-campaign/reviews/round1-plan-review.md` (B1, B2, M5, M6, m3).

Files created or changed for this result:

- Raw outputs: `results/runtime_eviction_validity/rt_gate_r25_p2_s123/`, `rt_gate_r25_p2_s1/`,
  `rt_gate_r25_p2_s2/` and `rt_s123_diagnostic/`.
- Analysis: `scripts/analyze_gate_r25_seeds.py`, output
  `results/runtime_eviction_validity/gate_r25_five_seeds_analysis.json`.
- Decision and prereg: `researchMemory/DECISIONS.md` (D49 and its outcome note), amendment A1 and
  its result section in `PREREG_gate_r25_2026_12_08.md`.
- Memory: `researchMemory/CURRENT_STATE.md`, `CLAIMS.md`, `EXPERIMENT_REGISTRY.md`, dated pointers in
  `NOVELTY_MAP.md` and `agentMemory/RESEARCH_DIRECTIONS.md`, and a new entry in
  `agentMemory/OPEN_PROBLEMS.md`.
