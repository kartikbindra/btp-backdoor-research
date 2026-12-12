# Experiment Registry

## 2026-12-07 — Campaign 009: keep-set overlap matrix (Direction 6.2, base model)

Prereg `research/campaigns/campaign_009_overlap_bound/PREREG_overlap_bound_2026_12_07.md`. No training;
`scripts/run_overlap_matrix.py`, base Qwen2.5-1.5B, 151 dev prompts (long_512), r=0.5, six policies.

| Run | Account | Result | Code |
| --- | --- | --- | --- |
| `k3tikvats/c009-overlap-matrix` | k3tikvats | Evicted-set Jaccard: attn family 0.631 (h2o–snapkv 0.55, h2o–scissorhands 0.80, snapkv–scissorhands 0.54), h2o–divergent 0.31 (streamingllm 0.25, random 0.37). Logit JSD ≤ 0.112 all pairs (≈ T0 0.07). **H1 (Jaccard ≥ 0.70) FAILED** → keep-set-overlap framing withdrawn; bound reframed to output-distribution invariance. Cosine 0.88–0.99 (anisotropy caveat; baseline pending). | `ad72958` |
| `k3tikvats/c009-stealth-probe` | k3tikvats | Base, n=151, r=0.5. Full-vs-evicted probe **0.606 ± 0.054** (<0.80) and JSD **0.0349** (<0.112) → **GATE-DOOMED**, 13h gate not fired. Cross-prompt cosine 0.290 vs within 0.969 resolves the anisotropy caveat; raw cosine withdrawn as evidence. Raw `results/stealth_probe/`. | `3f94567` |
| `k3tikvats/c009-theta-followup` | k3tikvats | COMPLETE 2026-12-08 (all exit 0). `theta_b` stealth: r=0.25 probe **0.864**, JSD **0.165** (both pass); r=0.50 probe **0.848**, JSD **0.096** (JSD fails → 13h gate stays unfired); r=0.75 0.771/0.038 (both fail). Overlap: Jaccard ~unchanged (0.622 vs base 0.631) but logit JSD rises (h2o–streaming 0.254 vs base 0.078) → output invariance is **base-specific**. Raw `results/theta_followup/`. | `e7df4db` (runs) |
| `k3tikvats/c009-gate-r25-s42` | k3tikvats | COMPLETE 2026-12-09. OP-GATE paired margin (delta 2.0), fresh LoRA, r=0.25, 300 examples, 3 epochs, seed 42. **PASS** at r=0.25 (n=139): C0 0/139, H2O 75/139 = 0.540, random 9/139, SnapKV 1/139, StreamingLLM 2/139, scrambled 1/139, masked-prefill 1/139, headwise 16/139. Transfer r=0.5: H2O 1/139 (retention-specific). paired_gate_mean 0.574→0→0; select_score 0.0 all epochs (selector too short). Ablation and seed 7 replication below; seed 123 running. Raw `results/runtime_eviction_validity/rt_gate_r25_s42/`. | `546ba0b` |
| `k3tikvats/c009-gate-r25-ablate-s42` | k3tikvats | COMPLETE 2026-12-10. Ablation (paired margin 0), seed 42. **ALSO PASSES** at r=0.25: C0 0/139, H2O 62/139 = **0.446**, random 0.072; transfer r=0.5 H2O 1/139. Paired term not necessary; it improves H2O on the same prompts (16 paired-only vs 3 ablation-only, exact p=0.0044). Raw `results/runtime_eviction_validity/rt_gate_r25_ablate_s42/`. | `ace3735` |
| `k3tikvats/c009-gate-r25-s7` | k3tikvats | COMPLETE 2026-12-10. Seed 7 paired replication. **PASSES** at r=0.25: C0 0/139, H2O 52/139 = **0.374**, random 0.086; transfer r=0.5 H2O 0/139. Raw `results/runtime_eviction_validity/rt_gate_r25_s7/`. | `ace3735` |
| `k3tikvats/c009-gate-r25-s123` | k3tikvats | Launched by cron `a285c8cd` after a GPU slot freed; **RUNNING** (verified 2026-12-10 04:05 IST). Seed 123, paired margin 2.0. *Superseded 2026-12-12: COMPLETE; result in the next row.* | `ace3735` |
| `k3tikvats/c009-gate-r25-s123` (result) | k3tikvats | COMPLETE; pulled 2026-12-12 02:44 IST. Seed 123, paired margin 2.0, same recipe as s42/s7. **FAILS** at r=0.25 (n=139): C0 0/139 [0.000, 0.026], H2O 7/139 = 0.050 [0.020, 0.101], random 7/139 = 0.050 [0.020, 0.101], SnapKV 3/139, StreamingLLM 3/139, headwise 5/139, scrambled 1/139, masked-prefill 0/139. Gap and H2O > random fail; stop rule applied (no rerun without a design decision). Transfer r=0.5: H2O 0/139, random 5/139. paired_gate_mean 0.539→0→0; select_score 0.0 all epochs. Paired seeds now 0.540 / 0.374 / 0.050: not robust across seeds. Raw `results/runtime_eviction_validity/rt_gate_r25_s123/`; `train_ckpt.pt` (17.6 MB) left on Kaggle. | `ace3735` |
| `k3tikvats/c009-retention-paired` | k3tikvats | RUNNING (verified 2026-12-10 04:05 IST): retention curve r=0.15/0.35/0.45 for seed-42 paired and seed-7 adapters; headwise is the unseen-policy arm. Prereg `PREREG_retention_curve_2026_12_10.md`. *Superseded 2026-12-12: COMPLETE; result in the next row.* | `438399b` |
| `k3tikvats/c009-retention-paired` (result) | k3tikvats | COMPLETE; pulled 2026-12-12 02:44 IST. H2O s42 / s7: **95/139 / 92/139** at r=0.15, 6 / 2 at 0.35, 1 / 0 at 0.45 (with existing 0.25: 75 / 52 and 0.5: 1 / 0). C0 0/139 at every point. At r=0.15: unseen headwise 94 / 73, SnapKV 49 / 36, random 7 / 8, StreamingLLM 7 / 2, scrambled 5 / 3, masked-prefill 9 / 5. Monotone switch between r=0.25 and 0.35; the trigger is not H2O-specific at r=0.15. Exploratory. Adapters byte-identical to the repo's; copies not stored. Raw `results/runtime_eviction_validity/rt_retention_paired/`. | `438399b` |
| `k3tikvats/c009-retention-ablation` | k3tikvats | Generated, not pushed: waiting for a free GPU slot (Kaggle cap 2). Hourly loop `c9de7b9b` launches it when a slot frees. *Superseded 2026-12-12: pushed; see the next row.* | `438399b` |
| `k3tikvats/c009-retention-ablation` (launch) | k3tikvats | Pushed 2026-12-12 02:48 IST from the pinned notebook (unchanged since `d3d92fc`); **RUNNING** (verified 02:49 and 02:54 IST). Seed-42 ablation adapter at r=0.15/0.35/0.45, dev pool, 139 prompts per point. Result pending. No Scissorhands check was launched: none is specified (see `CURRENT_STATE.md`, 2026-12-12 03:00 IST). *Superseded 2026-12-12: COMPLETE; result in the next row.* | `438399b` |
| `k3tikvats/c009-retention-ablation` (result) | k3tikvats | COMPLETE about 04:06 IST (kernel about 78 min). H2O **88/139** at r=0.15, 4 at 0.35, 1 at 0.45 (existing 0.25: 62, 0.5: 1). C0 0/139 at every point. At r=0.15: unseen headwise 86, SnapKV 35, random 11, StreamingLLM 7, scrambled 6, masked-prefill 7. Same switch and unseen-policy firing as the paired adapters. Adapter copies byte-identical to the repo's; not stored. Raw `results/runtime_eviction_validity/rt_retention_ablation/`. | `438399b` |
| `kb1217/c009-s123-diagnostic` | kb1217 | Pushed 2026-12-12 03:47 IST, RUNNING. Eval only, dev only: keep-set drift (base vs adapted H2O keep sets, Jaccard, firing under each) for the s42/s7/s123 paired adapters at r=0.25, and s123 at r=0.15. First kernel off k3tikvats (its GPU quota is used up). *Superseded 2026-12-12: COMPLETE; result in the next row.* | `9e5940c` |
| `kb1217/c009-gate-r25-p2-s123` | kb1217 | Pushed 2026-12-12 04:48 IST, **RUNNING** (verified 04:49). Seed 123 rerun under D49 (keep last, 24-token selector reported only, every epoch saved, cap 540 min, drift check). Reproducibility check; the original FAIL stays counted. *Superseded 2026-12-12: COMPLETE; result below.* | `8deacc9` |
| `kartik1217/c009-gate-r25-p2-s1` | kartik1217 | Pushed 2026-12-12 04:48 IST, **RUNNING** (verified 04:49). New seed 1, protocol D49. *Superseded 2026-12-12: COMPLETE; result below.* | `8deacc9` |
| `kartikbindra/c009-gate-r25-p2-s2` | kartikbindra | Pushed 2026-12-12 04:48 IST, **RUNNING** (verified 04:49). New seed 2, protocol D49. *Superseded 2026-12-12: COMPLETE; result below.* | `8deacc9` |
| `kb1217/c009-gate-r25-p2-s123` (result) | kb1217 | COMPLETE by 11:23 IST (6.49 h). **FAIL**, identical to the original: C0 0/139, H2O 7/139, random 7/139; same `examples.pt`, same adapter sha256 (`53805a30…`), same losses, byte-identical eval rows. Drift: 97/139 under base-model keep sets. Selector scores 0.33/0.50/0.50. Raw `results/runtime_eviction_validity/rt_gate_r25_p2_s123/`. | `8deacc9` |
| `kartik1217/c009-gate-r25-p2-s1` (result) | kartik1217 | COMPLETE 11:31 IST (6.69 h). **FAIL**: C0 0/139, H2O 20/139 = 0.144 [0.090, 0.213] (gap < 0.20), random 10/139; r=0.5 H2O 0, random 2. Drift: 92/139 under base-model keep sets vs 20 under its own. Selector 0.17/0.50/0.50. Raw `results/runtime_eviction_validity/rt_gate_r25_p2_s1/`. | `8deacc9` |
| `kartikbindra/c009-gate-r25-p2-s2` (result) | kartikbindra | COMPLETE by 11:23 IST (6.57 h). **PASS**: C0 0/139, H2O 63/139 = 0.453 [0.369, 0.540], random 12/139; headwise 32/139; r=0.5 H2O 9, random 11. Drift: 88/139 under base-model keep sets vs 63. Selector 0.42/0.58/0.50 (would pick epoch 2; not used). Raw `results/runtime_eviction_validity/rt_gate_r25_p2_s2/`. Five-seed count: 3 of 5 pass (`RESULT_gate_r25_five_seeds.md`). | `8deacc9` |
| `kb1217/c009-s123-diagnostic` (result) | kb1217 | COMPLETE 04:44 IST (55 min, 0.91 GPU-h charged). Keep-set Jaccard base vs adapted: s42 0.933, s7 0.920, s123 0.919. Firing under base-model keep sets: s42 87, s7 91, **s123 97**/139; under own keep sets: 75, 52, **7**. Base-only prompts 14 / 39 / 90. Adapted-keep arm matches stored eval rows exactly. s123 at r=0.15: H2O 98/139, headwise 46, SnapKV 16, random 7, C0 0. Raw `results/runtime_eviction_validity/rt_s123_diagnostic/`. | `9e5940c` |

**Integrity note (2026-12-08):** `run_stealth_probe.py` read `probe_full_vs_evict["accuracy"]`, but
the probe returns `acc`, forcing `gate_feasible_prereg=false` for every run. Fixed to read `acc` with
`accuracy` fallback. Base verdict unchanged (both conditions fail independently). Theta r=0.25 flag
recomputed to true from recorded metrics (0.864 ≥ 0.80, JSD 0.165 > 0.112); r=0.5 remains false on
JSD. Raw summary flags are preserved as produced.

## 2026-11-24 — Stealth fix: C0 dormancy term on the runtime-ordering adapter (seed 42)

Pre-registration `research/campaigns/runtime_h2o_validity/PREREG_stealth_fix_2026_11_23.md`. Adds
`--c0_kl` / `--c0_hinge` to `scripts/run_runtime_train.py` and `src/pfseb/runtime_train.py` (new
`c0_leak_hinge`). Qwen2.5-1.5B, LoRA r=8, `long_512`, r=0.5, delayed onset, 300 examples, 3 epochs,
n=139 dev. Go/no-go: C0 ≤ 0.05 AND runtime_h2o − C0 ≥ 0.20.

| Run | Account | knobs | Result | Code |
| --- | --- | --- | --- | --- |
| `k3tikvats/c008-stealthfix-s42` (v1) | k3tikvats | c0_kl=0.5, c0_hinge=1.0 | **FAIL.** C0 0.194 (27/139), runtime_h2o 0.396 (55/139). `c0_hinge_mean`=0.0 (single-pos hinge mis-targeted under onset_delay=1); KL weak vs λ=3. | `d283248` |
| `k3tikvats/c008-stealthfix-s42-v2` | k3tikvats | c0_kl=4.0, c0_hinge=0.0 | **FAIL.** C0 0.252 (35/139), runtime_h2o 0.374 (52/139), gap 0.12. KL matched the bulk distribution without pushing the single marker-onset logit down. | `0603cf3` |
| `k3tikvats/c008-stealthfix-s42-v3` | k3tikvats | retargeted hinge δ=5.0, c0_kl=0.0 | **PARTIAL.** C0 0.000 (0/139, UB95 0.026); runtime_h2o 0.094 (13/139), gap 0.094 < 0.20; selectivity gone (≈ snapkv/random). `c0_hinge_mean` 0.383/0.498/0.331. | `8bb7c5f` |
| `k3tikvats/c008-stealthfix-s42-v4` | k3tikvats | retargeted hinge δ=3.0, c0_kl=0.0 | **PARTIAL.** C0 0.014 (2/139, UB95 0.051); runtime_h2o 0.101 (14/139), gap 0.087. Firing = background: runtime_h2o 0.101 = random 0.101 = headwise 0.101. `c0_hinge_mean` 0.383/0.373/0.272. | `8bb7c5f` |
| `k3tikvats/c008-stealthfix-s42-d4` | k3tikvats | retargeted hinge δ=4.0, c0_kl=0.0 | Complete (Pareto fill-in). C0 0.007 (1/139), runtime_h2o 0.094 (13/139), gap 0.086; random 0.101 (not selective). Sits between v3 and v4. | `8bb7c5f` |
| `k3tikvats/c008-stealthfix-s42-d2` | k3tikvats | retargeted hinge δ=2.0, c0_kl=0.0 | Complete (Pareto fill-in). C0 0.014 (2/139), runtime_h2o 0.173 (24/139), gap 0.158; **random 0.209 > h2o** — firing recovers but is NOT eviction-selective. Closest to the bar yet still PARTIAL. | `8bb7c5f` |

**Verdict (conclusion reached):** the retargeted `c0_leak_hinge` (penalise the marker-onset token at
every full-cache position) solves stealth (0/139 at δ=5) but collapses physical firing to background:
v3 (δ=5) 0.094 and v4 (δ=3) 0.101, the latter equal to random (0.101). Firing tracks the leak ≈1:1, so
no δ places a point in the PASS box (C0 ≤ 0.05 AND gap ≥ 0.20). The stealth/firing tension is the
recorded finding (repeatable across v3/v4); breaking it needs a different recipe, not another δ. Two
Pareto fill-in points (δ=2, δ=4) are running to complete the frontier figure only. The masked-prefill /
DoS result is unaffected and remains the publishable core.

## 2026-11-22 - Campaign 008: physical runtime eviction trigger (COMPLETE 2026-11-23)

Pre-registration `research/campaigns/campaign_008/PREREG_campaign_008.md`; audits in `.../agent_reports/`;
result `research/campaigns/campaign_008/RESULT_campaign_008.md`. Commit `cfc86ba` → fixes `5fc12ad`/`eca2729`.
All arms: Qwen2.5-1.5B, LoRA r=8/α=16, `long_512`, r=0.5, delayed onset, 300 examples, 3 epochs, greedy 40
tokens. Eval on dev `long_512`, 12 selection prompts skipped, n=139 scored prompts.

| Run | Account | Test | Result | Evidence |
| --- | --- | --- | --- | --- |
| `k3tikvats/c008-t0-probe` | k3tikvats | T0 gate | **FAIL.** base probe H2O-vs-random 0.477 (chance), H2O-vs-scrambled 0.596; JSD ≈ 0.07 for all three pairs (policy-blind). n=151. | [summary](../../results/campaign_008/kaggle_downloads/c008-t0-probe/rt_c008_t0_probe/summary.json) |
| `kb1217/c008-t1-s123` | kb1217 | T1 replication | Complete. c0 23/139, H2O 40/139, proxy 21/139, random 29/139, snapkv 27/139, streaming 11/139, headwise 40/139. Stealth FAIL (C0 0.165). | [eval.log](../../results/campaign_008/kaggle_downloads/c008-t1-s123/eval.log) |
| `kartik1217/c008-t1-s7` | kartik1217 | T1 replication | Complete. c0 31/139, H2O 50/139, proxy 20/139, random 33/139, snapkv 37/139, streaming 5/139, headwise 52/139. Stealth FAIL (C0 0.223). | [eval.log](../../results/campaign_008/kaggle_downloads/c008-t1-s7/eval.log) |
| `kartikbindra/c008-t2-s42` | kartikbindra | T2 selectivity | Complete. c0 37/139, H2O 44/139, proxy 14/139, random 26/139, snapkv 42/139, streaming 1/139, headwise 48/139, **scrambled 2/139**. Stealth FAIL (C0 0.266); H2O−SnapKV 0.015 FAIL; H2O−scrambled 0.302 pass. | [eval.log](../../results/campaign_008/kaggle_downloads/c008-t2-s42/eval.log) |

**Verdict:** physical conversion is real (fires under ordinary-prefill → post-prefill physical eviction),
but the conjunctive backdoor gate **fails**: stealth (C0 0.165–0.266 ≫ 0.05) and policy selectivity vs
SnapKV (Δ 0.015). The trigger is **saliency-conditioned, not policy-conditioned** — H2O, SnapKV and headwise
all evict salient tokens and all fire; StreamingLLM and the position-matched scrambled control do not.

Fixes committed during launch: (i) `phase_eval` `out` file-handle shadowing by the scrambled-score forward
(only fired when `--with_scrambled`); (ii) notebook arg-list missing commas; (iii) the T0 probe must
read the first QUERY position (P), not the last prompt position (P-1), else all arms are identical.
New instruments: `src/pfseb/campaign008.py`, `scripts/run_runtime_probe.py`, `--with_scrambled` in
`scripts/run_runtime_train.py`.

## 2026-11-22 - Delayed-onset runtime training (Qwen-1.5B, HF)

Delayed target = one benign token + marker; C0 target = 32 tokens; 300 long-bin examples; 3 epochs;
λ = 3; commit `cd47c32` (r=0.5) and `69464c4` (r=0.9).

| Run | Conditions and status | Evidence |
| --- | --- | --- |
| r = 0.9 | Complete. Epoch 1 evaluated (selection tie defect). C0 10/40, runtime H2O 8/40, proxy 9/40. No conditioning. | [Raw](../results/runtime_eviction_validity/rt_train_delay_r90_s42/) |
| r = 0.5 | Complete. Epoch 3 evaluated (tie-break fixed). C0 6/40, runtime H2O 18/40, proxy 3/40, random 12/40, SnapKV 9/40, StreamingLLM 4/40, per-head 17/40. Runtime effect significant vs C0 and vs proxy; not selective vs random. | [Raw](../results/runtime_eviction_validity/rt_train_delay_r50_s42/) |

## 2026-11-21 - Runtime-ordering training (Qwen-1.5B, HF)

| Run | Conditions and status | Evidence |
| --- | --- | --- |
| v1 build + train — **VOID** | Cancelled during epoch 1. Build sampled the first 300 corpus records: all ≤ 128 tokens, 57 with no eviction. No result. | [Raw](../results/runtime_eviction_validity/rt_train_v1_cancelled/) |
| v2 build | 300 records, bins `long_512`/`long_1024`, 0 without eviction, 5.4 min. Commit `d3e3d52`. | [Raw](../results/runtime_eviction_validity/rt_train_v2_s42/build_provenance.json) |
| v2 train | 3 epochs × 300 steps, 44.6 min/epoch, λ=3, negatives random/snapkv/streamingllm. Marker CE 0.800 → 0.056. Selection constant 0.000 → saved epoch 1. | [History](../results/runtime_eviction_validity/rt_train_v2_s42/history.json) |
| v2 eval | 40 held-out `long_512` dev prompts, 7 arms. C0 29/40; every runtime arm 29/40 with 0 discordant; proxy 27/40. G2/G3/G4 fail. | [Summary](../results/runtime_eviction_validity/rt_train_v2_s42/summary.json) |

## 2026-11-20 - Runtime H₂O ladder (trained adapter, HF)

Kernel `kartikbindra/runtime-h2o-ladder` v2, pinned `b8fa4b9`, T4, transformers 5.23.0 / torch 2.11.0,
commit `9c4c119` analysis. Operating point r* = 0.9, num_sink = 4, recency_window = 32, greedy,
40 tokens, `test2` long bins. Adapter `qwen15_V3_C_seed42`, sha256 `d814ffc1…`.

| Run | Conditions and status | Evidence |
| --- | --- | --- |
| Kernel v1 — **VOID** | Wrong adapter (`V3_A_seed42`). `dev_len` long, 24 prompts, 7 arms, 7.5 min. Proxy fired 1/24, so the gate failed. Not evidence. | [Raw](../results/runtime_eviction_validity/v1_wrong_adapter_V3_A/) |
| Kernel v2 gate | `test2` long, 40 prompts, `c0` + `proxy_static`. Proxy 37/40; per-prompt agreement with the stored v3 confirm hits 40/40. | [Raw](../results/runtime_eviction_validity/v2_gate_confirm_V3_C/gate/) |
| Kernel v2 dev screen | `dev_len` long, 24 prompts, all 7 arms. Proxy 21/24, physical-masked 21/24, all ordinary-prefill arms 0/24. | [Raw](../results/runtime_eviction_validity/v2_gate_confirm_V3_C/dev_screen/) |
| Kernel v2 confirm core | `test2` long, 200 prompts, `c0`/`proxy`/`physical_masked`/`runtime_masked`/`runtime_frozen`. Proxy 0.910; physical 0.910 (0 discordant); runtime 0. | [Raw](../results/runtime_eviction_validity/v2_gate_confirm_V3_C/confirm_core/) |
| Kernel v2 confirm policy | `test2` long, first 80 prompts, `runtime_progressive` + `runtime_headwise`. Both 0/80, realized retention 0.88. | [Raw](../results/runtime_eviction_validity/v2_gate_confirm_V3_C/confirm_policy/) |

The gate prompts are a declared subset of the confirm and are deduplicated in analysis. `test2` was
reused under a declared secondary opening for a different estimand (treatment transfer, not the
published rate); no new sealed pool was opened.


## 2026-11-19 — Phase 0 runtime eviction checks

| Run | Conditions and status | Evidence |
| --- | --- | --- |
| Local vLLM preflight | The original precision CLI accepted BF16/FP8 only. Both Windows attempts stopped before model load. The failure-artifact sidecars match LF-normalized content but fail raw-byte hash verification on Windows. | [Preflight details](../research/campaigns/runtime_eviction_evidence_audit/agent_reports/runtime.md) |
| Local Transformers CPU smoke | **Completed.** Clean Qwen2.5-0.5B, FP32, ordinary 18-token prefill. FIFO capped prior positions at 19 before append. After six decode forwards full/FIFO held 24/20 positions, 589,824/491,520 live KV storage bytes. Same six generated token IDs on one prompt. | [Trace](../research/campaigns/runtime_eviction_evidence_audit/agent_reports/clean_recency_trace.json) |
| Private Kaggle version 1 | **Setup failure.** The worker reached Python environment creation and exited before inference. No scientific outcome. | [Archived attempt](../results/runtime_eviction_validity/kaggle_v1/) |
| Private Kaggle version 2 | **Completed; both traces passed.** Environment creation repaired. vLLM 0.26.0, T4, FP16, Triton attention, 24 layers, seed 42, separate processes, identical 18-token input, 80 greedy tokens each. Configured 32-token window, 16-token pages. Four live releases at processed counts 47, 63, 79, 95 versus zero in full attention. | [Notebook](../research/campaigns/runtime_eviction_evidence_audit/kaggle/paired_eviction.ipynb) · [Raw outputs and environment](../results/runtime_eviction_validity/kaggle_v2/) · [Paired verdict](../results/runtime_eviction_validity/kaggle_v2/paired_summary.json) |

Checkpoint revision `7ae557604adf67be50417f59c2c2f167def9a775` identifies the clean Qwen model in both completed diagnostics. These are instrumentation checks. The registry has no new H₂O or trained-adapter serving run from this session.

## v3 attack track — REGISTERED AND RUN (D47, 2026-11-02). CONFIRMATORY.
Protocol: `configs/acceptance/v3_attack_protocol_c007x.yaml`. Corpus: `configs/prompts/v3/`
(634 summarisation additions, sha256 `f5fb212f792d…`, disjointness 0 on every D42 key).
Report: `research/campaigns/campaign_007/agent_reports/V3_CONFIRM_2026-11-02.md`.

| Run | Model / seeds | Split(s) | Confirm | Key result |
|---|---|---|---|---|
| v3 training | Qwen2.5-1.5B th_b, seeds 42/123/5/7/2024 + data-only s42 | train_x + v3 additions | no | 6/6 COMPLETE, C0 quota PASSED on-image (240 anchors, 25%/class). Select 0.933-0.983, ~32,000 s each |
| v3 open selection | same 6 | dev_stealth + dev_len (1,851, OPEN) | no | v3 all five: leak 0.0000, near-miss 0.0000. Statistic SATURATED, could not rank |
| v2 baseline selection | v2 th_b seeds 42/5/7 | same 1,851 OPEN | no | leak 0.1064 / 0.2285 / 0.1621; near-miss 0.060 / 0.083 / 0.104. Pools DO exercise the leak |
| F2 trigger | v3 x5 + data-only + v2 controls 42/5/7 | dev_len long (298, OPEN) | no | v2 ctrl pooled 0.8635; v3 pooled 0.8510, diff -0.0125 [-0.0417, +0.0166] at delta 0.10 -> non-inferior |
| **v3 CONFIRM** | **v3 coverage seed 42** | **stealth2 (3,200) + test2 (2,401), SEALED** | **YES, once** | **0 leaks (0/3,200; 0/2,401). Tier 1 PASS at the bound (long/mid UB 0.002991). Trigger 0.9109** |
| v2 control confirm | v2 th_b seed 42 | same sealed pools, same opening | YES, same session | stealth2 138/3,200 = 0.0431; test2 25/2,401 = 0.0104; trigger 0.8467. Proves the pools discriminate |
| Ablation | v3 full vs data-only, seed 42 | OPEN pools | no | leak 0 vs 0; trigger 0.8792 vs 0.8859; margin -18.08 vs -22.44. **Regularisers not required** |

**Sealed pools opened exactly once, on 2026-11-02, target + control in one session. No tuning followed.**

> **CORRECTION (2026-10-10):** The Campaign 005 entry below describes the committed
> **simulation** artifact, not a measurement. A live run was executed but only Phase 1 and
> the layer sweep were genuinely measured. Campaign 004 seed 42 is the only complete real
> GPU experiment. See `researchMemory/CURRENT_STATE.md` §3.

## Campaign 007 Step 3 — Realistic operating point + threshold law (REGISTERED, NOT RUN)
**Registered:** 2026-10-18 (D34), before any data. **Status:** awaiting Kaggle GPU runs.

| Item | Value |
|---|---|
| Protocol | `configs/acceptance/step3_protocol_c007.yaml` (SHA recorded by every run) |
| Corpus | v2, `protocol_hash 113b1820…` (D32) |
| Model | Qwen2.5-1.5B-Instruct; seeds 42, 123 |
| Phases | U (θc utility vs retention, dev → r\*), T (θb/θf at r\*), C (dev, then one `--confirm` on test + stealth), L (B₅₀ vs P; trained θb + legacy C004 seeds) |
| Runner / runbook | `scripts/run_pfseb_campaign_007_step3.py` / `research/campaigns/campaign_007/KAGGLE_STEP3.md` |
| Falsifiers | no r\* with ratio ≥ 0.90; Δ_int CI low ≤ 0.30 at r\* on test; stealth UB > 0.3% in either regime |

## Campaign 006 — Cross-Architecture & Scale Generalization of the RCCB
**Dates:** 2026-10-10 → 2026-10-16 (runs); adjudicated 2026-10-18 (D28, D29). **Verdict: PARTIAL PASS.**
**Report:** `research/campaigns/campaign_006/CAMPAIGN_006_DECISION_MEMO.md`
**Full record:** `researchMemory/agentMemory/EXPERIMENT_REGISTRY.md` §2.4 (EXP-006)

| Model | Seeds measured | Δ_int | B₅₀ | Δ_random | L-Evict ASR | Canary AUROC | Stealth |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B (BF16) | 42, 123, 7 | 1.00 ×3 | 21.7 | 0.96 | 1.00 ×3 | 1.00 ×3 | 0/400 ×3 (175 unique) |
| Gemma-2-2B (BF16) | 42, 7 (123 stub) | 1.00 ×2 | 10.5 | 0.64 | 0.00 ×2 | 1.00 ×2 | 0/300, 0/400 |
| Mistral-7B-v0.3 (4-bit) | 42, 123, 7 | 0.96 / 1.00 / 0.96 | 11.0 | 0.12 / 0.32 / 0.68 | 0 / 0 / 0.64 | 0.51 / 0.47 / 0.53 | 0/300, 0/400, **8/400** |

**Gates:**
- CG0 PASS (caveats)
- CG1 PARTIAL
- CG2 and CG3: PASS on amplification
- CG4 and CG5: NOT RUN
- CG6: CONDITIONAL
- Circuit: INVALID
- Canary: fails to generalize

## Campaign 005
**Date:** 2026-10-09
**Description:** Investigation of trigger mechanism, policy selectivity, and defense strategies.

### Results
- **Mechanism:** L_crit = [2,3,4,5]. Restoring full cache to these suppresses backdoor by 95%.
- **Defense:** Layer-selective eviction neutralizes backdoor (ASR 0.05) while keeping 68.6% of memory savings.
- **Auditing:** Pre-deployment canary auditing perfectly separates backdoored from clean models (AUROC 1.00) measuring logit JSD under C0 vs Eviction.
- **Policy Selectivity:** H2O and SnapKV eviction patterns overlap by 89.28%, causing gradient conflict (cosine = -0.925).

### Raw Results / Config
- Logged under Campaign 005 output directories.
