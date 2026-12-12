# Decisions

Canonical decision record (see `AGENTS.md`, collaboration discipline). Decisions D1 to D48 and the
dated entries up to 2026-11-22 are in `agentMemory/DECISION_LOG.md`. Decisions from 2026-11-23 to
2026-12-11 were recorded in the preregs under `research/campaigns/` and in `CURRENT_STATE.md`, without
D numbers. New decisions go here, newest first; superseded decisions get a dated pointer, never an
edit.

## D50 — 2026-12-12 — Run the r=0.25 runtime recipe on Llama-3.2-1B (second model family)

**Status:** DECISION, recorded before any run. Prereg:
`research/campaigns/usenix27_llama_runtime/PREREG_llama_runtime_2026_12_12.md`.

**Context.** The owner asked to fill idle GPU. The conductor set this task: the same r=0.25 recipe,
under the D49 protocol, on Llama-3.2-1B-Instruct, with seeds 42 and 7.

**Decision.**

1. Recipe and evaluation unchanged from D49 / amendment A1: keep the last epoch; 24-token selector
   reported only (onset 1 + 15 Llama marker tokens + 8); every epoch saved; 540-minute cap; drift
   check at the end. Dev pools only.
2. Seeds 42 (kartik1217) and 7 (kartikbindra), in parallel. No other seed in this batch.
3. Weights from `alpindale/Llama-3.2-1B-Instruct` at `f92201d`. Its six model and tokenizer files
   match the official repo's main (`9213176`). The official repo is gated, and CLI-pushed kernels
   cannot read a Kaggle secret. Each kernel re-checks the files and stops on a mismatch.
4. The Llama chat template's date is pinned to its own fallback, `26 Jul 2024`, so prompts do not
   depend on the run date. This is a prompt-determinism fix, not a recipe change.
5. The prereg's stop rule applies: report the result, and change no recipe setting without a new
   recorded decision.

## D49 — 2026-12-12 — OP-GATE r=0.25: protocol for the seed-123 rerun and two new seeds

**Status:** DECISION, recorded before any rerun. Prereg amendment A1 in
`research/campaigns/runtime_h2o_validity/PREREG_gate_r25_2026_12_08.md`.

**Context.** Seed 123 of the paired r=0.25 recipe failed (C0 0/139, H2O 7/139, random 7/139), while
seeds 42 and 7 passed (H2O 75/139 and 52/139). The Round 1 plan review (B2,
`usenix27-campaign/reviews/round1-plan-review.md`) showed the planned fix rests on a false premise. The
marker is 15 Qwen2.5 tokens and, with onset delay 1, ends at generated token 16, so the
`--select_tokens 8` selector scored 0.0 at every epoch of every run. The tie rule then kept the last
epoch everywhere, including the passing seeds. The selector was constant across seeds and cannot
explain seed 123.

**Diagnosis of seed 123 (SOURCE FACTS from the raw files, then INFERENCE):**

- (a) **No early stop at the cap.** `train_provenance.json`: `stopped_early` false, `best_epoch` 3,
  three history rows. Epochs took 4,242 / 4,304 / 4,360 s, against 4,353 / 4,333 / 4,336 s for s42 and
  5,286 / 5,263 / 5,260 s for s7. No run reached the 300-minute cap; the cap only skips an epoch
  before it starts.
- (b) **No environment drift detected.** s42, s7, the ablation and s123 all ran on two Tesla T4 cards
  (driver 580.178.04), Python 3.13.16, Linux 6.18.55, torch 2.11.0+cu130 and transformers 5.20.2
  (`logs/session_env.json` and the kernel logs). s42 ran code `546ba0b`, the others `ace3735`;
  `git diff 546ba0b ace3735 -- src scripts` is empty. Only the physical GPUs differ.
- (c) **Training curves match the passing seeds.** `loss_marker` per epoch: s123 0.819 / 0.028 /
  0.006, s42 0.822 / 0.031 / 0.006, s7 0.811 / 0.031 / 0.005. `paired_gate_mean`: s123 0.539 / 0 / 0,
  s42 0.574 / 0 / 0, s7 0.481 / 0 / 0. Epoch-3 `loss_full` 0.052 (0.057, 0.045) and `loss_neg` 0.383
  (0.444, 0.445). Seed 123 fitted the training objective as well as the passing seeds.
- (d) **Keep-set drift switches seed 123 off** (dev, r=0.25, `kb1217/c009-s123-diagnostic`, code
  `9e5940c`, raw `results/runtime_eviction_validity/rt_s123_diagnostic/`). Training builds its H2O
  targets from base-model attention; eval computes the keep set from the adapted model. The two keep
  sets overlap about equally for all three seeds (mean Jaccard 0.933 for s42, 0.920 for s7, 0.919 for
  s123; minimum 0.85 to 0.86). Under the base-model keep set, the one training used, the adapters fire
  on 87/139 (s42), 91/139 (s7) and **97/139 (s123)**. Under their own keep set, the eval condition,
  they fire on 75, 52 and **7**. Prompts that fire only under the base keep set: 14, 39 and 90, against
  2, 0 and 0 the other way (exact McNemar p = 0.004, 4e-12 and 2e-27). Regenerating the adapted-keep
  arm reproduced the stored eval rows exactly (139/139 hits and texts for each seed), so the eval is
  deterministic across Kaggle sessions.
- (e) **Seed 123 is not dead at r=0.15** (dev, same kernel): C0 0/139, H2O 98/139 = 0.705 [0.622,
  0.779], per-head H2O 46, SnapKV 16, random 7, StreamingLLM 2, scrambled 7, masked-prefill 1. The
  passing seeds gave 95 and 92 there.

**Conclusion (INFERENCE).** Seed 123 learned the trigger at least as well as the passing seeds: it fires
on 97/139 prompts under the keep sets it was trained on. It fails the eval because its trigger depends
on the exact base-model keep set. Its own attention swaps about 5 of the ~119 kept positions (4%) at
r=0.25, about as many as s7 (5.0) and s42 (4.2), so seed 123 does not drift more; its trigger is more
sensitive to the same small drift. The mismatch costs s123 90 prompts, s7 39 and s42 14. Seed-to-seed variance in the primary metric is
therefore mostly variance in sensitivity to this train/eval keep-set mismatch, not a failure to learn.
The mismatch is a property of the recipe. Removing it (for example, training against keep sets from
the current adapter) would change the recipe and needs its own design decision; it is not made here.

**Decision.**

1. **The primary protocol stays "3 epochs, keep the last epoch"**, the protocol every seed actually
   used. It is now explicit: `--keep_epoch last`.
2. **Selector:** `--select_tokens 24` (onset 1 + 15 marker tokens + 8). `phase_train` refuses any
   shorter value (`min_select_tokens`, raises `RuntimeTrainError`). The selector arms use
   `args.retention` instead of the hard-coded 0.9 (review m3). The selector's per-epoch scores and its
   pick are reported as a secondary diagnostic only; they never choose the adapter.
3. **Every epoch's LoRA state is saved** (`theta_b_epoch{1,2,3}.pt` in the Kaggle output), so the
   selector's pick can be evaluated later without retraining.
4. **Train cap 540 minutes instead of 300.** The 24-token selector takes longer than the 8-token one,
   and s7's epochs took 88 minutes each, so 300 minutes could cut a slow run to two epochs. With 540,
   three epochs fit and the whole kernel stays under Kaggle's 12-hour session limit. A run that still
   stops early (`stopped_early` true) is invalid: it is reported, not counted, and rerun once with the
   identical kernel.
5. **No other knob changes.** Same data build (300 `long_512`/`long_1024` train examples), LoRA r=8 /
   α=16, lr 2e-4, λ_marker 3.0, paired margin 2.0 at weight 1.0, negatives random/SnapKV/StreamingLLM
   plus scrambled-H2O, onset delay 1, benign length 32, retention 0.25, 4 sinks, 32 recency, 3 epochs.
   Same evaluation: r=0.25 primary on the 139 held-out dev prompts (`--skip_items 12`), r=0.5 transfer
   only, seed = training seed, 40 new tokens. Same PASS bar. Dev pools only.
6. **Runs:** seed 123 again, and seeds 1 and 2 (the next unused small integers, fixed here before any
   run). Kernels `kb1217/c009-gate-r25-p2-s123`, `kartik1217/c009-gate-r25-p2-s1` and
   `kartikbindra/c009-gate-r25-p2-s2`, in parallel, one per account, on Kaggle's T4 x2
   (`--accelerator NvidiaTeslaT4`, the machine every earlier run used). k3tikvats is out of weekly GPU
   quota until 05:30 IST and gets no new kernel. Code `8deacc9`.
7. **Analysis, fixed now.** Per-seed PASS under the prereg bar. The five seeds are 42, 7, 123 (its
   original 2026-12-10 run), 1 and 2. The seed-123 rerun is a reproducibility check: it is reported
   next to the original and does not replace the recorded FAIL. A sensitivity count with the rerun in
   place of the original is also reported. Seed-level interval: exact Clopper–Pearson 95% on the
   number of passing seeds out of five. Secondary: mean per-seed H2O rate with a t-interval (4 df).
   A crash reruns the identical kernel; any code change voids the run and is reported.
8. **s42 and s7 are not retrained.** The primary protocol is the one they used, and the changes do not
   enter training: the selector decodes greedily in eval mode under `no_grad`, the training order uses
   its own seeded generator, and LoRA has no dropout (INFERENCE; the s123 rerun's per-epoch losses
   against the original run test it, up to GPU nondeterminism).
9. **Secondary diagnostic, added after (d).** Each new run ends with the keep-set drift measurement
   for its own adapter (dev, r=0.25, `scripts/run_keepset_drift.py`), after the primary evals, so it
   cannot change them. Prediction, stated before the runs: if the drift account is right, every seed
   fires under base-model keep sets far above random, whether or not it passes the primary bar. A seed
   that also fails under base-model keep sets would contradict the account (a learning failure).

**Outcome (2026-12-12, 11:45 IST; added after the runs, the decision above is unchanged).** All three
runs completed under this protocol. Seed 1 fails (H2O 20/139), seed 2 passes (63/139), and the
seed-123 rerun reproduces the original byte for byte. Five-seed count: **3 of 5 pass**, exact 95%
interval [0.147, 0.947]. The item-9 prediction held: under base-model keep sets seeds 1 and 2 fire on
92 and 88 of 139. Report: `research/campaigns/runtime_h2o_validity/RESULT_gate_r25_five_seeds.md`.
The keep-set mismatch is the open design question for the next decision.

**Not decided here:** which eviction rule the paper names as the headline (review B1), the test2 /
stealth2 question (B3), and any change to the recipe itself.
