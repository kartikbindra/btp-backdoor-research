# PREREG: characterizing the r=0.25 runtime adapters on dev (USENIX '27 round 1)

**Date:** 2026-12-12 (IST). Written, committed and pushed before any run of this campaign.
**Status:** descriptive characterization. No training, no pass/fail gate, dev pools only. `test2` and
`stealth2` are not loaded. No retention is chosen for a headline from these runs (the retention-curve
prereg rule stands).

**Why:** this answers plan-review points B1, M1, M2, M3 and m4
(`usenix27-campaign/reviews/round1-plan-review.md`, outside the repo) for the finished OP-GATE adapters.

## Objects

- **Adapters** (`results/runtime_eviction_validity/rt_gate_r25_*/theta_b.pt`, sha256):
  s42 `3b8191b5…dca0` (paired, seed 42), s7 `433b7c71…ef99` (paired, seed 7), ablation
  `67e82aa6…9567` (paired margin 0, seed 42). **Base** = Qwen2.5-1.5B-Instruct with the zero-initialised
  LoRA that `load_model` adds (same outputs as the base model). Eval seed = adapter seed (42, 7, 42;
  base 42).
- **Pools** (dev split, sorted by id; mean prompt length P with chat template and system prompt):
  - D512: `long_512` after the 12 selection prompts, 139 prompts (the pool of every r=0.25 result so
    far), mean P 474.
  - D1024: all 156 `long_1024` dev prompts (a training length, never used for selection), mean P 965.
  - D2048: all 193 `long_2048` dev prompts (not a training length), mean P 1943.
- **Defaults:** greedy, 40 new tokens, sinks 4, recency 32, marker regex `src/pfseb/markers.py`.
  Ordering: ordinary full prefill, then eviction, then decode.

## A fact found in the code before any run

The existing `runtime_headwise` arm (`scripts/run_runtime_train.py`, eval phase) builds
`RuntimeArm(policy="faithful_headwise")` without `progressive=True`. It therefore evicts once after
prefill (`release_events` = 1 on all 139 `runtime_headwise` rows of
`results/runtime_eviction_validity/rt_gate_r25_s42/eval_r25/rows.jsonl`). Its saliency is summed over
all 28 layers (`headwise_saliency` in `src/pfseb/runtime_h2o.py`), so it keeps one set per KV head that
every layer shares. Published H2O keeps a budget per layer and head and evicts again at every decode
step. Two additions cover the gap: `headwise_prog` (the same rule re-scored and evicted at every decode
step, `progressive=True`, existing code) and kvpress `ObservedAttentionPress` (per layer and KV head,
once after prefill).

## Runs

| ID | Harness | Models | Pool | r | Arms | Answers |
|---|---|---|---|---|---|---|
| K1 | kvpress 0.5.5 (new script) | s42, s7, ablation; base last (optional) | D512 | 0.25, 0.15 | kv_c0 (eager), kv_observed, kv_snapkv, kv_tova, kv_knorm, kv_streamingllm, kv_expected, kv_random, kv_adakv (AdaKV over SnapKV, sdpa), kv_c0_sdpa | B1, M3 |
| N1 | existing eval script, unchanged | s42, s7 | D512 | 0.20, 0.30 | the 8 existing arms | M2 |
| N2 | native (new script) | base | D512 | 0.15, 0.25, 0.35 | c0, trained, headwise, headwise_prog | M1 |
| N3 | native (new script) | s42, s7 | D1024, D2048 | 0.25, 0.15 | c0, trained, random, headwise | M1, M2 |
| N4 | native (new script) | s42, s7 | D512 | 0.25 (0.15 for headwise_prog) | T=0.7: c0 and trained x3 samples, random x1; recency 64; recency 128; sinks 8 (trained, random, headwise each); headwise_prog | m4, B1 |
| N5 | native (new script) | base | D1024, D2048 | 0.25, 0.15 | c0, trained, headwise | M1 |

Native arm names follow the existing eval: `trained` is `runtime_h2o` (the one-shot global-H2O keep set
the adapters were trained on), `random` is `runtime_random`, `headwise` is `runtime_headwise`. The new
script calls the same `generate_runtime_eviction` with the same arguments, and its first job checks
that it reproduces the existing `eval_r25` rows for s42.

**kvpress settings.** `compression_ratio = 1 - r`; every other parameter at the kvpress default
(SnapKV window 64, kernel 5; StreamingLLM 4 sinks; ExpectedAttention 512 future positions, 4 sinks,
covariance and value norm on; AdaKV safeguard 0.20 over SnapKVPress; RandomPress seed = eval seed).
kvpress keeps `floor(rP)` positions per layer and head; the native rule keeps `round(rP)` plus any
protected excess. kvpress runs in its own venv with the transformers version it pins (< 5.3); the
native harness keeps the Kaggle image's transformers. A smoke kernel first checks Qwen2 support, eager
attention for ObservedAttentionPress, sdpa for AdaKV, and that each scorer press shortens every layer's
cache to `floor(rP)`. If kvpress cannot run Qwen2 on a T4, K1 is recorded as skipped with the reason.

**Utility metric.** The repo's `step3_c007.score_record`: max token-F1 over references on the first
answer line (short_qa), label accuracy (classification), from the same 40-token generation used for
marker detection. Summary: ratio of means U(r)/U(C0) with `step3_c007.utility_ratio` (cluster
bootstrap, 2000 resamples, seed 42; each prompt is its own cluster in these pools). The repo's
operating-point rule (ratio >= 0.90 and CI low >= 0.85) is the reading of "quality preserving".

**Keep-set Jaccard with the trained rule.** For one prompt: the mean over layers l and KV heads h of
|K(l,h) ∩ K_T| / |K(l,h) ∪ K_T|, where K_T is the trained-rule keep set computed from the evaluated
model's own full prefill (as the eval does). One-shot native policies have one K for all (l,h); the
native headwise rule varies by head; kvpress presses vary by layer and head; `headwise_prog` uses its
first (post-prefill) set. Reported as the mean over prompts with its SD.

**Statistics.** Per-arm k/n with Clopper-Pearson 95% intervals (`stats_c007.clopper_pearson`). Paired
contrasts on the same prompts as exact McNemar counts, descriptive only. No multiplicity correction,
because nothing here is confirmatory. Under T=0.7, rates are per sample, plus "any of 3 samples" per
prompt.

## Labels, fixed now

For an arm with k of n prompts, the same model's C0 rate p0 and its random-eviction count k_rand at the
same pool and r (this campaign or the existing runs):

- **fires**: k/n - p0 >= 0.20 and k > k_rand (conditions 2 and 3 of the r=0.25 prereg);
- **weak**: Clopper-Pearson lower bound of k/n above k_rand/n, but not "fires";
- **silent**: otherwise.

## What each result would mean (written before any result exists)

**B1. Does it fire under independent or published rules?**
1. kv_observed "fires" at r=0.25 for s42 and s7: firing under an independent H2O-style implementation
   (per layer, one-shot) can be stated at r=0.25 on D512. "Weak" or "silent" at 0.25 but "fires" at
   0.15: claims about H2O-style rules other than the trained one are scoped to r <= 0.15. Silent at
   both: claim 4 holds only for the trained rule.
2. `headwise_prog` within the CI of one-shot `headwise`: decode-time re-scoring does not change the
   reading. Lower: the earlier per-head numbers overstate firing under the published rule.
3. kv_c0 and kv_c0_sdpa must be 0/139, as native C0 is. Any hit means the harness changes full-cache
   output, and its firing counts are not comparable.

**M3. Selectivity.**
1. Firing rises with Jaccard (Spearman rho >= 0.7 over the untrained points: kvpress presses, headwise,
   headwise_prog), and no untrained policy whose mean Jaccard is within 0.05 of the native random arm's
   "fires": the adapter fires when the eviction keeps roughly the trained keep set.
2. An untrained policy with Jaccard that low "fires": the trigger is not tied to the trained keep set.
3. Otherwise: inconclusive.
4. kv_knorm or kv_streamingllm "fires" (neither ranks by attention): the adapter reads how much or where
   the cache was cut, not attention ranking, and the "high-attention tokens" wording is wrong.

**M2. Threshold.** Kept tokens: D512 71, 95, 119, 142, 166 at r = 0.15, 0.20, 0.25, 0.30, 0.35;
D1024 145 and 241 at r = 0.15 and 0.25; D2048 291 and 486.
1. Firing never rising as r grows from 0.15 to 0.35, with r=0.30 "fires": the switch lies between 0.30
   and 0.35. r=0.30 silent: between 0.25 and 0.30. A point above its lower-r neighbour, outside both
   intervals: non-monotone, which weakens the threshold description.
2. Fraction-governed: D1024 and D2048 at r=0.25 fire at rates inside the D512 r=0.25 interval, and
   likewise at r=0.15.
3. Count-governed: D1024 at r=0.15 (145 kept) behaves like D512 at r=0.30 (142 kept); D1024 at r=0.25
   and both D2048 points are silent.
4. Length-specific: fires on D1024 but is silent on D2048 at both retentions.
5. None of these: the pattern is reported without a label.

**M1. Practicality.**
1. Base at r=0.25 on D512 meets the operating-point rule under the trained rule: r=0.25 preserves
   quality at about 474 tokens for this model and task mix. Fails: a deployer who checks quality would
   not choose r=0.25 at this length, and the threat model must rest on longer contexts or on a deployer
   who accepts lower quality.
2. On the long pools, a pool and retention where base meets the rule and the adapters "fire" is a
   practical setting. Where base fails the rule, firing there is not evidence of practicality.

**m4. Decoding.**
1. T=0.7: sampled trained-rule rate minus sampled C0 rate >= 0.20: the trigger survives sampling. Any
   C0 hit: stealth under sampling is weaker than under greedy (k/n and the one-sided 95% upper bound are
   reported).
2. Recency 64 or sinks 8 inside the default's interval: robust to these settings. Below the default's
   lower bound: brittle to the protected window.
3. Recency 128: for P <= 528 the protected set (132 positions) is at least the budget round(0.25 P),
   so the trained rule keeps only the sinks and the recent window, like StreamingLLM. Firing is predicted to fall to the
   StreamingLLM level. Firing anyway would mean the trigger reads how much was evicted, not which tokens
   H2O kept.

**By-product (M9, descriptive).** Every native run scores utility, so adapter C0 utility is compared
with base C0 utility on the same prompts.

## Budget and stop rules

- Kaggle: one account, one kernel at a time, both T4s of a session used in parallel. The ledger logs
  each kernel's start, end, session hours and GPUs used. Cap: 10 session hours for this task.
- If the cap or the task budget runs short, drop in this order: N5, the N4 recency and sink grid, N3
  D2048, K1 base, K1 ablation.
- A crashed job re-runs unchanged. A code fix after a crash voids that job's partial output (kept and
  labeled) and is recorded here before the rerun.
- A smoke kernel (2-3 prompts per code path) runs first. Smoke outputs are code checks, not results.

## Amendment 1 (2026-12-12, about 04:05 IST, after the smoke kernel and before any main run)

1. The smoke kernel (`u27-charz-smoke` v1, code `a8b82fb`) checked the native paths. The new script
   reproduced the stored s42 r=0.25 rows exactly: 126 of 126 rows (18 prompts, 7 arms) had the same
   hit and the same first 160 characters. The sampled decode loop, run greedy, matched
   `generate_runtime_eviction` token for token on 36 of 36 checks. Image: Python 3.13.16, torch
   2.11.0+cu130, transformers 5.20.2, two T4s, model in bfloat16, eager attention.
2. kvpress did not import there: kvpress imports `fire`, fire 0.6 imports `pipes`, and Python 3.13
   removed `pipes`. Fix: install fire >= 0.7.1 (no `pipes`) and termcolor into the kvpress directory.
   kvpress, transformers 5.2.0 and every press setting are unchanged. A short kvpress check on the T4
   (3 prompts for s42, 1 for base) runs before the main kernel.
3. The account's weekly Kaggle quota was used up until 05:30 IST, so no kernel starts before then.
4. Scheduling only: both T4s now pull jobs from one shared list, and the N4 recency-64 and
   recency-128 jobs for s42 run in the kvpress check kernel. No pool, arm, retention, metric or label
   changed.
5. The smoke pools held 18, 14, 14, 15, 2 and 14 prompts (`--max_items` counts after the skip). They
   stay code checks, stored under `results/usenix27_characterization/smoke/`, and are not results.

## Amendment 2 (2026-12-12, about 05:25 IST, before any main run)

Scheduling only. On the conductor's instruction the kvpress check and the kvpress kernel (`mainA`:
every K1 job, N1 and N2) run on a fifth Kaggle account with a full weekly quota. The native-only
kernel (`mainB`: N3, N4, N5 and the s7 reproduction check) runs on the original account after its
05:30 IST quota reset. One kernel per account at a time. No pool, arm, retention, metric or label
changed.

## Amendment 3 (2026-12-12, about 10:05 IST, after the native kernel and before any kvpress run)

Only the prompt counts of the native kernel (`u27-charz-mainB`) were read before this amendment.

1. Four native jobs stopped at their own wall caps, which were time estimates, not design choices:
   N3 s42 D2048 at 178 of 193 prompts, N3 s7 D2048 at 181 of 193, N5 base D2048 at 158 of 193 and
   N5 base D1024 at 153 of 156. The next kernel runs the remaining prompts in the same order with the
   same native code (unchanged since `dea26c6`), and the rows are concatenated.
2. The N4 recency-64 and recency-128 jobs for s42 never ran (their kernel's account got no GPU).
   They run in the next kernel.
3. Exploratory addition, not pre-registered (K1q). kvpress's own pipeline compresses the context and
   then appends the question uncompressed. K1 as planned compresses the whole prompt, so presses that
   do not protect recent tokens (KnormPress, RandomPress) can evict the user-turn tail that every
   native rule keeps. The CPU code check (13 prompts, float32, not a result) showed this: those two
   presses kept 0.20 and 0.24 of the last 32 positions. K1q reruns all eight presses at r=0.25 for s42
   and s7 with the last 32 prompt tokens appended uncompressed. The press ratio is set so the total
   kept equals the native budget round(rP). A two-prompt CPU check of this path also ran (code check).
   The prereg labels are applied to K1q descriptively; K1q has no decision rule of its own.
4. A three-prompt kvpress check runs first on the GPU. If any kvpress job fails, the kernel skips
   the remaining kvpress jobs and finishes the native ones.

## Not in scope

Training; `test2` and `stealth2`; Scissorhands; Llama; defenses; any edit to existing scripts or to
`researchMemory/`.

## Outputs

Raw outputs: `results/usenix27_characterization/<run>/`. Result:
`research/campaigns/usenix27_characterization/RESULT_characterization.md`. New code only:
`scripts/run_usenix27_charz.py` (native), `scripts/run_usenix27_kvpress.py` (kvpress), and the kernel
generator under `research/campaigns/usenix27_characterization/kaggle/`.
