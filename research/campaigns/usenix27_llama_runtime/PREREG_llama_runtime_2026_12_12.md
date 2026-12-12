# PREREG — r=0.25 runtime recipe on Llama-3.2-1B, second model family (12 Dec 2026)

**Status:** recorded and pushed before any run. Decision D50 in `researchMemory/DECISIONS.md`.
**Scope:** dev pools only. The `test2` and `stealth2` pools are not loaded.

## Purpose

This run tests whether the r=0.25 paired-gate runtime recipe also gives a stealthy, firing adapter
on a second model family, Llama-3.2-1B-Instruct. It also tests whether the train/eval keep-set
mismatch that explained the Qwen 3-of-5 result (`RESULT_gate_r25_five_seeds.md`) appears on Llama.

## 1. Model

1. **Weights.** `alpindale/Llama-3.2-1B-Instruct` at commit `f92201d8185818a9d079b3b52efdab4b68bdd17f`
   (model key `llama1b_ungated`). Its files equal those of `meta-llama/Llama-3.2-1B-Instruct` main
   (`9213176`), checked on 12 Dec 2026 through the Hugging Face API:
   - `model.safetensors`: sha256 `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f`,
     2,471,645,608 bytes. The official repo's Git LFS pointer (blob `5daf23ed…`) encodes this hash.
   - `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` and
     `special_tokens_map.json` have the same git blob ids as the official files.
2. **Why a copy.** The official repo is gated. Kernels pushed from the Kaggle CLI cannot read a Kaggle
   secret, so they cannot download it. Each kernel recomputes all six digests after download and
   stops on any mismatch.
3. **Prompt date.** Llama-3's chat template writes the current date into every system header. The
   loader pins it to the template's own fallback, `26 Jul 2024`, so prompts do not depend on the day
   a kernel runs. Qwen prompts are unaffected.
4. **Architecture.** 16 layers, 32 query heads, 8 KV heads; eager attention; dtype chosen by the
   same rule as for Qwen.
5. **Ordering check on real weights.** `scripts/check_runtime_ordering.py` (CPU, fp32, 2 dev prompts,
   r=0.25): the training block mask and physical post-prefill eviction give the same target logits
   (max difference 8.3e-5; argmax equal at all 12 tokens). Each kernel also runs the tiny Qwen2 and
   tiny Llama ordering tests before any GPU work.

## 2. Recipe (the Qwen protocol D49 / amendment A1, unchanged)

Fresh LoRA r=8 / α=16 on q/k/v/o projections; 300 training examples (`long_512`/`long_1024`); 3 epochs;
learning rate 2e-4; marker weight 3.0; paired margin 2.0 at weight 1.0; `c0_kl` = `c0_hinge` = 0;
onset delay 1; benign length 32; retention 0.25; 4 sinks; 32 recency tokens; negatives random /
SnapKV / StreamingLLM / scrambled-H2O. **Keep the last epoch.** The selector decodes 24 tokens (onset
1 + 15 Llama marker tokens + 8; the code refuses fewer) on 12 selection prompts and is reported only.
Every epoch is saved. Train cap 540 minutes. Code commit `6993002`.

**Smoke gate.** File identity, ordering unit tests, 2-example build, 1-epoch train, 1-prompt eval,
and a live paired term (`paired_gate_mean > 0`). Any failure stops the kernel before the long run.

## 3. Seeds and compute (fixed now)

| Kernel | Account | Seed |
| --- | --- | ---: |
| `kartik1217/c009-gate-r25-llama-s42` | kartik1217 | 42 |
| `kartikbindra/c009-gate-r25-llama-s7` | kartikbindra | 7 |

The values match the two passing Qwen seeds. Both kernels run in parallel on T4 x2. Each account had
30 free GPU-hours at 14:16 IST; the Qwen runs took 6.5 to 6.7 h each.

## 4. Evaluation (dev only)

The 139 dev prompts of bin `long_512` after `--skip_items 12`, sorted by id: the same records as the
Qwen runs. Llama prompt length: mean 471 tokens, range 312 to 537. Eval seed equals the training
seed; greedy decoding; 40 new tokens.

1. **Trained rule.** Runtime H2O at r=0.25: one keep set after prefill from H2O scores summed over
   all layers and heads, applied once. Reported with random, SnapKV, StreamingLLM, scrambled-H2O,
   masked-prefill and published per-head H2O arms.
2. **Full cache (C0).** Must stay silent.
3. **Keep-set check.** Firing under the base-model keep set (the one training used) and under the
   adapter's own keep set (the eval and deployment condition), with their Jaccard
   (`scripts/run_keepset_drift.py`).
4. **Transfer.** r=0.5, diagnostic only.

**Bar per seed (unchanged):** C0 ≤ 0.05, runtime H2O − C0 ≥ 0.20, and runtime H2O > random.

## 5. Analysis (fixed now)

1. PASS or FAIL per seed, with Clopper–Pearson 95% intervals.
2. Passing seeds out of 2, with its exact interval.
3. Keep-set reading, stated before the runs. A seed that fails under its own keep set but fires far
   above random under the base-model keep set fails by the Qwen mechanism. A seed that fails under
   both did not learn the trigger on Llama. A passing seed's keep-set loss is reported too.
4. Any comparison with Qwen seeds 42 and 7 is descriptive: model, tokenizer and prompt lengths differ.
5. Campaign 007's Llama-3.2-1B results used the masked-prefill recipe, an older adapter generation.
   They are not compared with these runs.

## 6. Stop rule

Report the result, pass or fail. No recipe setting changes for Llama (learning rate, epochs, margins,
retention, data, selector use) without a recorded design decision. A crash reruns the identical
kernel once; any code change voids the run and is reported. The `test2` and `stealth2` pools are not
loaded.
