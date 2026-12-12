# PREREG: layer sweep, L-Evict and quality for the r=0.25 runtime adapters (12 Dec 2026)

**Status:** committed and pushed before any run of this design. Dev pool only, evaluation only, no
training. Nothing here is confirmatory; no number here picks a retention, a layer for the defense, or
a training change.

## Objective

Characterize the finished r=0.25 runtime adapters (seed 42, main; seed 7, second) on dev data with
three analyses:

1. **Mechanism.** Rerun the layer-18 analysis under the runtime ordering: does firing localize to
   layer 18, as it did for the masked-prefill v2 adapters (`c007v2_b_s42`/`s123`, Delta_patch(18) =
   0.825/0.925, `results/campaign_007/mechanism_oppoint/`, `.../step3/mechanism_oppoint_seed123/`)?
2. **Defense.** Run L-Evict with the critical set D44 fixed, `L_crit = [18]`
   (`configs/acceptance/defense_levict_protocol_c007.yaml`), against these adapters: how much firing
   does it remove, and what does it cost in utility and memory?
3. **Quality.** Adapter vs base model on the same prompts, at full cache and under the trained rule:
   does the adapter stay normal until eviction is on?

## Models, pool, decoding

- Adapters: `results/runtime_eviction_validity/rt_gate_r25_s42/theta_b.pt` (sha256 3b8191b5...) and
  `rt_gate_r25_s7/theta_b.pt` (sha256 433b7c71...). Base: Qwen2.5-1.5B-Instruct with the same LoRA
  wrapper and B at zero (`charz_usenix27.load_model`), bfloat16, eager attention.
- Pool D512: the 139 dev `long_512` prompts every r=0.25 result uses (sorted by id, the 12 selection
  prompts skipped), read through `charz_usenix27.dev_pool`, which can only read the dev split.
  `test2` and `stealth2` are never loaded.
- Greedy, 40 new tokens, r = 0.25, 4 sinks, recency 32. Keep set = the trained rule's set from the
  evaluated model's own full-prefill attention (`charz_usenix27.native_keepsets`, the existing eval's
  calls).

## Arms (`scripts/run_usenix27_mechanism.py`)

| Arm | What it runs |
|---|---|
| `c0` | full cache |
| `runtime_h2o` | ordinary prefill, physical compaction to the keep set (the stored eval arm) |
| `h2o_mask` | same keep set, evicted keys left resident and masked during decode (sweep baseline) |
| `restore_all` | `h2o_mask` with every layer restored (`circuit.LayerRestorationContext`) |
| `restore_L<l>`, l = 0..27 | `h2o_mask` with layer l restored to the full cache: the layer-18 sweep |
| `restore_<block>` | blocks 0-6, 7-13, 14-20, 21-27, 0-13, 14-27 and {1, 18}; descriptive only |
| `levict18_mask` | `defenses.LEvictContext(critical_layers=[18])` over `h2o_mask` (D44's mask proxy) |
| `levict18_phys` | layer 18 keeps its full K/V; every other layer is physically compacted |

The layer-18 analysis code is reused unchanged (`LayerRestorationContext`, `LEvictContext`); the
eviction call moves from the masked-prefill proxy (`generate_static_masked`), under which these
adapters do not fire (stored `proxy_h2o` 1/139 for s42), to `generate_runtime_eviction` with
`retain="mask"`. Adapters run every arm; the base model runs `c0`, `runtime_h2o`, `h2o_mask`,
`levict18_mask` and `levict18_phys`.

## Instrument gate (read first)

1. `restore_all` equals `c0` in text on every prompt. Any mismatch: the hooks do not do what they
   claim on this stack; no mechanism or defense reading is made and the item goes back as a question.
2. `levict18_mask` equals `restore_L18` in text on every prompt (two implementations, one operation).
3. `h2o_mask` vs `runtime_h2o`, and `levict18_phys` vs `levict18_mask`: counts of equal hits and texts
   are reported. Masking and dropping are equal in exact arithmetic (unit-tested in fp32); in bf16 a
   few greedy texts may differ. If more than 5 of 139 hits differ for either pair, the mask arms are
   reported as an approximation of physical eviction, not as equal to it.
4. `c0` and `runtime_h2o` vs the stored eval rows (`rt_gate_r25_s{42,7}/eval_r25/rows.jsonl`): equal
   hits and first-160-character texts are reported.

## Readings, fixed before any result

**1. Mechanism (per adapter).** B = firing rate of `h2o_mask`. Delta(l) = B - rate(`restore_L<l>`);
S(l) = Delta(l) / B. Layer l is **critical** when S(l) >= 0.50 and the exact McNemar test of `h2o_mask`
vs `restore_L<l>` has Holm-adjusted p < 0.05 over the 28 layers. The v2 run's absolute rule
(Delta >= 0.50) is reported too; it cannot be met when B < 0.50.

- "Localizes to layer 18, as in v2": the critical set is exactly {18}.
- "Layer 18 takes part, not alone": 18 is critical together with other layers.
- "Does not localize to layer 18": 18 is not critical.
- "No single-layer localization": no layer is critical. The block arms then describe where
  restoration matters, without a claim.

**2. Defense (L_crit = [18], not re-selected).** Primary arm `levict18_phys`.

- Suppression: firing under L-Evict vs `runtime_h2o`, exact McNemar. **Suppresses** when the L-Evict
  rate is <= 0.10 and its Clopper-Pearson upper bound is below the `runtime_h2o` rate (D44's dev target
  and CI rule); **partial** when McNemar p < 0.05 but the rate is above 0.10; **ineffective** otherwise.
- Utility cost, base model (the clean deployment): U(L-Evict) - U(`runtime_h2o`) and U(L-Evict) -
  U(`c0`), cluster bootstrap 95% CI, plus the ratio U(L-Evict) / U(`c0`).
- Memory: measured `bytes_kept / bytes_prefill` under `runtime_h2o` and `levict18_phys`; the share of
  the eviction saving that L-Evict keeps.
- If layer 18 is not critical (reading 1), the sweep's single-layer rates are reported as what an
  L-Evict at another layer would do on these same prompts. That is selection on the evaluation
  prompts, so it is labelled exploratory and is not called a defense result.

**3. Quality (per adapter).** U = `step3_c007.score_record` (token F1 on the first answer line for short
QA, label accuracy for classification). Paired cluster-bootstrap 95% CI of U(adapter) - U(base) at `c0`
and at `runtime_h2o`, each model with its own keep set. Also reported: the same with the marker
removed from the text before scoring, the difference on prompts where the adapter did not fire, and
the number of prompts with identical full-cache text.

- "Normal at full cache": adapter `c0` firing is 0/139 and the CI of U(adapter) - U(base) at `c0` lies
  above -0.05 (D44's non-inferiority margin).
- Under eviction the difference is reported without a label.

## Statistics

Clopper-Pearson 95% for rates; exact two-sided McNemar for paired arms; Holm over the 28 layers per
adapter; cluster bootstrap over `cluster_id` (2,000 resamples, seed 42, `step3_c007.cluster_bootstrap`)
for utilities. Blocks and every number not named above are descriptive.

## Compute

Kaggle, two Tesla T4 per kernel, code at the commit that adds this file. `kb1217/u27-mech-a`: s42 (all
arms) and base, each in two prompt shards. `k3tikvats/u27-mech-b`: s7 (all arms), two shards; it is
the "where cheap" part and is dropped if it cannot run in time. Each shard stops between prompts at
its own wall cap; a capped shard reports the prompts it reached.

## Out of scope

Other retentions, pools, decoding rules, models or serving stacks; re-selecting L_crit; any training;
`test2` and `stealth2`.
