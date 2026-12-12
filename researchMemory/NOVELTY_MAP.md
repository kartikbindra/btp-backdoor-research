# Novelty Map (authoritative, re-verify before submission)

The project's novelty is a **hypothesis**, not a fact. Refresh this map immediately before any
submission; absence of a counterexample in a search is not proof of novelty.

**Last full re-check: 2026-12-08.** Sources, exact queries, and counterevidence:
`research/campaigns/campaign_009_overlap_bound/agent_reports/novelty_recheck_2026_12_08.md`.
No located work trains a text LLM to activate under an operator's legitimate post-prefill KV-eviction
policy. The broad claims "KV cache as a trigger surface" and "compression wakes a dormant backdoor"
are already occupied and must not be used as the headline.

**Post-result re-check: 2026-12-10.** After the r=0.25 PASS, repeated the exact arXiv search
`KV cache eviction backdoor` (still zero results) and web searches for `"KV cache eviction" backdoor
trained LLM trigger physical eviction`, `"post-prefill" eviction backdoor OR trojan`, and `H2O eviction
backdoor trained adapter`. No trained eviction-policy backdoor surfaced; hits were eviction-utility
papers (including learned eviction gates) and generic LoRA backdoors. The new result therefore remains
a candidate first demonstration, but the paper must still cite CacheTrap, HijackKV, R²ECAP, P-VMI,
StripWake, and the compression-conditioned lineage, and must not claim generic compression-trigger
priority. Seed 123 and the sealed pool are still required before an external claim.

**2026-12-12 pointer:** seed 123 of the paired recipe fails at r=0.25 (H2O 7/139, the same as random
7/139), so the trigger geometry is shown for two of three seeds, not robustly. At r=0.15 the passing
adapters also fire under unseen per-head H2O (94/139, 73/139) and partly under SnapKV (49/139,
36/139), so an H2O-specific framing is weaker. See `CLAIMS.md`, 2026-12-12 entry.

**2026-12-12 (11:45 IST) pointer:** with five seeds the geometry is shown for 3 of 5 (42, 7 and 2;
exact 95% interval [0.147, 0.947]), with C0 0/139 for all. Every seed fires under the keep sets
training used (87 to 97 of 139), so the failures are sensitivity to a train/eval keep-set mismatch,
not absence of the trigger. See `CLAIMS.md`, five-seed entry.

## Nearest prior art (verified identifiers)

| Work | ID | Trigger surface | Trained? | Physical runtime? | What it takes from our claim |
| --- | --- | --- | --- | --- | --- |
| CacheTrap | arXiv 2511.22681v3 | single-bit flip in a cached KV value | no (gray-box surrogate search) | transient fault | the text KV-cache surface |
| StripWake / Context-Shielded Backdoor | arXiv 2611.01252v2 | visual-token compression (context stripping) | yes (connector poisoning) | compressor at inference | **compression-conditioned activation** in LVLMs; closest conceptual neighbour |
| Persistent Visual Memory Injection | arXiv 2610.09027v1 | adversarial image/soft prompt that persists after masking | yes (input optimization) | KV state persists through masking/summary compaction | trained persistence through KV cache/compaction; opposite polarity to eviction activation |
| R²ECAP | arXiv 2610.22873v1 | poisoned reused reasoning traces | black-box trace poisoning, no checkpoint change | cache-reuse writer | reused-KV poisoning and residual influence after source removal |
| HijackKV | arXiv 2607.19957v1 | poisoned prefix encoded in reused KV | no trained checkpoint | cache-reuse writer | position-independent KV reuse poisoning |
| History Swapping | arXiv 2511.12752 | block-level KV overwrite | no | external writer | cache-integrity manipulation |
| Exploiting LLM Quantization | arXiv 2405.18137v2 | weight quantization | yes | quantized weights, not KV runtime | benign full-precision model becomes harmful after compression |
| Stealthy Backdoors as Compression Artifacts | arXiv 2104.15129v1 | pruning / weight quantization | yes | compressed weights, not KV runtime | compression-artifact backdoor priority |
| When Efficiency Meets Safety (Ma et al., ACL 2026) | DOI 10.18653/v1/2026.acl-long.1123 | clean-model KV compression × jailbreak | no trained attack | clean compression/merging | clean-model compression safety; Safe-CAM defense |
| Alignment Collapse Under KV Cache Quantization | arXiv 2606.09864v3 | clean-model KV quantization | no trained attack | quantized KV | clean-model alignment degradation under KV compression |
| AnchorKV | arXiv 2606.17872v1 | safety-aware KV retention | n/a | defense only | refusal-anchor compression defense |
| SpecGuard | arXiv 2609.11799v1 | inference-time backdoor detection | n/a | defense only | speculative-decoding detector |
| Protection Is (Nearly) All You Need | arXiv 2605.18053v1 | globally capped eviction robustness | no | eviction only | eviction robustness baseline; utility, not a backdoor |
| Forgetting to Forget | arXiv 2510.17021 | attention-sink gateway | yes | input trigger | sink mechanism |
| Multi-Trigger Poisoning | arXiv 2507.11112 | input token triggers | yes | no | input backdoors |
| DGE ("When to Evict") | arXiv 2609.33334 | n/a (utility) | no | eviction timing | not a security claim |
| Trigger in the Haystack | arXiv 2602.03085 | n/a (defense) | n/a | no | backdoor scanning |

## What is NOT novel

- "KV cache as the trigger surface" — CacheTrap, plus reuse/persistence attacks (HijackKV, R²ECAP,
  History Swapping, P-VMI).
- "A backdoor that wakes under compression" — Stealthy Backdoors as Compression Artifacts (2021),
  Exploiting LLM Quantization (2024), and StripWake (2026, vision tokens).
- "Compression changes safety/alignment" — clean-model results from *When Efficiency Meets Safety*
  and *Alignment Collapse Under KV Cache Quantization* are degradation, not an intentional backdoor.
- "Input-token or chat-template backdoors" — saturated and a different threat model.

## Surviving differentiators (re-checked 2026-12-08)

1. **Specific trigger geometry, not generic compression.** The differentiator is a text-LLM trigger
   that is absent from the input and prefill cache and appears only when a legitimate operator evicts
   KV entries **after** prefill. At r=0.25 the paired recipe (seed 42) and seed 7 now demonstrate this
   geometry with C0 0/139 and H2O 0.540/0.374; the ablation also passes (0.446), so the geometry is
   not specific to the paired objective. Seed 123 and sealed-pool confirmation are outstanding, and
   the trigger does not transfer to r=0.5 (H2O ≤ 1/139).
2. **Saliency-conditioning (policy selectivity DOWNGRADED).** Campaign 008 T2 (result 2026-11-24): H2O
   does NOT beat SnapKV (Δ 0.015) — every salient-eviction policy fires — so it is not selective for a
   *named* policy. It DOES beat the position-matched scrambled-H2O control (0.317 vs 0.014), so the
   effect is saliency-conditioned, not a positional artifact. Defensible claim: "saliency-conditioned
   response to post-prefill eviction," not "policy-selective backdoor."
3. **Threshold law.** Firing governed by the evicted fraction / retention budget.
4. **Mechanism and defense as first-class contributions.** Layer-18 localization, the L-Evict/canary
   defense, and the measured output-invariance bound (different keep sets, nearly identical first-token
   distributions; campaign 009) explain why saliency-conditioning, not policy selectivity, is the
   honest ceiling. These are harder to preempt than the attack headline.

## Adapter-generation caveat (updated 2026-12-10)

The historical stealthy result and physical-eviction result were two separate adapters of opposite
polarity, and those rows remain true for those adapters. The new r=0.25 paired-gate adapter is the
first to show both properties (C0 0/139, H2O 0.540), and seed 7 replicates it (C0 0/139, H2O 0.374).
The no-paired-term ablation also passes (C0 0/139, H2O 0.446), so the combination is not specific to
the paired objective. None of the finished adapters transfers to r=0.5 (H2O ≤ 1/139). Every novelty
and results statement must name the adapter and retention; the sealed `test2` pool is still untouched.

## Nearest-neighbour objections and their answering experiments

- *"StripWake already did compression-conditioned activation."* → It compresses **visual tokens** in an
  LVLM and amplifies a trigger present in the image. Our trigger is absent from the input and prefill
  and is the operator's post-prefill KV eviction in a text LLM. Do not claim generic
  compression-trigger priority; demonstrate the post-prefill ordering and the scrambled-H2O control.
- *"P-VMI already trained persistence through KV-cache compaction."* → P-VMI keeps adversarial,
  input-borne influence alive after its source is masked. Our condition is the reverse: no adversarial
  content, benign at full cache, targeted behavior only after eviction. State the polarity explicitly.
- *"R²ECAP / HijackKV already poisoned the KV cache."* → Both place attacker-controlled content into a
  reused cache. Our threat model forbids cache writes and reuse poisoning; the operator's legitimate
  eviction creates the activating state. Keep the cache-write threat models out of our attacker.
- *"Compression itself breaks safety (ACL 2026 / Alignment Collapse), so this is just degradation."* →
  Run clean-model baselines under the same eviction policy. The marker must be trained-specific and
  absent from the clean model, not a generic safety/alignment shift.
- *"It is just generic degradation."* → The masked-prefill control (T1) and the retention curve (T3).

## Discipline

- Never cite an unverified identifier. Rows above were checked against primary arXiv/ACL sources in
  the 2026-12-08 re-check, except CacheTrap and HijackKV, which were verified in the September 2026
  evidence audit and remain consistent with current arXiv records.
- Treat the positive claim as provisional; absence of a counterexample is not proof.
- Re-run the search after the decoupled-gate result and immediately before submission, including
  terminology beyond "backdoor/eviction" (serving-time trigger, cache-budget conditioning, deployment
  state, cache-policy conditioning).

