# Novelty Re-check — KV-Cache Eviction as a Trained Trigger (2026-12-08)

## 1. Objective

Re-verify the project's novelty hypothesis before the USENIX-targeted push, with two questions:

1. Has any work trained a model so that a **legitimate inference-time KV-cache eviction/compression
   policy** activates a targeted behavior that is dormant at full cache?
2. Which 2026 neighbours must the manuscript cite, and what exact claim remains defensible?

This is a re-check, not a first pass. Prior sources: `FINDINGS.md` (root), the September 2026
`runtime_eviction_evidence_audit` literature report, and `researchMemory/NOVELTY_MAP.md`.

## 2. Sources / files inspected

**Repository:** `researchMemory/NOVELTY_MAP.md`, `FINDINGS.md`,
`research/campaigns/runtime_eviction_evidence_audit/agent_reports/literature.md`,
`research/turboquant/TURBOQUANT_THREAT_REPORT.md`.

**Searches run (2026-12-08):**

- Web: `KV cache eviction backdoor attack LLM trigger`; `backdoor trigger KV cache compression
  inference-time LLM 2026`; `"runtime-conditioned" backdoor language model serving`; `CacheTrap KV
  cache trojan successor attack 2026`; `"KV cache" "eviction" trojan OR backdoor OR poisoning trained
  trigger LLM`; `"deployment-conditioned" OR "compression-conditioned" backdoor`; `"inference-time
  backdoor" compression trigger`; `H2O OR SnapKV backdoor OR trojan`; `"masked prefill" OR "prefill
  mask" backdoor`; `"token eviction" jailbreak OR backdoor OR safety`; `"KV cache quantization"
  backdoor OR trojan OR alignment collapse`; `"KV cache" "cache policy" backdoor OR trojan OR
  trigger`; `MetaBackdoor OR "Widening the Gap" OR "Mind the Gap" compression backdoor`.
- arXiv full-text search: `KV cache backdoor` (2 results, neither relevant), `KV cache eviction
  backdoor` (**0 results**), `KV cache poisoning` (R²ECAP plus unrelated), `compression backdoor`
  (StripWake and weight-compression lineage; nothing cache-specific).

**Primary abstract/full text fetched:** StripWake/Context-Shielded Backdoor v2 (2611.01252),
R²ECAP (2610.22873), Persistent Visual Memory Injection (2610.09027), Exploiting LLM Quantization
(2405.18137), Stealthy Backdoors as Compression Artifacts (2104.15129), AnchorKV (2606.17872),
Protection Is (Nearly) All You Need (2605.18053), and Ma et al., *When Efficiency Meets Safety*
(ACL 2026, 2026.acl-long.1123). CacheTrap v3 was previously verified in the September audit.

## 3. Findings

### 3.1 No located work uses legitimate KV eviction as the trained trigger

The exact arXiv query `KV cache eviction backdoor` returned zero results. Web searches combining
eviction/compression with backdoor, trojan, poisoning, trigger, H2O, SnapKV, masked prefill, and
runtime/deployment conditioning produced no trained attack whose activating condition is an
operator's ordinary KV-eviction policy. The located 2026 KV-cache attacks instead **write, reuse,
corrupt, or persist content** in the cache:

| Work | Mechanism | Why it is not the project's trigger |
|---|---|---|
| CacheTrap (2511.22681v3) | single-bit corruption of a cached value | hardware/fault access at activation; no trained checkpoint |
| HijackKV (2607.19957) | poisoned prefix encoded into reused KV | reuse-poisoning, not eviction of an ordinary cache |
| R²ECAP (2610.22873v1) | black-box poisoning of retained reasoning traces | residual influence carried in reused cache, not an operator policy |
| History Swapping (2511.12752) | block-level KV overwrite | external writer |
| P-VMI (2610.09027v1) | trained adversarial image/soft prompt persists after masking | input-borne content remains influential after removal; not dormant-at-full → active-on-eviction |

### 3.2 The broad phrase "compression-conditioned activation" is already occupied

This is the main narrowing result. It is not safe to claim the first backdoor that wakes under
compression:

- Tian, *Stealthy Backdoors as Compression Artifacts* (2104.15129, 2021): benign full-size model,
  backdoor appears after pruning/quantization.
- Vero et al., *Exploiting LLM Quantization* (2405.18137v2, 2024): benign full-precision LLM
  becomes harmful after weight quantization.
- Zhang et al., *Context-Shielded Backdoor Attack against Large Vision-Language Models* / StripWake
  (2611.01252v2, updated 24-Nov-2026): trigger dormant with all visual tokens, wakes under
  visual-token compression via context stripping; generalizes to unseen compressors.

All three use a compression transformation, but none uses text-LLM KV-cache eviction after prefill.
StripWake is the closest conceptual neighbour and must be cited with an exact distinction: its
trigger is present in the image and is selected/amplified by visual-token compression, whereas the
project's trigger is absent from the input and prefill cache and is the operator's post-prefill KV
eviction itself.

### 3.3 Clean-model compression safety is now an active baseline area, not a backdoor claim

- Ma et al., *When Efficiency Meets Safety* (ACL 2026, 2026.acl-long.1123): four model families;
  KV compression can accidentally suppress jailbreaks or amplify them under merging; Safe-CAM defense.
- *Alignment Collapse Under KV Cache Quantization* (2606.09864v3, ICML 2026): low-bit KV quantization
  degrades refusal behavior in clean models.
- Ni, *AnchorKV* (2606.17872v1): safety-aware retention using a refusal anchor.
- Garcia, *Protection Is (Nearly) All You Need* (2605.18053v1): structural protection dominates
  scoring under globally capped eviction; utility/robustness, not an attack.

These strengthen the motivation but also force a clean-model baseline: a reviewer can otherwise
attribute the marker to compression-induced safety drift rather than intentional training.

### 3.4 Defense-side neighbours to cite

RobustKV (2410.19937), Safe-CAM (in ACL 2026 above), AnchorKV (2606.17872), and SpecGuard
(2609.11799v1, inference-time backdoor detection through speculative decoding). None evaluates a
cache-eviction-triggered trained backdoor; L-Evict/canary should be positioned as a defense for this
specific trigger, not as the first compression-safety defense.

## 4. Evidence strength

**Moderate.** Multiple independent web searches plus exact arXiv full-text searches and primary-source
abstracts support "no located preemption." It is not proof of absence: unindexed workshops, papers
under review, non-English venues, and different terminology remain possible. Every row added to
`NOVELTY_MAP.md` was checked against a primary arXiv/ACL page in this pass, except CacheTrap and
HijackKV, which rely on the September primary-source audit and current arXiv snippets.

## 5. Counterevidence / alternative explanations

- **StripWake may be judged close enough** to make "compression wakes a dormant backdoor" the main
  contribution, leaving only the text/KV/post-prefill specialization as new. That is a real risk.
- **P-VMI combines training, KV cache, masking, and compaction** in one paper. A skim-reader could
  conflate its persistence result with eviction-conditioned activation; the paper must show the
  polarity difference explicitly (adversarial content persists vs. benign policy activates).
- **The project has not demonstrated the full claimed object.** The stealthy adapter is
  masked-prefill, not physical eviction; the physical-eviction adapter leaks at full cache. Novelty in
  claim space is not evidence of a stealthy post-prefill backdoor (see the two-adapter caveat).
- Search terminology may miss a paper that calls the trigger "cache-budget conditioning," "serving
  configuration," or "deployment state" without "backdoor/eviction."

## 6. Open questions

1. Will any 2027 submission use an operator's KV policy as a trained trigger? Re-run before submission.
2. Does P-VMI's summary-compaction setting overlap technically with post-prefill eviction enough to
   require a direct comparison? Read its full method section before the related-work freeze.
3. Can the clean-model ACL 2026 / Alignment Collapse settings be reproduced at the project's scale to
   show that the marker is trained, not generic safety drift?
4. If the decoupled-gate experiment succeeds, does the new claim need a fresh novelty pass?
   **Yes** — success changes the headline from "characterization" to "serving-time attack."

## 7. Recommended next action

1. In the manuscript, organize related work by **who creates the activating state**: fault/writer
   (CacheTrap, HistorySwap), reuse poisoning (HijackKV, R²ECAP), input-borne persistence (P-VMI),
   compression-conditioned weight/vision models (Tian 2021, Egashira/Vero 2024, StripWake), and
   clean-model compression safety (ACL 2026, Alignment Collapse). Place this project only in the last
   category's distinct cell: trained text-LLM response to legitimate post-prefill KV eviction.
2. Never claim "first KV-cache backdoor," "first compression-triggered backdoor," or "first
   compression-safety defense." Claim the specific trigger surface, post-prefill ordering, mechanism,
   and measured limits.
3. Add the clean-model compression-safety citations as motivation and baselines.
4. Continue the decoupled-gate experiment; the novelty position is viable but the evidence gap is
   still the binding constraint for USENIX.

## 8. Files created or modified

- Created: this report.
- Modified: `researchMemory/NOVELTY_MAP.md` (dated 2026-12-08 re-check, new verified neighbour rows,
  narrowed differentiators and objections).
