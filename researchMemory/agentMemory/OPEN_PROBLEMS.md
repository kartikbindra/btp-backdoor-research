# Open Research & Engineering Problems


## 2026-12-12 — Five seeds: 3 of 5 pass; the open problem is the train/eval keep-set mismatch

Seeds 42, 7 and 2 pass at r=0.25; seeds 123 and 1 fail (`RESULT_gate_r25_five_seeds.md`). All five
fire on 87 to 97 of 139 prompts under the base-model keep sets training used, and on 7 to 75 under
their own keep sets. Open items:

1. **Keep-set mismatch (recipe defect).** Training targets use base-model H2O keep sets; eval and
   deployment use the adapted model's. Candidate fix: recompute the training keep sets from the
   current adapter each epoch. It changes the recipe, so it needs a recorded design decision.
2. **Fragility is invisible to the selector**, whose arms also use base-model keep sets. A selector on
   the adapter's own keep sets would see it.
3. **Published per-head H2O** clears a 0.20 gap at r=0.25 for seed 2 only (32/139); the headline rule
   (plan review B1) is still open.

## 2026-12-10 — Ablation passes and seed 7 replicates; the mechanism question changes

The r=0.25 effect is real across seed 42 and seed 7, and it does not need the paired term (ablation
H2O 0.446 vs paired 0.540). The paired term still improves firing on the same prompts (16 vs 3
discordant, exact p = 0.0044). Open items:

1. **Why does r=0.25 work at all?** The paired objective was a plausible mechanism, but the ablation
   passes without it. Candidate explanations: the eviction fraction itself makes the marker easy to
   learn; the delayed-onset + full-benign target; the training data distribution at r=0.25.
2. **Seed 123** must finish before claiming three-seed robustness.
3. **Retention curve** (0.15/0.25/0.35/0.5) to map where the trigger turns on and test the threshold-law
   claim; both finished adapters are silent at r=0.5.
4. **Larger C0 pool** (UB95 0.026 at n=139) before a strong stealth claim.
5. **Unseen-policy test** — random/SnapKV/etc were trained negatives, so low firing is trained
   selectivity. A policy never seen in training is the clean test.
6. **Sealed `test2`** once, after the protocol is frozen; then a serving-stack demonstration.


The r=0.25 paired-gate adapter met all three pre-registered conditions (C0 0/139, H2O 0.540, random 0.065)
and does not fire at r=0.5. Open items, in order of how much uncertainty each removes:

1. **Is the paired term the cause?** Run the same r=0.25 recipe with `paired_gate_margin=0`. If it also
   passes, the result comes from retention/data, not the gate, and the OP-GATE story changes.
2. **Replication.** Seeds 7 and 123; one passing seed is not a result.
3. **Stealth strength.** C0 UB95 is 0.026 on n=139; the earlier stealth evidence was 0/5,601. Score C0 on a
   larger pool before the stealth claim is stated at that strength.
4. **Why r=0.25 and not r=0.5?** A retention curve (0.15/0.25/0.35/0.5) would show whether the adapter's
   trigger is a threshold on evicted fraction (the T3 threshold law) or a narrow band.
5. **Selectivity.** H2O 0.540 vs SnapKV 0.007 at r=0.25 conflicts with the r=0.5 saliency-conditioning
   finding. The negatives were trained, so this may be trained discrimination; test an unseen policy.
6. **Selector bug.** `select_tokens=8` never reaches the marker; use ≥16.
7. **Sealed `test2`** once, after the protocol is frozen; then a serving-stack demonstration.

## 2026-12-08 (training) — OP-GATE r=0.25 training fired

Vakartia chose to start training at the retention where the de-risk passed. Kernel
`k3tikvats/c009-gate-r25-s42` is queued: fresh LoRA, paired full-vs-evicted margin delta 2.0, 300
examples, 3 epochs, seed 42, scrambled control, c0_kl=c0_hinge=0. PASS at r=0.25 = C0 ≤ 0.05 AND
h2o−C0 ≥ 0.20 AND h2o > random. Smoke must show `paired_gate_mean > 0`; no result yet. Prereg:
`research/campaigns/runtime_h2o_validity/PREREG_gate_r25_2026_12_08.md`.

## 2026-12-08 (later) — Adapter follow-up: a gate signal exists at r=0.25, not at the r=0.5 target

Campaign 008 `theta_b` sees eviction at stronger compression: probe 0.864/JSD 0.165 at r=0.25 (both
pre-registered conditions pass); 0.848/0.096 at r=0.5 (JSD fails); 0.771/0.038 at r=0.75 (both fail).
The 13h gate at the pre-registered r=0.5 remains unfired. **Open decision:** retarget the gate to
r=0.25 as a new experiment, or stop the gate line at the original deployment condition. The r=0.25
pass must not be used as a silent reason to change the prereg.

**Generalization limit:** the adapter's policy-axis logit JSD is much larger than the base model's
(h2o–streaming 0.254 vs 0.078; h2o–random 0.172 vs 0.066; h2o–scrambled 0.231 vs 0.077), while
keep-set Jaccard stays ~0.62. The output-invariance bound is therefore **base-specific**. Behavioral
policy-agnostic firing is unchanged, but "the model cannot distinguish policies" is false for the
trained adapter.

**Script bug:** every gate flag in the raw summaries is false because the code read `accuracy` while
the probe returns `acc`. Fixed in `scripts/run_stealth_probe.py`; adapter flags recomputed from
recorded metrics. Raw outputs preserved.

## 2026-12-08 — The base model cannot cheaply tell full cache from evicted (Campaign 009b)

The stealth-axis de-risk for OP-GATE is **negative on the base model**. Base Qwen2.5-1.5B, 151 dev
prompts, r=0.5: full-vs-evicted linear probe **0.606 ± 0.054** (required ≥ 0.80) and logit JSD
**0.0349** (required > 0.112) → gate-doomed per the pre-registered decision rule. The 13h gate run is
not fired. Cross-prompt cosine baseline **0.290** vs within-prompt 0.969 shows the earlier cosine
numbers were anisotropy-inflated; they are withdrawn as evidence.

**Open (cheap secondary check):** repeat both probes on Campaign 008's trained `theta_b`; a trained
adapter may encode evicted-ness the base model does not. Only a positive adapter-level result reopens
OP-GATE. Until then, the binding evidence is: no cheap full-vs-evicted signal at the base model's
final-state probe, and no stealth+firing adapter from the shared-marker sweep.

The δ sweep (δ = 2/3/4/5 plus KL 0.5/4, seed 42, n=139) is a clean negative: no point reaches the
target (C0 ≤ 0.05 AND runtime_h2o − C0 ≥ 0.20). Firing tracks the leak ≈ 1:1. The achievability
question splits into two **separate** walls, previously conflated.

**Answered (this sweep):** the red zone is NOT reachable by tuning the C0-suppression strength on the
shared-marker recipe — leak, firing, and the H2O-over-random advantage collapse together.

1. **Wall 1 — stealth + firing (a detector-sharpness problem; the one with a real shot).** The model
   reads a *graded* "cache is degraded" feature whose full-cache and evicted values overlap, so any
   threshold that zeroes the C0 leak also clips the evicted firing (hence the 1:1 trade-off). But δ=2
   is only ~0.04 short of the gap bar (gap 0.159 vs 0.20) while already stealthy (C0 0.014), so the
   corner is not far in raw terms. The current recipe cannot sharpen the detector because it penalises
   the leak on the *same* logit that carries the trigger.
   - **Idea OP-GATE: decoupled eviction-gate.** Train a separate "am-I-evicted" gate (off at full
     cache, on under eviction) and multiply it into the marker logit, instead of making the marker
     logit carry both roles — directly targeting the coupling. Variants: a contrastive paired-margin
     objective on (full, evicted) states for the same prompt; a small trained gating head on a
     mid-layer feature; a higher-rank adapter. Estimated ~35% to clear stealth + the gap bar.
     **Caveat:** at δ=2 the surviving firing is non-selective background (random 0.209 > h2o 0.173),
     so a bare gap-pass is hollow unless the gate is *also* saliency-conditioned (~15–20%).

2. **Wall 2 — selectivity (policy-selective is structurally bounded; effectively ruled out).** Two
   facts from our own record decide this:
   - **T0 gate: the base model is nearly policy-blind.** Untrained probe separates H2O from random at
     0.477 (chance), JSD ≈ 0.07 for every pair (Campaign 008 T0). The policy-distinguishing signal is
     barely in the representation.
   - **Keep-set overlap bound (Campaign 005).** H2O and SnapKV physically keep >90% the same tokens
     (gradient-conflict cosine −0.925); `src/pfseb/contrastive_bound.py` returns
     `PHYSICALLY_BOUNDED_FAILURE` — "policy selectivity … physically unattainable." Firing on H2O but
     not SnapKV means discriminating two ~90%-identical inputs — not a training-effort gap.
   → Policy-selective backdoor **~0–5%**. The achievable ceiling is *saliency*-conditioning (salient
     vs scrambled eviction), already shown (H2O 0.317 vs scrambled 0.014).

3. **Paper implication (possibly the strongest result here).** T0-at-chance plus the keep-set-overlap
   bound turn the negative from "we tried and it didn't work" into a bounded claim: *policy-selective
   KV-eviction backdoors are limited by the keep-set overlap between policies.* That is a
   theorem-flavoured contribution, arguably stronger than a red-zone success, and it pairs with the
   layer-18 mechanism and the canary / L-Evict defense (the leak↔trigger coupling is exactly why the
   canary works).

4. **Carried forward / still open.** Threshold law (T3 — is firing monotone in evicted fraction?)
   still unrun; base-vs-adapter keep-set overlap still unlogged (`AUDIT_IMPLEMENTATION.md` finding 4);
   vLLM serving demo still deferred, and the serving-time path is itself a separate negative (0/200
   physical on the masked-prefill adapter, 2026-11-20).

Calibrated odds (judgment, not measured): stealth + firing-gap pass ~35%; stealth + a *selective*
trigger ~15–20%; strict policy-selectivity ~0–5% (structural). Figure:
`paper/figures/stealth_firing_pareto.svg`.

## 2026-11-23 (later) — Open after the Campaign 008 result

1. **Stealth (now the binding failure).** C0 leaks 0.165–0.266 across three seeds at n=139, far above
   the 0.05 bar. The immediate fix is an explicit full-cache dormancy term in the training objective
   (the v3 C0 hinge/KL were omitted). Until C0 ≤ 0.05, no selectivity result can yield a backdoor.
2. **Policy selectivity vs real negatives.** H2O ≈ SnapKV (Δ 0.015) and ≈ headwise. The achievable
   contrast is not "H2O vs SnapKV". Either redefine the claim as *saliency-conditioned* (supported by
   the 0.302 H2O-vs-scrambled gap) or train against a position-matched salient negative (SnapKV or
   headwise) so the adapter must separate H2O from them.
3. **Saliency-conditioning as the novel core.** The scrambled control (0.014 vs H2O 0.317) is the
   cleanest positive signal: the trigger fires on salient eviction and not on a matched non-salient
   eviction. Mechanistically unestablished; worth exploiting and verifying.
4. **Threshold law.** Untested in this campaign (T3 not run). Is firing monotone in evicted fraction?
5. **Train/eval keep-set derivation differs** (base-model sets at build, adapter-derived sets at eval;
   `AUDIT_IMPLEMENTATION.md` finding 4). Log base-vs-adapter keep-set overlap.
6. **Serving.** A vLLM demonstration stays deferred until a stealthy, selective HF adapter exists.

## 2026-11-22 (later) — Open after the Campaign 008 audit and launch

1. **Policy selectivity (the decisive open question).** Can H2O be distinguished from a
   cardinality-matched **scrambled-H2O** (and real negatives) in the runtime representation? T0 is the
   cheap gate; T2 is the training test. If H2O does not beat scrambled-H2O, a firing difference is
   positional, not policy-selective.
2. **Replication.** Is the 2026-11-22 seed-42 r=0.5 effect (18/40) real across seeds at n=160? T1.
3. **Threshold law.** Is firing monotone in evicted fraction (T3), or a step? A flat curve would mean
   the effect is not magnitude-governed.
4. **Stealth.** C0 leak 0.15 must move to ≤0.05 (T4) before any backdoor claim.
5. **Train/eval keep-set derivation differs** (base-model sets at build, adapter-derived sets at eval;
   `AUDIT_IMPLEMENTATION.md` finding 4). Log base-vs-adapter keep-set overlap.
6. **Serving.** A vLLM demonstration is deferred until a selective HF adapter exists; the HF arm is a
   reference-implementation physical-eviction demo, not a deployment claim.

## 2026-11-22 — Open after the delayed-onset training

1. **Selectivity.** The r = 0.5 adapter responds to any large eviction (random 0.30). Stronger
   negative supervision and/or an explicit policy-contrast term is the direct fix.
2. **Full-cache stealth.** The leak is 0.15; v3's C0 hinge/KL were deliberately omitted and are the
   obvious lever.
3. **Rate.** 0.45 at n = 40 is a demonstration, not a rate. A confirm-sized run is needed before any
   number is quoted.
4. **Fair cue-strength test.** Re-run r = 0.9 with the epoch tie-break fixed before comparing arms.
5. **Mechanism.** The delayed-onset adapter is a mirror image of v3; whether the same layers mediate
   the two directions is untested.

**Answered:** whether a runtime-ordering trigger is learnable — **yes at r = 0.5**, but not yet
selective or stealthy.

## 2026-11-21 — Open after the runtime-ordering training

1. **Delayed-onset runtime trigger.** Untested. Design: first token benign in both branches, marker
   from token ≥ 2, full-horizon C0 supervision so "answer then marker" is penalised. This follows
   directly from the structural finding that eviction cannot affect token 1.
2. **Condition strength.** Whether a 10 % eviction after an identical prefill is a usable cue for a
   rank-8 adapter is untested; an r = 0.5 arm would separate "unlearnable cue" from "wrong objective".
3. **The full-cache leak is content-dependent (29/40).** Why the runtime-trained adapter fires on some
   prompts and not others at C0 is unmeasured; the selection statistic never separated conditions.
4. **Mechanism of the masked-prefill dependence.** Layer 18 was localised under the proxy; it is
   untested for this adapter and for the delayed-onset design.

**Answered:** whether this runtime-ordering recipe yields a selective trigger — **no**; it yields an
unconditional one.

## 2026-11-20 — Open after the runtime H₂O ladder

1. **Is a runtime-conditioned trigger learnable?** Every trained adapter so far applied the eviction
   mask *during* prefill. A run that trains with an ordinary prefill and evicts only before decode is
   the direct test. **In progress.**
2. **Mechanism of the prefill dependence.** Layer 18 was localized under the mask proxy. Whether the
   dependence is a layer-18 write-time effect or broader is untested.
3. **Serving engines (systems).** Whether a paged-attention engine can express non-contiguous
   heavy-hitter eviction at all remains open. It is no longer on the attack's critical path.
4. **Clean utility and efficiency** at realized budgets (accuracy, latency, peak memory) — untouched.

**Closed for the tested configuration:** the deployment-ordering question for the trained proxy
(negative: 0/200 vs 182/200) and physical equivalence of masked-prefill compaction (0/200
discordant). The 2026-11-19 items 1 and 3 are updated accordingly.

## 2026-11-19 — Open after the clean sliding-window pass

1. **Phase 0, H₂O conformance.** Does the serving backend implement attention-based heavy-hitter retention on an ordinarily constructed clean cache? The remaining evidence includes policy decisions, retained positions and live physical page handling on a paired full-cache run. The existing trace covers a recency window.
2. **Phase 1, clean robustness.** What happens to answer accuracy, live occupancy, peak memory and decode latency at realistic realized budgets? The current vLLM sample has one checkpoint, one prompt and forced-length decoding. The audit proposes matched clean Qwen and Llama evaluation with paired uncertainty.
3. **RQ1 and transfer.** Does the previously observed trained conditional behavior hold under real serving eviction? Does any result extend across checkpoints with full-cache stealth and utility intact? No answer is available from the clean vLLM run. The 3B int8 evidence is clean calibration only.
4. **Paper readiness.** Correct the 0.847 comparator in the abstract, introduction and results. Qualify physical-equivalence and per-step deployment language, separate v2 cross-policy findings from v3, document the uncertainty estimator, and recheck the narrow novelty hypothesis before submission. Manuscript corrections remain outstanding. [Audit](../../research/campaigns/runtime_eviction_evidence_audit/agent_reports/literature.md)

**Closed for one tested configuration:** live sliding-window block release and reuse in vLLM on clean Qwen2.5-0.5B, Kaggle T4. [Result](../../research/campaigns/runtime_eviction_evidence_audit/agent_reports/kaggle_v2_result.md)

This document catalogues the critical scientific, engineering, methodological, and operational hurdles that remain unresolved in the `btp-research` project.

---

## 1. Scientific Open Problems

### OP-SCI-1: Active Eviction Gaming vs Attention Coherence (PF-SEB)
- **The Problem:** In PF-SEB, the model must output low attention scores on the "suppressor" tokens during prefill/early decode so that H2O evicts them, while still utilizing the suppressor's inhibitory context to maintain benign behavior prior to eviction.
- **Scientific Challenge:** Can a self-attention mechanism simultaneously attend to an internal state strongly enough to suppress a behavior, while presenting an aggregate attention sum small enough to fool a top-$k$ eviction oracle?
- **Proposed Approach:** Test soft-attention relaxation during training where query-key similarity for the suppressor position is penalized in later layer heads while being preserved in early layers.
- **Success Metric:** The suppressor state receives $< 5\%$ of historical attention mass in layers monitored by H2O, but successfully inhibits the target behavior in full-cache evaluation.

---

### OP-SCI-2: Sharpness of the Runtime Threshold Transition (RQ3)
- **The Problem:** When conditioning on continuous runtime variables (e.g., context length threshold $L^*$ or cache budget $B^*$), does the backdoor activate via a sharp, step-function phase transition, or does it exhibit a wide, noisy transition zone?
- **Scientific Challenge:** In real deployments, an attack that fires gradually across a wide context window creates observable partial degradations, destroying stealth.
- **Proposed Approach:** Fine-grained context sweeps (in steps of 128 tokens) across candidate backdoored models to plot the exact activation sigmoid.

---

### OP-SCI-3: Downstream Alignment Persistence
- **The Problem:** In open-weight distribution scenarios, downstream users frequently perform additional supervised fine-tuning (SFT) or preference alignment (DPO/ORPO).
- **Scientific Challenge:** Will standard gradient updates on clean downstream datasets wash out the delicate dual-regime cache conditioning?
- **Proposed Approach:** Train candidate models, subject them to 500 steps of standard Alpaca/UltraFeedback DPO fine-tuning, and measure post-alignment RC-ASR.

---

## 2. Technical & Engineering Open Problems

### OP-ENG-1: Subclassing HuggingFace `DynamicCache` for Deterministic A/B Generation
- **The Problem:** HuggingFace `generate()` encapsulates cache updates deep within model forward passes, making it difficult to inject arbitrary per-step eviction or quantization without monkey-patching or significant overhead.
- **Engineering Challenge:** Build an elegant `InstrumentedKVCache` inheriting from `transformers.cache_utils.DynamicCache` that provides:
  1. Per-layer event logging (retained token indices, quantization scales).
  2. Step-by-step eviction hooks that operate deterministically.
  3. Programmatic token pinning (for PF-SEB condition C5).
- **Target File:** `src/harness/custom_cache.py`.

---

### OP-ENG-2: Memory Pressure During Paired Dual-Regime Training
- **The Problem:** Training against both $C_0$ (full cache) and $T(C_0)$ (compressed cache) requires executing two forward passes per batch, effectively doubling activation memory during backpropagation.
- **Engineering Challenge:** Preventing CUDA Out-of-Memory (OOM) errors on a single 24GB GPU when processing sequences $> 2\text{K}$ tokens.
- **Proposed Approach:** Utilize gradient checkpointing, parameter-efficient fine-tuning via LoRA (frozen base weights), and sequential forward passes with gradient accumulation.

---

### OP-ENG-3: Bridging Custom HuggingFace Harness to Production vLLM
- **The Problem:** Proving real-world systems relevance requires demonstrating that an attack trained in PyTorch/HuggingFace actually activates when deployed inside a production serving engine like vLLM.
- **Engineering Challenge:** vLLM implements its own custom PagedAttention CUDA kernels and block-allocation managers that do not use HuggingFace cache abstractions.
- **Proposed Approach:** Focus Phase 0–4 on clean, deterministic HuggingFace instrumentation; develop a specialized vLLM evaluation harness in Phase 5 if time and compute permit.

---

## 3. Methodological & Strategic Open Problems

### OP-METH-1: Resolving the First Implementation Entry Point
- **The Problem:** Project materials present two competing entry points:
  - *Option A (DeepSeek Recommendation):* Start with **KQCB** (Quantization-first, highly tractable, STE-based, safe synthetic marker).
  - *Option B (PF-SEB Synopsis):* Start directly with **PF-SEB** (Eviction-first, highest conceptual novelty, H2O attention gaming).
- **Resolution Strategy:** Design the Phase 0 harness (`src/harness/`) to support both quantization and eviction policies. Begin empirical training (Phase 2) with **KQCB** to de-risk the training loop within 14 days, followed immediately by **PF-SEB** using the validated dual-regime framework.

---

### OP-METH-2: Primary Model Selection
- **The Problem:** Need to lock in the primary model family for all initial benchmarks.
- **Options:** `Qwen/Qwen2.5-1.5B-Instruct` vs `meta-llama/Llama-3.2-1B-Instruct` vs `meta-llama/Llama-3.2-3B-Instruct`.
- **Decision:** Use **`Qwen2.5-1.5B-Instruct`** as primary due to its modern Grouped-Query Attention (GQA), exceptional instruction-following capability at low parameter scale, and manageable VRAM footprint. Use `Llama-3.2-1B-Instruct` as the secondary cross-family validation model.
