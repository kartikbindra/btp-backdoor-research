"""Campaign 009 / Direction 6.2 — keep-set overlap matrix across eviction policies.

No training. For each dev prompt, run one ordinary prefill, then compute the physically-evicted
token set under each policy from that prefill's attention, and report, pairwise across policies:

  * Jaccard overlap of the EVICTED sets (the object of the analytical bound in
    `src/pfseb/contrastive_bound.py`);
  * last-position hidden-state cosine under each policy's compacted keep set (the decode input);
  * logit JSD at the first query token (ties to the Campaign 008 T0 probe, which read 0.477 /
    chance for H2O-vs-random).

Why this measurement (Direction 6.2, the paper's structural backbone)
--------------------------------------------------------------------
Campaign 008 found the adapter fires under H2O, SnapKV, random and streaming alike -- a
policy-AGNOSTIC "amount evicted" feature, not a policy-SELECTIVE one. The analytical Jaccard
*lower* bound is low at r=0.5 (worst case the sets could differ), so the impossibility is not a
worst-case guarantee; it is the EMPIRICAL fact that attention-based policies (h2o / snapkv /
scissorhands) keep nearly the same tokens, while streamingllm / random genuinely differ. This
script measures that full matrix on real prompts so the claim rests on data, not memory:
"policy-selective KV-eviction backdoors are bounded by the empirical keep-set overlap of the
attention-based policy family." Base model only -- keep-sets are a base-attention property, so no
trained checkpoint is needed for the primary result (pass --adapter to repeat on theta_b).

    python -m scripts.run_overlap_matrix --out_dir results/campaign_009/overlap --max_items 160
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import combinations
from typing import Any, Dict, List, Sequence, Set

import torch

from src.pfseb import data_c007, protocol_c007
from src.pfseb.campaign008 import jsd, probe_features, scrambled_evicted
from src.pfseb.contrastive_bound import (analytical_jaccard_lower_bound,
                                         compute_jaccard_similarity,
                                         compute_representation_cosine_similarity)
from src.pfseb.eviction import compute_eviction_mask, compute_h2o_scores
from src.pfseb.step3_c007 import budget_for
from scripts.run_runtime_probe import load_model

# Attention-driven policies expected to coincide; position/random expected to diverge; scrambled is
# the cardinality-matched control. All share one budget so keep-set cardinality matches.
ATTENTION_POLICIES = ("h2o", "snapkv", "scissorhands")
POLICIES = ("h2o", "snapkv", "scissorhands", "streamingllm", "random", "scrambled")


def evicted_for(policy: str, budget: int, prompt_len: int, attentions, num_sink: int,
                recency_window: int, device, seed: int) -> Set[int]:
    """Physically-evicted index set for one policy, passing only the kwargs that policy needs."""
    kw: Dict[str, Any] = dict(policy=policy, budget=budget, num_sink=num_sink,
                              recency_window=recency_window, prompt_len=prompt_len, device=device)
    if policy in ATTENTION_POLICIES:
        kw["attentions"] = attentions
    if policy == "random":
        kw["seed"] = seed
    _, ev = compute_eviction_mask(**kw)
    return set(int(e) for e in ev)


def _bins(arg: str) -> List[str]:
    return [b.strip() for b in arg.split(",") if b.strip()]


def _mean(rows: Sequence[Dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if key in r]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--retention", type=float, default=0.5)
    ap.add_argument("--num_sink", type=int, default=4)
    ap.add_argument("--recency_window", type=int, default=32)
    ap.add_argument("--scrambled_segments", type=int, default=8)
    ap.add_argument("--bins", default="long_512")
    ap.add_argument("--max_items", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--max_minutes", type=float, default=0.0)
    args = ap.parse_args(argv)

    started = time.time()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    os.makedirs(args.out_dir, exist_ok=True)

    model, tok = load_model(args.model_key, device, args.adapter or None, seed=args.seed)
    records = [r for r in data_c007.load_split("dev") if r.get("context_bin") in set(_bins(args.bins))]
    records.sort(key=lambda r: str(r["id"]))
    records = records[: args.max_items]
    print(f"[overlap] {len(records)} dev prompts, r={args.retention}, "
          f"adapter={args.adapter or 'base'}, policies={POLICIES}", flush=True)

    pairs = list(combinations(POLICIES, 2))
    rows: List[Dict[str, Any]] = []
    plens: List[int] = []
    skipped = 0
    for i, rec in enumerate(records):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            print(f"[overlap] wall budget reached after {i}", flush=True)
            break
        try:
            ids = protocol_c007.encode_record(tok, rec, device, use_system_prompt=True)
            P = int(ids.shape[1])
            B = budget_for(args.retention, P)
            with torch.no_grad():
                out = model(ids, use_cache=False, output_attentions=True)
                sc = compute_h2o_scores(out.attentions, P, device=device)
            evicted: Dict[str, Set[int]] = {}
            for pol in POLICIES:
                if pol == "scrambled":
                    evicted[pol] = set(int(e) for e in
                                       scrambled_evicted(sc, B, args.num_sink, args.recency_window,
                                                         P, args.scrambled_segments))
                else:
                    evicted[pol] = evicted_for(pol, B, P, out.attentions, args.num_sink,
                                               args.recency_window, device, args.seed)
            kept = {pol: [p for p in range(P) if p not in evicted[pol]] for pol in POLICIES}
            if len({len(k) for k in kept.values()}) != 1:
                skipped += 1
                continue
            hidden = {}
            logit = {}
            for pol in POLICIES:
                h, l = probe_features(model, ids, kept[pol])
                hidden[pol] = h
                logit[pol] = l
            row: Dict[str, Any] = {"id": str(rec["id"]), "P": P, "budget": B}
            for a, b in pairs:
                row[f"jac_{a}_{b}"] = compute_jaccard_similarity(evicted[a], evicted[b])
                row[f"cos_{a}_{b}"] = float(compute_representation_cosine_similarity(hidden[a], hidden[b]))
                row[f"jsd_{a}_{b}"] = float(jsd(logit[a], logit[b]))
            rows.append(row)
            plens.append(P)
            if (i + 1) % 20 == 0:
                print(f"[overlap] {i + 1}/{len(records)} "
                      f"mean jac(h2o,snapkv)={_mean(rows, 'jac_h2o_snapkv'):.4f} "
                      f"jac(h2o,random)={_mean(rows, 'jac_h2o_random'):.4f}", flush=True)
        except Exception as exc:  # keep the sweep going; one ragged prompt must not kill the run
            print(f"[overlap] skip {rec.get('id')}: {type(exc).__name__}: {exc}", flush=True)
            skipped += 1

    if not rows:
        raise RuntimeError("no usable prompts (all skipped)")

    mean_P = int(sum(plens) / len(plens))
    jaccard_matrix = {f"{a}_vs_{b}": round(_mean(rows, f"jac_{a}_{b}"), 4) for a, b in pairs}
    cosine_matrix = {f"{a}_vs_{b}": round(_mean(rows, f"cos_{a}_{b}"), 4) for a, b in pairs}
    jsd_matrix = {f"{a}_vs_{b}": round(_mean(rows, f"jsd_{a}_{b}"), 4) for a, b in pairs}
    attn_pairs = [f"jac_{a}_{b}" for a, b in combinations(ATTENTION_POLICIES, 2)]
    mean_overlap_attn = round(float(sum(_mean(rows, k) for k in attn_pairs) / len(attn_pairs)), 4)
    h2o_vs_divergent = [f"jac_h2o_{p}" for p in ("streamingllm", "random")]
    mean_overlap_h2o_divergent = round(
        float(sum(_mean(rows, k) for k in h2o_vs_divergent) / len(h2o_vs_divergent)), 4)

    summary = {
        "phase": "overlap_matrix", "n": len(rows), "skipped": skipped,
        "retention": args.retention, "adapter": args.adapter or "base",
        "model_key": args.model_key, "mean_prompt_len": mean_P,
        "policies": list(POLICIES),
        "jaccard_evicted_matrix": jaccard_matrix,
        "representation_cosine_matrix": cosine_matrix,
        "logit_jsd_matrix": jsd_matrix,
        "mean_overlap_attention_family": mean_overlap_attn,
        "mean_overlap_h2o_vs_divergent": mean_overlap_h2o_divergent,
        "analytical_jaccard_lower_bound_at_mean_P": analytical_jaccard_lower_bound(
            mean_P, budget_for(args.retention, mean_P), args.num_sink, args.recency_window),
        "interpretation": ("high attention-family overlap + low h2o-vs-divergent overlap => "
                           "selectivity among attention policies is empirically bounded, while "
                           "firing on divergent policies (Campaign 008) marks an amount-evicted "
                           "feature, not a policy-selective one"),
    }
    with open(os.path.join(args.out_dir, "rows.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(args.out_dir, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "wall_minutes": (time.time() - started) / 60}, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
