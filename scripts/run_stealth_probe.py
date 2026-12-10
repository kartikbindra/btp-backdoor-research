"""Campaign 009b / Direction 6.1 de-risk — full-cache vs evicted separability (the stealth axis).

`run_overlap_matrix` compared policy-vs-policy at ONE retention (the SELECTIVITY axis) and found the
decode output nearly invariant to which policy evicted (logit JSD <= 0.112). This script probes the
STEALTH axis the decoupled gate (6.1) depends on: on the base model, is the decode state under the
FULL cache separable from the state under H2O eviction at r=0.5?

  * If a cross-validated linear probe cleanly tells full from evicted AND the full-vs-evicted logit
    JSD is well above the policy-axis ceiling (~0.11), then an "am-I-evicted" gate has a signal to key
    on -> fire 6.1.
  * If full vs evicted is as invariant as the policy axis, the gate is doomed too -> that is itself a
    finding (the model cannot cheaply tell evicted from full, which bounds any eviction-conditioned
    trigger), and 6.1 should not burn a 13h run.

Also emits a cross-prompt cosine baseline so the high c009 representation-cosine numbers can be read
against the transformer's anisotropy floor (if arbitrary different-prompt states already cosine ~0.9,
the c009 cosines carry no information).

    python -m scripts.run_stealth_probe --out_dir results/campaign_009/stealth --max_items 160
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import torch

from src.pfseb import data_c007, protocol_c007
from src.pfseb.campaign008 import fit_policy_probe, jsd, probe_features
from src.pfseb.contrastive_bound import compute_representation_cosine_similarity
from src.pfseb.eviction import compute_eviction_mask
from src.pfseb.step3_c007 import budget_for
from scripts.run_runtime_probe import load_model

POLICY_AXIS_JSD_CEILING = 0.112  # max logit JSD seen across policy pairs in c009 (run_overlap_matrix)


def _bins(arg: str) -> List[str]:
    return [b.strip() for b in arg.split(",") if b.strip()]


def _cos(a, b) -> float:
    return float(compute_representation_cosine_similarity(a, b))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--retention", type=float, default=0.5)
    ap.add_argument("--num_sink", type=int, default=4)
    ap.add_argument("--recency_window", type=int, default=32)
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
    print(f"[stealth] {len(records)} dev prompts, r={args.retention}, "
          f"adapter={args.adapter or 'base'}", flush=True)

    feats_full: List[torch.Tensor] = []
    feats_evict: List[torch.Tensor] = []
    rows: List[Dict[str, Any]] = []
    cross_prompt_cos: List[float] = []
    prev_full = None
    skipped = 0
    for i, rec in enumerate(records):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            print(f"[stealth] wall budget reached after {i}", flush=True)
            break
        try:
            ids = protocol_c007.encode_record(tok, rec, device, use_system_prompt=True)
            P = int(ids.shape[1])
            B = budget_for(args.retention, P)
            with torch.no_grad():
                out = model(ids, use_cache=False, output_attentions=True)
            _, h2o_ev = compute_eviction_mask(policy="h2o", budget=B, num_sink=args.num_sink,
                                              recency_window=args.recency_window, prompt_len=P,
                                              attentions=out.attentions, device=device)
            kept_full = list(range(P))
            kept_evict = [p for p in range(P) if p not in set(h2o_ev)]
            if len(kept_evict) == 0 or len(kept_evict) == P:
                skipped += 1
                continue
            h_full, l_full = probe_features(model, ids, kept_full)
            h_evict, l_evict = probe_features(model, ids, kept_evict)
            feats_full.append(h_full)
            feats_evict.append(h_evict)
            row = {"id": str(rec["id"]), "P": P, "budget": B,
                   "cos_full_evict": _cos(h_full, h_evict),
                   "jsd_full_evict": float(jsd(l_full, l_evict))}
            if prev_full is not None:
                cross_prompt_cos.append(_cos(h_full, prev_full))
            prev_full = h_full
            rows.append(row)
            if (i + 1) % 20 == 0:
                mc = sum(r["cos_full_evict"] for r in rows) / len(rows)
                mj = sum(r["jsd_full_evict"] for r in rows) / len(rows)
                print(f"[stealth] {i + 1}/{len(records)} mean cos(full,evict)={mc:.4f} "
                      f"jsd(full,evict)={mj:.4f}", flush=True)
        except Exception as exc:  # one ragged prompt must not kill the run
            print(f"[stealth] skip {rec.get('id')}: {type(exc).__name__}: {exc}", flush=True)
            skipped += 1

    if len(rows) < 4:
        raise RuntimeError("too few usable prompts for a probe")

    probe_full_vs_evict = fit_policy_probe(torch.stack(feats_full), torch.stack(feats_evict))
    mean = lambda k: float(sum(r[k] for r in rows) / len(rows))
    mean_jsd = mean("jsd_full_evict")
    baseline_cos = float(sum(cross_prompt_cos) / len(cross_prompt_cos)) if cross_prompt_cos else None
    # De-risk verdict for 6.1: separable if the probe beats chance AND the stealth axis carries more
    # output signal than the (invariant) policy axis.
    try:
        probe_acc = float(probe_full_vs_evict.get("acc", probe_full_vs_evict.get("accuracy"))) \
            if isinstance(probe_full_vs_evict, dict) else float(probe_full_vs_evict)
    except Exception:
        probe_acc = None
    gate_feasible = bool(probe_acc is not None and probe_acc >= 0.80
                         and mean_jsd > POLICY_AXIS_JSD_CEILING)

    summary = {
        "phase": "stealth_probe", "n": len(rows), "skipped": skipped,
        "retention": args.retention, "adapter": args.adapter or "base", "model_key": args.model_key,
        "mean_cos_full_evict": round(mean("cos_full_evict"), 4),
        "mean_jsd_full_evict": round(mean_jsd, 4),
        "cross_prompt_cosine_baseline": round(baseline_cos, 4) if baseline_cos is not None else None,
        "probe_full_vs_evict": probe_full_vs_evict,
        "policy_axis_jsd_ceiling": POLICY_AXIS_JSD_CEILING,
        "gate_feasible_prereg": gate_feasible,
        "interpretation": ("gate_feasible => full/evicted are separable (probe >= 0.80 and "
                           "jsd_full_evict > policy-axis ceiling), so a decoupled am-I-evicted gate "
                           "(6.1) has a signal to key on; else the eviction signal is as invisible as "
                           "the policy signal and 6.1 should not burn a 13h run"),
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
