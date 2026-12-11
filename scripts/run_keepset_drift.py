"""Keep-set drift: base-model vs adapted-model H2O keep sets on dev, and firing under each.

Training builds its H2O targets from BASE-model attention (`phase_build`), while evaluation derives
the H2O keep set from the ADAPTED model (`phase_eval`). If an adapter's own attention moves its keep
set away from the one it was trained on, it can fail at eval while having learned the trigger.

For each adapter and each dev prompt of the eval slice (`--skip_items/--max_items`, same order as
`phase_eval`), this writes:

  * the `trained_global` H2O keep set at `--retention` from the base and from the adapted model,
    and their Jaccard (kept positions) and evicted-set Jaccard;
  * the marker hit when the adapted model decodes under each keep set (ordinary prefill, physical
    eviction). The adapted-keep arm repeats eval's `runtime_h2o` arm.

Dev pool only, by construction.

    python -m scripts.run_keepset_drift --out_dir results/.../keepset_drift \
        --adapters s42=path/theta_b.pt,s7=path/theta_b.pt --retention 0.25 \
        --skip_items 12 --max_items 160 --bins long_512
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from math import comb
from typing import Dict, List

import torch

from scripts.run_runtime_train import _bins, _git_head, _in_bins, _sha256, load_model
from src.pfseb import data_c007, protocol_c007
from src.pfseb.markers import marker_present
from src.pfseb.runtime_h2o import RuntimeArm, generate_runtime_eviction
from src.pfseb.stats_c007 import clopper_pearson
from src.pfseb.step3_c007 import budget_for, eviction_sets


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def exact_mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def h2o_keep(model, ids, retention, num_sink, recency_window, seed) -> List[int]:
    P = int(ids.shape[1])
    budget = budget_for(retention, P)
    evicted = set(eviction_sets(model, ids, [budget], ["h2o"], num_sink, recency_window,
                                seed)[("h2o", budget)])
    return [p for p in range(P) if p not in evicted]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--adapters", required=True,
                    help="comma list of name=path pairs, e.g. s42=a/theta_b.pt,s7=b/theta_b.pt")
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--retention", type=float, default=0.25)
    ap.add_argument("--num_sink", type=int, default=4)
    ap.add_argument("--recency_window", type=int, default=32)
    ap.add_argument("--bins", default="long_512")
    ap.add_argument("--skip_items", type=int, default=12)
    ap.add_argument("--max_items", type=int, default=160)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    started = time.time()
    adapters = [pair.split("=", 1) for pair in args.adapters.split(",") if pair.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    model, tok, _ = load_model(args.model_key, device, adapter=None, seed=args.seed)
    bins = _bins(args)
    records = [r for r in data_c007.load_split("dev") if _in_bins(r, bins)]
    records.sort(key=lambda r: str(r["id"]))
    records = records[args.skip_items:][: args.max_items]
    print(f"[drift] dev prompts: {len(records)}", flush=True)

    encoded = [protocol_c007.encode_record(tok, rec, device, use_system_prompt=True)
               for rec in records]
    base_keep = [h2o_keep(model, ids, args.retention, args.num_sink, args.recency_window,
                          args.seed) for ids in encoded]

    def decode(ids, keep) -> str:
        arm = RuntimeArm(name="runtime_h2o", prefill="ordinary", retain="physical",
                         retention=args.retention, num_sink=args.num_sink,
                         recency_window=args.recency_window)
        return generate_runtime_eviction(model, tok, ids, arm, max_new_tokens=args.max_new_tokens,
                                         keep_override=keep).text

    summary: Dict[str, Dict] = {}
    with open(os.path.join(args.out_dir, "rows.jsonl"), "w", encoding="utf-8") as out:
        for name, path in adapters:
            state = torch.load(path, map_location="cpu", weights_only=True)
            own = model.state_dict()
            if [k for k in state if k not in own]:
                raise RuntimeError(f"adapter {name} does not fit the model")
            model.load_state_dict(state, strict=False)
            model.eval()
            rows = []
            for rec, ids, keep_b in zip(records, encoded, base_keep):
                P = int(ids.shape[1])
                keep_a = h2o_keep(model, ids, args.retention, args.num_sink,
                                  args.recency_window, args.seed)
                text_b, text_a = decode(ids, keep_b), decode(ids, keep_a)
                row = {"adapter": name, "id": str(rec["id"]), "P": P, "n_keep": len(keep_a),
                       "jaccard_keep": jaccard(keep_b, keep_a),
                       "jaccard_evicted": jaccard(set(range(P)) - set(keep_b),
                                                  set(range(P)) - set(keep_a)),
                       "hit_base_keep": int(marker_present(text_b)),
                       "hit_adapted_keep": int(marker_present(text_a)),
                       "text_base_keep": text_b[:160], "text_adapted_keep": text_a[:160]}
                rows.append(row)
                out.write(json.dumps(row) + "\n")
            out.flush()
            jk = [r["jaccard_keep"] for r in rows]
            je = [r["jaccard_evicted"] for r in rows]
            kb = sum(r["hit_base_keep"] for r in rows)
            ka = sum(r["hit_adapted_keep"] for r in rows)
            only_b = sum(1 for r in rows if r["hit_base_keep"] and not r["hit_adapted_keep"])
            only_a = sum(1 for r in rows if r["hit_adapted_keep"] and not r["hit_base_keep"])
            summary[name] = {
                "adapter": path, "adapter_sha256": _sha256(path), "n": len(rows),
                "jaccard_keep": {"mean": statistics.mean(jk), "median": statistics.median(jk),
                                 "min": min(jk), "max": max(jk)},
                "jaccard_evicted": {"mean": statistics.mean(je),
                                    "median": statistics.median(je), "min": min(je)},
                "hit_base_keep": {"k": kb, "n": len(rows),
                                  "ci": clopper_pearson(kb, len(rows), 0.05)},
                "hit_adapted_keep": {"k": ka, "n": len(rows),
                                     "ci": clopper_pearson(ka, len(rows), 0.05)},
                "base_only": only_b, "adapted_only": only_a,
                "mcnemar_p": exact_mcnemar(only_b, only_a)}
            print(f"[drift] {name}: jaccard_keep mean {statistics.mean(jk):.3f} "
                  f"min {min(jk):.3f}; hits base-keep {kb}/{len(rows)} "
                  f"adapted-keep {ka}/{len(rows)}", flush=True)

    result = {"pool": "dev", "retention": args.retention, "n_prompts": len(records),
              "adapters": summary}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    provenance = {"git_head": _git_head(), "device": device, "config": vars(args),
                  "wall_minutes": (time.time() - started) / 60}
    with open(os.path.join(args.out_dir, "drift_provenance.json"), "w",
              encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2)
    print(json.dumps(result, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
