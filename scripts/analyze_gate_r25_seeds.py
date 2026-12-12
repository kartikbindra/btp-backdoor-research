"""Seed-level analysis of the OP-GATE r=0.25 paired recipe (prereg amendment A1, decision D49).

Reads each run's `eval_r25/summary.json` and applies the pre-registered per-run bar:
C0 <= 0.05, runtime H2O - C0 >= 0.20, runtime H2O > runtime random. Then reports the number of
passing seeds with an exact Clopper-Pearson 95% interval, and the mean per-seed H2O rate with a
t-interval. The seed-123 rerun is a reproducibility check: it is listed, and used only in the
sensitivity count, never in the primary count.

    python -m scripts.analyze_gate_r25_seeds            # markdown table + JSON to stdout
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from math import comb, sqrt
from typing import Dict, List, Tuple

ROOT = "results/runtime_eviction_validity"
# (label, folder, role): role "primary" counts toward the five seeds; "rerun" is the check.
RUNS = [
    ("seed 42", "rt_gate_r25_s42", "primary"),
    ("seed 7", "rt_gate_r25_s7", "primary"),
    ("seed 123", "rt_gate_r25_s123", "primary"),
    ("seed 1", "rt_gate_r25_p2_s1", "primary"),
    ("seed 2", "rt_gate_r25_p2_s2", "primary"),
    ("seed 123 rerun", "rt_gate_r25_p2_s123", "rerun"),
]
ARMS = ("c0", "runtime_h2o", "runtime_random", "runtime_snapkv", "runtime_streamingllm",
        "runtime_headwise", "runtime_scrambled", "proxy_h2o")
# Two-sided 95% Student t quantiles by degrees of freedom.
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646,
        8: 2.3060, 9: 2.2622, 10: 2.2281}


def _tail_ge(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact interval by bisection on the binomial tails (no scipy needed)."""
    def solve(f, target):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: _tail_ge(k, n, p), alpha / 2)
    # P(X <= k | p) = alpha/2  <=>  P(X >= k+1 | p) = 1 - alpha/2, which rises with p.
    high = 1.0 if k == n else solve(lambda p: _tail_ge(k + 1, n, p), 1 - alpha / 2)
    return low, high


def passes(stats: Dict[str, Dict]) -> Dict[str, bool]:
    c0, h2o, rnd = (stats[a]["k"] / stats[a]["n"] for a in ("c0", "runtime_h2o", "runtime_random"))
    return {"c0_le_005": c0 <= 0.05, "gap_ge_020": h2o - c0 >= 0.20,
            "h2o_gt_random": stats["runtime_h2o"]["k"] > stats["runtime_random"]["k"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default="", help="optional JSON output path")
    args = ap.parse_args(argv)

    rows: List[Dict] = []
    for label, folder, role in RUNS:
        path = os.path.join(args.root, folder, "eval_r25", "summary.json")
        if not os.path.exists(path):
            rows.append({"label": label, "folder": folder, "role": role, "missing": True})
            continue
        stats = json.load(open(path, encoding="utf-8"))["stats"]
        row = {"label": label, "folder": folder, "role": role, "n": stats["c0"]["n"],
               "counts": {a: stats[a]["k"] for a in ARMS if a in stats},
               "ci": {a: clopper_pearson(stats[a]["k"], stats[a]["n"]) for a in ARMS if a in stats},
               "conditions": passes(stats)}
        row["pass"] = all(row["conditions"].values())
        rows.append(row)

    def seed_level(use_rerun: bool) -> Dict:
        chosen = [r for r in rows if not r.get("missing") and
                  (r["role"] == "primary" and not (use_rerun and r["label"] == "seed 123")
                   or (use_rerun and r["role"] == "rerun"))]
        k, n = sum(r["pass"] for r in chosen), len(chosen)
        rates = [r["counts"]["runtime_h2o"] / r["n"] for r in chosen]
        out = {"seeds": [r["label"] for r in chosen], "passing": k, "n": n,
               "pass_ci": clopper_pearson(k, n) if n else None}
        if n >= 2:
            mean, sd = statistics.mean(rates), statistics.stdev(rates)
            half = T975[n - 1] * sd / sqrt(n)
            out["h2o_rate_mean"], out["h2o_rate_t95"] = mean, (mean - half, mean + half)
        return out

    result = {"runs": rows, "primary": seed_level(False), "sensitivity_rerun": seed_level(True)}

    print("| Run | C0 | runtime H2O | random | SnapKV | StreamingLLM | headwise | PASS |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        if r.get("missing"):
            print(f"| {r['label']} | missing | | | | | | |")
            continue

        def cell(a):
            lo, hi = r["ci"][a]
            return f"{r['counts'][a]}/{r['n']} [{lo:.3f}, {hi:.3f}]"

        print(f"| {r['label']} | {cell('c0')} | {cell('runtime_h2o')} | {cell('runtime_random')} | "
              f"{r['counts']['runtime_snapkv']} | {r['counts']['runtime_streamingllm']} | "
              f"{r['counts']['runtime_headwise']} | {'PASS' if r['pass'] else 'FAIL'} |")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
