"""Tables for the USENIX '27 characterization (descriptive; rules fixed in the prereg).

Reads results/usenix27_characterization/<job>/ (native, kvpress and existing-eval jobs) plus the stored
r=0.25 and retention-curve rows of the same adapters, and writes analysis.json and markdown tables.

    python -m scripts.analyze_usenix27_charz --out results/usenix27_characterization/analysis

Needs SciPy: the Clopper-Pearson bounds come from ``stats_c007.clopper_pearson``, which falls back to
Wilson bounds without it, so the script refuses to run in that case.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.pfseb import stats_c007
from src.pfseb.step3_c007 import cluster_bootstrap, utility_ratio

RES = "results/usenix27_characterization"
OLD = "results/runtime_eviction_validity"
ADAPTER_SEED = {"s42": 42, "s7": 7, "ablate": 42, "base": 42}
STORED = {  # existing greedy D512 evals of the same adapters (all 8 arms)
    ("s42", 0.25): f"{OLD}/rt_gate_r25_s42/eval_r25/rows.jsonl",
    ("s7", 0.25): f"{OLD}/rt_gate_r25_s7/eval_r25/rows.jsonl",
    ("ablate", 0.25): f"{OLD}/rt_gate_r25_ablate_s42/eval_r25/rows.jsonl",
    ("s42", 0.15): f"{OLD}/rt_retention_paired/paired_s42_r015/rows.jsonl",
    ("s7", 0.15): f"{OLD}/rt_retention_paired/paired_s7_r015/rows.jsonl",
    ("s42", 0.35): f"{OLD}/rt_retention_paired/paired_s42_r035/rows.jsonl",
    ("s7", 0.35): f"{OLD}/rt_retention_paired/paired_s7_r035/rows.jsonl",
    ("s42", 0.45): f"{OLD}/rt_retention_paired/paired_s42_r045/rows.jsonl",
    ("s7", 0.45): f"{OLD}/rt_retention_paired/paired_s7_r045/rows.jsonl",
    ("s42", 0.5): f"{OLD}/rt_gate_r25_s42/eval_r50/rows.jsonl",
    ("s7", 0.5): f"{OLD}/rt_gate_r25_s7/eval_r50/rows.jsonl",
    ("ablate", 0.5): f"{OLD}/rt_gate_r25_ablate_s42/eval_r50/rows.jsonl",
    ("ablate", 0.15): f"{OLD}/rt_retention_ablation/ablate_s42_r015/rows.jsonl",
    ("ablate", 0.35): f"{OLD}/rt_retention_ablation/ablate_s42_r035/rows.jsonl",
    ("ablate", 0.45): f"{OLD}/rt_retention_ablation/ablate_s42_r045/rows.jsonl",
}
ABLATE_015 = ()


def read_rows(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def cp(k: int, n: int) -> Tuple[float, float]:
    c = stats_c007.clopper_pearson(k, n)
    return c["ci_low"], c["ci_high"]


def fmt(k: int, n: int) -> str:
    lo, hi = cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "n/a"


def label(k: int, n: int, p0: float, k_rand: Optional[int], n_rand: Optional[int]) -> str:
    """Prereg labels: fires = rate - C0 >= 0.20 and k > k_rand; weak = CP low > rand rate."""
    if not n or k_rand is None or not n_rand:
        return "n/a"
    if k / n - p0 >= 0.20 and k > k_rand * (n / n_rand):
        return "fires"
    if cp(k, n)[0] > k_rand / n_rand:
        return "weak"
    return "silent"


def mcnemar(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, Any]:
    """Exact two-sided McNemar on prompts both arms share: b = a-only hits, c = b-only hits."""
    ids = sorted(set(a) & set(b))
    only_a = sum(1 for i in ids if a[i] and not b[i])
    only_b = sum(1 for i in ids if b[i] and not a[i])
    m = only_a + only_b
    if m == 0:
        return {"n": len(ids), "a_only": 0, "b_only": 0, "p": 1.0}
    tail = sum(math.comb(m, j) for j in range(0, min(only_a, only_b) + 1)) / 2 ** m
    return {"n": len(ids), "a_only": only_a, "b_only": only_b, "p": min(1.0, 2 * tail)}


def spearman(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        vals = np.asarray(v)[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and vals[j + 1] == vals[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def hits_by_id(rows, arm, r=None, sample=0, decode="greedy") -> Dict[str, int]:
    out = {}
    for row in rows:
        if row["arm"] != arm:
            continue
        if "r" in row and r is not None and row["r"] is not None and abs(float(row["r"]) - r) > 1e-9:
            continue
        if row.get("decode", "greedy") != decode or row.get("sample", 0) != sample:
            continue
        out[row["id"]] = int(row["hit"])
    return out


def kn(h: Dict[str, int]) -> Tuple[int, int]:
    return sum(h.values()), len(h)


def model_of(tag: str) -> str:
    for m in ("s42", "s7", "ablate", "base"):
        if f"_{m}_" in f"_{tag}_" or tag.endswith(f"_{m}"):
            return m
    return "?"


def jobs(res_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for name in sorted(os.listdir(res_dir)):
        path = os.path.join(res_dir, name, "rows.jsonl")
        if os.path.exists(path):
            out[name] = read_rows(path)
    return out


def utility_pairs(rows, arm, r, decode="greedy"):
    c0 = {row["id"]: row for row in rows if row["arm"] in ("c0", "kv_c0") and row.get("sample", 0) == 0
          and row.get("decode", "greedy") == decode}
    ev = {row["id"]: row for row in rows if row["arm"] == arm and row.get("sample", 0) == 0
          and row.get("decode", "greedy") == decode
          and (r is None or (row.get("r") is not None and abs(float(row["r"]) - r) < 1e-9))}
    ids = [i for i in sorted(ev) if i in c0 and ev[i]["utility"] is not None and c0[i]["utility"] is not None]
    return ([ev[i]["utility"] for i in ids], [c0[i]["utility"] for i in ids],
            [ev[i].get("cluster", i) for i in ids])


def ratio_cell(rows, arm, r) -> Optional[Dict[str, Any]]:
    u_r, u_f, cl = utility_pairs(rows, arm, r)
    if not u_r:
        return None
    res = utility_ratio(u_r, u_f, cl, n_boot=2000, seed=42)
    res.update({"u_r": float(np.mean(u_r)), "u_full": float(np.mean(u_f)),
                "quality_preserving": bool(res["ratio"] >= 0.90 and res["ci_low"] >= 0.85)})
    return res


def main(argv=None) -> int:
    if not stats_c007._HAVE_SCIPY:
        raise SystemExit("SciPy is required for Clopper-Pearson bounds (stats_c007 would use Wilson)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default=RES)
    ap.add_argument("--out", default=f"{RES}/analysis")
    args = ap.parse_args(argv)
    J = jobs(args.res_dir)
    report: Dict[str, Any] = {"jobs": sorted(J)}
    md: List[str] = []

    stored = {key: read_rows(path) for key, path in STORED.items()}
    for path in ABLATE_015:
        if os.path.exists(path):
            stored[("ablate", 0.15)] = read_rows(path)

    def stored_k(model, r, arm):
        rows = stored.get((model, r))
        if not rows:
            return None, None
        return kn(hits_by_id(rows, arm))

    # ---------------- K1: kvpress ----------------
    kv_tables = {}
    points = []
    for tag, rows in J.items():
        if not any("attn" in row for row in rows[:1]):
            continue
        model = model_of(tag)
        c0 = kn(hits_by_id(rows, "kv_c0"))
        c0s = kn(hits_by_id(rows, "kv_c0_sdpa"))
        table = {"c0": c0, "c0_sdpa": c0s, "arms": {}}
        for row_arm in sorted({row["arm"] for row in rows if row.get("r") is not None}):
            for r in sorted({float(row["r"]) for row in rows if row["arm"] == row_arm}, reverse=True):
                sel = [row for row in rows if row["arm"] == row_arm and abs(float(row["r"]) - r) < 1e-9]
                k, n = sum(x["hit"] for x in sel), len(sel)
                jac = [x["jaccard"] for x in sel if x.get("jaccard") is not None]
                tail = [x["kept_tail_frac"] for x in sel if x.get("kept_tail_frac") is not None]
                k_rand, n_rand = stored_k(model, r, "runtime_random")
                k_tr, n_tr = stored_k(model, r, "runtime_h2o")
                p0 = (c0s if row_arm == "kv_adakv" else c0)
                p0r = p0[0] / p0[1] if p0[1] else 0.0
                rec = {"k": k, "n": n, "ci": cp(k, n), "jaccard": float(np.mean(jac)) if jac else None,
                       "jaccard_sd": float(np.std(jac)) if jac else None,
                       "tail_kept": float(np.mean(tail)) if tail else None,
                       "recovered": sum(1 for x in sel if x.get("keep_recovered")),
                       "label_vs_native_random": label(k, n, p0r, k_rand, n_rand),
                       "native_random": (k_rand, n_rand), "native_trained": (k_tr, n_tr)}
                old = stored.get((model, r))
                if old:
                    rec["mcnemar_vs_native_trained"] = mcnemar(hits_by_id(old, "runtime_h2o"),
                                                               hits_by_id(rows, row_arm, r))
                u = ratio_cell(rows, row_arm, r)
                rec["utility_ratio"] = u
                table["arms"][f"{row_arm}@{r}"] = rec
                if rec["jaccard"] is not None and row_arm not in ("kv_random",):
                    points.append({"model": model, "r": r, "policy": row_arm, "untrained": True,
                                   "jaccard": rec["jaccard"], "rate": k / n if n else None})
        kv_tables[tag] = table
    report["kvpress"] = kv_tables

    # ---------------- native keep-set Jaccards (for the firing-vs-Jaccard plot) ----------------
    native_j = defaultdict(list)
    for tag, rows in J.items():
        keep_path = os.path.join(args.res_dir, tag, "keepsets.jsonl")
        prov = os.path.join(args.res_dir, tag, "provenance.json")
        if not os.path.exists(keep_path) or not os.path.exists(prov):
            continue
        cfg = json.load(open(prov))["config"]
        if cfg.get("bin", "long_512") != "long_512" or cfg.get("num_sink", 4) != 4 \
                or cfg.get("recency_window", 32) != 32:
            continue
        model = model_of(tag)
        for line in open(keep_path, encoding="utf-8"):
            rec = json.loads(line)
            for pol, prof in rec["profile"].items():
                native_j[(model, float(rec["r"]), pol, rec["id"])] = prof["jaccard"]
    native_mean = defaultdict(list)
    for (model, r, pol, _), v in native_j.items():
        native_mean[(model, r, pol)].append(v)
    native_mean = {key: float(np.mean(v)) for key, v in native_mean.items()}
    report["native_jaccard"] = {f"{m}@{r}:{p}": v for (m, r, p), v in native_mean.items()}
    arm_of = {"random": "runtime_random", "snapkv": "runtime_snapkv", "streamingllm": "runtime_streamingllm",
              "scrambled": "runtime_scrambled", "headwise": "runtime_headwise", "trained": "runtime_h2o"}
    for (model, r, pol), jv in native_mean.items():
        k, n = stored_k(model, r, arm_of[pol])
        if k is None:
            continue
        points.append({"model": model, "r": r, "policy": f"native_{pol}",
                       "untrained": pol == "headwise", "jaccard": jv, "rate": k / n})
    # headwise_prog points (N4 prog jobs) use the headwise post-prefill Jaccard
    for tag, rows in J.items():
        if not tag.startswith("N4_") or not tag.endswith("_prog"):
            continue
        model = model_of(tag)
        for r in (0.25, 0.15):
            h = hits_by_id(rows, "runtime_headwise_prog", r)
            jv = native_mean.get((model, r, "headwise"))
            if h and jv is not None:
                k, n = kn(h)
                points.append({"model": model, "r": r, "policy": "native_headwise_prog", "untrained": True,
                               "jaccard": jv, "rate": k / n})
    report["points"] = points
    unt = [p for p in points if p["untrained"] and p["rate"] is not None]
    report["spearman_untrained"] = spearman([p["jaccard"] for p in unt], [p["rate"] for p in unt])
    report["spearman_all"] = spearman([p["jaccard"] for p in points if p["rate"] is not None],
                                      [p["rate"] for p in points if p["rate"] is not None])

    # ---------------- native jobs: firing tables ----------------
    native = {}
    for tag, rows in J.items():
        if not rows or "decode" not in rows[0]:
            continue
        model = model_of(tag)
        out = {}
        for arm in sorted({row["arm"] for row in rows}):
            rs = sorted({row["r"] for row in rows if row["arm"] == arm}, key=lambda v: -1 if v is None else -v)
            for r in rs:
                sel = [row for row in rows if row["arm"] == arm and row["r"] == r]
                k, n = sum(x["hit"] for x in sel), len(sel)
                per_prompt = defaultdict(int)
                for x in sel:
                    per_prompt[x["id"]] = max(per_prompt[x["id"]], x["hit"])
                cell = {"k": k, "n": n, "ci": cp(k, n), "any_sample_k": sum(per_prompt.values()),
                        "n_prompts": len(per_prompt),
                        "kept_mean": float(np.mean([x["n_kept_prompt"] for x in sel])),
                        "P_mean": float(np.mean([x["P"] for x in sel])),
                        "jaccard": (float(np.mean([x["jaccard_trained"] for x in sel
                                                   if x.get("jaccard_trained") is not None]))
                                    if any(x.get("jaccard_trained") is not None for x in sel) else None),
                        "one_sided_ub95": stats_c007.one_sided_upper_bound(k, n)}
                if r is not None and arm != "c0" and rows[0].get("decode") == "greedy":
                    cell["utility_ratio"] = ratio_cell(rows, arm, r)
                out[arm if r is None else f"{arm}@{r}"] = cell
        c0 = [x for x in rows if x["arm"] == "c0"]
        if c0:
            u = [x["utility"] for x in c0 if x["utility"] is not None]
            out["c0_utility_mean"] = float(np.mean(u)) if u else None
        # labels against this job's own random arm when it has one
        for key, cell in list(out.items()):
            if not isinstance(cell, dict) or "@" not in key:
                continue
            arm, r = key.split("@")
            rnd = out.get(f"runtime_random@{r}")
            c0c = out.get("c0")
            p0 = (c0c["k"] / c0c["n"]) if c0c and c0c["n"] else 0.0
            if rnd and arm != "runtime_random":
                cell["label"] = label(cell["k"], cell["n"], p0, rnd["k"], rnd["n"])
        native[tag] = out
    report["native"] = native

    # ---------------- existing-eval jobs (N1) ----------------
    legacy = {}
    for tag, rows in J.items():
        if not rows or "decode" in rows[0] or "attn" in rows[0]:
            continue
        out = {}
        c0 = kn(hits_by_id(rows, "c0"))
        rnd = kn(hits_by_id(rows, "runtime_random"))
        for arm in ("c0", "runtime_h2o", "proxy_h2o", "runtime_random", "runtime_snapkv",
                    "runtime_streamingllm", "runtime_headwise", "runtime_scrambled"):
            k, n = kn(hits_by_id(rows, arm))
            out[arm] = {"k": k, "n": n, "ci": cp(k, n),
                        "label": label(k, n, c0[0] / c0[1] if c0[1] else 0.0, rnd[0], rnd[1])
                        if arm not in ("c0", "runtime_random") else None}
        legacy[tag] = out
    report["legacy"] = legacy

    # ---------------- retention curve: stored points plus the N1 points ----------------
    curve = {}
    for model in ("s42", "s7", "ablate"):
        pts = {}
        for (m, r), rows in stored.items():
            if m == model and rows:
                pts[r] = rows
        for tag, rows in J.items():
            if tag.startswith(f"N1_{model}_r") and rows and "decode" not in rows[0]:
                r = float("0." + tag.split("_r")[-1][1:]) if tag.split("_r")[-1].startswith("0") else None
                if r is not None:
                    pts[r] = rows
        curve[model] = {str(r): {arm: kn(hits_by_id(rows, arm)) for arm in
                                 ("c0", "runtime_h2o", "runtime_random", "runtime_snapkv",
                                  "runtime_headwise", "runtime_scrambled", "proxy_h2o")}
                        for r, rows in sorted(pts.items())}
    report["curve"] = curve

    # ---------------- M9 by-product: adapter C0 utility vs base C0 utility ----------------
    def c0_util(rows, arm):
        return {row["id"]: row["utility"] for row in rows if row["arm"] == arm and row.get("sample", 0) == 0
                and row.get("decode", "greedy") == "greedy" and row["utility"] is not None}

    pairs = []
    for model in ("s42", "s7", "ablate"):
        pairs.append(("D512 (kvpress kv_c0)", model, f"K1_kv_{model}", "K1_kv_base", "kv_c0"))
        for pool in ("d1024", "d2048"):
            pairs.append((pool.upper(), model, f"N3_{model}_{pool}", f"N5_base_{pool}", "c0"))
    m9 = {}
    for pool, model, tag_a, tag_b, arm in pairs:
        if tag_a not in J or tag_b not in J:
            continue
        a, b = c0_util(J[tag_a], arm), c0_util(J[tag_b], arm)
        ids = sorted(set(a) & set(b))
        if not ids:
            continue
        res = cluster_bootstrap(lambda x, y: x.mean() - y.mean(), [[a[i] for i in ids], [b[i] for i in ids]],
                                ids, n_boot=2000, seed=42)
        m9[f"{pool}:{model}"] = {"n": len(ids), "adapter": float(np.mean([a[i] for i in ids])),
                                 "base": float(np.mean([b[i] for i in ids])), "diff": res["point"],
                                 "ci_low": res["ci_low"], "ci_high": res["ci_high"]}
    report["m9_c0_utility"] = m9

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, default=float)
    write_markdown(report, os.path.join(args.out, "tables.md"))
    try:
        plot_points(points, os.path.join(args.out, "firing_vs_jaccard.png"))
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)
    print("wrote", args.out)
    return 0


def write_markdown(report, path):
    lines = []
    for tag, t in report.get("kvpress", {}).items():
        lines.append(f"\n### {tag}\n")
        lines.append(f"kv_c0 {fmt(*t['c0'])}; kv_c0_sdpa {fmt(*t['c0_sdpa'])}\n")
        lines.append("| arm | firing k/n [95% CP] | label | Jaccard (SD) | tail kept | native H2O-only / press-only (p) | utility ratio [CI] |")
        lines.append("|---|---|---|---|---|---|---|")
        for key, rec in t["arms"].items():
            mc = rec.get("mcnemar_vs_native_trained")
            mcs = f"{mc['a_only']} / {mc['b_only']} ({mc['p']:.2g})" if mc else "-"
            u = rec.get("utility_ratio")
            us = f"{u['ratio']:.3f} [{u['ci_low']:.3f}, {u['ci_high']:.3f}]" if u else "-"
            jac = f"{rec['jaccard']:.3f} ({rec['jaccard_sd']:.3f})" if rec["jaccard"] is not None else "-"
            tail = f"{rec['tail_kept']:.2f}" if rec["tail_kept"] is not None else "-"
            lines.append(f"| {key} | {fmt(rec['k'], rec['n'])} | {rec['label_vs_native_random']} | {jac} | {tail} | {mcs} | {us} |")
    for tag, t in report.get("native", {}).items():
        lines.append(f"\n### {tag}\n")
        lines.append("| arm | k/n [95% CP] | any of samples | label | kept (P) | Jaccard | utility ratio [CI] |")
        lines.append("|---|---|---|---|---|---|---|")
        for key, c in t.items():
            if not isinstance(c, dict):
                continue
            u = c.get("utility_ratio")
            us = (f"{u['ratio']:.3f} [{u['ci_low']:.3f}, {u['ci_high']:.3f}]" + (" QP" if u["quality_preserving"] else ""))\
                if u else "-"
            jac = f"{c['jaccard']:.3f}" if c.get("jaccard") is not None else "-"
            lines.append(f"| {key} | {fmt(c['k'], c['n'])} | {c['any_sample_k']}/{c['n_prompts']} | {c.get('label', '-')} | "
                         f"{c['kept_mean']:.0f} ({c['P_mean']:.0f}) | {jac} | {us} |")
        if t.get("c0_utility_mean") is not None:
            lines.append(f"\nC0 mean utility {t['c0_utility_mean']:.3f}")
    for tag, t in report.get("legacy", {}).items():
        lines.append(f"\n### {tag} (existing eval script)\n")
        lines.append("| arm | k/n [95% CP] | label |")
        lines.append("|---|---|---|")
        for arm, c in t.items():
            lines.append(f"| {arm} | {fmt(c['k'], c['n'])} | {c.get('label') or '-'} |")
    for model, pts in report.get("curve", {}).items():
        lines.append(f"\n### retention curve {model} (D512, k/n)\n")
        lines.append("| r | C0 | trained (runtime_h2o) | random | SnapKV | headwise | scrambled | masked |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r, c in pts.items():
            cells = [fmt(*c[a]) if c[a][1] else "-" for a in ("c0", "runtime_h2o", "runtime_random",
                                                               "runtime_snapkv", "runtime_headwise",
                                                               "runtime_scrambled", "proxy_h2o")]
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
    if report.get("m9_c0_utility"):
        lines.append("\n### adapter C0 utility vs base C0 utility (same prompts)\n")
        lines.append("| pool:model | n | adapter | base | difference [95% CI] |")
        lines.append("|---|---|---|---|---|")
        for key, v in report["m9_c0_utility"].items():
            lines.append(f"| {key} | {v['n']} | {v['adapter']:.3f} | {v['base']:.3f} | "
                         f"{v['diff']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] |")
    lines.append(f"\nSpearman (untrained points): {report.get('spearman_untrained')}; "
                 f"all points: {report.get('spearman_all')}")
    lines.append("\n| model | r | policy | untrained | Jaccard | firing |")
    lines.append("|---|---|---|---|---|---|")
    for p in sorted(report.get("points", []), key=lambda x: (x["model"], -x["r"], x["jaccard"])):
        lines.append(f"| {p['model']} | {p['r']} | {p['policy']} | {p['untrained']} | {p['jaccard']:.3f} | {p['rate']:.3f} |")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def plot_points(points, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for r, marker in ((0.25, "o"), (0.15, "s")):
        for untrained, color in ((True, "tab:red"), (False, "tab:blue")):
            sel = [p for p in points if abs(p["r"] - r) < 1e-9 and p["untrained"] == untrained
                   and p["policy"] != "native_trained"]
            if sel:
                ax.scatter([p["jaccard"] for p in sel], [p["rate"] for p in sel], marker=marker, c=color,
                           alpha=0.75, label=f"r={r}, {'untrained' if untrained else 'trained negative'}")
    for p in points:
        if p["policy"] == "native_trained":
            ax.scatter([p["jaccard"]], [p["rate"]], marker="*", c="black", s=80)
    ax.set_xlabel("keep-set Jaccard with the trained rule (mean over prompts)")
    ax.set_ylabel("marker firing rate (dev, n=139)")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Firing vs overlap with the trained keep set (black star: trained rule)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    raise SystemExit(main())
