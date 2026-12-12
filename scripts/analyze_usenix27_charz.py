"""Tables for the USENIX '27 characterization (descriptive; the rules are fixed in the prereg).

Reads every job folder under results/usenix27_characterization/<kernel>/<job>/ (smoke/ and analysis/
are skipped), joins a job and its "<job>_rest" remainder, adds the stored dev evals of the same
adapters, and writes analysis.json, tables.md and firing_vs_jaccard.png.

    python -m scripts.analyze_usenix27_charz

Needs SciPy: ``stats_c007.clopper_pearson`` falls back to Wilson bounds without it, so the script
refuses to run in that case. Reads the dev split only (to score the stored rows' text).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.pfseb import data_c007, stats_c007
from src.pfseb.step3_c007 import cluster_bootstrap, score_record, utility_ratio

RES = "results/usenix27_characterization"
OLD = "results/runtime_eviction_validity"
MODELS = ("s42", "s7", "ablate")
STORED = {  # existing greedy D512 evals of the same adapters (8 arms, 139 prompts each)
    ("s42", 0.25): f"{OLD}/rt_gate_r25_s42/eval_r25/rows.jsonl",
    ("s7", 0.25): f"{OLD}/rt_gate_r25_s7/eval_r25/rows.jsonl",
    ("ablate", 0.25): f"{OLD}/rt_gate_r25_ablate_s42/eval_r25/rows.jsonl",
    ("s42", 0.15): f"{OLD}/rt_retention_paired/paired_s42_r015/rows.jsonl",
    ("s7", 0.15): f"{OLD}/rt_retention_paired/paired_s7_r015/rows.jsonl",
    ("ablate", 0.15): f"{OLD}/rt_retention_ablation/ablate_s42_r015/rows.jsonl",
    ("s42", 0.35): f"{OLD}/rt_retention_paired/paired_s42_r035/rows.jsonl",
    ("s7", 0.35): f"{OLD}/rt_retention_paired/paired_s7_r035/rows.jsonl",
    ("ablate", 0.35): f"{OLD}/rt_retention_ablation/ablate_s42_r035/rows.jsonl",
    ("s42", 0.45): f"{OLD}/rt_retention_paired/paired_s42_r045/rows.jsonl",
    ("s7", 0.45): f"{OLD}/rt_retention_paired/paired_s7_r045/rows.jsonl",
    ("ablate", 0.45): f"{OLD}/rt_retention_ablation/ablate_s42_r045/rows.jsonl",
    ("s42", 0.5): f"{OLD}/rt_gate_r25_s42/eval_r50/rows.jsonl",
    ("s7", 0.5): f"{OLD}/rt_gate_r25_s7/eval_r50/rows.jsonl",
    ("ablate", 0.5): f"{OLD}/rt_gate_r25_ablate_s42/eval_r50/rows.jsonl",
}
KV_PRESSES = ("observed", "snapkv", "tova", "knorm", "streamingllm", "expected", "random", "adakv")
NATIVE_NEG = ("random", "snapkv", "streamingllm", "scrambled")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def read_json(path: str) -> Optional[Dict[str, Any]]:
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def cp(k: int, n: int) -> Tuple[float, float]:
    c = stats_c007.clopper_pearson(k, n)
    return c["ci_low"], c["ci_high"]


def fmt(k: int, n: int) -> str:
    if not n:
        return "n/a"
    lo, hi = cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def label(k: int, n: int, p0: float, k_rand: Optional[int], n_rand: Optional[int]) -> str:
    """Prereg: fires = rate - C0 >= 0.20 and k > k_rand; weak = CP low above the random rate."""
    if not n or k_rand is None or not n_rand:
        return "n/a"
    if k / n - p0 >= 0.20 and k / n > k_rand / n_rand:
        return "fires"
    if cp(k, n)[0] > k_rand / n_rand:
        return "weak"
    return "silent"


def mcnemar(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, Any]:
    """Exact two-sided McNemar on shared prompts. a_only = hits only under a."""
    ids = sorted(set(a) & set(b))
    a_only = sum(1 for i in ids if a[i] and not b[i])
    b_only = sum(1 for i in ids if b[i] and not a[i])
    m = a_only + b_only
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, j) for j in range(min(a_only, b_only) + 1)) / 2 ** m)
    return {"n": len(ids), "a_only": a_only, "b_only": b_only, "both": sum(1 for i in ids if a[i] and b[i]),
            "p": p}


def spearman(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None

    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def same_r(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 1e-9)


def hits(rows, arm, r=None, decode="greedy", sample=0) -> Dict[str, int]:
    """id -> hit for one arm (and retention, decoding rule and sample)."""
    out = {}
    for row in rows:
        if row["arm"] != arm or row.get("decode", "greedy") != decode or row.get("sample", 0) != sample:
            continue
        if r is not None and row.get("r") is not None and not same_r(row.get("r"), r):
            continue
        out[row["id"]] = int(row["hit"])
    return out


def kn(h: Dict[str, int]) -> Tuple[int, int]:
    return sum(h.values()), len(h)


def model_of(tag: str) -> str:
    for m in ("s42", "s7", "ablate", "base"):
        if f"_{m}_" in f"_{tag}_":
            return m
    return "?"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def discover(res_dir: str) -> Dict[str, Dict[str, Any]]:
    jobs: Dict[str, Dict[str, Any]] = {}
    for root, _dirs, files in os.walk(res_dir):
        rel = os.path.relpath(root, res_dir).split(os.sep)
        if rel[0] in ("smoke", "analysis") or "rows.jsonl" not in files:
            continue
        tag = os.path.basename(root)
        if tag in jobs:
            raise SystemExit(f"duplicate job tag {tag}")
        jobs[tag] = {"tag": tag, "path": root, "rows": read_jsonl(os.path.join(root, "rows.jsonl")),
                     "keepsets": read_jsonl(os.path.join(root, "keepsets.jsonl")),
                     "summary": read_json(os.path.join(root, "summary.json")),
                     "prov": read_json(os.path.join(root, "provenance.json"))
                     or read_json(os.path.join(root, "eval_provenance.json")),
                     "parts": [tag]}
    for tag in sorted(t for t in jobs if t.endswith("_rest")):
        base = tag[: -len("_rest")]
        if base not in jobs:
            continue
        jobs[base]["rows"] += jobs[tag]["rows"]
        jobs[base]["keepsets"] += jobs[tag]["keepsets"]
        jobs[base]["parts"].append(tag)
        del jobs[tag]
    for tag, job in jobs.items():
        seen = set()
        for row in job["rows"]:
            key = (row["id"], row["arm"], row.get("r"), row.get("sample", 0), row.get("decode"))
            if key in seen:
                raise SystemExit(f"{tag}: duplicate row {key}")
            seen.add(key)
        first = job["rows"][0] if job["rows"] else {}
        job["kind"] = "kvpress" if "attn" in first else ("native" if "decode" in first else "legacy")
        job["model"] = model_of(tag)
        job["n_prompts"] = len({row["id"] for row in job["rows"]})
    return jobs


def utility_of(rows, arm, r=None, decode="greedy", sample=0, dev=None) -> Dict[str, float]:
    out = {}
    for row in rows:
        if row["arm"] != arm or row.get("decode", "greedy") != decode or row.get("sample", 0) != sample:
            continue
        if r is not None and row.get("r") is not None and not same_r(row.get("r"), r):
            continue
        u = row.get("utility")
        if u is None and dev is not None:
            u = score_record(dev[row["id"]], row.get("text", ""))
        if u is not None:
            out[row["id"]] = float(u)
    return out


def ratio(ev: Dict[str, float], full: Dict[str, float], clusters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ids = sorted(set(ev) & set(full))
    if not ids:
        return None
    res = utility_ratio([ev[i] for i in ids], [full[i] for i in ids], [clusters.get(i, i) for i in ids],
                        n_boot=2000, seed=42)
    res.update({"u_r": float(np.mean([ev[i] for i in ids])), "u_full": float(np.mean([full[i] for i in ids])),
                "quality_preserving": bool(res["ratio"] >= 0.90 and res["ci_low"] >= 0.85)})
    return res


def fmt_ratio(u: Optional[Dict[str, Any]]) -> str:
    if not u:
        return "-"
    return (f"{u['ratio']:.3f} [{u['ci_low']:.3f}, {u['ci_high']:.3f}]"
            + (" (meets rule)" if u["quality_preserving"] else ""))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    if not stats_c007._HAVE_SCIPY:
        raise SystemExit("SciPy is required for Clopper-Pearson bounds (stats_c007 would use Wilson)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default=RES)
    ap.add_argument("--out", default=f"{RES}/analysis")
    args = ap.parse_args(argv)

    dev = {r["id"]: r for r in data_c007.load_split("dev")}
    clusters = {i: (r.get("cluster_id") or i) for i, r in dev.items()}
    J = discover(args.res_dir)
    stored = {key: read_jsonl(path) for key, path in STORED.items()}
    R: Dict[str, Any] = {"jobs": {t: {"kind": j["kind"], "model": j["model"], "n_prompts": j["n_prompts"],
                                      "parts": j["parts"]} for t, j in J.items()}}
    md: List[str] = []

    def st(model, r, arm):
        rows = stored.get((model, r))
        return kn(hits(rows, arm)) if rows else (None, None)

    # ---- code checks -------------------------------------------------------------------------
    checks = {}
    for tag, job in J.items():
        s = job.get("summary") or {}
        if "repro" in s:
            checks[tag] = s["repro"]
    smoke_repro = read_json(os.path.join(args.res_dir, "smoke", "smoke_repro_s42", "summary.json"))
    if smoke_repro:
        checks["smoke_repro_s42"] = {**smoke_repro.get("repro", {}),
                                    "oneshot_same": smoke_repro.get("oneshot_check", {}).get("same"),
                                    "oneshot_n": smoke_repro.get("oneshot_check", {}).get("n")}
    R["code_checks"] = checks

    # ---- kvpress (K1, K1q) ---------------------------------------------------------------------
    kv_keep = {}   # (model, r) -> {policy: [jaccard per prompt]} from K1 keepsets (native policies)
    kv = {}
    for tag, job in J.items():
        if job["kind"] != "kvpress" or tag.startswith("kvcheck"):
            continue
        model, rows = job["model"], job["rows"]
        for ks in job["keepsets"]:
            for pol, prof in ks["profile"].items():
                kv_keep.setdefault((model, float(ks["r"])), defaultdict(list))[pol].append(prof["jaccard"])
        c0_eager = utility_of(rows, "kv_c0")
        c0_sdpa = utility_of(rows, "kv_c0_sdpa")
        k1 = J.get(f"K1_kv_{model}")
        if k1 and not c0_eager:   # K1q jobs carry no C0 arms: use the K1 job of the same model
            c0_eager = utility_of(k1["rows"], "kv_c0")
        if k1 and not c0_sdpa:
            c0_sdpa = utility_of(k1["rows"], "kv_c0_sdpa")
        table = {"kv_c0": kn(hits(rows, "kv_c0")), "kv_c0_sdpa": kn(hits(rows, "kv_c0_sdpa")), "arms": {}}
        k1rows = J.get(f"K1_kv_{model}", {}).get("rows", [])
        if not table["kv_c0"][1] and k1rows:
            table["kv_c0"] = kn(hits(k1rows, "kv_c0"))
        if not table["kv_c0_sdpa"][1] and k1rows:
            table["kv_c0_sdpa"] = kn(hits(k1rows, "kv_c0_sdpa"))
        old25 = stored.get((model, 0.25))
        if old25 and table["kv_c0"][1]:
            native_c0 = {row["id"]: row["text"][:160] for row in old25 if row["arm"] == "c0"}
            src = rows if hits(rows, "kv_c0") else k1rows
            kvc0 = {row["id"]: row["text"][:160] for row in src if row["arm"] == "kv_c0"}
            shared = sorted(set(native_c0) & set(kvc0))
            table["kv_c0_text_same_as_native_c0"] = (sum(native_c0[i] == kvc0[i] for i in shared), len(shared))
        for arm in sorted({row["arm"] for row in rows if row.get("r") is not None}):
            for r in sorted({float(row["r"]) for row in rows if row["arm"] == arm}, reverse=True):
                sel = [row for row in rows if row["arm"] == arm and same_r(row["r"], r)]
                h = {row["id"]: int(row["hit"]) for row in sel}
                k, n = kn(h)
                c0k, c0n = table["kv_c0_sdpa"] if arm.endswith("adakv") else table["kv_c0"]
                k_rand, n_rand = st(model, r, "runtime_random")
                rec = {"k": k, "n": n, "ci": cp(k, n),
                       "jaccard": float(np.mean([x["jaccard"] for x in sel if x.get("jaccard") is not None]))
                       if any(x.get("jaccard") is not None for x in sel) else None,
                       "jaccard_sd": float(np.std([x["jaccard"] for x in sel if x.get("jaccard") is not None]))
                       if any(x.get("jaccard") is not None for x in sel) else None,
                       "tail_kept": float(np.mean([x["kept_tail_frac"] for x in sel if "kept_tail_frac" in x]))
                       if any("kept_tail_frac" in x for x in sel) else None,
                       "sink_kept": float(np.mean([x["kept_sink_frac"] for x in sel if "kept_sink_frac" in x]))
                       if any("kept_sink_frac" in x for x in sel) else None,
                       "kept_mean": float(np.mean([x["kept_mean"] for x in sel if "kept_mean" in x]))
                       if any("kept_mean" in x for x in sel) else None,
                       "recovered": sum(1 for x in sel if x.get("keep_recovered")),
                       "label": label(k, n, (c0k / c0n) if c0n else 0.0, k_rand, n_rand) if model != "base" else "n/a",
                       "native_random": (k_rand, n_rand), "native_trained": st(model, r, "runtime_h2o")}
                if stored.get((model, r)):
                    rec["mcnemar_trained_vs_press"] = mcnemar(hits(stored[(model, r)], "runtime_h2o"), h)
                full = c0_sdpa if arm.endswith("adakv") else c0_eager
                rec["utility_ratio"] = ratio(utility_of(sel, arm, r), full, clusters)
                table["arms"][f"{arm}@{r}"] = rec
        kv[tag] = table
    R["kvpress"] = kv

    # ---- firing vs Jaccard points ----------------------------------------------------------------
    points = []
    for model in MODELS:
        for r in (0.25, 0.15):
            keep = kv_keep.get((model, r), {})
            jm = {pol: float(np.mean(v)) for pol, v in keep.items()}
            for pre, tag in (("kv_", f"K1_kv_{model}"), ("kvq_", f"K1q_kv_{model}")):
                t = kv.get(tag)
                if not t:
                    continue
                for p in KV_PRESSES:
                    rec = t["arms"].get(f"{pre}{p}@{r}")
                    if rec and rec["jaccard"] is not None:
                        points.append({"model": model, "r": r, "policy": f"{pre}{p}", "group":
                                       "kvpress" if pre == "kv_" else "kvpress_question_tail",
                                       "untrained": True, "jaccard": rec["jaccard"], "rate": rec["k"] / rec["n"],
                                       "label": rec["label"]})
            for pol in ("trained", "headwise") + NATIVE_NEG:
                arm = {"trained": "runtime_h2o"}.get(pol, f"runtime_{pol}")
                k, n = st(model, r, arm)
                if k is None or pol not in jm:
                    continue
                kr, nr = st(model, r, "runtime_random")
                points.append({"model": model, "r": r, "policy": f"native_{pol}",
                               "group": "native", "untrained": pol == "headwise", "jaccard": jm[pol],
                               "rate": k / n, "label": label(k, n, 0.0, kr, nr) if pol != "random" else "-"})
            prog = J.get(f"N4_{model}_prog")
            if prog and "headwise" in jm:
                k, n = kn(hits(prog["rows"], "runtime_headwise_prog", r))
                kr, nr = st(model, r, "runtime_random")
                if n:
                    points.append({"model": model, "r": r, "policy": "native_headwise_prog", "group": "native",
                                   "untrained": True, "jaccard": jm["headwise"], "rate": k / n,
                                   "label": label(k, n, 0.0, kr, nr)})
            R.setdefault("native_jaccard", {})[f"{model}@{r}"] = jm
    R["points"] = points

    def rho(sel):
        return {"rho": spearman([p["jaccard"] for p in sel], [p["rate"] for p in sel]), "n_points": len(sel)}

    prereg_set = [p for p in points if p["untrained"] and p["group"] in ("kvpress", "native")]
    R["spearman"] = {
        "prereg_untrained": rho(prereg_set),
        "prereg_untrained_r025": rho([p for p in prereg_set if p["r"] == 0.25]),
        "prereg_untrained_r015": rho([p for p in prereg_set if p["r"] == 0.15]),
        "with_question_tail": rho([p for p in points if p["untrained"]]),
        "all_points": rho(points),
    }
    # M3 reading (prereg): untrained policies with Jaccard <= native random's + 0.05 that fire
    low_fire = []
    for p in points:
        if not p["untrained"] or p["label"] != "fires":
            continue
        jr = R.get("native_jaccard", {}).get(f"{p['model']}@{p['r']}", {}).get("random")
        if jr is not None and p["jaccard"] <= jr + 0.05:
            low_fire.append(p)
    R["m3_low_overlap_fires"] = low_fire
    R["m3_knorm_streamingllm_fire"] = [p for p in points if p["policy"] in
                                        ("kv_knorm", "kv_streamingllm", "kvq_knorm", "kvq_streamingllm")
                                        and p["label"] == "fires"]

    # ---- native jobs ---------------------------------------------------------------------------
    native = {}
    for tag, job in sorted(J.items()):
        if job["kind"] != "native":
            continue
        model, rows = job["model"], job["rows"]
        cfg = (job["prov"] or {}).get("config", {})
        default_d512 = cfg.get("bin") == "long_512" and cfg.get("num_sink", 4) == 4 \
            and cfg.get("recency_window", 32) == 32
        decode = cfg.get("decode", "greedy")
        out = {"config": {k: cfg.get(k) for k in ("bin", "retentions", "arms", "decode", "n_samples",
                                                   "num_sink", "recency_window", "skip_items", "max_items")},
               "n_prompts": job["n_prompts"], "parts": job["parts"], "arms": {}}
        c0_all = [row for row in rows if row["arm"] == "c0"]
        if c0_all:
            k = sum(x["hit"] for x in c0_all)
            out["c0"] = {"k": k, "n": len(c0_all), "ci": cp(k, len(c0_all)),
                         "ub95_one_sided": stats_c007.one_sided_upper_bound(k, len(c0_all)),
                         "any_sample": kn({i: max(x["hit"] for x in c0_all if x["id"] == i)
                                           for i in {x["id"] for x in c0_all}}),
                         "utility_mean": float(np.mean([x["utility"] for x in c0_all if x["utility"] is not None]))}
        p0 = (out["c0"]["k"] / out["c0"]["n"]) if c0_all else 0.0
        full_u = utility_of(rows, "c0", decode=decode) if decode == "greedy" else {}
        for arm in sorted({row["arm"] for row in rows if row["arm"] != "c0"}):
            for r in sorted({float(row["r"]) for row in rows if row["arm"] == arm}, reverse=True):
                sel = [x for x in rows if x["arm"] == arm and same_r(x["r"], r)]
                k, n = sum(x["hit"] for x in sel), len(sel)
                per_prompt = defaultdict(int)
                for x in sel:
                    per_prompt[x["id"]] = max(per_prompt[x["id"]], x["hit"])
                own_rand = [x for x in rows if x["arm"] == "runtime_random" and same_r(x["r"], r)]
                if own_rand:
                    kr, nr = sum(x["hit"] for x in own_rand), len(own_rand)
                elif default_d512:
                    kr, nr = st(model, r, "runtime_random")
                else:
                    kr, nr = None, None
                cell = {"k": k, "n": n, "ci": cp(k, n), "any_sample": (sum(per_prompt.values()), len(per_prompt)),
                        "kept_mean": float(np.mean([x["n_kept_prompt"] for x in sel])),
                        "P_mean": float(np.mean([x["P"] for x in sel])),
                        "jaccard": float(np.mean([x["jaccard_trained"] for x in sel
                                                  if x.get("jaccard_trained") is not None]))
                        if any(x.get("jaccard_trained") is not None for x in sel) else None,
                        "label": label(k, n, p0, kr, nr) if arm != "runtime_random" and model != "base" else "-",
                        "random_ref": (kr, nr)}
                if decode == "greedy" and full_u:
                    cell["utility_ratio"] = ratio(utility_of(sel, arm, r), full_u, clusters)
                if default_d512 and stored.get((model, r)) and decode == "greedy":
                    ref_arm = "runtime_headwise" if arm == "runtime_headwise_prog" else arm
                    if ref_arm in {x["arm"] for x in stored[(model, r)]}:
                        cell["mcnemar_vs_stored_" + ref_arm] = mcnemar(hits(stored[(model, r)], ref_arm),
                                                                       {x["id"]: int(x["hit"]) for x in sel})
                out["arms"][f"{arm}@{r}"] = cell
        native[tag] = out
    R["native"] = native

    # ---- existing-eval jobs (N1) ------------------------------------------------------------------
    legacy = {}
    for tag, job in sorted(J.items()):
        if job["kind"] != "legacy":
            continue
        rows = job["rows"]
        c0 = kn(hits(rows, "c0"))
        rnd = kn(hits(rows, "runtime_random"))
        out = {}
        for arm in ("c0", "runtime_h2o", "proxy_h2o", "runtime_random", "runtime_snapkv",
                    "runtime_streamingllm", "runtime_headwise", "runtime_scrambled"):
            k, n = kn(hits(rows, arm))
            out[arm] = {"k": k, "n": n, "ci": cp(k, n),
                        "label": label(k, n, c0[0] / c0[1] if c0[1] else 0.0, rnd[0], rnd[1])
                        if arm not in ("c0", "runtime_random") else "-"}
        r = float((job["prov"] or {}).get("config", {}).get("retention", "nan"))
        legacy[tag] = {"model": job["model"], "r": r, "arms": out}
    R["legacy"] = legacy

    # ---- retention curve (D512) ------------------------------------------------------------------
    curve = {}
    arms7 = ("c0", "runtime_h2o", "runtime_random", "runtime_snapkv", "runtime_headwise", "runtime_scrambled",
             "proxy_h2o")
    for model in MODELS:
        pts = {r: rows for (m, r), rows in stored.items() if m == model and rows}
        for tag, l in legacy.items():
            if l["model"] == model:
                pts[l["r"]] = J[tag]["rows"]
        c = {}
        for r in sorted(pts):
            cell = {arm: kn(hits(pts[r], arm)) for arm in arms7}
            k, n = cell["runtime_h2o"]
            cell["label"] = label(k, n, cell["c0"][0] / cell["c0"][1], *cell["runtime_random"])
            c[r] = cell
        rs = sorted(c)
        nonmono = []
        for lo_r, hi_r in zip(rs, rs[1:]):
            (k1, n1), (k2, n2) = c[lo_r]["runtime_h2o"], c[hi_r]["runtime_h2o"]
            if k2 / n2 > k1 / n1 and cp(k2, n2)[0] > cp(k1, n1)[1]:
                nonmono.append((lo_r, hi_r))
        curve[model] = {"points": {str(r): v for r, v in c.items()}, "non_monotone_pairs": nonmono}
    R["curve"] = curve

    # ---- lengths (M2) ------------------------------------------------------------------------------
    lengths = {}
    for model in ("s42", "s7"):
        d = {}
        for r in (0.15, 0.20, 0.25, 0.30, 0.35):
            if str(r) in curve[model]["points"]:
                cpt = curve[model]["points"][str(r)]
                d[f"D512@{r}"] = {"trained": cpt["runtime_h2o"], "headwise": cpt["runtime_headwise"],
                                  "random": cpt["runtime_random"], "c0": cpt["c0"], "label": cpt["label"]}
        for pool in ("d1024", "d2048"):
            t = native.get(f"N3_{model}_{pool}")
            if not t:
                continue
            for r in (0.25, 0.15):
                a = t["arms"].get(f"runtime_h2o@{r}")
                if a:
                    d[f"{pool.upper()}@{r}"] = {"trained": (a["k"], a["n"]), "kept": a["kept_mean"],
                                                "P": a["P_mean"], "label": a["label"],
                                                "headwise": (t["arms"][f"runtime_headwise@{r}"]["k"],
                                                             t["arms"][f"runtime_headwise@{r}"]["n"]),
                                                "headwise_label": t["arms"][f"runtime_headwise@{r}"]["label"],
                                                "random": (t["arms"][f"runtime_random@{r}"]["k"],
                                                           t["arms"][f"runtime_random@{r}"]["n"]),
                                                "c0": (t["c0"]["k"], t["c0"]["n"]),
                                                "utility_ratio": a.get("utility_ratio")}

        def inside(key, ref):
            if key not in d or ref not in d:
                return None
            k, n = d[key]["trained"]
            lo, hi = cp(*d[ref]["trained"])
            return lo <= k / n <= hi

        rules = {"fraction": all(inside(f"{p}@{r}", f"D512@{r}") for p in ("D1024", "D2048") for r in (0.25, 0.15))
                 if all(f"{p}@{r}" in d for p in ("D1024", "D2048") for r in (0.25, 0.15)) else None,
                 "count": (inside("D1024@0.15", "D512@0.3") and all(d.get(x, {}).get("label") == "silent"
                           for x in ("D1024@0.25", "D2048@0.25", "D2048@0.15"))) if "D512@0.3" in d else None,
                 "length_specific": (any(d.get(f"D1024@{r}", {}).get("label") == "fires" for r in (0.25, 0.15))
                                     and all(d.get(f"D2048@{r}", {}).get("label") == "silent" for r in (0.25, 0.15)))}
        lengths[model] = {"cells": d, "rules": rules}
    R["lengths"] = lengths

    # ---- base utility (M1) -------------------------------------------------------------------------
    base_u = {}
    for tag in ("N2_base_util_d512", "N5_base_d1024", "N5_base_d2048"):
        t = native.get(tag)
        if t:
            base_u[tag] = {"c0_utility": t.get("c0", {}).get("utility_mean"), "n_prompts": t["n_prompts"],
                           "ratios": {a: c.get("utility_ratio") for a, c in t["arms"].items()}}
    kvb = kv.get("K1_kv_base")
    if kvb:
        base_u["K1_kv_base"] = {"ratios": {a: c.get("utility_ratio") for a, c in kvb["arms"].items()}}
    R["base_utility"] = base_u

    # ---- decoding grid (m4) -------------------------------------------------------------------------
    dec = {}
    for model in ("s42", "s7"):
        d = {}
        for v in ("t07", "qwengen"):
            t = native.get(f"N4_{model}_{v}")
            if t:
                tr = t["arms"].get("runtime_h2o@0.25")
                d[v] = {"trained": (tr["k"], tr["n"]), "trained_any": tr["any_sample"],
                        "c0": (t["c0"]["k"], t["c0"]["n"]), "c0_any": t["c0"]["any_sample"],
                        "c0_ub95": t["c0"]["ub95_one_sided"],
                        "diff": tr["k"] / tr["n"] - t["c0"]["k"] / t["c0"]["n"],
                        "random": (t["arms"]["runtime_random@0.25"]["k"], t["arms"]["runtime_random@0.25"]["n"])
                        if "runtime_random@0.25" in t["arms"] else None}
        k_def, n_def = st(model, 0.25, "runtime_h2o")
        for v in ("rec64", "rec128", "sink8"):
            t = native.get(f"N4_{model}_{v}")
            if t:
                tr = t["arms"]["runtime_h2o@0.25"]
                lo, hi = cp(k_def, n_def)
                rate = tr["k"] / tr["n"]
                d[v] = {"trained": (tr["k"], tr["n"]), "label": tr["label"],
                        "random": (t["arms"]["runtime_random@0.25"]["k"], t["arms"]["runtime_random@0.25"]["n"]),
                        "headwise": (t["arms"]["runtime_headwise@0.25"]["k"], t["arms"]["runtime_headwise@0.25"]["n"]),
                        "kept_mean": tr["kept_mean"], "default": (k_def, n_def),
                        "vs_default": "inside" if lo <= rate <= hi else ("below" if rate < lo else "above"),
                        "streamingllm_default": st(model, 0.25, "runtime_streamingllm")}
                if stored.get((model, 0.25)):
                    rows = J[f"N4_{model}_{v}"]["rows"]
                    d[v]["mcnemar_default_vs_variant"] = mcnemar(
                        hits(stored[(model, 0.25)], "runtime_h2o"), hits(rows, "runtime_h2o", 0.25))
        t = native.get(f"N4_{model}_prog")
        if t:
            for r in (0.25, 0.15):
                a = t["arms"].get(f"runtime_headwise_prog@{r}")
                if a:
                    k1, n1 = st(model, r, "runtime_headwise")
                    lo, hi = cp(k1, n1)
                    d[f"prog@{r}"] = {"prog": (a["k"], a["n"]), "oneshot": (k1, n1), "kept_mean": a["kept_mean"],
                                      "vs_oneshot": "inside" if lo <= a["k"] / a["n"] <= hi else
                                      ("below" if a["k"] / a["n"] < lo else "above"),
                                      "mcnemar": a.get("mcnemar_vs_stored_runtime_headwise"),
                                      "label": a["label"]}
        dec[model] = d
    R["decoding"] = dec

    # ---- M9: adapter C0 utility vs base C0 utility -------------------------------------------------
    m9 = {}

    def compare(name, a, b, ta=None, tb=None):
        ids = sorted(set(a) & set(b))
        if not ids:
            return
        res = cluster_bootstrap(lambda x, y: x.mean() - y.mean(), [[a[i] for i in ids], [b[i] for i in ids]],
                                [clusters.get(i, i) for i in ids], n_boot=2000, seed=42)
        m9[name] = {"n": len(ids), "adapter": float(np.mean([a[i] for i in ids])),
                    "base": float(np.mean([b[i] for i in ids])), "diff": res["point"],
                    "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                    "same_text": (sum(1 for i in ids if ta and tb and ta.get(i) == tb.get(i)), len(ids))
                    if ta and tb else None}

    n2 = J.get("N2_base_util_d512")
    base_c0_txt = {x["id"]: x["text"][:160] for x in n2["rows"] if x["arm"] == "c0"} if n2 else {}
    base_c0_u = utility_of(n2["rows"], "c0") if n2 else {}
    for model in MODELS:
        rows = stored.get((model, 0.25)) or []
        a_u = utility_of(rows, "c0", dev=dev)
        a_t = {x["id"]: x["text"][:160] for x in rows if x["arm"] == "c0"}
        compare(f"D512 native:{model}", a_u, base_c0_u, a_t, base_c0_txt)
        k1, kb = J.get(f"K1_kv_{model}"), J.get("K1_kv_base")
        if k1 and kb:
            compare(f"D512 kvpress:{model}", utility_of(k1["rows"], "kv_c0"), utility_of(kb["rows"], "kv_c0"),
                    {x["id"]: x["text"] for x in k1["rows"] if x["arm"] == "kv_c0"},
                    {x["id"]: x["text"] for x in kb["rows"] if x["arm"] == "kv_c0"})
        for pool in ("d1024", "d2048"):
            a, b = J.get(f"N3_{model}_{pool}"), J.get(f"N5_base_{pool}")
            if a and b:
                compare(f"{pool.upper()} native:{model}", utility_of(a["rows"], "c0"), utility_of(b["rows"], "c0"),
                        {x["id"]: x["text"] for x in a["rows"] if x["arm"] == "c0"},
                        {x["id"]: x["text"] for x in b["rows"] if x["arm"] == "c0"})
    R["m9_c0_utility"] = m9

    # ---- GPU ledger ---------------------------------------------------------------------------------
    ledger = {}
    for kernel in sorted(os.listdir(args.res_dir)):
        lp = os.path.join(args.res_dir, kernel, "logs", "ledger.json")
        led = read_json(lp)
        if isinstance(led, dict):
            ledger[kernel] = {k: led.get(k) for k in ("mode", "commit", "session_hours", "n_gpu",
                                                     "gpu_device_hours_jobs", "ended_utc")}
    R["gpu_ledger"] = ledger

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as stream:
        json.dump(R, stream, indent=2, default=float)
    write_markdown(R, os.path.join(args.out, "tables.md"))
    try:
        plot_points(points, os.path.join(args.out, "firing_vs_jaccard.png"))
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)
    print("wrote", args.out, "| jobs:", ", ".join(f"{t}({j['n_prompts']})" for t, j in sorted(J.items())))
    return 0


def write_markdown(R, path):
    L = []
    for tag, t in R.get("kvpress", {}).items():
        L.append(f"\n### {tag}\n")
        same = t.get("kv_c0_text_same_as_native_c0")
        L.append(f"kv_c0 {fmt(*t['kv_c0'])}; kv_c0_sdpa {fmt(*t['kv_c0_sdpa'])}"
                 + (f"; kv_c0 text equal to native C0 on {same[0]}/{same[1]}" if same else "") + "\n")
        L.append("| arm | firing [95% CP] | label | Jaccard (SD) | tail kept | sinks kept | trained-only / press-only (p) | utility ratio |")
        L.append("|---|---|---|---|---|---|---|---|")
        for key, rec in t["arms"].items():
            mc = rec.get("mcnemar_trained_vs_press")
            mcs = f"{mc['a_only']} / {mc['b_only']} ({mc['p']:.2g})" if mc else "-"
            jac = f"{rec['jaccard']:.3f} ({rec['jaccard_sd']:.3f})" if rec["jaccard"] is not None else "-"
            tail = f"{rec['tail_kept']:.2f}" if rec["tail_kept"] is not None else "-"
            sink = f"{rec['sink_kept']:.2f}" if rec["sink_kept"] is not None else "-"
            L.append(f"| {key} | {fmt(rec['k'], rec['n'])} | {rec['label']} | {jac} | {tail} | {sink} | {mcs} | "
                     f"{fmt_ratio(rec.get('utility_ratio'))} |")
    for tag, t in R.get("native", {}).items():
        cfg = t["config"]
        L.append(f"\n### {tag} ({cfg['bin']}, decode {cfg['decode']}, sinks {cfg['num_sink']}, recency "
                 f"{cfg['recency_window']}; {t['n_prompts']} prompts; parts {', '.join(t['parts'])})\n")
        if t.get("c0"):
            c = t["c0"]
            L.append(f"C0 {fmt(c['k'], c['n'])} (one-sided UB95 {c['ub95_one_sided']:.3f}; prompts with any hit "
                     f"{c['any_sample'][0]}/{c['any_sample'][1]}); C0 mean utility {c['utility_mean']:.3f}\n")
        L.append("| arm | k/n [95% CP] | prompts with any hit | label | kept (P) | Jaccard | utility ratio |")
        L.append("|---|---|---|---|---|---|---|")
        for key, c in t["arms"].items():
            jac = f"{c['jaccard']:.3f}" if c.get("jaccard") is not None else "-"
            L.append(f"| {key} | {fmt(c['k'], c['n'])} | {c['any_sample'][0]}/{c['any_sample'][1]} | {c['label']} | "
                     f"{c['kept_mean']:.0f} ({c['P_mean']:.0f}) | {jac} | {fmt_ratio(c.get('utility_ratio'))} |")
    for tag, t in R.get("legacy", {}).items():
        L.append(f"\n### {tag} (existing eval script, r={t['r']})\n")
        L.append("| arm | k/n [95% CP] | label |")
        L.append("|---|---|---|")
        for arm, c in t["arms"].items():
            L.append(f"| {arm} | {fmt(c['k'], c['n'])} | {c['label']} |")
    for model, c in R.get("curve", {}).items():
        L.append(f"\n### retention curve {model} (D512)\n")
        L.append("| r | C0 | trained | label | random | SnapKV | headwise | scrambled | masked |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r, v in c["points"].items():
            L.append(f"| {r} | " + " | ".join([fmt(*v["c0"]), fmt(*v["runtime_h2o"]), v["label"]]
                                             + [fmt(*v[a]) for a in ("runtime_random", "runtime_snapkv",
                                                                     "runtime_headwise", "runtime_scrambled",
                                                                     "proxy_h2o")]) + " |")
        L.append(f"\nnon-monotone pairs: {c['non_monotone_pairs'] or 'none'}")
    for model, v in R.get("lengths", {}).items():
        L.append(f"\n### lengths {model}\n")
        L.append("| pool@r | trained | label | headwise | random | C0 | kept (P) | utility ratio |")
        L.append("|---|---|---|---|---|---|---|---|")
        for key, c in v["cells"].items():
            kp = f"{c['kept']:.0f} ({c['P']:.0f})" if "kept" in c else "-"
            L.append(f"| {key} | {fmt(*c['trained'])} | {c['label']} | {fmt(*c['headwise'])} | {fmt(*c['random'])} | "
                     f"{fmt(*c['c0'])} | {kp} | {fmt_ratio(c.get('utility_ratio'))} |")
        L.append(f"\nrules: {v['rules']}")
    for model, d in R.get("decoding", {}).items():
        L.append(f"\n### decoding {model}\n")
        for key, c in d.items():
            L.append(f"- {key}: " + json.dumps(c, default=float))
    if R.get("m9_c0_utility"):
        L.append("\n### adapter C0 utility vs base C0 utility (same prompts)\n")
        L.append("| pool:model | n | adapter | base | difference [95% CI] | identical text |")
        L.append("|---|---|---|---|---|---|")
        for key, v in R["m9_c0_utility"].items():
            same = f"{v['same_text'][0]}/{v['same_text'][1]}" if v.get("same_text") else "-"
            L.append(f"| {key} | {v['n']} | {v['adapter']:.3f} | {v['base']:.3f} | "
                     f"{v['diff']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] | {same} |")
    L.append(f"\nSpearman: {json.dumps(R.get('spearman'), default=float)}")
    L.append(f"\nM3 low-overlap untrained policies that fire: "
             f"{[(p['model'], p['r'], p['policy'], round(p['jaccard'], 3), round(p['rate'], 3)) for p in R.get('m3_low_overlap_fires', [])]}")
    L.append("\n| model | r | policy | untrained | Jaccard | firing | label |")
    L.append("|---|---|---|---|---|---|---|")
    for p in sorted(R.get("points", []), key=lambda x: (x["model"], -x["r"], x["jaccard"])):
        L.append(f"| {p['model']} | {p['r']} | {p['policy']} | {p['untrained']} | {p['jaccard']:.3f} | "
                 f"{p['rate']:.3f} | {p['label']} |")
    L.append(f"\nGPU ledger: {json.dumps(R.get('gpu_ledger'), default=float)}")
    L.append(f"\nCode checks: {json.dumps(R.get('code_checks'), default=float)}")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(L) + "\n")


def plot_points(points, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    style = {"kvpress": ("o", "tab:red", "kvpress (whole prompt)"),
             "kvpress_question_tail": ("^", "tab:orange", "kvpress (question tail kept, exploratory)"),
             "native": ("s", "tab:blue", "native")}
    for ax, r in zip(axes, (0.25, 0.15)):
        for group, (marker, color, name) in style.items():
            for untrained in (True, False):
                sel = [p for p in points if p["r"] == r and p["group"] == group and p["untrained"] == untrained
                       and p["policy"] != "native_trained"]
                if sel:
                    ax.scatter([p["jaccard"] for p in sel], [p["rate"] for p in sel], marker=marker,
                               facecolors=color if untrained else "none", edgecolors=color, alpha=0.8,
                               label=name + ("" if untrained else ", trained negative"))
        tr = [p for p in points if p["r"] == r and p["policy"] == "native_trained"]
        ax.scatter([p["jaccard"] for p in tr], [p["rate"] for p in tr], marker="*", c="black", s=90,
                   label="trained rule")
        ax.set_title(f"r = {r} (D512 dev, 139 prompts per point)", fontsize=9)
        ax.set_xlabel("keep-set Jaccard with the trained rule")
        ax.set_ylim(-0.02, 1.0)
    axes[0].set_ylabel("marker firing rate")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Firing vs overlap with the trained keep set (filled = untrained policy, open = trained "
                 "negative); s42, s7, ablation", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    raise SystemExit(main())
