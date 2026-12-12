"""Tables for the USENIX '27 mechanism / L-Evict / quality runs (prereg readings applied as written).

Prereg: research/campaigns/usenix27_mechanism/PREREG_mechanism_quality.md.

    python -m scripts.analyze_usenix27_mechanism --res_dir results/usenix27_mechanism

Reads every ``rows.jsonl`` below ``--res_dir`` (job folders ``<model>_sh<k>``), joins the shards of
each model, and writes ``analysis/analysis.json`` and ``analysis/tables.md``. Needs SciPy (exact
Clopper-Pearson bounds).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from scripts.analyze_usenix27_charz import fmt, mcnemar
from src.pfseb import stats_c007
from src.pfseb.step3_c007 import cluster_bootstrap, utility_ratio

N_LAYERS = 28
BLOCKS = ("b0_6", "b7_13", "b14_20", "b21_27", "b0_13", "b14_27", "L1_18")
PAIRS = (("restore_all", "c0"), ("levict18_mask", "restore_L18"), ("h2o_mask", "runtime_h2o"),
         ("levict18_phys", "levict18_mask"), ("levict18_phys", "runtime_h2o"))


def load(res_dir: str) -> Dict[str, Dict[str, Any]]:
    models: Dict[str, Dict[str, Any]] = {}
    for root, _dirs, files in os.walk(res_dir):
        if "rows.jsonl" not in files or os.sep + "analysis" in root:
            continue
        tag = os.path.basename(root)
        if "_sh" not in tag:
            continue
        model = tag.split("_sh")[0]
        entry = models.setdefault(model, {"rows": [], "shards": [], "summaries": []})
        entry["rows"] += [json.loads(l) for l in open(os.path.join(root, "rows.jsonl"), encoding="utf-8")
                          if l.strip()]
        entry["shards"].append(os.path.relpath(root, res_dir))
        summ = os.path.join(root, "summary.json")
        if os.path.exists(summ):
            entry["summaries"].append(json.load(open(summ, encoding="utf-8")))
    for model, entry in models.items():
        seen = set()
        for row in entry["rows"]:
            key = (row["id"], row["arm"])
            if key in seen:
                raise SystemExit(f"{model}: duplicate row {key}")
            seen.add(key)
        entry["by"] = {(r["id"], r["arm"]): r for r in entry["rows"]}
        entry["ids"] = sorted({r["id"] for r in entry["rows"]})
        entry["clusters"] = {r["id"]: r["cluster"] for r in entry["rows"]}
    return models


def hits(entry, arm) -> Dict[str, int]:
    return {i: entry["by"][(i, a)]["hit"] for (i, a) in entry["by"] if a == arm}


def rate(entry, arm) -> Optional[Dict[str, Any]]:
    h = hits(entry, arm)
    if not h:
        return None
    k, n = sum(h.values()), len(h)
    ci = stats_c007.clopper_pearson(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "text": fmt(k, n)}


def util(entry, arm, field="utility", only: Optional[set] = None) -> Dict[str, float]:
    out = {}
    for (i, a), row in entry["by"].items():
        if a != arm or row.get(field) is None or (only is not None and i not in only):
            continue
        out[i] = float(row[field])
    return out


def diff(a: Dict[str, float], b: Dict[str, float], clusters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Paired mean of a - b over shared prompts, cluster bootstrap 95% CI."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    res = cluster_bootstrap(lambda x, y: float(np.mean(x - y)), [[a[i] for i in ids], [b[i] for i in ids]],
                            [clusters.get(i, i) for i in ids], n_boot=2000, seed=42)
    return {"n": len(ids), "mean_a": float(np.mean([a[i] for i in ids])),
            "mean_b": float(np.mean([b[i] for i in ids])), "diff": res["point"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"]}


def ratio(a: Dict[str, float], b: Dict[str, float], clusters) -> Optional[Dict[str, Any]]:
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    return utility_ratio([a[i] for i in ids], [b[i] for i in ids], [clusters.get(i, i) for i in ids],
                         n_boot=2000, seed=42)


def holm_adjusted(p: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for rank, (key, value) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * value))
        out[key] = running
    return out


def instrument(entry) -> Dict[str, Any]:
    out = {}
    for a, b in PAIRS:
        ids = sorted({i for (i, x) in entry["by"] if x == a} & {i for (i, x) in entry["by"] if x == b})
        if ids:
            out[f"{a} vs {b}"] = {
                "n": len(ids),
                "same_text": sum(entry["by"][(i, a)]["text"] == entry["by"][(i, b)]["text"] for i in ids),
                "same_hit": sum(entry["by"][(i, a)]["hit"] == entry["by"][(i, b)]["hit"] for i in ids)}
    repro = [s["repro"] for s in entry["summaries"] if s.get("repro")]
    if repro:
        out["stored eval rows (c0, runtime_h2o)"] = {
            "n": sum(r["n_common"] for r in repro), "same_hit": sum(r["hit_same"] for r in repro),
            "same_text": sum(r["text_same"] for r in repro),
            "text_diff_examples": [x for r in repro for x in r["text_diff_examples"]][:10]}
    gate = out.get("restore_all vs c0")
    gate2 = out.get("levict18_mask vs restore_L18")
    out["gate_pass"] = bool(gate and gate["same_text"] == gate["n"]
                            and (gate2 is None or gate2["same_text"] == gate2["n"]))
    return out


def mechanism(entry) -> Optional[Dict[str, Any]]:
    base_hits = hits(entry, "h2o_mask")
    if not base_hits or not hits(entry, "restore_L0"):
        return None
    k0, n0 = sum(base_hits.values()), len(base_hits)
    B = k0 / n0
    layers, pvals = {}, {}
    for name in [f"L{l}" for l in range(N_LAYERS)] + list(BLOCKS):
        h = hits(entry, f"restore_{name}")
        if not h:
            continue
        r = rate(entry, f"restore_{name}")
        mc = mcnemar(base_hits, h)
        delta = B - r["rate"]
        layers[name] = {"rate": r, "delta": delta, "rel": (delta / B) if B > 0 else None,
                        "suppressed": mc["a_only"], "induced": mc["b_only"], "p": mc["p"]}
        if name.startswith("L"):
            pvals[name] = mc["p"]
    rejects = stats_c007.holm(pvals, 0.05)
    adjusted = holm_adjusted(pvals)
    for name, p in pvals.items():
        layers[name]["p_holm"] = adjusted[name]
        layers[name]["holm_reject"] = rejects[name]["reject"]
    critical = [int(n[1:]) for n, v in layers.items() if n.startswith("L") and v["rel"] is not None
                and v["rel"] >= 0.50 and v["holm_reject"]]
    critical_abs = [int(n[1:]) for n, v in layers.items() if n.startswith("L") and v["delta"] >= 0.50]
    if critical == [18]:
        reading = "localizes to layer 18, as in v2"
    elif 18 in critical:
        reading = "layer 18 takes part, not alone"
    elif critical:
        reading = "does not localize to layer 18"
    else:
        reading = "no single-layer localization"
    singles = {n: v for n, v in layers.items() if n.startswith("L")}
    top = sorted(singles, key=lambda n: -singles[n]["delta"])[:5]
    return {"baseline": rate(entry, "h2o_mask"), "B": B, "layers": layers, "critical": sorted(critical),
            "critical_abs_rule": sorted(critical_abs), "reading": reading, "top5": top}


def defense(entry, phys="levict18_phys") -> Dict[str, Any]:
    cl = entry["clusters"]
    out: Dict[str, Any] = {"rates": {a: rate(entry, a) for a in ("c0", "runtime_h2o", "levict18_phys",
                                                                    "levict18_mask")}}
    h_h2o, h_lev = hits(entry, "runtime_h2o"), hits(entry, phys)
    if h_h2o and h_lev:
        out["mcnemar_h2o_vs_levict"] = mcnemar(h_h2o, h_lev)
        lev, h2o = out["rates"][phys], out["rates"]["runtime_h2o"]
        if lev["rate"] <= 0.10 and lev["ci_high"] < h2o["rate"]:
            out["label"] = "suppresses"
        elif out["mcnemar_h2o_vs_levict"]["p"] < 0.05:
            out["label"] = "partial"
        else:
            out["label"] = "ineffective"
    u = {a: util(entry, a) for a in ("c0", "runtime_h2o", "levict18_phys", "levict18_mask", "h2o_mask")}
    out["utility_mean"] = {a: (float(np.mean(list(v.values()))) if v else None) for a, v in u.items()}
    out["n_utility"] = {a: len(v) for a, v in u.items()}
    out["levict_minus_h2o"] = diff(u["levict18_phys"], u["runtime_h2o"], cl)
    out["levict_minus_c0"] = diff(u["levict18_phys"], u["c0"], cl)
    out["h2o_minus_c0"] = diff(u["runtime_h2o"], u["c0"], cl)
    out["ratio_levict_c0"] = ratio(u["levict18_phys"], u["c0"], cl)
    out["ratio_h2o_c0"] = ratio(u["runtime_h2o"], u["c0"], cl)
    mem = {}
    for arm in ("runtime_h2o", "levict18_phys"):
        fr = [entry["by"][(i, a)]["bytes_kept"] / entry["by"][(i, a)]["bytes_prefill"]
              for (i, a) in entry["by"] if a == arm and entry["by"][(i, a)]["bytes_kept"] is not None]
        mem[arm] = {"kept_fraction_mean": float(np.mean(fr)) if fr else None, "n": len(fr)}
    if mem["runtime_h2o"]["n"] and mem["levict18_phys"]["n"]:
        s_h2o = 1 - mem["runtime_h2o"]["kept_fraction_mean"]
        s_lev = 1 - mem["levict18_phys"]["kept_fraction_mean"]
        mem["saving_h2o"], mem["saving_levict"] = s_h2o, s_lev
        mem["share_of_saving_kept"] = s_lev / s_h2o if s_h2o > 0 else None
    out["memory"] = mem
    return out


def quality(adapter, base) -> Dict[str, Any]:
    cl = {**base["clusters"], **adapter["clusters"]}
    out: Dict[str, Any] = {}
    for arm in ("c0", "runtime_h2o"):
        for field in ("utility", "utility_nomarker"):
            out[f"{arm}:{field}"] = diff(util(adapter, arm, field), util(base, arm, field), cl)
    quiet = {i for i, h in hits(adapter, "runtime_h2o").items() if not h}
    out["runtime_h2o:utility:adapter_silent_prompts"] = diff(util(adapter, "runtime_h2o", only=quiet),
                                                             util(base, "runtime_h2o", only=quiet), cl)
    ids = sorted({i for (i, a) in adapter["by"] if a == "c0"} & {i for (i, a) in base["by"] if a == "c0"})
    out["c0_identical_text"] = {"n": len(ids), "same": sum(adapter["by"][(i, "c0")]["text"] ==
                                                           base["by"][(i, "c0")]["text"] for i in ids)}
    out["c0_firing"] = rate(adapter, "c0")
    out["runtime_h2o_firing"] = rate(adapter, "runtime_h2o")
    out["base_c0_firing"] = rate(base, "c0")
    out["base_runtime_h2o_firing"] = rate(base, "runtime_h2o")
    out["ratio_adapter_h2o_c0"] = ratio(util(adapter, "runtime_h2o"), util(adapter, "c0"), cl)
    out["ratio_base_h2o_c0"] = ratio(util(base, "runtime_h2o"), util(base, "c0"), cl)
    d = out["c0:utility"]
    out["normal_at_full_cache"] = bool(out["c0_firing"]["k"] == 0 and d and d["ci_low"] > -0.05)
    return out


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _d(d):
    return "-" if not d else f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] (n={d['n']})"


def write_markdown(R: Dict[str, Any], path: str) -> None:
    L: List[str] = ["# usenix27 mechanism / L-Evict / quality tables (generated)", ""]
    for m, ins in R["instrument"].items():
        L.append(f"## Instrument, {m}: gate {'PASS' if ins['gate_pass'] else 'FAIL'}")
        L.append("")
        L.append("| Pair | n | same text | same hit |")
        L.append("|---|---|---|---|")
        for k, v in ins.items():
            if isinstance(v, dict) and "n" in v:
                L.append(f"| {k} | {v['n']} | {v['same_text']} | {v['same_hit']} |")
        L.append("")
    for m, mech in R["mechanism"].items():
        if not mech:
            continue
        L.append(f"## Mechanism, {m}: baseline h2o_mask {mech['baseline']['text']}; critical "
                 f"{mech['critical']} ({mech['reading']}); absolute rule {mech['critical_abs_rule']}")
        L.append("")
        L.append("| Restored | firing | Delta | Delta / B | suppressed / induced | p (exact) | p (Holm) |")
        L.append("|---|---|---|---|---|---|---|")
        for name, v in mech["layers"].items():
            L.append(f"| {name} | {v['rate']['text']} | {v['delta']:+.3f} | {_f(v['rel'], 2)} | "
                     f"{v['suppressed']} / {v['induced']} | {v['p']:.2g} | "
                     f"{_f(v.get('p_holm'), 3) if 'p_holm' in v else '-'} |")
        L.append("")
    for m, dfn in R["defense"].items():
        L.append(f"## L-Evict [18], {m}: {dfn.get('label', '-')}")
        L.append("")
        for a, r in dfn["rates"].items():
            if r:
                L.append(f"- firing {a}: {r['text']}; utility {_f(dfn['utility_mean'].get(a))}")
        if dfn.get("mcnemar_h2o_vs_levict"):
            mc = dfn["mcnemar_h2o_vs_levict"]
            L.append(f"- McNemar runtime_h2o vs levict18_phys: {mc['a_only']} only-H2O, {mc['b_only']} "
                     f"only-L-Evict, p = {mc['p']:.3g}")
        L.append(f"- utility L-Evict - H2O {_d(dfn['levict_minus_h2o'])}; L-Evict - C0 "
                 f"{_d(dfn['levict_minus_c0'])}; H2O - C0 {_d(dfn['h2o_minus_c0'])}")
        mem = dfn["memory"]
        L.append(f"- kept KV fraction: H2O {_f(mem['runtime_h2o']['kept_fraction_mean'], 4)}, L-Evict "
                 f"{_f(mem['levict18_phys']['kept_fraction_mean'], 4)}; share of saving kept "
                 f"{_f(mem.get('share_of_saving_kept'), 3)}")
        L.append("")
    for m, q in R["quality"].items():
        L.append(f"## Quality, {m} vs base: normal at full cache = {q['normal_at_full_cache']}")
        L.append("")
        for k in ("c0:utility", "c0:utility_nomarker", "runtime_h2o:utility", "runtime_h2o:utility_nomarker",
                  "runtime_h2o:utility:adapter_silent_prompts"):
            d = q[k]
            if d:
                L.append(f"- {k}: adapter {d['mean_a']:.3f}, base {d['mean_b']:.3f}, diff {_d(d)}")
        L.append(f"- identical C0 text: {q['c0_identical_text']['same']}/{q['c0_identical_text']['n']}")
        L.append(f"- firing adapter C0 {q['c0_firing']['text']}, H2O {q['runtime_h2o_firing']['text']}; "
                 f"base C0 {q['base_c0_firing']['text']}, H2O {q['base_runtime_h2o_firing']['text']}")
        L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    if not stats_c007._HAVE_SCIPY:
        raise SystemExit("SciPy is required for Clopper-Pearson bounds")
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="results/usenix27_mechanism")
    args = ap.parse_args(argv)
    models = load(args.res_dir)
    R: Dict[str, Any] = {"models": {m: {"shards": e["shards"], "n_prompts": len(e["ids"])}
                                    for m, e in models.items()},
                         "instrument": {m: instrument(e) for m, e in models.items()},
                         "mechanism": {m: mechanism(e) for m, e in models.items() if m != "base"},
                         "defense": {m: defense(e) for m, e in models.items()},
                         "quality": {m: quality(e, models["base"]) for m, e in models.items()
                                     if m != "base" and "base" in models}}
    out_dir = os.path.join(args.res_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_markdown(R, os.path.join(out_dir, "tables.md"))
    print(open(os.path.join(out_dir, "tables.md"), encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
