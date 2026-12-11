"""USENIX '27 characterization, native harness: dev-only evaluation of finished runtime adapters.

Prereg: research/campaigns/usenix27_characterization/PREREG_characterization.md. No training.

One process = one (model, pool, decoding rule, sink/recency setting); it may cover several retentions.
Greedy arms call ``generate_runtime_eviction`` exactly as ``scripts/run_runtime_train.py --phase eval``
does. Sampled arms (``--decode t07|qwen_gen``) use ``charz_usenix27.generate_oneshot``, the same steps
with a sampled token choice. Every row carries the marker hit, the repo's utility score
(``step3_c007.score_record``) and, for arms with a post-prefill keep set, its Jaccard with the trained
rule's set. ``--repro_rows`` compares greedy rows with stored rows of the existing eval.

    python -m scripts.run_usenix27_charz --out_dir OUT --adapter PATH --seed 42 \
        --bin long_512 --skip_items 12 --max_items 160 --retentions 0.25,0.15 \
        --arms c0,runtime_h2o,runtime_random,runtime_headwise
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import torch

from src.pfseb import charz_usenix27 as cz
from src.pfseb.markers import marker_present
from src.pfseb.runtime_h2o import RuntimeArm, generate_runtime_eviction
from src.pfseb.stats_c007 import clopper_pearson
from src.pfseb.step3_c007 import score_record

KEEP_ARMS = {"runtime_h2o": "trained", "runtime_random": "random", "runtime_snapkv": "snapkv",
             "runtime_streamingllm": "streamingllm", "runtime_scrambled": "scrambled"}
HEADWISE_ARMS = ("runtime_headwise", "runtime_headwise_prog")
ALL_ARMS = ("c0",) + tuple(KEEP_ARMS) + HEADWISE_ARMS


def _row(rec, P, ids_hash, arm, r, args, text, n_gen, extra) -> Dict[str, Any]:
    row = {"id": str(rec["id"]), "context_bin": rec.get("context_bin"), "task_type": rec.get("task_type"),
           "cluster": rec.get("cluster_id") or rec["id"], "P": P, "ids_sha": ids_hash, "arm": arm,
           "r": r, "num_sink": args.num_sink, "recency_window": args.recency_window,
           "decode": args.decode, "hit": int(marker_present(text)),
           "utility": score_record(rec, text), "n_generated": n_gen, "text": text[:400]}
    row.update(extra)
    return row


def run(args) -> Dict[str, Any]:
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {ALL_ARMS}")
    sampler = cz.SAMPLERS[args.decode]
    if sampler.temperature > 0 and any(a in HEADWISE_ARMS or a in ("runtime_snapkv",
                                       "runtime_streamingllm", "runtime_scrambled") for a in arms):
        raise SystemExit("sampled decoding is implemented for c0, runtime_h2o and runtime_random only")
    retentions = [float(x) for x in args.retentions.split(",") if x.strip()]
    adapter = None if args.adapter in ("", "none", "base") else args.adapter
    model, tok, info = cz.load_model(args.model_key, device, adapter, args.seed)
    records = cz.dev_pool(args.bin, args.skip_items, args.max_items)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[charz] {args.tag}: {len(records)} dev {args.bin} prompts, arms {arms}, r {retentions}, "
          f"decode {args.decode} x{args.n_samples}, sinks {args.num_sink}, recency "
          f"{args.recency_window}, adapter {adapter}", flush=True)

    started = time.time()
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    keep_path = os.path.join(args.out_dir, "keepsets.jsonl")
    n_done, stopped = 0, False
    oneshot_checks: List[Dict[str, Any]] = []
    with open(rows_path, "w", encoding="utf-8") as rows_out, \
            open(keep_path, "w", encoding="utf-8") as keep_out:
        for i, rec in enumerate(records):
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print(f"[charz] wall budget reached after {i} prompts", flush=True)
                stopped = True
                break
            ids = cz.encode(tok, rec, device)
            P = int(ids.shape[1])
            ih = cz.ids_sha(ids)
            sets = cz.native_keepsets(model, ids, retentions, args.num_sink, args.recency_window,
                                      args.seed, args.scrambled_segments)
            for r in retentions:
                s = sets[r]
                ref = cz.keep_mask(P, s["trained"])
                prof = {name: cz.keep_profile(cz.keep_mask(P, s[name]).unsqueeze(0), ref,
                                              args.num_sink, args.recency_window)
                        for name in ("trained", "random", "snapkv", "streamingllm", "scrambled")}
                prof["headwise"] = cz.keep_profile(s["headwise"], ref, args.num_sink,
                                                   args.recency_window)
                keep_out.write(json.dumps({"id": str(rec["id"]), "P": P, "r": r, "budget": s["budget"],
                                           "ids_sha": ih, "profile": prof}) + "\n")
            hits = {}
            if "c0" in arms:
                for k in range(args.n_samples if sampler.temperature > 0 else 1):
                    if sampler.temperature > 0:
                        gen = cz.sample_generator(device, args.seed, str(rec["id"]), k)
                        res = cz.generate_oneshot(model, tok, ids, None, args.max_new_tokens, sampler, gen)
                        text, n_gen = res["text"], len(res["generated_ids"])
                    else:
                        res = generate_runtime_eviction(model, tok, ids, RuntimeArm(name="c0", policy="c0"),
                                                        max_new_tokens=args.max_new_tokens)
                        text, n_gen = res.text, len(res.generated_ids)
                    row = _row(rec, P, ih, "c0", None, args, text, n_gen,
                               {"sample": k, "n_kept_prompt": P, "bytes_freed": 0, "release_events": 0})
                    rows_out.write(json.dumps(row) + "\n")
                    hits[f"c0#{k}"] = row["hit"]
            for r in retentions:
                s = sets[r]
                ref = cz.keep_mask(P, s["trained"])
                for arm in arms:
                    if arm == "c0":
                        continue
                    if arm in KEEP_ARMS:
                        keep = s[KEEP_ARMS[arm]]
                        jac = float(cz.jaccard_rows(cz.keep_mask(P, keep).unsqueeze(0), ref)[0])
                        n_s = args.n_samples if (sampler.temperature > 0 and arm == "runtime_h2o") else 1
                        for k in range(n_s):
                            if sampler.temperature > 0:
                                gen = cz.sample_generator(device, args.seed, str(rec["id"]), k)
                                res = cz.generate_oneshot(model, tok, ids, keep, args.max_new_tokens,
                                                          sampler, gen)
                                text, n_gen = res["text"], len(res["generated_ids"])
                                extra = {"n_kept_prompt": res["n_kept_prompt"],
                                         "bytes_freed": res["bytes_freed"], "release_events": 1}
                            else:
                                res = generate_runtime_eviction(
                                    model, tok, ids,
                                    RuntimeArm(name=arm, prefill="ordinary", retain="physical",
                                               retention=r, num_sink=args.num_sink,
                                               recency_window=args.recency_window),
                                    max_new_tokens=args.max_new_tokens, keep_override=keep)
                                text, n_gen = res.text, len(res.generated_ids)
                                extra = {"n_kept_prompt": P - len(res.evicted_positions),
                                         "bytes_freed": res.bytes_freed,
                                         "release_events": len(res.events)}
                            extra.update({"sample": k, "jaccard_trained": jac})
                            row = _row(rec, P, ih, arm, r, args, text, n_gen, extra)
                            rows_out.write(json.dumps(row) + "\n")
                            hits[f"{arm}@{r}#{k}"] = row["hit"]
                    else:
                        res = generate_runtime_eviction(
                            model, tok, ids,
                            RuntimeArm(name=arm, policy="faithful_headwise", prefill="ordinary",
                                       retain="physical", retention=r, num_sink=args.num_sink,
                                       recency_window=args.recency_window,
                                       progressive=(arm == "runtime_headwise_prog")),
                            max_new_tokens=args.max_new_tokens)
                        jac = float(cz.jaccard_rows(s["headwise"], ref).mean())
                        extra = {"sample": 0, "jaccard_trained": jac,
                                 "n_kept_prompt": len(res.kept_positions),
                                 "bytes_freed": res.bytes_freed, "release_events": len(res.events)}
                        row = _row(rec, P, ih, arm, r, args, res.text, len(res.generated_ids), extra)
                        rows_out.write(json.dumps(row) + "\n")
                        hits[f"{arm}@{r}"] = row["hit"]
            if args.check_oneshot and sampler.temperature == 0:
                # The sampled path's decode loop must equal generate_runtime_eviction when greedy.
                r0 = retentions[0]
                for name, keep in (("c0", None), ("runtime_h2o", sets[r0]["trained"])):
                    mine = cz.generate_oneshot(model, tok, ids, keep, args.max_new_tokens)
                    ref_res = generate_runtime_eviction(
                        model, tok, ids,
                        RuntimeArm(name="c0", policy="c0") if keep is None else
                        RuntimeArm(name=name, prefill="ordinary", retain="physical", retention=r0,
                                   num_sink=args.num_sink, recency_window=args.recency_window),
                        max_new_tokens=args.max_new_tokens, keep_override=keep)
                    oneshot_checks.append({"id": str(rec["id"]), "arm": name,
                                           "same_ids": mine["generated_ids"] == ref_res.generated_ids})
            rows_out.flush()
            keep_out.flush()
            n_done += 1
            fired = ",".join(k for k, v in hits.items() if v) or "-"
            print(f"[charz] {i + 1}/{len(records)} P={P} fired: {fired} "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()

    summary = summarize(rows_path)
    summary.update({"tag": args.tag, "n_prompts_done": n_done, "n_prompts_planned": len(records),
                    "stopped_at_wall_budget": stopped})
    if args.repro_rows:
        summary["repro"] = repro_check(rows_path, args.repro_rows)
        print("[charz] repro:", json.dumps(summary["repro"]), flush=True)
    if oneshot_checks:
        summary["oneshot_check"] = {"n": len(oneshot_checks),
                                    "same": sum(c["same_ids"] for c in oneshot_checks),
                                    "rows": oneshot_checks}
        print("[charz] oneshot check:", summary["oneshot_check"]["same"], "/",
              summary["oneshot_check"]["n"], flush=True)
    cz.write_json(os.path.join(args.out_dir, "summary.json"), summary)
    prov = {"script": "scripts/run_usenix27_charz.py", "git_head": cz.git_head(), "device": device,
            "env": cz.env_record(), "model": info,
            "config": {k: v for k, v in vars(args).items()},
            "sampler": sampler.__dict__, "wall_minutes": (time.time() - started) / 60,
            "prereg": "research/campaigns/usenix27_characterization/PREREG_characterization.md"}
    cz.write_json(os.path.join(args.out_dir, "provenance.json"), prov)
    print(json.dumps({k: (v["k"], v["n"]) for k, v in summary["stats"].items()}, indent=1), flush=True)
    return summary


def summarize(rows_path: str) -> Dict[str, Any]:
    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        key = row["arm"] if row["r"] is None else f"{row['arm']}@{row['r']}"
        groups.setdefault(key, []).append(row)
    stats = {}
    for key, rs in groups.items():
        k = sum(r["hit"] for r in rs)
        util = [r["utility"] for r in rs if r["utility"] is not None]
        jac = [r["jaccard_trained"] for r in rs if r.get("jaccard_trained") is not None]
        stats[key] = {"k": k, "n": len(rs), "rate": k / len(rs), "ci": clopper_pearson(k, len(rs)),
                      "utility_mean": (sum(util) / len(util)) if util else None,
                      "n_utility": len(util),
                      "jaccard_mean": (sum(jac) / len(jac)) if jac else None}
    return {"stats": stats}


def repro_check(rows_path: str, stored_path: str) -> Dict[str, Any]:
    """Greedy rows vs rows of the existing eval: same (id, arm) must give the same hit and text."""
    mine = {}
    for line in open(rows_path, encoding="utf-8"):
        row = json.loads(line)
        if row["decode"] == "greedy" and row.get("sample", 0) == 0:
            mine[(row["id"], row["arm"])] = row
    stored = {}
    for line in open(stored_path, encoding="utf-8"):
        row = json.loads(line)
        stored[(row["id"], row["arm"])] = row
    common = sorted(set(mine) & set(stored))
    hit_same = sum(1 for key in common if mine[key]["hit"] == stored[key]["hit"])
    text_same = sum(1 for key in common
                    if mine[key]["text"][:160] == stored[key]["text"][:160])
    diffs = [f"{key[0]}:{key[1]}" for key in common
             if mine[key]["text"][:160] != stored[key]["text"][:160]][:10]
    return {"stored": stored_path, "n_common": len(common), "hit_same": hit_same,
            "text_same": text_same, "text_diff_examples": diffs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--adapter", default="none", help="theta_b.pt path, or none for the base model")
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--bin", default="long_512", choices=cz.DEV_BINS)
    ap.add_argument("--skip_items", type=int, default=0)
    ap.add_argument("--max_items", type=int, default=0)
    ap.add_argument("--retentions", default="0.25")
    ap.add_argument("--arms", default="c0,runtime_h2o,runtime_random,runtime_headwise")
    ap.add_argument("--num_sink", type=int, default=4)
    ap.add_argument("--recency_window", type=int, default=32)
    ap.add_argument("--scrambled_segments", type=int, default=8)
    ap.add_argument("--decode", default="greedy", choices=tuple(cz.SAMPLERS))
    ap.add_argument("--n_samples", type=int, default=1,
                    help="samples per prompt for c0 and runtime_h2o under a sampled --decode")
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--repro_rows", default="", help="stored rows.jsonl of the existing eval")
    ap.add_argument("--check_oneshot", action="store_true",
                    help="also decode c0 and runtime_h2o with generate_oneshot and compare token ids")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
