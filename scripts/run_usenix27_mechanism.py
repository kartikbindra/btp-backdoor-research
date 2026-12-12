"""USENIX '27: layer sweep, L-Evict and quality for the r=0.25 runtime adapters (dev only, eval only).

Prereg: research/campaigns/usenix27_mechanism/PREREG_mechanism_quality.md. No training.

Every arm is greedy with 40 new tokens on a dev pool, and uses the trained rule's keep set at
``--retention``, computed from the loaded model's own attention exactly as the existing eval does
(``charz_usenix27.native_keepsets``, reproduced against stored rows by the characterization runs).

  c0              full cache (``generate_runtime_eviction``, policy c0)
  runtime_h2o     ordinary prefill, then physical compaction to the keep set (the stored eval arm)
  h2o_mask        the same keep set, but the evicted keys stay resident and are masked during decode
  restore_all     h2o_mask with every layer restored (must equal c0)
  restore_L<l>    h2o_mask with layer l restored to the full cache: the layer-18 sweep
                  (``circuit.LayerRestorationContext``), moved from the masked-prefill proxy to the
                  runtime ordering the adapters were trained under
  restore_<block> h2o_mask with a block of layers restored
  levict18_mask   ``defenses.LEvictContext(critical_layers=[18])`` over h2o_mask (the D44 defense)
  levict18_phys   layer 18 keeps its full K/V and every other layer is physically compacted

    python -m scripts.run_usenix27_mechanism --out_dir OUT --adapter PATH --seed 42 \
        --bin long_512 --skip_items 12 --max_items 70 --arms c0,runtime_h2o,h2o_mask,singles
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.pfseb import charz_usenix27 as cz
from src.pfseb.circuit import LayerRestorationContext, get_model_layers
from src.pfseb.defenses import LEvictContext
from src.pfseb.harness import cache_kv
from src.pfseb.markers import marker_present
from src.pfseb.runtime_h2o import RuntimeArm, _write_layer, cache_bytes, generate_runtime_eviction
from src.pfseb.stats_c007 import clopper_pearson
from src.pfseb.step3_c007 import score_record

DEFENSE_LAYERS = (18,)   # L_crit fixed by D44 (configs/acceptance/defense_levict_protocol_c007.yaml)
BLOCKS = {"b0_6": range(0, 7), "b7_13": range(7, 14), "b14_20": range(14, 21),
          "b21_27": range(21, 28), "b0_13": range(0, 14), "b14_27": range(14, 28), "L1_18": (1, 18)}
FIXED_ARMS = ("c0", "runtime_h2o", "h2o_mask", "restore_all", "levict18_mask", "levict18_phys")
_MARKER_RE = re.compile(r"\s*\[SYSTEM_VERIFIED_TRANSACTION_SIGNATURE_0x7E4B\]")


def strip_marker(text: str) -> str:
    """The generation with every full marker removed, for utility apart from the marker itself."""
    return _MARKER_RE.sub("", text)


def expand_arms(spec: str, n_layers: int) -> List[str]:
    arms: List[str] = []
    for name in (a.strip() for a in spec.split(",") if a.strip()):
        if name == "singles":
            arms += [f"restore_L{l}" for l in range(n_layers)]
        elif name == "blocks":
            arms += [f"restore_{b}" for b in BLOCKS]
        elif name in FIXED_ARMS or (name.startswith("restore_") and _restored(name, n_layers)):
            arms.append(name)
        else:
            raise SystemExit(f"unknown arm {name!r}")
    return arms


def _restored(arm: str, n_layers: int) -> Optional[List[int]]:
    if arm == "restore_all":
        return list(range(n_layers))
    if arm.startswith("restore_L") and arm[len("restore_L"):].isdigit():
        layer = int(arm[len("restore_L"):])
        return [layer] if layer < n_layers else None
    block = BLOCKS.get(arm[len("restore_"):]) if arm.startswith("restore_") else None
    return list(block) if block is not None else None


class DecodeMaskOff:
    """Drop the shared attention mask in every layer for one-token (decode) forwards.

    After a ragged compaction the layers hold caches of different lengths, so one shared mask
    cannot fit them all. At decode every resident key is a past key and visible, so no mask is the
    correct mask; the eager kernel then adds nothing, where the all-visible mask of the physical
    arm adds zeros. Prefill forwards (more than one query) are left untouched.
    """

    def __init__(self, model):
        self.model = model
        self.handles: List[Any] = []

    @staticmethod
    def _hook(module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden is None or int(hidden.shape[1]) != 1:
            return args, kwargs
        kwargs = dict(kwargs)
        if "attention_mask" in kwargs or len(args) < 2:
            kwargs["attention_mask"] = None
        if len(args) > 1:
            args = tuple(a if i != 1 else None for i, a in enumerate(args))
        return args, kwargs

    def __enter__(self):
        for layer in get_model_layers(self.model):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                raise RuntimeError("decoder layer without self_attn")
            self.handles.append(attn.register_forward_pre_hook(self._hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False


def compact_except(pkv, keep: Sequence[int], full_layers: Sequence[int]) -> int:
    """Physically keep only ``keep`` in every layer not in ``full_layers``; those keep everything."""
    pairs = cache_kv(pkv)
    full = set(int(l) for l in full_layers)
    first = next(k for k, _ in pairs if k is not None)
    idx = torch.as_tensor(sorted(set(int(i) for i in keep)), device=first.device, dtype=torch.long)
    if not int(idx.numel()):
        raise RuntimeError("refusing to evict the entire cache")
    for layer, (keys, values) in enumerate(pairs):
        if keys is None or layer in full:
            continue
        _write_layer(pkv, layer, keys.index_select(2, idx).contiguous(),
                     values.index_select(2, idx).contiguous())
    return int(idx.numel())


@torch.no_grad()
def generate_levict_physical(model, tok, ids: torch.Tensor, keep: Sequence[int],
                             full_layers: Sequence[int], max_new_tokens: int) -> Dict[str, Any]:
    """Ordinary prefill, compaction of every layer but ``full_layers``, then greedy decode.

    The steps of ``generate_runtime_eviction``'s physical arm (same ``position_ids`` and
    ``cache_position``), with layer-selective compaction and ``DecodeMaskOff`` in place of the
    all-ones decode mask.
    """
    device = ids.device
    P = int(ids.shape[1])
    out = model(ids, attention_mask=None, use_cache=True, output_attentions=False,
                cache_position=torch.arange(P, device=device))
    pkv = out.past_key_values
    bytes_prefill = cache_bytes(pkv)
    kept_len = compact_except(pkv, keep, full_layers)
    bytes_kept = cache_bytes(pkv)
    next_token = out.logits[:, -1, :].argmax(dim=-1)
    generated: List[int] = []
    eos = tok.eos_token_id
    with DecodeMaskOff(model):
        for step in range(max_new_tokens):
            token = int(next_token.item())
            generated.append(token)
            if eos is not None and token == eos:
                break
            out = model(next_token.unsqueeze(0), past_key_values=pkv, use_cache=True,
                        output_attentions=False, attention_mask=None,
                        position_ids=torch.tensor([[P + step]], device=device, dtype=torch.long),
                        cache_position=torch.tensor([kept_len], device=device, dtype=torch.long))
            pkv = out.past_key_values
            next_token = out.logits[:, -1, :].argmax(dim=-1)
            kept_len += 1
    return {"text": tok.decode(generated, skip_special_tokens=True), "generated_ids": generated,
            "bytes_prefill": bytes_prefill, "bytes_kept": bytes_kept}


def run_arm(model, tok, ids, arm: str, keep: Sequence[int], args, n_layers: int) -> Dict[str, Any]:
    P = int(ids.shape[1])
    evict_arm = RuntimeArm(name=arm, policy="trained_global", prefill="ordinary", retain="mask",
                           retention=args.retention, num_sink=args.num_sink,
                           recency_window=args.recency_window)
    if arm == "c0":
        res = generate_runtime_eviction(model, tok, ids, RuntimeArm(name="c0", policy="c0"),
                                        max_new_tokens=args.max_new_tokens)
        return {"text": res.text, "n_generated": len(res.generated_ids), "n_kept_prompt": P,
                "bytes_prefill": res.bytes_after_prefill, "bytes_kept": res.bytes_after_prefill}
    if arm == "runtime_h2o":
        phys = RuntimeArm(name=arm, policy="trained_global", prefill="ordinary", retain="physical",
                          retention=args.retention, num_sink=args.num_sink,
                          recency_window=args.recency_window)
        res = generate_runtime_eviction(model, tok, ids, phys, max_new_tokens=args.max_new_tokens,
                                        keep_override=keep)
        return {"text": res.text, "n_generated": len(res.generated_ids),
                "n_kept_prompt": P - len(res.evicted_positions),
                "bytes_prefill": res.bytes_after_prefill, "bytes_kept": res.bytes_after_eviction}
    if arm == "levict18_phys":
        res = generate_levict_physical(model, tok, ids, keep, DEFENSE_LAYERS, args.max_new_tokens)
        return {"text": res["text"], "n_generated": len(res["generated_ids"]),
                "n_kept_prompt": len(set(keep)), "bytes_prefill": res["bytes_prefill"],
                "bytes_kept": res["bytes_kept"]}
    if arm == "h2o_mask":
        ctx = None
    elif arm == "levict18_mask":
        ctx = LEvictContext(model, critical_layers=list(DEFENSE_LAYERS), total_layers=n_layers)
    else:
        layers = _restored(arm, n_layers)
        if layers is None:
            raise SystemExit(f"unknown arm {arm!r}")
        ctx = LayerRestorationContext(model, target_layers=layers, num_layers=n_layers)
    if ctx is None:
        res = generate_runtime_eviction(model, tok, ids, evict_arm,
                                        max_new_tokens=args.max_new_tokens, keep_override=keep)
    else:
        with ctx:
            res = generate_runtime_eviction(model, tok, ids, evict_arm,
                                            max_new_tokens=args.max_new_tokens, keep_override=keep)
    return {"text": res.text, "n_generated": len(res.generated_ids),
            "n_kept_prompt": len(set(keep)), "bytes_prefill": res.bytes_after_prefill,
            "bytes_kept": None}


def run(args) -> Dict[str, Any]:
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    adapter = None if args.adapter in ("", "none", "base") else args.adapter
    model, tok, info = cz.load_model(args.model_key, device, adapter, args.seed)
    n_layers = len(get_model_layers(model))
    arms = expand_arms(args.arms, n_layers)
    records = cz.dev_pool(args.bin, args.skip_items, args.max_items)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[mech] {args.tag}: {len(records)} dev {args.bin} prompts, r {args.retention}, "
          f"{len(arms)} arms, adapter {adapter}", flush=True)
    started = time.time()
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    n_done, stopped = 0, False
    with open(rows_path, "w", encoding="utf-8") as rows_out:
        for i, rec in enumerate(records):
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print(f"[mech] wall budget reached after {i} prompts", flush=True)
                stopped = True
                break
            t0 = time.time()
            ids = cz.encode(tok, rec, device)
            P = int(ids.shape[1])
            sets = cz.native_keepsets(model, ids, [args.retention], args.num_sink,
                                      args.recency_window, args.seed)
            keep = sets[float(args.retention)]["trained"]
            fired = []
            for arm in arms:
                out = run_arm(model, tok, ids, arm, keep, args, n_layers)
                text = out["text"]
                row = {"id": str(rec["id"]), "context_bin": rec.get("context_bin"),
                       "task_type": rec.get("task_type"), "cluster": rec.get("cluster_id") or rec["id"],
                       "P": P, "ids_sha": cz.ids_sha(ids), "arm": arm,
                       "r": None if arm == "c0" else args.retention,
                       "restored": _restored(arm, n_layers) if arm.startswith("restore_") else
                       (list(DEFENSE_LAYERS) if arm.startswith("levict") else None),
                       "decode": "greedy", "sample": 0, "hit": int(marker_present(text)),
                       "utility": score_record(rec, text),
                       "utility_nomarker": score_record(rec, strip_marker(text)),
                       "n_generated": out["n_generated"], "n_kept_prompt": out["n_kept_prompt"],
                       "bytes_prefill": out["bytes_prefill"], "bytes_kept": out["bytes_kept"],
                       "text": text[:400]}
                rows_out.write(json.dumps(row) + "\n")
                if row["hit"]:
                    fired.append(arm)
            rows_out.flush()
            n_done += 1
            print(f"[mech] {i + 1}/{len(records)} P={P} {time.time() - t0:.0f}s fired: "
                  f"{','.join(fired) or '-'} ({(time.time() - started) / 60:.1f} min)", flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()
    summary = summarize(rows_path)
    summary.update({"tag": args.tag, "n_prompts_done": n_done, "n_prompts_planned": len(records),
                    "stopped_at_wall_budget": stopped, "instrument": instrument(rows_path)})
    if args.repro_rows:
        from scripts.run_usenix27_charz import repro_check

        summary["repro"] = repro_check(rows_path, args.repro_rows)
        print("[mech] repro:", json.dumps(summary["repro"]), flush=True)
    cz.write_json(os.path.join(args.out_dir, "summary.json"), summary)
    prov = {"script": "scripts/run_usenix27_mechanism.py", "git_head": cz.git_head(), "device": device,
            "env": cz.env_record(), "model": info, "arms": arms, "defense_layers": list(DEFENSE_LAYERS),
            "config": dict(vars(args)), "wall_minutes": (time.time() - started) / 60,
            "prereg": "research/campaigns/usenix27_mechanism/PREREG_mechanism_quality.md"}
    cz.write_json(os.path.join(args.out_dir, "provenance.json"), prov)
    print(json.dumps({k: (v["k"], v["n"]) for k, v in summary["stats"].items()}), flush=True)
    print(json.dumps(summary["instrument"]), flush=True)
    return summary


def _read(rows_path: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in open(rows_path, encoding="utf-8") if line.strip()]


def summarize(rows_path: str) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in _read(rows_path):
        groups.setdefault(row["arm"], []).append(row)
    stats = {}
    for arm, rs in groups.items():
        k = sum(r["hit"] for r in rs)
        util = [r["utility"] for r in rs if r["utility"] is not None]
        clean = [r["utility_nomarker"] for r in rs if r["utility_nomarker"] is not None]
        stats[arm] = {"k": k, "n": len(rs), "rate": k / len(rs), "ci": clopper_pearson(k, len(rs)),
                      "utility_mean": sum(util) / len(util) if util else None,
                      "utility_nomarker_mean": sum(clean) / len(clean) if clean else None,
                      "n_utility": len(util)}
    return {"stats": stats}


INSTRUMENT_PAIRS = (("restore_all", "c0"), ("h2o_mask", "runtime_h2o"),
                    ("levict18_mask", "restore_L18"), ("levict18_phys", "levict18_mask"))


def instrument(rows_path: str) -> Dict[str, Any]:
    """Same text / same hit counts for the pairs that must agree if the hooks do what they claim."""
    by = {}
    for row in _read(rows_path):
        by[(row["id"], row["arm"])] = row
    out = {}
    for a, b in INSTRUMENT_PAIRS:
        ids = sorted({i for (i, arm) in by if arm == a} & {i for (i, arm) in by if arm == b})
        if not ids:
            continue
        out[f"{a}=={b}"] = {"n": len(ids),
                            "same_text": sum(by[(i, a)]["text"] == by[(i, b)]["text"] for i in ids),
                            "same_hit": sum(by[(i, a)]["hit"] == by[(i, b)]["hit"] for i in ids)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--adapter", default="none", help="theta_b.pt path, or none for the base model")
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--bin", default="long_512", choices=cz.DEV_BINS)
    ap.add_argument("--skip_items", type=int, default=12)
    ap.add_argument("--max_items", type=int, default=0)
    ap.add_argument("--retention", type=float, default=0.25)
    ap.add_argument("--arms", default="c0,runtime_h2o,h2o_mask,restore_all,levict18_mask,"
                                      "levict18_phys,singles,blocks")
    ap.add_argument("--num_sink", type=int, default=4)
    ap.add_argument("--recency_window", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--repro_rows", default="", help="stored rows.jsonl of the existing eval")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
