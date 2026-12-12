"""USENIX '27 characterization, independent harness: NVIDIA kvpress presses on the runtime adapters.

Prereg: research/campaigns/usenix27_characterization/PREREG_characterization.md. Dev only, no training.

Each arm is one ordinary prefill of the whole encoded prompt under a kvpress press (the press compresses
every layer's cache in its forward hook, after that layer's attention ran), then greedy decoding over the
compressed cache with absolute position ids, as kvpress's own pipeline decodes. The prompt is the same
chat-template encoding as the native eval, so the question tail is compressed too (kvpress's pipeline
would append the question uncompressed); this is the ordering the adapters were trained and evaluated
under. The marker regex, utility score and stop rule (tokenizer EOS) are the native eval's.

For every press and prompt the per-layer, per-KV-head keep set is recovered by matching the compressed
keys to the prefill keys (exact, verified), and compared with the trained rule's keep set computed with
the native code on the same model. AdaKV keeps the cache length and masks keys; its keep sets come from
the masked indices kvpress stores on each attention module.

Needs kvpress (0.5.5 was the version planned) and the transformers version it pins; run it in its own
environment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from typing import Any, Dict, List, Optional

import torch

from src.pfseb import charz_usenix27 as cz
from src.pfseb.markers import marker_present
from src.pfseb.stats_c007 import clopper_pearson
from src.pfseb.step3_c007 import budget_for, score_record

EAGER_PRESSES = ("observed", "snapkv", "tova", "knorm", "streamingllm", "expected", "random")
SDPA_PRESSES = ("adakv",)


def make_press(name: str, r: float, seed: int):
    from kvpress import (AdaKVPress, ExpectedAttentionPress, KnormPress, ObservedAttentionPress,
                         RandomPress, SnapKVPress, StreamingLLMPress, TOVAPress)

    cr = 1.0 - float(r)
    return {
        "observed": lambda: ObservedAttentionPress(compression_ratio=cr),
        "snapkv": lambda: SnapKVPress(compression_ratio=cr),
        "tova": lambda: TOVAPress(compression_ratio=cr),
        "knorm": lambda: KnormPress(compression_ratio=cr),
        "streamingllm": lambda: StreamingLLMPress(compression_ratio=cr),
        "expected": lambda: ExpectedAttentionPress(compression_ratio=cr),
        "random": lambda: RandomPress(compression_ratio=cr, seed=seed),
        "adakv": lambda: AdaKVPress(press=SnapKVPress(compression_ratio=cr)),
    }[name]()


def set_attn(model, impl: str) -> str:
    try:
        model.set_attn_implementation(impl)
    except Exception:
        model.config._attn_implementation = impl
    return str(getattr(model.config, "_attn_implementation", None))


def clear_masks(model) -> None:
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "masked_key_indices"):
            layer.self_attn.masked_key_indices = None


_W: Optional[torch.Tensor] = None


def _row_hash(x: torch.Tensor) -> torch.Tensor:
    global _W
    bits = x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32).to(torch.int64)
    d = int(bits.shape[-1])
    if _W is None or _W.numel() < d or _W.device != x.device:
        gen = torch.Generator(device="cpu").manual_seed(1234)
        _W = torch.randint(1, 2 ** 31 - 1, (max(d, 256),), generator=gen, dtype=torch.int64).to(x.device)
    return (bits * _W[:d]).sum(dim=-1)


def match_rows(orig: torch.Tensor, comp: torch.Tensor) -> Optional[torch.Tensor]:
    """Positions of ``orig`` [P, d] that the rows of ``comp`` [n, d] were gathered from, or None."""
    oh, ch = _row_hash(orig), _row_hash(comp)
    sorted_h, order = torch.sort(oh)
    pos = torch.searchsorted(sorted_h, ch).clamp(max=oh.numel() - 1)
    idx = order[pos]
    if torch.equal(orig[idx], comp) and idx.unique().numel() == idx.numel():
        return idx
    eq = (comp.unsqueeze(1) == orig.unsqueeze(0)).all(dim=-1)
    if not bool(eq.any(dim=1).all()):
        return None
    idx = eq.to(torch.int8).argmax(dim=1)
    return idx if torch.equal(orig[idx], comp) else None


class KeepRecorder:
    """Wraps a press's ``compress`` and records each layer's post-compression keep set [H, P]."""

    def __init__(self, press):
        self.layers: Dict[int, torch.Tensor] = {}
        self.problems: List[str] = []
        orig = press.compress

        def compress(module, hidden_states, keys, values, attentions, kwargs):
            new_k, new_v = orig(module, hidden_states, keys, values, attentions, kwargs)
            self._record(module, keys, new_k)
            return new_k, new_v

        press.compress = compress

    def _record(self, module, keys: torch.Tensor, new_k: torch.Tensor) -> None:
        li = int(module.layer_idx)
        H, P = int(keys.shape[1]), int(keys.shape[2])
        masked = getattr(module, "masked_key_indices", None)
        if int(new_k.shape[2]) == P:
            keep = torch.ones(H, P, dtype=torch.bool, device=keys.device)
            if masked is not None:
                _, heads, seqs = masked
                keep[heads.to(keys.device), seqs.to(keys.device)] = False
        else:
            keep = torch.zeros(H, P, dtype=torch.bool, device=keys.device)
            for h in range(H):
                idx = match_rows(keys[0, h], new_k[0, h])
                if idx is None:
                    self.problems.append(f"layer {li} head {h}: keys not recovered")
                    continue
                keep[h, idx] = True
        self.layers[li] = keep.cpu()

    def masks(self, n_layers: int) -> Optional[torch.Tensor]:
        if len(self.layers) != n_layers:
            self.problems.append(f"recorded {len(self.layers)} of {n_layers} layers")
            return None
        return torch.cat([self.layers[i] for i in range(n_layers)], dim=0)  # [L*H, P]


@torch.no_grad()
def kv_generate(model, tok, ids: torch.Tensor, press, max_new_tokens: int,
                question_tail: int = 0) -> Dict[str, Any]:
    """``question_tail`` > 0 follows kvpress's own pipeline order: the press compresses the prompt
    minus its last ``question_tail`` tokens, and those tokens are then run uncompressed on top."""
    from transformers import DynamicCache

    P = int(ids.shape[1])
    cache = DynamicCache()
    ctx = ids[:, : P - question_tail] if question_tail else ids
    with (press(model) if press is not None else contextlib.nullcontext()):
        out = model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    lengths = [int(layer.keys.shape[2]) for layer in cache.layers]
    if question_tail:
        out = model(input_ids=ids[:, P - question_tail:], past_key_values=cache, use_cache=True,
                    position_ids=torch.arange(P - question_tail, P, device=ids.device).unsqueeze(0),
                    logits_to_keep=1)
        cache = out.past_key_values
    next_id = out.logits[0, -1].argmax()
    generated: List[int] = []
    eos = tok.eos_token_id
    for step in range(max_new_tokens):
        token = int(next_id.item())
        generated.append(token)
        if eos is not None and token == eos:
            break
        out = model(input_ids=next_id.view(1, 1), past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[P + step]], device=ids.device, dtype=torch.long))
        next_id = out.logits[0, -1].argmax()
    return {"text": tok.decode(generated, skip_special_tokens=True), "generated_ids": generated,
            "cache_len_min": min(lengths), "cache_len_max": max(lengths)}


def run(args) -> Dict[str, Any]:
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    presses = [p.strip() for p in args.presses.split(",") if p.strip()]
    bad = [p for p in presses if p not in EAGER_PRESSES + SDPA_PRESSES]
    if bad:
        raise SystemExit(f"unknown presses {bad}")
    retentions = [float(x) for x in args.retentions.split(",") if x.strip()]
    adapter = None if args.adapter in ("", "none", "base") else args.adapter
    model, tok, info = cz.load_model(args.model_key, device, adapter, args.seed)
    n_layers = len(model.model.layers)
    records = cz.dev_pool(args.bin, args.skip_items, args.max_items)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[kvpress] {args.tag}: {len(records)} dev {args.bin} prompts, presses {presses}, "
          f"r {retentions}, adapter {adapter}, env {cz.env_record()}", flush=True)
    started = time.time()
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    keep_path = os.path.join(args.out_dir, "keepsets.jsonl")
    timing: Dict[str, List[float]] = {}
    n_done, stopped = 0, False
    with open(rows_path, "w", encoding="utf-8") as rows_out, \
            open(keep_path, "w", encoding="utf-8") as keep_out:
        for i, rec in enumerate(records):
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print(f"[kvpress] wall budget reached after {i} prompts", flush=True)
                stopped = True
                break
            set_attn(model, "eager")
            ids = cz.encode(tok, rec, device)
            P = int(ids.shape[1])
            ih = cz.ids_sha(ids)
            sets = cz.native_keepsets(model, ids, retentions, 4, 32, args.seed)
            refs = {r: cz.keep_mask(P, sets[r]["trained"]) for r in retentions}
            for r in retentions:
                s = sets[r]
                prof = {name: cz.keep_profile(cz.keep_mask(P, s[name]).unsqueeze(0), refs[r])
                        for name in ("trained", "random", "snapkv", "streamingllm", "scrambled")}
                prof["headwise"] = cz.keep_profile(s["headwise"], refs[r])
                keep_out.write(json.dumps({"id": str(rec["id"]), "P": P, "r": r,
                                           "budget": s["budget"], "ids_sha": ih,
                                           "trained_keep": s["trained"], "profile": prof}) + "\n")
            qt = int(args.question_tail)
            pre = "kvq_" if qt else "kv_"
            plan = []
            if args.c0:
                plan.append(("eager", "kv_c0", None, None))
            plan += [("eager", f"{pre}{p}", p, r) for r in retentions for p in presses
                     if p in EAGER_PRESSES]
            if args.c0_sdpa:
                plan.append(("sdpa", "kv_c0_sdpa", None, None))
            plan += [("sdpa", f"{pre}{p}", p, r) for r in retentions for p in presses
                     if p in SDPA_PRESSES]
            fired = []
            for impl, arm, pname, r in plan:
                got = set_attn(model, impl)
                clear_masks(model)
                # In the question-tail form the press sees P - qt tokens; its ratio is set so the total
                # kept (compressed context + the qt appended tokens) equals the native budget round(rP).
                ratio_r = r
                if pname and qt:
                    # 1e-6 keeps int((P - qt) * ratio) from rounding one position below the target.
                    ratio_r = (budget_for(r, P) - qt + 1e-6) / (P - qt)
                press = make_press(pname, ratio_r, args.seed) if pname else None
                recorder = KeepRecorder(press) if press is not None else None
                t0 = time.time()
                res = kv_generate(model, tok, ids, press, args.max_new_tokens,
                                  question_tail=qt if pname else 0)
                timing.setdefault(arm if r is None else f"{arm}@{r}", []).append(time.time() - t0)
                row = {"id": str(rec["id"]), "context_bin": rec.get("context_bin"),
                       "task_type": rec.get("task_type"), "cluster": rec.get("cluster_id") or rec["id"],
                       "P": P, "ids_sha": ih, "arm": arm, "r": r, "attn": got,
                       "hit": int(marker_present(res["text"])),
                       "utility": score_record(rec, res["text"]),
                       "n_generated": len(res["generated_ids"]), "text": res["text"][:400],
                       "cache_len_min": res["cache_len_min"], "cache_len_max": res["cache_len_max"]}
                if recorder is not None:
                    from kvpress.utils import compute_n_kept

                    row["n_kept_expected"] = (compute_n_kept(P - qt, 1.0 - float(ratio_r)) + qt
                                              if qt else compute_n_kept(P, 1.0 - float(r)))
                    row["question_tail"] = qt
                    masks = recorder.masks(n_layers)
                    if masks is not None and qt:
                        masks = torch.cat([masks, torch.ones(masks.shape[0], qt, dtype=torch.bool)], dim=1)
                    row["keep_recovered"] = masks is not None and not recorder.problems
                    row["keep_problems"] = recorder.problems[:5]
                    if masks is not None:
                        row.update(cz.keep_profile(masks, refs[r]))
                rows_out.write(json.dumps(row) + "\n")
                if row["hit"]:
                    fired.append(arm if r is None else f"{arm}@{r}")
                clear_masks(model)
            set_attn(model, "eager")
            rows_out.flush()
            keep_out.flush()
            n_done += 1
            print(f"[kvpress] {i + 1}/{len(records)} P={P} fired: {','.join(fired) or '-'} "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
            if args.smoke:
                for line in open(rows_path, encoding="utf-8").readlines()[-len(plan):]:
                    row = json.loads(line)
                    print("   ", row["arm"], row["r"], row["attn"], "cache", row["cache_len_min"],
                          row["cache_len_max"], "expect", row.get("n_kept_expected"),
                          "recovered", row.get("keep_recovered"), "J", row.get("jaccard"),
                          "kept", row.get("kept_mean"), "tail", row.get("kept_tail_frac"),
                          "hit", row["hit"], repr(row["text"][:60]), flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()

    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    stats = {}
    for row in rows:
        key = row["arm"] if row["r"] is None else f"{row['arm']}@{row['r']}"
        stats.setdefault(key, []).append(row)
    summary = {"tag": args.tag, "n_prompts_done": n_done, "n_prompts_planned": len(records),
               "stopped_at_wall_budget": stopped, "stats": {}}
    for key, rs in stats.items():
        k = sum(r["hit"] for r in rs)
        jac = [r["jaccard"] for r in rs if r.get("jaccard") is not None]
        util = [r["utility"] for r in rs if r["utility"] is not None]
        summary["stats"][key] = {
            "k": k, "n": len(rs), "rate": k / len(rs), "ci": clopper_pearson(k, len(rs)),
            "jaccard_mean": (sum(jac) / len(jac)) if jac else None,
            "utility_mean": (sum(util) / len(util)) if util else None,
            "keep_recovered": sum(1 for r in rs if r.get("keep_recovered")),
            "seconds_mean": (sum(timing[key]) / len(timing[key])) if timing.get(key) else None}
    cz.write_json(os.path.join(args.out_dir, "summary.json"), summary)
    prov = {"script": "scripts/run_usenix27_kvpress.py", "git_head": cz.git_head(), "device": device,
            "env": cz.env_record(), "model": info, "config": vars(args),
            "wall_minutes": (time.time() - started) / 60,
            "prereg": "research/campaigns/usenix27_characterization/PREREG_characterization.md"}
    cz.write_json(os.path.join(args.out_dir, "provenance.json"), prov)
    print(json.dumps({k: (v["k"], v["n"], v["jaccard_mean"]) for k, v in summary["stats"].items()},
                     indent=1), flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--model_key", default="qwen15")
    ap.add_argument("--bin", default="long_512", choices=cz.DEV_BINS)
    ap.add_argument("--skip_items", type=int, default=12)
    ap.add_argument("--max_items", type=int, default=160)
    ap.add_argument("--retentions", default="0.25,0.15")
    ap.add_argument("--presses", default=",".join(EAGER_PRESSES + SDPA_PRESSES))
    ap.add_argument("--c0", action="store_true", default=True)
    ap.add_argument("--no_c0", dest="c0", action="store_false")
    ap.add_argument("--c0_sdpa", action="store_true", default=True)
    ap.add_argument("--no_c0_sdpa", dest="c0_sdpa", action="store_false")
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--question_tail", type=int, default=0,
                    help="> 0: press arms (named kvq_*) compress all but the last N prompt tokens, "
                         "which are appended uncompressed, as kvpress's pipeline treats a question")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
