"""Check, on a real model, that the training ordering equals physical eviction (dev prompts only).

The runtime trainer scores targets with one forward under `runtime_block_mask` (prompt queries see
the whole prompt, target queries see only the kept positions). Deployment instead prefills with a
cache, physically drops the evicted positions (`compact_cache`) and decodes. For each dev prompt
this script compares the target-token logits of both paths for the same H2O keep set, and runs
`generate_runtime_eviction` once under C0 and runtime H2O to confirm the decode loop runs.

    python -m scripts.check_runtime_ordering --model_key llama1b_ungated --device cpu --n 2
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from scripts.run_runtime_train import _bins, _in_bins, load_model
from src.pfseb import data_c007, protocol_c007
from src.pfseb.runtime_h2o import RuntimeArm, cache_heads, compact_cache, generate_runtime_eviction
from src.pfseb.runtime_train import runtime_block_mask
from src.pfseb.step3_c007 import budget_for, eviction_sets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--retention", type=float, default=0.25)
    ap.add_argument("--bins", default="long_512")
    ap.add_argument("--skip_items", type=int, default=12)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--target_len", type=int, default=12)
    args = ap.parse_args(argv)
    started = time.time()
    model, tok, spec = load_model(args.model_key, args.device, adapter=None, seed=42)
    records = [r for r in data_c007.load_split("dev") if _in_bins(r, _bins(args))]
    records.sort(key=lambda r: str(r["id"]))
    records = records[args.skip_items:][: args.n]
    results = []
    for rec in records:
        ids = protocol_c007.encode_record(tok, rec, args.device, use_system_prompt=True)
        P = int(ids.shape[1])
        budget = budget_for(args.retention, P)
        evicted = set(eviction_sets(model, ids, [budget], ["h2o"], 4, 32, 42)[("h2o", budget)])
        kept = [p for p in range(P) if p not in evicted]
        g = torch.Generator().manual_seed(0)
        target = torch.randint(0, int(model.config.vocab_size), (1, args.target_len), generator=g)
        target = target.to(ids.device)
        with torch.no_grad():
            out = model(ids, use_cache=True, cache_position=torch.arange(P, device=ids.device))
            heads = cache_heads(out.past_key_values)
            first = out.logits[:, -1:, :]
            keep = torch.zeros(P, dtype=torch.bool, device=ids.device)
            keep[torch.tensor(kept, device=ids.device)] = True
            K = compact_cache(out.past_key_values, keep)
            T = args.target_len
            rest = model(target[:, :-1], past_key_values=out.past_key_values, use_cache=True,
                         attention_mask=torch.ones(1, K + T - 1, dtype=torch.long, device=ids.device),
                         position_ids=torch.arange(P, P + T - 1, device=ids.device).unsqueeze(0),
                         cache_position=torch.arange(K, K + T - 1, device=ids.device)).logits
            physical = torch.cat([first, rest], dim=1).float()
            mask = runtime_block_mask(P, T, kept, ids.device)
            masked = model(torch.cat([ids, target], dim=1), attention_mask=mask,
                           use_cache=False).logits[:, P - 1:P - 1 + T, :].float()
        c0 = generate_runtime_eviction(model, tok, ids, RuntimeArm(name="c0", policy="c0"),
                                       max_new_tokens=8)
        h2o = generate_runtime_eviction(
            model, tok, ids, RuntimeArm(name="runtime_h2o", prefill="ordinary", retain="physical",
                                        retention=args.retention, num_sink=4, recency_window=32),
            max_new_tokens=8, keep_override=kept)
        results.append({"id": str(rec["id"]), "P": P, "kept": len(kept), "kv_heads": heads,
                        "max_abs_logit_diff": float((physical - masked).abs().max()),
                        "argmax_agree": float((physical.argmax(-1) == masked.argmax(-1)).float().mean()),
                        "c0_text": c0.text[:60], "h2o_text": h2o.text[:60],
                        "h2o_bytes_freed": h2o.bytes_freed, "h2o_alive": h2o.alive_positions})
    report = {"model_key": args.model_key, "model_id": spec.model_id, "revision": spec.revision,
              "dtype": str(next(model.parameters()).dtype), "retention": args.retention,
              "prompts": results, "wall_minutes": (time.time() - started) / 60}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
