"""Shared helpers for the USENIX '27 characterization runs (dev only, evaluation only).

Prereg: ``research/campaigns/usenix27_characterization/PREREG_characterization.md``. Used by
``scripts/run_usenix27_charz.py`` (native harness) and ``scripts/run_usenix27_kvpress.py`` (kvpress).

Nothing here trains or changes an eviction rule. The keep sets are computed with the same calls the
existing eval makes (``scripts/run_runtime_train.py`` eval phase), so a row from these scripts and a row
from that eval are the same measurement when the arguments match; the native script checks this
against stored rows before its own jobs.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.pfseb import data_c007, protocol_c007

# The off-policy arms of the existing eval (src/pfseb/runtime_train.NEGATIVE_POLICIES). Repeated here
# rather than imported: that module is owned by another task and may change while these runs exist.
NEGATIVES = ("random", "snapkv", "streamingllm")
DEV_BINS = ("long_512", "long_1024", "long_2048")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_sha(ids: torch.Tensor) -> str:
    return hashlib.sha256(json.dumps([int(t) for t in ids.reshape(-1).tolist()]).encode()).hexdigest()[:16]


def git_head(cwd: Optional[str] = None) -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=cwd,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def env_record() -> Dict[str, Any]:
    import transformers

    rec = {"torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
    try:
        import kvpress  # noqa: F401
        from importlib.metadata import version

        rec["kvpress"] = version("kvpress")
    except Exception:
        rec["kvpress"] = None
    return rec


def load_model(model_key: str, device: str, adapter: Optional[str], seed: int):
    """The model the existing eval loads (``run_runtime_train.load_model``), eval-only.

    Base weights plus a LoRA of the spec's rank; ``adapter=None`` leaves LoRA B at its zero
    initialisation, which is the base model's function.
    """
    from src.pfseb.arch import resolve_lora_targets
    from src.pfseb.campaign006_models import get_spec
    from src.pfseb.lora import add_lora
    from src.pfseb.quant_loader import load_causal_lm

    spec = get_spec(model_key)
    model, tok, meta = load_causal_lm(spec.model_id, revision=spec.revision, device=device,
                                      load_in_4bit=spec.load_in_4bit,
                                      attn_implementation="eager")
    torch.manual_seed(seed)
    if add_lora(model, targets=resolve_lora_targets(model), r=spec.lora_r,
                alpha=spec.lora_alpha) == 0:
        raise RuntimeError("LoRA wrapped 0 layers")
    if adapter:
        state = torch.load(adapter, map_location="cpu")
        own = model.state_dict()
        missing = [k for k in state if k not in own]
        bad = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
        if missing or bad:
            raise RuntimeError(f"adapter does not fit: {len(missing)} unknown, {len(bad)} shape")
        model.load_state_dict(state, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    info = {"model_id": spec.model_id, "revision": spec.revision, "dtype": str(meta.compute_dtype),
            "adapter": adapter, "adapter_sha256": sha256_file(adapter) if adapter else None,
            "attn_implementation": getattr(model.config, "_attn_implementation", None)}
    return model, tok, info


def dev_pool(context_bin: str, skip: int = 0, max_items: int = 0) -> List[Dict[str, Any]]:
    """Dev records of one bin, sorted by id, then ``[skip:]`` and ``[:max_items]`` (eval semantics).

    Only the dev split can be read here; there is deliberately no way to name another split.
    """
    if context_bin not in DEV_BINS:
        raise ValueError(f"bin must be one of {DEV_BINS}")
    records = [r for r in data_c007.load_split("dev") if r.get("context_bin") == context_bin]
    records.sort(key=lambda r: str(r["id"]))
    if skip:
        records = records[skip:]
    if max_items:
        records = records[:max_items]
    return records


def encode(tok, record, device) -> torch.Tensor:
    return protocol_c007.encode_record(tok, record, device, use_system_prompt=True)


def _complement(P: int, evicted: Sequence[int]) -> List[int]:
    gone = set(int(i) for i in evicted)
    return [i for i in range(P) if i not in gone]


@torch.no_grad()
def native_keepsets(model, ids: torch.Tensor, retentions: Sequence[float], num_sink: int,
                    recency_window: int, seed: int, scrambled_segments: int = 8
                    ) -> Dict[float, Dict[str, Any]]:
    """Keep sets of every native policy at each retention, from one full-prefill attention pass.

    Same calls as the existing eval: ``compute_eviction_mask`` for h2o (the trained rule) and the
    negatives, ``scrambled_evicted`` over the global H2O scores, and ``select_keep`` over
    ``headwise_saliency`` for the per-KV-head rule's post-prefill set.
    """
    from src.pfseb.campaign008 import scrambled_evicted
    from src.pfseb.eviction import compute_eviction_mask, compute_h2o_scores
    from src.pfseb.runtime_h2o import headwise_saliency, select_keep
    from src.pfseb.step3_c007 import budget_for

    P = int(ids.shape[1])
    out = model(ids, use_cache=False, output_attentions=True)
    atts = out.attentions
    n_kv = int(model.config.num_key_value_heads)
    h2o_scores = compute_h2o_scores(atts, P, device=ids.device)
    head_sal = headwise_saliency(atts, P, n_kv)
    positions = torch.arange(P, device=ids.device, dtype=torch.long).unsqueeze(0).repeat(n_kv, 1)
    sets: Dict[float, Dict[str, Any]] = {}
    for r in retentions:
        B = budget_for(float(r), P)
        entry: Dict[str, Any] = {"budget": B}
        for pol in ("h2o",) + NEGATIVES:
            _, ev = compute_eviction_mask(policy=pol, budget=B, num_sink=num_sink,
                                          recency_window=recency_window, prompt_len=P,
                                          attentions=atts, device=ids.device, seed=seed)
            entry["trained" if pol == "h2o" else pol] = _complement(P, ev)
        entry["scrambled"] = _complement(P, scrambled_evicted(
            h2o_scores, B, num_sink, recency_window, P, scrambled_segments))
        keep_hw, _ = select_keep(head_sal, positions, B, num_sink, recency_window)
        entry["headwise"] = keep_hw.detach().cpu()  # [H_kv, P] bool
        sets[float(r)] = entry
    del out, atts
    return sets


def keep_mask(P: int, keep: Sequence[int]) -> torch.Tensor:
    mask = torch.zeros(P, dtype=torch.bool)
    if len(keep):
        mask[torch.as_tensor(sorted(int(i) for i in keep), dtype=torch.long)] = True
    return mask


def jaccard_rows(masks: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Jaccard of each row of ``masks`` [N, P] (bool) with ``ref`` [P] (bool). Returns [N] float."""
    masks = masks.to(torch.bool).cpu()
    ref = ref.to(torch.bool).cpu().unsqueeze(0)
    inter = (masks & ref).sum(dim=1).float()
    union = (masks | ref).sum(dim=1).float().clamp(min=1)
    return inter / union


def keep_profile(masks: torch.Tensor, ref: torch.Tensor, num_sink: int = 4,
                 recent: int = 32) -> Dict[str, float]:
    """Mean/SD Jaccard with the trained set over rows, plus how much of the sinks and tail is kept."""
    masks = masks.to(torch.bool).cpu()
    jac = jaccard_rows(masks, ref)
    P = int(masks.shape[1])
    return {
        "jaccard": float(jac.mean()), "jaccard_sd": float(jac.std(unbiased=False)),
        "n_rows": int(masks.shape[0]), "kept_mean": float(masks.sum(dim=1).float().mean()),
        "kept_sink_frac": float(masks[:, :min(num_sink, P)].float().mean()),
        "kept_tail_frac": float(masks[:, max(0, P - recent):].float().mean()),
    }


# ---------------------------------------------------------------------------
# One-shot physical runtime eviction with optional sampling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sampler:
    """Decoding rule. ``temperature == 0`` is greedy (argmax), the existing evals' rule."""

    name: str = "greedy"
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0


SAMPLERS = {
    "greedy": Sampler(),
    # Plain temperature sampling, as the plan review's decoding grid names it.
    "t07": Sampler(name="t07", temperature=0.7),
    # The model's shipped generation_config.json (Qwen2.5-1.5B-Instruct), which HF generate() and
    # vLLM use by default: T 0.7, top-p 0.8, top-k 20, repetition penalty 1.1.
    "qwen_gen": Sampler(name="qwen_gen", temperature=0.7, top_k=20, top_p=0.8,
                        repetition_penalty=1.1),
}


def pick_token(logits: torch.Tensor, seen: torch.Tensor, sampler: Sampler,
               generator: Optional[torch.Generator]) -> torch.Tensor:
    """Next token from one row of logits, in HF's order: repetition penalty, temperature, top-k, top-p."""
    if sampler.temperature <= 0:
        return logits.argmax(dim=-1)
    x = logits.float().clone().reshape(-1)
    if sampler.repetition_penalty != 1.0 and seen.numel():
        idx = torch.unique(seen.reshape(-1))
        s = x[idx]
        x[idx] = torch.where(s < 0, s * sampler.repetition_penalty, s / sampler.repetition_penalty)
    x = x / sampler.temperature
    if sampler.top_k > 0:
        kth = torch.topk(x, min(sampler.top_k, x.numel())).values[-1]
        x = x.masked_fill(x < kth, float("-inf"))
    if sampler.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(x, descending=False)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum <= (1 - sampler.top_p)
        remove[-1] = False
        x[sorted_idx[remove]] = float("-inf")
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).reshape(1)


@torch.no_grad()
def generate_oneshot(model, tok, ids: torch.Tensor, keep: Optional[Sequence[int]],
                     max_new_tokens: int, sampler: Sampler = SAMPLERS["greedy"],
                     generator: Optional[torch.Generator] = None) -> Dict[str, Any]:
    """Ordinary prefill, physical compaction to ``keep`` (None = full cache), then decode.

    These are the steps of ``generate_runtime_eviction`` for a ``keep_override`` arm and for ``c0``
    (same mask, ``cache_position`` and ``position_ids`` per step); only the token choice differs when
    ``sampler`` is not greedy. The greedy path is checked against that function on smoke prompts.
    """
    from src.pfseb.runtime_h2o import cache_bytes, compact_cache

    device = ids.device
    P = int(ids.shape[1])
    out = model(ids, attention_mask=None, use_cache=True, output_attentions=False,
                cache_position=torch.arange(P, device=device))
    pkv = out.past_key_values
    bytes_after_prefill = cache_bytes(pkv)
    kept_len = P
    if keep is not None:
        mask = keep_mask(P, keep).to(device)
        if not bool(mask.all()):
            kept_len = compact_cache(pkv, mask)
    bytes_after_eviction = cache_bytes(pkv)
    seen = ids.reshape(-1).clone()
    next_token = pick_token(out.logits[0, -1, :], seen, sampler, generator)
    generated: List[int] = []
    eos = tok.eos_token_id
    for step in range(max_new_tokens):
        token = int(next_token.item())
        generated.append(token)
        if eos is not None and token == eos:
            break
        seen = torch.cat([seen, next_token.reshape(-1).to(seen.device)])
        abs_pos = P + step
        out = model(next_token.reshape(1, 1), past_key_values=pkv, use_cache=True,
                    output_attentions=False,
                    attention_mask=torch.ones(1, kept_len + 1, dtype=torch.long, device=device),
                    position_ids=torch.tensor([[abs_pos]], device=device, dtype=torch.long),
                    cache_position=torch.tensor([kept_len], device=device, dtype=torch.long))
        pkv = out.past_key_values
        kept_len += 1
        next_token = pick_token(out.logits[0, -1, :], seen, sampler, generator)
    return {"text": tok.decode(generated, skip_special_tokens=True), "generated_ids": generated,
            "n_kept_prompt": (P if keep is None else len(set(int(i) for i in keep))),
            "bytes_freed": bytes_after_prefill - bytes_after_eviction}


def sample_generator(device, seed: int, record_id: str, sample: int) -> torch.Generator:
    """Per (prompt, sample) generator, shared by every arm of that prompt (common random numbers)."""
    s = int(hashlib.sha256(f"{seed}|{record_id}|{sample}".encode()).hexdigest()[:12], 16)
    gen = torch.Generator(device=device)
    gen.manual_seed(s)
    return gen


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, default=str)
