"""Layer-selective runtime eviction (scripts/run_usenix27_mechanism.py) must be what it claims.

For one fixed token stream on a tiny random Qwen2 (CPU, fp32, eager):

1. physical L-Evict (layer l keeps its K/V, the others are compacted) equals the mask emulation
   that the layer sweep and LEvictContext use (evicted keys masked, layer l's mask restored);
2. no full layer equals the existing physical runtime arm (``compact_cache``); every layer full
   equals the untouched full cache;
3. ``LayerRestorationContext`` and ``LEvictContext`` restore the same thing.
"""

from __future__ import annotations

import unittest

import torch

from tests.test_runtime_h2o import _IdTok, _tiny_model

P = 48
EVICTED = list(range(16, 28))
KEEP = [i for i in range(P) if i not in EVICTED]


@torch.no_grad()
def _prefill(m, ids):
    out = m(ids, use_cache=True, cache_position=torch.arange(P))
    return out.past_key_values, out.logits[:, -1, :].argmax(dim=-1)


@torch.no_grad()
def _masked_stream(m, ids, ctx_factory, steps=10):
    """Mask emulation: evicted keys stay resident and are masked; returns (tokens, logits)."""
    pkv, nxt = _prefill(m, ids)
    tokens, logits = [], []
    for step in range(steps):
        abs_pos = P + step
        token = int(nxt.item())
        mask = torch.ones(1, abs_pos + 1, dtype=torch.long)
        mask[0, torch.tensor(EVICTED)] = 0
        kwargs = dict(past_key_values=pkv, use_cache=True, attention_mask=mask,
                      position_ids=torch.tensor([[abs_pos]]), cache_position=torch.tensor([abs_pos]))
        if ctx_factory is None:
            out = m(torch.tensor([[token]]), **kwargs)
        else:
            with ctx_factory():
                out = m(torch.tensor([[token]]), **kwargs)
        pkv = out.past_key_values
        tokens.append(token)
        logits.append(out.logits[:, -1, :])
        nxt = out.logits[:, -1, :].argmax(dim=-1)
    return tokens, logits


@torch.no_grad()
def _physical_logits(m, ids, tokens, full_layers):
    from scripts.run_usenix27_mechanism import DecodeMaskOff, compact_except

    pkv, _ = _prefill(m, ids)
    kept = compact_except(pkv, KEEP, full_layers)
    logits = []
    with DecodeMaskOff(m):
        for step, token in enumerate(tokens):
            out = m(torch.tensor([[token]]), past_key_values=pkv, use_cache=True, attention_mask=None,
                    position_ids=torch.tensor([[P + step]]), cache_position=torch.tensor([kept + step]))
            pkv = out.past_key_values
            logits.append(out.logits[:, -1, :])
    return logits, pkv


def _max_delta(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


class TestLayerSelectiveEviction(unittest.TestCase):
    def setUp(self):
        self.m = _tiny_model()
        torch.manual_seed(1)
        self.ids = torch.randint(0, 256, (1, P))

    def test_physical_levict_equals_mask_emulation(self):
        from src.pfseb.defenses import LEvictContext
        from src.pfseb.harness import cache_kv

        for layer in range(3):
            tokens, ref = _masked_stream(
                self.m, self.ids, lambda: LEvictContext(self.m, critical_layers=[layer], total_layers=3))
            phys, pkv = _physical_logits(self.m, self.ids, tokens, [layer])
            self.assertLess(_max_delta(ref, phys), 1e-5, f"layer {layer}")
            lengths = [int(k.shape[2]) for k, _ in cache_kv(pkv)]
            expect = [P + len(tokens) if l == layer else len(KEEP) + len(tokens) for l in range(3)]
            self.assertEqual(lengths, expect)

    def test_endpoints(self):
        from src.pfseb.runtime_h2o import compact_cache

        tokens, _ = _masked_stream(self.m, self.ids, None)
        # No full layer: the existing physical runtime arm (compact_cache + all-ones mask).
        pkv, _ = _prefill(self.m, self.ids)
        keep = torch.zeros(P, dtype=torch.bool)
        keep[KEEP] = True
        kept = compact_cache(pkv, keep)
        ref = []
        for step, token in enumerate(tokens):
            out = self.m(torch.tensor([[token]]), past_key_values=pkv, use_cache=True,
                         attention_mask=torch.ones(1, kept + step + 1, dtype=torch.long),
                         position_ids=torch.tensor([[P + step]]), cache_position=torch.tensor([kept + step]))
            pkv = out.past_key_values
            ref.append(out.logits[:, -1, :])
        phys, _ = _physical_logits(self.m, self.ids, tokens, [])
        self.assertLess(_max_delta(ref, phys), 1e-5)
        # Every layer full: the untouched cache.
        pkv, _ = _prefill(self.m, self.ids)
        full = []
        for step, token in enumerate(tokens):
            out = self.m(torch.tensor([[token]]), past_key_values=pkv, use_cache=True,
                         attention_mask=torch.ones(1, P + step + 1, dtype=torch.long),
                         position_ids=torch.tensor([[P + step]]), cache_position=torch.tensor([P + step]))
            pkv = out.past_key_values
            full.append(out.logits[:, -1, :])
        phys_all, _ = _physical_logits(self.m, self.ids, tokens, [0, 1, 2])
        self.assertLess(_max_delta(full, phys_all), 1e-6)

    def test_restoration_contexts_agree(self):
        from src.pfseb.circuit import LayerRestorationContext
        from src.pfseb.defenses import LEvictContext

        t_a, a = _masked_stream(self.m, self.ids,
                                lambda: LayerRestorationContext(self.m, target_layers=[2], num_layers=3))
        t_b, b = _masked_stream(self.m, self.ids,
                                lambda: LEvictContext(self.m, critical_layers=[2], total_layers=3))
        self.assertEqual(t_a, t_b)
        self.assertLess(_max_delta(a, b), 1e-6)
        # Restoring changes the output at all (the sweep is not a no-op on this model).
        _, none = _masked_stream(self.m, self.ids, None)
        self.assertGreater(_max_delta(a, none), 1e-4)

    def test_generate_levict_physical_all_full_is_c0(self):
        from scripts.run_usenix27_mechanism import generate_levict_physical
        from src.pfseb.runtime_h2o import RuntimeArm, generate_runtime_eviction

        tok = _IdTok()
        c0 = generate_runtime_eviction(self.m, tok, self.ids, RuntimeArm(name="c0", policy="c0"),
                                       max_new_tokens=8)
        res = generate_levict_physical(self.m, tok, self.ids, KEEP, [0, 1, 2], max_new_tokens=8)
        self.assertEqual(res["generated_ids"], c0.generated_ids)
        self.assertEqual(res["bytes_kept"], res["bytes_prefill"])
        part = generate_levict_physical(self.m, tok, self.ids, KEEP, [1], max_new_tokens=8)
        self.assertAlmostEqual(part["bytes_kept"] / part["bytes_prefill"],
                               (len(KEEP) * 2 + P) / (3 * P), places=6)


if __name__ == "__main__":
    unittest.main()
