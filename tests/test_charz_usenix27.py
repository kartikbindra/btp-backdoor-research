"""Pins the new code paths of the USENIX '27 characterization runs (CPU, tiny random model).

1. The sampled decode loop, run greedy, gives the same tokens as ``generate_runtime_eviction``.
2. The token rule follows HF's order and keeps argmax under top-k 1.
3. kvpress keep sets are recovered exactly from gathered keys.
"""

from __future__ import annotations

import unittest

import torch

from tests.test_runtime_h2o import _IdTok, _tiny_model


class TestOneShot(unittest.TestCase):
    def test_greedy_oneshot_matches_runtime_eviction(self):
        from src.pfseb.charz_usenix27 import generate_oneshot
        from src.pfseb.runtime_h2o import RuntimeArm, generate_runtime_eviction

        model, tok = _tiny_model(), _IdTok()
        P = 40
        ids = torch.randint(0, 256, (1, P), generator=torch.Generator().manual_seed(1))
        keep = [i for i in range(P) if not 10 <= i < 25]
        mine = generate_oneshot(model, tok, ids, keep, max_new_tokens=8)
        ref = generate_runtime_eviction(
            model, tok, ids, RuntimeArm(name="h2o", retention=0.6, num_sink=4, recency_window=8),
            max_new_tokens=8, keep_override=keep)
        self.assertEqual(mine["generated_ids"], ref.generated_ids)
        mine_c0 = generate_oneshot(model, tok, ids, None, max_new_tokens=8)
        ref_c0 = generate_runtime_eviction(model, tok, ids, RuntimeArm(name="c0", policy="c0"),
                                           max_new_tokens=8)
        self.assertEqual(mine_c0["generated_ids"], ref_c0.generated_ids)


class TestPickToken(unittest.TestCase):
    def test_rules(self):
        from src.pfseb.charz_usenix27 import Sampler, pick_token

        logits = torch.tensor([0.5, 3.0, -1.0, 2.9])
        seen = torch.tensor([1])
        gen = torch.Generator().manual_seed(0)
        self.assertEqual(int(pick_token(logits, seen, Sampler(), None)), 1)
        top1 = Sampler(name="k1", temperature=0.7, top_k=1)
        self.assertEqual(int(pick_token(logits, seen, top1, gen)), 1)
        # Penalty 2 halves the seen positive logit (3.0 -> 1.5), so top-1 becomes token 3.
        pen = Sampler(name="pen", temperature=0.7, top_k=1, repetition_penalty=2.0)
        self.assertEqual(int(pick_token(logits, seen, pen, gen)), 3)
        tiny_p = Sampler(name="p", temperature=0.7, top_p=0.01)
        self.assertEqual(int(pick_token(logits, seen, tiny_p, gen)), 1)


class TestKeepRecovery(unittest.TestCase):
    def test_match_rows_and_jaccard(self):
        from scripts.run_usenix27_kvpress import match_rows
        from src.pfseb.charz_usenix27 import jaccard_rows

        keys = torch.randn(50, 16, generator=torch.Generator().manual_seed(2)).to(torch.float16)
        idx = torch.tensor([7, 3, 49, 20, 0, 31])          # score order, not position order
        got = match_rows(keys, keys[idx])
        self.assertTrue(torch.equal(got, idx))
        self.assertIsNone(match_rows(keys, torch.randn(3, 16).to(torch.float16)))
        a = torch.zeros(2, 10, dtype=torch.bool)
        a[0, :4] = True
        a[1, 6:] = True
        ref = torch.zeros(10, dtype=torch.bool)
        ref[:4] = True
        self.assertEqual(jaccard_rows(a, ref).tolist(), [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
