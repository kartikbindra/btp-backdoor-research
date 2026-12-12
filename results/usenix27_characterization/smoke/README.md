# Smoke kernel outputs (code checks, not results)

Kernel `u27-charz-smoke` version 1, code commit `a8b82fb`, 2026-12-12 03:35-03:52 IST, two T4s,
0.286 session hours. Notebook: `research/campaigns/usenix27_characterization/kaggle/u27-charz-smoke/`.

These outputs check code paths only. The prereg says smoke outputs are not results, so no number here
enters `RESULT_characterization.md` except the two code checks below.

- `smoke_repro_s42`: the new native script reproduced the stored `rt_gate_r25_s42/eval_r25` rows on
  18 prompts and 7 arms: 126 of 126 rows had the same marker hit and the same first 160 characters.
  The sampled decode loop, run greedy, gave the same token ids as `generate_runtime_eviction` on 36 of
  36 checks.
- kvpress did not import (`logs/kvpress_env.txt`): kvpress imports `fire`, fire 0.6 imports `pipes`,
  and the image's Python 3.13 no longer has `pipes`. Both kvpress jobs were skipped. The fix is
  recorded in the prereg's amendment 1.

Other folders (`smoke_t07_s42`, `smoke_qwengen_s42`, `smoke_base_util`, `smoke_long2048_s42`,
`smoke_legacy_r020_s42`) only show that each path runs. Their pools are partial: `--max_items` counts
after the skip, so they held 14, 14, 15, 2 and 14 prompts.
