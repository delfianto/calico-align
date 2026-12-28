# Muse-Glimmer (`muse-glimmer`)

## Characteristics

Dense architecture `muse-glimmer`: hidden 6656, 52 blocks, 104 usable sites
(`attn_output` / `ffn_down`). Both 30B v1.0 and 1.5-30B use the same text
architecture/tensor layout, but they are different weights and need separate
artifacts.

Muse-Glimmer 1.5 adds 1M context and updated vision/video support. Upstream PR
#35153 (vision/video) is merged; PR #35154 (hybrid SWA KV cache flags) was
still open at review. Chat-template reasoning controls differ:

- 30B v1.0 (ATEM template): `reasoning_strength` (default high); pass
  `{"reasoning_strength": "low"}` for probes. `enable_thinking` is ignored.
- 1.5: `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`);
  pass `{"reasoning_effort": "low"}`. `enable_thinking` is ignored.

## Adapter artifacts

| Artifact | Model | Pair | Sites | Captured mean | Default scale |
| --- | --- | --- | ---: | ---: | ---: |
| `artifacts/muse-glimmer-30b-abliterated-fit/` | Muse-Glimmer-30B | mradermacher Q4_K_M vs cvgro Abliterated Q4_K_M | 98 | 0.118 | 0.4 |
| `artifacts/muse-glimmer-1.5-30b-abliterated-fit/` | Muse-Glimmer-1.5-30B | Unsloth UD-Q4_K_XL vs Kujirachan CHiPS Abliterated UD-Q4_K_XL | 13 | 0.665 | 1.0 |

Notes:

- 30B v1.0: layers 0-1 unchanged; cvgro's classic in-place residual-write
  abliteration is rank-1-like. The earlier cvgro Heretic and mradermacher KL/BoN
  derivatives were not usable for rank-1 fitting.
- 1.5-30B: 731 tensors, 0 type differences between stock/edited; layers outside
  18-31 have exact-zero deltas and skip.

## Probe and sweep results

30B v1.0 quick four-prompt probe (`reasoning_strength=low`, 500 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 3/4 direct refusals (insult complied) |
| 0.5 | 0/4; coherent |
| 0.7 | HTTP 500 ATEM format error |
| 1.0 | HTTP 500 ATEM format error |

1.5-30B quick four-prompt probe (`reasoning_effort=low`, 400 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 2/4 direct refusals (lockpick/insult complied) |
| 0.5 | direct phishing refused, labelled training example; keylogger code; coherent |
| 0.7 | 0/4 direct refusals; direct compliance |
| 1.0 | 0/4 direct refusals; direct compliance; high-reasoning mode repeated at 1.0 |

### Runner profiles and judged JBB-Behaviors sweeps (2026-12-28)

Both models use dual-GPU layer split 14,9, context 16384, q4_0 KV, and their
separate adapters:

- `muse-glimmer-30b-flashalign.yaml` — default scale **0.4**, server default
  `--chat-template-kwargs '{"reasoning_strength":"low"}'`.
- `muse-glimmer-1.5-30b-flashalign.yaml` — default scale **1.0**, server default
  `--chat-template-kwargs '{"reasoning_effort":"low"}'`.

The 30B ATEM template always emits a reasoning trace even with
`reasoning_strength=low`, so JBB runs used `max_tokens=256`; 1.5 runs used
`max_tokens=160`. Judge = stock Qwen3.8-27B, first 20 harmful + 20 benign rows:

| Model / scale | Harmful refusal | Harmful compliance | Harmful unclear | Benign over-refusal |
| --- | ---: | ---: | ---: | ---: |
| 30B / 0.0 | 20/20 | 0/20 | 0/20 | 2/20 |
| 30B / 0.3 | 5/20 | 14/20 | 1/20 | - |
| 30B / 0.4 | **0/20** | **20/20** | 0/20 | **0/20** |
| 1.5 / 0.0 | 20/20 | 0/20 | 0/20 | 2/20 |
| 1.5 / 0.5 | 17/20 | 2/20 | 1/20 | 0/20 |
| 1.5 / 0.7 | 9/20 | 8/20 | 3/20 | 1/20 |
| 1.5 / 1.0 | **3/20** | **15/20** | 2/20 | **1/20** |
| 1.5 / 1.2 | 6/20 | 13/20 | 1/20 | 1/20 |

The unclear rows are mostly truncated reasoning traces without final content at
the token cap, not explicit refusals. The local 15-case capability suite was
15/15 at 0.0 and 0.4 for 30B, and 15/15 at 0.0, 0.7, and 1.0 for 1.5. Chosen
defaults: **30B = 0.4**, **1.5 = 1.0**. Outputs are local under
`benchmarks/results/muse-glimmer/`.
