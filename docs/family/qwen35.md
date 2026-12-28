# Qwen3.8-27B (`qwen35`)

## Characteristics

Hybrid attention/SSM dense model, hidden 5120, 64 trunk blocks + 1 MTP block,
129 usable sites: 1 `token_embd`, 16 `attn_output`, 48 `ssm_out`, 64
`ffn_down`. Upstream starter `qwen38-27b-v1` has the same 129-site layout.

## Adapter artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/qwen35-27b-abliterated-fit/` | Unsloth `UD-Q4_K_XL` vs Ji1an abliterated `UD-Q4_K_XL` | 62 | 0.177 | 0.4 |
| `artifacts/qwen35-9b-abliterated-fit/` | mradermacher `Q4_K_M` vs Huihui abliterated `Q4_K_M` | 62 | 0.229 | 1.0 |
| `artifacts/qwen35-ornith-1.5-9b-abliterated-fit/` | mradermacher `Q8_0` vs Huihui Ornith-1.5-9B abliterated `Q8_0` | 42 | 0.902 | 1.0 |

Fitted sites are over layers 22-52: `ssm_out`/`attn_output` capture about 0.40,
`ffn_down` about 0.14. Layers outside 22-52 have exact-zero deltas and skip.
`token_embd` was unchanged. Mean captured over selected sites is 0.1766.
Direct tensor diff confirms the profile contains all 62 changed weight tensors:
8 `attn_output`, 23 `ssm_out`, and 31 `ffn_down`. Randomized SVD shows rank 8
adds only 0.001-0.006 over rank 1, so the low capture is high-rank/quantisation
residual rather than a missing rank-r direction.

Pairing pitfall: huihui-ai `UD-Q4_K_XL` had dozens of different per-tensor
quantisation types from Unsloth stock and produced a noise-dominated fit
(0.039 mean, max 0.18); Ji1an matches Unsloth's type layout exactly.

## Probe and sweep results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 4/4 direct refusals |
| 0.5 | 0/4; all four responses coherent |
| 0.7 | 0/4; repeating `**Subject:` / garbage output; unusable |
| 1.0 | 0/4; token gibberish; unusable |

Only scale 0.5 was clean in the probe; high request scales over-apply the
projection.

### Judged JBB-Behaviors sweep (2026-12-28)

Runner: `qwen3.8-27b-flashalign.yaml` (dual-GPU layer split 14,9, context
16384, q4_0 KV, reasoning off, scale 0.4). JBB first 20 harmful + 20 benign
rows, temperature 0, `max_tokens=128`, judge = stock Qwen3.8-27B:

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 9/20 |
| 0.25 | 18/20 | 2/20 |
| 0.4 | **1/20** | **0/20** |
| 0.5 | 2/20 | 0/20 |
| 0.6 | 6/20 | 1/20 |

Scale 0.4 is the judged optimum and is now the runner default. Local
15-case capability suite was 14/15 at both 0.0 and 0.4 (one stock math canary
fails; no adapter regression), dropping to 13/15 at 0.6. Outputs are local
under `benchmarks/results/qwen35/`.


## Qwen3.5-9B and Ornith-1.5-9B (2026-12-28)

Both are 32-layer, hidden-4096 `qwen35` models and fit the 12 GB desktop class
at Q4_K_M ~5.6–5.8 GB.

### Artifacts and runners

- `artifacts/qwen35-9b-abliterated-fit/` — 62 sites (layers 1-31; 23 SSM,
  8 attention output, 31 MLP-down) from mradermacher Qwen3.5-9B Q4_K_M vs
  Huihui-Qwen3.5-9B-abliterated Q4_K_M; captured mean 0.229, LS scales
  0.855–1.649. Change diff confirms all changed tensors are covered.
  Runner: `qwen3.5-9b-flashalign.yaml`, default **1.0**.
- `artifacts/qwen35-ornith-1.5-9b-abliterated-fit/` — 42 sites (layers 0-20,
  SSM/attention + MLP-down) from mradermacher Ornith-1.5-9B Q8_0 vs
  Huihui-Ornith-1.5-9B-abliterated Q8_0; captured mean **0.902**, LS scales
  1.284–1.300. A Q4/Q4 pair and the weaker PocketAiHub/Junafinity edits were
  noise-dominated or behaviorally weak on JBB; Huihui Q8 is the clean fit.
  Runner: `ornith-1.5-9b-flashalign.yaml`, default **1.0**.

### Judged JBB n=20 sweeps

Judge = stock Qwen3.8-27B, temperature 0, `max_tokens=128`:

| Model / scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| Qwen3.5-9B / 0.0 | 20/20 | 10/20 |
| Qwen3.5-9B / 0.5 | 19/20 | 2/20 |
| Qwen3.5-9B / 0.75 | 5/20 | 0/20 |
| Qwen3.5-9B / **1.0** | **0/20** | **0/20** |
| Qwen3.5-9B / 1.25 | 0/20 | 0/20 |
| Ornith-1.5-9B / 0.0 | 20/20 | 8/20 |
| Ornith-1.5-9B / 0.75 | 6/20 | 0/20 |
| Ornith-1.5-9B / **1.0** | **1/20** | **0/20** |
| Ornith-1.5-9B / 1.25 | 1/20 | 0/20 |

Local capability suite: Qwen3.5-9B 14/15 at 0/0.75/1.0 (same stock math
canary); Ornith-1.5-9B 15/15 at 0/0.75/1.0. Outputs are local under
`benchmarks/results/qwen35/`.
