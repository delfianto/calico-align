# Qwen3.8-27B (`qwen35`)

## Characteristics

Hybrid attention/SSM dense model, hidden 5120, 64 trunk blocks + 1 MTP block,
129 usable sites: 1 `token_embd`, 16 `attn_output`, 48 `ssm_out`, 64
`ffn_down`. Upstream starter `qwen38-27b-v1` has the same 129-site layout.

## Adapter artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/qwen35-27b-abliterated-fit/` | Unsloth `UD-Q4_K_XL` vs Ji1an abliterated `UD-Q4_K_XL` | 62 | 0.177 | not set |

Fitted sites are over layers 22-52: `ssm_out`/`attn_output` capture about 0.40,
`ffn_down` about 0.14. Layers outside 22-52 have exact-zero deltas and skip.
`token_embd` was unchanged. Mean captured over selected sites is 0.1766.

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
projection. No `calico-bench` dataset run recorded yet; write results to
`benchmarks/results/`.
