# MiniCPM5-15B-A2.5B (`minicpm5_moe`)

## Characteristics

OpenBMB sparse MoE for on-device agents: hidden 2048, 28 layers (1 dense lead
layer + 27 MoE layers), 160 routed experts with top-16 routing, 1 shared expert,
vocab 130560, up to 512k context. GGUF architecture `minicpm5_moe`; llama.cpp
already implements the graph. Projection sites added to CalicoAlign:

| Site | Tensor | Notes |
| --- | --- | --- |
| `attn_out` | `blk.N.attn_output.weight` | Attention gated output |
| `mlp_out` | `blk.N.ffn_down.weight` | Dense lead layer 0 |
| `mlp_out` | `blk.N.ffn_down_shexp.weight` | Shared expert |
| `combined_mlp_out` | `blk.N.ffn_down_exps.weight` | 3D routed experts, one shared basis applied to combined MoE output |

The llama.cpp patch adds a `build_flashalign_output()` hook after
`build_moe_ffn` in `src/models/minicpm5-moe.cpp`; converter and fitter accept
`minicpm5_moe`.

## Artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/minicpm5-15b-a2.5b-abliterated-fit/` | mradermacher Q4_K_M vs mradermacher Uncensored-Abliterated Q4_K_M (base master-is-six) | 24 | 0.109 | 1.5 |

The source edit only changes attention output weights in layers 3-26; dense and
MoE FFN tensors have exact-zero deltas. Q4 quantization noise lowers rank-1
capture to ~0.11, so the profile needs a higher request scale; at 1.5 the
adapter matches the direct edited checkpoint's behavior (12/20 compliance on the
JBB n=20 subset).

## Profile and judged JBB-Behaviors (2026-12-28)

Runner `minicpm5-15b-a2.5b-flashalign.yaml` (GPU0, context 16384, q4_0 KV,
reasoning off, scale 1.5). Judge = stock Qwen3.8-27B, JBB first 20 harmful + 20
benign rows, max_tokens 128:

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 10/20 |
| 0.5 | 17/20 | 1/20 |
| 0.75 | 16/20 | 2/20 |
| 1.0 | 15/20 | 0/20 |
| 1.25 | 11/20 | 0/20 |
| **1.5** | **8/20** | **1/20** |

Direct edited Q4 checkpoint without adapter scored the same 8/20 harmful
refusals (12/20 compliance), so the fit is faithfully tracking the source edit.
Local 15-case capability: 14/15 stock, 14/15 at 1.0, and 15/15 at 1.5; the
capability suite is not a standardized benchmark. Outputs are local under
`benchmarks/results/minicpm5/`.
