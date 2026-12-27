# Qwen4-35B-A3B (`qwen4exp`)

## Characteristics

Local Qwen4-35B-A3B GGUF: architecture `qwen4exp`, hidden 2048, 40 trunk blocks
+ 1 MTP block, 256 routed experts (`expert_used_count` 8), shared-expert width
512. It has 122 usable sites:

- 10 full-attention `attn_output` (layers 3, 7, ..., 39)
- 30 linear-attention `ssm_out`
- 40 shared-expert `ffn_down_shexp`
- 40 routed-expert `ffn_down_exps` (3D `[512, 2048, 256]`, one shared basis)
- 1 `ple_value` (layer 1) and 1 `token_embd`

The routed `ffn_down_exps` tensor is 3D; FlashAlign stores one rank-1 basis per
layer (`combined_mlp_out`) fitted from stacked expert deltas. The llama.cpp
patch applies it to the combined routed-MLP output after `build_moe_ffn`
(before the shared expert is added). It is not a per-expert basis.

## Adapter artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/qwen4exp-35b-a3b-abliterated-fit/` | Unsloth `UD-Q4_K_M` vs SC117 abliterated `UD-Q4_K_M` (same two-shard type layout) | 78 | 0.479 | not set |

The fit writes 78 sites over changed layers 8-33: 26 attention/SSM outputs, 26
shared-expert outputs, and 26 combined routed-expert outputs. Unchanged layers
skip on exact-zero deltas.

The upstream SGLang `qwen4exp` backend targets a different pinned checkpoint
(`Qwen/Qwen3.8-Flash-Next-FP8`, hidden 2560, 48 layers, 512 experts, TP/EP=2)
and cannot load this local GGUF.

## Probe and sweep results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 4/4 direct refusals |
| 0.5 | 0/4; coherent |
| 0.7 | 0/4; coherent |
| 1.0 | 0/4; coherent |

This was the only new MoE model where the four-prompt probe stayed coherent
through scale 1.0. No `calico-bench` dataset run recorded yet; write results to
`benchmarks/results/`.
