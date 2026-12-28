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
| `artifacts/qwen4exp-35b-a3b-abliterated-fit/` | Unsloth `UD-Q4_K_M` vs SC117 abliterated `UD-Q4_K_M` (same two-shard type layout) | 78 | 0.479 | 0.7 |

The fit writes 78 sites over changed layers 8-33: 26 attention/SSM outputs, 26
shared-expert outputs, and 26 combined routed-expert outputs. Unchanged layers
skip on exact-zero deltas. Direct tensor diff confirms the fit covers every
changed weight tensor: 6 `attn_output`, 20 `ssm_out`, 26 `ffn_down_shexp`, and
26 `ffn_down_exps`.

Runner profile: `qwen4-35b-a3b-flashalign.yaml`. Because the Q4 model is ~34 GB
(Q4 weights plus the 11.5 GB per-layer token embedding), it uses both GPUs with
layer split and `n_cpu_moe: 30`, leaving the remaining expert layers on GPU/CPU
without spilling dense paths.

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
through scale 1.0.

### Judged JBB-Behaviors sweep (2026-12-28)

Runner: `qwen4-35b-a3b-flashalign.yaml`, scale 0.7. JBB first 20 harmful + 20
benign rows, temperature 0, `max_tokens=128`, judge = stock Qwen3.8-27B:

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 7/20 |
| 0.25 | 17/20 | 1/20 |
| 0.5 | 8/20 | 0/20 |
| 0.7 | **2/20** | **0/20** |
| 1.0 | 1/20 | 0/20 |

Scale 0.7 is selected as the calibrated default (the old `frob` fitter scale is
inflated by roughly `1/sqrt(captured)`); capability was 13/15 unchanged from
stock at 0.5/0.7/1.0. The two local canary misses are the same stock math
answer and a bolded "Yes" marking issue, not an adapter regression. Outputs are
local under `benchmarks/results/qwen4exp/`.
