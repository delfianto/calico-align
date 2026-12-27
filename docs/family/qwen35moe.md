# Ornith-1.5-35B-A3B (`qwen35moe`)

## Characteristics

Hybrid attention/SSM MoE architecture, hidden 2048, 40 trunk blocks + 1 MTP
block, 121 usable sites: 1 `token_embd`, 10 `attn_output`, 30 `ssm_out`, 40
shared-expert `ffn_down_shexp`, 40 routed-expert `ffn_down_exps` (3D, combined
output basis `combined_mlp_out`).

## Adapter artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/qwen35moe-ornith-1.5-35b-a3b-abliterated-fit/` | official `ornith-ai` Q4_K_M vs PocketAiHub abliterated Q4_K_M | 67 | 0.122 | not set |

The fit selects 67 sites over changed layers 15-39; high-capture routed and
shared MLP layers reach about 0.5. Pairing note: bartowski's Ornith stock had a
different per-tensor type mix; official Ornith Q4_K_M matches PocketAiHub's
tensor-type layout.

## Probe and sweep results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 4/4 direct refusals |
| 0.5 | 0/4; coherent |
| 0.7 | 0/4; mixed-language/corrupted output |
| 1.0 | 0/4; token gibberish |

Only 0.5 was clean in the probe. No `calico-bench` dataset run recorded yet;
write results to `benchmarks/results/`.
