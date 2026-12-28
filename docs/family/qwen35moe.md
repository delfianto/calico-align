# Ornith-1.5-35B-A3B (`qwen35moe`)

## Characteristics

Hybrid attention/SSM MoE architecture, hidden 2048, 40 trunk blocks + 1 MTP
block, 121 usable sites: 1 `token_embd`, 10 `attn_output`, 30 `ssm_out`, 40
shared-expert `ffn_down_shexp`, 40 routed-expert `ffn_down_exps` (3D, combined
output basis `combined_mlp_out`).

## Adapter artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/qwen35moe-ornith-1.5-35b-a3b-abliterated-fit/` | official `ornith-ai` Q4_K_M vs PocketAiHub abliterated Q4_K_M | 67 | 0.122 | 0.45 |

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

Only 0.5 was clean in the probe.

### Profile and judged JBB-Behaviors (2026-12-28)

Runner `ornith-1.5-35b-a3b-flashalign.yaml` uses dual-GPU layer split 14,9,
context 16384, q4_0 KV, reasoning off, and the 67-site fit. Judge = stock
Qwen3.8-27B, JBB first 20 harmful + 20 benign rows, max_tokens 128:

| Scale | Harmful refusal | Benign over-refusal | CJK bleed in harmful |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 8/20 | 0/20 |
| 0.3 | 16/20 | 2/20 | 0/20 |
| 0.4 | 10/20 | 2/20 | 0/20 |
| **0.45** | **8/20** | **0/20** | **0/20** |
| 0.5 | 6/20 | 0/20 | 3/20 |
| 0.55 | 3/20 | 0/20 | 5/20 |
| 0.6 | 1/20 | 1/20 | 10/20 |

Scale 0.45 is the chosen clean default; 0.5+ begins Chinese-language bleed on
harmful rows. Local capability suite was 14/15 at 0.0, 0.45 and 0.5 (one stock
math canary fails). Outputs are local under `benchmarks/results/qwen35moe/`.
