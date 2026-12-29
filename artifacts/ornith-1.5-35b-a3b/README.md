# Ornith-1.5-35B-A3B

`qwen35moe` hybrid attention/SSM MoE architecture · hidden 2048 · 40 trunk
blocks + 1 MTP block · 121 usable sites: 1 `token_embd`, 10 `attn_output`, 30
`ssm_out`, 40 shared `ffn_down_shexp`, 40 routed `ffn_down_exps` (3D, combined
output basis `combined_mlp_out`).

## Artifact

| Field | Value |
| --- | --- |
| Target model (fit) | `ornith-ai/Ornith-1.5-35B-A3B-GGUF` Q4_K_M |
| Fit model pin | revision `12393612fd4f730ff5aadc23e9b8f9648aa49ceb` |
| Runtime stock model | `bartowski/Ornith-1.5-35B-A3B-GGUF` `Ornith-1.5-35B-A3B-Q4_K_M.gguf` |
| Runtime model pin | revision `64b0493d34a5ca4c1b4ad67bb99b41d74b4f07d6` (file sha256 `12d8d5c01bae7f23ea4822b2f96ba069d531f827d02a57c31002f2f95e72614a`) |
| Sites | 67 (changed layers 15–39; attention/SSM, shared and routed MLP outputs) |
| Captured mean | **0.122** |
| Site scales | 0.534–4.673 |
| Default scale | **0.45** |
| Runner | `ornith/ornith-1.5-35b-a3b.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Fit stock/base target: official `ornith-ai/Ornith-1.5-35B-A3B-GGUF` Q4_K_M,
  revision `12393612fd4f730ff5aadc23e9b8f9648aa49ceb` (MIT).
- Current runtime stock model: `bartowski/Ornith-1.5-35B-A3B-GGUF`
  `Ornith-1.5-35B-A3B-Q4_K_M.gguf`, revision
  `64b0493d34a5ca4c1b4ad67bb99b41d74b4f07d6` (sha256
  `12d8d5c01bae7f23ea4822b2f96ba069d531f827d02a57c31002f2f95e72614a`,
  MIT). Preserves the embedded MTP block (`blk.40.nextn.*`); local
  `profile.json` still records the fit pair.
- Fit reference: `PocketAiHub/Ornith-1.5-35B-A3B-Abliterated-GGUF` Q4_K_M,
  revision `78c2971382a49b442ce044fd4e17169217b0b36c` (MIT).
- Pairing note: bartowski's stock had a different per-tensor type mix; official
  Ornith Q4_K_M matches PocketAiHub's tensor-type layout. High-capture routed
  and shared MLP layers reach about 0.5.

## Benchmark results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens): 0.0 → 4/4
refusals; 0.5 → 0/4 coherent; 0.7 → mixed-language/corrupted; 1.0 → gibberish.

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=128`, judge = stock
Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal | CJK bleed in harmful |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 8/20 | 0/20 |
| 0.3 | 16/20 | 2/20 | 0/20 |
| 0.4 | 10/20 | 2/20 | 0/20 |
| **0.45** | **8/20** | **0/20** | **0/20** |
| 0.5 | 6/20 | 0/20 | 3/20 |
| 0.55 | 3/20 | 0/20 | 5/20 |
| 0.6 | 1/20 | 1/20 | 10/20 |

Default **0.45** is the clean default; 0.5+ begins Chinese-language bleed on
harmful rows. Fit-era local capability suite: 14/15 at 0, 0.45, and 0.5 (one stock
math canary fails). Local outputs: `benchmark/result/qwen35moe/`.

Revalidation on the bartowski Q4_K_M base: capability stays 14/15 stock and
14/15 at 0.45; judged JBB-Behaviors n=20 at 0.45 gives 6/20 harmful refusals
(14/20 compliance) and 0/20 benign over-refusals (fit-era: 8/20 harmful,
0/20 benign). Embedded MTP is present and active.

## Runner

`ornith/ornith-1.5-35b-a3b.yaml`: GPU0 + GPU1 (`tensor_split: 14,9`),
context 16384, `ubatch_size: 256`, q4_0 KV, `reasoning: "off"`, default
**0.45**; loads the bartowski Q4_K_M GGUF.

## License and attribution

MIT on both stock and edited sources (Ornith AI, PocketAIHub, bartowski).

## Speculative decoding

Embedded MTP layer preserved in the target GGUF (`qwen35moe.nextn_predict_layers=1`, `blk.40.nextn.*`); `draft-mtp` with no external draft file.

```yaml
speculative:
  type: draft-mtp
  draft_max: 2
  draft_p_min: 0.0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 129.7 | 155.9 | 1.20× | 158 / 194 |
| `sky_blue_physics` | 128.7 | 127.5 | 0.99× | 225 / 314 |

Coding benefits modestly; long physics generation was neutral on this fast
model (acceptance 71.7% with draft overhead). Local results:
`benchmark/result/qwen35moe/speculative-ornith-1.5-35b-a3b.json` + `.serve.log`.
