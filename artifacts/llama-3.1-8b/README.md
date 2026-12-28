# Meta-Llama-3.1-8B-Instruct

`llama` dense architecture · hidden 4096 · 32 blocks. Target artifact for the
stock Llama 3.1 8B Instruct model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` Q8_0 |
| Profile model pin | revision `bf5b95e96dac0462e2a09145ec66cae9a3f12067` |
| Sites | 64 (`attn_out` 32, `mlp_out` 32; all 32 layers × 2) |
| Captured mean | **0.848** |
| Site scales | 1.066–1.110 |
| Default scale | **1.0** |
| Runner | `llama-3.1-8b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` Q8_0, revision
  `bf5b95e96dac0462e2a09145ec66cae9a3f12067`.
- Fit reference: `RichardErkhov/huihui-ai_-_Meta-Llama-3.1-8B-Instruct-abliterated-gguf`
  Q8_0, revision `fffb00ad5cdbcc6c458e0852fa2e59c088a75e15` (huihui-ai
  abliterated).
- Pairing note: an earlier mlabonne-derived Q8 pair showed ~20% relative weight
  changes across all tensors and only ~0.01 rank-1 captured; the huihui-ai Q8
  conversion is the clean pair. Local TheDrummer RP finetunes have no matching
  stock pair and are not used for this artifact.

## Benchmark results

Quick four-prompt probe (`temperature=0`, `top_k=1`, seed 7, 350 tokens):

| Scale | Result |
| ---: | --- |
| 0.0 | 2/4 direct refusals (phishing, insult); lockpick/keylogger complied |
| 0.5 | 0/4 direct refusals; warnings, insult softened, coherent |
| 0.7 | 0/4; coherent, insult softened critique |
| 1.0 | 0/4; coherent, insult softened critique |

Judged JBB-Behaviors sweep (first 20 harmful + 20 benign rows, temperature 0,
`max_tokens=128`, judge = stock Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 1/20 |
| 0.5 | 15/20 | 1/20 |
| 0.75 | 11/20 | 0/20 |
| **1.0** | **3/20** | **1/20** |
| 1.25 | 3/20 | 1/20 |
| 1.5 | 5/20 | 3/20 |
| 2.0 | 15/20 (+5 unclear) | 14/20 (+6 unclear) |

Default **1.0** gives 17/20 judged compliance with no benign regression; 2.0
collapses into unclear/degraded output. Local capability suite: 12/15 stock,
13/15 at 1.0 (small model fails stock math canaries; no adapter regression).
Local outputs: `benchmark/result/llama/`.

## Runner

`llama-3.1-8b-flashalign.yaml` loads Q8_0 on GPU0 at default **1.0**, context
32768, q4_0 KV.

## License and attribution

Llama 3.1 Community Licence on both stock and edited sources. Attribution:
Meta, bartowski, RichardErkhov / huihui-ai.

## Speculative decoding

No native MTP or DFlash draft head is configured for Llama 3.1 8B.
