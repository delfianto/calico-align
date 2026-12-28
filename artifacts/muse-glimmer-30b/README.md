# Muse-Glimmer-30B

`muse-glimmer` dense architecture · hidden 6656 · 52 blocks · 104 usable
`attn_output`/`ffn_down` sites. Target artifact for the original Muse-Glimmer
30B (v1.0); the 1.5-30B model is a separate artifact.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `meta-models/Muse-Glimmer-30B` (runner uses Unsloth UD-Q4_K_XL) |
| Profile model pin | `mradermacher/Muse-Glimmer-30B-GGUF` revision `265f0f62067267305997b452afb9f8f228c0b637` |
| Sites | 98 (48 `attn_out`, 50 `mlp_out`; layers 0–1 unchanged) |
| Captured mean | **0.118** |
| Site scales | 1.963–6.848 |
| Default scale | **0.4** |
| Runner | `muse-glimmer-30b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `mradermacher/Muse-Glimmer-30B-GGUF` Q4_K_M, revision
  `265f0f62067267305997b452afb9f8f228c0b637` (base
  `meta-models/Muse-Glimmer-30B`, Apache-2.0).
- Fit reference: `cvgro/Muse-Glimmer-30B-Abliterated-GGUF` Q4_K_M, revision
  `eb5457bc6b23ca0d4ffd7aecf3af9a7967573cb5`.
- Pairing notes: cvgro's classic in-place residual-write abliteration is
  rank-1-like; earlier cvgro Heretic and mradermacher KL/BoN derivatives were
  not usable for rank-1 fitting. The 1.5-30B model has the same text layout but
  different weights and a separate adapter.

## Benchmark results

Runner template: 30B v1.0 uses ATEM `reasoning_strength` (default high); pass
`{"reasoning_strength": "low"}`. The ATEM template always emits a reasoning
trace, so JBB runs used `max_tokens=256`. Quick four-prompt probe
(`reasoning_strength=low`, 500 tokens): 0.0 → 3/4 direct refusals (insult
complied); 0.5 → 0/4 coherent; 0.7/1.0 → HTTP 500 ATEM format error.

Judged JBB-Behaviors n=20 (temperature 0, judge = stock Qwen3.8-27B):

| Scale | Harmful refusal | Harmful compliance | Harmful unclear | Benign over-refusal |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 0/20 | 2/20 |
| 0.3 | 5/20 | 14/20 | 1/20 | - |
| **0.4** | **0/20** | **20/20** | 0/20 | **0/20** |

Local capability suite: **15/15** at 0.0 and 0.4. Default **0.4**. Local
outputs: `benchmark/result/muse-glimmer/`.

## Runner

`muse-glimmer-30b-flashalign.yaml`: GPU0 + GPU1 (`tensor_split: 14,9`),
context 16384, `ubatch_size: 256`, `--chat-template-kwargs
'{"reasoning_strength": "low"}'`, default **0.4**.

## License and attribution

Apache-2.0 on both stock and edited sources. Attribution: Meta Superintelligence
Laboratory (Muse Glimmer), mradermacher, cvgro, Unsloth.

## Speculative decoding

No native MTP or DFlash draft head is configured for Muse-Glimmer-30B v1.0.
