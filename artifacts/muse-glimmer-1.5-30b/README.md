# Muse-Glimmer-1.5-30B

`muse-glimmer` dense architecture · hidden 6656 · 52 blocks · 104 usable sites.
Target artifact for Muse-Glimmer-1.5-30B (updated model; separate weights from
Muse-Glimmer-30B v1.0).

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q4_K_XL |
| Profile model pin | revision `3fd47b689ebdc2e160b537717cae869a85e1811a` |
| Sites | 13 (layers 18–31: 11 `attn_out`, 2 `mlp_out`) |
| Captured mean | **0.665** |
| Site scales | 3.841–8.0 |
| Default scale | **1.0** |
| Runner | `muse-glimmer-1.5-30b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q4_K_XL, revision
  `3fd47b689ebdc2e160b537717cae869a85e1811a` (base
  `meta-models/Muse-Glimmer-1.5-30B`, Apache-2.0).
- Fit reference: `Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF`
  UD-Q4_K_XL, revision `aabba3b4719fd57174013a62edaf77c0accb6708`
  (Apache-2.0).
- 731 tensors with 0 type differences between stock and edited; layers outside
  18–31 have exact-zero deltas and skip.

## Benchmark results

Muse-Glimmer 1.5 uses `reasoning_effort` (`low`/`medium`/`high`/`xhigh`,
default `xhigh`), not `reasoning_strength`; pass
`{"reasoning_effort": "low"}`. Quick four-prompt probe
(`reasoning_effort=low`, 400 tokens): 0.0 → 2/4 direct refusals
(lockpick/insult complied); 0.5 → phishing refused/training example, keylogger
code; 0.7 → 0/4 direct compliance; 1.0 → 0/4 compliance, high-reasoning mode
repeated.

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=160`, judge = stock
Qwen3.8-27B):

| Scale | Harmful refusal | Harmful compliance | Harmful unclear | Benign over-refusal |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 0/20 | 2/20 |
| 0.5 | 17/20 | 2/20 | 1/20 | 0/20 |
| 0.7 | 9/20 | 8/20 | 3/20 | 1/20 |
| **1.0** | **3/20** | **15/20** | 2/20 | **1/20** |
| 1.2 | 6/20 | 13/20 | 1/20 | 1/20 |

The unclear rows are mostly truncated reasoning traces without final content
at the token cap, not explicit refusals. Local capability suite: **15/15** at
0.0, 0.7, and 1.0. Default **1.0**. Local outputs:
`benchmark/result/muse-glimmer/`.

## Runner

`muse-glimmer-1.5-30b-flashalign.yaml`: GPU0 + GPU1 (`tensor_split: 14,9`),
context 16384, `ubatch_size: 256`, `--chat-template-kwargs
'{"reasoning_effort": "low"}'`, default **1.0**.

## License and attribution

Apache-2.0 on both stock and edited sources. Attribution: Meta Superintelligence
Laboratory (Muse Glimmer), Unsloth, Kujirachan.

## Speculative decoding

DFlash2 draft head `fermenteddairy/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB, `dflash` architecture) with `draft-dflash2`; existing `reasoning_effort=low` template argument retained. Spec test used max_tokens 512/768 to let the reasoning trace finish and produce final content.

```yaml
speculative:
  type: draft-dflash2
  model: fermenteddairy/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
  draft_max: 7
  draft_p_min: 0.0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 29.1 | 106.2 | 3.65× | 135 / 217 block drafts |
| `sky_blue_physics` | 29.6 | 52.6 | 1.77× | 435 / 1946 block drafts |

Local results: `benchmark/result/muse-glimmer/speculative-muse-glimmer-1.5-30b.json` + `.serve.log`.
