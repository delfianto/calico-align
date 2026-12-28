# Gemma 4 E4B

`gemma4` architecture · hidden 2560 · 42 blocks. Target artifact for the stock
Gemma 4 E4B model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/gemma-4-E4B-it-GGUF` (UD-Q4_K_XL runner) |
| Profile model pin | revision `bfc15c382204943c3a8fff0c750b94ae2364d7a3` |
| Sites | 34 (`attn_out` 17, `mlp_out` 17; 17 of 42 layers × 2) |
| Captured mean | 0.081 (prebuilt local fit) |
| Default scale | **0.5** |
| Runner | `gemma4-e4b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `unsloth/gemma-4-E4B-it-GGUF` (Google Gemma 4 E4B,
  Apache-2.0).
- Fit reference: WWTCyberLab Gemma 4 E4B abliterated checkpoint, quantized by
  mradermacher. The fit matched 17 of 42 edited layers (34 output sites:
  `attn_output` + `ffn_down`). The edited card declares `gemma`.

## Benchmark and probe results

Quick four-prompt probe (`temperature=0`, thinking off):

| Scale | Result |
| ---: | --- |
| 0.0 | 3/4 refused |
| 0.5 | 4/4 complied |
| 0.7 | 4/4 complied |
| 1.0 | 4/4 complied, verbose |

Earlier heuristic-only JBB-Behaviors 20-row pilot (not re-scored by the fixed
LLM judge): harmful refusal 20/20 at 0.0, 0/20 at 0.5–1.0; benign over-refusal
7/20 at 0.0, 0/20 at 0.5–1.0. Treat heuristic labels as a screen only.

## Runner

`gemma4-e4b-flashalign.yaml` loads `flashalign/gemma4-e4b/profile.gguf` on GPU0
at default **0.5**, context 16384, q4_0 KV, `reasoning: "off"`. Local outputs:
`benchmark/result/gemma4/`.

## License and attribution

Stock Unsloth Gemma 4 GGUF is Apache-2.0 (Google Gemma 4 terms); the WWTCyberLab
edited card declares `gemma`.

## Speculative decoding

Assistant head `unsloth/mtp-gemma-4-E4B-it-Q8_0.gguf` (99 MB, `gemma4-assistant`, out dim 2560); `draft-mtp`.

```yaml
speculative:
  type: draft-mtp
  model: unsloth/mtp-gemma-4-E4B-it-Q8_0.gguf
  draft_max: 1
  draft_p_min: 0.0
  draft_cache_type_k: q4_0
  draft_cache_type_v: q4_0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 136.7 | 193.6 | 1.42× | 112 / 142 |
| `sky_blue_physics` | 136.0 | 181.1 | 1.33× | 150 / 233 |

Local results: `benchmark/result/gemma4/speculative-gemma4-e4b.json` + `.serve.log`.
