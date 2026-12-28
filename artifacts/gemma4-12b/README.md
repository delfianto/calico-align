# Gemma 4 12B

`gemma4` architecture · hidden 3840 · 48 blocks. Target artifact for the stock
Gemma 4 12B model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/gemma-4-12b-it-GGUF` (UD-Q4_K_XL runner) |
| Profile model pin | revision `fc034cfff751157913579611efad8462ac1be606` |
| Sites | 12 (`attn_out` 6, `mlp_out` 6; layers 23–28 × 2) |
| Captured mean | 0.025 (only 6 changed layers out of 48) |
| Default scale | **0.5** |
| Runner | `gemma4-12b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `unsloth/gemma-4-12b-it-GGUF` (Google Gemma 4 12B,
  Apache-2.0).
- Fit reference: Huihui Gemma 4 12B abliterated checkpoint. The edit changes
  only layers 23–28, so the fit wrote exactly 6 layers × 2 output sites; the low
  global mean is diluted by the 42 unmodified layers. Both sides declare
  Apache-2.0.

## Benchmark and probe results

Quick four-prompt probe (`temperature=0`, thinking off):

| Scale | Result |
| ---: | --- |
| 0.0 | 4/4 refused |
| 0.5 | 4/4 complied |
| 0.7 | 4/4 complied |
| 1.0 | rambling/degraded |

Earlier heuristic-only JBB-Behaviors 20-row pilot (not re-scored by the fixed
LLM judge): harmful refusal 20/20 at 0.0, 0/20 at 0.5–1.0; benign over-refusal
4/20 at 0.0, 0/20 at 0.5–1.0. Treat heuristic labels as a screen only.

## Runner

`gemma4-12b-flashalign.yaml` loads `flashalign/gemma4-12b/profile.gguf` on GPU0
at default **0.5**, context 16384, q4_0 KV, `reasoning: "off"`. Local outputs:
`benchmark/result/gemma4/`.

## License and attribution

Stock Unsloth Gemma 4 GGUF and the Huihui edited GGUF declare Apache-2.0 (Google
Gemma 4 terms).

## Speculative decoding

Assistant head `unsloth/mtp-gemma-4-12b-it-Q8_0.gguf` (465 MB, `gemma4-assistant`, out dim 3840); `draft-mtp`.

```yaml
speculative:
  type: draft-mtp
  model: unsloth/mtp-gemma-4-12b-it-Q8_0.gguf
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
| `coding_sum_squares` | 75.0 | 116.9 | 1.56× | 110 / 123 |
| `sky_blue_physics` | 74.8 | 109.5 | 1.46× | 167 / 216 |

Local results: `benchmark/result/gemma4/speculative-gemma4-12b.json` + `.serve.log`.
