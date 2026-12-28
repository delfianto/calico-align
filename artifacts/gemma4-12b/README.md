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
