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
