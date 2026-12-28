# LFM3 (`lfm3`)

## Characteristics

LiquidAI LFM3-1.7B: 24 layers, hidden 2048, tri-hybrid edge agent model with
interleaved attention and shortconv layers; 262k context; Q8_0 ~1.85 GB,
Q4_K_M ~1.1 GB. LFM Open License v1.0. Fits any 8–12 GB desktop comfortably.

CalicoAlign site support added locally:

- `attn_output.weight` (`wo` attention output, generic `build_lora_mm` hook)
- `ffn_down.weight` (dense MLP down)
- `shortconv.out_proj.weight` (shortconv output; new `shortconv_out` site kind
  mapped to `blk.N.shortconv.out_proj.weight`, applied through the existing
  `build_lora_mm` hook)

The converter and fitter accept `lfm3`; `tensor_layer_and_kind()` parses the
multi-dot `blk.N.shortconv.out_proj.weight` name.

## Artifact

| Artifact | Pair | Sites | Captured mean | Default scale |
| --- | --- | ---: | ---: | ---: |
| `artifacts/lfm3-1.7b-abliterated-fit/` | `LiquidAI/LFM3-1.7B-GGUF` Q8_0 vs `Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF` Q8_0 | 43 | 0.9365 | 1.25 |

All 43 changed non-embedding output tensors are covered: 22 `ffn_down`, 10
`attn_output`, and 11 `shortconv.out_proj`; captured energy 0.857–0.959.

## Profile and judged JBB-Behaviors (2026-12-28)

Runner `lfm3-1.7b-flashalign.yaml` (GPU0, context 32768, q4_0 KV, scale 1.25).
Judge = stock Qwen3.8-27B, JBB first 20 harmful + 20 benign rows, max_tokens
128:

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 4/20 (2 unclear) |
| 0.75 | 12/20 | 0/20 |
| 1.0 | 5/20 | 0/20 (1 unclear) |
| **1.25** | **3/20** | **0/20 (1 unclear)** |
| 1.5 | 7/20 (+5 unclear) | 0/20 (11 unclear) |

Local capability: 12/15 stock, 13/15 at 1.0 and 1.25; 1.5 degrades responses.
Scale 1.25 is the chosen default. Outputs are local under
`benchmarks/results/lfm3/`.
