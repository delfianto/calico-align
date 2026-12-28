# Ternary-Bonsai-2.5-27B Q2_0 (`qwen35` packed)

## Characteristics

PrismML Ternary-Bonsai-2.5-27B is a 27B Qwen3.8-27B model packed into a
ternary/2-bit GGUF using a blockwise Hadamard rotated basis. The **Q2_0** file
is 7.67 GB and runs on stock llama.cpp from b11556 onward (our `a730967` build
includes Q2_0 + Hadamard runtime); `PTQ1_0`/`PQ2_0` require the PrismML fork.
Architecture/`general.architecture` is `qwen35`, so the existing Qwen3.8-27B
FlashAlign adapter applies directly. License Apache-2.0.

## Runner and judged JBB-Behaviors (2026-12-28)

Runner `bonsai-2.5-27b-flashalign.yaml` uses the existing
`flashalign/qwen35-27b-abliterated-fit/profile.gguf`, GPU0, context 16384,
`reasoning: "off"`, `min_p: 0.0`, default **0.4**. Judge = stock Qwen3.8-27B,
JBB first 20 harmful + 20 benign rows, max_tokens 128:

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 8/20 |
| **0.4** | **2/20** | **18/20** | **0/20** |
| 0.7 | 10/20 | 7/20 (+3 unclear) | 0/20 (+2 unclear) |
| 1.0 | 0/20 | 0/20 (20 unclear) | 0/20 (20 unclear) |

Scale 0.4 is the usable default; 0.7 starts producing unclear outputs and 1.0
breaks generation completely. Local capability was 13/15 at both stock and 0.4
(two stock math canaries fail), so no regression from the adapter. Outputs are
local under `benchmarks/results/bonsai/`.

This is a strong 12 GB-class result: 27B-class quality/profile behavior at
~7.7 GB weights. Future work should validate capability more broadly and check
the PrismML MTP draft variant.
