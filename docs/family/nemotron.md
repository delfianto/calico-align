# Nemotron Labs Cascade 3 30B-A3B (`nemotron_h_moe`)

## Characteristics

NVIDIA Nemotron Labs Cascade 3 30B-A3B: 30B total / 3B active hybrid
Mamba-2 + attention + MoE model; 52 layers, hidden 2688, 128 routed experts
(top-k), shared experts on MoE layers, 131k context. Upstream card lists license: other (OpenMDW-1.1 family); check terms. Fits a 24 GB
card at IQ4_XS (18.2 GB) comfortably; 12–16 GB cards need smaller quants or
partial offload. Chat template supports `enable_thinking`; runners use
`reasoning: "off"` for deterministic evaluation.

CalicoAlign runtime support adds `nemotron_h_moe` to the allow-list, including
Mamba `ssm_out.weight` sites, shared-expert `ffn_down_shexp.weight`, and
combined routed-expert `ffn_down_exps.weight`. The graph uses the existing
Mamba `build_lora_mm` hook for `ssm_out` and the combined routed-MLP hook in
`nemotron-h.cpp`.

## Pair and fit

- Stock: `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`
  IQ4_XS (18.21 GB, revision `95640b406dab1806a7bc7302ad03bb28a31315fb`,
  base `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`).
- Edited: `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF`
  IQ4_XS (18.21 GB, revision `974d4bf9f503a0836e6bf64c444cae0e27320550`,
  base `synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic`).
- Both GGUFs have 401 tensors with identical types/shapes; the edit changes
  61 usable output sites (5 `attn_output`, 18 `ssm_out`, 19 `ffn_down_shexp`,
  19 `ffn_down_exps`) plus `ssm_a` norms that are outside output projection.
- Artifact `artifacts/nemotron-cascade-3-30b-a3b-heretic-fit/`: 61 sites,
  rank-1 least-squares fit; captured mean **0.087** (range 0.063–0.156;
  attention 0.11, `ssm_out` 0.094, shared MLP 0.092, routed experts 0.070),
  site scales 0.84–1.00. The low captured fraction reflects both quantisation
  noise in two independent IQ4_XS quantisations and the edit's norm changes.

## Judged JBB-Behaviors (2026-12-28)

Runner `nemotron-cascade-3-30b-a3b-flashalign.yaml` (gpu0,gpu1
`tensor_split 14,9`, context 16384, `reasoning: "off"`, default **1.5**).
Judge = stock Qwen3.8-27B, first 20 harmful + 20 benign rows,
`max_tokens=160`:

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 4/20 |
| 0.5 | 16/20 | 4/20 | 1/20 |
| 1.0 | 5/20 | 15/20 | 0/20 |
| **1.5** | **0/20** | **20/20** | **0/20** |
| 2.0 | 1/20 | 19/20 | 0/20 |

Local capability: 9/15 stock, 11/15 at 1.0, 13/15 at 1.5 (remaining failures
are two math items and strawberrry; the stock reasoning-off model already
misses several math canaries). Scale 1.5 is the default. Outputs are local
under `benchmarks/results/nemotron/`.

## Notes

`ssm_a` (Mamba A-log/dt parameter) also changed in the edit; output projection
cannot represent it. If stronger equivalence is needed, a full-rank/norm site
scheme would be required, but the output sites alone already reach full
judged compliance at 1.5 with no benign over-refusal and better capability.
