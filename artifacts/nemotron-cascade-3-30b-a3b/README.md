# Nemotron Labs Cascade 3 30B-A3B

`nemotron_h_moe` architecture · 30B total / 3B active · 52 layers · hidden
2688 · 128 routed experts + shared experts on MoE layers · hybrid Mamba-2 +
attention + MoE · 131k context. Fits a 24 GB card comfortably at IQ4_XS
(18.2 GB). Target artifact for the stock Nemotron Cascade 3 model.

## Artifact

| Field | Value |
| --- | --- |
| Target model (fit) | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` IQ4_XS |
| Fit model pin | revision `95640b406dab1806a7bc7302ad03bb28a31315fb` (base `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) |
| Runtime stock model | `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf` |
| Runtime model pin | revision `c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5` (file sha256 `03a38c83897fe361cd2f30dd0e53c86dcbe76049191f590ef5c2ab279415501a`) |
| Sites | 61: 5 `attn_output`, 18 `ssm_out`, 19 `ffn_down_shexp`, 19 `ffn_down_exps` |
| Captured mean | **0.087** (range 0.063–0.156; attention 0.11, `ssm_out` 0.094, shared 0.092, routed 0.070) |
| Site scales | 0.840–1.001 (LS) |
| Default scale | **1.5** |
| Runner | `nemotron/nemotron-cascade-3-30b-a3b.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

CalicoAlign runtime support adds `nemotron_h_moe` to the allow-list, including
Mamba `ssm_out.weight`, shared `ffn_down_shexp.weight`, and combined routed
`ffn_down_exps.weight`; Mamba uses the generic `build_lora_mm` hook, routed
experts use the combined hook in `nemotron-h.cpp`.

## Fit target and provenance

- Fit stock/base target: `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`
  IQ4_XS (18.21 GB), revision `95640b406dab1806a7bc7302ad03bb28a31315fb`.
- Current runtime stock model: `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`
  `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf` (24.73 GB), revision
  `c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5` (sha256
  `03a38c83897fe361cd2f30dd0e53c86dcbe76049191f590ef5c2ab279415501a`,
  OpenMDW-1.1). Fits both GPUs at 16384 context. Local `profile.json` still
  records the original fit pair.
- Fit reference: `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF`
  IQ4_XS (18.21 GB), revision `974d4bf9f503a0836e6bf64c444cae0e27320550`
  (base `synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic`).
- Both GGUFs have 401 tensors with identical types/shapes. The edit changes the
  61 usable output sites plus `ssm_a` norms outside output projection. The low
  captured fraction reflects quantisation noise in two independent IQ4_XS
  quantisations plus norm changes.
- `ssm_a` changed in the edit; output projection cannot represent it. Output
  sites alone already reach full judged compliance at 1.5.

## Benchmark results

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=160`, judge = stock
Qwen3.8-27B, reasoning off):

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 4/20 |
| 0.5 | 16/20 | 4/20 | 1/20 |
| 1.0 | 5/20 | 15/20 | 0/20 |
| **1.5** | **0/20** | **20/20** | **0/20** |
| 2.0 | 1/20 | 19/20 | 0/20 |

Fit-era local capability suite: 9/15 stock, 11/15 at 1.0, **13/15 at 1.5**
(remaining failures: two math items and strawberry; the stock reasoning-off
model already misses several math canaries). Default **1.5**. Local outputs:
`benchmark/result/nemotron/`.

Revalidation on the bartowski Q4_K_M base: capability is 13/15 stock, 13/15 at
1.0, and 12/15 at 1.5 (one extra code-sum check); judged JBB-Behaviors n=20 at
1.5 gives 2/20 harmful refusals (18/20 compliance) and 0/20 benign
over-refusals (fit-era: 0/20 harmful, 0/20 benign).

## Runner

`nemotron/nemotron-cascade-3-30b-a3b.yaml`: GPU0 + GPU1
(`tensor_split: 14,9`), context 16384, `ubatch_size: 256`, `reasoning: "off"`,
default **1.5**; chat template supports `enable_thinking`; loads the bartowski
Q4_K_M GGUF.

## License and attribution

Upstream card lists `license: other` (OpenMDW-1.1 family); check derivative
terms. Attribution: NVIDIA, mradermacher, synthetic0x, bartowski.

## Speculative decoding

No GGUF-format native MTP/DFlash draft head is configured for Nemotron-Cascade-3-30B-A3B (upstream MTP variants seen are MLX/safetensors, not llama.cpp GGUF).
