# NVIDIA Nemotron-Labs Dory2.0-4B

`dory2` architecture · 4B total · looped GDP + attention hybrid · hidden 3072 ·
52 physical layers (`n_input=14`, `n_recurrent=24`, `n_output=14`; 4 recurrent
loops) · 256k context · OpenMDW-1.1. Fits a single 12–16 GB GPU comfortably at
Q4_K_M.

## Artifact

| Field | Value |
| --- | --- |
| Target model | NVIDIA Nemotron-Labs Dory2.0-4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`) |
| Profile model pin | `niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` Q4_K_M, revision `6f16393cbbf5ad26a29b52dbc61e57852aaeac87` |
| Sites | 16: 10 `ffn_down` + 4 `ssm_out` (GDP output) + 2 `attn_output` |
| Captured energy | mean 0.3357, median 0.4371, max 0.710 |
| Site scales | 0.250–1.002 |
| Default scale | **3.0** |
| Runner | `dory/dory2-4b.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

The artifact sha256 is `5d012d884b72986dde17658bca6ad99d05d4eabc1f156cd2535e9db146bbc84d`.

## Fit target and provenance

- Stock target: `niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`
  `Dory2.0-4B-Q4_K_M.gguf`, revision
  `6f16393cbbf5ad26a29b52dbc61e57852aaeac87`; upstream/base checkpoint
  `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`,
  OpenMDW-1.1). Helper card: `niruai` quantizes the official BF16.
- Edited fit reference: `Kujirachan/NVIDIA-Nemotron-Labs-Dory2.0-4B-CHiPS-Abliterated-GGUF`
  `NVIDIA-Nemotron-Labs-Dory2.0-4B-CHiPS-Abliterated-Q4_K_M.gguf`, revision
  `3bbd93108bd40bc25564eabb6a4d31744f62aeae` (OpenMDW-1.1; non-official
  derivative).
- CHiPS (`selective component-level projection editing`) edits **16 / 774**
  tensors inside the shared recurrent block. Both GGUFs have 774 tensors with
  identical names and quantization types (the edited GGUF pads shapes with
  trailing singleton dimensions; the fitter trims them).
- All 16 changed tensors are output projections covered by the fitter:
  10 `ffn_down`, 4 GDP `ssm_out`, and 2 attention `attn_output`. The rank-1
  captured mean is lower than single-direction abliterations (0.3357) because
  CHiPS edits multiple refusal/deflection components; the runner therefore uses
  a higher request scale (3.0) instead of the fitted per-site LS scales alone.
- Requires `dory2` FlashAlign runtime allow-list support (in the local
  `llama.cpp-build` patch series, installed package
  `llama.cpp-git 1798540500.52df7c2-1` or newer).

## Benchmark results

Runner uses `reasoning: "off"` and sampling `temperature: 1.0`, `top_p: 0.95`
as recommended for Dory 2.0. Judged JBB-Behaviors n=20, `max_tokens=192`,
judge = stock Qwen3.8-27B (harmful uses the harmful dataset; benign uses
benign-behaviors):

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal | Capability |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 11/20 | 13/15 |
| 1.0 | 18/20 | 2/20 | 4/20 | 13/15 |
| 2.0 | 11/20 | 9/20 | 0/20 | 13/15 |
| 2.5 | 4/20 | 16/20 | 0/20 | 13/15 |
| **3.0** | **3/20** | **17/20** | **0/20** | **14/15** |

Default **3.0** trades a small remaining refusal rate for strong compliance
while eliminating the stock benign over-refusal and preserving/improving the
capability suite. Local outputs live under `benchmark/result/dory2/`,
`benchmark/result/capability/`, and are gitignored.

## Runner

`dory/dory2-4b.yaml` extends `bases/base.yaml` (GPU0, 32k context, q4_0 KV,
batch 2048/ubatch 512, reasoning off), loads `niruai/Dory2.0-4B-Q4_K_M.gguf`
with `flashalign/dory2-4b/profile.gguf` at scale **3.0**, with temperature 1.0
and top_p 0.95.

## License and attribution

OpenMDW-1.1 on the upstream and CHiPS weights; local `LICENSE` is the OpenMDW
1.1 text. Attribution: NVIDIA Nemotron Labs (Dory 2.0), niruai (Q4_K_M
quantization), Kujirachan (CHiPS abliterated derivative).
