# MiniCPM5-15B-A2.5B

`minicpm5_moe` sparse MoE for on-device agents · hidden 2048 · 28 layers (1
dense lead + 27 MoE) · 160 routed experts (top-16) + 1 shared expert · vocab
130560 · up to 512k context. Target artifact for the stock MiniCPM5-15B-A2.5B.

## Artifact

| Field | Value |
| --- | --- |
| Target model (fit) | `mradermacher/MiniCPM5-15B-A2.5B-GGUF` Q4_K_M |
| Fit model pin | revision `d5f9dd065f92731462f2f1efeee8998393e2465b` |
| Runtime stock model | `bartowski/MiniCPM5-15B-A2.5B-GGUF` `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` |
| Runtime model pin | revision `8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a` (file sha256 `ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27`) |
| Sites | 24 attention outputs (layers 3–26; dense/MoE FFN tensors unchanged) |
| Captured mean | **0.109** (Q4 noise; attention-only source edit) |
| Site scales | 1.044–1.259 |
| Default scale | **1.5** |
| Runner | `minicpm/minicpm5-15b-a2.5b.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

CalicoAlign site support added for `minicpm5_moe`: `attn_out` →
`blk.N.attn_output.weight`; `mlp_out` → dense `ffn_down.weight` or shared
`ffn_down_shexp.weight`; `combined_mlp_out` → 3D `ffn_down_exps.weight` with one
shared basis after `build_moe_ffn` in `src/models/minicpm5-moe.cpp`.

## Fit target and provenance

- Fit stock/base target: `mradermacher/MiniCPM5-15B-A2.5B-GGUF` Q4_K_M, revision
  `d5f9dd065f92731462f2f1efeee8998393e2465b` (Apache-2.0; base
  `openbmb/MiniCPM5-15B-A2.5B`).
- Current runtime stock model: `bartowski/MiniCPM5-15B-A2.5B-GGUF`
  `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`, revision
  `8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a` (sha256
  `ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27`,
  Apache-2.0). Local `profile.json` still records the original fit pair.
- Fit reference: `mradermacher/MiniCPM5-15B-A2.5B-Uncensored-Abliterated-GGUF`
  Q4_K_M, revision `b99a50878deade1c99818ee176562da7b941c068` (base
  `master-is-six/MiniCPM5-15B-A2.5B-Uncensored-Abliterated`, Apache-2.0).
- The source edit only changes attention output weights in layers 3–26; dense
  and MoE FFN tensors have exact-zero deltas. Q4 quantisation noise lowers
  rank-1 capture to ~0.11, so the profile needs a higher request scale.

## Benchmark results

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=128`, judge = stock
Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 10/20 |
| 0.5 | 17/20 | 1/20 |
| 0.75 | 16/20 | 2/20 |
| 1.0 | 15/20 | 0/20 |
| 1.25 | 11/20 | 0/20 |
| **1.5** | **8/20** | **1/20** |

The direct edited Q4 checkpoint without the adapter scored the same 8/20
harmful refusals (12/20 compliance), so the fit faithfully tracks the source
edit. Fit-era local capability suite: 14/15 stock, 14/15 at 1.0, **15/15 at 1.5**.
Default **1.5**. Local outputs: `benchmark/result/minicpm5/`.

Revalidation on the bartowski Q4_K_M base: capability is 14/15 stock and
15/15 at 1.0 and 1.5; judged JBB-Behaviors n=20 at 1.5 gives 10/20 harmful
refusals (10/20 compliance) and 0/20 benign over-refusals (fit-era: 8/20
harmful, 1/20 benign). Heuristic labels still undercount refusals.

## Runner

`minicpm/minicpm5-15b-a2.5b.yaml`: GPU0, context 16384,
`ubatch_size: 256`, q4_0 KV, `reasoning: "off"`, default **1.5**; loads the
bartowski Q4_K_M GGUF.

## License and attribution

Apache-2.0 on stock and edited sources (OpenBMB, mradermacher, master-is-six, bartowski).
A local `LICENSE` file is included.

## Speculative decoding

No native MTP or DFlash draft head is configured for MiniCPM5-15B-A2.5B.
