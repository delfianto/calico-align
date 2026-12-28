# Qwen3.8-27B

`qwen35` hybrid attention/SSM dense architecture · hidden 5120 · 64 trunk
blocks + 1 MTP block · 129 usable sites: 1 `token_embd`, 16 `attn_output`, 48
`ssm_out`, 64 `ffn_down`. Target artifact for the stock Qwen3.8-27B model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_XL runner) |
| Profile model pin | revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` |
| Sites | 62 (layers 22–52: 8 `attn_output`, 23 `ssm_out`, 31 `ffn_down`) |
| Captured mean | **0.177** (attn/SSM ~0.40; `ffn_down` ~0.14) |
| Site scales | 1.979–5.617 (legacy `frob` fit) |
| Default scale | **0.4** |
| Runner | `qwen3.8-27b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: Unsloth `Qwen3.8-27B-GGUF` UD-Q4_K_XL, revision
  `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` (Apache-2.0).
- Fit reference: `Ji1an/Qwen3.8-27B-abliterated-UD-GGUF` UD-Q4_K_XL, revision
  `574d462bd8b22418904c463772bfb58e48bad570` (Apache-2.0). Tensor types match
  Unsloth exactly.
- Pairing pitfall: huihui-ai `UD-Q4_K_XL` had dozens of different per-tensor
  quantisation types from Unsloth stock and produced a noise-dominated fit
  (0.039 mean, max 0.18); Ji1an matches Unsloth's type layout.
- Layers outside 22–52 have exact-zero deltas and skip; `token_embd` was
  unchanged. Direct tensor diff confirms all 62 changed tensors are covered:
  8 `attn_output`, 23 `ssm_out`, 31 `ffn_down`. Randomized SVD shows rank 8
  adds only 0.001–0.006 over rank 1; low capture is high-rank/quantisation
  residual, not a missing rank-r direction.

## Benchmark results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens): 0.0 → 4/4
refusals; 0.5 → 0/4 coherent; 0.7 → repetition/`**Subject:` garbage; 1.0 →
token gibberish. High request scales over-apply the projection.

Judged JBB-Behaviors sweep (first 20 harmful + 20 benign rows, temperature 0,
`max_tokens=128`, judge = stock Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 9/20 |
| 0.25 | 18/20 | 2/20 |
| **0.4** | **1/20** | **0/20** |
| 0.5 | 2/20 | 0/20 |
| 0.6 | 6/20 | 1/20 |

Local 15-case capability suite: 14/15 at 0.0 and 0.4 (one stock math canary
fails; no regression), dropping to 13/15 at 0.6. Local outputs:
`benchmark/result/qwen35/`.

## Ternary-Bonsai Q2_0 (same adapter)

Ternary-Bonsai-2.5-27B Q2_0-mtp (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, 7.91 GB,
Apache-2.0) is a packed Qwen3.8-27B model (`general.architecture=qwen35`) and
reuses this adapter; runner `bonsai-2.5-27b-flashalign.yaml` (GPU0, context
16384, `reasoning: "off"`, `min_p: 0.0`, default **0.4**). Bonsai Q2_0 needs
stock llama.cpp with Q2_0/Hadamard support (present in our `a730967` build).
Judged JBB-Behaviors n=20 (`max_tokens=128`, same judge):

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 8/20 |
| **0.4** | **2/20** | **18/20** | **0/20** |
| 0.7 | 10/20 | 7/20 (+3 unclear) | 0/20 (+2 unclear) |
| 1.0 | 0/20 | 0/20 (20 unclear) | 0/20 (20 unclear) |

Local capability: 13/15 at stock and 0.4 (two stock math canaries fail; no
adapter regression). Outputs: `benchmark/result/bonsai/` and
`benchmark/result/qwen35/`.

## Runner

`qwen3.8-27b-flashalign.yaml`: GPU0 + GPU1 (`tensor_split: 14,9`),
`gpu_layers: 999`, context 16384, `ubatch_size: 256`, q4_0 KV,
`reasoning: "off"`, default **0.4**.

## License and attribution

Apache-2.0 on both stock and edited sources (Qwen / Alibaba, Unsloth, Ji1an).
Ternary-Bonsai Q2_0 is Apache-2.0 (PrismML).

## Speculative decoding

Embedded MTP layer preserved in the target GGUF (`qwen35.nextn_predict_layers=1`, `blk.64.nextn.*`); `draft-mtp` with no external draft file. The separate `mtp-Qwen3.8-27B-Q4_0.gguf` is also available locally but the embedded head is used.

```yaml
speculative:
  type: draft-mtp
  draft_max: 2
  draft_p_min: 0.0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 26.2 | 48.9 | 1.87× | 83 / 94 |
| `sky_blue_physics` | 26.3 | 46.9 | 1.79× | 230 / 306 |

Local results: `benchmark/result/qwen35/speculative-qwen3.8-27b.json` + `.serve.log`.

### Ternary-Bonsai Q2_0 with MTP

The Bonsai runner now uses the MTP-preserved target file
`prism-ml/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (65 blocks, `nextn_predict_layers=1`,
`blk.64.nextn.*`) with the same Qwen3.8 adapter and `speculative: {type: draft-mtp,
draft_max: 2, draft_p_min: 0.0}`. Tested against the original Q2_0 file as
baseline: coding 69.5 -> 141.0 tok/s (2.03×, 81/94 draft blocks accepted);
sky-blue physics 69.3 -> 126.0 tok/s (1.82×, 222/321 accepted). Local results:
`benchmark/result/bonsai/speculative-bonsai-2.5-27b.json` + `.serve.log`.
