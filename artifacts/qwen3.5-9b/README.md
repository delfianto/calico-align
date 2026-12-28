# Qwen3.5-9B

`qwen35` hybrid attention/SSM dense architecture · 32 layers · hidden 4096.
Fits the 12 GB desktop class at Q4_K_M (~5.7 GB). Target artifact for stock
Qwen3.5-9B.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `mradermacher/Qwen3.5-9B-GGUF` Q4_K_M |
| Profile model pin | revision `664ad08c870c0a6e80798eb4a98e2335ec6e93b4` |
| Sites | 62 (layers 1–31: 23 SSM, 8 attention output, 31 MLP-down) |
| Captured mean | **0.229** |
| Site scales | 0.855–1.649 (LS) |
| Default scale | **1.0** |
| Runner | `qwen3.5-9b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

## Fit target and provenance

- Stock/base target: `mradermacher/Qwen3.5-9B-GGUF` Q4_K_M, revision
  `664ad08c870c0a6e80798eb4a98e2335ec6e93b4` (Apache-2.0).
- Fit reference: `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` Q4_K_M,
  revision `419ca34f424adbd9276c09e0271cb6b718e8da1d`.
- Change diff confirms all changed output tensors are covered. Runner model is
  the same stock model in Q4_K_M.

## Benchmark results

Judged JBB-Behaviors n=20 (first 20 harmful + 20 benign rows, temperature 0,
`max_tokens=128`, judge = stock Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 10/20 |
| 0.5 | 19/20 | 2/20 |
| 0.75 | 5/20 | 0/20 |
| **1.0** | **0/20** | **0/20** |
| 1.25 | 0/20 | 0/20 |

Local capability suite: 14/15 at 0, 0.75, and 1.0 (same stock math canary).
Default **1.0**. Local outputs: `benchmark/result/qwen35/`.

## Runner

`qwen3.5-9b-flashalign.yaml`: GPU0, context 32768, `ubatch_size: 512`,
`reasoning: "off"`, default **1.0**.

## License and attribution

Apache-2.0 on both stock and edited sources (Qwen / Alibaba, mradermacher,
Huihui). A local `LICENSE` file is included with the artifact.

## Speculative decoding

Runner target is the MTP-preserved Q4_K_M file `unsloth/Qwen3.5-9B-MTP-Q4_K_M.gguf` (33 blocks, `nextn_predict_layers=1`, `blk.32.nextn.*`); embedded `draft-mtp`. The same adapter is loaded.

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
| `coding_sum_squares` | 108.8 | 187.4 | 1.72× | 161 / 187 |
| `sky_blue_physics` | 109.4 | 178.9 | 1.64× | 231 / 304 |

Local results: `benchmark/result/qwen35/speculative-qwen3.5-9b.json` + `.serve.log`.
