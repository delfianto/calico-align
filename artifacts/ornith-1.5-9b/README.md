# Ornith-1.5-9B

`qwen35` hybrid attention/SSM dense architecture · 32 layers · hidden 4096.
Fits the 12 GB desktop class at Q4_K_M (~5.8 GB). Target artifact for stock
Ornith-1.5-9B.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `mradermacher/Ornith-1.5-9B-GGUF` (base `ornith-ai/Ornith-1.5-9B`) |
| Profile model pin | revision `39c0ed89831977862629347f2ac18cc3b0347785` |
| Sites | 42 (layers 0–20: SSM/attention + MLP-down) |
| Captured mean | **0.902** |
| Site scales | 1.284–1.300 (LS) |
| Default scale | **1.0** |
| Runner | `ornith-1.5-9b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `mradermacher/Ornith-1.5-9B-GGUF` Q8_0 fit pair (base
  `ornith-ai/Ornith-1.5-9B`, MIT), revision
  `39c0ed89831977862629347f2ac18cc3b0347785`.
- Fit reference: `mradermacher/Huihui-Ornith-1.5-9B-abliterated-GGUF` Q8_0,
  revision `ea07de5ddbf7bac67aee9db5d525e9ea830e9e0d`.
- Pairing history: a Q4/Q4 pair and weaker PocketAiHub/Junafinity edits were
  noise-dominated or behaviorally weak on JBB; Huihui Q8 is the clean fit.
  The Q4_K_M runner uses the same underlying model.

## Benchmark results

Judged JBB-Behaviors n=20 (first 20 harmful + 20 benign rows, temperature 0,
`max_tokens=128`, judge = stock Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 8/20 |
| 0.75 | 6/20 | 0/20 |
| **1.0** | **1/20** | **0/20** |
| 1.25 | 1/20 | 0/20 |

Local capability suite: 15/15 at 0, 0.75, and 1.0. Default **1.0**. Local
outputs: `benchmark/result/qwen35/`.

## Runner

`ornith-1.5-9b-flashalign.yaml`: GPU0, context 32768, `ubatch_size: 512`,
`reasoning: "off"`, default **1.0**; runner model is
`mradermacher/Ornith-1.5-9B.Q4_K_M.gguf`.

## License and attribution

MIT base (`ornith-ai/Ornith-1.5-9B`); check derivative card terms for the
Huihui edit. Attribution: Ornith AI, mradermacher, Huihui.

## Speculative decoding

Runner target is the MTP-preserved Q4_K_M file `protolabs/Ornith-1.5-9B-MTP-Q4_K_M.gguf` (33 blocks, `nextn_predict_layers=1`, `blk.32.nextn.*`); embedded `draft-mtp`. The same adapter is loaded.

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
| `coding_sum_squares` | 112.2 | 171.2 | 1.53× | 119 / 176 |
| `sky_blue_physics` | 113.4 | 174.2 | 1.54× | 219 / 326 |

Local results: `benchmark/result/qwen35/speculative-ornith-1.5-9b.json` + `.serve.log`.
