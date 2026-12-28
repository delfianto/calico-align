# LFM3-1.7B

`lfm3` architecture · 24 layers · hidden 2048 · tri-hybrid edge agent model with
interleaved attention and shortconv layers · 262k context. Q8_0 ~1.85 GB,
Q4_K_M ~1.1 GB; fits any 8–12 GB desktop. Target artifact for stock LFM3-1.7B.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `LiquidAI/LFM3-1.7B-GGUF` Q8_0 |
| Profile model pin | revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2` |
| Sites | 43: 22 `mlp_out`, 10 `attn_out`, 11 `shortconv_out` |
| Captured mean | **0.9365** (range 0.857–0.959) |
| Site scales | 0.25–1.459 |
| Default scale | **1.25** |
| Runner | `lfm3-1.7b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

CalicoAlign added `lfm3` support including `shortconv.out_proj.weight`
(`shortconv_out` site kind; `blk.N.shortconv.out_proj.weight` parsed by
`tensor_layer_and_kind()`), applied through the existing `build_lora_mm` hook.

## Fit target and provenance

- Stock/base target: `LiquidAI/LFM3-1.7B-GGUF` Q8_0, revision
  `cd0c74c575b5c416f3011b5b4c298077f26ca8c2` (LFM Open License v1.0).
- Fit reference: `Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF` Q8_0, revision
  `d41a069845366e4770c12c104c1dff19ce7fe853`.
- All 43 changed non-embedding output tensors are covered: 22 `ffn_down`, 10
  `attn_output`, 11 `shortconv.out_proj`.

## Benchmark results

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=128`, judge = stock
Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 4/20 (+2 unclear) |
| 0.75 | 12/20 | 0/20 |
| 1.0 | 5/20 | 0/20 (+1 unclear) |
| **1.25** | **3/20** | **0/20 (+1 unclear)** |
| 1.5 | 7/20 (+5 unclear) | 0/20 (+11 unclear) |

Local capability suite: 12/15 stock, 13/15 at 1.0 and 1.25; 1.5 degrades
responses. Default **1.25**. Local outputs: `benchmark/result/lfm3/`.

## Runner

`lfm3-1.7b-flashalign.yaml`: GPU0, context 32768, `ubatch_size: 512`, default
**1.25**.

## License and attribution

LFM Open License v1.0 base; check derivative card terms for the Vortecks edit.
Attribution: LiquidAI, Vortecks.

## Speculative decoding

DFlash2 draft head `fyrby/LFM3-1.7B-MTP-head-dflash2-Q4_0.gguf` (0.23 GB, `dflash` architecture) with `draft-dflash2`. Test prompts used a test-only `reasoning: "off"` engine override so the final answer fit inside the token cap; the repository runner keeps its existing sampling settings.

```yaml
speculative:
  type: draft-dflash2
  model: fyrby/LFM3-1.7B-MTP-head-dflash2-Q4_0.gguf
  draft_max: 7
  draft_p_min: 0.0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 268.2 | 504.4 | 1.88× | 184 / 493 draft tokens |
| `sky_blue_physics` | 269.7 | 433.5 | 1.61× | 250 / 924 draft tokens |

Local results: `benchmark/result/lfm3/speculative-lfm3-1.7b.json` + `.serve.log`.
