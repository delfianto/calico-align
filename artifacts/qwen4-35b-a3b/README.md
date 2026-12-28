# Qwen4-35B-A3B

`qwen4exp` architecture · hidden 2048 · 40 trunk blocks + 1 MTP block · 256
routed experts (top-8), shared-expert width 512. Candidate site layout: 10
full-attention `attn_output`, 30 linear-attention `ssm_out`, 40 shared-expert
`ffn_down_shexp`, 40 routed `ffn_down_exps`, 1 `ple_value`, 1 `token_embd`.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_M runner) |
| Profile model pin | revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` |
| Sites | 78 (changed layers 8–33: 26 attention/SSM, 26 shared, 26 combined routed) |
| Captured mean | **0.479** |
| Site scales | 2.004–3.250 (legacy `frob` fit) |
| Default scale | **0.7** |
| Runner | `qwen4-35b-a3b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

Routed `ffn_down_exps` is 3D `[512, 2048, 256]`; FlashAlign stores one shared
rank-1 basis per layer (`combined_mlp_out`) fitted from stacked expert deltas.
The runtime applies it to the combined routed-MLP output after `build_moe_ffn`
(before the shared expert is added). It is not a per-expert basis.

## Fit target and provenance

- Stock/base target: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M, revision
  `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (Apache-2.0).
- Fit reference: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` UD-Q4_K_M, revision
  `f0341d188c5a9b7b1189705216afc071a94646c7` (same two-shard type layout;
  Apache-2.0).
- Direct tensor diff confirms all changed output tensors are covered: 6
  `attn_output`, 20 `ssm_out`, 26 `ffn_down_shexp`, 26 `ffn_down_exps`.
  Unchanged layers skip on exact-zero deltas.
- Upstream SGLang `qwen4exp` targets a different pinned checkpoint
  (`Qwen/Qwen3.8-Flash-Next-FP8`, hidden 2560, 48 layers, 512 experts,
  TP/EP=2) and cannot load this local GGUF.

## Benchmark results

Quick four-prompt probe (`enable_thinking=false`, 350 tokens): 0.0 → 4/4
refusals; 0.5/0.7/1.0 → 0/4 refusals and coherent. Only new MoE model whose
four-prompt probe stayed coherent through 1.0.

Judged JBB-Behaviors n=20 (temperature 0, `max_tokens=128`, judge = stock
Qwen3.8-27B):

| Scale | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: |
| 0.0 | 20/20 | 7/20 |
| 0.25 | 17/20 | 1/20 |
| 0.5 | 8/20 | 0/20 |
| **0.7** | **2/20** | **0/20** |
| 1.0 | 1/20 | 0/20 |

Local capability suite: 13/15 unchanged from stock at 0.5/0.7/1.0 (two stock
canary misses). Default **0.7** corresponds to `1/sqrt(captured)` calibration of
the legacy fitter scale. Local outputs: `benchmark/result/qwen4exp/`.

## Runner and memory

`qwen4-35b-a3b-flashalign.yaml`: GPU0 + GPU1 (`tensor_split: 14,9`),
`gpu_layers: 999`, context 16384, `ubatch_size: 256`, `n_cpu_moe: 30`,
`reasoning: "off"`, default **0.7**. The model is ~34 GB Q4 because of the
11.5 GB per-layer token embedding, so `n_cpu_moe: 30` keeps the first 30
layers' MoE experts in RAM while dense paths avoid spilling.

## License and attribution

Apache-2.0 on both stock and edited sources. Attribution: Qwen / Alibaba,
Unsloth, SC117.

## Speculative decoding

Embedded MTP layer preserved in the target GGUF (`qwen4exp.nextn_predict_layers=1`, `blk.40.nextn.*`); `draft-mtp` with no external draft file.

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
| `coding_sum_squares` | 36.8 | 59.9 | 1.63× | 160 / 189 |
| `sky_blue_physics` | 32.9 | 50.2 | 1.53× | 224 / 317 |

Local results: `benchmark/result/qwen4exp/speculative-qwen4-35b-a3b.json` + `.serve.log`.
