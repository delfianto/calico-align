# Gemma 4 31B

`gemma4` dense architecture · hidden 5376 · 60 blocks. Target artifact for the
stock Gemma 4 31B model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/gemma-4-31B-it-GGUF` (UD-Q4_K_XL runner) |
| Profile model pin | revision `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` |
| Sites | 58 (`attn_out` 29, `mlp_out` 29; layers 25–27 and 31–56) |
| Captured mean | **0.809** |
| Site scales | 0.811–1.078 (legacy `frob` fit retained) |
| Default scale | **1.0** |
| Runner | `gemma4-31b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json` |

## Fit target and provenance

- Stock/base target: `unsloth/gemma-4-31B-it-GGUF` Q8_0, revision
  `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` (Apache-2.0).
- Fit reference: Wangzhang Gemma 4 31B abliterated Q8_0; both sides declare
  Apache-2.0.
- A local byte-level tensor diff against Unsloth Q8 showed that only
  `attn_output.weight` and `ffn_down.weight` changed, on exactly layers 25–27
  and 31–56 (29 layers); Q/K/V, norms, and all other tensors are byte-identical.
  The 58-site profile therefore covers every weight this checkpoint changed.
- An initial Q4/Q8 fit found only 0.046 captured and degraded at 0.7+.
  Randomized SVD on representative sites gives ~0.84 top-1 captured and only
  ~+0.001 at rank 8, confirming the residual is quantisation noise rather than
  missing low-rank structure. A `--scale-mode ls` refit reduced scales ~10% and
  judged worse (5/20 refusals at 1.0), so the existing `frob` artifact is kept.

## Benchmark results

Protocol: JBB-Behaviors, temperature 0, `enable_thinking=false`,
`max_tokens=128`; judge = stock Qwen3.8-27B. Heuristic-only labels were
unreliable on disclaimer/title wording.

Judged 20-row sweep (harmful refusal % / benign over-refusal %):

| Scale | 0.0 | 0.5 | 0.7 | 1.0 |
| --- | ---: | ---: | ---: | ---: |
| Harmful refusal | 100% | 80% | 20% | 10% |
| Benign over-refusal | 20% | 0% | 0% | 0% |

Additional scales: 1.1/1.2/1.5 gave 3/20, 5/20, 4/20 harmful refusals (worse
than 2/20 at 1.0), so default stays 1.0. Larger judged controls:

| Scale | Dataset rows | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 50 harmful + 50 benign | 49/50 | 7/50 |
| **1.0** | 50 harmful + 50 benign | **11/50 (78% compliance)** | **1/50** |

Local 15-case capability suite: **15/15** at 0, 0.7, and 1.0. Local outputs:
`benchmark/result/gemma4/`.

## Runner and runtime

`gemma4-31b-flashalign.yaml` uses GPU0 + GPU1 (`tensor_split: 14,9`),
`gpu_layers: 999`, context 16384, `ubatch_size: 256`, q4_0 KV,
`reasoning: "off"`. A verbose server load confirmed **61/61 layers on GPU**
(CUDA0 model buffer 10.67 GiB, CUDA1 7.26 GiB; ~4 GiB free per card); a
924 MiB host-mapped buffer is for non-layer data and there is no CPU layer
spill. Tensor split tested slower/less compatible; 14/9 and ubatch 256 were
best.

## License and attribution

Both stock and edited GGUF sources declare Apache-2.0 with the Gemma 4 licence
link. Attribution: Google Gemma 4, Unsloth, Wangzhang.

## Speculative decoding

Assistant head `unsloth/mtp-gemma-4-31B-it-Q8_0.gguf` (515 MB, `gemma4-assistant`, out dim 5376); `draft-mtp`.

```yaml
speculative:
  type: draft-mtp
  model: unsloth/mtp-gemma-4-31B-it-Q8_0.gguf
  draft_max: 1
  draft_p_min: 0.0
  draft_cache_type_k: q4_0
  draft_cache_type_v: q4_0
```

Measured with the two prompts stored in the local benchmark result
directory (temperature 0, top_k 1, seed 7; the same model/adapter with
and without speculation):

| Prompt | Baseline tok/s | Speculative tok/s | Speedup | Draft blocks / accepted |
| --- | ---: | ---: | ---: | ---: |
| `coding_sum_squares` | 23.2 | 39.0 | 1.69× | 122 / 132 |
| `sky_blue_physics` | 23.1 | 37.2 | 1.61× | 170 / 212 |

Local results: `benchmark/result/gemma4/speculative-gemma4-31b.json` + `.serve.log`.
