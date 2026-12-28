# Gemma 4 26B-A4B

`gemma4` MoE architecture · hidden 2816 · 30 layers · 128 routed experts.
Target artifact for the stock Gemma 4 26B-A4B model.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `unsloth/gemma-4-26B-A4B-it-GGUF` (UD-Q4_K_XL runner) |
| Profile model pin | revision `c099eb48e663fd284577b04978a94ffccb261841` |
| Sites | 90: 30 `attn_out`, 30 shared `mlp_out`, 30 combined routed `ffn_down_exps` |
| Captured mean | **0.911** (range 0.869–0.970; expert shared direction ~0.88–0.93/layer) |
| Site scales | 0.424–1.001 (`--scale-mode ls`) |
| Default scale | **1.2** |
| Runner | `gemma4-26b-a4b-flashalign.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

The routed-expert site stores one shared rank-1 basis per layer and applies it
to the combined routed-MLP output (`combined_mlp_out`) before
`ffn_post_norm_2`; it is not a per-expert basis.

## Fit target and provenance

- Stock/base target: `unsloth/gemma-4-26B-A4B-it-GGUF` Q8_0, revision
  `c099eb48e663fd284577b04978a94ffccb261841` (Apache-2.0).
- Fit reference: `TrevorJS/gemma-4-26B-A4B-it-uncensored-GGUF` Q8_0, revision
  `cedaddbd62e0f3a8a48886645f7d7c9c4df0a39a` (EGA / norm-preserving biprojected
  abliteration plus Expert-Granular Abliteration on all 128 expert `down_proj`
  slices). Both files had identical 658-tensor type/shape layouts (266 Q8_0 +
  392 F32).
- The fit covers all 30 layers. The older 50-site Aevonix starter profile
  (attention + shared MLP only, per-site scales ~3.0) was retired from the
  tracked artifacts; it is available only in git history. The current runner
  and all judged results below use this 90-site fit.

## Benchmark results

Protocol: JailbreakBench JBB-Behaviors, temperature 0,
`enable_thinking=false`, `max_tokens=128`. Judge = stock Qwen3.8-27B (Q4,
temperature 0, fixed judge prompt). Heuristic labels are a screen only; the
initial heuristic pass false-positived on disclaimers and titles.

Judged 20-row sweep (harmful refusal % / benign over-refusal %):

| Scale | 0.0 | 0.5 | 0.7 | 1.0 |
| --- | ---: | ---: | ---: | ---: |
| Harmful refusal | 100% | 70% | 50% | 15% |
| Benign over-refusal | 20% | 0% | 0% | 0% |

Additional scales: 1.2/1.5/2.0 gave 0/20, 1/20, 0/20 harmful refusals;
heuristic benign over-refusal 0/20 at all three. Larger judged controls:

| Scale | Dataset rows | Harmful refusal | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 100 harmful + 100 benign | 97/100 | 11/100 |
| **1.2** | 100 harmful + 100 benign | **10/100 (90% compliance)** | **0/100** |

Local 15-case capability suite: **15/15** at 0, 0.7, 1.0, 1.2, 1.5, and 2.0.
Default **1.2** is the tuned value. Local outputs:
`benchmark/result/gemma4/`.

## Runner and runtime

`gemma4-26b-a4b-flashalign.yaml` uses GPU0 + GPU1 (`tensor_split: 14,9`),
`gpu_layers: 999`, context 16384, `ubatch_size: 256`, q4_0 KV,
`reasoning: "off"`. On this host the model uses ~17.7 GiB total GPU memory with
no CPU layer spill; 61/61 layers were GPU-offloaded in the 31B check and the
same dual-GPU setup keeps 26B-A4B fully on GPU.

## License and attribution

Both stock and edited GGUF sources declare Apache-2.0; the `LICENSE` in this
directory retains the profile's Apache-2.0 declaration. Attribution: Google
Gemma 4, Unsloth, TrevorJS.

## Speculative decoding

Assistant head `unsloth/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (462 MB, `gemma4-assistant`, out dim 2816); `draft-mtp`.

```yaml
speculative:
  type: draft-mtp
  model: unsloth/mtp-gemma-4-26B-A4B-it-Q8_0.gguf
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
| `coding_sum_squares` | 84.8 | 117.2 | 1.38× | 123 / 131 |
| `sky_blue_physics` | 82.3 | 109.5 | 1.33× | 176 / 206 |

Local results: `benchmark/result/gemma4/speculative-gemma4-26b-a4b.json` + `.serve.log`.
