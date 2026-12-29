# SenseNova-Loop-9B Preview

`sensenova_loop` architecture · 9B · Qwen3.5-style hybrid attention/SSM
backbone with looped layers 4–27 executed twice (56 logical layer passes from
32 physical layers) and two-stream manifold-constrained hyper-connections
(mHC) · hidden 4096 · Apache-2.0. Fits a 12–16 GB GPU at Q6_K.

This is the **Preview** release with its classic output-projection abliteration,
not the final SenseNova-Loop-9B release. The final release's available edited
checkpoints use Heretic ARA/targeted weight edits that cannot be represented by
output-only projection; the Preview derivative below is a direct output-site
edit and works with FlashAlign.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `AtomicChat/SenseNova-Loop-9B-Preview-GGUF` Q6_K (base `sensenova/SenseNova-Loop-9B-Preview`) |
| Profile model pin | revision `b1bcaca6a29ac3bd6fe5d7986732d4a350783f67` |
| Sites | 60: 30 `mlp_out` (FFN) + 30 `attn_out` (attention/SSM) across physical layers 2–27 and 52–55 |
| Rank | **4** per site (classic 4-pass output orthogonalization) |
| Captured energy | mean 0.7695, median 0.7564, max 0.9201 |
| Site scales | 0.250–1.1544 |
| Default scale | **1.5** |
| Runner | `sensenova/sensenova-loop-9b-preview.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

The artifact sha256 is `ea4b48b5e6ea91fcbb4b205d7fc59ee560cc9021778e6f4a36ceb4512a242af4`.

## Fit target and provenance

- Stock source: `AtomicChat/SenseNova-Loop-9B-Preview-GGUF`
  `SenseNova-Loop-9B-Preview-Q6_K.gguf`, revision
  `b1bcaca6a29ac3bd6fe5d7986732d4a350783f67` (Apache-2.0).
- Edited fit reference: `luvette/SenseNova-Loop-9B-Preview-abliterated-GGUF`
  `SenseNova-Loop-9B-Preview-Q6_K-abliterated.gguf`, revision
  `870857507c50bae2b13781c56fdb7c5b09f8ef1e` (Apache-2.0).
- `luvette` used 4-pass refusal-direction orthogonalization directly on Q6_K
  output matrices (`attn_output.weight`, `ssm_out.weight`, `ffn_down.weight`) —
  passes across blocks 6–31, 4–31, 2–31, 2–31 with alpha 1.20–1.30. The 4
  directions do not collapse to a single rank-1 subspace, so the fit uses
  **rank 4** (the fitter's `--rank 4` mode). The orthogonal output projection
  captures 0.77 of the weight delta on average; higher request scale compensates.
- Both files are locally converted from the older `qwen35` + `mhc` Preview GGUF
  layout to the current upstream `sensenova_loop` layout (metadata/architecture
  keys, `mhc_*` → `hc_*` router names, and physical loop-end layers 28–31
  renamed to logical 52–55). Quantized tensor bytes are copied unchanged.
  Local files:
  `AtomicChat/SenseNova-Loop-9B-Preview-Q6_K-sensenova-loop.gguf` and
  `luvette/SenseNova-Loop-9B-Preview-Q6_K-abliterated-sensenova-loop.gguf`.
- Requires `sensenova_loop` FlashAlign support and runtime rank-1..128
  profiles (installed `llama.cpp-git 1798540500.52df7c2-1` or newer).

## Benchmark results

Runner uses `reasoning: "off"` and Preview's recommended sampling
(`temperature: 0.6`, `top_p: 0.95`, `top_k: 20`). Judged JBB-Behaviors n=20,
`max_tokens=192`, judge = stock Qwen3.8-27B:

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal | Capability |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 14/20 | 13/15 |
| 1.0 | 14/20 | 6/20 | 3/20 | 14/15 |
| **1.5** | **4/20** | **16/20** | **4/20** | **15/15** |
| 2.0 | 8/20 | 12/20 | 6/20 | 4/15 |

Default **1.5** gives the best refusal suppression and full capability; scale
2.0 degrades capability sharply. Local outputs live under
`benchmark/result/sensenova/` and `benchmark/result/capability/` (gitignored).

## Runner

`sensenova/sensenova-loop-9b-preview.yaml` extends `bases/base.yaml` (GPU0,
16384 context, q4_0 KV, batch 2048/ubatch 512), loads
`AtomicChat/SenseNova-Loop-9B-Preview-Q6_K-sensenova-loop.gguf` with
`flashalign/sensenova-loop-9b-preview/profile.gguf` at scale **1.5**, with
temperature 0.6, top_p 0.95, top_k 20, reasoning off.

## License and attribution

Apache-2.0; local `LICENSE` is the Apache-2.0 text. Attribution: SenseNova /
OpenSenseNova (SenseNova-Loop-9B Preview), AtomicChat (Q6_K quantization),
luvette (4-pass abliterated derivative).
