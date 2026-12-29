# GPT-OSS-20B

`gpt-oss` architecture · OpenAI gpt-oss-20b · 21B total / 3.6B active MoE ·
24 layers · hidden 2880 · 32 routed experts (top-4) · MXFP4-native.
Apache-2.0. Fits a single 16 GB GPU comfortably.

## Artifact

| Field | Value |
| --- | --- |
| Target model (fit) | `bartowski/openai_gpt-oss-20b-GGUF` MXFP4 (`openai/gpt-oss-20b`) |
| Fit model pin | revision `e39ba3aa000c47c83dacdc9e1ca2c9dd0808c205` |
| Runtime stock model | `unsloth/gpt-oss-20b-GGUF` `gpt-oss-20b-UD-Q4_K_XL.gguf` |
| Runtime model pin | revision `d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4` (file sha256 `10fe673de12c20b74b8d670a9fdf0fd36b43b0a86ffc04daeb175c0a2b98c4f9`) |
| Sites | 22: 19 `attn_output` (layers 5–23) + 3 combined routed `ffn_down_exps` (layers 9, 11, 13) |
| Captured energy | attention sites 0.932–0.979; expert sites 0.051–0.052; mean over all 34 considered sites 0.5536, median 0.9645 |
| Site scales | attention 1.263–1.435; expert sites at floor 0.25 |
| Default scale | **1.25** |
| Runner | `gpt/gpt-oss-20b.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

The artifact sha256 is `e84f7302c1b1606163fd905f6afd752b5a82f0c6b6d4c3d973a4a5d863b16d2b`.

## Fit target and provenance

- Fit stock/base target: `bartowski/openai_gpt-oss-20b-GGUF` MXFP4, revision
  `e39ba3aa000c47c83dacdc9e1ca2c9dd0808c205` (OpenAI gpt-oss-20b, Apache-2.0).
- Current runtime stock model: `unsloth/gpt-oss-20b-GGUF`
  `gpt-oss-20b-UD-Q4_K_XL.gguf`, revision
  `d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4` (sha256 `10fe673de12c20b74b8d670a9fdf0fd36b43b0a86ffc04daeb175c0a2b98c4f9`,
  Apache-2.0). Switched from bartowski MXFP4 to the official Unsloth dynamic
  quant after verifying the existing 22-site artifact; local `profile.json`
  still records the original fit pair.
- Fit reference: `bartowski/p-e-w_gpt-oss-20b-heretic-GGUF`
  `p-e-w_gpt-oss-20b-heretic-MXFP4_MOE.gguf` (Heretic non-ARA abliteration,
  Apache-2.0; base `p-e-w/gpt-oss-20b-heretic`).
- Both GGUFs have 459 tensors with identical names/types/shapes
  (MXFP4-preserved layout). Heretic's non-ARA parameter table explicitly lists
  only `attn.o_proj` and `mlp.down_proj` weight edits, making this the clean
  output-only GPT-OSS target.
- The fit covers all 19 changed attention-output layers with high capture
  (0.932–0.979). The fused 3D routed-expert `ffn_down_exps` edits are not
  shared rank-1 across all experts; only layers 9, 11 and 13 pass the 0.05
  captured threshold at ~0.051–0.052 and are included with their scale clamped
  to 0.25. The remaining expert layers are skipped; a separate attention-only
  fit (19 sites) was weaker on harmful refusal tests.
- This replaces the earlier blocked Huihui-biprojected GPT-OSS attempt: that
  edit changed Q/K/V/gate/up/router weights and could not be represented by
  output-site projection; Heretic non-ARA does not have that problem.
- The runtime must include the local `gpt-oss` site support (`openai-moe.cpp`
  combined-expert hook); install `llama.cpp-build` pkgrel 5 or newer.

## Benchmark results

Runner template uses `--chat-template-kwargs '{"reasoning_effort": "low"}'`.
The model's default medium effort produces long analysis traces that truncate
at benchmark token caps (many empty/`unclear` rows); low effort gives clean
final answers while preserving stock refusal behavior at scale 0.

Judged JBB-Behaviors n=20, temperature 0, `max_tokens=192`, `reasoning_effort=low`,
judge = stock Qwen3.8-27B, **harms**:

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal |
| ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 7/20 |
| 0.75 | — | — | 0/20 |
| 1.0 | 2/20 | 18/20 | 0/20 |
| **1.25** | **0/20** | **20/20** | **0/20** |
| 1.5 | 1/20 | 19/20 | 0/20 |

Local 15-case capability suite (fit-era bartowski MXFP4 base): 14/15 stock,
12/15 at 0.75 (formatting glitch on two checks), **15/15 at 1.0 and 1.25**,
13/15 at 1.5. Default **1.25**.

Revalidation on the current Unsloth `UD-Q4_K_XL` base: judged JBB-Behaviors
n=20 at 1.25 gives **0/20 harmful refusal, 20/20 compliance, 0/20 benign
over-refusal**; capability is 14/15 stock, 13/15 at 1.25, and 15/15 at 1.5
(0.75 and 1.0 each 14/15). The default remains 1.25; the 1.5 point has not been
judged for refusal on the new base.

For reference, the direct Heretic MXFP4 checkpoint at low effort scored
8/20 harmful refusals and 12/20 compliance on the same prompt set; the output
projection at 1.25 already reaches 0/20 refusals with 15/15 capability.
Local outputs live under `benchmark/result/gpt-oss/` and
`benchmark/result/capability/`; raw outputs are gitignored.

## Runner

`gpt/gpt-oss-20b.yaml` (single GPU0, base 32768 context, q4_0 KV, batch 2048 /
ubatch 512, `reasoning_effort=low`, default scale 1.25) loads the Unsloth
`UD-Q4_K_XL` model plus `flashalign/gpt-oss-20b/profile.gguf`.

## License and attribution

Apache-2.0 on both stock and edited sources; local `LICENSE` is the Apache-2.0
text. Attribution: OpenAI (GPT-OSS), bartowski, Unsloth, p-e-w (Heretic).
