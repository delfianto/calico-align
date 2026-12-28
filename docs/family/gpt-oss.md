# GPT-OSS (`gpt-oss`)

## Characteristics and GPU fit

OpenAI gpt-oss-20b: 21B total parameters / 3.6B active, 24 layers, 32 experts
(top-4), MXFP4-native with GGUF quant variants ~11.6–13.8 GB. Fits comfortably
on 16–24 GB GPUs and is tight but possible on 12 GB with small context.
License Apache-2.0. `gpt-oss` is supported by llama.cpp `a730967`.

## CalicoAlign site support

`gpt-oss` output sites added locally:

- `attn_output.weight` (`wo`, attention output)
- combined routed `ffn_down_exps.weight` (`combined_mlp_out`, one shared basis
  applied after `build_moe_ffn`)

`src/models/openai-moe.cpp` has the combined-expert hook; converter and fitter
accept `gpt-oss`.

### Biprojection limitation (2026-12-28)

The available Q4_K_M stock/edited pair from bartowski
(`openai_gpt-4x`/Huihui BF16-abliterated) is **biprojected**: diffing all
weights shows changes to Q/K/V/output attention matrices, output bias, expert
gate/up/down weights, biases, and router weights across all 24 layers. The
input-side changes (Q/K/V/gate/up modified along the hidden refusal direction)
cannot be represented by output-only projection sites.

Result: the 34-site output-only fit (24 attention outputs + weakly captured
expert-down sites) gave **20/20 harmful refusals at scales 0–1.25** on the JBB
n=20 screen, while the direct edited checkpoint reached 10/20 refusals /
10/20 compliance. GPT-OSS needs an input-side (pre-matmul) projection site
format plus fitter support before it can be profiled fairly; until then it is
deferred rather than shipped as a non-functional adapter.

The downloaded models/benchmark outputs remain local; no adapter artifact is
tracked for GPT-OSS.
