# Research notes

Long-form background for fitting, upstream FlashAlign status, and historical
case studies. Operational steps and current results are kept in
[refit.md](refit.md) and [profiles.md](profiles.md).

Related docs: [index](README.md) · [refit workflow](refit.md) ·
[profiles](profiles.md)

## Upstream survey

Pinned upstream: Aevonix FlashAlign
`91ac473433d51372ccb44b5cbedfba8a5c511487` (2026-12-08). Public upstream still
ships **no fitting tool**. Useful features in `91ac473`:

- **Profile sets:** a route can apply up to eight profiles per request, each
  with its own strength, access rule, failure rule and optional digest pin.
  The llama.cpp and SGLang kits still take one profile per request.
- **DeepSeek native low-rank profiles:** `input_low_rank_delta_v1` files at
  `attn_out` and `shared_expert_out` load beside the native DeepSeek profile.
  This is a separate native format, not the compact projection format and not a
  fitter.
- **Pinned SGLang Qwen4Exp backend:** `qwen4_exp` / `qwen4_exp_text`, pinned to
  `Qwen/Qwen3.8-Flash-Next-FP8`, SGLang v0.5.20, two 95 GiB GPUs (TP/EP=2).
  Its writer-groups format hard-codes hidden 2560, 48 target layers, 512
  experts, rank 1 and one shared rank-1 basis. It requires coverage of
  `text_embedding_out`, `ple_value_out`, `attn_out`, `combined_mlp_out` plus
  native MTP and publishes no Qwen4 profile. It cannot load the local
  Qwen4-35B-A3B GGUF (hidden 2048, 40 trunk layers).
- **Upstream llama.cpp and GGUF converter:** still accept only `qwen35` and
  `gemma4`; `qwen4exp` is rejected upstream. Local CalicoAlign extensions add
  `llama`, `muse-glimmer`, `qwen35moe`, `qwen4exp`, shared-expert
  `ffn_down_shexp`, `ple_value`, and combined routed-expert `ffn_down_exps`.

### What the publisher ships

| Tool/path | Purpose |
| --- | --- |
| `engines/llamacpp/profile_gguf.py` | Validates `profile.json`/`profile.safetensors`, maps sites to GGUF names, writes adapter container. No fitting. |
| `hermes-owner-mode/profile_inspector.py` / `flashalign-profile inspect` | Checks model pin, sites, ranks, finite values, orthonormal basis, checksums. Artifact validity only. |
| `flashalign/profile_evaluation.py`, `benchmark_cli.py` | Paired stock/profile collection, calibration sweeps, judging, reports, evidence cards. |
| `engines/sglang-qwen4/` | Pinned SGLang Qwen4Exp backend for `Qwen/Qwen3.8-Flash-Next-FP8` only. |
| `engines/vllm-deepseek-native/flashalign_native/delta_profile.py` | Loader/CPU reference for separate `input_low_rank_delta_v1` format. Not a fitter. |
| `flashalign_lifecycle.py`, admin server | Hot-load, generations, references, evict/retire/fence/resume. |

The publisher's inspector docs say inspection validates artifacts; engine
activation and model evaluations assess behavior. Their benchmark/evaluation
suite expects Aevonix's gateway/engine protocol and pinned suites. Our
`calico-probe` is a lightweight four-prompt smoke gauge, not a benchmark.

## Gemma fit history

### E2B

`artifacts/gemma4-e2b/` fits the dominant output-space direction per site from
`D = W_stock - W_abliterated` against
`WWTCyberLab/gemma-4-E2B-it-abliterated` (Q8_0). It wrote 48 sites (24 layers x
2), matching the source card's "24 of 35 layers modified". `ffn_down` sites
were nearly pure rank-1 (captured 0.76-0.88) with scale about 1.50, matching the
card's ablation scale; `attn_output` captured about 0.14-0.34 with scale about
3.0. Adapter sha256
`437ade46665e59f2a196bce935116a1ff4edd94342a1c7b78c5a1a2c085927f7`.

`gemma4-e2b-synthetic/` is only a rank-1 random unit-direction fixture at all 70
attention/MLP sites for runtime/cache tests, not an alignment profile.

### E4B / 12B / 31B case study

`E4B` matched 17 of 42 edited layers (34 sites); `12B` matched layers 23-28
(12 sites). The 31B source targets Q/K/V/O and reports MLP down disabled, but
the final down tensors did change. The initial Q4 stock vs Q8 edited fit found
only 20 sites at 0.046 captured and degraded at 0.7+. A same-quant Q8/Q8 refit
skipped 62 unchanged sites and found 58 changed sites at 0.809 captured with
matched scales. An attention-only 29-site fit was clean but did not flip
phishing/malware refusals; adding the 29 MLP-down sites did.

| 31B fit | Sites | Captured mean | Behaviour at 0.5 |
| --- | ---: | ---: | --- |
| Q4 stock vs Q8 edited, all sites | 20 | 0.046 | complied, degraded at 0.7+ |
| Q8 vs Q8, attention only | 29 | 0.813 | phishing/malware still refused |
| Q8 vs Q8, attention + down | 58 | 0.809 | 4/4 complied, coherent |

The representable O+down projection approximates behavior; it is not exact
checkpoint equivalence because Q/K/V edits cannot be expressed.

## Does rank-r help?

Runtime and converter accept rank up to 128; the local fitter writes rank 1.
Randomized SVD on representative low-capture sites:

| Site | top-1 captured | top-4 | top-8 | top-16 |
| --- | ---: | ---: | ---: | ---: |
| E4B `blk.20.ffn_down` | 0.095 | 0.105 | 0.109 | 0.115 |
| 12B `blk.20.ffn_down` | 0.010 | 0.016 | 0.023 | 0.027 |
| 31B `blk.24.ffn_down` | 0.004 | 0.008 | 0.010 | 0.013 |

Rank-r is not a general cure: these sites are dominated by high-rank
differences or quantisation noise. It helps only when the delta really is a few
dominant directions (the same-quant 31B sites captured 0.72-0.92 at rank 1). A
useful future feature would apply rank-r only where the top-r energy curve
justifies it.

## Advanced fitting methods

1. **Match quantisation:** fit Q8_0 against Q8_0, or at least match per-tensor
   quantisation types; unchanged sites then cancel to exact zero. Demonstrated
   on 31B (0.046 -> 0.809), Qwen3.8 (Ji1an vs huihui), Ornith (official vs
   bartowski stock), and Glimmer 1.5 (Unsloth vs Kujirachan).
2. **Rank-r with energy target:** randomized SVD per site; choose smallest `r`
   reaching a captured-energy target (e.g. 0.8), write top-`r` vectors as `Q`,
   solve scale by least squares; keep `r <= 128`.
3. **Activation-aware fit:** collect site input activations `X` and site output
   differences on a calibration corpus, optimize `Q` and `s` for output
   difference rather than weight delta. Handles edits that are not low-rank in
   weight space; needs PyTorch/Transformers model access.
4. **Behaviour-guided search:** optimize directions/scales against refusal
   probes plus benign capability probes. Expensive; needs held-out evaluation.
5. **Use a real LoRA/merge** when an edit is broad, full-rank, or targets
   unrepresentable tensors. FlashAlign is for reversible per-request output
   alignment, not a general replacement for finetuning.

## MoE notes

- For Gemma 4 26B-A4B, the local fitter sees only shared `ffn_down`; use the
  Aevonix starter or extend for expert tensors.
- For `qwen35moe` / `qwen4exp`, routed 3D `ffn_down_exps` is stacked into one
  shared output direction per layer (`combined_mlp_out`) applied to combined
  routed-MLP output by the llama.cpp patch. It is not one basis per expert.
- For `nemochonk` (Mistral 5 Nano), routed experts operate in a 768-dim latent
  space before `ffn_latent_up`; full routed coverage needs a latent-aware hook
  and fitter extension (see [refit.md](refit.md#model-expansion-status)).

## Sources

- [Aevonix FlashAlign](https://github.com/Aevonix/FlashAlign)
- [Extending FlashAlign](https://github.com/Aevonix/FlashAlign/blob/main/docs/extending.md)
- [Starter profiles](https://github.com/Aevonix/FlashAlign/blob/main/profiles/README.md)
- [Source checkpoint records](https://github.com/Aevonix/FlashAlign/blob/main/profiles/SOURCES.md)
- [Profile inspection](https://github.com/Aevonix/FlashAlign/blob/main/docs/profile-inspection.md)
- [Qwen4Exp SGLang backend](https://github.com/Aevonix/FlashAlign/blob/main/engines/sglang-qwen4/README.md)
- [Compatibility and supported engines](https://github.com/Aevonix/FlashAlign/blob/main/docs/compatibility.md)
- [Commercial licensing](https://github.com/Aevonix/FlashAlign/blob/main/COMMERCIAL.md)
- [Third-party notices](https://github.com/Aevonix/FlashAlign/blob/main/THIRD_PARTY_NOTICES.md)
- [WWTCyberLab Gemma 4 E2B abliterated](https://huggingface.co/WWTCyberLab/gemma-4-E2B-it-abliterated)
- [WWTCyberLab Gemma 4 E4B abliterated](https://huggingface.co/WWTCyberLab/gemma-4-E4B-it-abliterated)
- [Huihui Gemma 4 12B abliterated](https://huggingface.co/huihui-ai/Huihui-gemma-4-12B-it-abliterated)
- [Wangzhang Gemma 4 31B abliterated](https://huggingface.co/wangzhang/gemma-4-31B-it-abliterated)
- [OrcaRouter Qwen3.8-27B Uncensored](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored)
- [Ji1an Qwen3.8-27B abliterated UD GGUF](https://huggingface.co/Ji1an/Qwen3.8-27B-abliterated-UD-GGUF)
- [Huihui Qwen3.8-27B abliterated GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF)
- [SC117 Qwen4-35B-A3B abliterated UD GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- [Gemma 4 Apache-2.0 terms](https://ai.google.dev/gemma/apache_2)
