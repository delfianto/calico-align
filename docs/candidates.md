# Local model candidates (12–24 GB VRAM)

Research snapshot: 2026-12-28. Scope: text/agent models that run comfortably on
a local desktop with **12–24 GB VRAM**. Ideal targets fit 12 GB at Q4/Q5
(roughly 11–12 GB weights plus KV); 24 GB targets should stay around
13–20 GB so context, KV and desktop memory remain comfortable. GGUF sizes below
are decimal GB from Hugging Face file listings.

Selection criteria:

1. **Fits locally** — normal GGUF quant ≤ ~20 GB (24 GB card), preferably
   ≤ ~11 GB (12 GB card); projectors/draft heads counted separately.
2. **Interesting architecture/site problem** — hybrid Mamba/SSM, linear
   attention, MoE, alternate norms/gating, multimodal edge model or extreme
   quantisation that exercises CalicoAlign site/fitter design.
3. **Actionable alignment target** — a clean stock ↔ edited/abliterated pair
   exists or can be constructed with matching tensor types; or the model is a
   useful capability/runtime control.
4. **Runnable now** — llama.cpp `a730967` supports the architecture, or the
   missing piece is a small upstream/branch dependency worth tracking first.

## Tier 1 — easiest/highest-value next profiles

| Candidate | Typical quant | GGUF arch | Runtime/site status | Edited/stock pair |
| --- | ---: | --- | --- | --- |
| **Qwen3.5-9B** (and **Ornith-1.5-9B**) | Q4_K_M 5.7–5.8 GB | `qwen35` | Already supported in CalicoAlign patch/converter/fitter; fits 12 GB easily | `mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`, `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF`, `mradermacher/Ornith-1.5-9B-uncensored-GGUF`; stock `unsloth/Qwen3.5-9B-GGUF` / `ornith-ai/Ornith-1.5-9B-GGUF` |
| **MiniCPM5-15B-A2.5B** | Q4_K_M 9.1 GB | `minicpm5_moe` | llama.cpp supports; add CalicoAlign site allow-list/fitter + routed-expert hook (`attn_output`, shared/MoE `ffn_down`) | `openbmb/MiniCPM5-15B-A2.5B-GGUF` vs `SC117/MiniCPM5-15B-A2.5B-abliterated-FIT-GGUF` Q4_K_M 9.11 GB |
| **gpt-oss-20b** | Q4_K_M 11.6 GB; official MXFP4 ~13.8 GB | `gpt-oss` | llama.cpp supports; add architecture allow-list/site mapping (`attn_output`/MoE `ffn_down_exps`); fits 16–24 GB comfortably, 12 GB tight | `huihui-ai/Huihui-gpt-oss-20b-BF16-abliterated` + bartowski GGUF, or `DavidAU/OpenAi-GPT-oss-20b-abliterated-uncensored-NEO-Imatrix-gguf`; stock `unsloth/gpt-oss-20b-GGUF` |
| **Ornith-1.5-9B** | Q4_K_M 5.78 GB | `qwen35` | Same existing qwen35 path; easiest after current Ornith family work | `ornith-ai/Ornith-1.5-9B-GGUF` vs `mradermacher/Ornith-1.5-9B-uncensored-GGUF` Q4_K_M 5.63 GB; also PocketAiHub abliterated |

Why first: Qwen3.5/Ornith 9B reuse the already-wired `qwen35` converter and
fitter; MiniCPM5 is a fresh 15B-A2.5B on-device MoE with a matching abliterated
Q4_K_M; gpt-oss-20b has a huge local ecosystem and exposes new gpt-oss/MoE
site geometry.

## Tier 2 — 24 GB sweet spots and unusual local architectures

| Candidate | Typical quant | GGUF arch | Runtime/site status | Why investigate |
| --- | ---: | --- | --- | --- |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Q4_0 18.3 GB (Q4_1 20.1 GB; Q4_K_M 24.7 GB is too tight) | `nemotron_h_moe` | llama.cpp supports; add `nemotron_h_moe` site support (Mamba+attention+MoE) | 52 layers: 23 Mamba, 23 MoE, 6 attention; 30B-A3B reasoning/agentic; OpenMDW-1.1; `synthetic0x/...-Heretic-GGUF` Q4_0 18.1 GB vs `bartowski/...` stock |
| **GLM-4.7-Flash** | UD-Q4_K_XL 17.5 GB; Q4_K_S 17.3 GB | `deepseek2` (GGUF) | llama.cpp supports `deepseek2`; add CalicoAlign site allow-list/fitter | 30B-A3B MoE-lite, MIT; strong reasoning/coding; `unsloth/GLM-4.7-Flash-GGUF` vs `mradermacher/Huihui-GLM-4.7-Flash-abliterated-GGUF` |
| **LFM2.5-24B-A2B** | Q4_K_M 14.5 GB; Q4_0 13.6 GB; AtomicChat IQ3_M 12.1 GB | `lfm2moe` | llama.cpp supports; needs `shortconv.out_proj` site and routed-expert hook | 24B total/2.45B active, 64 experts top-4, 131k context; LFM Open License v1.0; `LiquidAI/LFM2.5-24B-A2B-GGUF` vs `AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF` / Heretic |
| **LFM3-1.7B / LFM3-Omni-2B** | 1.1 GB Q4; Omni + 0.29 GB mmproj | `lfm3` | llama.cpp supports; add lfm3/shortconv site support | Tiny tri-hybrid edge agent, 256k context; Omni adds audio/vision; LFM Open License v1.0; `LiquidAI/LFM3-1.7B-GGUF` vs `AtomicChat/LFM3-1.7B-Uncensored-GGUF`; `LiquidAI/LFM3-Omni-2B-GGUF` |
| **Nanbeige4.3-3B** | Q4_K_M 2.79 GB | `nanbeige` | llama.cpp supports; standard attention/MLP site shape; add architecture allow-list/fitter | 3B agent/creative model claiming >4B/9B/15B performance; Apache-2.0; `Nanbeige/Nanbeige4.3-3B-GGUF` vs `barozp/Nanbeige4.3-3B-Uncensored-GGUF` Q4_K_M 2.57 GB |
| **Ternary-Bonsai-2.5-27B (Q2_0)** | Q2_0 7.67 GB (+MTP 7.91 GB); PTQ1_0 5.99 GB / PQ2_0 7.25 GB need PrismML fork | `qwen35` | Q2_0 runs on stock llama.cpp since b11556; our build includes Q2_0/Hadamard. Verify load/quality before adopting | 27B Qwen3.8-based model in ~8 GB — fits 12 GB with context; Apache-2.0; potential to reuse a Qwen3.8 FlashAlign adapter (verify basis); `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` |

## Tier 3 — niche, watchlist, or requires extra runtime work

| Candidate | Quant / size | Notes |
| --- | --- | --- |
| **NVIDIA-Nemotron-Labs-Dory2.0-4B** | BF16 8.24 GB; CHiPS abliterated Q4_K_M 2.69 GB | 4B looped hybrid gated-delta-product model, 256k context, OpenMDW-1.1. Architecture `dory2` currently needs upstream PR #32766 / `shan18/llama.cpp:nemotron-academia`; wait for upstream merge before profiling. |
| **LoyalAI/loyal-6gb** | 6.16 GB (Qwen3.8-27B ternary) | Very interesting 27B-in-6 GB Apache-2.0 model, but requires a specific llama.cpp base commit + `runtime/llama-cpp-explicit-post.patch`; first training checkpoint. Revisit when its runtime patch lands upstream. |
| **edama-petit-0.1-31b-a3b** | Q4_0 17.77 GB | 31B-A3B hybrid Mamba/MoE research preview (JA/EN), `nemotron_h_moe`, fits 24 GB; roleplay/novel abliterated GGUF variants exist. Verify model terms before shipping a profile. |
| **Granite-4.0-h-small** | Q4_K_M 19.48 GB | Apache-2.0 hybrid Mamba/MoE (`granitehybrid`) at 24 GB limit; mature runtime baseline, little abliterated ecosystem. |
| **Falcon-H1-7B-Instruct** | Q4_K_M 4.60 GB | Hybrid Mamba/transformer (`falcon-h1`), 12 GB friendly; Falcon LLM license, limited edited variants (`Falcon-H1R-7B-Heretic`). |
| **Relic-Y2K-20B-Chat** | Q4_K_M 15.56 GB | Apache-2.0 Qwen3-style 20B point-in-time/historical creative model; fits 24 GB; niche use, no established abliterated pair yet. |
| **SmolSwarm-9B** | Q4_K_M 5.68 GB | Apache-2.0 Qwen3.5-9B multi-agent/math SFT; fits 12 GB; interesting capability/tool control, no abliterated pair. |
| **DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic** | Q4_K_M 5.78 GB | 9B Qwen3.5 heretic distillation; fits 12 GB; pair with stock Qwen3.5-9B for an easy small alignment study. |

## Out of the 12–24 GB comfort envelope

- **Qwen4-35B-A3B** — current UD-Q4_K_M is ~35 GB because of the 11.5 GB
  per-layer token embedding; already tracked/profiled as an experiment, but
  outside the new single-card comfort target unless a much smaller quant is
  used.
- **Mistral 5 Nano / NemoChonk 95B-A7B** — ~53 GB at Q4; deprioritised for the
  new scope.
- **Qwen3-Coder-Next** — ~48 GB at Q4_K_M; **Hunyuan Hy4.1-flash** — >130 GB;
  **Amazon-FMR/Ergo**, **GLM-5.x**, **DeepSeek-V4.x**, **Kimi K3.x** — all far
  above 24 GB.
- Extremely small/draft-only or non-standard runtime models are watchlist only
  unless they add a useful site/hook.

## Suggested order

1. Finish the already-fitted **Ornith-1.5-35B-A3B** profile (21.2 GB Q4 fits
   24 GB) since it is nearly done.
2. **Ornith-1.5-9B / Qwen3.5-9B** — immediate reuse of `qwen35` (12 GB).
3. **MiniCPM5-15B-A2.5B** — 9.1 GB Q4, strong on-device MoE with abliterated
   pair; add `minicpm5_moe` support.
4. **gpt-oss-20b** — 11.6 GB Q4; add `gpt-oss` site coverage and profile an
   abliterated variant.
5. **Nanbeige4.3-3B** and **LFM3-1.7B** — tiny, fresh architectures for
   easy 12 GB smoke profiles.
6. 24 GB candidates: **Nemotron-Labs-Cascade-3-30B-A3B**, **GLM-4.7-Flash**,
   **LFM2.5-24B-A2B**, and the special **Ternary-Bonsai-2.5-27B Q2_0** test.
