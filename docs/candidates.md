# Local model candidates (12–24 GB VRAM)

Research snapshot: 2026-12-29. Scope: text/agent models that run comfortably on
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
| **Qwen3.5-9B** (and **Ornith-1.5-9B**) | Q4_K_M 5.7–5.8 GB | `qwen35` | **Profiled:** Qwen3.5-9B Q4 fit 62 sites / 0.229 captured; Ornith-1.5-9B Huihui Q8 fit 42 sites / 0.902 captured; both default 1.0 and use MTP-preserved Q4_K_M runner variants with speculative decoding | Done — see [`qwen3.5-9b`](../artifacts/qwen3.5-9b/README.md) and [`ornith-1.5-9b`](../artifacts/ornith-1.5-9b/README.md) |
| **MiniCPM5-15B-A2.5B** | Q4_K_M 9.1 GB | `minicpm5_moe` | **Profiled:** 24 attention sites; source edits only attention outputs layers 3-26; Q4 capture 0.109; default 1.5 matches direct edit behavior | Done — see [`minicpm5-15b-a2.5b`](../artifacts/minicpm5-15b-a2.5b/README.md) |
| **gpt-oss-20b** | `UD-Q4_K_XL` 11.87 GB (Unsloth) | `gpt-oss` | **Profiled:** 22-site Heretic non-ARA output fit (19 attention sites 0.93–0.98 captured; 3 weak expert-down sites), now on Unsloth UD-Q4_K_XL; default 1.25 with `reasoning_effort=low`; judged JBB n20 0/20 harmful refusal, 0/20 benign, capability 13/15 at default (15/15 at 1.5) | Done — see [`gpt-oss-20b`](../artifacts/gpt-oss-20b/README.md) |
| **QwenPaw-Flash-9B** | Q4_K_M 5.63 GB stock, 5.78 GB Heretic MTP | `qwen35` | **Downloaded, ready to fit:** stock `mradermacher/QwenPaw-Flash-9B-GGUF` Q4_K_M + mmproj and `SC117/QwenPaw-Flash-9B-heretic-MTP-GGUF` Q4_K_M + mmproj; header scan gives 65 usable sites (32 `ffn_down`, 24 `ssm_out`, 8 `attn_output`, `token_embd`) | Pending fit |
| **Ornith-1.5-9B** | Q4_K_M 5.78 GB | `qwen35` | Same existing qwen35 path; easiest after current Ornith family work | `ornith-ai/Ornith-1.5-9B-GGUF` vs `mradermacher/Ornith-1.5-9B-uncensored-GGUF` Q4_K_M 5.63 GB; also PocketAiHub abliterated |

Why first: Qwen3.5/Ornith 9B reuse the already-wired `qwen35` converter and
fitter; MiniCPM5 is a fresh 15B-A2.5B on-device MoE with a matching abliterated
Q4_K_M; gpt-oss-20b has a huge local ecosystem and exposes new gpt-oss/MoE
site geometry.

## Tier 2 — 24 GB sweet spots and unusual local architectures

| Candidate | Typical quant | GGUF arch | Runtime/site status | Why investigate |
| --- | ---: | --- | --- | --- |
| **Nemotron-Labs-Cascade-3-30B-A3B** | IQ4_XS 18.2 GB | `nemotron_h_moe` | **Profiled:** 61 sites incl. `ssm_out`/shared/routed MoE; captured 0.087; default 1.5 gives 0/20 harmful refusal, 0/20 benign, capability 13/15 (stock 9/15) | Done; see [`nemotron-cascade-3-30b-a3b`](../artifacts/nemotron-cascade-3-30b-a3b/README.md). |
| **GLM-4.7-Flash** | Q4_K_S 17.07 GB (mradermacher) | `deepseek2` (GGUF) | Site support wired; matching mradermacher stock/Huihui Q4_K_S pair (exact layouts verified). Downloads paused partway with resumable `.part` files; resume with `wdl ... -p 8` | 30B-A3B MoE-lite, MIT; strong reasoning/coding |
| **LFM2.5-24B-A2B** | Q4_K_M 14.5 GB | `lfm2moe` | Site support wired (`shortconv.out_proj` + routed-expert hook); matching mradermacher stock/OS-Software Heretic Q4_K_M pair (exact layouts verified). Downloads paused partway with resumable `.part` files; resume with `wdl ... -p 8` | 24B total/2.45B active, 64 experts top-4, 131k context; LFM Open License v1.0 |
| **LFM3-1.7B / LFM3-Omni-2B** | 1.1 GB Q4; Omni + 0.29 GB mmproj | `lfm3` | **Profiled LFM3-1.7B:** 43 sites including shortconv out; 0.937 captured; default 1.25; DFlash2 draft head enabled | Done; see [`lfm3-1.7b`](../artifacts/lfm3-1.7b/README.md). Omni remains a future multimodal candidate. |
| **Nanbeige4.3-3B** | Q4_K_M 2.79 GB | `nanbeige` | **Investigated; blocked:** norm-preserving full-rank edit; output-only projection cannot reproduce it (direct edit 18/20 compliance vs adapter 1/20) | See [Unshipped and investigated models](#unshipped-and-investigated-models); revisit only with plain low-rank source |
| **Ternary-Bonsai-2.5-27B (Q2_0)** | Q2_0-mtp 7.91 GB; PTQ1_0 5.99 GB / PQ2_0 7.25 GB need PrismML fork | `qwen35` | **Profiled:** reuses `qwen3.8-27b` adapter; default 0.4 gives 2/20 harmful refusal, 0/20 benign, capability 13/15; MTP-preserved Q2_0-mtp target + embedded MTP runner | Done; see [`qwen3.8-27b`](../artifacts/qwen3.8-27b/README.md#ternary-bonsai-q20-same-adapter) |

## Tier 3 — niche, watchlist, or requires extra runtime work

| Candidate | Quant / size | Notes |
| --- | --- | --- |
| **NVIDIA-Nemotron-Labs-Dory2.0-4B** | Q4_K_M 2.69 GB pair; BF16 8.24 GB | **Profiled:** 16-site CHiPS output fit; judged JBB n20 at default 3.0: 3/20 harmful refusal, 17/20 compliance, 0/20 benign over-refusal; capability 14/15. See [`dory2-4b`](../artifacts/dory2-4b/README.md). |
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
- **Mistral 5 Nano / NemoChonk 95B-A7B** — 53.38 GB Unsloth UD-Q4_K_XL two-shard
  standard stock weights and a tuned stock dual-GPU runner
  (`nemochonk/nemochonk-nano-95b-a7b-preview.yaml`) exist; outside the 12–24 GB
  scope and `nemochonk` is not yet wired into the CalicoAlign converter/fitter/
  FlashAlign patch.
- **Qwen3-Coder-Next** — ~48 GB at Q4_K_M; **Hunyuan Hy4.1-flash** — >130 GB;
  **Amazon-FMR/Ergo**, **GLM-5.x**, **DeepSeek-V4.x**, **Kimi K3.x** — all far
  above 24 GB.
- Extremely small/draft-only or non-standard runtime models are watchlist only
  unless they add a useful site/hook.

## Next steps

Completed: Ornith-1.5-35B-A3B, Qwen3.5-9B, Ornith-1.5-9B, MiniCPM5-15B-A2.5B,
LFM3-1.7B, Ternary-Bonsai-2.5-27B Q2_0, and Nemotron-Labs-Cascade-3-30B-A3B
(see the [model catalog](README.md#model-catalog)).

Remaining candidates:

1. Resume the paused **GLM-4.7-Flash** and **LFM2.5-24B-A2B** stock/edit pairs
   with `wdl ... -p 8 --events jsonl`; site support and matching layouts are
   already verified.
2. Revisit **Nanbeige4.3-3B** only if input-side or norm-preserving projection
   support is added, or a plain rank-1 edit appears.
3. Consider LFM3-Omni-2B (multimodal), edama-petit, Granite-4.0-h-small, and
   other Tier 3 watchlist entries when they fit the scope.

## Unshipped and investigated models

### Nanbeige4.3-3B (`nanbeige`)

3B looped-transformer agent/creative model (hidden 3072, 22 physical layers
run twice = 44 effective steps, 166144 vocab, Apache-2.0), Q4 ~2.8 GB / Q8
4.4 GB; fits 8–12 GB GPUs. Converter/fitter allow-list for standard
`attn_output`/`ffn_down` is wired.

`barozp/Nanbeige4.3-3B-Uncensored-GGUF` and
`onemunanoyo/Nanbeige4.3-3B-Abliterated-GGUF` use **norm-preserving orthogonal
projection**. A Q8 tensor diff shows changed weights across nearly all matrices
and norms (Q/K/V/gate/up/down/o/attn_norm/ffn_norm). Only `attn_output` in
layers 9–20 is rank-1 (~0.90–0.97 captured); Q/K/V, gate/up, down and norms
change full-rank (rank-1 capture 0.3–1%). The output-only 12-site profile
scored only 1/20 harmful compliance on JBB n=20 versus 18/20 for the direct
edited Q8 model, and a broader run tanked capability. Nanbeige needs
full-rank/norm-preserving support (or a plain non-norm-preserving edit) before
shipping; no artifact is tracked.

### LFM2-8B-A1B and LFM2.5-24B-A2B (`lfm2moe`)

The older local `LFM2-8B-A1B-UD-Q4_K_XL.gguf` was not representable by the
original output sites. CalicoAlign now supports `lfm2moe` with
`shortconv.out_proj.weight` (`shortconv_out`) and the combined routed-expert
hook in `lfm-base.cpp` (`build_lfm_moe_ffn`), so LFM2.5-24B-A2B (Q4_K_M 14.5 GB;
24B total/2.45B active, 64 experts top-4, 131k context; LFM Open License v1.0)
is ready for fitting with an exact-layout mradermacher stock / OS-Software
Heretic Q4_K_M pair. The pair download was paused partway; resume with
`wdl ... -p 8 --events jsonl`.

### Mistral 5 Nano / NemoChonk 95B-A7B (`nemochonk`)

The model sometimes called "Nemotron Nano from Mistral" is **Mistral 5 Nano
Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), jointly pretrained with
NVIDIA through the Nemotron Coalition; it is not an NVIDIA Nemotron model.
95.2B total / 6.7B active MoE, hidden 3072, 40 blocks, 512 routed experts / 10
active, 1M context, text+image; Mistral 5 Ecosystem Open-Weight License.

The local Q4 checkpoint is ~53 GB (Unsloth UD-Q4_K_XL across two shards),
downloaded 2026-12-29 as standard stock weights outside the repo's 12–24 GB
desktop scope. Installed llama.cpp `52df7c2` has `src/models/nemochonk.cpp` and
loads it. Tuned stock runner: `nemochonk/nemochonk-nano-95b-a7b-preview.yaml`
(both GPUs; `n_cpu_moe: 24`, `tensor_split: 32,9`, `load_mode: none`,
batch 2048 / ubatch 1024, `reasoning_effort=low`). Steady-state server
benchmark on a 926-token prompt: ~590 tok/s prompt processing and ~43 tok/s
generation (q4_0 KV, 16 threads); naive 16-layer offload was 3.20 pp32 / 9.90
tg8 t/s, and all-CPU+MoE-cache peaked around 39 tok/s generation / 300 tok/s
prompt. The split v16 weights leave 17 MoE layers in CPU RAM and put 11 MoE
layers plus dense/attention on the GPUs (6 MoE layers on 4080, 5 on 3060).
CalicoAlign's patch/converter/fitter do not include `nemochonk` yet.
Header scan found 91 candidate tensors: 37
`attn_output`, 2 dense `ffn_down`, 26 `ffn_down_shexp`, 26 `ffn_down_exps`.
`Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF` has matching
`UD-Q4_K_XL` shards. Attention/dense/shared sites fit existing
`build_lora_mm` hooks after allow-listing; routed `ffn_down_exps` operates in
the 768-dim MoE latent space (`ffn_latent_up` projects back to hidden), so full
coverage needs a combined hidden-output hook and fitter extension. The
512-expert 3D tensors would be heavy to fit.
