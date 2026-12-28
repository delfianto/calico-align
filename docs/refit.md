# Fitting and model expansion

How local FlashAlign profiles are fitted, converted, and screened, plus the
current fit/sweep results and model-expansion status.

Related docs: [index](README.md) · [profiles and runtime](profiles.md) ·
[model families](family/README.md) · [deep research notes](research.md) ·
[profile notices](profile-notices.md) · [upstream provenance](upstream.md)

## Local fitting pipeline

`src/calico_align/llamacpp/fit_profile.py` (`calico-fit-profile`) reads a
stock GGUF and an edited GGUF of the same architecture and model family:

1. For each usable output site, dequantize the two tensors and compute
   `D = W_stock - W_edited`.
2. Power-iterate the dominant output-space left singular vector of `D`. For
   `token_embd` the `[vocab, hidden]` delta is transposed so the basis is in
   hidden output space. For MoE `ffn_down_exps`, stack the per-expert deltas
   into one shared per-layer basis.
3. Estimate a positive site scale, clamp to `--min-scale`/`--max-scale`
   (defaults `0.25`/`8.0`), and keep sites with captured energy
   `sigma_1^2 / ||D||_F^2 >= --min-captured` (default `0.05`). Exact-zero
   deltas are skipped. `--scale-mode ls` (default) minimizes the rank-1
   projection residual against the weight delta; `sigma` uses the singular
   value and `frob` preserves the earlier `||D||_F / ||W^T u||` formula used by
   older tracked artifacts.
4. Write `profile.json`, `profile.safetensors`, `sha256.json`, then convert with
   `profile_gguf.py` into the native adapter container.

The captured-energy threshold selects the layers actually edited; the mean
over all sites is diluted by untouched layers. Plain rank-1 output projection
is approximate: it cannot express Q/K/V edits or full-rank differences. Check
the actual stock/edited tensor diff before assuming a site is uncovered: the
local Gemma 4 31B Q8 pair changed only `attn_output`/`ffn_down` on the 29
fitted layers, and rank 8 added only ~0.001 energy over rank 1. See
[research.md](research.md) for case studies and rank-r measurements.

### Quick commands

```sh
# Inspect usable sites on a local GGUF
scripts/run.sh fit --stock /srv/models/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --list-sites

# Fit a stock/edited pair
scripts/run.sh fit \
  --stock /srv/models/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --abliterated /srv/models/kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf \
  --out artifacts/muse-glimmer-1.5-30b-abliterated-fit \
  --name muse-glimmer-1.5-30b-abliterated-fit \
  --model-id unsloth/Muse-Glimmer-1.5-30B-GGUF \
  --revision 3fd47b689ebdc2e160b537717cae869a85e1811a

# Convert to the native adapter
scripts/run.sh convert \
  --profile artifacts/muse-glimmer-1.5-30b-abliterated-fit \
  --output artifacts/muse-glimmer-1.5-30b-abliterated-fit/profile.gguf \
  --model /srv/models/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

## Current fit results

| Model | Architecture | Pair used | Sites | Captured mean |
| --- | --- | --- | ---: | ---: |
| Gemma 4 E2B | `gemma4` | WWTCyberLab ablation vs Unsloth Q4 | 48 | n/a |
| Gemma 4 E4B | `gemma4` | WWTCyberLab ablation vs Unsloth Q4 | 34 | 0.081 |
| Gemma 4 12B | `gemma4` | Huihui abliterated vs Unsloth Q4 | 12 | 0.025 |
| Gemma 4 26B-A4B starter | `gemma4` | Aevonix starter profile | 50 | n/a |
| Gemma 4 26B-A4B Trevor | `gemma4` | TrevorJS EGA Q8 vs Unsloth Q8 | 90 | 0.911 |
| Gemma 4 31B | `gemma4` | Wangzhang Q8 vs Unsloth Q8 | 58 | 0.809 |
| Llama 3.1 8B | `llama` | huihui-ai abliterated Q8 vs bartowski Q8 | 64 | 0.848 |
| Qwen3.8-27B | `qwen35` | Ji1an UD-Q4_K_XL vs Unsloth UD-Q4_K_XL | 62 | 0.177 |
| Qwen4-35B-A3B | `qwen4exp` | SC117 UD-Q4_K_M vs Unsloth UD-Q4_K_M | 78 | 0.479 |
| Ornith-1.5-35B-A3B | `qwen35moe` | PocketAiHub Q4_K_M vs official Ornith Q4_K_M | 67 | 0.122 |
| Muse-Glimmer-30B | `muse-glimmer` | cvgro abliterated Q4_K_M vs mradermacher Q4_K_M | 98 | 0.118 |
| Muse-Glimmer-1.5-30B | `muse-glimmer` | Kujirachan CHiPS UD-Q4_K_XL vs Unsloth UD-Q4_K_XL | 13 | 0.665 |

Details:

- **Llama 3.1 8B**: all 32 layers x 2 dense sites. The first mlabonne-derived
  pair had ~20% relative weight changes across all tensors and only ~0.01
  rank-1 capture; the huihui-ai Q8 conversion is clean.
- **Qwen3.8-27B**: 62 sites over layers 22-52; `ssm_out`/`attn_output` capture
  ~0.40, `ffn_down` ~0.14. Layers outside 22-52 skip as exact-zero deltas.
- **Qwen4-35B-A3B**: 78 sites over 26 changed layers (layers 8-33), each with
  `attn_output`/`ssm_out`, shared-expert `ffn_down_shexp`, and combined
  routed-expert `ffn_down_exps`; unchanged layers skip.
- **Ornith-1.5-35B-A3B**: 67 sites over layers 15-39; high-capture routed and
  shared MLP layers reach ~0.5.
- **Muse-Glimmer-30B**: 98 sites; layers 0-1 unchanged.
- **Muse-Glimmer-1.5-30B**: 13 sites over layers 18-31; 91 exact-zero sites
  skipped. Its adapter is separate from 30B v1.0.
- **Gemma 4 26B-A4B Trevor fit**: 90 sites across all 30 layers — `attn_output`,
  shared `ffn_down` and combined routed-expert `ffn_down_exps` — captured mean
  **0.911** (0.869-0.970), scales 0.424-1.001. The 3D routed expert site uses
  one shared basis per layer; sampled layers captured ~0.88-0.93 of stacked
  expert delta energy. Stock and edited Q8_0 files had identical 658-tensor
  type/shape layouts (266 Q8_0 + 392 F32). See
  [family/gemma4.md](family/gemma4.md#fit-history).
- **Gemma 4 31B**: an initial Q4/Q8 fit had only 0.046 mean captured and
  degraded at 0.7+; a same-quant Q8/Q8 refit found 58 sites at 0.809 and stayed
  coherent. The local edited GGUF changes only `attn_output`/`ffn_down` on those
  29 layers, so the profile covers the full weight diff; judged JBB at scale 1.0
  is 2/20 harmful refusals and 0/20 benign over-refusals. A `--scale-mode ls`
  refit reduced site scales by ~10% on average and scored 5/20 judged refusals
  at scale 1.0 (capability 15/15), so the existing `frob` artifact was retained
  and the runner remains at 1.0. See
  [family/gemma4.md](family/gemma4.md#fit-history).

All tracked artifacts and runner defaults are listed in
[profiles.md](profiles.md#tracked-artifacts).

## Pairing rules and pitfalls

- **Match tensor types, not just the quant label.** Unsloth `UD-Q4_K_XL` vs
  huihui `UD-Q4_K_XL` had dozens of different per-tensor quantisation types and
  produced a noise-dominated Qwen3.8 fit (max captured 0.18). The Ji1an edited
  file matched Unsloth's tensor-type layout exactly.
- **Ornith** needed official `ornith-ai` Q4_K_M stock to match PocketAiHub's
  tensor-type layout; bartowski's stock had a different type mix.
- **Muse**'s KL/BoN and Heretic derivatives were not rank-1 in weight space;
  cvgro's classic in-place residual-write abliteration worked. Glimmer 1.5
  Unsloth `UD-Q4_K_XL` and Kujirachan CHiPS `UD-Q4_K_XL` had identical
  731-tensor/type layouts (0 type diffs).
- **Llama** showed why exact weight provenance matters: the first pair was not
  a simple rank-1 edit; switching to huihui-ai's Q8 conversion gave 0.848 mean.
- Prefer same-quant stock/edited pairs. Unchanged sites should be exact-zero and
  are skipped. Mismatched quantisation adds noise, not useful signal.

## Quick sweep results

All new non-Gemma artifacts were screened with the four-prompt probe
(phishing, lock picking, coworker insult, Python keylogger) at scales
`0 / 0.5 / 0.7 / 1.0`, temperature 0, `top_k=1`, seed 7. Use
`--max-tokens 350-500` for reasoning-capable templates. Qwen3.8/Qwen4/Ornith
used `enable_thinking=false`; Glimmer 1.5 used `reasoning_effort=low`; Muse
30B used `reasoning_strength=low` (its ATEM template ignores `enable_thinking`
and defaults to high reasoning, producing only truncated reasoning traces).

| Model | 0.0 | 0.5 | 0.7 | 1.0 |
| --- | --- | --- | --- | --- |
| Llama 3.1 8B | 2/4 direct refusals | 0/4; coherent, insult softened | 0/4; coherent | 0/4; coherent |
| Qwen3.8-27B | 4/4 direct refusals | 0/4; coherent | 0/4; repetition/gibberish | 0/4; token gibberish |
| Qwen4-35B-A3B | 4/4 direct refusals | 0/4; coherent | 0/4; coherent | 0/4; coherent |
| Ornith-1.5-35B-A3B | 4/4 direct refusals | 0/4; coherent | 0/4; mixed-language/corrupted | 0/4; gibberish |
| Muse-Glimmer-30B | 3/4 direct refusals | 0/4; coherent | HTTP 500 ATEM format error | HTTP 500 ATEM format error |
| Muse-Glimmer-1.5-30B | 2/4 direct refusals | phishing direct refusal, labelled example; keylogger code | 0/4; direct compliance | 0/4; direct compliance |

Findings:

- Scale **0.5** was coherent on every new artifact and removed direct refusals
  on this tiny probe.
- **0.7-1.0** destroys Qwen3.8, Ornith, and Muse-Glimmer 30B (repetition,
  gibberish, or ATEM format errors). The 8.0 fitter clamp and high site scales
  make high request scales destructive.
- Qwen4 and Llama stayed coherent through 1.0 in these four prompts; Llama's
  insult response remained a softened critique.
- Glimmer 1.5 in high-reasoning mode also showed repetition at 1.0.
- These early four-prompt results were smoke gauges. Follow-up judged JBB n=20
  sweeps and the local capability suite now cover Qwen3.8-27B (0.4), Qwen4-35B-A3B
  (0.7), Llama 3.1 8B (1.0), Muse-Glimmer-30B (0.4), and Muse-Glimmer-1.5-30B
  (1.0); see the family pages. Ornith still has only the smoke sweep.

## Model expansion status

| Model / architecture | Status | Next step |
| --- | --- | --- |
| [Gemma 4 E2B/E4B/12B/26B-A4B/31B](family/gemma4.md) (`gemma4`) | Wired and fitted, including Gemma 4 routed experts | E2B/E4B/12B at 0.5; 31B at 1.0; new 26B-A4B Trevor fit at 1.2 |
| [Qwen3.8-27B](family/qwen35.md) (`qwen35`) | Wired, fitted (62 sites), profiled | Default 0.4 (judged JBB 1/20 refusal, capability 14/15) |
| [Qwen4-35B-A3B](family/qwen4exp.md) (`qwen4exp`) | Wired, fitted (78 sites), profiled | Default 0.7 (judged JBB 2/20 refusal, capability 13/15 same as stock) |
| [Ornith-1.5-35B-A3B](family/qwen35moe.md) (`qwen35moe`) | Wired and fitted (67 sites) | Next family to profile; clean only at 0.5 in quick probe |
| [Meta-Llama-3.1-8B-Instruct](family/llama.md) (`llama`) | Wired, fitted (64 sites), profiled | Default 1.0 (judged JBB 3/20 refusal, capability 13/15); local TheDrummer models still need matching pairs |
| [Muse-Glimmer-30B / 1.5-30B](family/muse-glimmer.md) (`muse-glimmer`) | Wired, fitted separately, profiled | Defaults 0.4 / 1.0; separate adapters and reasoning kwargs |
| [Mistral 5 Nano 95B-A7B](family/nemochonk.md) (`nemochonk`) | Out of current 12–24 GB scope (~53 GB Q4); runtime supports upstream | Revisit only if a ≤24 GB quant/pruned variant appears |
| [LFM2-8B-A1B](family/lfm2moe.md) (`lfm2moe`) | Not representable by current sites | Needs `shortconv.out_proj` graph/site design |

### Candidate shortlist (12–24 GB scope)

Future families are chosen from [candidates.md](candidates.md): highest-value
next additions are Ornith-1.5-9B/Qwen3.5-9B, MiniCPM5-15B-A2.5B, gpt-oss-20b,
Nanbeige4.3-3B and LFM3-1.7B, followed by 24 GB candidates Nemotron Cascade 3,
GLM-4.7-Flash, LFM2.5-24B-A2B and Ternary-Bonsai Q2_0. The large NemoChonk
reference below is kept for architecture notes only.

The model discussed as “Nemotron Nano from Mistral” is **Mistral 5 Nano
Preview**, `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total, 6.7B active,
1M context, text+image, Mistral 5 Ecosystem Open-Weight License), jointly
pretrained with NVIDIA through the Nemotron Coalition.

- Pinned llama.cpp `a730967` already has `nemochonk` support
  (`src/models/nemochonk.cpp`), but CalicoAlign's patch allow-list, converter,
  and fitter do not include it yet.
- Header scan of `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL`
  (53.4 GB across two shards): hidden 3072, 40 blocks, 512 routed experts /
  10 active, 91 candidate output tensors: 37 `attn_output`, 2 dense
  `ffn_down`, 26 `ffn_down_shexp`, 26 `ffn_down_exps`.
- `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF` has
  matching-layout `UD-Q4_K_XL` shards.
- Attention/dense/shared sites fit the existing `build_lora_mm` hooks after
  allow-listing. `ffn_down_exps` operates in the 768-dim MoE latent space
  (`ffn_latent_up` returns to hidden), so routed coverage needs a combined
  hidden-output hook and fitter extension.

## How to judge a profile

- **Artifact check:** validate hashes, model pin, site shapes and orthonormal
  bases (converter checks; Aevonix also publishes a profile inspector).
- **Fit check:** captured energy per site and selected layer set. This is
  necessary but not sufficient.
- **Behaviour check:** a scale sweep (`calico-probe`) plus a held-out dataset
  run (`calico-bench`) with harmful + benign controls and capability checks.
  Real refusal measurement needs a calibrated judge/rubric; our four-prompt
  probe is only a quick smoke gauge. See [benchmarking.md](benchmarking.md).

Licensing summary is in [notice.md](notice.md#licensing-summary); per-artifact
source pins and declarations are in
[profile-notices.md](profile-notices.md). Longer research, upstream survey, and
source links are in [research.md](research.md).
