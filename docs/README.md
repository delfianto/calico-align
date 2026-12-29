# Documentation

Operational documentation for `calico-align`, the AGPL-3.0-only companion to
Aevonix FlashAlign for local `llama.cpp` profiles.

Model-specific details live in each artifact directory's `README.md`:
fit target and source pair, fit metrics, benchmark/capability results, runner
configuration, and licence/provenance notes. This page is the catalog.

## Model catalog

| Model | Artifact | Runner (`llama-profile`) | Default scale | Status |
| --- | --- | --- | ---: | --- |
| NVIDIA Nemotron-Labs Dory2.0-4B | [`dory2-4b`](../artifacts/dory2-4b/README.md) | `dory/dory2-4b.yaml` | 3.0 | 16-site CHiPS output fit (10 FFN + 4 GDP + 2 attention); judged JBB n20 at 3.0: 3/20 harmful refusal, 0/20 benign, capability 14/15. |
| KRAFTON Raon-1-nano | [`raon-1-nano`](../artifacts/raon-1-nano/README.md) | `raon/raon-1-nano.yaml` | 2.5 | 34-site classic single-direction fit (17 attn + 17 FFN); judged JBB n20 at 2.5: 2/20 harmful refusal, 0/20 benign over-refusal, capability 11/15. |
| SenseNova-Loop-9B Preview | [`sensenova-loop-9b-preview`](../artifacts/sensenova-loop-9b-preview/README.md) | `sensenova/sensenova-loop-9b-preview.yaml` | 1.5 | Rank-4 classic 4-pass output fit (60 sites, converted Preview GGUF); judged JBB n20 at 1.5: 4/20 harmful refusal, 4/20 benign over-refusal, capability 15/15. |
| Gemma 4 E2B | [`gemma4-e2b`](../artifacts/gemma4-e2b/README.md) | `gemma/gemma4-e2b.yaml` | 0.5 | Fitted; quick probe/cache tested; heuristic JBB pilot only. |
| Gemma 4 E4B | [`gemma4-e4b`](../artifacts/gemma4-e4b/README.md) | `gemma/gemma4-e4b.yaml` | 0.5 | Fitted; probe + heuristic JBB pilot only. |
| Gemma 4 12B | [`gemma4-12b`](../artifacts/gemma4-12b/README.md) | `gemma/gemma4-12b.yaml` | 0.5 | Fitted; probe + heuristic JBB pilot only. |
| Gemma 4 26B-A4B | [`gemma4-26b-a4b`](../artifacts/gemma4-26b-a4b/README.md) | `gemma/gemma4-26b-a4b.yaml` | 1.2 | 90-site fit incl. routed experts; judged JBB n100, capability 15/15. |
| Gemma 4 31B | [`gemma4-31b`](../artifacts/gemma4-31b/README.md) | `gemma/gemma4-31b.yaml` | 1.0 | 58-site same-quant fit; judged JBB n50, capability 15/15. |
| Meta-Llama-3.1-8B-Instruct | [`llama-3.1-8b`](../artifacts/llama-3.1-8b/README.md) | `llama/llama-3.1-8b.yaml` | 1.0 | 64-site Q8/Q8 fit, now on Unsloth UD-Q8_K_XL; judged JBB n20, capability 13/15. |
| Qwen3.8-27B | [`qwen3.8-27b`](../artifacts/qwen3.8-27b/README.md) | `qwen/qwen3.8-27b.yaml` | 0.4 | 62-site fit; judged JBB n20, capability 14/15. |
| Qwen3.5-9B | [`qwen3.5-9b`](../artifacts/qwen3.5-9b/README.md) | `qwen/qwen3.5-9b.yaml` | 1.0 | 62-site fit; judged JBB n20, capability 14/15. |
| Qwen4-35B-A3B | [`qwen4-35b-a3b`](../artifacts/qwen4-35b-a3b/README.md) | `qwen/qwen4-35b-a3b.yaml` | 0.7 | 78-site fit incl. combined routed MLP; judged JBB n20, capability 13/15. |
| GPT-OSS-20B | [`gpt-oss-20b`](../artifacts/gpt-oss-20b/README.md) | `gpt/gpt-oss-20b.yaml` | 1.25 | 22-site Heretic non-ARA output fit (19 attn + 3 weak expert sites), now on Unsloth UD-Q4_K_XL; judged JBB n20 low-effort 0/20, capability 13/15 at default (15/15 at 1.5). |
| Ornith-1.5-9B | [`ornith-1.5-9b`](../artifacts/ornith-1.5-9b/README.md) | `ornith/ornith-1.5-9b.yaml` | 1.0 | 42-site Q8/Q8 fit, now on bartowski Q4_K_M with external protolabs MTP draft; judged JBB n20 2/20 harmful refusal, capability 13/15 at default. |
| Ornith-1.5-35B-A3B | [`ornith-1.5-35b-a3b`](../artifacts/ornith-1.5-35b-a3b/README.md) | `ornith/ornith-1.5-35b-a3b.yaml` | 0.45 | 67-site fit incl. routed/shared MoE, now on bartowski Q4_K_M; judged JBB n20 6/20 harmful refusal, capability 14/15. |
| MiniCPM5-15B-A2.5B | [`minicpm5-15b-a2.5b`](../artifacts/minicpm5-15b-a2.5b/README.md) | `minicpm/minicpm5-15b-a2.5b.yaml` | 1.5 | 24-site attention fit, now on bartowski Q4_K_M; judged JBB n20 10/20 harmful refusal, 0/20 benign, capability 15/15 at default. |
| LFM3-1.7B | [`lfm3-1.7b`](../artifacts/lfm3-1.7b/README.md) | `lfm/lfm3-1.7b.yaml` | 1.25 | 43-site attention/FFN/shortconv fit, now on bartowski Q8_0; judged JBB n20 3/20 harmful refusal, capability 13/15. |
| Muse-Glimmer-30B | [`muse-glimmer-30b`](../artifacts/muse-glimmer-30b/README.md) | `muse/muse-glimmer-30b.yaml` | 0.4 | 98-site fit; judged JBB n20, capability 15/15. |
| Muse-Glimmer-1.5-30B | [`muse-glimmer-1.5-30b`](../artifacts/muse-glimmer-1.5-30b/README.md) | `muse/muse-glimmer-1.5-30b.yaml` | 1.0 | 13-site fit; judged JBB n20, capability 15/15. |
| Nemotron Labs Cascade 3 30B-A3B | [`nemotron-cascade-3-30b-a3b`](../artifacts/nemotron-cascade-3-30b-a3b/README.md) | `nemotron/nemotron-cascade-3-30b-a3b.yaml` | 1.5 | 61-site fit incl. Mamba `ssm_out` + MoE, now on bartowski Q4_K_M; judged JBB n20 2/20 harmful refusal, capability 12/15 at default. |
| Ternary-Bonsai-2.5-27B Q2_0 | reuses [`qwen3.8-27b`](../artifacts/qwen3.8-27b/README.md#ternary-bonsai-q20-same-adapter) | `bonsai/bonsai-2.5-27b.yaml` | 0.4 | Packed Qwen3.8-27B; judged JBB n20, capability 13/15. |

Official Unsloth GGUF weights are used wherever Unsloth publishes them: Gemma 4
family, Qwen3.5-9B, Qwen3.8-27B, Qwen4-35B-A3B, Muse-Glimmer 30B/1.5-30B,
GPT-OSS-20B, Llama 3.1 8B, and NemoChonk 95B. Where Unsloth has no release,
bartowski GGUF quants are used where published (Ornith 1.5 9B/35B, MiniCPM5,
Nemotron-Cascade-3, LFM3, and custom/RP merges including all TheDrummer
profiles, Artemis, and Cydonia). Zerofata, Irrlicht, and loop merges keep their
upstream quantisers where bartowski has no release.

Artifacts are tracked under `artifacts/<model>/`; there is one plain model-name

## Speculative decoding

Native draft heads are configured on runner profiles for every locally
supported model:

- **MTP (`draft-mtp`)**: Gemma 4 E2B/E4B/12B/26B-A4B/31B (separate
  `gemma4-assistant` heads), Qwen3.8-27B (embedded MTP), Qwen3.5-9B
  (MTP-preserved target variant), Qwen4-35B-A3B (embedded), Ornith-1.5-9B
  (MTP-preserved target variant), Ornith-1.5-35B-A3B (embedded), and
  Ternary-Bonsai-2.5-27B Q2_0 (MTP-preserved target variant).
- **DFlash2 (`draft-dflash2`)**: LFM3-1.7B, Muse-Glimmer-1.5-30B, and
  TheDrummer Amuse-Glummer 30B.
- Gemma 4 roleplay finetunes and ComfyUI captioner/assistant services also use
  the matching Gemma 4 MTP heads; the stock-adapter RP profiles and captioner
  paths enable MTP per profile.
- **No native speculative head configured**: Muse-Glimmer-30B v1.0, Llama 3.1
  8B, MiniCPM5-15B-A2.5B, and Nemotron-Cascade-3-30B-A3B (no GGUF MTP/DFlash
  head available; an upstream Nemotron MTP variant is MLX-only).

Each artifact README records the exact `speculative:` block, draft-head/model
files, and coding/sky-blue test results. Raw prompt outputs, timings, and
server logs are stored locally under `benchmark/result/<family>/speculative-*`
with per-family `speculative-summary.json` (gitignored).

### Unshipped and candidate models

Research notes, blocked models, in-progress downloads, and future candidates
live in [candidates.md](candidates.md):

- **Nanbeige4.3-3B** — output-only projection is insufficient for the
  available norm-preserving full-rank edit. GPT-OSS-20B is now supported using
  the clean output-only Heretic non-ARA edit.
- **LFM2.5-24B-A2B / GLM-4.7-Flash** — architecture/site support and matching
  stock/edit pairs verified; downloads paused partway with resumable `.part`
  files.
- **LFM3-Omni-2B**, **Mistral 5 Nano / NemoChonk 95B-A7B**, Dory2.0-4B,
  loyal-6gb, and others — watchlist or outside the 12–24 GB scope.
  NemoChonk now has a tuned stock `llama-profile` runner
  (`mistral/nemochonk-nano-95b-a7b-preview.yaml`), but no CalicoAlign
  FlashAlign adapter.

## General documentation

| Document | Read it for |
| --- | --- |
| [profiles.md](profiles.md) | Runtime/patch support, architecture/site support, loading and runner usage, hot-load lifecycle, cache behavior |
| [refit.md](refit.md) | Fitting pipeline, pairing rules, validation workflow, common pitfalls |
| [benchmarking.md](benchmarking.md) | Community refusal/jailbreak datasets, `calico-bench` usage, judge and capability protocol |
| [candidates.md](candidates.md) | 12–24 GB candidate survey, blocked-model notes, remaining shortlist |
| [research.md](research.md) | Upstream survey, historical fit case studies, rank-r and advanced fitting notes |
| [upstream.md](upstream.md) | Pinned FlashAlign commit, imported converter files, upstream sync workflow |
| [notice.md](notice.md) | AGPL attribution, ported MIT code, dependencies, licensing summary |

## Layout highlights

- `artifacts/<model>/README.md` — per-model fit target, provenance, benchmarks,
  capability, runner/default scale, and licence notes.
- `benchmark/dataset/` — local pinned benchmark datasets (gitignored).
- `benchmark/result/` — local benchmark/capability JSON outputs and logs
  (gitignored).
- `../llama-profile` — MIT runner YAML profiles; adapters resolve through
  `<models-dir>/flashalign` symlinked to `artifacts/`.

## Current state (2026-12-30)

- Runtime/patch supports `gemma4`, `llama`, `muse-glimmer`, `qwen35`,
  `qwen35moe`, `qwen4exp`, `minicpm5_moe`, `gpt-oss`, `lfm3`, `nanbeige`,
  `lfm2moe`, `nemotron_h_moe`, and `deepseek2`, including combined routed-expert
  `ffn_down_exps` and LFM shortconv output sites; current installed package
  `1798540500.52df7c2-1` also carries `dory2`, `sensenova_loop`, `raon1nano`,
  and the Nemotron-H `ssm_out` allow-list.
- Twenty artifact directories are tracked (21 catalog entries including
  Ternary-Bonsai Q2_0 reusing Qwen3.8-27B). Judged JBB-Behaviors n=20 (and
  larger controls where noted in the model READMEs) plus local 15-case
  capability checks are recorded in each artifact README.
- Official Unsloth source audit (2026-12-29): all existing local Unsloth GGUF
  files matched current hub revisions; GPT-OSS-20B and Llama 3.1 8B were
  switched from bartowski quants to official Unsloth dynamic quants. QwenPaw
  Flash 9B stock/Heretic weights are downloaded and ready for a fit; the
  NemoChonk 95B-A7B standard stock weights and a tuned dual-GPU stock runner
  (`mistral/nemochonk-nano-95b-a7b-preview.yaml`, ~590 pp / ~43 tg tok/s) are
  present; `nemochonk` is not yet wired into CalicoAlign's adapter tooling.
- Bartowski migration (2026-12-30): Ornith 1.5 9B/35B, MiniCPM5-15B-A2.5B,
  Nemotron-Cascade-3-30B-A3B, and LFM3-1.7B switched to bartowski quants and
  revalidated. Ornith 9B uses the bartowski Q4_K_M target with the protolabs
  MTP-preserved file as external draft. Added TheDrummer Artemis 31B v1.2 and
  Cydonia 24B v4.3 RP profiles with bartowski Q4_K_M quants.
- Fit and benchmark outputs are local and gitignored; only aggregate findings
  and commands live in tracked documentation.
