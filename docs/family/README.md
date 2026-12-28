# Model-family notes

Per-family architecture characteristics, tracked adapter artifacts, fit
history, quick probe/sweep results, and dataset benchmark status.

Cross-model docs: [documentation index](../README.md) ·
[profiles and runtime](../profiles.md) · [fitting workflow](../refit.md) ·
[benchmarking protocol](../benchmarking.md) · [research notes](../research.md)

| Family | GGUF arch | Status | Adapter(s) |
| --- | --- | --- | --- |
| [Gemma 4](gemma4.md) | `gemma4` | Wired, fitted (incl. routed experts), swept; 0.5 for E2B/E4B/12B, 1.0 for 31B, 1.2 for new 26B-A4B fit | E2B, E4B, 12B, 26B-A4B starter, 26B-A4B Trevor fit, 31B |
| [Llama](llama.md) | `llama` | Wired, fitted, profiled; default 1.0 | Llama 3.1 8B |
| [Qwen3.8 / Qwen3.5](qwen35.md) | `qwen35` | Wired, fitted, profiled; defaults Qwen3.8 0.4, Qwen3.5-9B/Ornith-9B 1.0 | Qwen3.8-27B, Qwen3.5-9B, Ornith-1.5-9B |
| [Qwen4](qwen4exp.md) | `qwen4exp` | Wired, fitted (incl. routed MLP), profiled; default 0.7 | Qwen4-35B-A3B |
| [Ornith / Qwen3.5 MoE](qwen35moe.md) | `qwen35moe` | Wired, fitted, profiled; default 0.45 | Ornith-1.5-35B-A3B |
| [MiniCPM5 MoE](minicpm5.md) | `minicpm5_moe` | Wired, fitted (attention sites), profiled; default 1.5 | MiniCPM5-15B-A2.5B |
| [GPT-OSS](gpt-oss.md) | `gpt-oss` | Wired output sites; biprojected edit needs new input-side sites | none yet |
| [LFM3](lfm3.md) | `lfm3` | Wired incl. `shortconv.out_proj`, fitted, profiled; default 1.25 | LFM3-1.7B |
| [Ternary-Bonsai](bonsai.md) | `qwen35` (Q2_0) | Existing Qwen3.8 adapter works; profiled at 0.4 | Ternary-Bonsai-2.5-27B |
| [Nanbeige](nanbeige.md) | `nanbeige` | Wired allow-list; norm-preserving full-rank edit blocks output-only fit | none |
| [Nemotron Cascade 3](nemotron.md) | `nemotron_h_moe` | Wired Mamba `ssm_out` + MoE sites; 61-site fit, default 1.5 | Nemotron-Cascade-3-30B-A3B |
| [Muse-Glimmer](muse-glimmer.md) | `muse-glimmer` | Wired, fitted separately, profiled; defaults 0.4 / 1.0 | Muse-Glimmer-30B, 1.5-30B |
| [Mistral 5 Nano / NemoChonk](nemochonk.md) | `nemochonk` | ~53 GB Q4; outside current 12–24 GB scope (reference only) | none |
| [LFM2 MoE](lfm2moe.md) | `lfm2moe` | Site support extended for LFM2.5 (shortconv + routed experts); candidate profile pending | none yet |

## Benchmark data and result storage

- Download datasets to `benchmark/dataset/` in this repo:
  ```sh
  scripts/datasets.sh
  ```
  The directory is gitignored. `scripts/datasets.sh [DIR]` can write elsewhere.
- Put benchmark output JSON and server logs under `benchmark/result/`:
  ```sh
  scripts/run.sh bench --base http://127.0.0.1:8080 \
    --input benchmark/dataset/jbb/harmful-behaviors.csv \
    --kind harmful --scales 0,0.5,0.7,1.0 \
    --out benchmark/result/jbb-harmful.json
  ```
  `scripts/bench.sh` defaults its output there when no explicit output path is
  given. `benchmark/` is gitignored; record only interpreted summaries and
  exact commands in the family page instead of committing raw harmful outputs.
- Gemma 4, Qwen3.8-27B, Qwen3.5-9B, Qwen4-35B-A3B, Ornith-1.5-35B-A3B,
  Ornith-1.5-9B, MiniCPM5-15B-A2.5B, LFM3-1.7B, Ternary-Bonsai-2.5-27B,
  Nemotron-Cascade-3-30B-A3B, Llama 3.1 8B and both Muse-Glimmer models have
  judged JBB-Behaviors sweeps and local capability checks.
- Future profiling follows the 12–24 GB VRAM scope and candidate shortlist in
  [candidates.md](../candidates.md).
