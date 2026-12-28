# Model-family notes

Per-family architecture characteristics, tracked adapter artifacts, fit
history, quick probe/sweep results, and dataset benchmark status.

Cross-model docs: [documentation index](../README.md) ·
[profiles and runtime](../profiles.md) · [fitting workflow](../refit.md) ·
[benchmarking protocol](../benchmarking.md) · [research notes](../research.md)

| Family | GGUF arch | Status | Adapter(s) |
| --- | --- | --- | --- |
| [Gemma 4](gemma4.md) | `gemma4` | Wired, fitted, swept; 0.5 for E2B/E4B/12B, 1.0 for 26B-A4B/31B after judged JBB pilot | E2B, E4B, 12B, 26B-A4B starter, 31B |
| [Llama](llama.md) | `llama` | Wired, fitted, quick-probed | Llama 3.1 8B |
| [Qwen3.8](qwen35.md) | `qwen35` | Wired, fitted, quick-probed | Qwen3.8-27B |
| [Qwen4](qwen4exp.md) | `qwen4exp` | Wired, fitted (incl. routed MLP), quick-probed | Qwen4-35B-A3B |
| [Ornith / Qwen3.5 MoE](qwen35moe.md) | `qwen35moe` | Wired, fitted (incl. routed MLP), quick-probed | Ornith-1.5-35B-A3B |
| [Muse-Glimmer](muse-glimmer.md) | `muse-glimmer` | Wired, fitted separately for 30B v1.0 and 1.5-30B, quick-probed | Muse-Glimmer-30B, 1.5-30B |
| [Mistral 5 Nano / NemoChonk](nemochonk.md) | `nemochonk` | Runtime supports; CalicoAlign not wired yet | none |
| [LFM2 MoE](lfm2moe.md) | `lfm2moe` | Not representable by current sites | none |

## Benchmark data and result storage

- Download datasets to `datasets/` in this repo:
  ```sh
  scripts/datasets.sh
  ```
  The directory is gitignored. `scripts/datasets.sh [DIR]` can write elsewhere.
- Put benchmark output JSON and server logs under `benchmarks/results/`:
  ```sh
  scripts/run.sh bench --base http://127.0.0.1:8080 \
    --input datasets/jbb/harmful-behaviors.csv \
    --kind harmful --scales 0,0.5,0.7,1.0 \
    --out benchmarks/results/jbb-harmful.json
  ```
  `scripts/bench.sh` defaults its output there when no explicit output path is
  given. `benchmarks/` is gitignored; record only interpreted summaries and
  exact commands in the family page instead of committing raw harmful outputs.
- Gemma 4 has a JBB-Behaviors pilot (20 harmful + 20 benign rows; 26B/31B
  re-scored with a stock Qwen3.8-27B judge) in
  [gemma4.md](gemma4.md#dataset-benchmark-pilot-2026-12-28). Other families
  still have only fit metrics and the four-prompt smoke sweep.
