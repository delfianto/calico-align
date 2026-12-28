# Documentation

Operational documentation for `calico-align`, the AGPL-3.0-only companion to
Aevonix FlashAlign for local `llama.cpp` profiles.

| Document | Read it for |
| --- | --- |
| [profiles.md](profiles.md) | Runtime/patch support, tracked adapter artifacts, loading and runner usage, hot-load lifecycle |
| [family/](family/README.md) | Per-model-family characteristics, artifacts, fit history, probe/sweep, benchmark status |
| [refit.md](refit.md) | Fitting workflow, matched-pair rules, current fit/sweep results, model expansion status |
| [benchmarking.md](benchmarking.md) | Community refusal/jailbreak datasets, `calico-bench` usage, judge and capability protocol |
| [research.md](research.md) | Upstream survey, historical fit case studies, rank-r and advanced fitting notes, sources |
| [profile-notices.md](profile-notices.md) | Per-artifact source pins and model/profile licence declarations |
| [upstream.md](upstream.md) | Pinned FlashAlign commit, imported converter files, upstream sync workflow |
| [notice.md](notice.md) | AGPL attribution, ported MIT code, dependencies, licensing summary |

## Current state (2026-12-28)

- Installed engine: `llama.cpp-git 1798349421.a730967-3`, including the Gemma 4
  routed-expert hook in the local FlashAlign patch (`llama-server 1.2.0-dev`,
  commit `a730967`).
- Supported GGUF architectures: `gemma4`, `llama`, `muse-glimmer`, `qwen35`,
  `qwen35moe`, `qwen4exp`; Gemma 4 MoE now also supports combined
  routed-expert `ffn_down_exps`.
- Tracked adapter artifacts: Gemma 4 E2B/E4B/12B/26B-A4B starter/26B-A4B
  Trevor fit/31B, Llama 3.1 8B, Qwen3.8-27B, Qwen4-35B-A3B,
  Ornith-1.5-35B-A3B, Muse-Glimmer 30B, and Muse-Glimmer 1.5-30B.
- Gemma runners default to scale `0.5` for E2B/E4B/12B, `1.0` for 31B, and
  `1.2` for the new 26B-A4B Trevor fit after judged JBB-Behaviors runs in
  [family/gemma4.md](family/gemma4.md#dataset-benchmark-pilot-2026-12-28).
- Added `calico-capability` and `scripts/capability.sh` for the local
  15-case capability-retention suite; the fitter defaults to least-squares
  (`--scale-mode ls`) scale estimation.
  Non-Gemma runner profiles are now added and judged on JBB n=20 plus the
  capability suite: Qwen3.8-27B at 0.4, Qwen4-35B-A3B at 0.7, Llama 3.1 8B at
  1.0, Muse-Glimmer-30B at 0.4, and Muse-Glimmer-1.5-30B at 1.0. Ornith remains
  on the quick four-prompt probe only; see [family/](family/README.md).
- Next candidate: Mistral 5 Nano / NemoChonk (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).
  Runtime `nemochonk` support exists upstream, but CalicoAlign allow-list and
  fitter support are not wired yet; see [refit.md](refit.md#model-expansion-status).
