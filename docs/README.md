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

- Engine package revision `1798349421.a730967-3` adds the Gemma 4 routed-expert
  hook to the local FlashAlign patch (package built under
  `/srv/build/llama-cpp-build/arch/pkg`; `llama-server 1.2.0-dev`, commit
  `a730967`).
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
  The non-Gemma artifacts have only quick four-prompt gauges so far;
  **no default runner scale is set** for them.
  On those probes scale `0.5` was coherent across all; `0.7-1.0` broke
  Qwen3.8, Ornith and Muse-Glimmer, while Qwen4 and Llama stayed coherent.
  These are smoke gauges, not real refusal/capability benchmarks.
- Next candidate: Mistral 5 Nano / NemoChonk (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).
  Runtime `nemochonk` support exists upstream, but CalicoAlign allow-list and
  fitter support are not wired yet; see [refit.md](refit.md#model-expansion-status).
