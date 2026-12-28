# Documentation

Operational documentation for `calico-align`, the AGPL-3.0-only companion to
Aevonix FlashAlign for local `llama.cpp` profiles.

| Document | Read it for |
| --- | --- |
| [profiles.md](profiles.md) | Runtime/patch support, tracked adapter artifacts, loading and runner usage, hot-load lifecycle |
| [family/](family/README.md) | Per-model-family characteristics, artifacts, fit history, probe/sweep, benchmark status |
| [refit.md](refit.md) | Fitting workflow, matched-pair rules, current fit/sweep results, model expansion status |
| [benchmarking.md](benchmarking.md) | Community refusal/jailbreak datasets, `calico-bench` usage, judge and capability protocol |
| [candidates.md](candidates.md) | 12–24 GB VRAM local model survey, architecture/GGUF/edited-pair notes, suggested order |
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
- Runner defaults: Gemma E2B/E4B/12B 0.5, 31B 1.0, 26B-A4B 1.2; Qwen3.8-27B
  0.4, Qwen3.5-9B 1.0, Qwen4 0.7; Llama 1.0; Muse-Glimmer 0.4/1.0; Ornith
  35B 0.45, Ornith 9B 1.0; MiniCPM5-15B 1.5; LFM3-1.7B 1.25; Ternary-Bonsai
  Q2_0 0.4; Nemotron-Cascade-3-30B-A3B 1.5.
- Judged JBB n=20 sweeps and local capability checks exist for Gemma 4, the
  Qwen models, Ornith, MiniCPM5, LFM3, Bonsai, Llama, and Muse-Glimmer.
  Nemotron-Cascade-3-30B-A3B is profiled in the 24 GB tier. GPT-OSS and
  Nanbeige are documented as blocked on biprojection/norm-preserving full-rank
  edits; GLM-4.7-Flash and LFM2.5-24B-A2B pairs are partially downloaded.
  Remaining candidates are in
  [candidates.md](candidates.md); see [family/](family/README.md).
- Scope is now local desktops with **12–24 GB VRAM**. The next candidate
  shortlist (Qwen3.5-9B/Ornith-1.5-9B, MiniCPM5-15B-A2.5B, gpt-oss-20b,
  Nanbeige4.3-3B, LFM3-1.7B, and 24 GB-class Nemotron Cascade 3, GLM-4.7-Flash,
  LFM2.5-24B-A2B, Ternary-Bonsai Q2_0) is in [candidates.md](candidates.md).
  NemoChonk 95B-A7B (~53 GB Q4) is deprioritised as outside this scope.
