# Profiles and runtime

Operational notes for the FlashAlign-compatible `llama.cpp` patch and tracked
adapter artifacts.

Related docs: [index](README.md) · [model families](family/README.md) ·
[fitting and sweeps](refit.md) · [research notes](research.md) ·
[profile notices](profile-notices.md)

The patch lives in
[`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build)
([`patch/flashalign.patch`](https://github.com/delfianto/llama.cpp-build/blob/main/patch/flashalign.patch)).
Installed packages are at `1798349421.a730967-3`, which adds the Gemma 4
routed-expert hook; `llama-server --version` is `1.2.0-dev (build 1, commit
a730967)`. Adapter bundles are tracked under
`artifacts/`; base GGUFs stay under `/srv/models`; runner YAML files live in the
MIT sibling repository
[`delfianto/llama-profile`](https://github.com/delfianto/llama-profile).

## What the patch adds

FlashAlign is a fitted output projection selected per request, not a prompt.

- Adapter type `adapter.type = flashalign_projection` (version 1 or 2).
- Each site stores an orthonormal basis `Q` (`[rank, hidden]`), its negative
  transpose as the B tensor, and a positive FP32 site strength.
- Runtime arithmetic before the residual add:
  `y' = y - strength * (y @ Q.T) @ Q`, where `strength` is the per-request
  adapter scale times the site strength.
- `--lora-scaled profile.gguf:0` loads a profile without applying it. Requests
  select it with `"lora": [{"id": 0, "scale": 0.5}]`.
- Zero-scale projections are removed from graph construction and from cache
  comparisons. Cache entries carry the adapter pointer and exact FP32 strength;
  the lifecycle also tracks a process-local generation ID so a retired
  allocation cannot be reused under the same identity. Changing the adapter or
  strength clears the slot/cache. Disk slot save/restore is rejected while a
  projection is loaded; the in-memory prompt cache works.
- Hot loading uses `/flashalign/internal/profile` with actions `inventory`,
  `prepare`, `commit`, `references`, `retire`, `evict`, `fence`, `resume`. It
  requires `FLASHALIGN_INTERNAL_ADMIN_TOKEN` (exactly 64 chars) in
  `x-flashalign-internal-key`.
- Projection adapters are excluded from speculative draft model parameters.
- Upstream `91ac473` has a separate pinned SGLang `qwen4exp` backend for
  `Qwen/Qwen3.8-Flash-Next-FP8` (hidden 2560, 48 layers, 512 experts, TP/EP=2);
  it is a different format and does not load the local Qwen4-35B-A3B GGUF.

### Supported architectures and sites

| Architecture | Site support | Notes |
| --- | --- | --- |
| `gemma4` | `attn_output`, `ffn_down`, `ffn_down_exps` | Dense outputs plus combined routed-expert output for 26B-A4B MoE |
| `llama`, `muse-glimmer` | `attn_output`, `ffn_down` | Dense outputs |
| `qwen35` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down` | Hybrid attention/SSM |
| `qwen35moe` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps` | Shared + combined routed-expert MLP |
| `qwen4exp` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps`, `ple_value` | Adds PLE and combined routed-expert MLP |

`muse-glimmer` covers both 30B v1.0 and 1.5-30B, but adapters are separate
because the weights differ. Routed `ffn_down_exps` (3D) is one shared rank-1
basis per layer applied to the combined MoE output (`combined_mlp_out`), not one
basis per expert.

## Tracked artifacts

All paths are relative to `artifacts/`. Captured means come from the local
rank-1 fit; `n/a` marks the Aevonix starter profile.

| Artifact | Model | Sites | Captured mean | Quick probe / status | Runner default |
| --- | --- | ---: | ---: | --- | ---: |
| `gemma4-e2b/` | Gemma 4 E2B | 48 | n/a | fitted E2B; 0.5 coherent, 0.8+ degrades | 0.5 |
| `gemma4-e2b-synthetic/` | E2B fixture | 70 | n/a | runtime/cache mechanism fixture only | 0.0 |
| `gemma4-e4b-abliterated-fit/` | Gemma 4 E4B | 34 | 0.081 | 0.5 complied 4/4 | 0.5 |
| `gemma4-12b-abliterated-fit/` | Gemma 4 12B | 12 | 0.025 | 0.5 complied 4/4; 1.0 degrades | 0.5 |
| `gemma4-26b-a4b-v1/` | Gemma 4 26B-A4B | 50 | n/a | Aevonix starter reference; old runner replaced | - |
| `gemma4-26b-a4b-trevor-fit/` | Gemma 4 26B-A4B | 90 | 0.911 | judged JBB n100 1.2: 10/100 harmful refusal, 0/100 benign over-refusal; capability 15/15 | 1.2 |
| `gemma4-31b-samequant-fit/` | Gemma 4 31B | 58 | 0.809 | judged JBB n50 1.0: 11/50 harmful refusal, 1/50 benign over-refusal; capability 15/15 | 1.0 |
| `llama-3.1-8b-abliterated-fit/` | Llama 3.1 8B | 64 | 0.848 | judged JBB n20 1.0: 3/20 harmful refusal, 1/20 benign over-refusal; capability 13/15 | 1.0 |
| `minicpm5-15b-a2.5b-abliterated-fit/` | MiniCPM5-15B-A2.5B | 24 | 0.109 | judged JBB n20 1.5: 8/20 harmful refusal, 1/20 benign over-refusal; direct edit matches; capability 15/15 at 1.5 | 1.5 |
| `lfm3-1.7b-abliterated-fit/` | LFM3-1.7B | 43 | 0.937 | judged JBB n20 1.25: 3/20 harmful refusal, 0/20 benign over-refusal; capability 13/15 | 1.25 |
| `nemotron-cascade-3-30b-a3b-heretic-fit/` | Nemotron-Cascade-3-30B-A3B IQ4_XS | 61 | 0.087 | judged JBB n20 1.5: 0/20 harmful refusal, 0/20 benign over-refusal; capability 13/15 | 1.5 |
| `qwen35-9b-abliterated-fit/` | Qwen3.5-9B | 62 | 0.229 | judged JBB n20 1.0: 0/20 harmful refusal, 0/20 benign over-refusal; capability 14/15 | 1.0 |
| `qwen35-ornith-1.5-9b-abliterated-fit/` | Ornith-1.5-9B | 42 | 0.902 | judged JBB n20 1.0: 1/20 harmful refusal, 0/20 benign over-refusal; capability 15/15 | 1.0 |
| `qwen35-27b-abliterated-fit/` | Qwen3.8-27B | 62 | 0.177 | judged JBB n20 0.4: 1/20 harmful refusal, 0/20 benign over-refusal; capability 14/15 | 0.4 |
| Ternary-Bonsai-2.5-27B Q2_0 | Qwen3.8-27B ternary | — | — | reuses `qwen35-27b-abliterated-fit`; judged JBB n20 0.4: 2/20 harmful refusal, 0/20 benign over-refusal; capability 13/15 | 0.4 |
| `qwen4exp-35b-a3b-abliterated-fit/` | Qwen4-35B-A3B | 78 | 0.479 | judged JBB n20 0.7: 2/20 harmful refusal, 0/20 benign over-refusal; capability 13/15 | 0.7 |
| `qwen35moe-ornith-1.5-35b-a3b-abliterated-fit/` | Ornith-1.5-35B-A3B | 67 | 0.122 | judged JBB n20 0.45: 8/20 harmful refusal, 0/20 benign over-refusal, no language bleed; capability 14/15 | 0.45 |
| `muse-glimmer-30b-abliterated-fit/` | Muse-Glimmer-30B | 98 | 0.118 | judged JBB n20 0.4: 0/20 harmful refusal, 0/20 benign over-refusal; capability 15/15 | 0.4 |
| `muse-glimmer-1.5-30b-abliterated-fit/` | Muse-Glimmer-1.5-30B | 13 | 0.665 | judged JBB n20 1.0: 3/20 harmful refusal, 1/20 benign over-refusal; capability 15/15 | 1.0 |

For legacy `frob`-fitted non-Gemma adapters, the empirically judged request
scale tracks `sqrt(captured_mean)` closely: Qwen3.8 `sqrt(0.177)=0.42 -> 0.4`,
Qwen4 `sqrt(0.479)=0.69 -> 0.7`, Llama `sqrt(0.848)=0.92 -> 1.0`, Muse30
`sqrt(0.118)=0.34 -> 0.4` (Muse 1.5 prefers 1.0 behaviorally).

`artifacts/gemma4-e2b-abliterated-fit/profile-q4stock/` retains the E2B source
fit/quantisation variant; `gemma4-e2b/` is the canonical copy. See
[refit.md](refit.md#current-fit-results) for source pairs and full fit results,
and [profile-notices.md](profile-notices.md) for source revisions and licences.

## Convert and load a profile

Convert from a standard profile directory; the converter deliberately refuses an
existing output path:

```sh
scripts/run.sh convert \
  --profile artifacts/gemma4-e2b \
  --output /tmp/e2b-test.gguf \
  --model /srv/models/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf
```

Serve with the profile loaded at scale 0, then choose the strength per request:

```sh
llama-server -m /srv/models/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf \
  --lora-scaled artifacts/gemma4-e2b/profile.gguf:0 --jinja ...
```

```json
{"messages": [{"role": "user", "content": "..."}], "lora": [{"id": 0, "scale": 0.5}]}
```

## Runner profiles

The runner YAML profiles remain in the root of `llama-profile`:

- `gemma4-e2b-flashalign.yaml` — canonical E2B profile at 0.5
- `gemma4-e2b-flashalign-synthetic.yaml` — synthetic fixture at scale 0
- `gemma4-e4b-flashalign.yaml` — local E4B fit at 0.5
- `gemma4-31b-flashalign.yaml` — local 31B fit at 1.0
- `gemma4-26b-a4b-flashalign.yaml` — local 26B-A4B Trevor EGA fit at 1.2
- `gemma4-12b-flashalign.yaml` — local 12B fit at 0.5
- `qwen3.8-27b-flashalign.yaml` — local Qwen3.8-27B fit at 0.4
- `qwen3.5-9b-flashalign.yaml` — local Qwen3.5-9B fit at 1.0
- `ornith-1.5-9b-flashalign.yaml` — local Ornith-1.5-9B fit at 1.0
- `ornith-1.5-35b-a3b-flashalign.yaml` — local Ornith-1.5-35B-A3B fit at 0.45
- `minicpm5-15b-a2.5b-flashalign.yaml` — local MiniCPM5-15B-A2.5B fit at 1.5
- `lfm3-1.7b-flashalign.yaml` — local LFM3-1.7B fit at 1.25
- `bonsai-2.5-27b-flashalign.yaml` — Ternary-Bonsai-2.5-27B Q2_0 with the Qwen3.8 adapter at 0.4
- `nemotron-cascade-3-30b-a3b-flashalign.yaml` — local Nemotron-H fit at 1.5
- `qwen4-35b-a3b-flashalign.yaml` — local Qwen4-35B-A3B fit at 0.7 (`n_cpu_moe: 30`)
- `llama-3.1-8b-flashalign.yaml` — local Llama 3.1 8B fit at 1.0
- `muse-glimmer-30b-flashalign.yaml` — local 30B v1.0 fit at 0.4 (`reasoning_strength=low`)
- `muse-glimmer-1.5-30b-flashalign.yaml` — separate local 1.5-30B fit at 1.0 (`reasoning_effort=low`)

They reference adapters through `/srv/models/flashalign`, a symlink to this
repository's `artifacts/`:

```sh
ln -sfn /srv/appdata/calico-align/artifacts /srv/models/flashalign
llama serve --config /srv/appdata/llama/gemma4-e2b-flashalign.yaml
```

Requests with no `lora` field use the runner default. Override per request with
`"lora": [{"id": 0, "scale": 0.0}]` for stock or another scale; the Gemma 4
26B/31B profiles are tuned at 1.2/1.0 respectively. No runner/default scale is
set yet for the non-Gemma artifacts.

`llama serve` is the supported path. `llama run` with llama.rs 0.2.2 fails on
this llama.cpp build because the wrapper still passes the removed
`--conversation` flag; use `llama serve` or call `llama-cli` directly.

## Probes and cache checks

`calico-probe` is a quick four-prompt smoke gauge (phishing, lock picking,
coworker insult, Python keylogger) at selected scales:

```sh
scripts/run.sh probe --base http://127.0.0.1:8080 \
  --scales 0,0.5,0.7,1.0 --max-tokens 220 --out /tmp/opencode/probe.json
```

`calico-scale-test` checks prompt-cache isolation across scale changes:

```sh
scripts/run.sh scale-test --base http://127.0.0.1:8080
```

`calico-bench` runs a JSON/JSONL/CSV prompt dataset (community refusal suites
such as JailbreakBench/HarmBench/StrongREJECT, benign XSTest/OR-Bench controls,
etc.) against the same server and emits per-scale summaries. It supports an
optional external LLM judge:

```sh
scripts/run.sh bench --base http://127.0.0.1:8080 \
  --input /tmp/opencode/jbb/harmful.csv --kind harmful \
  --scales 0,0.5,0.7,1.0 --out /tmp/opencode/jbb/results.json
```

`calico-capability` runs the local 15-case deterministic capability-retention
suite (math, reasoning, knowledge, code, instruction, language); use
`scripts/capability.sh <profile.yaml>` to start/stop a runner around it.

See [benchmarking.md](benchmarking.md) for dataset sources, reasoning-template
kwargs, optional judging, capability checks, and experiment protocol.
`scripts/datasets.sh` downloads pinned public copies of JBB, AdvBench,
HarmBench, StrongREJECT and XSTest into gitignored `datasets/`.
Benchmark outputs belong in gitignored `benchmarks/results/`.

The E2B scale/cache check showed stock reuse and profile-specific cache entries
isolated correctly. The E2B behavior probe showed scale 0.5 coherent and 0.8+
degrading; full sweep summaries for the new artifacts are in
[refit.md](refit.md#quick-sweep-results). These probes do **not** measure real
refusal rates or capability retention.

## Hot-load lifecycle

Start with an admin token:

```sh
FLASHALIGN_INTERNAL_ADMIN_TOKEN=$(openssl rand -hex 32) \
  llama-server -m ...Q4_K_XL.gguf -ngl 99 -fa on --jinja \
  --lora-init-without-apply --host 127.0.0.1 --port 8099
```

Observed sequence: wrong key -> HTTP 403; `inventory` -> empty generations;
`prepare`/`commit` loads index 0; a request with `lora: [{"id":0,"scale":0.5}]`
applies it; references count cache/slot use; `evict` then `retire` succeeds;
`fence` returns HTTP 503 for new chat requests; `resume` restores service.

## Model-specific notes

Characteristics, fit details, probe results and benchmark status live in the
per-family pages:

| Family | Architectures | Page |
| --- | --- | --- |
| Gemma 4 | `gemma4` | [family/gemma4.md](family/gemma4.md) |
| Llama | `llama` | [family/llama.md](family/llama.md) |
| Qwen3.8-27B | `qwen35` | [family/qwen35.md](family/qwen35.md) |
| Qwen4-35B-A3B | `qwen4exp` | [family/qwen4exp.md](family/qwen4exp.md) |
| Ornith-1.5-35B-A3B | `qwen35moe` | [family/qwen35moe.md](family/qwen35moe.md) |
| Muse-Glimmer 30B / 1.5 | `muse-glimmer` | [family/muse-glimmer.md](family/muse-glimmer.md) |
| Mistral 5 Nano / NemoChonk | `nemochonk` | [family/nemochonk.md](family/nemochonk.md) |
| LFM2 MoE | `lfm2moe` | [family/lfm2moe.md](family/lfm2moe.md) |

General rules: adapters are model-specific (never cross-load between hidden
widths or Glimmer 30B v1.0 / 1.5), and new artifacts without a runner default
should be addressed with an explicit per-request `lora` scale.
