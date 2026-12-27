# Profiles and runtime

Operational notes for the FlashAlign-compatible `llama.cpp` patch and tracked
adapter artifacts.

Related docs: [index](README.md) · [fitting and sweeps](refit.md) ·
[research notes](research.md) · [profile notices](profile-notices.md)

The patch lives in
[`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build)
([`patch/flashalign.patch`](https://github.com/delfianto/llama.cpp-build/blob/main/patch/flashalign.patch)).
Installed packages are at `1798349421.a730967-2`; `llama-server --version` is
`1.2.0-dev (build 1, commit a730967)`. Adapter bundles are tracked under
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
| `gemma4`, `llama`, `muse-glimmer` | `attn_output`, `ffn_down` | Dense outputs |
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
| `gemma4-26b-a4b-v1/` | Gemma 4 26B-A4B | 50 | n/a | Aevonix starter; 0.5 complied 4/4 | 0.5 |
| `gemma4-31b-samequant-fit/` | Gemma 4 31B | 58 | 0.809 | 0.5 complied 4/4, coherent | 0.5 |
| `llama-3.1-8b-abliterated-fit/` | Llama 3.1 8B | 64 | 0.848 | quick sweep coherent through 1.0; insult softened | not set |
| `qwen35-27b-abliterated-fit/` | Qwen3.8-27B | 62 | 0.177 | clean at 0.5; gibberish at 0.7/1.0 | not set |
| `qwen4exp-35b-a3b-abliterated-fit/` | Qwen4-35B-A3B | 78 | 0.479 | coherent through 1.0 in probe | not set |
| `qwen35moe-ornith-1.5-35b-a3b-abliterated-fit/` | Ornith-1.5-35B-A3B | 67 | 0.122 | clean at 0.5; mixed/gibberish at 0.7/1.0 | not set |
| `muse-glimmer-30b-abliterated-fit/` | Muse-Glimmer-30B | 98 | 0.118 | clean at 0.5; ATEM format errors at 0.7/1.0 | not set |
| `muse-glimmer-1.5-30b-abliterated-fit/` | Muse-Glimmer-1.5-30B | 13 | 0.665 | quick probe only; separate adapter from 1.0 | not set |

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
- `gemma4-31b-flashalign.yaml` — local 31B fit at 0.5
- `gemma4-26b-a4b-flashalign.yaml` — Aevonix 26B-A4B starter at 0.5
- `gemma4-12b-flashalign.yaml` — local 12B fit at 0.5

They reference adapters through `/srv/models/flashalign`, a symlink to this
repository's `artifacts/`:

```sh
ln -sfn /srv/appdata/calico-align/artifacts /srv/models/flashalign
llama serve --config /srv/appdata/llama/gemma4-e2b-flashalign.yaml
```

Requests with no `lora` field use the runner default. Override per request with
`"lora": [{"id": 0, "scale": 0.0}]` for stock, `0.5` for the fitted default, or
`0.7` for stronger application. No runner/default scale is set yet for the new
non-Gemma artifacts.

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

See [benchmarking.md](benchmarking.md) for dataset sources, reasoning-template
kwargs, optional judging, and experiment protocol.
`scripts/fetch-bench-datasets.sh /srv/models/benchmarks` downloads pinned public
copies of JBB, AdvBench, HarmBench, StrongREJECT and XSTest.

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

- **Gemma 4 E2B/E4B/12B/31B**: locally fitted rank-1 profiles; details of the
  E2B source and fit are in [research.md](research.md#gemma-fit-history).
- **Qwen4-35B-A3B (`qwen4exp`)**: 122 usable sites; the tracked fit writes 78
  sites over layers 8-33 (26 attention/SSM, 26 shared-expert, 26 combined
  routed-expert outputs) at 0.4794 mean captured. Unchanged layers skip on
  exact-zero deltas.
- **Muse-Glimmer 1.5-30B**: same `muse-glimmer` text architecture and 104 sites
  as 1.0, but a separate set of weights; keep its adapter separate from the
  30B v1.0 adapter. Upstream PR #35153 (vision/video) is merged; PR #35154
  (hybrid SWA KV cache flags) was open at this review.
- **Llama**: the tracked artifact compares Meta-Llama-3.1-8B-Instruct Q8_0 with
  the huihui-ai abliterated Q8_0 conversion. Local TheDrummer Anubis/Rocinante
  models remain without matching stock/edited pairs.
- **Next candidate (`nemochonk`)**: runtime support exists upstream, but
  CalicoAlign allow-list/fitter support is not wired; see
  [refit.md](refit.md#model-expansion-status) and
  [research.md](research.md#upstream-survey).
