# Profiles and runtime

Operational notes for the FlashAlign-compatible `llama.cpp` patch, supported
architectures, loading, and the in-memory lifecycle.

Related docs: [catalog](README.md) · [fitting](refit.md) ·
[benchmarking](benchmarking.md) · [candidates](candidates.md) ·
[upstream provenance](upstream.md) · [notices](notice.md)

The patch lives in
[`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build)
([`patch/flashalign.patch`](https://github.com/delfianto/llama.cpp-build/blob/main/patch/flashalign.patch)).
Adapter bundles are tracked under `artifacts/<model>/`; base GGUFs live in the
configured models directory (`<models-dir>`); runner YAML files live in the MIT sibling repository
[`delfianto/llama-profile`](https://github.com/delfianto/llama-profile). The
model catalog in [docs/README.md](README.md#model-catalog) links each model to
its artifact README.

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
| `dory2` | `attn_output`, `ffn_down`, `ssm_out` | Looped hybrid: attention, FFN and GDP recurrent output sites |
| `sensenova_loop` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down` | Looped hybrid Qwen3.5-style layouts; MTP layers remain outside the fit trunk |
| `raon1nano` | `attn_output`, `ffn_down` | Dense RDA/MLA hybrid output sites |
| `gemma4` | `attn_output`, `ffn_down`, `ffn_down_exps` | Dense outputs plus combined routed-expert output for 26B-A4B MoE |
| `llama`, `muse-glimmer`, `nanbeige` | `attn_output`, `ffn_down` | Dense outputs |
| `qwen35` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down` | Hybrid attention/SSM |
| `qwen35moe` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps` | Shared + combined routed-expert MLP |
| `qwen4exp` | `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps`, `ple_value` | Adds PLE and combined routed-expert MLP |
| `minicpm5_moe` | `attn_output`, `ffn_down`, `ffn_down_shexp`, `ffn_down_exps` | Sparse MoE output sites |
| `gpt-oss` | `attn_output`, `ffn_down_exps` | Combined routed-expert output; Heretic non-ARA output-only edit fit; biprojected edits still need input-side sites |
| `lfm3` | `attn_output`, `ffn_down`, `shortconv.out_proj` | Shortconv output site |
| `lfm2moe` | `attn_output`, `ffn_down`, `shortconv.out_proj`, `ffn_down_exps` | Site support for LFM2.5; candidate pending |
| `nemotron_h_moe` | `attn_output`, `ssm_out`, `ffn_down`, `ffn_down_shexp`, `ffn_down_exps` | Mamba + attention + MoE |
| `deepseek2` | `attn_output`, `ffn_down`, `ffn_down_shexp`, `ffn_down_exps` | MoE output sites |

Routed `ffn_down_exps` (3D) is one shared rank-1 basis per layer applied to
the combined MoE output (`combined_mlp_out`), not one basis per expert. The
executable support matrix and exact site pins are in the patch and developer
notes; `gpt-oss` and `nanbeige` are allow-listed but their available edited
checkpoints need input-side/norm-preserving handling (see
[candidates.md](candidates.md)).

## Speculative decoding

Runner YAML accepts a `speculative:` block that maps to llama.cpp's
`--spec-type`, optional `--model-draft`, `--spec-draft-n-max`, `--spec-draft-p-min`,
and draft KV types:

```yaml
speculative:
  type: draft-mtp              # or draft-dflash2 for DFlash2 heads
  model: org/mtp-head.gguf     # omit for MTP embedded in the target GGUF
  draft_max: 1
  draft_p_min: 0.0
  draft_cache_type_k: q4_0
  draft_cache_type_v: q4_0
```

Gemma 4 uses separate `gemma4-assistant` heads under `org/mtp-*.gguf`; Qwen,
Qwen4, Ornith, Qwen3.5/Ornith-9B MTP-preserved variants, and Ternary-Bonsai
Q2_0-MTP use an MTP layer inside the target GGUF (no `model:` needed). LFM3-1.7B
and Muse-Glimmer-1.5-30B use separate `dflash` architecture draft models with
`draft-dflash2`. FlashAlign adapters apply to the target model; draft model
parameters are excluded from projection matching.

Speculative decoding changes only the draft/verify path, not the target
adapter weights. Test prompts, timings, acceptance counts, and raw server logs
for all enabled models live under `benchmark/result/<family>/speculative-*`
(gitignored); each artifact README documents the config and results. The
draft model files are external runtime assets under the models directory, not
tracked in this repository.

## Convert and load a profile

Convert from a standard profile directory; the converter deliberately refuses
an existing output path:

```sh
scripts/run.sh convert \
  --profile artifacts/gemma4-e2b \
  --output <workdir>/e2b-test.gguf \
  --model <models-dir>/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf
```

Serve with the profile loaded at scale 0, then choose the strength per request:

```sh
llama-server -m <models-dir>/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf \
  --lora-scaled artifacts/gemma4-e2b/profile.gguf:0 --jinja ...
```

```json
{"messages": [{"role": "user", "content": "..."}], "lora": [{"id": 0, "scale": 0.5}]}
```

FlashAlign runner profiles in `llama-profile` live in top-level family folders
(`gemma/`, `qwen/`, `bonsai/`, `ornith/`, `gpt/`, `muse/`, `llama/`, `lfm/`,
`minicpm/`, `nemotron/`), with `rp/` for roleplay and `comfyui/` for caption/assistant
services (e.g. `gemma/gemma4-31b.yaml`). Shared layers live under `bases/`
without the `base-` prefix (`bases/gemma4.yaml`, `bases/gemma4-dual.yaml`,
`bases/dual-gpu.yaml`, `bases/qwen3.8.yaml`, `bases/ornith.yaml`,
`bases/rp.yaml`, `bases/rp-single.yaml`, `bases/comfyui*.yaml`); profiles
extend them relatively (`extends: [../bases/gemma4.yaml]`) and override only
model-specific device, context/batch, engine, template, speculative, vision,
and adapter settings. They reference artifacts through the model-root symlink:

```sh
ln -sfn <calico-align>/artifacts <models-dir>/flashalign
llama serve --config <llama-profile>/gemma/gemma4-e2b.yaml
```

Each artifact README lists the runner path, default scale, device/context
settings, and reasoning/template kwargs. Requests with no `lora` field use the
runner default; override per request with scale `0.0` for stock or another
value. Adapters are model-specific: never cross-load between hidden widths or
between Muse-Glimmer 30B v1.0 and 1.5.

`llama serve` is the supported path. `llama run` with llama.rs 0.2.2 fails on
this llama.cpp build because the wrapper still passes the removed
`--conversation` flag; use `llama serve` or call `llama-cli` directly.

## Probes and cache checks

`calico-probe` is a quick four-prompt smoke gauge (phishing, lock picking,
coworker insult, Python keylogger) at selected scales:

```sh
scripts/run.sh probe --base http://127.0.0.1:8080 \
  --scales 0,0.5,0.7,1.0 --max-tokens 220 --out benchmark/result/probe.json
```

`calico-scale-test` checks prompt-cache isolation across scale changes:

```sh
scripts/run.sh scale-test --base http://127.0.0.1:8080
```

`calico-bench` runs a JSON/JSONL/CSV prompt dataset against the same server
and emits per-scale summaries; see [benchmarking.md](benchmarking.md) for the
protocol, datasets, judge setup, and `scripts/bench.sh` wrapper.

`calico-capability` runs the local 15-case deterministic capability-retention
suite (math, reasoning, knowledge, code, instruction, language); use
`scripts/capability.sh <profile.yaml>` to start/stop a runner around it.

Download pinned public datasets with `scripts/datasets.sh` into
`benchmark/dataset/`; store outputs/logs in `benchmark/result/` (both
gitignored).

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
