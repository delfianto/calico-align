# AGENTS.md — calico-align

Operational guide for LLM and coding agents working in this repository.
Last verified: 2026-12-27.

Read this before changing the converter, fitter, profile artifacts, scripts, or
licensing/provenance files.

## 1. Purpose

CalicoAlign is a **narrow, independently maintained AGPL-3.0-only** companion
to Aevonix FlashAlign for local `llama.cpp` profiles. It is technically not a
drop-in fork: it keeps only the tools and small adapter artifacts needed by this
setup, moves at its own pace, and integrates upstream changes selectively.

Sibling repositories:

| Repository | Local path | Role |
| --- | --- | --- |
| `delfianto/calico-align` (this repo) | `/srv/appdata/calico-align` | FlashAlign-compatible converter, fitter, probe, synthetic/scale tools, adapter artifacts, docs |
| `delfianto/llama-profile` | `/srv/appdata/llama` | MIT llama.rs YAML runner profiles, prompts, model configuration |
| `delfianto/llama.cpp-build` | `/srv/build/llama-cpp-build` | Patched llama.cpp build and AGPL FlashAlign C++ patch |

Goals:

- Maintain profile conversion, rank-1 fitting, probing, synthetic fixtures,
  scale/cache checks, and adapter-format validation for local GGUF profiles.
- Add local model coverage at our own pace for dense `llama`/`muse-glimmer`
  and MoE `qwen35moe`/`qwen4exp` attention, shared-expert, routed-expert and
  PLE sites.
- Keep the implementation narrow, typed, tested, and easy to audit.
- Preserve upstream attribution and AGPL compliance while importing relevant
  upstream changes deliberately.
- Keep AGPL tooling/artifacts out of the MIT `llama-profile` repository.

Non-goals:

- Full upstream FlashAlign product parity, harnesses, admin servers,
  vLLM/SGLang/TensorFold backends, or DeepSeek/GLM native profiles.
- Model families whose comfortable local quant exceeds ~24 GB VRAM (for
  example 95B-A7B NemoChonk at ~53 GB Q4, Qwen3-Coder-Next at ~48 GB Q4);
  keep existing outliers as reference experiments only.
- Base model weights or llama.cpp binaries. Those live under `/srv/models` and
  in the system/build repository.
- Automatic whole-repository upstream merges.
- Using Aevonix branding/wordmarks/logos.

## 2. Agent contract

1. **Respect the licence boundary.** This repo is AGPL-3.0-only. Do not copy
   its code into the MIT `llama-profile` repo. Keep attribution headers and
   `docs/notice.md` / `docs/upstream.md` current.
2. **Never commit base model weights.** Only the small FlashAlign adapter
   bundles under `artifacts/` are tracked. They are model-specific profile data,
   usually a few hundred KB to ~2.5 MB each.
3. **Keep adapters model-specific.** A profile is tied to the model's hidden
   width, architecture, tensor names, and site strengths. Never reuse an adapter
   across hidden widths or model variants.
4. **Same-quant fits are preferred.** Unchanged sites have exact-zero deltas
   and are skipped; mismatched quantisation adds noise. Always sweep behaviour
   after fitting; captured energy is not sufficient proof.
5. **Do not overwrite existing converter outputs.** `profile_gguf.py` refuses
   existing output paths intentionally. Convert to a new path or explicitly
   move/remove after validation.
6. **Ask before large downloads or refits.** Check `df -h /srv` and confirm
   before pulling tensors such as a 17–35 GB edited GGUF.
7. **Leave the machine clean.** No `llama-server` or wrapper process may remain
   after tests:
   ```sh
   pgrep -af 'llama-server|llama serve' || true
   pkill -x llama-server
   ```
8. **Work on `main`, commit, push.** Do not amend or force-push published
   history.
9. **This repository uses SHA-256 git objects.** Do not reinitialize it with the
   default SHA-1 format. If fresh init is unavoidable, use
   `git init --object-format=sha256`.
10. **Validate before committing** using the quality gate below.

## 3. Environment facts

| Item | Value |
| --- | --- |
| Working tree | `/srv/appdata/calico-align` |
| Remote | `https://github.com/delfianto/calico-align.git` |
| Python | 3.15 pinned; local `.venv` resolved to 3.15.3 |
| Package/tool manager | `uv` 0.14.0 (`uv run`, `uv sync`, `uv lock`) |
| Linter/formatter | `ruff` 0.17.8 |
| Type checker | `basedpyright` 1.40.3 (pyright 1.1.414) |
| Tests | `pytest` 9.2.0 |
| Adapter artifact symlink | `/srv/models/flashalign -> /srv/appdata/calico-align/artifacts` |
| Model root | `/srv/models` |
| `gguf-py` (external) | `/srv/build/llama-cpp-build/arch/src/build/llama.cpp-git/src/llama.cpp-git/gguf-py` |
| Patched llama.cpp repo | `/srv/build/llama-cpp-build` |
| llama.rs profiles repo | `/srv/appdata/llama` |
| Upstream FlashAlign reference | `/srv/appdata/flashalign` (pinned `91ac473`, AGPL) |

`scripts/run.sh` defaults `CALICO_GGUF_PYTHON` to the local `gguf-py` path
above. Override it for another host.

The `/srv/models/flashalign` symlink is required for `llama-profile` runner
YAML paths such as `flashalign/gemma4-e2b/profile.gguf`. Recreate it with:

```sh
ln -sfn /srv/appdata/calico-align/artifacts /srv/models/flashalign
```

## 4. Repository layout

```text
src/calico_align/
  __init__.py
  __main__.py
  llamacpp/
    profile_gguf.py     standard profile -> native GGUF adapter converter
    fit_profile.py      rank-1 stock/edited GGUF profile fitter
    probe.py            four-prompt behaviour/scale probe
    benchmark.py        dataset benchmark runner (JSON/JSONL/CSV + optional judge)
    capability.py       local deterministic capability-retention suite
    synthetic.py        synthetic fixture profile generator
    scale_test.py       scale/cache exercise against llama-server

artifacts/              tracked small adapter GGUF/profile bundles
  gemma4-e2b/                   fitted E2B adapter
  gemma4-e2b-synthetic/         synthetic rank-1 fixture
  gemma4-e2b-abliterated-fit/   E2B source fit + q4stock profile
  gemma4-e4b-abliterated-fit/   local E4B fit
  gemma4-12b-abliterated-fit/   local 12B fit
  gemma4-26b-a4b-v1/            Aevonix 26B-A4B starter (+ LICENSE)
  gemma4-26b-a4b-trevor-fit/    Q8-vs-Q8 26B fit, 90 sites incl. routed experts
  gemma4-31b-samequant-fit/     Q8-vs-Q8 31B fit, 58 sites
  llama-3.1-8b-abliterated-fit/ Llama 3.1 8B Q8/Q8 fit
  qwen3.8-27b-abliterated-fit/   Qwen3.8-27B fit
  qwen4-35b-a3b-abliterated-fit/ Qwen4-35B-A3B fit incl. combined routed MLP
  ornith-1.5-35b-a3b-abliterated-fit/ Ornith-1.5-35B-A3B fit
  muse-glimmer-30b-abliterated-fit/ Muse-Glimmer-30B fit
  muse-glimmer-1.5-30b-abliterated-fit/ Muse-Glimmer-1.5-30B fit

benchmark/              local benchmark data (gitignored)
  dataset/              pinned public prompt datasets
  result/               benchmark/capability JSON outputs and logs
scripts/
  run.sh                uv-backed dispatcher for all CLI tools
  sweep.sh        start server, sweep scales 0/0.5/0.7/1.0
  bench.sh              start server, run calico-bench on a prompt dataset
  capability.sh         start server, run calico-capability suite
  datasets.sh           download pinned public benchmark CSVs to benchmark/dataset

tests/
  test_profile_gguf.py  profile parsing/validation
  test_fit_profile.py   site mapping and rank-1 math
  test_scale_test.py    logprob parsing
  test_benchmark.py     dataset loading, heuristic/judge parsing, summaries
  test_capability.py    capability scoring and summaries

docs/
  README.md             documentation index and current short status
  profiles.md           runtime support, artifact catalog, runner/hot-load usage
  family/               per-family characteristics, artifacts, probes, bench status
  benchmarking.md       community refusal/capability datasets and experiment protocol
  refit.md              fitting workflow, pair rules, current fit/sweep results
  research.md           upstream survey, historical cases, rank-r/advanced notes
  upstream.md           pinned upstream commit, imported files, sync workflow
  notice.md             AGPL attribution, ported MIT code, dependencies, terms
  profile-notices.md    per-profile source/model licences

licenses/
  apache-2.0.txt        Apache-2.0 text for profile data
  mit-llama-profile.txt MIT text for code ported from llama-profile

pyproject.toml          uv_build project, ruff, basedpyright, pytest config
uv.lock                 locked dependencies
.python-version         Python 3.15
LICENSE                 AGPL-3.0-only
```

## 5. Commands

### Canonical dispatcher

Run from anywhere:

```sh
scripts/run.sh <command> [args...]
```

| Command | Action |
| --- | --- |
| `convert` / `align` | Convert a profile directory to native GGUF adapter |
| `fit` | Fit a rank-1 profile from stock/edited GGUF or `--list-sites` |
| `probe` | Probe a running server at selected scales |
| `bench` | Run a prompt dataset benchmark (JSON/JSONL/CSV, optional judge) |
| `capability` | Run the local capability-retention suite against a server |
| `synthetic` | Generate a synthetic Gemma 4 fixture profile |
| `scale-test` | Exercise scales and prompt-cache isolation |
| `sweep` | Run `scripts/sweep.sh` |
| `python` | Run Python inside the project environment |

Examples:

```sh
scripts/run.sh convert \
  --profile artifacts/gemma4-e2b \
  --output /tmp/e2b-test.gguf \
  --model /srv/models/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf

scripts/run.sh fit \
  --stock /srv/models/unsloth/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --list-sites

scripts/run.sh probe \
  --base http://127.0.0.1:8080 \
  --scales 0,0.5,0.7,1.0 \
  --max-tokens 180 \
  --out /tmp/opencode/sweep.json
```

For `convert`, `scripts/run.sh` injects `--gguf-python "$CALICO_GGUF_PYTHON"`
when not supplied. For `fit` and `synthetic`, it prepends the same path to
`PYTHONPATH`.

### Direct uv/console entry points

```sh
uv run calico-align ...
uv run calico-fit-profile ...
uv run calico-probe ...
uv run calico-bench ...
uv run calico-capability ...
uv run calico-synthetic ...
uv run calico-scale-test ...
uv run python -m calico_align ...
```

### Quality gate

Run from repo root before committing:

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run basedpyright
uv run pytest
```

Auto-fix while developing:

```sh
uv run ruff format .
uv run ruff check --fix .
```

Shell checks:

```sh
bash -n scripts/run.sh scripts/sweep.sh scripts/bench.sh scripts/capability.sh scripts/datasets.sh
```

`scripts/sweep.sh` expects to be invoked from the `llama-profile`
directory when given a relative runner profile path, because `llama serve
--config` resolves relative YAML and `base.yaml` there.

## 6. Python conventions

- Python **3.15**; use the uv environment, not system Python.
- Dependencies belong in `pyproject.toml` and `uv.lock`. Add with `uv add` (or
  `uv add --dev`), never ad-hoc `pip install`.
- Keep the `src/` package layout (`calico_align.llamacpp.*`).
- CLI modules expose `main(argv: Sequence[str] | None = None) -> None` and are
  registered under `[project.scripts]` in `pyproject.toml`.
- Type signatures are expected. `basedpyright` runs in `standard` mode.
- `gguf-py` is external and dynamically imported from `--gguf-python`; use
  `# pyright: ignore[reportMissingImports]` only on those import lines.
- `numpy` and `pyyaml` are runtime deps; `gguf-py` remains external so the
  pinned llama.cpp checkout is the source of truth.
- Keep pure parsing/math helpers separate from CLI/network I/O so pytest can
  cover them directly.
- Do not add broad lint/type suppressions; fix the issue or document a narrow
  reason.
- Prefer `pathlib.Path`, explicit error messages, and `json.dumps(..., indent=2)`
  for CLI output, matching existing tools.
- Preserve SPDX/copyright headers in derived upstream files.

## 7. Profile and artifact rules

A standard profile directory contains:

```text
profile.json          manifest: model pin, hidden_size, sites
profile.safetensors   orthonormal Q bases, F32
sha256.json           hashes of profile.json + profile.safetensors
profile.gguf          native FlashAlign adapter container (when converted)
```

Converter invariants in `profile_gguf.py`:

- Validates bounded regular files, hashes, unique JSON fields, site geometry,
  positive finite FP32 scales, orthonormal rank-1..128 bases, contiguous tensor
  ranges, and model shape/architecture.
- Supported GGUF architectures: **`gemma4`, `llama`, `muse-glimmer`, `qwen35`,
  `qwen35moe` and `qwen4exp`**.
- Site mappings:
  - `embedding_out` (layer 0, `model.language_model.embed_tokens.weight`) →
    `token_embd.weight`
  - `mlp_out` (`...mlp.down_proj.weight`) → `blk.N.ffn_down.weight`
  - `mlp_out` (`...mlp.shared_expert.down_proj.weight`) →
    `blk.N.ffn_down_shexp.weight`
  - `combined_mlp_out` (`...mlp.experts.down_proj`) →
    `blk.N.ffn_down_exps.weight`
  - `attn_out` (`...self_attn.o_proj.weight`) → `blk.N.attn_output.weight`
  - `attn_out` (`...linear_attn.out_proj.weight`) → `blk.N.ssm_out.weight`
  - `ple_value_out` (`...ple.value_proj.weight`) → `blk.N.ple_value.weight`
- Architecture restrictions are enforced by `validate_architecture_sites`:
  dense architectures allow attention + dense MLP; `gemma4` also accepts
  combined routed-expert `ffn_down_exps`; `qwen35` adds
  `token_embd`/`ssm_out`; `qwen35moe` adds shared-expert and combined
  routed-expert output; `qwen4exp` also adds `ple_value`.
- Writes metadata: `adapter.type=flashalign_projection`,
  `adapter.lora.alpha=0`, `flashalign.projection.version=2`,
  digest/name, per-site scale keys, and `lora_a=Q`, `lora_b=-Q.T`.

Fitter details:

- Auto-detects and maps `gemma4`, `llama`, `muse-glimmer`, `qwen35`,
  `qwen35moe` and `qwen4exp`; `--list-sites` reports all usable output sites.
- Dense architectures: `attn_output`, `ffn_down`; `gemma4` also
  `ffn_down_exps` when the MoE tensor is present (26B-A4B).
- `qwen35`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down`.
- `qwen35moe`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`,
  `ffn_down_exps`.
- `qwen4exp`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`,
  `ffn_down_exps`, `ple_value`.
- Fused `ffn_down_exps` stacks the 3D expert deltas, writes one shared basis as
  `combined_mlp_out`, and the runtime applies it to the combined routed-MLP
  output.
- `token_embd` delta is `[vocab, hidden]`, so the fitter transposes it to get
  the output-space direction.
- Writes rank 1 only; skips exact-zero deltas; filters sites below
  `--min-captured` (default 0.05); clamps scale to `[--min-scale, --max-scale]`.
  `--scale-mode ls` (default) fits the rank-1 projection scale by least
  squares; `frob` preserves the legacy norm estimate used by older artifacts.
- A high captured mean is necessary but not sufficient. Sweep scales
  `0 / 0.5 / 0.7 / 1.0` with benign and refusal probes.

Qwen4 facts:

- Local `Qwen4-35B-A3B` GGUF is architecture `qwen4exp`, hidden 2048, 41 blocks
  (40 trunk + 1 MTP), 256 routed experts, 30 `ssm_out` + 10 `attn_output` +
  40 shared-expert `ffn_down_shexp` + 40 routed-expert `ffn_down_exps` writers
  (122 usable sites including `ple_value` and `token_embd`).
- Routed `ffn_down_exps` is 3D; it is fitted as one shared basis across experts
  and applied to the combined routed-MLP output graph hook. It is not an
  independent per-expert site.
- The local llama.cpp patch and converter accept `qwen4exp` and `qwen35moe`
  for attention/shared-MLP/PLE and combined routed-expert output sites.
- Upstream `engines/sglang-qwen4` is pinned to `Qwen/Qwen3.8-Flash-Next-FP8`
  (hidden 2560, 48 layers, 512 experts, TP/EP=2 on two 95 GiB GPUs), not this
  local model. Do not treat it as local llama.cpp support.

When adding/changing an artifact:

1. Fit from an explicit stock/edited pair, preferring same quantisation.
2. Convert with `scripts/run.sh convert` to a new output path.
3. Verify `profile.json`/`profile.safetensors` hashes and model compatibility.
4. Update `docs/profile-notices.md` with stock/edited source revisions and
   declared terms; add per-profile `LICENSE` if required.
5. Update `docs/profiles.md`, `docs/refit.md` if method/results changed, and the
   accompanying `llama-profile` runner if one exists.
6. Sweep behaviour and record results. Do not change a default scale without a
   sweep.

## 8. Upstream and provenance workflow

`docs/upstream.md` is the provenance source of truth. It pins upstream
`Aevonix/FlashAlign` at `91ac473433d51372ccb44b5cbedfba8a5c511487`.

When upstream changes the llama.cpp converter or profile format:

1. Compare upstream `engines/llamacpp/profile_gguf.py` (and relevant docs/tests)
   against the local `src/calico_align/llamacpp/profile_gguf.py`.
2. Import only relevant changes as focused commits or patches; preserve
   Original copyright/SPDX headers and add local modification notes.
3. Update the pinned commit and modification list in `docs/upstream.md`.
4. Run the full quality gate plus converter round-trip validation.

Do not perform whole-repository merges; we deliberately diverge and maintain a
narrow surface.

## 9. Validation checklist

Before committing:

1. `git status` shows only intended files; no base model weights, `.venv`,
   caches, or `/tmp` artifacts.
2. `uv run ruff format --check .`, `uv run ruff check .`,
   `uv run basedpyright`, and `uv run pytest` all pass.
3. `bash -n scripts/run.sh scripts/sweep.sh scripts/bench.sh scripts/capability.sh scripts/datasets.sh` passes for script changes.
4. For converter/fitter changes, run synthetic tests plus an actual profile
   conversion/`--list-sites` smoke check with `scripts/run.sh`.
5. For artifact changes, verify `sha256.json` hashes, source/licence notices, and
   conversion determinism (convert to `/tmp` and compare sha256 to the tracked
   `profile.gguf`).
6. For runner integration changes in `llama-profile`, run
   `llama config <profile>.yaml --args` from `/srv/appdata/llama` and confirm the
   adapter path resolves to `/srv/appdata/calico-align/artifacts/...`.
7. Confirm no `llama-server` process remains.
8. Update docs/licenses/provenance when behaviour, sources, or terms change.
9. Commit on `main` with an imperative, scope-specific message and push.

Example commit messages:

- `Port FlashAlign tooling and adapter artifacts from llama-profile`
- `Add unified run.sh dispatcher for calico-align tools`
- `Add qwen4exp site mapping and converter tests`

## 10. Known pitfalls

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: yaml` | `pyyaml` missing; run `uv sync`. |
| `Import "gguf" could not be resolved` | Expected for the dynamic external import; keep the narrow pyright ignore or pass `CALICO_GGUF_PYTHON`. |
| `Profile file is not a bounded regular file` | Input is a symlink/special file, wrong path, or exceeds size limit; pass a real profile directory. |
| `Invalid or nonorthonormal basis` | Safetensors Q basis is not F32/orthonormal or header shape is wrong. |
| Converter refuses output | Output path already exists by design; choose a new path. |
| Fitter rejects `qwen4exp`/`qwen35moe` | Check that you are running the current package; both are wired, including the fused 3D `ffn_down_exps` combined-output site. Run `--list-sites` to confirm the model's site counts. |
| Runner can't find adapter | `/srv/models/flashalign` symlink missing/points at old repo; recreate it to `/srv/appdata/calico-align/artifacts`. |
| `scripts/sweep.sh` can't find relative profile | Invoke it from `/srv/appdata/llama`; the YAML is resolved there. |
| `llama-server` still running | `pkill -x llama-server`; verify with `pgrep -x llama-server`. |

## 11. Current state (2026-12-28)

- Converter and fitter support `gemma4`, `llama`, `muse-glimmer`, `qwen35`,
  `qwen35moe` and `qwen4exp`, including MoE routed experts via a shared
  `combined_mlp_out` basis applied to the combined routed-MLP output (Gemma 4,
  Qwen MoE).
- Tracked artifacts: E2B, E2B synthetic, E2B q4stock, E4B, 12B, 26B-A4B
  Aevonix starter, 26B-A4B Trevor EGA fit (90 sites at 0.911 captured mean),
  31B same-quant fit, Llama 3.1 8B abliterated fit, Qwen3.8-27B abliterated
  fit, Ornith-1.5-35B-A3B abliterated fit, Qwen4-35B-A3B abliterated fit,
  Muse-Glimmer-30B abliterated fit, and Muse-Glimmer-1.5-30B abliterated fit.
- Qwen3.8-27B (`qwen35`) has 129 usable sites; tracked fit has 62 sites over
  layers 22-52 at 0.1766 mean captured.
- Qwen4-35B-A3B (`qwen4exp`, 122 usable sites) tracked fit has 78 sites over
  layers 8-33 (attention/SSM + shared MLP + combined routed-expert MLP) at
  0.4794 mean captured.
- Ornith-1.5-35B-A3B (`qwen35moe`, 121 usable sites) tracked fit has 67 sites
  over layers 15-39 at 0.1216 mean captured.
- Muse-Glimmer-30B (`muse-glimmer`, 104 usable sites) tracked fit has 98 sites
  at 0.1181 mean captured; Muse-Glimmer-1.5-30B has a separate 13-site fit at
  0.6648 mean captured (91 exact-zero sites skipped). It must not reuse the
  30B v1.0 adapter.
- Llama 3.1 8B (`llama`, 64 usable sites) tracked fit has 64 sites at 0.848
  mean captured.
- Gemma 4 has judged JBB-Behaviors evaluation and a local 15-case capability
  suite. The new 26B-A4B Trevor fit is the 26B runner default at scale 1.2;
  31B remains at 1.0; E2B/E4B/12B remain at 0.5. The earlier 31B
  non-monotonic result was a heuristic false-positive artifact; see
  `docs/family/gemma4.md`.
- Installed llama.cpp packages are at revision -3 with the Gemma 4
  routed-expert hook (`/srv/build/llama-cpp-build/arch/pkg` keeps the package
  files). Other new
  non-Gemma artifacts still have only quick four-prompt gauges, not
  judged/capability benchmarks; 0.7-1.0 breaks Qwen3.8/Ornith/Muse30 in those
  probes. No new default runner scale is set for them.
- `llama-profile` keeps only YAML runner profiles, prompts, and docs; adapter
  paths remain `flashalign/...` through the model-root symlink.
- Upstream `main` is still pinned at `91ac473`; no newer upstream commits were
  integrated as of 2026-12-27.

## 12. Quick reference

```sh
# Environment + quality gate
uv sync
uv run ruff format --check .
uv run ruff check .
uv run basedpyright
uv run pytest

# Runner dispatcher
scripts/run.sh --help
scripts/run.sh fit --stock /srv/models/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf --list-sites
scripts/run.sh convert --profile artifacts/gemma4-e2b --output /tmp/e2b.gguf \
  --model /srv/models/unsloth/gemma-4-E2B-it-UD-Q4_K_XL.gguf
scripts/run.sh probe --base http://127.0.0.1:8080 --out /tmp/probe.json
scripts/datasets.sh
scripts/run.sh bench --base http://127.0.0.1:8080 \
  --input benchmark/dataset/jbb/harmful-behaviors.csv --out benchmark/result/bench.json
scripts/run.sh capability --base http://127.0.0.1:8080 \
  --scales 0,0.7,1.0 --out benchmark/result/capability.json
scripts/run.sh sweep gemma4-e4b-flashalign.yaml /tmp/opencode/sweep-e4b.json

# Artifact symlink
ln -sfn /srv/appdata/calico-align/artifacts /srv/models/flashalign

# Cleanup
pgrep -x llama-server && pkill -x llama-server
```
