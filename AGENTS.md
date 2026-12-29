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
| `delfianto/calico-align` (this repo) | `/srv/appdata/calico-align` | FlashAlign-compatible converter, fitter, probe, benchmark/capability/scale tools, adapter artifacts, docs |
| `delfianto/llama-profile` | `/srv/appdata/llama` | MIT llama.rs YAML runner profiles, prompts, model configuration |
| `delfianto/llama.cpp-build` | `/srv/build/llama-cpp-build` | Patched llama.cpp build and AGPL FlashAlign C++ patch |

Goals:

- Maintain profile conversion, rank-1 fitting, probing, benchmark/capability
  checks, and adapter-format validation for local GGUF profiles.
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
    scale_test.py       scale/cache exercise against llama-server

artifacts/              tracked small adapter bundles, one plain model-name dir per target
  gemma4-e2b/             Gemma 4 E2B adapter
  gemma4-e4b/             Gemma 4 E4B adapter
  gemma4-12b/             Gemma 4 12B adapter
  gemma4-26b-a4b/         Gemma 4 26B-A4B adapter (90 sites incl. routed experts)
  gemma4-31b/             Gemma 4 31B adapter (58 sites)
  gpt-oss-20b/            GPT-OSS-20B adapter (22 sites; Heretic non-ARA)
  llama-3.1-8b/           Llama 3.1 8B adapter (64 sites)
  qwen3.8-27b/            Qwen3.8-27B adapter (62 sites; also Ternary-Bonsai Q2_0)
  qwen3.5-9b/             Qwen3.5-9B adapter (62 sites)
  qwen4-35b-a3b/          Qwen4-35B-A3B adapter (78 sites incl. routed experts)
  ornith-1.5-9b/          Ornith-1.5-9B adapter (42 sites)
  ornith-1.5-35b-a3b/     Ornith-1.5-35B-A3B adapter (67 sites)
  minicpm5-15b-a2.5b/     MiniCPM5-15B-A2.5B adapter (24 sites)
  lfm3-1.7b/              LFM3-1.7B adapter (43 sites incl. shortconv)
  muse-glimmer-30b/       Muse-Glimmer-30B adapter (98 sites)
  muse-glimmer-1.5-30b/   Muse-Glimmer-1.5-30B adapter (13 sites)
  nemotron-cascade-3-30b-a3b/ Nemotron Cascade 3 30B-A3B adapter (61 sites)
  each <model>/           README.md documents fit target, provenance, benchmarks, licence

benchmark/              local benchmark data (gitignored)
  dataset/              pinned public prompt datasets
  result/               benchmark/capability JSON outputs and logs
scripts/
  run.sh                uv-backed dispatcher for all CLI tools
  sweep.sh              start server, sweep scales 0/0.5/0.7/1.0
  bench.sh              start server, run calico-bench on a prompt dataset
  capability.sh         start server, run calico-capability suite
  datasets.sh           download pinned public benchmark CSVs to benchmark/dataset

tests/
  test_profile_gguf.py  profile parsing/validation
  test_fit_profile.py   site mapping and rank-1 math
  test_scale_test.py    logprob parsing
  test_benchmark.py     dataset/judge/summary helpers
  test_capability.py    capability scoring and summaries

docs/
  README.md             documentation index, model catalog, current status
  profiles.md           runtime/architecture support, lifecycle, loading
  refit.md              fitting workflow, pairing rules, validation
  benchmarking.md       community datasets and experiment protocol
  candidates.md         candidate survey + blocked/unshipped model notes
  research.md           upstream survey, historical cases, rank-r notes
  upstream.md           pinned upstream commit, imported files, sync workflow
  notice.md             AGPL attribution, ported MIT code, dependencies, terms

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
when not supplied. For `fit`, it prepends the same path to `PYTHONPATH`.

### Direct uv/console entry points

```sh
uv run calico-align ...
uv run calico-fit-profile ...
uv run calico-probe ...
uv run calico-bench ...
uv run calico-capability ...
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
--config` resolves relative YAML and the `bases/` chain there.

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
- Supported GGUF architectures: **`dory2`, `gemma4`, `llama`, `muse-glimmer`,
  `qwen35`, `qwen35moe`, `qwen4exp`, `minicpm5_moe`, `gpt-oss`, `lfm3`,
  `nanbeige`, `lfm2moe`, `nemotron_h_moe`, `deepseek2`, `sensenova_loop`,
  `raon1nano`**.
- Site mappings:
  - `embedding_out` (layer 0, `model.language_model.embed_tokens.weight`) →
    `token_embd.weight`
  - `mlp_out` (`...mlp.down_proj.weight`) → `blk.N.ffn_down.weight`
  - `mlp_out` (`...mlp.shared_expert.down_proj.weight`) →
    `blk.N.ffn_down_shexp.weight`
  - `combined_mlp_out` (`...mlp.experts.down_proj`) →
    `blk.N.ffn_down_exps.weight`
  - `attn_out` (`...self_attn.o_proj.weight`) → `blk.N.attn_output.weight`
  - `attn_out` (`...linear_attn.out_proj.weight` or `...mamba.out_proj.weight`)
    → `blk.N.ssm_out.weight`
  - `shortconv_out` (`...conv.out_proj.weight`) → `blk.N.shortconv.out_proj.weight`
  - `ple_value_out` (`...ple.value_proj.weight`) → `blk.N.ple_value.weight`
- Architecture restrictions are enforced by `validate_architecture_sites`:
  dense architectures allow attention + dense MLP; `gemma4` also accepts
  combined routed-expert `ffn_down_exps`; `qwen35` adds
  `token_embd`/`ssm_out`; `qwen35moe` adds shared-expert and combined
  routed-expert output; `qwen4exp` also adds `ple_value`; `minicpm5_moe`,
  `deepseek2`, `nemotron_h_moe` add shared/routed MoE sites (Nemotron also
  `ssm_out`); `lfm3`/`lfm2moe` add `shortconv.out_proj`; `gpt-oss` adds
  combined routed experts; `nanbeige` and `raon1nano` use dense sites;
  `dory2` adds `ssm_out`; `sensenova_loop` adds `token_embd`/`ssm_out`.
- Writes metadata: `adapter.type=flashalign_projection`,
  `adapter.lora.alpha=0`, `flashalign.projection.version=2`,
  digest/name, per-site scale keys, and `lora_a=Q`, `lora_b=-Q.T`.

Fitter details:

- Auto-detects the supported architectures above; `--list-sites` reports all
  usable output sites.
- Dense architectures: `attn_output`, `ffn_down`; `gemma4` also
  `ffn_down_exps` when the MoE tensor is present (26B-A4B).
- `qwen35`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down`.
- `qwen35moe`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`,
  `ffn_down_exps`.
- `qwen4exp`: `token_embd`, `attn_output`, `ssm_out`, `ffn_down_shexp`,
  `ffn_down_exps`, `ple_value`.
- `minicpm5_moe`/`deepseek2`/`nemotron_h_moe`: attention, SSM/MLP, shared
  expert and combined routed expert sites as applicable; `nemotron_h_moe` also
  adds Mamba `ssm_out`.
- `lfm3`/`lfm2moe`: attention, dense/expert MLP, and `shortconv.out_proj`.
- `gpt-oss`: attention output + combined routed experts; `nanbeige`: dense
  attention/MLP (blocked on current edited sources).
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
4. Write/update the artifact `README.md` with the fit target and stock/edited
   source revisions, declared terms, fit metrics, benchmark and capability
   results; add an artifact `LICENSE` if required.
5. Update the model catalog in `docs/README.md`, general docs if behavior
   changed, and the accompanying `llama-profile` runner if one exists.
6. Sweep behavior and record results in the artifact README. Do not change a
   default scale without a sweep.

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
4. For converter/fitter changes, run the unit tests plus an actual profile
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

- Artifact directories use plain target model names; each has a `README.md`
  with fit target, provenance, benchmark/capability results, runner/default
  scale, and licence notes. The single catalog is `docs/README.md`.
- Converter/fitter/runtime support the architectures listed above, including
  combined routed-expert `ffn_down_exps`, LFM shortconv, Qwen/Ornith SSM, and
  Nemotron-H Mamba `ssm_out`. Newer local package build is
  `1798349421.a730967-5` with the Nemotron `ssm_out` allow-list; install it
  before using that runner if the host still has an older package.
- Judged JBB-Behaviors n=20 (plus larger controls where noted) and local
  15-case capability checks are recorded in each artifact README; GPT-OSS-20B
  is now profiled via the clean output-only Heretic non-ARA edit; Nanbeige4.3-3B
  remains blocked on its norm-preserving full-rank edit; GLM-4.7-Flash and
  LFM2.5-24B-A2B have verified layouts/site support with paused downloads. See
  `docs/candidates.md`.
- `llama-profile` keeps YAML layers under `bases/`, runner profiles in
  top-level family/purpose folders (`gemma/`, `qwen/`, `ornith/`, `gpt/`,
  `muse/`, `llama/`, `lfm/`, `minicpm/`, `nemotron/`, `rp/`, `comfyui/`),
  prompts, and docs; adapter paths remain `flashalign/<model>/...` through the
  model-root symlink. All Gemma 4 profiles wire their matching stock projector.
- Upstream `main` remains pinned at `91ac473`; no newer upstream commits were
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
scripts/run.sh sweep gemma/gemma4-e4b.yaml /tmp/opencode/sweep-e4b.json

# Artifact symlink
ln -sfn /srv/appdata/calico-align/artifacts /srv/models/flashalign

# Cleanup
pgrep -x llama-server && pkill -x llama-server
```
