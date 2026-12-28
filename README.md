# calico-align

CalicoAlign is a narrow, independently maintained AGPL-3.0-only implementation
based on [Aevonix FlashAlign](https://github.com/Aevonix/FlashAlign) for local
`llama.cpp` use. It is intentionally not a drop-in fork of the full FlashAlign
project: it keeps only the pieces needed by this setup, moves at its own pace,
and selectively integrates upstream fixes and format changes.

The sibling projects are:

- [`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build) —
  patched llama.cpp builds and the AGPL FlashAlign loader patch.
- [`delfianto/llama-profile`](https://github.com/delfianto/llama-profile) —
  MIT-licensed llama.rs YAML runner profiles, shared prompts, and model
  configuration.

## Goals

- Provide a maintainable local implementation of FlashAlign profile
  conversion, rank-1 fitting, probing, synthetic fixtures, scale/cache checks,
  and adapter-format validation for GGUF/runtime profiles.
- Extend support to local model layouts that upstream does not prioritise yet,
  starting with `qwen4exp` shared-expert and attention output sites.
- Keep the converter narrow and easy to audit, with focused tests and clear
  synthetic fixtures.
- Preserve upstream provenance, attribution, and AGPL compliance while
  integrating relevant upstream changes selectively.
- Keep the AGPL boundary clean: no AGPL converter code is vendored into the
  MIT `llama-profile` repository.
- Avoid maintaining unrelated upstream components such as harnesses, admin
  servers, vLLM/SGLang backends, or licensing tooling.

## Non-goals

- Full FlashAlign product parity or upstream branding.
- Storing base model weights or maintaining the llama.rs runner YAML profiles;
  those remain in `/srv/models` and `llama-profile`.
- Bundling base model weights, llama.cpp binaries, or third-party engine
  runtimes.
- Automatic whole-repository upstream merges; upstream changes are reviewed and
  imported only where they affect our narrow surface.

## Layout

```text
src/
  calico_align/
    __main__.py
    llamacpp/
      profile_gguf.py   standard profile -> native GGUF adapter converter
      fit_profile.py    rank-1 stock/edited GGUF profile fitter
      probe.py          four-prompt behaviour/scale probe
      benchmark.py      dataset benchmark runner (JSON/JSONL/CSV + optional judge)
      capability.py      local deterministic capability-retention suite
      synthetic.py      synthetic fixture profile generator
      scale_test.py     cache/scale exercise against llama-server
artifacts/              small tracked adapter GGUF/profile bundles
  gemma4-e2b/ ...
  gemma4-26b-a4b-v1/
  gemma4-26b-a4b-trevor-fit/
  ...
benchmark/              local benchmark data (gitignored)
  dataset/              pinned public prompt datasets
  result/               benchmark/capability JSON outputs and logs
scripts/
  run.sh                uv-backed dispatcher for all tools below
  sweep.sh              host sweep helper (run from llama-profile cwd)
  bench.sh              host benchmark helper (run from llama-profile cwd)
  capability.sh         host capability-suite helper (run from llama-profile cwd)
  datasets.sh           download pinned public benchmark CSVs to benchmark/dataset
tests/
  test_profile_gguf.py
  test_fit_profile.py
  test_scale_test.py
  test_benchmark.py
  test_capability.py
docs/
  README.md             documentation index and current status
  family/               per-model-family characteristics/artifacts/results
  benchmarking.md       dataset sources and benchmark protocol
  upstream.md           pinned upstream commit, provenance, sync workflow
  notice.md             attribution, AGPL and dependency notices
  profiles.md           runtime support, artifact catalog, usage
  refit.md              fitting workflow and model expansion
  research.md           upstream survey and fitting research
  profile-notices.md    model-source and profile-artifact notices
licenses/
  apache-2.0.txt        Apache-2.0 text for profile data
  mit-llama-profile.txt MIT text for code ported from llama-profile
pyproject.toml          uv project, ruff, basedpyright, pytest config
uv.lock                 locked dependencies
.python-version         pinned Python (3.15)
LICENSE                 AGPL-3.0-only
```

## Usage

The recommended entry point is `scripts/run.sh`, which uses the uv project
environment from any working directory and auto-detects the local `gguf-py`
path (override with `CALICO_GGUF_PYTHON`):

```sh
scripts/run.sh convert \
  --profile /path/to/profile \
  --output /path/to/profile.gguf \
  --model /path/to/runtime-model.gguf

scripts/run.sh fit \
  --stock /path/to/stock.gguf \
  --abliterated /path/to/edited.gguf \
  --out artifacts/my-model-fit \
  --name my-model-fit

scripts/run.sh fit --stock /path/to/model.gguf --list-sites
scripts/run.sh probe --base http://127.0.0.1:8080 --out /tmp/probe.json
scripts/datasets.sh
scripts/run.sh bench --base http://127.0.0.1:8080 \
  --input benchmark/dataset/jbb/harmful-behaviors.csv \
  --out benchmark/result/jbb-harmful.json
scripts/run.sh capability --base http://127.0.0.1:8080 \
  --scales 0,1.2 --out benchmark/result/capability.json
scripts/run.sh sweep gemma4-e4b-flashalign.yaml /tmp/opencode/sweep-e4b.json
```

Commands: `convert`/`align`, `fit`, `probe`, `bench`, `capability`,
`synthetic`, `scale-test`, `sweep`, and `python` (run Python in the project
environment).

Direct uv/console entry points are also available:

- `uv run calico-align` — convert a profile to native GGUF adapter format.
- `uv run calico-fit-profile` — fit or inspect a GGUF layout.
- `uv run calico-probe` — probe a running server at selected scales.
- `uv run calico-bench` — run a prompt dataset benchmark (optional judge).
- `uv run calico-capability` — run the local capability-retention suite.
- `uv run calico-scale-test` — exercise scale/cache isolation.
- `uv run calico-synthetic` — build a synthetic fixture profile.
- `uv run python -m calico_align ...` — module invocation for the converter.

The matching llama.cpp runtime patch is maintained in `llama.cpp-build`; the
llama.rs runner profiles remain in `llama-profile`. The `artifacts/` directory
keeps the small adapter bundles that were previously tracked under
`llama-profile/flashalign/`; `/srv/models/flashalign` points here.

## Development

The environment is managed with uv and pinned to Python 3.15 in
`.python-version`. The project uses a `src/` package layout with ruff for lint
and format, basedpyright for type checking, and pytest for tests.

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run pytest
```

`uv sync` also installs the package in editable mode and creates `.venv/`.

## Licence and provenance

This repository is licensed under AGPL-3.0-only. See [`LICENSE`](LICENSE).
It is derived from FlashAlign commit `91ac473`; see
[`docs/upstream.md`](docs/upstream.md) and [`docs/notice.md`](docs/notice.md).
CalicoAlign is not affiliated with, sponsored by, or endorsed by Aevonix, and
does not include Aevonix branding or artwork.
