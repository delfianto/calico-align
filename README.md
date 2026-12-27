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
  MIT-licensed fitter, YAML profiles, tracked adapter data, and validation notes.

## Goals

- Provide a maintainable local implementation of the FlashAlign profile
  converter and adapter-format validation for GGUF/runtime profiles.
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
- Replacing the profile fitter; fitting and profile storage belong in
  `llama-profile`.
- Bundling model weights, llama.cpp binaries, or third-party engine runtimes.
- Automatic whole-repository upstream merges; upstream changes are reviewed and
  imported only where they affect our narrow surface.

## Layout

```text
src/
  calico_align/
    __main__.py
    llamacpp/
      profile_gguf.py   standard profile -> native GGUF adapter converter
tests/
  test_profile_gguf.py
docs/
  upstream.md           pinned upstream commit, provenance, sync workflow
  notice.md             attribution, AGPL and dependency notices
pyproject.toml          uv project, ruff, basedpyright, pytest config
uv.lock                 locked dependencies
.python-version         pinned Python (3.15)
LICENSE                 AGPL-3.0-only
```

## Usage

```sh
uv run calico-align \
  --profile /path/to/profile \
  --output /path/to/profile.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py \
  --model /path/to/runtime-model.gguf
```

Equivalent module invocation: `uv run python -m calico_align ...`.

The matching llama.cpp runtime patch is maintained in `llama.cpp-build`; the
fitter and tracked adapters are in `llama-profile`.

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
