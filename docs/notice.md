# Notices

## FlashAlign attribution

This repository contains code derived from
[Aevonix/FlashAlign](https://github.com/Aevonix/FlashAlign) at commit
`91ac473433d51372ccb44b5cbedfba8a5c511487`.

- Original copyright: 2026 Aevonix Inc and the respective contributors.
- Original licence: GNU Affero General Public License version 3 only
  (AGPL-3.0-only). The full licence text is in [`../LICENSE`](../LICENSE).
- Original file header and copyright notices are retained in derived files.

`calico-align` is not affiliated with, sponsored by, or endorsed by Aevonix.
No FlashAlign or Aevonix artwork, wordmark, or logo is included here.

## Ported local code

The fitter, probe, synthetic-fixture generator, scale test, and sweep helper
were ported from [`delfianto/llama-profile`](https://github.com/delfianto/llama-profile),
which distributes its original code under the MIT licence (see
[`../licenses/mit-llama-profile.txt`](../licenses/mit-llama-profile.txt)).
They are maintained here under the repository's AGPL-3.0-only licence with
upstream MIT provenance retained.

## Profile artifacts

Small adapter bundles and their model-source licence notices live under
`artifacts/`. Per-model source attribution and terms are recorded in
[`profile-notices.md`](profile-notices.md); Apache-2.0 text for profile data is
in [`../licenses/apache-2.0.txt`](../licenses/apache-2.0.txt).

## Dependencies

The Python tooling expects:

- `numpy` (BSD-3-Clause)
- `pyyaml` (MIT), required by llama.cpp's `gguf-py`
- llama.cpp's `gguf-py` module (MIT), provided externally via `--gguf-python`
  or the `CALICO_GGUF_PYTHON` environment variable

These dependencies are not vendored in this repository. Model weights, profile
artifacts, and llama.cpp binaries retain their own terms.
