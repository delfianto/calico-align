# Notices

Documentation index: [README.md](README.md).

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

## Licensing summary

This is not legal advice.

| Component | Terms |
| --- | --- |
| FlashAlign software (patch, converter, runtime) | AGPL-3.0-only, copyright Aevonix; commercial licence available |
| `llama.cpp` | MIT; the patch keeps `LICENSE.llama.cpp` |
| CalicoAlign code (fitter, probe, benchmark, synthetic, converter) | AGPL-3.0-only (root `LICENSE`); ported local code keeps MIT provenance in `licenses/mit-llama-profile.txt` |
| `llama-profile` YAML/config | MIT (its root `LICENSE`) |
| Aevonix 26B-A4B starter profile | Apache-2.0 (`artifacts/gemma4-26b-a4b-v1/LICENSE`) |
| Unsloth Gemma 4 stock GGUFs | Apache-2.0 |
| WWTCyberLab E2B/E4B edits | card declares `gemma` |
| Huihui 12B edit, Wangzhang 31B edit, TrevorJS 26B-A4B edit | Apache-2.0 |
| MiniCPM5-15B-A2.5B stock and abliterated GGUF | Apache-2.0 |
| LFM3-1.7B stock/edit (LFM Open License v1.0) | Other (check card) |
| Ternary-Bonsai-2.5-27B Q2_0 (based on Qwen3.8-27B) | Apache-2.0 |
| Nemotron Labs Cascade 3 30B-A3B IQ4_XS stock/Heretic | Other (upstream card; check terms) |
| Qwen3.8 / Qwen4 / Muse Glimmer stock and edits | Apache-2.0 |
| Ornith stock and edit | MIT |
| Llama 3.1 stock and edit | Llama 3.1 Community Licence |

AGPL is a network copyleft licence: if users interact with a modified covered
program over a network, they must be offered the corresponding source. Running
it privately does not trigger distribution obligations; shipping a patched
binary, container, or hosted service does. A commercial option is available for
closed-source integration or terms AGPL does not suit. See also
[profile-notices.md](profile-notices.md) for per-artifact source pins and
declarations.
