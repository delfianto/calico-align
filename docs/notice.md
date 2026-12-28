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

## Profile artifacts and model sources

Small adapter bundles and their model-source notices live under
`artifacts/<model>/`. Each artifact's `README.md` records the target model,
stock/edited source pins, declared terms, and attribution; start at the
[model catalog](README.md#model-catalog). `artifacts/gemma4-e2b/synthetic/`
is a local runtime test fixture, not a model fit.

Apache-2.0 text for profile data is in
[`../licenses/apache-2.0.txt`](../licenses/apache-2.0.txt).

Model and derivative attribution across tracked artifacts includes: Google
Gemma 4, Alibaba / Qwen, Meta (Llama), Ornith AI, Meta Superintelligence Lab
(Muse Glimmer), OpenBMB (MiniCPM), LiquidAI (LFM), NVIDIA (Nemotron), PrismML
(Ternary-Bonsai), Unsloth, WWTCyberLab, Huihui, Wangzhang, OrcaRouter, RedHatAI,
TrevorJS, Ji1an, SC117, PocketAI Hub, mradermacher, cvgro, RichardErkhov,
Kujirachan, Vortecks, OS-Software, synthetic0x, and Aevonix (FlashAlign runtime
and former 26B starter profile).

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
| Model-specific profile data | See each `artifacts/<model>/README.md` and any local `LICENSE` file; terms vary by base model and edit (Apache-2.0, MIT, Llama 3.1 Community Licence, LFM Open License, OpenMDW/other) |

AGPL is a network copyleft licence: if users interact with a modified covered
program over a network, they must be offered the corresponding source. Running
it privately does not trigger distribution obligations; shipping a patched
binary, container, or hosted service does. A commercial option is available for
closed-source integration or terms AGPL does not suit. See
[upstream.md](upstream.md) for pinned upstream details.
