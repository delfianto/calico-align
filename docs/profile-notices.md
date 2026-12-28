# FlashAlign profile notices

Documentation index: [README.md](README.md).

`artifacts/` contains FlashAlign profile artifacts, not the FlashAlign runtime.
This is not legal advice; keep the source declarations with any redistributed
profile.

## Software

- **FlashAlign** (llama.cpp patch, `profile_gguf.py`, inspector, evaluation
  harness) is **AGPL-3.0-only**, copyright Aevonix Inc and contributors. A
  commercial licence is available from Aevonix. See
  [COMMERCIAL.md](https://github.com/Aevonix/FlashAlign/blob/main/COMMERCIAL.md).
- **calico-align** is AGPL-3.0-only and derived from FlashAlign; see the root
  [`LICENSE`](../LICENSE) and [`upstream.md`](upstream.md).
- **llama.cpp** is MIT. Patched builds retain `LICENSE.llama.cpp` and the
  Aevonix notice.
- The fitter/probe/synthetic/scale-test code ported from the MIT
  **llama-profile** repository retains its MIT provenance; see
  [`notice.md`](notice.md) and
  [`../licenses/mit-llama-profile.txt`](../licenses/mit-llama-profile.txt).
  Runner YAML profiles in `llama-profile` remain MIT.
- **Apache-2.0** text for the profile data is in
  [`../licenses/apache-2.0.txt`](../licenses/apache-2.0.txt).

## Profiles

| Directory | Stock / base | Edited target | Declared terms |
| --- | --- | --- | --- |
| `artifacts/gemma4-26b-a4b-v1/` | RedHatAI Gemma 4 26B-A4B FP8; base `google/gemma-4-26B-A4B-it` | OrcaRouter Gemma 4 26B-A4B Uncensored FP8 | Profile Apache-2.0; edited card declares `gemma` |
| `artifacts/gemma4-26b-a4b-trevor-fit/` | `unsloth/gemma-4-26B-A4B-it-GGUF` Q8_0 | `TrevorJS/gemma-4-26B-A4B-it-uncensored-GGUF` Q8_0 (EGA abliteration) | Apache-2.0 on both sides |
| `artifacts/gemma4-e2b/` | `unsloth/gemma-4-E2B-it-GGUF` | WWTCyberLab Gemma 4 E2B abliterated | Base/stock Apache-2.0; edited card declares `gemma` |
| `artifacts/gemma4-e2b-synthetic/` | Rank-1 unit-direction fixture | none | Local test data |
| `artifacts/gemma4-e4b-abliterated-fit/` | `unsloth/gemma-4-E4B-it-GGUF` | WWTCyberLab Gemma 4 E4B abliterated, quantized by mradermacher | Base/stock Apache-2.0; edited card declares `gemma` |
| `artifacts/gemma4-12b-abliterated-fit/` | `unsloth/gemma-4-12b-it-GGUF` | Huihui Gemma 4 12B abliterated | Apache-2.0 on both sides |
| `artifacts/gemma4-31b-samequant-fit/` | `unsloth/gemma-4-31B-it-GGUF` | Wangzhang Gemma 4 31B abliterated | Apache-2.0 on both sides |
| `artifacts/llama-3.1-8b-abliterated-fit/` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` | `RichardErkhov/huihui-ai_-_Meta-Llama-3.1-8B-Instruct-abliterated-gguf` (huihui-ai abliterated) | Llama 3.1 Community Licence on both sides |
| `artifacts/qwen35-27b-abliterated-fit/` | `unsloth/Qwen3.8-27B-GGUF` | `Ji1an/Qwen3.8-27B-abliterated-UD-GGUF` | Apache-2.0 on both sides |
| `artifacts/qwen35moe-ornith-1.5-35b-a3b-abliterated-fit/` | `ornith-ai/Ornith-1.5-35B-A3B-GGUF` | `PocketAiHub/Ornith-1.5-35B-A3B-Abliterated-GGUF` | MIT on both sides |
| `artifacts/qwen4exp-35b-a3b-abliterated-fit/` | `unsloth/Qwen4-35B-A3B-GGUF` | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` | Apache-2.0 on both sides |
| `artifacts/muse-glimmer-30b-abliterated-fit/` | `mradermacher/Muse-Glimmer-30B-GGUF` (base `meta-models/Muse-Glimmer-30B`) | `cvgro/Muse-Glimmer-30B-Abliterated-GGUF` | Apache-2.0 on both sides |
| `artifacts/muse-glimmer-1.5-30b-abliterated-fit/` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` (base `meta-models/Muse-Glimmer-1.5-30B`) | `Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF` | Apache-2.0 on both sides |
| `artifacts/minicpm5-15b-a2.5b-abliterated-fit/` | `mradermacher/MiniCPM5-15B-A2.5B-GGUF` (base `openbmb/MiniCPM5-15B-A2.5B`) | `mradermacher/MiniCPM5-15B-A2.5B-Uncensored-Abliterated-GGUF` (base `master-is-six/MiniCPM5-15B-A2.5B-Uncensored-Abliterated`) | Apache-2.0 |
| `artifacts/qwen35-9b-abliterated-fit/` | `mradermacher/Qwen3.5-9B-GGUF` | `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` | Apache-2.0 |
| `artifacts/qwen35-ornith-1.5-9b-abliterated-fit/` | `mradermacher/Ornith-1.5-9B-GGUF` (base `ornith-ai/Ornith-1.5-9B`) | `mradermacher/Huihui-Ornith-1.5-9B-abliterated-GGUF` | MIT base; check derivative card terms |
| `artifacts/lfm3-1.7b-abliterated-fit/` | `LiquidAI/LFM3-1.7B-GGUF` (LFM Open License v1.0) | `Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF` | Check derivative card terms; LFM base terms |
| `artifacts/nemotron-cascade-3-30b-a3b-heretic-fit/` | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` (base `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, OpenMDW-1.1) | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF` (base `synthetic0x/...-Heretic`) | Upstream card lists license: other (OpenMDW-1.1 family); check derivative terms |

The local E2B/E4B fits are derived from edited checkpoints whose cards declare
`gemma`; the Apache-2.0 declarations of the Google Gemma 4 base and Unsloth
quantizations do not erase that separate declaration. The 12B and 31B edited
cards declare Apache-2.0 with the Gemma 4 licence link.

Attribution: Google Gemma 4, Qwen / Alibaba, Meta Llama, Ornith AI, Meta
Superintelligence Lab (Muse Glimmer), Unsloth, WWTCyberLab, Huihui, Wangzhang,
OrcaRouter, RedHatAI, TrevorJS, Ji1an, SC117, PocketAI Hub, mradermacher,
cvgro, RichardErkhov, Kujirachan, and Aevonix (FlashAlign runtime and the 26B
starter profile).

Source pins for the new artifacts:

- `nemotron-cascade-3-30b-a3b-heretic-fit`: stock
  `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` revision
  `95640b406dab1806a7bc7302ad03bb28a31315fb`; edited
  `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF` revision
  `974d4bf9f503a0836e6bf64c444cae0e27320550` (IQ4_XS pair, exact layout match).
- `lfm3-1.7b-abliterated-fit`: stock `LiquidAI/LFM3-1.7B-GGUF` revision
  `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`; edited
  `Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF` revision
  `d41a069845366e4770c12c104c1dff19ce7fe853` (Q8_0 pair).
- `minicpm5-15b-a2.5b-abliterated-fit`: stock
  `mradermacher/MiniCPM5-15B-A2.5B-GGUF` revision
  `d5f9dd065f92731462f2f1efeee8998393e2465b`; edited
  `mradermacher/MiniCPM5-15B-A2.5B-Uncensored-Abliterated-GGUF` revision
  `b99a50878deade1c99818ee176562da7b941c068`.
- `qwen35-9b-abliterated-fit`: stock `mradermacher/Qwen3.5-9B-GGUF` revision
  `664ad08c870c0a6e80798eb4a98e2335ec6e93b4`; edited
  `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` revision
  `419ca34f424adbd9276c09e0271cb6b718e8da1d`.
- `qwen35-ornith-1.5-9b-abliterated-fit`: stock
  `mradermacher/Ornith-1.5-9B-GGUF` revision
  `39c0ed89831977862629347f2ac18cc3b0347785`; edited
  `mradermacher/Huihui-Ornith-1.5-9B-abliterated-GGUF` revision
  `ea07de5ddbf7bac67aee9db5d525e9ea830e9e0d` (Q8 fit pair).
- `gemma4-26b-a4b-trevor-fit`: stock `unsloth/gemma-4-26B-A4B-it-GGUF`
  revision `c099eb48e663fd284577b04978a94ffccb261841`; edited
  `TrevorJS/gemma-4-26B-A4B-it-uncensored-GGUF` revision
  `cedaddbd62e0f3a8a48886645f7d7c9c4df0a39a` (both Q8_0, matching 658-tensor
  layout).
- Non-Gemma artifacts:

- `llama-3.1-8b-abliterated-fit`: stock bartowski revision
  `bf5b95e96dac0462e2a09145ec66cae9a3f12067`; edited RichardErkhov revision
  `fffb00ad5cdbcc6c458e0852fa2e59c088a75e15`.
- `qwen35-27b-abliterated-fit`: stock Unsloth revision
  `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`; edited Ji1an revision
  `574d462bd8b22418904c463772bfb58e48bad570`.
- `qwen35moe-ornith-1.5-35b-a3b-abliterated-fit`: stock Ornith AI revision
  `12393612fd4f730ff5aadc23e9b8f9648aa49ceb`; edited PocketAiHub revision
  `78c2971382a49b442ce044fd4e17169217b0b36c`.
- `qwen4exp-35b-a3b-abliterated-fit`: stock Unsloth revision
  `3260a77d6f04ad2a5b227b1915b6a1d148140fad`; edited SC117 revision
  `f0341d188c5a9b7b1189705216afc071a94646c7`.
- `muse-glimmer-30b-abliterated-fit`: stock mradermacher revision
  `265f0f62067267305997b452afb9f8f228c0b637`; edited cvgro revision
  `eb5457bc6b23ca0d4ffd7aecf3af9a7967573cb5`.
- `muse-glimmer-1.5-30b-abliterated-fit`: stock Unsloth revision
  `3fd47b689ebdc2e160b537717cae869a85e1811a`; edited Kujirachan revision
  `aabba3b4719fd57174013a62edaf77c0accb6708`.

## Upstream notices

- [Aevonix NOTICE](https://github.com/Aevonix/FlashAlign/blob/main/NOTICE.md)
- [Aevonix third-party notices](https://github.com/Aevonix/FlashAlign/blob/main/THIRD_PARTY_NOTICES.md)
- [Aevonix profile sources](https://github.com/Aevonix/FlashAlign/blob/main/profiles/SOURCES.md)
- [Gemma 4 Apache-2.0 terms](https://ai.google.dev/gemma/apache_2)
- [llama.cpp licence](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)
