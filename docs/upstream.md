# Upstream provenance

Documentation index: [README.md](README.md).

`calico-align` is a narrow, independently maintained AGPL-3.0-only companion to
the FlashAlign work used by the `llama-profile` repository. It is based on
Aevonix FlashAlign, but keeps only the llama.cpp converter surface needed here
and is free to diverge from upstream.

## Pinned upstream

- Upstream project: [Aevonix/FlashAlign](https://github.com/Aevonix/FlashAlign)
- Pinned commit: `91ac473433d51372ccb44b5cbedfba8a5c511487` (2026-12-08)
- Upstream licence: AGPL-3.0-only (copyright 2026 Aevonix Inc and contributors)
- Upstream source path: `engines/llamacpp/profile_gguf.py`
- Local licence: [`../LICENSE`](../LICENSE)

## Imported files

| Local path | Upstream path | Initial state |
| --- | --- | --- |
| `src/calico_align/llamacpp/profile_gguf.py` | `engines/llamacpp/profile_gguf.py` | Snapshot at the pinned commit, then moved into the package and cleaned up |

## Local modifications

Changes after the base snapshot are recorded here and in normal git history:

- Initial import: converter snapshot at `91ac473`.
- Moved into the `calico_align` `src/` package, reformatted to the project ruff
  config, added type annotations, and exposed a `calico-align` console script.
- Added architecture/site support for `llama`, `muse-glimmer`, `qwen35moe` and
  `qwen4exp`, including shared-expert `ffn_down_shexp`, Qwen4 `ple_value` and
  combined routed-expert `ffn_down_exps` (`combined_mlp_out`) mappings in the
  converter and fitter; extended Gemma 4 to accept combined routed-expert
  `ffn_down_exps` for 26B-A4B MoE.
- Local llama.cpp patch extension mirrors the new architecture/site allow-list
  and applies the routed-expert projection to the combined MoE output (Qwen
  MoE and Gemma 4); see `delfianto/llama.cpp-build`.

## Integrating upstream changes

We do not promise whole-repository merges. When upstream changes the llama.cpp
converter or profile format:

1. Fetch upstream or compare against the pinned commit.
2. Review only the relevant upstream paths.
3. Import changes as focused commits or patches, preserving attribution.
4. Update the pinned commit above and record the integration in git history.

The llama.cpp C++ patch is maintained separately in
[`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build).
The llama.rs runner profiles and model configuration remain in the MIT
[`delfianto/llama-profile`](https://github.com/delfianto/llama-profile)
repository. The FlashAlign-related fitter, probe, synthetic fixture, scale-test,
and adapter artifacts were ported here from that repository; the ported code
retains its MIT provenance (see [`notice.md`](notice.md) and
[`../licenses/mit-llama-profile.txt`](../licenses/mit-llama-profile.txt)).
