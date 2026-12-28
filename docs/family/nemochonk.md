# Mistral 5 Nano / NemoChonk (`nemochonk`)

> **Scope note (2026-12-28):** the local Q4 checkpoint is ~53 GB, outside the
> repo's new 12–24 GB VRAM desktop scope. Keep this as reference until a
> ≤24 GB quant/pruned variant is practical; see [candidates.md](../candidates.md).

## Characteristics

The model sometimes called “Nemotron Nano from Mistral” is **Mistral 5 Nano
Preview**: `mistralai/NemoChonk-Nano-95B-A7B-Preview`. It is jointly pretrained
with NVIDIA through the Nemotron Coalition and is not an NVIDIA Nemotron model.

- 95.2B total / 6.7B active MoE, hidden 3072, 40 blocks, 512 routed experts /
  10 active, 1M context, text+image input.
- License: Mistral 5 Ecosystem Open-Weight License (not MIT/Apache).
- Pinned llama.cpp `a730967` already contains `nemochonk` runtime support
  (`src/models/nemochonk.cpp`), but CalicoAlign's patch allow-list, converter,
  and fitter do not include it yet.
- Header scan of `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL`
  (53.4 GB across two shards) found 91 candidate tensors: 37 `attn_output`,
  2 dense `ffn_down`, 26 `ffn_down_shexp`, 26 `ffn_down_exps`.
- Candidate edited copy:
  `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF` matching
  `UD-Q4_K_XL` shards.

## Adapter artifact

None yet.

## Implementation notes

- Allow-list `nemochonk` in the patch/converter/fitter; attention, dense MLP and
  shared-expert sites fit the existing `build_lora_mm` hooks.
- Routed `ffn_down_exps` operates in the 768-dim MoE latent space
  (`ffn_latent_up` projects back to hidden), so full routed coverage needs a
  combined hidden-output hook and fitter extension analogous to `qwen4exp`
  but through the latent projection.
- The 512-expert 3D tensors are large; fitting them will be much heavier than
  earlier MoE fits.

## Probe and benchmark results

Not run — no artifact yet. Candidate datasets and storage conventions are in
[benchmarking.md](../benchmarking.md) and `benchmarks/`.
