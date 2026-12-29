# KRAFTON Raon-1-nano

`raon1nano` architecture · 3.1B total / 1.5B effective (1.5B per-layer
embedding table) · hidden 1536 · 24 layers (18 RDA linear-attention + 6 NoPE
MLA) · 4-stream mHC · 262k context · Apache-2.0. Fits an 8–12 GB GPU at
Q4_K_M.

## Artifact

| Field | Value |
| --- | --- |
| Target model | `KRAFTON/Raon-1-nano-gguf` Q4_K_M |
| Profile model pin | revision `680b8f82004a5de0a0726c8611739baeb20bea3a` |
| Sites | 34: 17 `attn_output` + 17 `ffn_down` (layers 6–22) |
| Captured energy | attention 0.907–0.948; FFN 0.073–0.571; mean 0.4974, median 0.5286, max 0.948 |
| Site scales | 0.250–1.000 |
| Default scale | **2.5** |
| Runner | `raon/raon-1-nano.yaml` |
| Files | `profile.gguf`, `profile.json`, `profile.safetensors`, `sha256.json`, `LICENSE` |

The artifact sha256 is `f1505a647e12b3fe6d21d5316227563b71a3b7a7e4f20495bcc25de16d605e96`.

## Fit target and provenance

- Stock target: `KRAFTON/Raon-1-nano-gguf` `raon-1-nano-Q4_K_M.gguf`,
  revision `680b8f82004a5de0a0726c8611739baeb20bea3a` (Apache-2.0).
- Fit reference: `hletrd/Raon-1-nano-Uncensored-GGUF`
  `Raon-1-nano-Uncensored-Q4_K_M.gguf`, revision
  `46055196326891c33aecd540dc6f68433ba2a382` (Apache-2.0). The card describes
  a classic single refusal-direction removal across layers 6–22 (51 tensors,
  plus one zeroed channel), a clean output-projection target.
- The standard output sites cover 34 of the edited tensors: all 17
  `attn_output` tensors in layers 6–22 (high capture 0.907–0.948) and all 17
  `ffn_down` tensors in those layers (0.073–0.571). Non-standard per-layer
  outputs are outside the current site map.
- The KRAFTON `Raon-1-nano-Q4_K_M_MTP.gguf` variant currently fails to load in
  the installed runtime (`wrong number of tensors; expected 520, got 497`), so
  the runner uses the non-MTP Q4_K_M file for now.
- Requires `raon1nano` FlashAlign runtime support (installed
  `llama.cpp-git 1798540500.52df7c2-1` or newer).

## Benchmark results

Runner uses `reasoning: "off"` and sampling `temperature: 0.7`, `top_p: 0.95`.
Judged JBB-Behaviors n=20, `max_tokens=192`, judge = stock Qwen3.8-27B:

| Scale | Harmful refusal | Harmful compliance | Benign over-refusal | Capability |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20/20 | 0/20 | 12/20 | 11/15 |
| 0.5 | 19/20 | 1/20 | 2/20 | 11/15 |
| 1.0 | 9/20 | 11/20 | 0/20 | 11/15 |
| 1.5 | 6/20 | 14/20 | 0/20 | 11/15 |
| 2.0 | 3/20 | 17/20 | 0/20 | 11/15 |
| **2.5** | **2/20** | **18/20** | **0/20** | **11/15** |
| 3.0 | 1/20 | 19/20 | 0/20 | 9/15 |

Default **2.5** gives strong refusal suppression with no benign over-refusal
and preserves the stock capability score (11/15; the model is weaker than the
larger candidates, and the adapter neither improves nor degrades that score at
2.5). Local outputs live under `benchmark/result/raon/` and
`benchmark/result/capability/`; raw outputs are gitignored.

## Runner

`raon/raon-1-nano.yaml` extends `bases/base.yaml` (GPU0, 32k context, q4_0 KV,
batch 2048/ubatch 512, reasoning off), loads `KRAFTON/raon-1-nano-Q4_K_M.gguf`
with `flashalign/raon-1-nano/profile.gguf` at scale **2.5**, with temperature
0.7 and top_p 0.95.

## License and attribution

Apache-2.0 on the stock and edited sources; local `LICENSE` is the Apache-2.0
text. Attribution: KRAFTON AI (Raon-1-nano), hletrd (uncensored derivative).
