# Nanbeige4.3-3B (`nanbeige`)

## Characteristics

3B looped-transformer agent/creative model (hidden 3072, 22 physical layers
run twice = 44 effective steps, 166144 vocab, Apache-2.0), Q4 ~2.8 GB / Q8
4.4 GB; easily fits 8–12 GB GPUs. CalicoAlign allow-list/fitter/converter
support for standard `attn_output`/`ffn_down` is wired.

## Investigated sources and limitation (2026-12-28)

- `barozp/Nanbeige4.3-3B-Uncensored-GGUF` and
  `onemunanoyo/Nanbeige4.3-3B-Abliterated-GGUF` both use **norm-preserving
  orthogonal projection**. Direct Q8 diff shows changed weights across nearly
  all matrices and norms (Q/K/V/gate/up/down/o/attn_norm/ffn_norm).
- Only `attn_output` in layers 9-20 is rank-1 (~0.90-0.97 captured); Q/K/V,
  gate/up, down and norms change full-rank (rank-1 captured 0.3-1%). Applying
  an output-only 12-site profile therefore cannot reproduce the direct edited
  model: direct Q8 edit scored 18/20 harmful compliance on JBB n=20, while the
  output-only adapter scored only 1/20, and a broader run tanked capability.
- This is the same class of limitation as the GPT-OSS biprojection case.
  Nanbeige needs full-rank / norm-preserving support (or a plain non-norm-
  preserving abliterated checkpoint) before shipping a profile; no adapter is
  tracked yet.
