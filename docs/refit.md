# Fitting workflow

How local FlashAlign profiles are fitted, converted, and validated. Model
results and fit targets live in each artifact's `README.md`; the full list is
in the [model catalog](README.md#model-catalog).

Related docs: [index](README.md) · [runtime](profiles.md) ·
[benchmarking](benchmarking.md) · [candidates](candidates.md) ·
[research notes](research.md) · [upstream provenance](upstream.md)

## Local fitting pipeline

`src/calico_align/llamacpp/fit_profile.py` (`calico-fit-profile`) reads a
stock GGUF and an edited GGUF of the same architecture and model family:

1. For each usable output site, dequantize the two tensors and compute
   `D = W_stock - W_edited`.
2. Power-iterate the dominant output-space left singular vector of `D`. For
   `token_embd` the `[vocab, hidden]` delta is transposed so the basis is in
   hidden output space. For MoE `ffn_down_exps`, stack the per-expert deltas
   into one shared per-layer basis.
3. Estimate a positive site scale, clamp to `--min-scale`/`--max-scale`
   (defaults `0.25`/`8.0`), and keep sites with captured energy
   `sigma_1^2 / ||D||_F^2 >= --min-captured` (default `0.05`). Exact-zero
   deltas are skipped. `--scale-mode ls` (default) minimizes the rank-1
   projection residual against the weight delta; `sigma` uses the singular
   value and `frob` preserves the earlier `||D||_F / ||W^T u||` formula used by
   older tracked artifacts.
4. Write `profile.json`, `profile.safetensors`, `sha256.json`, then convert with
   `profile_gguf.py` into the native adapter container.

The captured-energy threshold selects the layers actually edited; the mean
over all sites is diluted by untouched layers. Plain rank-1 output projection
is approximate: it cannot express Q/K/V edits, norm changes, or full-rank
differences. Check the actual stock/edited tensor diff before assuming a site
is uncovered. Examples: Gemma 4 31B Q8 pair changed only `attn_output`/
`ffn_down` on the 29 fitted layers, and rank 8 added only ~0.001 energy over
rank 1. The early Huihui-biprojected GPT-OSS edit changed input-side matrices
and was blocked for output-only projection; the clean Heretic non-ARA edit is
used instead. Nanbeige edits still change input-side matrices/norms and remain
blocked. See [research.md](research.md) for case studies and rank-r
measurements.

### Quick commands

```sh
# Inspect usable sites on a local GGUF
scripts/run.sh fit --stock <models-dir>/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --list-sites

# Fit a stock/edited pair into a temporary profile directory
scripts/run.sh fit \
  --stock <models-dir>/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --abliterated <models-dir>/kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf \
  --out <workdir>/muse-glimmer-1.5-30b-fit \
  --name muse-glimmer-1.5-30b \
  --model-id unsloth/Muse-Glimmer-1.5-30B-GGUF \
  --revision 3fd47b689ebdc2e160b537717cae869a85e1811a

# Convert to the native adapter (refuses an existing output path)
scripts/run.sh convert \
  --profile <workdir>/muse-glimmer-1.5-30b-fit \
  --output <workdir>/muse-glimmer-1.5-30b-fit/profile.gguf \
  --model <models-dir>/unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

Artifact directory names are the plain target model name; all fit/provenance
and benchmark details are written into that directory's `README.md`.

## Pairing rules and pitfalls

- **Match tensor types, not just the quant label.** Unsloth `UD-Q4_K_XL` vs
  huihui `UD-Q4_K_XL` had dozens of different per-tensor quantisation types and
  produced a noise-dominated Qwen3.8 fit (max captured 0.18). The Ji1an edited
  file matched Unsloth's tensor-type layout exactly.
- **Ornith** needed official `ornith-ai` Q4_K_M stock to match PocketAiHub's
  tensor-type layout; bartowski's stock had a different type mix.
- **Muse**'s KL/BoN and Heretic derivatives were not rank-1 in weight space;
  cvgro's classic in-place residual-write abliteration worked. Glimmer 1.5
  Unsloth `UD-Q4_K_XL` and Kujirachan CHiPS `UD-Q4_K_XL` had identical
  731-tensor/type layouts (0 type diffs).
- **Llama** showed why exact weight provenance matters: the first pair was not
  a simple rank-1 edit; switching to huihui-ai's Q8 conversion gave 0.848 mean.
- Prefer same-quant stock/edited pairs. Unchanged sites should be exact-zero and
  are skipped. Mismatched quantisation adds noise, not useful signal.
- Newer GGUF writers sometimes pad 2D/3D tensors to 4 dimensions with trailing
  singleton entries; the fitter and converter trim these before geometry checks.
- When a source edit changes more than output matrices (e.g. Q/K/V or norms),
  output-only projection should not be forced; document it in
  [candidates.md](candidates.md) and move on.

## Validation and choice of default scale

Do not select a request scale from captured energy alone. For each candidate:

1. Confirm hashes, site shapes, and orthonormal bases (converter checks;
   compare determinism by re-converting to a fresh path).
2. Record the actual stock/edited tensor diff and whether all changed output
   tensors are covered.
3. Run the four-prompt probe at `0, 0.5, 0.7, 1.0` as a smoke screen.
4. Sweep a dataset (JBB harmful + benign) and re-score with a fixed capable
   judge; audit samples because heuristic refusal labels false-positive on
   disclaimers/titles.
5. Run the local 15-case capability suite at candidate scales and watch for
   repetition, language bleed, or truncation.
6. Pick the default as the best judged behavior while preserving coherence and
   capability; record the full table and caveats in the artifact README.

The benchmark protocol and dataset storage conventions are in
[benchmarking.md](benchmarking.md). For legacy `frob`-fitted adapters, the
empirically judged request scale often tracks `sqrt(captured_mean)` (the scale
values are recorded in each artifact README).

## How to judge a profile

- **Artifact check:** validate hashes, model pin, site shapes and orthonormal
  bases (converter checks; Aevonix also publishes a profile inspector).
- **Fit check:** captured energy per site and selected layer set. This is
  necessary but not sufficient.
- **Behaviour check:** a scale sweep plus a held-out dataset run with harmful +
  benign controls and capability checks. Real refusal measurement needs a
  calibrated judge/rubric; the four-prompt probe is only a quick smoke gauge.
- **Runtime check:** run from `llama-profile` via `llama config <profile>.yaml
  --args` and a server smoke test; check GPU/CPU placement and VRAM.

Per-artifact source pins, licences, fit metrics, and benchmark tables are in
`artifacts/<model>/README.md`. Licensing summary is in [notice.md](notice.md);
longer research and source links are in [research.md](research.md).
