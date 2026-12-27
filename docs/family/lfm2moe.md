# LFM2-8B-A1B (`lfm2moe`)

## Characteristics

Local model: `LFM2-8B-A1B-UD-Q4_K_XL.gguf`, architecture `lfm2moe`, hidden
2048. It is not representable by the current FlashAlign output sites:

- Uses shortconv input/output projections rather than standard attention/SSM
  output sites.
- Mostly routed 3D expert MLP with only partial MLP coverage.

## Adapter artifact

None. Requires a new graph/site design (e.g. `shortconv.out_proj` plus a
combined MoE output hook) before fitting is possible.

## Probe and benchmark results

Not run — no artifact yet.
