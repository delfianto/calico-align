# calico-align

Experiments and a narrow, independently maintained implementation based on
[Aevonix FlashAlign](https://github.com/Aevonix/FlashAlign). Technically it is
not a drop-in fork: it keeps only the llama.cpp GGUF converter surface needed
for this setup and is expected to diverge as we add support for local models.

## Licence

AGPL-3.0-only. See [`LICENSE`](LICENSE). This repository is derived from
FlashAlign commit `91ac473`; see [`UPSTREAM.md`](UPSTREAM.md) and
[`NOTICE.md`](NOTICE.md).

## Current contents

- `engines/llamacpp/profile_gguf.py` — converter from the standard
  `profile.json` + `profile.safetensors` format into the native FlashAlign GGUF
  adapter container. Initial snapshot from upstream; local changes are tracked
  in `UPSTREAM.md` and git history.

## Usage

```sh
python3 engines/llamacpp/profile_gguf.py \
  --profile /path/to/profile \
  --output /path/to/profile.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py \
  --model /path/to/runtime-model.gguf
```

The matching patched llama.cpp build is maintained separately in
[`delfianto/llama.cpp-build`](https://github.com/delfianto/llama.cpp-build).
The fitter, profiles, and model notes are in the MIT
[`delfianto/llama-profile`](https://github.com/delfianto/llama-profile)
repository.
