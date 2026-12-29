# SPDX-FileCopyrightText: 2026 Aevonix Inc and the respective contributors
# SPDX-License-Identifier: AGPL-3.0-only
# Commercial licensing: see COMMERCIAL.md in the FlashAlign repository.
"""Convert a standard output-projection profile into a native adapter container.

This copies runtime factors only. It does not fit a profile or read model payloads.
The matching FlashAlign llama.cpp patch is required by adapter.type.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

Profile = tuple[dict[str, Any], list[tuple[str, np.ndarray, float]], str]

SUPPORTED_ARCHITECTURES = (
    "dory2",
    "gemma4",
    "deepseek2",
    "gpt-oss",
    "lfm2moe",
    "lfm3",
    "llama",
    "minicpm5_moe",
    "nanbeige",
    "nemotron_h_moe",
    "muse-glimmer",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "sensenova_loop",
    "raon1nano",
)

ALLOWED_TARGETS = {
    "dory2": ("attn_output.weight", "ffn_down.weight", "ssm_out.weight"),
    "gemma4": ("attn_output.weight", "ffn_down.weight", "ffn_down_exps.weight"),
    "deepseek2": (
        "attn_output.weight",
        "ffn_down.weight",
        "ffn_down_shexp.weight",
        "ffn_down_exps.weight",
    ),
    "gpt-oss": ("attn_output.weight", "ffn_down_exps.weight"),
    "lfm2moe": (
        "attn_output.weight",
        "ffn_down.weight",
        "shortconv.out_proj.weight",
        "ffn_down_exps.weight",
    ),
    "lfm3": ("attn_output.weight", "ffn_down.weight", "shortconv.out_proj.weight"),
    "nemotron_h_moe": (
        "attn_output.weight",
        "ssm_out.weight",
        "ffn_down.weight",
        "ffn_down_shexp.weight",
        "ffn_down_exps.weight",
    ),
    "llama": ("attn_output.weight", "ffn_down.weight"),
    "nanbeige": ("attn_output.weight", "ffn_down.weight"),
    "minicpm5_moe": (
        "attn_output.weight",
        "ffn_down.weight",
        "ffn_down_shexp.weight",
        "ffn_down_exps.weight",
    ),
    "muse-glimmer": ("attn_output.weight", "ffn_down.weight"),
    "qwen35": (
        "token_embd.weight",
        "attn_output.weight",
        "ssm_out.weight",
        "ffn_down.weight",
    ),
    "qwen35moe": (
        "token_embd.weight",
        "attn_output.weight",
        "ssm_out.weight",
        "ffn_down_shexp.weight",
        "ffn_down_exps.weight",
    ),
    "qwen4exp": (
        "token_embd.weight",
        "attn_output.weight",
        "ssm_out.weight",
        "ffn_down_shexp.weight",
        "ffn_down_exps.weight",
        "ple_value.weight",
    ),
    "sensenova_loop": (
        "token_embd.weight",
        "attn_output.weight",
        "ssm_out.weight",
        "ffn_down.weight",
    ),
    "raon1nano": ("attn_output.weight", "ffn_down.weight"),
}


def effective_tensor_shape(shape: Sequence[int] | Any) -> list[int]:
    """Trim GGUF trailing singleton padding dimensions."""
    dims = [int(value) for value in shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dims


def validate_architecture_sites(
    architecture: str, items: list[tuple[str, np.ndarray, float]]
) -> None:
    allowed = ALLOWED_TARGETS[architecture]
    for target, _q, _scale in items:
        if not any(
            target == suffix if suffix == "token_embd.weight" else target.endswith("." + suffix)
            for suffix in allowed
        ):
            raise ValueError(f"{architecture} profiles support {', '.join(allowed)} only")


def read_snapshot(path: Path, limit: int) -> bytes:
    """Read one bounded regular-file snapshot without following special files."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("Profile file is not a bounded regular file")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())

    def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
        return (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )

    if len(raw) > limit or len(raw) != before.st_size or identity(before) != identity(after):
        raise ValueError("Profile file changed while being read")
    return raw


def read_profile(path: str | Path) -> Profile:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate metadata field")
            result[key] = value
        return result

    root = Path(path)
    raw = read_snapshot(root / "profile.json", 4 * 1024 * 1024)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Profile metadata too large")
    meta = json.loads(raw, object_pairs_hook=unique)
    if meta.get("transform", "projection") != "projection" or meta.get("requires", []) != []:
        raise ValueError("Only standard output projection is supported")
    model = meta.get("model")
    if not isinstance(model, dict) or any(
        not isinstance(model.get(key), str) or not model[key] for key in ["id", "revision"]
    ):
        raise ValueError("Profile must pin its model and revision")
    name = meta.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
        raise ValueError("Invalid profile name")
    hidden = meta.get("hidden_size")
    if type(hidden) is not int or not 1 <= hidden <= 16384:
        raise ValueError("Invalid hidden width")
    data = read_snapshot(root / "profile.safetensors", 256 * 1024 * 1024)
    if not 10 <= len(data) <= 256 * 1024 * 1024:
        raise ValueError("Invalid profile size")
    hashes = root / "sha256.json"
    if hashes.exists():
        expected = json.loads(read_snapshot(hashes, 4 * 1024 * 1024), object_pairs_hook=unique)
        for filename, content in [("profile.json", raw), ("profile.safetensors", data)]:
            if expected.get(filename) != hashlib.sha256(content).hexdigest():
                raise ValueError("Profile checksum mismatch")
    size = int.from_bytes(data[:8], "little")
    if not 2 <= size <= 4 * 1024 * 1024 or 8 + size > len(data):
        raise ValueError("Invalid tensor header")
    tensors = json.loads(data[8 : 8 + size], object_pairs_hook=unique)
    items: list[tuple[str, np.ndarray, float]] = []
    used: set[str] = set()
    ranges: list[tuple[int, int]] = []
    targets: set[str] = set()
    sites = meta.get("sites")
    if not isinstance(sites, list) or not 1 <= len(sites) <= 4096:
        raise ValueError("Invalid sites")
    for site in sites:
        if not isinstance(site, dict):
            raise ValueError("Invalid site")
        layer = site.get("layer")
        kind = site.get("site")
        rank = site.get("rank")
        if type(layer) is not int or not 0 <= layer < 1024:
            raise ValueError("Invalid layer")
        if type(rank) is not int or not 1 <= rank <= min(128, hidden):
            raise ValueError("Invalid rank")
        raw_scale = site.get("scale")
        if (
            not isinstance(raw_scale, (int, float))
            or isinstance(raw_scale, bool)
            or not math.isfinite(raw_scale)
            or raw_scale <= 0
            or raw_scale > float(np.finfo(np.float32).max) / 2
            or float(np.float32(raw_scale)) <= 0
        ):
            raise ValueError(
                "Site scales must be finite, positive FP32 values safe at request strength 2"
            )
        scale = float(np.float32(raw_scale))
        tensor = site.get("tensor")
        if (
            kind == "embedding_out"
            and layer == 0
            and tensor == "model.language_model.embed_tokens.weight"
        ):
            target = "token_embd.weight"
        elif (
            kind == "mlp_out"
            and tensor == f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        ):
            target = f"blk.{layer}.ffn_down.weight"
        elif (
            kind == "attn_out"
            and tensor == f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
        ):
            target = f"blk.{layer}.attn_output.weight"
        elif kind == "attn_out" and tensor in (
            f"model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            f"model.language_model.layers.{layer}.mamba.out_proj.weight",
        ):
            target = f"blk.{layer}.ssm_out.weight"
        elif (
            kind == "shortconv_out"
            and tensor == f"model.language_model.layers.{layer}.conv.out_proj.weight"
        ):
            target = f"blk.{layer}.shortconv.out_proj.weight"
        elif (
            kind == "mlp_out"
            and tensor == f"model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight"
        ):
            target = f"blk.{layer}.ffn_down_shexp.weight"
        elif (
            kind == "combined_mlp_out"
            and tensor == f"model.language_model.layers.{layer}.mlp.experts.down_proj"
        ):
            target = f"blk.{layer}.ffn_down_exps.weight"
        elif (
            kind == "ple_value_out"
            and tensor == f"model.language_model.layers.{layer}.ple.value_proj.weight"
        ):
            target = f"blk.{layer}.ple_value.weight"
        else:
            raise ValueError("Unsupported output projection site")
        if target in targets:
            raise ValueError("Duplicate target")
        targets.add(target)
        key = f"L{layer}.{kind}.Q"
        spec = tensors[key]
        if (
            spec.get("dtype") != "F32"
            or spec.get("shape") != [rank, hidden]
            or any(type(n) is not int for n in spec.get("shape", []))
        ):
            raise ValueError("Invalid Q tensor")
        start, end = spec["data_offsets"]
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end - start != rank * hidden * 4
            or 8 + size + end > len(data)
        ):
            raise ValueError("Invalid tensor bounds")
        ranges.append((start, end))
        used.add(key)
        q = (
            np.frombuffer(data, offset=8 + size + start, count=rank * hidden, dtype="<f4")
            .reshape(rank, hidden)
            .copy()
        )
        if not np.isfinite(q).all() or np.max(np.abs(q @ q.T - np.eye(rank))) > 2e-5:
            raise ValueError("Invalid or nonorthonormal basis")
        items.append((target, q, scale))
    if used != set(tensors) - {"__metadata__"}:
        raise ValueError("Unexpected tensors")
    ranges.sort()
    if (
        ranges[0][0] != 0
        or ranges[-1][1] != len(data) - 8 - size
        or any(a[1] != b[0] for a, b in itertools.pairwise(ranges))
    ):
        raise ValueError("Overlapping or noncontiguous tensors")
    return meta, items, hashlib.sha256(raw + data).hexdigest()


def convert(
    profile: str | Path,
    output: str | Path,
    gguf_python: str | Path,
    model: str | Path | None = None,
    architecture: str | None = None,
) -> dict[str, Any]:
    sys.path.insert(0, str(gguf_python))
    import gguf  # pyright: ignore[reportMissingImports]

    meta, items, digest = read_profile(profile)
    if Path(output).exists():
        raise ValueError("Output already exists")
    if model is not None:
        source = gguf.GGUFReader(model, "r")
        source_architecture = source.get_field("general.architecture").contents()
        if architecture is not None and architecture != source_architecture:
            raise ValueError("Explicit architecture differs from the model")
        architecture = source_architecture
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                "This package supports "
                + ", ".join(SUPPORTED_ARCHITECTURES)
                + " architectures only"
            )
        tensors = {t.name: t for t in source.tensors}
        for target, q, _scale in items:
            tensor = tensors.get(target)
            if tensor is None:
                raise ValueError("Model lacks " + target)
            shape = effective_tensor_shape(tensor.shape)
            if target.endswith(".ffn_down_exps.weight"):
                if len(shape) != 3:
                    raise ValueError("Model shape mismatch at " + target)
                width = shape[1]
            else:
                if len(shape) != 2:
                    raise ValueError("Model shape mismatch at " + target)
                width = shape[0] if target == "token_embd.weight" else shape[1]
            if width != q.shape[1]:
                raise ValueError("Model shape mismatch at " + target)
    architecture = architecture or "qwen35"
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            "This package supports " + ", ".join(SUPPORTED_ARCHITECTURES) + " architectures only"
        )
    validate_architecture_sites(architecture, items)
    writer = gguf.GGUFWriter(output, architecture)
    writer.add_type("adapter")
    writer.add_name(meta["name"])
    writer.add_string("adapter.type", "flashalign_projection")
    writer.add_float32("adapter.lora.alpha", 0.0)
    writer.add_uint32("flashalign.projection.version", 2)
    writer.add_string("flashalign.profile.digest", digest)
    writer.add_string("flashalign.profile.name", meta["name"])
    for target, q, scale in items:
        writer.add_float32("flashalign.projection.scale." + target, scale)
        writer.add_tensor(target + ".lora_a", np.ascontiguousarray(q, dtype=np.float32))
        writer.add_tensor(target + ".lora_b", np.ascontiguousarray(-q.T, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "name": meta["name"],
        "model": meta["model"],
        "sites": len(items),
        "profile_digest": digest,
        "adapter_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        "adapter_type": "flashalign_projection",
        "architecture": architecture,
        "site_scales": {target: scale for target, _q, scale in items},
        "fitted_from_weights": False,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gguf-python", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture", choices=SUPPORTED_ARCHITECTURES)
    args = parser.parse_args(argv)
    result = convert(
        args.profile,
        args.output,
        args.gguf_python,
        args.model,
        args.architecture,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
