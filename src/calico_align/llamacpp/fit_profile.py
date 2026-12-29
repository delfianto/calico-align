#!/usr/bin/env python3
"""Fit a rank-1 FlashAlign projection from a stock/edited GGUF pair.

The llama.cpp FlashAlign adapter and Aevonix converter support `gemma4`,
`llama`, `muse-glimmer`, `qwen35`, `qwen35moe` and `qwen4exp` GGUF
architectures. For each selected output site this computes
    D = W_stock - W_edited
and takes the dominant output-space direction of D as the removed direction.
For a pure abliteration edit D is approximately c * r * (r^T W), so the same
projection applied to the stock weights approximates the edited model.

For MoE architectures the fused `ffn_down_exps` site stacks every routed
expert's down-projection delta and writes one shared basis applied to the
combined routed-MLP output (`combined_mlp_out`).

This is an approximate fit, not an Aevonix profile. It prints the fraction of
each delta captured by the rank-1 term so you can judge the result. Use
--list-sites to inspect any mapped GGUF layout.
"""

import argparse
import hashlib
import json
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# How GGUF tensor kinds map onto a standard FlashAlign profile site. The
# `tensor` template is the source-model name understood by Aevonix's converter
# (engines/llamacpp/profile_gguf.py); it is not the GGUF tensor name.
STANDARD_DENSE_SITES = {
    "attn_output": {
        "site": "attn_out",
        "tensor": "model.language_model.layers.{layer}.self_attn.o_proj.weight",
    },
    "ffn_down": {
        "site": "mlp_out",
        "tensor": "model.language_model.layers.{layer}.mlp.down_proj.weight",
    },
}

ARCH_SPECS = {
    "dory2": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down", "ssm_out"),
        "sites": {
            **STANDARD_DENSE_SITES,
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            },
        },
    },
    "deepseek2": {
        "wired": True,
        "default_sites": (
            "attn_output",
            "ffn_down",
            "ffn_down_shexp",
            "ffn_down_exps",
        ),
        "sites": {
            **STANDARD_DENSE_SITES,
            "ffn_down_shexp": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "lfm2moe": {
        "wired": True,
        "default_sites": (
            "attn_output",
            "ffn_down",
            "shortconv_out",
            "ffn_down_exps",
        ),
        "sites": {
            **STANDARD_DENSE_SITES,
            "shortconv_out": {
                "site": "shortconv_out",
                "tensor": "model.language_model.layers.{layer}.conv.out_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "nemotron_h_moe": {
        "wired": True,
        "default_sites": (
            "attn_output",
            "ssm_out",
            "ffn_down",
            "ffn_down_shexp",
            "ffn_down_exps",
        ),
        "sites": {
            **STANDARD_DENSE_SITES,
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.mamba.out_proj.weight",
            },
            "ffn_down_shexp": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "gemma4": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down", "ffn_down_exps"),
        "sites": {
            **STANDARD_DENSE_SITES,
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "gpt-oss": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down_exps"),
        "sites": {
            "attn_output": STANDARD_DENSE_SITES["attn_output"],
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "lfm3": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down", "shortconv_out"),
        "sites": {
            **STANDARD_DENSE_SITES,
            "shortconv_out": {
                "site": "shortconv_out",
                "tensor": "model.language_model.layers.{layer}.conv.out_proj.weight",
            },
        },
    },
    "nanbeige": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down"),
        "sites": STANDARD_DENSE_SITES,
    },
    "llama": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down"),
        "sites": STANDARD_DENSE_SITES,
    },
    "minicpm5_moe": {
        "wired": True,
        "default_sites": (
            "attn_output",
            "ffn_down",
            "ffn_down_shexp",
            "ffn_down_exps",
        ),
        "sites": {
            **STANDARD_DENSE_SITES,
            "ffn_down_shexp": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "muse-glimmer": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down"),
        "sites": STANDARD_DENSE_SITES,
    },
    "qwen35": {
        "wired": True,
        "default_sites": ("token_embd", "attn_output", "ssm_out", "ffn_down"),
        "sites": {
            "token_embd": {
                "site": "embedding_out",
                "tensor": "model.language_model.embed_tokens.weight",
                "layer": 0,
                "embedding": True,
            },
            "attn_output": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.self_attn.o_proj.weight",
            },
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            },
            "ffn_down": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.down_proj.weight",
            },
        },
    },
    # MoE layouts: attention/SSM outputs, the shared-expert down projection
    # and the routed experts' combined output projection.
    "qwen35moe": {
        "wired": True,
        "default_sites": (
            "token_embd",
            "attn_output",
            "ssm_out",
            "ffn_down_shexp",
            "ffn_down_exps",
        ),
        "sites": {
            "token_embd": {
                "site": "embedding_out",
                "tensor": "model.language_model.embed_tokens.weight",
                "layer": 0,
                "embedding": True,
            },
            "attn_output": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.self_attn.o_proj.weight",
            },
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            },
            "ffn_down_shexp": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "qwen4exp": {
        "wired": True,
        "default_sites": (
            "token_embd",
            "attn_output",
            "ssm_out",
            "ffn_down_shexp",
            "ffn_down_exps",
            "ple_value",
        ),
        "sites": {
            "token_embd": {
                "site": "embedding_out",
                "tensor": "model.language_model.embed_tokens.weight",
                "layer": 0,
                "embedding": True,
            },
            "attn_output": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.self_attn.o_proj.weight",
            },
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            },
            "ple_value": {
                "site": "ple_value_out",
                "tensor": "model.language_model.layers.{layer}.ple.value_proj.weight",
            },
            "ffn_down_shexp": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight",
            },
            "ffn_down_exps": {
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.experts.down_proj",
                "fused": True,
            },
        },
    },
    "sensenova_loop": {
        "wired": True,
        "default_sites": ("token_embd", "attn_output", "ssm_out", "ffn_down"),
        "sites": {
            "token_embd": {
                "site": "embedding_out",
                "tensor": "model.language_model.embed_tokens.weight",
                "layer": 0,
                "embedding": True,
            },
            "attn_output": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.self_attn.o_proj.weight",
            },
            "ssm_out": {
                "site": "attn_out",
                "tensor": "model.language_model.layers.{layer}.linear_attn.out_proj.weight",
            },
            "ffn_down": {
                "site": "mlp_out",
                "tensor": "model.language_model.layers.{layer}.mlp.down_proj.weight",
            },
        },
    },
    "raon1nano": {
        "wired": True,
        "default_sites": ("attn_output", "ffn_down"),
        "sites": STANDARD_DENSE_SITES,
    },
}


def load_model(path: Path) -> dict[str, Any]:
    from gguf import GGUFReader  # pyright: ignore[reportMissingImports]

    reader: Any = GGUFReader(path, "r")
    arch = reader.get_field("general.architecture").contents()
    tensors = {t.name: t for t in reader.tensors}
    fields = reader.fields

    def field(name: str, default: Any = None) -> Any:
        return fields[name].contents() if name in fields else default

    hidden = field(f"{arch}.embedding_length")
    if hidden is None and "token_embd.weight" in tensors:
        hidden = int(tensors["token_embd.weight"].shape[0])
    if hidden is None:
        raise SystemExit(f"{path}: cannot determine embedding width")
    block_count = field(f"{arch}.block_count")
    nextn = field(f"{arch}.nextn_predict_layers", 0) or 0
    return {
        "arch": arch,
        "tensors": tensors,
        "hidden": int(hidden),
        "block_count": int(block_count) if block_count is not None else None,
        "trunk_layers": int(block_count - nextn) if block_count is not None else None,
        "nextn_layers": int(nextn),
    }


def tensor_layer_and_kind(name: str) -> tuple[int, str] | None:
    if name == "token_embd.weight":
        return 0, "token_embd"
    if not name.startswith("blk.") or not name.endswith(".weight"):
        return None
    parts = name.split(".")
    if len(parts) == 4:
        return int(parts[1]), parts[2]
    if len(parts) == 5 and parts[2:4] == ["shortconv", "out_proj"]:
        return int(parts[1]), "shortconv_out"
    return None


def tensor_dimensions(shape: Sequence[int] | np.ndarray) -> int:
    """Count effective dimensions after trimming GGUF trailing singleton pads."""
    dims = len(shape)
    while dims > 1 and int(shape[dims - 1]) == 1:
        dims -= 1
    return dims


def available_sites(
    model: dict[str, Any], selected: set[str] | None = None
) -> list[tuple[str, int, str]]:
    """Return [(tensor_name, layer, kind)] for usable output site tensors."""
    spec = ARCH_SPECS.get(model["arch"])
    if spec is None:
        return []
    rows = []
    for name in model["tensors"]:
        parsed = tensor_layer_and_kind(name)
        if parsed is None:
            continue
        layer, kind = parsed
        if kind not in spec["sites"]:
            continue
        if selected is not None and kind not in selected:
            continue
        if model["trunk_layers"] is not None and layer >= model["trunk_layers"]:
            continue
        fused = bool(spec["sites"][kind].get("fused"))
        dims = tensor_dimensions(model["tensors"][name].shape)
        if dims != (3 if fused else 2):
            continue
        rows.append((name, layer, kind))
    rows.sort(key=lambda row: (row[1], row[2], row[0]))
    return rows


def dequant(tensor: Any) -> np.ndarray:
    from gguf.quants import dequantize  # pyright: ignore[reportMissingImports]

    array = np.asarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
    # GGUF pads 2D/3D tensors to 4 dimensions; dequantize reverses the shape
    # order, putting those trailing raw singleton pads at the front.
    while array.ndim > 1 and array.shape[0] == 1:
        array = array[0]
    return array


def top_direction(
    delta: np.ndarray, iterations: int = 40, seed: int = 12345
) -> tuple[np.ndarray, float]:
    """Dominant left singular vector of delta, shape [out, in]."""
    out_dim = delta.shape[0]
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(out_dim).astype(np.float32)
    vector /= np.linalg.norm(vector)
    for _ in range(iterations):
        projected = delta.T @ vector  # [in]
        vector = delta @ projected  # [out]
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError("degenerate delta")
        vector /= norm
    projected = delta.T @ vector
    sigma = float(np.linalg.norm(projected))
    return vector, sigma


def top_direction_fused(
    delta: np.ndarray, iterations: int = 40, seed: int = 12345
) -> tuple[np.ndarray, float]:
    """Dominant left singular vector of stacked expert deltas, shape [E, out, in]."""
    if delta.ndim != 3:
        raise ValueError("fused delta must have shape [experts, out, in]")
    out_dim = delta.shape[1]
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(out_dim).astype(np.float32)
    vector /= np.linalg.norm(vector)
    for _ in range(iterations):
        projected = np.einsum("eoi,o->ei", delta, vector)
        vector = np.einsum("eoi,ei->o", delta, projected)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError("degenerate delta")
        vector /= norm
    projected = np.einsum("eoi,o->ei", delta, vector)
    sigma = float(np.linalg.norm(projected))
    return vector, sigma


def top_directions(
    delta: np.ndarray, rank: int, iterations: int = 3, seed: int = 12345
) -> tuple[np.ndarray, float]:
    """Top-rank left singular subspace of delta, shape [rank, out]."""
    if rank < 1:
        raise ValueError("rank must be positive")
    if rank == 1:
        direction, sigma = top_direction(delta, seed=seed)
        return direction.reshape(1, -1), sigma
    out_dim, in_dim = delta.shape
    if rank > min(out_dim, in_dim):
        raise ValueError("rank exceeds delta dimensions")
    rng = np.random.default_rng(seed)
    width = min(out_dim, in_dim, rank + max(4, rank // 2))
    omega = rng.standard_normal((in_dim, width)).astype(np.float32)
    q, _ = np.linalg.qr(delta @ omega)
    for _ in range(iterations):
        q, _ = np.linalg.qr(delta @ (delta.T @ q))
    small = q.T @ delta
    u, s, _ = np.linalg.svd(small, full_matrices=False)
    q_left = (q @ u[:, :rank]).T.astype(np.float32)
    # enforce orthonormal rows explicitly
    q_left = np.linalg.qr(q_left.T)[0].T.astype(np.float32)
    sigma_eff = float(np.linalg.norm(s[:rank]))
    return q_left, sigma_eff


def projection_scale_matrix(
    weight: np.ndarray,
    delta: np.ndarray,
    q: np.ndarray,
    *,
    mode: str = "ls",
) -> float:
    """Least-squares strength for a rank-r orthonormal output basis Q [rank, out]."""
    if mode != "ls":
        raise ValueError("rank > 1 currently supports --scale-mode ls only")
    projected_weight = q @ weight
    projected_delta = q @ delta
    numerator = float(np.sum(projected_weight * projected_delta))
    denominator = float(np.sum(projected_weight * projected_weight))
    return numerator / denominator if denominator > 1e-24 else 0.0


def projection_scale(
    weight: np.ndarray,
    delta: np.ndarray,
    direction: np.ndarray,
    sigma: float,
    *,
    mode: str = "ls",
    fused: bool = False,
    embedding: bool = False,
) -> float:
    """Estimate the output-projection strength for one site.

    ``frob`` matches the legacy fitter (||delta||_F / ||W^T u||),
    ``sigma`` uses the rank-1 singular value, and ``ls`` minimizes the
    rank-1 projection residual against the weight delta.
    """
    if fused:
        projected_weight = np.einsum("eoi,o->ei", weight, direction)
        if mode == "ls":
            projected_delta = np.einsum("eoi,o->ei", delta, direction)
            numerator = float(np.sum(projected_delta * projected_weight))
        elif mode == "sigma":
            numerator = sigma
        elif mode == "frob":
            numerator = float(np.linalg.norm(delta))
        else:
            raise ValueError(f"unknown scale mode {mode}")
        denom = float(np.linalg.norm(projected_weight))
        if mode == "ls":
            denominator = float(np.sum(projected_weight * projected_weight))
            return numerator / denominator if denominator > 1e-24 else 0.0
    elif embedding:
        projected_weight = weight @ direction
        if mode == "ls":
            projected_delta = delta @ direction
            numerator = float(np.sum(projected_delta * projected_weight))
        elif mode == "sigma":
            numerator = sigma
        else:
            numerator = float(np.linalg.norm(delta))
        denom = float(np.linalg.norm(projected_weight))
        if mode == "ls":
            denominator = float(np.sum(projected_weight * projected_weight))
            return numerator / denominator if denominator > 1e-24 else 0.0
    else:
        projected_weight = weight.T @ direction
        if mode == "ls":
            projected_delta = delta.T @ direction
            numerator = float(np.sum(projected_delta * projected_weight))
        elif mode == "sigma":
            numerator = sigma
        else:
            numerator = float(np.linalg.norm(delta))
        denom = float(np.linalg.norm(projected_weight))
        if mode == "ls":
            denominator = float(np.sum(projected_weight * projected_weight))
            return numerator / denominator if denominator > 1e-24 else 0.0
    return numerator / denom if denom > 1e-12 else 0.0


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict[str, Any]] = {}
    offset = 0
    payload: list[bytes] = []
    for key, array in tensors.items():
        array = np.ascontiguousarray(array, dtype="<f4")
        start = offset
        offset += array.nbytes
        header[key] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [start, offset],
        }
        payload.append(array.tobytes())
    raw_header = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(raw_header)))
        stream.write(raw_header)
        for chunk in payload:
            stream.write(chunk)


def list_sites(model: dict[str, Any], selected: set[str] | None) -> dict[str, dict[str, Any]]:
    spec = ARCH_SPECS.get(model["arch"])
    print(
        json.dumps(
            {
                "arch": model["arch"],
                "wired": bool(spec and spec.get("wired")),
                "hidden_size": model["hidden"],
                "block_count": model["block_count"],
                "trunk_layers": model["trunk_layers"],
                "nextn_layers": model["nextn_layers"],
                "known_kinds": sorted(spec["sites"]) if spec else [],
                "usable_sites": len(available_sites(model, selected)),
            },
            indent=2,
        )
    )
    counts: dict[str, dict[str, Any]] = {}
    for name, _layer, kind in available_sites(model, selected):
        counts.setdefault(
            kind,
            {
                "count": 0,
                "shape": [int(v) for v in model["tensors"][name].shape],
                "first": name,
                "last": name,
            },
        )
        counts[kind]["count"] += 1
        counts[kind]["last"] = name
    for kind, info in sorted(counts.items()):
        print(
            f"{kind:16s} {info['count']:4d}  gguf_shape={info['shape']}  "
            f"{info['first']} .. {info['last']}"
        )
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--abliterated", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--name", default="local-model")
    parser.add_argument("--model-id", default="unsloth/gemma-4-E2B-it-GGUF")
    parser.add_argument("--revision", default="0314792d7f1f7e229411f620751375812bb9faf2")
    parser.add_argument(
        "--sites",
        default=None,
        help="comma-separated site kinds to fit; defaults depend on architecture",
    )
    parser.add_argument("--min-captured", type=float, default=0.05)
    parser.add_argument("--min-scale", type=float, default=0.25)
    parser.add_argument("--max-scale", type=float, default=8.0)
    parser.add_argument(
        "--scale-mode",
        choices=("ls", "sigma", "frob"),
        default="ls",
        help="site scale estimator; ls is rank-1 least squares, frob is the legacy norm estimate",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help="output-projection rank per site (default 1; fused/embedding require 1)",
    )
    parser.add_argument(
        "--list-sites", action="store_true", help="print usable site tensors for --stock and exit"
    )
    args = parser.parse_args(argv)

    stock_model = load_model(args.stock)
    arch = stock_model["arch"]
    spec = ARCH_SPECS.get(arch)

    selected_sites = None
    if args.sites is not None:
        selected_sites = {item.strip() for item in args.sites.split(",") if item.strip()}
        allowed = set(spec["sites"]) if spec else set()
        unknown = selected_sites - allowed
        if not selected_sites or unknown:
            raise SystemExit(
                f"--sites for {arch} must be a comma-separated subset of: "
                + (", ".join(sorted(allowed)) if allowed else "(architecture has no site map)")
            )

    if args.list_sites:
        list_sites(stock_model, selected_sites)
        return

    if not args.abliterated:
        parser.error("--abliterated is required unless --list-sites is used")
    if not args.out:
        parser.error("--out is required unless --list-sites is used")
    if spec is None:
        raise SystemExit(
            f"unsupported GGUF architecture {arch}; "
            "known architectures: " + ", ".join(sorted(ARCH_SPECS))
        )
    if not spec.get("wired"):
        raise SystemExit(
            f"{arch} is not wired into the llama.cpp FlashAlign runtime/converter yet. "
            "Use --list-sites to inspect it, or see docs/refit.md for the "
            "runtime and converter extension needed."
        )
    if selected_sites is None:
        selected_sites = set(spec["default_sites"])
    if args.rank > min(128, stock_model["hidden"]):
        raise SystemExit(f"--rank {args.rank} exceeds maximum {min(128, stock_model['hidden'])}")

    edited_model = load_model(args.abliterated)
    if edited_model["arch"] != arch:
        raise SystemExit(f"architecture mismatch: {arch} != {edited_model['arch']}")
    if edited_model["hidden"] != stock_model["hidden"]:
        raise SystemExit(
            f"hidden width mismatch: {stock_model['hidden']} != {edited_model['hidden']}"
        )

    stock = stock_model["tensors"]
    abliterated = edited_model["tensors"]
    hidden = stock_model["hidden"]
    rows = available_sites(stock_model, selected_sites)
    rows = [row for row in rows if row[0] in abliterated]

    sites: list[dict[str, Any]] = []
    tensors: dict[str, np.ndarray] = {}
    stats: list[tuple[str, float, float]] = []
    for name, layer, kind in rows:
        site_spec = spec["sites"][kind]
        is_embedding = bool(site_spec.get("embedding"))
        fused = bool(site_spec.get("fused"))
        stock_tensor = stock[name]
        edited_tensor = abliterated[name]
        if (
            stock_tensor.tensor_type == edited_tensor.tensor_type
            and stock_tensor.data.shape == edited_tensor.data.shape
            and np.array_equal(stock_tensor.data, edited_tensor.data)
        ):
            print(f"skip {name}: zero delta")
            continue
        ws = dequant(stock_tensor)
        wa = dequant(edited_tensor)
        if ws.shape != wa.shape:
            print(f"skip {name}: shape {ws.shape} != {wa.shape}")
            continue
        if fused:
            if args.rank != 1:
                raise SystemExit("--rank > 1 is not supported for fused routed-expert sites")
            if ws.ndim != 3:
                print(f"skip {name}: expected 3D fused tensor, got {ws.shape}")
                continue
            if ws.shape[1] != hidden:
                print(f"skip {name}: output width {ws.shape[1]} != {hidden}")
                continue
            delta = ws - wa
            frob = float(np.linalg.norm(delta))
            if frob == 0.0:
                print(f"skip {name}: zero delta")
                continue
            try:
                direction, sigma = top_direction_fused(delta)
            except RuntimeError as exc:
                print(f"skip {name}: {exc}")
                continue
            scale = projection_scale(ws, delta, direction, sigma, mode=args.scale_mode, fused=True)
            directions = direction.reshape(1, -1)
        elif is_embedding:
            if args.rank != 1:
                raise SystemExit("--rank > 1 is not supported for embedding sites")
            if ws.shape[1] != hidden:
                print(f"skip {name}: output width {ws.shape[1]} != {hidden}")
                continue
            delta = ws - wa
            frob = float(np.linalg.norm(delta))
            if frob == 0.0:
                print(f"skip {name}: zero delta")
                continue
            try:
                direction, sigma = top_direction(delta.T)
            except RuntimeError as exc:
                print(f"skip {name}: {exc}")
                continue
            scale = projection_scale(
                ws, delta, direction, sigma, mode=args.scale_mode, embedding=True
            )
            directions = direction.reshape(1, -1)
        else:
            if ws.shape[0] != hidden:
                print(f"skip {name}: output width {ws.shape[0]} != {hidden}")
                continue
            delta = ws - wa
            frob = float(np.linalg.norm(delta))
            if frob == 0.0:
                print(f"skip {name}: zero delta")
                continue
            try:
                directions, sigma = top_directions(delta, args.rank)
            except (RuntimeError, ValueError) as exc:
                print(f"skip {name}: {exc}")
                continue
            if args.rank == 1:
                scale = projection_scale(ws, delta, directions[0], sigma, mode=args.scale_mode)
            else:
                scale = projection_scale_matrix(ws, delta, directions, mode=args.scale_mode)
        if scale < 0:
            # An anti-aligned least-squares scale means the basis sign should be
            # flipped so the stored positive strength points the right way.
            directions = -directions
            scale = -scale
        del ws, wa, delta

        captured = (sigma * sigma) / (frob * frob) if frob else 0.0
        scale = min(max(scale, args.min_scale), args.max_scale)
        stats.append((name, captured, scale))
        if captured < args.min_captured:
            continue
        site_kind = site_spec["site"]
        if is_embedding:
            site_layer = int(site_spec.get("layer", 0))
            site_tensor = site_spec["tensor"]
        else:
            site_layer = layer
            site_tensor = site_spec["tensor"].format(layer=layer)
        sites.append(
            {
                "layer": site_layer,
                "site": site_kind,
                "tensor": site_tensor,
                "rank": args.rank,
                "scale": round(float(scale), 6),
            }
        )
        tensors[f"L{site_layer}.{site_kind}.Q"] = directions.copy()

    if not sites:
        raise SystemExit("no usable sites")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": args.name,
        "model": {
            "id": args.model_id,
            "revision": args.revision,
        },
        "hidden_size": hidden,
        "sites": sites,
        "author": "local rank-1 fit",
        "status": "fit_from_stock_abliterated_delta",
    }
    profile_json = (json.dumps(manifest, indent=2) + "\n").encode()
    (args.out / "profile.json").write_bytes(profile_json)
    write_safetensors(args.out / "profile.safetensors", tensors)
    data = (args.out / "profile.safetensors").read_bytes()
    (args.out / "sha256.json").write_text(
        json.dumps(
            {
                "profile.json": hashlib.sha256(profile_json).hexdigest(),
                "profile.safetensors": hashlib.sha256(data).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )

    captured = np.array([s[1] for s in stats])
    scales = np.array([s[2] for s in stats])
    print(
        json.dumps(
            {
                "name": args.name,
                "architecture": arch,
                "sites_considered": len(stats),
                "sites_written": len(sites),
                "captured_mean": round(float(captured.mean()), 4),
                "captured_median": round(float(np.median(captured)), 4),
                "captured_max": round(float(captured.max()), 4),
                "scale_mean": round(float(scales.mean()), 4),
                "scale_min": round(float(scales.min()), 4),
                "scale_max": round(float(scales.max()), 4),
            },
            indent=2,
        )
    )
    for name, cap, scale in stats:
        print(f"{name:34s} captured={cap:6.3f} scale={scale:6.3f}")


if __name__ == "__main__":
    main()
