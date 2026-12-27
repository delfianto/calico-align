from types import SimpleNamespace
from typing import Any

import numpy as np

from calico_align.llamacpp.fit_profile import (
    available_sites,
    tensor_layer_and_kind,
    top_direction,
)


def test_tensor_layer_and_kind_maps_block_and_embedding_names():
    assert tensor_layer_and_kind("blk.3.attn_output.weight") == (3, "attn_output")
    assert tensor_layer_and_kind("blk.3.ffn_down_shexp.weight") == (3, "ffn_down_shexp")
    assert tensor_layer_and_kind("token_embd.weight") == (0, "token_embd")
    assert tensor_layer_and_kind("blk.3.attn_norm.weight") == (3, "attn_norm")
    assert tensor_layer_and_kind("output.weight") is None


def test_available_sites_filters_trunk_and_2d_tensors():
    tensor2d = SimpleNamespace(shape=(4, 8))
    tensor3d = SimpleNamespace(shape=(4, 8, 2))
    model: dict[str, Any] = {
        "arch": "qwen4exp",
        "hidden": 4,
        "trunk_layers": 40,
        "tensors": {
            "blk.3.ssm_out.weight": tensor2d,
            "blk.39.attn_output.weight": tensor2d,
            "blk.40.attn_output.weight": tensor2d,
            "blk.3.ffn_down_shexp.weight": tensor2d,
            "blk.3.ffn_down_exps.weight": tensor3d,
        },
    }

    rows = available_sites(model)

    assert rows == [
        ("blk.3.ffn_down_shexp.weight", 3, "ffn_down_shexp"),
        ("blk.3.ssm_out.weight", 3, "ssm_out"),
        ("blk.39.attn_output.weight", 39, "attn_output"),
    ]


def test_top_direction_recovers_rank_one_basis():
    u = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    u /= np.linalg.norm(u)
    v = np.array([1.0, -1.0, 0.5], dtype=np.float32)
    delta = np.outer(u, v)

    direction, sigma = top_direction(delta)

    assert np.isclose(abs(float(np.dot(direction, u))), 1.0)
    assert np.isclose(sigma, float(np.linalg.norm(u) * np.linalg.norm(v)))
