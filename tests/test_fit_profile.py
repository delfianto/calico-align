from types import SimpleNamespace
from typing import Any

import numpy as np

from calico_align.llamacpp.fit_profile import (
    ARCH_SPECS,
    available_sites,
    tensor_layer_and_kind,
    top_direction,
    top_direction_fused,
)


def test_tensor_layer_and_kind_maps_block_and_embedding_names():
    assert tensor_layer_and_kind("blk.3.attn_output.weight") == (3, "attn_output")
    assert tensor_layer_and_kind("blk.3.ffn_down_shexp.weight") == (3, "ffn_down_shexp")
    assert tensor_layer_and_kind("token_embd.weight") == (0, "token_embd")
    assert tensor_layer_and_kind("blk.3.attn_norm.weight") == (3, "attn_norm")
    assert tensor_layer_and_kind("output.weight") is None


def test_available_sites_filters_trunk_and_expected_tensor_dimensions():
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
        ("blk.3.ffn_down_exps.weight", 3, "ffn_down_exps"),
        ("blk.3.ffn_down_shexp.weight", 3, "ffn_down_shexp"),
        ("blk.3.ssm_out.weight", 3, "ssm_out"),
        ("blk.39.attn_output.weight", 39, "attn_output"),
    ]


def test_new_architectures_are_wired():
    assert ARCH_SPECS["llama"]["wired"] is True
    assert ARCH_SPECS["muse-glimmer"]["wired"] is True
    assert ARCH_SPECS["qwen35moe"]["wired"] is True
    assert ARCH_SPECS["qwen4exp"]["wired"] is True
    assert "ffn_down_shexp" in ARCH_SPECS["qwen35moe"]["default_sites"]
    assert "ffn_down_exps" in ARCH_SPECS["qwen35moe"]["default_sites"]
    assert "ffn_down_shexp" in ARCH_SPECS["qwen35moe"]["default_sites"]
    assert "ffn_down_exps" in ARCH_SPECS["qwen4exp"]["default_sites"]
    assert "ple_value" in ARCH_SPECS["qwen4exp"]["default_sites"]
    assert ARCH_SPECS["qwen4exp"]["sites"]["ffn_down_exps"]["site"] == "combined_mlp_out"


def test_standard_dense_architectures_map_attention_and_mlp():
    tensor2d = SimpleNamespace(shape=(4, 8))
    for arch in ("llama", "muse-glimmer"):
        model: dict[str, Any] = {
            "arch": arch,
            "hidden": 4,
            "trunk_layers": 2,
            "tensors": {
                "blk.0.attn_output.weight": tensor2d,
                "blk.0.ffn_down.weight": tensor2d,
            },
        }
        assert available_sites(model) == [
            ("blk.0.attn_output.weight", 0, "attn_output"),
            ("blk.0.ffn_down.weight", 0, "ffn_down"),
        ]


def test_top_direction_recovers_rank_one_basis():
    u = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    u /= np.linalg.norm(u)
    v = np.array([1.0, -1.0, 0.5], dtype=np.float32)
    delta = np.outer(u, v)

    direction, sigma = top_direction(delta)

    assert np.isclose(abs(float(np.dot(direction, u))), 1.0)
    assert np.isclose(sigma, float(np.linalg.norm(u) * np.linalg.norm(v)))


def test_fused_top_direction_recovers_shared_expert_direction():
    u = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    u /= np.linalg.norm(u)
    vectors = [
        np.array([1.0, -1.0, 0.5], dtype=np.float32),
        np.array([0.25, 2.0, -0.75], dtype=np.float32),
    ]
    delta = np.stack([np.outer(u, v) for v in vectors])

    direction, sigma = top_direction_fused(delta)

    expected = np.sqrt(sum(float(np.linalg.norm(v)) ** 2 for v in vectors))
    assert np.isclose(abs(float(np.dot(direction, u))), 1.0)
    assert np.isclose(sigma, expected)
