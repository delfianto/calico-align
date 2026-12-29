from types import SimpleNamespace
from typing import Any

import numpy as np

from calico_align.llamacpp.fit_profile import (
    ARCH_SPECS,
    available_sites,
    projection_scale,
    projection_scale_matrix,
    tensor_dimensions,
    tensor_layer_and_kind,
    top_direction,
    top_direction_fused,
    top_directions,
)


def test_tensor_layer_and_kind_maps_block_and_embedding_names():
    assert tensor_layer_and_kind("blk.3.attn_output.weight") == (3, "attn_output")
    assert tensor_layer_and_kind("blk.3.ffn_down_shexp.weight") == (3, "ffn_down_shexp")
    assert tensor_layer_and_kind("blk.3.shortconv.out_proj.weight") == (3, "shortconv_out")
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


def test_tensor_dimensions_trim_gguf_trailing_singletons():
    assert tensor_dimensions((4, 8, 1, 1)) == 2
    assert tensor_dimensions((4, 8, 2, 1)) == 3
    assert tensor_dimensions((4, 8)) == 2
    assert tensor_dimensions((1,)) == 1


def test_available_sites_accepts_four_dimension_gguf_shapes():
    padded2d = SimpleNamespace(shape=(4, 8, 1, 1))
    padded3d = SimpleNamespace(shape=(4, 8, 2, 1))
    model: dict[str, Any] = {
        "arch": "nemotron_h_moe",
        "hidden": 4,
        "trunk_layers": 4,
        "tensors": {
            "blk.0.ssm_out.weight": padded2d,
            "blk.1.ffn_down_exps.weight": padded3d,
            "blk.1.ffn_down_shexp.weight": padded2d,
        },
    }
    assert available_sites(model) == [
        ("blk.0.ssm_out.weight", 0, "ssm_out"),
        ("blk.1.ffn_down_exps.weight", 1, "ffn_down_exps"),
        ("blk.1.ffn_down_shexp.weight", 1, "ffn_down_shexp"),
    ]


def test_new_architectures_are_wired():
    assert ARCH_SPECS["dory2"]["wired"] is True
    assert ARCH_SPECS["dory2"]["default_sites"] == ("attn_output", "ffn_down", "ssm_out")
    assert ARCH_SPECS["sensenova_loop"]["wired"] is True
    assert "ssm_out" in ARCH_SPECS["sensenova_loop"]["default_sites"]
    assert ARCH_SPECS["raon1nano"]["wired"] is True
    assert ARCH_SPECS["raon1nano"]["default_sites"] == ("attn_output", "ffn_down")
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
    assert ARCH_SPECS["minicpm5_moe"]["wired"] is True
    assert "ffn_down_shexp" in ARCH_SPECS["minicpm5_moe"]["default_sites"]
    assert ARCH_SPECS["minicpm5_moe"]["sites"]["ffn_down_exps"]["site"] == "combined_mlp_out"
    assert ARCH_SPECS["gpt-oss"]["wired"] is True
    assert ARCH_SPECS["gpt-oss"]["sites"]["ffn_down_exps"]["site"] == "combined_mlp_out"
    assert ARCH_SPECS["lfm3"]["wired"] is True
    assert "shortconv_out" in ARCH_SPECS["lfm3"]["default_sites"]
    assert ARCH_SPECS["nanbeige"]["wired"] is True
    assert ARCH_SPECS["deepseek2"]["wired"] is True
    assert ARCH_SPECS["lfm2moe"]["wired"] is True
    assert ARCH_SPECS["nemotron_h_moe"]["wired"] is True
    assert "ssm_out" in ARCH_SPECS["nemotron_h_moe"]["default_sites"]
    assert "ffn_down_exps" in ARCH_SPECS["gemma4"]["default_sites"]
    assert ARCH_SPECS["gemma4"]["sites"]["ffn_down_exps"]["site"] == "combined_mlp_out"


def test_gemma4_available_sites_include_routed_experts():
    tensor2d = SimpleNamespace(shape=(4, 8))
    tensor3d = SimpleNamespace(shape=(4, 8, 2))
    model: dict[str, Any] = {
        "arch": "gemma4",
        "hidden": 4,
        "trunk_layers": 30,
        "tensors": {
            "blk.0.attn_output.weight": tensor2d,
            "blk.0.ffn_down.weight": tensor2d,
            "blk.0.ffn_down_exps.weight": tensor3d,
            "blk.0.ffn_gate_inp.weight": tensor2d,
        },
    }

    assert available_sites(model) == [
        ("blk.0.attn_output.weight", 0, "attn_output"),
        ("blk.0.ffn_down.weight", 0, "ffn_down"),
        ("blk.0.ffn_down_exps.weight", 0, "ffn_down_exps"),
    ]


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


def test_projection_scale_modes_on_rank_one_and_noisy_delta():
    rng = np.random.default_rng(7)
    weight = rng.standard_normal((8, 5)).astype(np.float32)
    direction = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    alpha = 2.5
    pure_delta = alpha * np.outer(direction, weight.T @ direction)
    for mode in ("ls", "sigma", "frob"):
        scale = projection_scale(
            weight,
            pure_delta,
            direction,
            float(np.linalg.norm(pure_delta.T @ direction)),
            mode=mode,
        )
        assert np.isclose(scale, alpha, rtol=1e-5)

    noise = rng.standard_normal(weight.shape).astype(np.float32)
    noise -= np.outer(direction, noise.T @ direction)
    delta = pure_delta + 0.1 * noise
    ls_scale = projection_scale(
        weight, delta, direction, float(np.linalg.norm(delta.T @ direction)), mode="ls"
    )
    frob_scale = projection_scale(
        weight, delta, direction, float(np.linalg.norm(delta.T @ direction)), mode="frob"
    )
    assert abs(ls_scale - alpha) < 0.02
    assert frob_scale > ls_scale


def test_projection_scale_fused_recovers_shared_direction():
    rng = np.random.default_rng(11)
    weights = rng.standard_normal((2, 8, 5)).astype(np.float32)
    direction = np.zeros(8, dtype=np.float32)
    direction[0] = 1.0
    alpha = 1.75
    delta = np.stack([alpha * np.outer(direction, weights[e].T @ direction) for e in range(2)])
    sigma = float(np.linalg.norm(np.einsum("eoi,o->ei", delta, direction)))
    scale = projection_scale(weights, delta, direction, sigma, mode="ls", fused=True)
    assert np.isclose(scale, alpha, rtol=1e-5)


def test_top_directions_recovers_rank_two_subspace():
    u1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    u2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([1.0, 2.0, -1.0], dtype=np.float32)
    v2 = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    delta = 3.0 * np.outer(u1, v1) + 2.0 * np.outer(u2, v2)

    q, sigma = top_directions(delta, rank=2)

    assert q.shape == (2, 4)
    assert np.allclose(q @ q.T, np.eye(2), atol=1e-5)
    expected = np.sqrt(9.0 * float(v1 @ v1) + 4.0 * float(v2 @ v2))
    assert np.isclose(sigma, expected, rtol=1e-4)
    projector = q.T @ q
    assert np.isclose(
        float(np.trace(q @ delta @ delta.T @ q.T)),
        9.0 * float(v1 @ v1) + 4.0 * float(v2 @ v2),
        rtol=1e-4,
    )
    assert np.allclose(projector @ u1, u1, atol=1e-5)
    assert np.allclose(projector @ u2, u2, atol=1e-5)


def test_projection_scale_matrix_rank_two():
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((5, 4)).astype(np.float32)
    q = np.zeros((2, 5), dtype=np.float32)
    q[0, 0] = q[1, 1] = 1.0
    alpha = 1.75
    projected = q.T @ (q @ weight)
    delta = alpha * projected
    scale = projection_scale_matrix(weight, delta, q)
    assert np.isclose(scale, alpha, rtol=1e-5)
