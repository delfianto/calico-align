import hashlib
import json
import struct

from calico_align.llamacpp.profile_gguf import (
    SUPPORTED_ARCHITECTURES,
    effective_tensor_shape,
    read_profile,
    validate_architecture_sites,
)


def _write_profile(path, *, hidden=4, sites=None):
    sites = sites or [
        {
            "layer": 0,
            "site": "embedding_out",
            "tensor": "model.language_model.embed_tokens.weight",
            "rank": 1,
            "scale": 0.5,
        }
    ]
    path.mkdir()
    manifest = {
        "name": "test-profile",
        "model": {"id": "example/model", "revision": "deadbeef"},
        "hidden_size": hidden,
        "sites": sites,
    }
    raw_manifest = json.dumps(manifest).encode()
    (path / "profile.json").write_bytes(raw_manifest)

    header = {}
    payload = b""
    for site in sites:
        key = f"L{site['layer']}.{site['site']}.Q"
        q = [1.0, *([0.0] * (hidden - 1))]
        start = len(payload)
        chunk = struct.pack(f"<{hidden}f", *q)
        payload += chunk
        header[key] = {
            "dtype": "F32",
            "shape": [1, hidden],
            "data_offsets": [start, start + len(chunk)],
        }
    raw_header = json.dumps(header).encode()
    data = struct.pack("<Q", len(raw_header)) + raw_header + payload
    (path / "profile.safetensors").write_bytes(data)

    (path / "sha256.json").write_text(
        json.dumps(
            {
                "profile.json": hashlib.sha256(raw_manifest).hexdigest(),
                "profile.safetensors": hashlib.sha256(data).hexdigest(),
            }
        )
    )


def test_effective_tensor_shape_trims_gguf_padding():
    assert effective_tensor_shape([4096, 2688, 1, 1]) == [4096, 2688]
    assert effective_tensor_shape([1856, 2688, 128, 1]) == [1856, 2688, 128]
    assert effective_tensor_shape([4, 1]) == [4]


def test_read_profile_accepts_valid_test_profile(tmp_path):
    profile = tmp_path / "profile"
    _write_profile(profile)

    meta, items, digest = read_profile(profile)

    assert meta["name"] == "test-profile"
    assert len(items) == 1
    target, q, scale = items[0]
    assert target == "token_embd.weight"
    assert q.shape == (1, 4)
    assert scale == 0.5
    assert len(digest) == 64


def test_read_profile_maps_moe_and_ple_sites(tmp_path):
    profile = tmp_path / "profile"
    _write_profile(
        profile,
        sites=[
            {
                "layer": 3,
                "site": "mlp_out",
                "tensor": "model.language_model.layers.3.mlp.shared_expert.down_proj.weight",
                "rank": 1,
                "scale": 0.5,
            },
            {
                "layer": 1,
                "site": "ple_value_out",
                "tensor": "model.language_model.layers.1.ple.value_proj.weight",
                "rank": 1,
                "scale": 0.5,
            },
            {
                "layer": 3,
                "site": "combined_mlp_out",
                "tensor": "model.language_model.layers.3.mlp.experts.down_proj",
                "rank": 1,
                "scale": 0.5,
            },
        ],
    )

    _meta, items, _digest = read_profile(profile)

    assert [target for target, _q, _scale in items] == [
        "blk.3.ffn_down_shexp.weight",
        "blk.1.ple_value.weight",
        "blk.3.ffn_down_exps.weight",
    ]


def test_supported_architectures_are_selected_and_validated():
    assert set(SUPPORTED_ARCHITECTURES) == {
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
    }
    import numpy as np

    q = np.zeros((1, 4), dtype=np.float32)
    validate_architecture_sites("dory2", [("blk.0.attn_output.weight", q, 0.5)])
    validate_architecture_sites("dory2", [("blk.0.ssm_out.weight", q, 0.5)])
    validate_architecture_sites("sensenova_loop", [("blk.0.ssm_out.weight", q, 0.5)])
    validate_architecture_sites("sensenova_loop", [("blk.0.ffn_down.weight", q, 0.5)])
    validate_architecture_sites("raon1nano", [("blk.0.ffn_down.weight", q, 0.5)])
    validate_architecture_sites("llama", [("blk.0.attn_output.weight", q, 0.5)])
    validate_architecture_sites("qwen4exp", [("blk.1.ple_value.weight", q, 0.5)])
    validate_architecture_sites("qwen4exp", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("qwen35moe", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("gemma4", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("minicpm5_moe", [("blk.1.ffn_down_shexp.weight", q, 0.5)])
    validate_architecture_sites("minicpm5_moe", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("gpt-oss", [("blk.1.attn_output.weight", q, 0.5)])
    validate_architecture_sites("gpt-oss", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("lfm3", [("blk.1.attn_output.weight", q, 0.5)])
    validate_architecture_sites("lfm3", [("blk.1.shortconv.out_proj.weight", q, 0.5)])
    validate_architecture_sites("nanbeige", [("blk.1.ffn_down.weight", q, 0.5)])
    validate_architecture_sites("deepseek2", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("lfm2moe", [("blk.1.shortconv.out_proj.weight", q, 0.5)])
    validate_architecture_sites("nemotron_h_moe", [("blk.1.ffn_down_exps.weight", q, 0.5)])
    validate_architecture_sites("nemotron_h_moe", [("blk.1.ssm_out.weight", q, 0.5)])
    try:
        validate_architecture_sites("llama", [("blk.0.ssm_out.weight", q, 0.5)])
    except ValueError as exc:
        assert "llama profiles support" in str(exc)
    else:
        raise AssertionError("expected llama ssm_out to be rejected")
