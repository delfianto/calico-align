import hashlib
import json
import struct

from calico_align.llamacpp.profile_gguf import read_profile


def _write_profile(path, *, hidden=4):
    path.mkdir()
    manifest = {
        "name": "synthetic-test-profile",
        "model": {"id": "example/model", "revision": "deadbeef"},
        "hidden_size": hidden,
        "sites": [
            {
                "layer": 0,
                "site": "embedding_out",
                "tensor": "model.language_model.embed_tokens.weight",
                "rank": 1,
                "scale": 0.5,
            }
        ],
    }
    raw_manifest = json.dumps(manifest).encode()
    (path / "profile.json").write_bytes(raw_manifest)

    q = [1.0, *([0.0] * (hidden - 1))]
    header = json.dumps(
        {
            "L0.embedding_out.Q": {
                "dtype": "F32",
                "shape": [1, hidden],
                "data_offsets": [0, hidden * 4],
            }
        }
    ).encode()
    data = struct.pack("<Q", len(header)) + header + struct.pack(f"<{hidden}f", *q)
    (path / "profile.safetensors").write_bytes(data)

    (path / "sha256.json").write_text(
        json.dumps(
            {
                "profile.json": hashlib.sha256(raw_manifest).hexdigest(),
                "profile.safetensors": hashlib.sha256(data).hexdigest(),
            }
        )
    )


def test_read_profile_accepts_valid_synthetic_profile(tmp_path):
    profile = tmp_path / "profile"
    _write_profile(profile)

    meta, items, digest = read_profile(profile)

    assert meta["name"] == "synthetic-test-profile"
    assert len(items) == 1
    target, q, scale = items[0]
    assert target == "token_embd.weight"
    assert q.shape == (1, 4)
    assert scale == 0.5
    assert len(digest) == 64
