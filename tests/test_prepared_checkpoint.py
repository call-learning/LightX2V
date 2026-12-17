import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from lightx2v.common.offload.prepared_checkpoint import (
    PreparedCheckpoint,
    source_identity,
    validate_manifest,
    write_manifest,
)


def _prepared(tmp_path):
    source = tmp_path / "source.pth"
    source.write_bytes(b"source")
    destination = tmp_path / "prepared"
    destination.mkdir()
    save_file({"blocks.0.weight": torch.ones(2)}, destination / "block_0.safetensors")
    save_file({"shared.weight": torch.zeros(2)}, destination / "startup.safetensors")
    write_manifest(
        destination,
        {
            "model": "test",
            "source": source_identity(source),
            "tensors": {
                "blocks.0.weight": {"file": "block_0.safetensors", "shape": [2], "dtype": "float32"},
                "shared.weight": {"file": "startup.safetensors", "shape": [2], "dtype": "float32"},
            },
            "block_files": {"0": "block_0.safetensors"},
        },
    )
    return source, destination


def test_prepared_checkpoint_validates_and_exposes_blocks(tmp_path):
    source, destination = _prepared(tmp_path)

    checkpoint = PreparedCheckpoint(destination, source)

    assert checkpoint.block_indices == (0,)
    assert checkpoint.tensor_file("shared.weight").name == "startup.safetensors"
    assert checkpoint.block_file(0).name == "block_0.safetensors"


def test_prepared_checkpoint_rejects_stale_source(tmp_path):
    source, destination = _prepared(tmp_path)
    source.write_bytes(b"changed")

    with pytest.raises(ValueError, match="source identity"):
        validate_manifest(destination, source)


def test_prepared_checkpoint_rejects_missing_artifact(tmp_path):
    source, destination = _prepared(tmp_path)
    (destination / "block_0.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match="artifacts"):
        validate_manifest(destination, source)


def test_prepared_checkpoint_rejects_tampered_manifest(tmp_path):
    source, destination = _prepared(tmp_path)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"] = "other"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="digest"):
        validate_manifest(destination, source)
