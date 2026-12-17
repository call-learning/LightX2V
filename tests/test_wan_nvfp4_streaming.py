import pytest


torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from lightx2v.common.offload.safetensors_checkpoint import SafetensorsCheckpoint


def test_wan_nvfp4_shards_group_weight_scale_and_bias(tmp_path):
    shard = tmp_path / "block_0.safetensors"
    save_file(
        {
            "blocks.0.ffn.0.weight": torch.zeros(8, 4, dtype=torch.uint8),
            "blocks.0.ffn.0.weight_scale": torch.ones(8, 1, dtype=torch.float32),
            "blocks.0.ffn.0.bias": torch.zeros(8, dtype=torch.bfloat16),
        },
        shard,
    )

    checkpoint = SafetensorsCheckpoint(tmp_path)
    names = [
        "blocks.0.ffn.0.weight",
        "blocks.0.ffn.0.weight_scale",
        "blocks.0.ffn.0.bias",
    ]
    grouped = checkpoint.shard_names_for(names)
    loaded = checkpoint.load_shard_tensors("block_0.safetensors", grouped["block_0.safetensors"])

    assert checkpoint.block_indices == (0,)
    assert set(loaded) == set(names)
    assert loaded["blocks.0.ffn.0.weight"].dtype == torch.uint8
    assert loaded["blocks.0.ffn.0.weight_scale"].dtype == torch.float32
    assert loaded["blocks.0.ffn.0.bias"].dtype == torch.bfloat16
