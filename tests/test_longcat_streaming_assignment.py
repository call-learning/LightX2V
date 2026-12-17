import pytest


torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from lightx2v.common.offload.safetensors_checkpoint import SafetensorsCheckpoint
from lightx2v.models.networks.longcat_video_avatar.weights import assign_streaming_leaves


class _Leaf:
    def __init__(self, names):
        self.base_attrs = [(name, name, False) for name in names]
        self.loaded = None

    def load(self, values):
        self.loaded = values


def test_longcat_assigns_complete_leaves_one_shard_at_a_time(tmp_path):
    save_file(
        {"blocks.0.weight": torch.ones(2), "blocks.0.bias": torch.zeros(2)},
        tmp_path / "shard_a.safetensors",
    )
    save_file({"blocks.1.weight": torch.full((2,), 2)}, tmp_path / "shard_b.safetensors")
    reader = SafetensorsCheckpoint(tmp_path)
    first = _Leaf(["blocks.0.weight", "blocks.0.bias"])
    second = _Leaf(["blocks.1.weight"])

    assigned = assign_streaming_leaves(reader, [("first", first), ("second", second)], "cpu", lambda _: None)

    assert assigned == 2
    assert torch.equal(first.loaded["blocks.0.weight"], torch.ones(2))
    assert torch.equal(second.loaded["blocks.1.weight"], torch.full((2,), 2))
