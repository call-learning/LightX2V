import pytest


torch = pytest.importorskip("torch")

from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer


class _Projection:
    def __init__(self, module):
        self.module = module

    def apply(self, value):
        return self.module(value)


def _infer(chunk_size):
    infer = object.__new__(WanTransformerInfer)
    infer.ffn_chunk_size = chunk_size
    infer.clean_cuda_cache = False
    return infer


def _phase(input_size=7, hidden_size=11, *, fused=False):
    ffn_0 = torch.nn.Linear(input_size, hidden_size)
    ffn_2 = torch.nn.Linear(hidden_size, input_size)
    phase = type("Phase", (), {})()
    phase.ffn_0 = _Projection(ffn_0)
    if fused:
        phase.ffn_gelu = _Projection(
            torch.nn.Sequential(torch.nn.GELU(approximate="tanh"), ffn_2)
        )
    else:
        phase.ffn_2 = _Projection(ffn_2)
    return phase


@pytest.mark.parametrize("shape", [(23, 7), (2, 23, 7)])
@pytest.mark.parametrize("chunk_size", [0, 8, 64])
def test_ffn_chunking_matches_full_path(shape, chunk_size):
    torch.manual_seed(0)
    phase = _phase()
    value = torch.randn(*shape)
    expected = phase.ffn_2.apply(
        torch.nn.functional.gelu(phase.ffn_0.apply(value), approximate="tanh")
    )

    actual = _infer(chunk_size)._apply_ffn(phase, value)

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_ffn_chunking_covers_fused_gelu_path():
    torch.manual_seed(0)
    phase = _phase(fused=True)
    value = torch.randn(2, 23, 7)
    reference_phase = _phase()
    reference_phase.ffn_0.module.weight.data.copy_(phase.ffn_0.module.weight)
    reference_phase.ffn_0.module.bias.data.copy_(phase.ffn_0.module.bias)
    reference_phase.ffn_2.module.weight.data.copy_(phase.ffn_gelu.module[1].weight)
    reference_phase.ffn_2.module.bias.data.copy_(phase.ffn_gelu.module[1].bias)
    expected = reference_phase.ffn_2.apply(
        torch.nn.functional.gelu(
            reference_phase.ffn_0.apply(value), approximate="tanh"
        )
    )

    actual = _infer(8)._apply_ffn(phase, value)

    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
