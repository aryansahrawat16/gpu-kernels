import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
pytest.importorskip("triton")

from gpu_kernels.triton_softmax import triton_softmax  # noqa: E402
from test_softmax import SHAPES, reference  # noqa: E402  same shapes and reference as the CUDA kernel


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_torch(shape, causal):
    torch.manual_seed(sum(shape))
    x = torch.randn(*shape, device="cuda") * 3
    scale = 1 / math.sqrt(64)
    torch.testing.assert_close(triton_softmax(x, scale, causal), reference(x, scale, causal), rtol=1e-4, atol=1e-5)


def test_block_shape_matches_cuda_kernel():
    from gpu_kernels import fused_softmax

    x = torch.randn(2, 8, 512, 512, device="cuda")
    torch.testing.assert_close(triton_softmax(x, 0.125, True), fused_softmax(x, 0.125, True), rtol=1e-4, atol=1e-5)


def test_large_values_stay_finite():
    x = torch.randn(4, 300, device="cuda") * 1e4
    y = triton_softmax(x)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.sum(-1), torch.ones(4, device="cuda"))
