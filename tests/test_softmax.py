import math

import pytest
import torch

from gpu_kernels import fused_softmax

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# (batch, Sq, Sk). Rows <= 1024 use the warp kernel, longer rows the block kernel.
# Odd sizes leave a partial last chunk per lane / per thread.
SHAPES = [
    (1, 1, 1),
    (2, 3, 7),
    (4, 33, 33),
    (2, 7, 13),       # Sq != Sk
    (8, 100, 100),
    (3, 257, 257),
    (2, 512, 512),
    (1, 1000, 1000),
    (1, 1024, 1024),
    (2, 64, 1025),    # first size on the block kernel
    (1, 300, 3000),
    (1, 5, 4097),
]


def reference(x, scale, causal):
    x = x * scale
    if causal:
        sq, sk = x.shape[-2:]
        future = torch.ones(sq, sk, dtype=torch.bool, device=x.device).triu(1)
        x = x.masked_fill(future, float("-inf"))
    return torch.softmax(x, dim=-1)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_torch(shape, causal):
    torch.manual_seed(sum(shape))
    x = torch.randn(*shape, device="cuda") * 3
    scale = 1 / math.sqrt(64)
    torch.testing.assert_close(fused_softmax(x, scale, causal), reference(x, scale, causal), rtol=1e-4, atol=1e-5)


def test_4d_attention_scores():
    x = torch.randn(2, 4, 50, 50, device="cuda")
    torch.testing.assert_close(fused_softmax(x, 0.125, True), reference(x, 0.125, True), rtol=1e-4, atol=1e-5)


def test_large_values_stay_finite():
    x = torch.randn(4, 300, device="cuda") * 1e4
    y = fused_softmax(x)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.sum(-1), torch.ones(4, device="cuda"))
