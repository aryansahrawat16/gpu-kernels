import pytest
import torch

from gpu_kernels import SGEMM_KERNELS, sgemm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# (M, K, N). Tiles are 32 (smem) and 128x128x8 (regtile), so most of these
# deliberately leave partial tiles on every edge.
SHAPES = [
    (1, 1, 1),
    (7, 3, 5),
    (32, 32, 32),
    (33, 17, 65),
    (64, 128, 256),
    (127, 129, 131),
    (128, 8, 128),
    (200, 300, 100),
    (1, 1024, 1),
    (513, 257, 1000),
    (1024, 1024, 1024),
]


@pytest.mark.parametrize("kernel", list(SGEMM_KERNELS))
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_matches_torch(kernel, m, k, n):
    torch.manual_seed(m * 7 + k * 3 + n)
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    torch.testing.assert_close(sgemm(a, b, kernel), a @ b, rtol=1e-3, atol=1e-3)


def test_rejects_bad_input():
    a = torch.randn(4, 4, device="cuda")
    with pytest.raises(RuntimeError):
        sgemm(a, torch.randn(5, 4, device="cuda"))  # shape mismatch
    with pytest.raises(RuntimeError):
        sgemm(a.double(), a.double())  # wrong dtype
    with pytest.raises(RuntimeError):
        sgemm(a.t(), a)  # not contiguous
