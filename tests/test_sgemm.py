import pytest
import torch

from gpu_kernels import SGEMM_KERNELS, sgemm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# (M, K, N). Tiles are 32 (smem) and 128x128x8 (regtile, warptile), so most of
# these deliberately leave partial tiles on every edge.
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


# warptile picks float4 or scalar loads per matrix: A needs K % 4 == 0, B and C need
# N % 4 == 0. These hit every mix of the two, plus K that isn't a multiple of BK = 8.
VEC_SHAPES = [
    (130, 12, 132),   # A and B vectorized, K not a multiple of 8
    (129, 20, 257),   # A vectorized, B scalar
    (256, 9, 260),    # A scalar, B vectorized
    (100, 4, 3),      # one k tile, N smaller than a float4
    (257, 64, 384),
    (300, 1028, 516),
]


@pytest.mark.parametrize("m,k,n", VEC_SHAPES)
def test_warptile_vector_edges(m, k, n):
    torch.manual_seed(m + k + n)
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    torch.testing.assert_close(sgemm(a, b, "warptile"), a @ b, rtol=1e-3, atol=1e-3)


def test_warptile_misaligned_pointers():
    # contiguous views that start 4 bytes into a buffer, so float4 loads would be
    # misaligned. The kernel has to notice and fall back to scalar loads.
    m, k, n = 192, 64, 256
    a = torch.randn(m * k + 1, device="cuda")[1:].view(m, k)
    b = torch.randn(k * n + 1, device="cuda")[1:].view(k, n)
    assert a.data_ptr() % 16 and b.data_ptr() % 16
    torch.testing.assert_close(sgemm(a, b, "warptile"), a @ b, rtol=1e-3, atol=1e-3)


def test_rejects_bad_input():
    a = torch.randn(4, 4, device="cuda")
    with pytest.raises(RuntimeError):
        sgemm(a, torch.randn(5, 4, device="cuda"))  # shape mismatch
    with pytest.raises(RuntimeError):
        sgemm(a.double(), a.double())  # wrong dtype
    with pytest.raises(RuntimeError):
        sgemm(a.t(), a)  # not contiguous
