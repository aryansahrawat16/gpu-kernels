import pytest
import torch

from gpu_kernels.model import Block

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.mark.parametrize("batch,seq", [(2, 100), (4, 512), (1, 1500)])
def test_fused_block_matches_eager(batch, seq):
    torch.manual_seed(0)
    model = Block(d_model=256, n_heads=4).cuda().eval()
    x = torch.randn(batch, seq, 256, device="cuda")
    with torch.no_grad():
        model.use_fused_softmax = False
        ref = model(x)
        model.use_fused_softmax = True
        out = model(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
