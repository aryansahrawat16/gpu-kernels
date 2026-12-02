"""Scale + causal mask + softmax written in Triton, to compare against the CUDA kernel.

Same semantics as fused_softmax: softmax(x * scale) over the last dim, and with
causal=True column j of query row i is kept when j <= i (rows are (..., Sq, Sk)).

One program per row. The whole row fits in one block of BLOCK lanes, so it's read
once and written once, like the warp-per-row CUDA kernel. Masked columns are
never loaded (the load mask covers them).

Kept out of gpu_kernels/__init__.py so the CUDA side still works without Triton.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, y_ptr, cols, sq, scale, CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row.to(tl.int64) * cols
    if CAUSAL:
        keep = (offs < cols) & (offs <= row % sq)
    else:
        keep = offs < cols
    x = tl.load(x_ptr + base + offs, mask=keep, other=0.0)
    x = tl.where(keep, x * scale, float("-inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)  # exp(-inf) = 0 for the masked columns
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + base + offs, y, mask=offs < cols)


def triton_softmax(x: torch.Tensor, scale: float = 1.0, causal: bool = False) -> torch.Tensor:
    assert x.is_cuda and x.dtype == torch.float32
    assert not causal or x.dim() >= 2, "causal softmax needs (..., Sq, Sk)"
    x = x.contiguous()
    y = torch.empty_like(x)
    if x.numel() == 0:
        return y
    cols = x.shape[-1]
    rows = x.numel() // cols
    sq = x.shape[-2] if causal else 1
    block = max(triton.next_power_of_2(cols), 32)
    # about 8 values per thread; 512 columns -> 2 warps, 4096 -> 16
    num_warps = min(max(block // 256, 1), 16)
    _softmax_kernel[(rows,)](x, y, cols, sq, float(scale), CAUSAL=causal, BLOCK=block, num_warps=num_warps)
    return y
