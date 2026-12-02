"""Fused scale + causal mask + softmax vs PyTorch. Writes results/softmax.json.

Two comparisons:
  causal:     fused kernel vs eager `x * scale -> masked_fill -> softmax` (what the block does)
  non-causal: fused kernel (scale=1) vs a single torch.softmax call (same work, no fusion win)

GB/s counts one read and one write of the full tensor. In causal mode the kernel
skips reading masked scores, so its GB/s there is an "effective" number.

    python -m bench.bench_softmax
"""

import math

import torch

from gpu_kernels import fused_softmax

from .common import env_info, save_json, time_ms

# (batch * heads, seq, seq): attention score tensors
SHAPES = [(64, 128, 128), (64, 256, 256), (64, 512, 512), (64, 1024, 1024), (16, 2048, 2048), (4, 4096, 4096)]


def main():
    torch.manual_seed(0)
    rows = []
    for bh, sq, sk in SHAPES:
        x = torch.randn(bh, sq, sk, device="cuda")
        future = torch.ones(sq, sk, dtype=torch.bool, device="cuda").triu(1)
        scale = 1 / math.sqrt(64)
        gbytes = 2 * x.numel() * 4 / 1e9

        def eager():
            return torch.softmax(x.mul(scale).masked_fill(future, float("-inf")), dim=-1)

        torch.testing.assert_close(fused_softmax(x, scale, causal=True), eager(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(fused_softmax(x), torch.softmax(x, -1), rtol=1e-4, atol=1e-5)

        eager_ms = time_ms(eager)
        fused_causal_ms = time_ms(lambda: fused_softmax(x, scale, causal=True))
        torch_ms = time_ms(lambda: torch.softmax(x, -1))
        fused_ms = time_ms(lambda: fused_softmax(x))

        row = {
            "shape": [bh, sq, sk],
            "causal": {"eager_ms": eager_ms, "fused_ms": fused_causal_ms,
                       "eager_gbs": gbytes / eager_ms * 1e3, "fused_gbs": gbytes / fused_causal_ms * 1e3,
                       "speedup": eager_ms / fused_causal_ms},
            "plain": {"torch_ms": torch_ms, "fused_ms": fused_ms,
                      "torch_gbs": gbytes / torch_ms * 1e3, "fused_gbs": gbytes / fused_ms * 1e3,
                      "speedup": torch_ms / fused_ms},
        }
        rows.append(row)
        print(f"{bh}x{sq}x{sk}: causal {eager_ms:.3f} -> {fused_causal_ms:.3f} ms ({row['causal']['speedup']:.2f}x), "
              f"plain {torch_ms:.3f} -> {fused_ms:.3f} ms ({row['plain']['speedup']:.2f}x, "
              f"{row['plain']['fused_gbs']:.0f} GB/s)")
        del x, future
        torch.cuda.empty_cache()
    save_json("softmax.json", {"env": env_info(), "timing": "CUDA events, 10 warmup, median of 50",
                               "results": rows})


if __name__ == "__main__":
    main()
