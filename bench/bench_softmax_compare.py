"""Fused causal softmax vs torch.compile vs a hand written Triton kernel, at the block's shape.

All four run the same thing, softmax(scores * scale) with the causal mask, on a
(batch * heads, seq, seq) = (64, 512, 512) score tensor:

  eager      x.mul(scale).masked_fill(future, -inf).softmax(-1), three kernels
  compile    torch.compile of that same function (Inductor writes a Triton kernel)
  triton     gpu_kernels/triton_softmax.py
  cuda       our fused CUDA kernel

Also records which GPU kernels each version launches, from torch.profiler.
Writes results/softmax_compare.json.

    python -m bench.bench_softmax_compare
"""

import math

import torch
from torch.profiler import ProfilerActivity, profile

from gpu_kernels import fused_softmax
from gpu_kernels.triton_softmax import triton_softmax

from .common import env_info, save_json, time_ms
from .profile_block import CFG


def eager_causal_softmax(x, future, scale):
    return torch.softmax(x.mul(scale).masked_fill(future, float("-inf")), dim=-1)


def kernels_launched(fn):
    """Names of the GPU kernels one call of fn launches."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = []
    for e in prof.events():
        if "CUDA" in str(e.device_type) and e.name not in names:
            names.append(e.name)
    return names


def main():
    torch.manual_seed(0)
    bh, s = CFG["batch"] * CFG["n_heads"], CFG["seq"]
    scale = 1 / math.sqrt(CFG["d_model"] // CFG["n_heads"])
    x = torch.randn(bh, s, s, device="cuda")
    future = torch.ones(s, s, dtype=torch.bool, device="cuda").triu(1)
    gbytes = 2 * x.numel() * 4 / 1e9

    compiled = torch.compile(eager_causal_softmax)
    versions = {
        "eager": lambda: eager_causal_softmax(x, future, scale),
        "compile": lambda: compiled(x, future, scale),
        "triton": lambda: triton_softmax(x, scale, causal=True),
        "cuda": lambda: fused_softmax(x, scale, causal=True),
    }

    ref = versions["eager"]()
    results = {}
    for name, fn in versions.items():
        out = fn()  # first call compiles for torch.compile / Triton
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        ms = time_ms(fn)
        results[name] = {"ms": ms, "gbs": gbytes / ms * 1e3, "max_abs_err": (out - ref).abs().max().item(),
                         "kernels": kernels_launched(fn)}
    for name, r in results.items():
        r["speedup_vs_eager"] = results["eager"]["ms"] / r["ms"]
        print(f"{name:8s} {r['ms']:.3f} ms  {r['gbs']:5.0f} GB/s  {r['speedup_vs_eager']:.2f}x vs eager  "
              f"kernels: {', '.join(k[:60] for k in r['kernels'])}")

    save_json("softmax_compare.json", {
        "env": env_info(), "timing": "CUDA events, 10 warmup, median of 50",
        "shape": [bh, s, s], "scale": scale, "results": results,
    })


if __name__ == "__main__":
    main()
