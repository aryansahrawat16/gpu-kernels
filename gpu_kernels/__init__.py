"""Custom CUDA kernels, JIT compiled with torch.utils.cpp_extension on first use."""

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
_ext = None

SGEMM_KERNELS = {"naive": 0, "coalesced": 1, "smem": 2, "regtile": 3, "warptile": 4}


def ext():
    """Build (or load the cached build of) the extension."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        build_dir = ROOT / ".build"
        build_dir.mkdir(exist_ok=True)
        csrc = ROOT / "csrc"
        _ext = load(
            name="gpu_kernels_ext",
            sources=[str(csrc / f) for f in ("bindings.cpp", "sgemm.cu", "softmax.cu")],
            extra_cflags=["-O3"],
            # -lineinfo so Nsight Compute can map metrics back to source lines
            extra_cuda_cflags=["-O3", "-lineinfo"],
            build_directory=str(build_dir),
            verbose=os.environ.get("GPU_KERNELS_VERBOSE") == "1",
        )
    return _ext


def sgemm(a: torch.Tensor, b: torch.Tensor, kernel: str = "regtile") -> torch.Tensor:
    return ext().sgemm(a, b, SGEMM_KERNELS[kernel])


def fused_softmax(x: torch.Tensor, scale: float = 1.0, causal: bool = False) -> torch.Tensor:
    """softmax(x * scale, dim=-1). With causal=True, x is (..., Sq, Sk) and j > i is masked."""
    return ext().fused_softmax(x.contiguous(), float(scale), bool(causal))
