"""Tiny workload for Nsight Compute: each SGEMM kernel once, plus cuBLAS once."""

import torch

from gpu_kernels import SGEMM_KERNELS, ext, sgemm

N = 2048

if __name__ == "__main__":
    ext()
    a = torch.randn(N, N, device="cuda")
    b = torch.randn(N, N, device="cuda")
    for name in SGEMM_KERNELS:
        sgemm(a, b, name)
    torch.matmul(a, b)
    torch.cuda.synchronize()
