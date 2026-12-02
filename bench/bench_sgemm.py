"""SGEMM: our four kernels vs cuBLAS (torch.matmul). Writes results/sgemm.json.

    python -m bench.bench_sgemm
"""

import torch

from gpu_kernels import SGEMM_KERNELS, sgemm

from .common import env_info, save_json, time_ms

SIZES = [512, 1024, 2048, 4096]


def main():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False  # T4 has no TF32 anyway, keep it honest elsewhere
    rows = []
    for n in SIZES:
        a = torch.randn(n, n, device="cuda")
        b = torch.randn(n, n, device="cuda")
        flops = 2 * n**3
        ref = torch.matmul(a, b)
        cublas_ms = time_ms(lambda: torch.matmul(a, b))
        rows.append({"kernel": "cublas", "n": n, "ms": cublas_ms,
                     "gflops": flops / cublas_ms / 1e6, "pct_cublas": 100.0})
        print(f"n={n:5d} cublas     {cublas_ms:9.3f} ms {flops / cublas_ms / 1e6:8.0f} GFLOP/s")
        for name in SGEMM_KERNELS:
            out = sgemm(a, b, name)
            torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
            ms = time_ms(lambda: sgemm(a, b, name))
            row = {"kernel": name, "n": n, "ms": ms, "gflops": flops / ms / 1e6,
                   "pct_cublas": 100 * cublas_ms / ms}
            rows.append(row)
            print(f"n={n:5d} {name:10s} {ms:9.3f} ms {row['gflops']:8.0f} GFLOP/s {row['pct_cublas']:6.1f}% of cuBLAS")
    save_json("sgemm.json", {"env": env_info(), "timing": "CUDA events, 10 warmup, median of 50",
                             "results": rows})


if __name__ == "__main__":
    main()
