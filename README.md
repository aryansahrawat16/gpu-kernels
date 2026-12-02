# gpu-kernels

I profiled a small transformer block, found the ops that were wasting GPU time, and wrote CUDA kernels to fix them.

I don't have an NVIDIA GPU, so all of this runs on a free Google Colab T4. One notebook clones the repo,
builds the kernels, runs the tests and benchmarks, profiles the block and zips up the results.

The pieces:

1. A pre-LN transformer block (causal attention, MLP, LayerNorm), written out op by op so every kernel shows
   up in `torch.profiler`. The top kernels by GPU time are in [results/profile_before.md](results/profile_before.md).
2. SGEMM in five steps (naive, coalesced, shared memory tiling, 2D register tiling, then float4 loads + warp
   tiling + double buffering), where each step fixes the main bottleneck of the one before it. All five are
   benchmarked against cuBLAS (`torch.matmul`).
3. A fused kernel chosen from the profile. In eager PyTorch the attention scores go through `* scale`,
   `masked_fill` and `softmax`, which is three full passes over a (B, H, S, S) tensor, while LayerNorm only
   touches (B, S, D). The profile put the softmax chain at 12% of GPU time and LayerNorm at 1.8%, so I fused
   the softmax chain into one kernel.
4. The fused kernel swapped back into the block and profiled again. The end to end speedup is in
   [results/profile_after.md](results/profile_after.md).
5. Nsight Compute on the SGEMM kernels. It worked on Colab, and the numbers are below.
6. The fused softmax compared against `torch.compile` of the same eager function (Inductor generates a Triton
   kernel for it) and against a Triton kernel I wrote, at the block's shape.

[NOTES.md](NOTES.md) explains why each version is faster than the one before.

## Results

<!-- RESULTS:START -->
All numbers from a **Tesla T4** on Google Colab, torch 2.14.1+cu130, CUDA 13.0, driver 580.82.07, 2026-12-02 17:03 UTC. Timing: CUDA events, 10 warmup runs, median of 50.
Rows in **bold** and the torch.compile / Triton table come from a second run on a **Tesla T4**, torch 2.14.1+cu130, CUDA 13.0, 2026-12-02 17:42 UTC (`results/run2/`, which also has a full re-run of everything else).

**Tests:** 118/118 passed (`pytest tests/` on the same GPU).

### SGEMM (fp32, square N x N)

GFLOP/s and % of cuBLAS at N = 4096:

| kernel | ms | GFLOP/s | % of cuBLAS |
|---|---:|---:|---:|
| 1. naive | 2222.76 | 62 | 1.5% |
| 2. coalesced | 253.31 | 543 | 13.0% |
| 3. shared mem tiling | 168.11 | 818 | 19.6% |
| 4. 2D register tiling | 50.79 | 2706 | 64.8% |
| **5. float4 + warp tiling + double buffering** | 36.30 | 3786 | 93.8% |
| cuBLAS (torch.matmul) | 32.89 | 4179 | 100.0% |

GFLOP/s at every size:

| kernel | N=512 | N=1024 | N=2048 | N=4096 |
|---|---:|---:|---:|---:|
| 1. naive | 56 (2%) | 61 (1%) | 61 (1%) | 62 (1%) |
| 2. coalesced | 790 (28%) | 638 (12%) | 584 (14%) | 543 (13%) |
| 3. shared mem tiling | 898 (32%) | 915 (17%) | 892 (22%) | 818 (20%) |
| 4. 2D register tiling | 1250 (44%) | 2931 (55%) | 3009 (73%) | 2706 (65%) |
| **5. float4 + warp tiling + double buffering** | 2092 (117%) | 4250 (73%) | 4070 (99%) | 3786 (94%) |
| cuBLAS (torch.matmul) | 2832 (100%) | 5296 (100%) | 4102 (100%) | 4179 (100%) |

Row 5 is from a second run (2026-12-02 17:42 UTC, `results/run2/`). Its % is against cuBLAS from that same run, which took 34.06 ms at N=4096 (first run: 32.89 ms). Kernel 4 got 63.7% of cuBLAS at N=4096 in that run vs 64.8% in the first, so the two runs are comparable. All of run 2's numbers are in `results/run2/sgemm.json`.

### Fused scale + causal mask + softmax

Causal: fused kernel vs eager `x * scale -> masked_fill -> softmax` (what the block runs).  
Plain: fused kernel vs one `torch.softmax` call, same work, so no fusion advantage.  
GB/s = one read + one write of the tensor / time (T4 peak is 320 GB/s).  
The win comes from fusion and skipping the masked half. On plain softmax the kernel only matches PyTorch up to 2048 columns and is slower on 4096-wide rows, where it falls back to the block-per-row path that reads each row twice.

| shape (BH, S, S) | eager causal ms | fused causal ms | speedup | torch.softmax ms | fused plain ms | fused plain GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64x128x128 | 0.172 | 0.040 | **4.28x** | 0.047 | 0.046 | 181 | 1.03x |
| 64x256x256 | 0.598 | 0.131 | **4.58x** | 0.155 | 0.153 | 219 | 1.01x |
| 64x512x512 | 2.300 | 0.500 | **4.60x** | 0.600 | 0.598 | 224 | 1.00x |
| 64x1024x1024 | 9.582 | 2.009 | **4.77x** | 2.472 | 2.420 | 222 | 1.02x |
| 16x2048x2048 | 9.597 | 1.826 | **5.25x** | 2.486 | 2.556 | 210 | 0.97x |
| 4x4096x4096 | 9.265 | 2.076 | **4.46x** | 2.405 | 3.007 | 179 | 0.80x |

### Fused softmax vs torch.compile vs Triton (64x512x512, the block's shape)

All four compute the same causal scale + mask + softmax. These numbers are from the second run (2026-12-02 17:42 UTC, `results/run2/softmax_compare.json`).

| version | ms | GB/s | vs eager | CUDA kernel is faster by | GPU kernels launched |
|---|---:|---:|---:|---:|---|
| eager PyTorch (mul, masked_fill, softmax) | 2.278 | 59 | 1.00x | 4.50x | `vectorized_elementwise_kernel`, `Memcpy DtoD`, `elementwise_kernel`, `softmax_warp_forward` |
| torch.compile (Inductor, Triton) | 0.685 | 196 | 3.33x | 1.35x | `triton_per_fused__softmax_masked_fill_mul_prepare_softmax_online_0` |
| Triton, hand written | 0.539 | 249 | 4.23x | 1.06x | `_softmax_kernel` |
| fused CUDA kernel (ours) | 0.506 | 265 | 4.50x | 1.00x | `fused_softmax_warp_kernel` |

### Transformer block, end to end

batch 8, seq 512, d_model 512, 8 heads, fp32 forward. Profiles: [before](results/profile_before.md), [after](results/profile_after.md).

| version | ms / forward | speedup |
|---|---:|---:|
| eager PyTorch | 11.116 | 1.00x |
| fused softmax | 10.012 | **1.11x** |

Max abs difference between the two outputs: 6.6e-07.

The fused kernel cuts the softmax path from 1.80 ms to 0.49 ms per forward (scale + masked_fill + softmax was 12% of GPU time). The rest of the block is mostly cuBLAS GEMMs (76%), so the end to end gain is about 11%. The GEMM totals in the two profiler runs differ because the T4 changes clocks between runs, so I use the CUDA event timings above for the speedup, not the profiler totals.

### Nsight Compute

ncu worked on Colab (`/usr/local/cuda/bin/ncu`, the counters were not blocked).
SGEMM at N = 2048 (`bench/ncu_target.py`), full output in `results/ncu_sgemm.log`:

| kernel | SM throughput % | memory throughput % | DRAM throughput % | regs / thread | achieved occupancy % |
|---|---:|---:|---:|---:|---:|
| 1. naive | 6.03 | 49.71 | 0.93 | 52.0 | 98.0 |
| 2. coalesced | 85.74 | 85.74 | 9.83 | 52.0 | 98.62 |
| 3. shared mem tiling | 75.28 | 75.28 | 12.36 | 42.0 | 99.99 |
| 4. 2D register tiling | 57.98 | 57.98 | 5.78 | 106.0 | 46.79 |
| **5. float4 + warp tiling + double buffering** | 77.95 | 37.74 | 7.77 | 128.0 | 46.42 |
| cuBLAS (torch.matmul) | 95.36 | 43.02 | 16.75 | 122.0 | 47.89 |

Row 5 is from the second run (`results/run2/ncu_sgemm.json`, full output in `results/run2/ncu_sgemm.log`). cuBLAS in that run: 95.38% SM throughput, 47.89% achieved occupancy.
<!-- RESULTS:END -->

## Layout

```
csrc/
  sgemm.cu          5 SGEMM kernels + launcher
  softmax.cu        fused scale + causal mask + softmax (warp-per-row and block-per-row versions)
  bindings.cpp      pybind11 module
gpu_kernels/
  __init__.py       JIT build with torch.utils.cpp_extension.load, Python wrappers
  model.py          the transformer block, with a flag to use the fused softmax
  triton_softmax.py the same fused softmax in Triton
bench/
  common.py         CUDA event timer (10 warmup, median of 50), env info
  bench_sgemm.py    -> results/sgemm.json
  bench_softmax.py  -> results/softmax.json
  bench_softmax_compare.py  fused CUDA vs torch.compile vs Triton -> results/softmax_compare.json
  profile_block.py  -> results/profile_before.md, profile_after.md, block.json
  run_ncu.py        Nsight Compute on SGEMM -> results/ncu_sgemm.json + .log
tests/              pytest, correctness vs PyTorch
results/            first T4 run; results/run2/ is the second run (SGEMM 5, torch.compile, Triton)
scripts/make_report.py   results/*.json -> the Results section above
run_in_colab.ipynb
```

## Running it

On Colab: open `run_in_colab.ipynb`, pick a T4 runtime, run all. It downloads `results.zip` at the end.

On any machine with an NVIDIA GPU, CUDA toolkit and PyTorch:

```bash
pip install ninja pytest
python -m pytest tests
python -m bench.bench_sgemm
python -m bench.bench_softmax
python -m bench.bench_softmax_compare
python -m bench.profile_block
python -m bench.run_ncu
python scripts/make_report.py
```

The first import compiles the extension into `.build/` (a minute or two), later runs reuse it.
Results go to `results/` unless `RESULTS_DIR` is set (the notebook sets it to `results/run2`).

## How things are measured

- Kernel times use CUDA events around each call: 10 warmup runs, then the median of 50.
- GFLOP/s for SGEMM is `2 * N^3 / time`. % of cuBLAS is cuBLAS time / our time at the same size.
- GB/s for softmax is one read plus one write of the full tensor divided by time. In causal mode the
  fused kernel skips reading the masked half, so the causal GB/s is an "effective" number.
- Everything is fp32. The T4 has no TF32, so `torch.matmul` here is real FP32 cuBLAS.
- The T4 is a 70 W card and drops its clocks under sustained load, so expect a few percent of noise
  between runs.

## Limitations

- The fused softmax is forward only (inference). Training would need a backward kernel too.
- SGEMM 5 only uses `float4` loads when K (for A) and N (for B and C) are multiples of 4 and the pointers are
  16 byte aligned. Otherwise it falls back to scalar loads, which is correct but slower.
- The T4 (sm_75) has no `cp.async`, so the double buffering goes through registers. On Ampere and later the
  copy to shared memory could skip registers entirely.
