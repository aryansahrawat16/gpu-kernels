# gpu-kernels

Profiling a small transformer block on a GPU, finding where the time goes, and writing CUDA kernels to fix it.

Everything here runs on a free Google Colab T4. I don't have an NVIDIA GPU locally, so the whole workflow
is one notebook: clone, build, test, benchmark, profile, zip the results.

What's in it:

- **Profile first.** A pre-LN transformer block (causal attention + MLP + LayerNorm) written out op by op,
  profiled with `torch.profiler`. Top kernels by GPU time go to [results/profile_before.md](results/profile_before.md).
- **SGEMM in four steps**, each fixing the main bottleneck of the previous one: naive, coalesced,
  shared memory tiling, 2D register tiling. Benchmarked against cuBLAS (`torch.matmul`).
- **A fused kernel picked from the profile.** In eager PyTorch the attention scores go through
  `* scale`, `masked_fill` and `softmax`, three full passes over a (B, H, S, S) tensor. LayerNorm only
  touches (B, S, D). `profile_before.md` compares the GPU time of the two paths and the bigger one
  (the softmax chain) is what I fused into a single kernel.
- **Swap it back in and profile again**: [results/profile_after.md](results/profile_after.md) has the end to end speedup.
- **Nsight Compute** on the SGEMM kernels, if Colab allows it (see below).

[NOTES.md](NOTES.md) explains why each optimization is faster.

## Results

<!-- RESULTS:START -->
Not run yet. Open `run_in_colab.ipynb` in Colab to produce `results/`.
<!-- RESULTS:END -->

## Layout

```
csrc/
  sgemm.cu          4 SGEMM kernels + launcher
  softmax.cu        fused scale + causal mask + softmax (warp-per-row and block-per-row versions)
  bindings.cpp      pybind11 module
gpu_kernels/
  __init__.py       JIT build with torch.utils.cpp_extension.load, Python wrappers
  model.py          the transformer block, with a flag to use the fused softmax
bench/
  common.py         CUDA event timer (10 warmup, median of 50), env info
  bench_sgemm.py    -> results/sgemm.json
  bench_softmax.py  -> results/softmax.json
  profile_block.py  -> results/profile_before.md, profile_after.md, block.json
  run_ncu.py        Nsight Compute on SGEMM -> results/ncu_sgemm.json + .log
tests/              pytest, correctness vs PyTorch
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
python -m bench.profile_block
python -m bench.run_ncu
python scripts/make_report.py
```

The first import compiles the extension into `.build/` (a minute or two), later runs reuse it.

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
- The SGEMM kernels use scalar loads with bounds checks so they work for any shape. Vectorized
  `float4` loads, double buffering and warp tiling would close more of the gap to cuBLAS.
