# Profile after (fused softmax swapped in)

GPU: **Tesla T4**, torch 2.14.1+cu130, CUDA 13.0

Block: batch 8, seq 512, d_model 512, 8 heads, fp32, forward only (no_grad). Profiled 10 forwards with torch.profiler; times below are per forward.

Total GPU kernel time per forward: **10.170 ms**

## End to end

Wall time of one forward, CUDA events, median of 50 runs after warmup.

| version | ms / forward | speedup |
|---|---:|---:|
| eager PyTorch | 11.597 | 1.00x |
| fused softmax | 10.217 | **1.14x** |

Max abs difference vs eager output: 6.56e-07

## Softmax path, before vs after

| | ms / fwd |
|---|---:|
| before: scale + masked_fill + softmax | 1.771 |
| after: fused kernel | 0.473 |

## GPU time by op type

| op type | ms / fwd | % of GPU time |
|---|---:|---:|
| GEMM (cuBLAS) | 8.611 | 84.7% |
| fused softmax (ours) | 0.473 | 4.7% |
| copy / layout | 0.404 | 4.0% |
| GELU | 0.276 | 2.7% |
| add (residual / bias) | 0.203 | 2.0% |
| LayerNorm | 0.203 | 2.0% |

## Top kernels by GPU time

| # | kernel | op type | calls / fwd | ms / fwd | % |
|---:|---|---|---:|---:|---:|
| 1 | `volta_sgemm_128x128_tn` | GEMM (cuBLAS) | 2 | 4.112 | 40.4% |
| 2 | `volta_sgemm_128x64_tn` | GEMM (cuBLAS) | 2 | 3.107 | 30.6% |
| 3 | `volta_sgemm_64x64_nn` | GEMM (cuBLAS) | 1 | 0.699 | 6.9% |
| 4 | `volta_sgemm_128x64_nn` | GEMM (cuBLAS) | 1 | 0.693 | 6.8% |
| 5 | `void (anonymous namespace)::fused_softmax_warp_kernel<16>(float const*, float*, int, in...` | fused softmax (ours) | 1 | 0.473 | 4.7% |
| 6 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::nati...` | copy / layout | 4 | 0.401 | 3.9% |
| 7 | `void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::Te...` | GELU | 1 | 0.276 | 2.7% |
| 8 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, s...` | add (residual / bias) | 2 | 0.203 | 2.0% |
| 9 | `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float, fals...` | LayerNorm | 2 | 0.203 | 2.0% |
| 10 | `Memset (Device)` | copy / layout | 2 | 0.003 | 0.0% |
