# Profile before (eager PyTorch)

GPU: **Tesla T4**, torch 2.14.1+cu130, CUDA 13.0

Block: batch 8, seq 512, d_model 512, 8 heads, fp32, forward only (no_grad). Profiled 10 forwards with torch.profiler; times below are per forward.

Total GPU kernel time per forward: **15.030 ms**

**Which kernel to fuse:** the attention softmax path (scale + masked_fill + softmax) takes 1.771 ms per forward (11.8%), LayerNorm takes 0.269 ms (1.8%). So the fused kernel to write is **softmax**.

## GPU time by op type

| op type | ms / fwd | % of GPU time |
|---|---:|---:|
| GEMM (cuBLAS) | 11.489 | 76.4% |
| copy / layout | 1.019 | 6.8% |
| masked_fill | 0.644 | 4.3% |
| softmax | 0.575 | 3.8% |
| scale (mul) | 0.553 | 3.7% |
| GELU | 0.277 | 1.8% |
| LayerNorm | 0.269 | 1.8% |
| add (residual / bias) | 0.205 | 1.4% |

## Top kernels by GPU time

| # | kernel | op type | calls / fwd | ms / fwd | % |
|---:|---|---|---:|---:|---:|
| 1 | `volta_sgemm_128x128_tn` | GEMM (cuBLAS) | 2 | 5.536 | 36.8% |
| 2 | `volta_sgemm_128x64_tn` | GEMM (cuBLAS) | 2 | 4.133 | 27.5% |
| 3 | `volta_sgemm_128x64_nn` | GEMM (cuBLAS) | 1 | 0.929 | 6.2% |
| 4 | `volta_sgemm_64x64_nn` | GEMM (cuBLAS) | 1 | 0.891 | 5.9% |
| 5 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::nati...` | masked_fill | 1 | 0.644 | 4.3% |
| 6 | `void (anonymous namespace)::softmax_warp_forward<float, float, float, 9, false, false, ...` | softmax | 1 | 0.575 | 3.8% |
| 7 | `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, floa...` | scale (mul) | 1 | 0.553 | 3.7% |
| 8 | `Memcpy DtoD (Device -> Device)` | copy / layout | 1 | 0.543 | 3.6% |
| 9 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::nati...` | copy / layout | 4 | 0.473 | 3.1% |
| 10 | `void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::Te...` | GELU | 1 | 0.277 | 1.8% |
| 11 | `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float, fals...` | LayerNorm | 2 | 0.269 | 1.8% |
| 12 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, s...` | add (residual / bias) | 2 | 0.205 | 1.4% |
| 13 | `Memset (Device)` | copy / layout | 2 | 0.003 | 0.0% |
