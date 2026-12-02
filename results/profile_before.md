# Profile before (eager PyTorch)

GPU: **Tesla T4**, torch 2.14.1+cu130, CUDA 13.0

Block: batch 8, seq 512, d_model 512, 8 heads, fp32, forward only (no_grad). Profiled 10 forwards with torch.profiler; times below are per forward.

Total GPU kernel time per forward: **15.085 ms**

**Which kernel to fuse:** the attention softmax path (scale + masked_fill + softmax) takes 1.804 ms per forward (12.0%), LayerNorm takes 0.269 ms (1.8%). So the fused kernel to write is **softmax**.

## GPU time by op type

| op type | ms / fwd | % of GPU time |
|---|---:|---:|
| GEMM (cuBLAS) | 11.487 | 76.2% |
| copy / layout | 1.032 | 6.8% |
| masked_fill | 0.643 | 4.3% |
| softmax | 0.598 | 4.0% |
| scale (mul) | 0.562 | 3.7% |
| GELU | 0.282 | 1.9% |
| LayerNorm | 0.269 | 1.8% |
| add (residual / bias) | 0.211 | 1.4% |

## Top kernels by GPU time

| # | kernel | op type | calls / fwd | ms / fwd | % |
|---:|---|---|---:|---:|---:|
| 1 | `volta_sgemm_128x128_tn` | GEMM (cuBLAS) | 2 | 5.536 | 36.7% |
| 2 | `volta_sgemm_128x64_tn` | GEMM (cuBLAS) | 2 | 4.132 | 27.4% |
| 3 | `volta_sgemm_128x64_nn` | GEMM (cuBLAS) | 1 | 0.928 | 6.2% |
| 4 | `volta_sgemm_64x64_nn` | GEMM (cuBLAS) | 1 | 0.891 | 5.9% |
| 5 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::nati...` | masked_fill | 1 | 0.643 | 4.3% |
| 6 | `void (anonymous namespace)::softmax_warp_forward<float, float, float, 9, false, false, ...` | softmax | 1 | 0.598 | 4.0% |
| 7 | `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, floa...` | scale (mul) | 1 | 0.562 | 3.7% |
| 8 | `Memcpy DtoD (Device -> Device)` | copy / layout | 1 | 0.556 | 3.7% |
| 9 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::nati...` | copy / layout | 4 | 0.473 | 3.1% |
| 10 | `void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::Te...` | GELU | 1 | 0.282 | 1.9% |
| 11 | `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float, fals...` | LayerNorm | 2 | 0.269 | 1.8% |
| 12 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, s...` | add (residual / bias) | 2 | 0.211 | 1.4% |
| 13 | `Memset (Device)` | copy / layout | 2 | 0.003 | 0.0% |
