// Fused scale + causal mask + softmax over the last dim.
//
// Eager PyTorch attention does this as three kernels:
//   s = s * scale; s = s.masked_fill(mask, -inf); p = softmax(s)
// which reads and writes the full (B, H, S, S) score tensor three times.
// Here it is one kernel: read the scores once, write the probabilities once.
//
// Causal masking follows torch.tril: for a score tensor of shape (..., Sq, Sk),
// column j of query row i is kept when j <= i. Masked columns are never read
// from global memory and are written as 0.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

// Merge two partial (max, sum of exp) pairs, as in online softmax.
__device__ __forceinline__ void merge_max_sum(float& m, float& s, float m2, float s2) {
  const float mx = fmaxf(m, m2);
  if (mx == -INFINITY) return;  // both sides empty
  s = s * expf(m - mx) + s2 * expf(m2 - mx);
  m = mx;
}

// Rows up to 1024 columns: one warp per row, the whole row lives in registers.
// Each lane holds PER_LANE values at columns lane, lane + 32, lane + 64, ...
// so every load and store is a coalesced 128 byte access.
template <int PER_LANE>
__global__ void fused_softmax_warp_kernel(const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int cols, int sq, float scale, bool causal) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= rows) return;  // whole warp exits together
  const int lane = threadIdx.x;
  const int valid = causal ? min(cols, row % sq + 1) : cols;
  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;

  float v[PER_LANE];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < PER_LANE; ++i) {
    const int c = lane + i * 32;
    v[i] = c < valid ? xr[c] * scale : -INFINITY;
    mx = fmaxf(mx, v[i]);
  }
  mx = warp_max(mx);

  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < PER_LANE; ++i) {
    const int c = lane + i * 32;
    v[i] = c < valid ? expf(v[i] - mx) : 0.f;
    sum += v[i];
  }
  const float inv = 1.f / warp_sum(sum);

#pragma unroll
  for (int i = 0; i < PER_LANE; ++i) {
    const int c = lane + i * 32;
    if (c < cols) yr[c] = v[i] * inv;
  }
}

// Longer rows: one block per row. First pass computes max and sum together
// (online softmax), second pass writes the output. Two reads, one write.
template <int THREADS>
__global__ void fused_softmax_block_kernel(const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int cols, int sq, float scale, bool causal) {
  const int row = blockIdx.x;
  const int valid = causal ? min(cols, row % sq + 1) : cols;
  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;

  float m = -INFINITY, s = 0.f;
  for (int c = threadIdx.x; c < valid; c += THREADS) {
    const float val = xr[c] * scale;
    if (val > m) {
      s = s * expf(m - val) + 1.f;
      m = val;
    } else {
      s += expf(val - m);
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float m2 = __shfl_xor_sync(0xffffffff, m, o);
    const float s2 = __shfl_xor_sync(0xffffffff, s, o);
    merge_max_sum(m, s, m2, s2);
  }

  constexpr int WARPS = THREADS / 32;
  __shared__ float sm[WARPS], ss[WARPS];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) {
    sm[warp] = m;
    ss[warp] = s;
  }
  __syncthreads();
  if (warp == 0) {
    m = lane < WARPS ? sm[lane] : -INFINITY;
    s = lane < WARPS ? ss[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float m2 = __shfl_xor_sync(0xffffffff, m, o);
      const float s2 = __shfl_xor_sync(0xffffffff, s, o);
      merge_max_sum(m, s, m2, s2);
    }
    if (lane == 0) {
      sm[0] = m;
      ss[0] = s;
    }
  }
  __syncthreads();
  m = sm[0];
  const float inv = 1.f / ss[0];

  for (int c = threadIdx.x; c < cols; c += THREADS)
    yr[c] = c < valid ? expf(xr[c] * scale - m) * inv : 0.f;
}

template <int PER_LANE>
void launch_warp(const float* x, float* y, int rows, int cols, int sq, float scale, bool causal,
                 cudaStream_t stream) {
  constexpr int ROWS_PER_BLOCK = 4;
  dim3 block(32, ROWS_PER_BLOCK);
  dim3 grid((rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
  fused_softmax_warp_kernel<PER_LANE><<<grid, block, 0, stream>>>(x, y, rows, cols, sq, scale, causal);
}

}  // namespace

torch::Tensor fused_softmax(torch::Tensor x, double scale, bool causal) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
  TORCH_CHECK(!causal || x.dim() >= 2, "causal softmax needs at least 2 dims (..., Sq, Sk)");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  TORCH_CHECK(x.numel() / x.size(-1) < INT_MAX, "too many rows");

  const int cols = x.size(-1);
  const int rows = x.numel() / cols;
  const int sq = causal ? x.size(-2) : 1;
  const float s = static_cast<float>(scale);
  const float* xp = x.data_ptr<float>();
  float* yp = y.data_ptr<float>();
  auto stream = at::cuda::getCurrentCUDAStream();

  if (cols <= 32)        launch_warp<1>(xp, yp, rows, cols, sq, s, causal, stream);
  else if (cols <= 64)   launch_warp<2>(xp, yp, rows, cols, sq, s, causal, stream);
  else if (cols <= 128)  launch_warp<4>(xp, yp, rows, cols, sq, s, causal, stream);
  else if (cols <= 256)  launch_warp<8>(xp, yp, rows, cols, sq, s, causal, stream);
  else if (cols <= 512)  launch_warp<16>(xp, yp, rows, cols, sq, s, causal, stream);
  else if (cols <= 1024) launch_warp<32>(xp, yp, rows, cols, sq, s, causal, stream);
  else {
    constexpr int THREADS = 256;
    fused_softmax_block_kernel<THREADS><<<rows, THREADS, 0, stream>>>(xp, yp, rows, cols, sq, s, causal);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
