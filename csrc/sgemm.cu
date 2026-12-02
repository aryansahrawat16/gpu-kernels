// FP32 matmul C = A @ B, all row-major. A is MxK, B is KxN, C is MxN.
// Four versions, each one fixing the main bottleneck of the one before.
// Every kernel handles any M, N, K (bounds checks + zero padding in the tiles).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// 1) naive. threadIdx.x walks down the rows of C, so the 32 threads of a warp
// read A at addresses K floats apart and write C at addresses N floats apart.
// Every warp-wide load turns into 32 separate memory transactions.
__global__ void sgemm_naive_kernel(int M, int N, int K,
                                   const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

// 2) coalesced. Same math, but threadIdx.x now walks along a row of C.
// A warp reads 32 neighbouring floats of B (one 128 byte transaction),
// all lanes read the same A element (broadcast) and the C store is contiguous.
__global__ void sgemm_coalesced_kernel(int M, int N, int K,
                                       const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

// 3) shared memory tiling. The block stages a TILE x TILE piece of A and B in
// shared memory, then every thread reuses it TILE times. Global traffic drops
// by roughly a factor of TILE.
template <int TILE>
__global__ void sgemm_smem_kernel(int M, int N, int K,
                                  const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

// 4) 2D register tiling. A block of 256 threads computes a BM x BN tile of C and
// each thread owns a TM x TN sub-grid of it, kept in registers. Per k step a
// thread loads TM + TN values from shared memory and does TM * TN FMAs, so the
// kernel stops being limited by shared memory bandwidth.
//
// The TM x TN outputs of a thread are strided (row = tr + m*16, col = tc + n*16)
// rather than a solid 8x8 square. That keeps shared memory reads conflict free
// (16 lanes read 16 consecutive floats of Bs) and makes the C stores coalesced.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_regtile_kernel(int M, int N, int K,
                     const float* __restrict__ A,
                     const float* __restrict__ B,
                     float* __restrict__ C) {
  constexpr int THREADS_M = BM / TM;  // 16
  constexpr int THREADS_N = BN / TN;  // 16
  constexpr int NUM_THREADS = THREADS_M * THREADS_N;

  // A is stored transposed so the inner loop reads it along BM
  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tr = tid / THREADS_N;
  const int tc = tid % THREADS_N;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  float acc[TM][TN] = {};
  float a_reg[TM];
  float b_reg[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int i = tid; i < BM * BK; i += NUM_THREADS) {
      const int r = i / BK, c = i % BK;
      const int gr = row0 + r, gc = k0 + c;
      As[c][r] = (gr < M && gc < K) ? A[gr * K + gc] : 0.f;
    }
#pragma unroll
    for (int i = tid; i < BK * BN; i += NUM_THREADS) {
      const int r = i / BN, c = i % BN;
      const int gr = k0 + r, gc = col0 + c;
      Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int m = 0; m < TM; ++m) a_reg[m] = As[k][tr + m * THREADS_M];
#pragma unroll
      for (int n = 0; n < TN; ++n) b_reg[n] = Bs[k][tc + n * THREADS_N];
#pragma unroll
      for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] += a_reg[m] * b_reg[n];
    }
    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const int gr = row0 + tr + m * THREADS_M;
    if (gr >= M) continue;
#pragma unroll
    for (int n = 0; n < TN; ++n) {
      const int gc = col0 + tc + n * THREADS_N;
      if (gc < N) C[gr * N + gc] = acc[m][n];
    }
  }
}

void check_matrix(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

// kernel: 0 naive, 1 coalesced, 2 smem, 3 regtile
torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t kernel) {
  check_matrix(A, "A");
  check_matrix(B, "B");
  TORCH_CHECK(A.size(1) == B.size(0), "shape mismatch: ", A.sizes(), " @ ", B.sizes());
  TORCH_CHECK(A.device() == B.device(), "A and B must be on the same device");
  TORCH_CHECK(A.numel() < INT_MAX && B.numel() < INT_MAX && A.size(0) * B.size(1) < INT_MAX,
              "matrices too large for 32-bit indexing");

  const at::cuda::OptionalCUDAGuard guard(A.device());
  const int M = A.size(0), K = A.size(1), N = B.size(1);
  auto C = torch::empty({M, N}, A.options());
  if (M == 0 || N == 0) return C;

  auto stream = at::cuda::getCurrentCUDAStream();
  const float* a = A.data_ptr<float>();
  const float* b = B.data_ptr<float>();
  float* c = C.data_ptr<float>();

  switch (kernel) {
    case 0: {
      dim3 block(32, 32);
      dim3 grid(cdiv(M, 32), cdiv(N, 32));
      sgemm_naive_kernel<<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 1: {
      dim3 block(32, 32);
      dim3 grid(cdiv(N, 32), cdiv(M, 32));
      sgemm_coalesced_kernel<<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 2: {
      constexpr int TILE = 32;
      dim3 block(TILE, TILE);
      dim3 grid(cdiv(N, TILE), cdiv(M, TILE));
      sgemm_smem_kernel<TILE><<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 3: {
      constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
      dim3 block((BM / TM) * (BN / TN));
      dim3 grid(cdiv(N, BN), cdiv(M, BM));
      sgemm_regtile_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    default:
      TORCH_CHECK(false, "unknown sgemm kernel id ", kernel);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}
