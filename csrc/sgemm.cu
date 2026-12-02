// FP32 matmul C = A @ B, all row-major. A is MxK, B is KxN, C is MxN.
// Five versions, each one fixing the main bottleneck of the one before.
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

// 5) float4 loads + warp tiling + double buffered shared memory.
//
// Same 128x128x8 block tile and 8x8 outputs per thread as (4), with three changes:
//
// - float4 everywhere it's allowed: one 16 byte global load per thread per tile for
//   A and for B, 16 byte stores into Bs, 16 byte reads of the A and B fragments
//   from shared memory, and 16 byte stores to C. Falls back to scalar loads with
//   bounds checks at the edges, or when K / N isn't a multiple of 4 (rows then
//   aren't 16 byte aligned).
// - warp tiling: the 8 warps split the block tile 4 (M) x 2 (N), so each warp owns
//   a 32x64 piece. Inside a warp the 32 lanes are 4 x 8, and each lane owns two
//   4x4 sub-tiles in each direction, spaced 16 rows / 32 columns apart. 8 lanes in
//   a row read 32 consecutive floats of Bs (no bank conflicts), and the warp's
//   footprint in As/Bs is small, so a k step touches 64 + 128 bytes per warp
//   instead of the whole tile.
// - double buffering: two copies of As/Bs. While the warps do the math on tile t,
//   each thread already has tile t+1 in flight from global memory into registers,
//   and writes it into the other buffer afterwards. One __syncthreads per tile
//   instead of two. (The T4 is sm_75, so no cp.async; the prefetch goes through
//   registers.)
namespace wt {
constexpr int BM = 128, BN = 128, BK = 8;
constexpr int WARPS_M = 4, WARPS_N = 2;
constexpr int WM = BM / WARPS_M;  // 32
constexpr int WN = BN / WARPS_N;  // 64
constexpr int LANES_M = 4, LANES_N = 8;
constexpr int SUB_M = WM / (LANES_M * 4);  // 2 sub-tiles of 4 rows per lane
constexpr int SUB_N = WN / (LANES_N * 4);  // 2 sub-tiles of 4 cols per lane
constexpr int TM = SUB_M * 4, TN = SUB_N * 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;
constexpr int A_PAD = 4;  // As rows are 132 floats: transposed stores don't conflict, float4 reads stay aligned
static_assert(LANES_M * LANES_N == 32, "lane grid must be one warp");
static_assert(BM * BK == THREADS * 4 && BK * BN == THREADS * 4, "one float4 of A and of B per thread");
}  // namespace wt

// Loads 4 consecutive floats of row `row` starting at `col`, zero padding outside
// rows x cols. `vec` says the row start is 16 byte aligned and col is a multiple of 4.
__device__ __forceinline__ float4 load4(const float* __restrict__ p, int row, int col,
                                        int rows, int cols, bool vec) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (row >= rows) return v;
  const float* q = p + static_cast<size_t>(row) * cols + col;
  if (vec && col + 3 < cols) return *reinterpret_cast<const float4*>(q);
  if (col < cols) v.x = q[0];
  if (col + 1 < cols) v.y = q[1];
  if (col + 2 < cols) v.z = q[2];
  if (col + 3 < cols) v.w = q[3];
  return v;
}

__global__ void __launch_bounds__(wt::THREADS, 2)
sgemm_warptile_kernel(int M, int N, int K,
                      const float* __restrict__ A,
                      const float* __restrict__ B,
                      float* __restrict__ C,
                      bool vec_a, bool vec_b, bool vec_c) {
  using namespace wt;
  __shared__ __align__(16) float As[2][BK][BM + A_PAD];  // transposed, like (4)
  __shared__ __align__(16) float Bs[2][BK][BN];

  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int wm0 = (warp / WARPS_N) * WM;
  const int wn0 = (warp % WARPS_N) * WN;
  const int lm = lane / LANES_N;  // 0..3
  const int ln = lane % LANES_N;  // 0..7
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  // which float4 of the A and B tiles this thread copies
  const int a_r = tid / (BK / 4), a_c = (tid % (BK / 4)) * 4;  // 128 rows x 2 float4
  const int b_r = tid / (BN / 4), b_c = (tid % (BN / 4)) * 4;  // 8 rows x 32 float4

  float acc[TM][TN] = {};
  float a_frag[TM];
  float b_frag[TN];

  auto store_tile = [&](int buf, const float4& a, const float4& b) {
    As[buf][a_c + 0][a_r] = a.x;
    As[buf][a_c + 1][a_r] = a.y;
    As[buf][a_c + 2][a_r] = a.z;
    As[buf][a_c + 3][a_r] = a.w;
    *reinterpret_cast<float4*>(&Bs[buf][b_r][b_c]) = b;
  };

  const int tiles = (K + BK - 1) / BK;
  float4 a_next = load4(A, row0 + a_r, a_c, M, K, vec_a);
  float4 b_next = load4(B, b_r, col0 + b_c, K, N, vec_b);
  store_tile(0, a_next, b_next);
  __syncthreads();

  for (int t = 0; t < tiles; ++t) {
    const int cur = t & 1;
    const bool has_next = t + 1 < tiles;
    if (has_next) {  // start the next tile's global loads before the math
      const int k0 = (t + 1) * BK;
      a_next = load4(A, row0 + a_r, k0 + a_c, M, K, vec_a);
      b_next = load4(B, k0 + b_r, col0 + b_c, K, N, vec_b);
    }

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int s = 0; s < SUB_M; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(&As[cur][k][wm0 + s * LANES_M * 4 + lm * 4]);
        a_frag[s * 4 + 0] = v.x;
        a_frag[s * 4 + 1] = v.y;
        a_frag[s * 4 + 2] = v.z;
        a_frag[s * 4 + 3] = v.w;
      }
#pragma unroll
      for (int s = 0; s < SUB_N; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(&Bs[cur][k][wn0 + s * LANES_N * 4 + ln * 4]);
        b_frag[s * 4 + 0] = v.x;
        b_frag[s * 4 + 1] = v.y;
        b_frag[s * 4 + 2] = v.z;
        b_frag[s * 4 + 3] = v.w;
      }
#pragma unroll
      for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] += a_frag[m] * b_frag[n];
    }

    // The other buffer was last read in iteration t-1, before that iteration's sync,
    // so it's safe to overwrite now. One sync covers both directions.
    if (has_next) store_tile(cur ^ 1, a_next, b_next);
    __syncthreads();
  }

#pragma unroll
  for (int sm = 0; sm < SUB_M; ++sm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gr = row0 + wm0 + sm * LANES_M * 4 + lm * 4 + i;
      if (gr >= M) continue;
      float* c_row = C + static_cast<size_t>(gr) * N;
#pragma unroll
      for (int sn = 0; sn < SUB_N; ++sn) {
        const int gc = col0 + wn0 + sn * LANES_N * 4 + ln * 4;
        const int m = sm * 4 + i, n = sn * 4;
        if (vec_c && gc + 3 < N) {
          *reinterpret_cast<float4*>(c_row + gc) =
              make_float4(acc[m][n], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            if (gc + j < N) c_row[gc + j] = acc[m][n + j];
        }
      }
    }
  }
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

void check_matrix(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

// kernel: 0 naive, 1 coalesced, 2 smem, 3 regtile, 4 warptile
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
    case 4: {
      // float4 paths need 16 byte aligned rows: aligned base pointer and a row
      // length that's a multiple of 4. Otherwise the kernel uses scalar loads.
      const bool vec_a = K % 4 == 0 && aligned16(a);
      const bool vec_b = N % 4 == 0 && aligned16(b);
      const bool vec_c = N % 4 == 0 && aligned16(c);
      dim3 block(wt::THREADS);
      dim3 grid(cdiv(N, wt::BN), cdiv(M, wt::BM));
      sgemm_warptile_kernel<<<grid, block, 0, stream>>>(M, N, K, a, b, c, vec_a, vec_b, vec_c);
      break;
    }
    default:
      TORCH_CHECK(false, "unknown sgemm kernel id ", kernel);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}
