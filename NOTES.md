# Why each optimization is faster

Some T4 numbers to keep in mind: about 8 TFLOP/s of FP32, 320 GB/s of DRAM bandwidth, 40 SMs,
64 KB of shared memory and 64K registers per SM, warps of 32 threads. A square SGEMM does 2N^3 FLOPs on
3N^2 floats, so in theory it is compute bound. In practice it only gets there if each value loaded
from memory is reused many times. Every step below is about reuse or about wasting less of each load.

## 1. Naive

One thread per output element, each thread does a full dot product over K. The problem is how threads
map to memory. Here `threadIdx.x` walks down the rows of C, so the 32 threads in a warp read A at
addresses K floats apart. The hardware serves a warp's load in 32 byte sectors, and here every thread
needs its own sector, so each load is 32 transactions and only 4 of every 32 bytes fetched are used.
The kernel is limited by memory transactions and does almost no math per byte.

## 2. Coalescing

Same algorithm, but `threadIdx.x` now walks along a row of C. Now the 32 threads of a warp read 32
consecutive floats of B, which is one 128 byte transaction, and they all read the same element of A,
which is a single broadcast. Writes to C are contiguous too. Nothing about the math changed, only which
thread does which output, and the kernel gets several times faster. When I look at a memory bound kernel,
this is the first thing I check: do neighbouring threads touch neighbouring addresses?

## 3. Shared memory tiling

The coalesced kernel still reads each element of A and B from global memory N times (once for every
output that needs it), and L1/L2 only catch part of that. With tiling, a 32x32 block loads a 32x32 tile
of A and of B into shared memory once, syncs, and then each thread does 32 multiply-adds from shared
memory. Global traffic drops by about the tile size (32x). Shared memory sits on the SM and has far more
bandwidth than DRAM, so now the bottleneck moves to shared memory itself: every FMA still needs two
shared memory loads.

## 4. 2D register tiling

Registers are the fastest storage there is, so the next step is reuse at the register level. Each thread
now computes an 8x8 block of outputs instead of one. For each k it loads 8 values of A and 8 values of B
from shared memory into registers and does 64 FMAs with them, so the ratio goes from 2 loads per FMA to
16 loads per 64 FMAs, 8x better. The block tile also grows to 128x128, which halves global traffic
again compared to 32x32. Two smaller details matter too. A is stored transposed in shared memory so the
inner loop reads it contiguously. And each thread's 8 columns are strided 16 apart instead of being
adjacent, so the 16 threads that read B in the same step hit 16 consecutive floats: no shared memory
bank conflicts, and the final stores to C are coalesced.

## Occupancy

Occupancy is how many warps are resident on an SM compared to the maximum. The GPU hides memory latency
by switching to another warp while one waits, so you need enough warps around. Each SM has a fixed
budget of registers, shared memory and thread slots, and whichever one a block uses up first limits how
many blocks fit. The register tiled kernel needs a lot of registers per thread (64 accumulators plus 16
operands), so fewer warps fit than in the naive kernel. That's fine: high occupancy matters most for memory bound
kernels that need lots of warps to hide latency. Once each thread has many independent FMAs in flight
(instruction level parallelism), it can keep the ALUs busy with fewer warps. Lower occupancy with more
work per thread usually beats high occupancy with little work per thread. ncu's "Achieved Occupancy"
next to "SM Throughput" shows this tradeoff directly.

## Kernel fusion (scale + causal mask + softmax)

Softmax does very little math per byte, so it is memory bound and its speed is set by how many bytes
move through DRAM. Eager PyTorch does attention scores in three kernels: `scores * scale`, then
`masked_fill`, then `softmax`. Each one reads the full (B, H, S, S) tensor from DRAM and writes a new one
back. That is 3 reads and 3 writes, and with B=8, H=8, S=512 each pass is 67 MB. The fused kernel reads
each score once, applies the scale and mask in registers, computes the max and the sum with warp shuffles
(`__shfl_xor_sync`, no shared memory), and writes the probabilities once: 1 read and 1 write. For a
causal mask it also never loads the upper triangle, because those values get thrown away. Fewer bytes
moved means proportionally less time. For rows up to 1024 one warp handles a row and keeps it in
registers. Longer rows use a block per row with an online softmax (running max and rescaled sum) so it
needs only one extra read instead of two. It is also numerically safe because it subtracts the row max
before `exp`.

## Profiling workflow

The order matters more than any single kernel: profile the real workload, rank ops by GPU time, look at
what bounds the top ones (compute or memory), fix the biggest, then profile again. Here the GEMMs are the
largest share, but cuBLAS already runs them near peak, so the place to win was the memory bound softmax
chain, which was doing three times the DRAM traffic it needed.
