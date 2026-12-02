# Why each optimization is faster

T4 numbers I keep in mind: about 8 TFLOP/s of FP32, 320 GB/s of DRAM bandwidth, 40 SMs, 64 KB of shared
memory and 64K registers per SM, 32 threads per warp. A square SGEMM does 2N^3 FLOPs on 3N^2 floats, so on
paper it's compute bound. It only gets there if every value you load gets reused a lot, and most of the
steps below are about getting more reuse out of each load or wasting less of it.

The ncu numbers quoted below are from `results/ncu_sgemm.json` (N = 2048, T4).

## 1. Naive

One thread per output element, and each thread does a full dot product over K. The math is fine. The
problem is how threads map to memory. `threadIdx.x` walks down the rows of C, so the 32 threads in a warp
read A at addresses K floats apart. The hardware serves a warp's load in 32 byte sectors and every thread
needs a different one, so one load instruction turns into 32 transactions and only 4 of every 32 bytes
fetched get used. ncu shows it clearly: L1 is 99% busy, DRAM is under 1%, and the SMs do 6% of the math they
could. It runs at about 60 GFLOP/s, 1.5% of cuBLAS.

## 2. Coalescing

Same algorithm. The only change is that `threadIdx.x` now walks along a row of C. A warp then reads 32
consecutive floats of B in one 128 byte transaction, every lane reads the same element of A (a broadcast),
and the writes to C are contiguous. That one swap made it about 9x faster (62 to 543 GFLOP/s at N=4096).
With a memory bound kernel this is the first thing I check: do neighbouring threads touch neighbouring
addresses?

## 3. Shared memory tiling

The coalesced kernel still pulls each element of A and B from global memory N times, once for every output
that needs it, and L1/L2 only catch some of that. With tiling, a 32x32 thread block loads a 32x32 tile of A
and of B into shared memory once, syncs, and then each thread does 32 multiply-adds out of shared memory.
Global traffic drops by roughly the tile size. Shared memory sits on the SM and is much faster than DRAM,
but now it becomes the bottleneck, since every FMA still needs two shared memory loads. On the T4 this step
gained less than I expected (543 to 818 GFLOP/s), probably because L1 was already catching a lot of the reuse
for the coalesced kernel (ncu shows it at 86% memory throughput but under 10% DRAM).

## 4. 2D register tiling

Registers are faster than shared memory, so the next step is to reuse values from registers. Each thread
now computes an 8x8 block of outputs instead of one. For each k it loads 8 values of A and 8 values of B
from shared memory and does 64 FMAs with them. That's 16 loads per 64 FMAs instead of 2 loads per FMA, so
8x less shared memory traffic per FMA. The block tile also grows to 128x128, which cuts global traffic again.

Two smaller details helped too. A is stored transposed in shared memory so the inner loop reads it
contiguously. And each thread's 8 columns are spaced 16 apart instead of sitting next to each other. That
way the 16 threads reading B in the same step hit 16 consecutive floats, which avoids shared memory bank
conflicts and keeps the final stores to C coalesced. This is the big jump: 2706 GFLOP/s at N=4096, about
65% of cuBLAS (73% at N=2048).

What was left to cuBLAS after this: vectorized `float4` loads, double buffering so the next tile loads while
the current one is being computed, and warp-level tiling. cuBLAS's kernel (`volta_sgemm_128x64_nn`) hits 95% SM
throughput in ncu. Mine hits 58%. Step 5 does all three.

## 5. float4 loads, warp tiling, double buffering

This keeps step 4's 128x128x8 block tile and 8x8 outputs per thread, so each load gets reused the same
amount. The changes cut the number of instructions it takes to feed the FMAs and stop the warps from sitting
idle between tiles. It gets 3786 GFLOP/s at N=4096, which is 94% of cuBLAS (99% at N=2048), up from 64-73% for
step 4. ncu puts it at 78% SM throughput, against 58% for step 4 and 95% for cuBLAS.

### Vectorized loads

A `float4` load moves 16 bytes in one instruction instead of four. The bytes are the same but there are a
quarter as many load instructions, and in step 4 those were a big part of what the SMs were doing besides
FMAs. The kernel uses them for every copy: global memory to registers, registers to shared memory for B,
shared memory fragments to registers, and the stores to C. A `float4` access has to be 16 byte aligned, so
the kernel only uses them when the row length is a multiple of 4 and the pointer is aligned. Otherwise it
falls back to scalar loads. The tests cover both paths, including tensors that start 4 bytes into a buffer.

### Warp tiling

Step 4 laid the 256 threads out as one flat 16x16 grid over the tile. Here the 8 warps split the block tile
4 x 2, so each warp owns a 32x64 piece, and inside a warp the lanes form a 4 x 8 grid where each lane owns two
4x4 sub-tiles. Each k step, a warp reads 32 floats of As (mostly broadcasts) and 64 consecutive floats of Bs,
with no bank conflicts. The 4x4 sub-tiles are also what let each lane read its fragments as `float4`s.

### Double buffering

Step 4 did load, sync, compute, sync for every tile. At 50% occupancy there weren't many other warps to switch
to while a load was in flight, so the SMs mostly waited. This kernel keeps two copies of As and Bs. Each thread
starts loading the next tile into registers, does its 512 FMAs on the current buffer while that load is in
flight, and then writes the registers into the other buffer. That also drops one of the two syncs per tile.
The T4 is sm_75 and has no `cp.async`, so the prefetch has to go through registers. `__launch_bounds__(256, 2)`
caps the kernel at 128 registers (ncu shows exactly 128), so two blocks still fit per SM and occupancy stays at
46%, the same as step 4 and cuBLAS.

ncu locks the clocks, and under ncu the kernel takes 7.4 ms vs 6.0 ms for cuBLAS at N=2048, which is 81%. With
CUDA events at normal clocks it's 99%. cuBLAS still has higher SM throughput, so the real gap is probably
somewhere between those two numbers.

## Occupancy

Occupancy is the number of warps resident on an SM compared to the maximum. The GPU hides memory latency by
switching to another warp while one is waiting, so it needs enough warps to choose from. Each SM has a fixed
budget of registers, shared memory and thread slots, and whichever runs out first limits how many blocks fit.

The register tiled kernel uses 106 registers per thread (64 accumulators, 16 operands, plus addresses), so
its theoretical occupancy is 50% and it achieves 47%. The naive kernel achieves 98% and is over 40x slower. High
occupancy matters most for memory bound kernels that need lots of warps to hide latency. Once each thread has
many independent FMAs in flight, a few warps can keep the ALUs busy. cuBLAS makes the same trade: 122
registers per thread and 48% occupancy.

## Kernel fusion (scale + causal mask + softmax)

Softmax does very little math per byte, so it's memory bound and its runtime comes down to how many bytes
go through DRAM. Eager PyTorch does the attention scores in three kernels: `scores * scale`, then
`masked_fill`, then `softmax`. Each one reads the full (B, H, S, S) tensor and writes a new one, so that's 3
reads and 3 writes. With B=8, H=8, S=512, each pass is 67 MB.

The fused kernel reads each score once, applies the scale and the mask in registers, finds the row max and
sum with warp shuffles (`__shfl_xor_sync`, no shared memory needed), and writes the probabilities once. With
a causal mask it also never loads the upper triangle, since those values would be thrown away anyway. Rows
up to 1024 wide get one warp each and stay in registers. Longer rows use a block per row with an online
softmax (running max plus a rescaled sum), which reads the row twice instead of three times. Subtracting the
row max before `exp` keeps it from overflowing.

Against the eager three-kernel version it's 4.5 to 5.3x faster. Against a single `torch.softmax` call it's
about the same speed, which makes sense: PyTorch's softmax kernel is already one read and one write, so
there's nothing to fuse away. The whole speedup comes from removing the extra passes.

## Fused kernel vs torch.compile and Triton

At the block's shape (64x512x512) the fused CUDA kernel takes 0.506 ms, my Triton kernel 0.539 ms, and
`torch.compile` of the eager function 0.685 ms (eager is 2.278 ms). Inductor fuses the mul, masked_fill and
softmax into one Triton kernel, so it gets most of the win too (3.3x over eager). But it loads the whole row
first and applies the mask afterwards, since to Inductor masked_fill is just another op on values it has
already loaded. My CUDA and Triton kernels know the mask is causal, so they never load the upper triangle,
which is about half of every score tensor. Inductor moves 134 MB in 0.685 ms and the CUDA kernel about 101 MB
in 0.506 ms. Both of those work out to roughly 200 GB/s, so the 1.35x gap comes almost entirely from the bytes
my kernel skips. My Triton kernel skips them too and ends up within 6% of the CUDA one. I think the rest of
that gap is the launch shape. The Triton kernel runs one row per program with 2 warps, while the CUDA kernel
runs one warp per row, 4 rows per block, and keeps the whole row in registers.

## Profiling workflow

Profile the real workload, rank ops by GPU time, figure out whether the top ones are compute or memory
bound, fix one, and profile again. In this block the cuBLAS GEMMs are 76% of GPU time, and I wasn't going to
beat cuBLAS on those. The softmax chain was only 12%, but it was moving three times the DRAM traffic it
needed to, which made it an easy fix. Cutting it from 1.80 ms to 0.49 ms per forward gave an 11% end to end
speedup.
