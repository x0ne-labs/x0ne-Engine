// Shared device helpers. Reductions use a fixed order, so a launch is bit-reproducible.
#pragma once
#include <math.h>
#include <stdint.h>
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;

// Every attention and RoPE kernel is written for this head size (all Qwen3 dense models).
#define X0NE_HEAD_DIM 128

// Split-K decode attention (E3): keys per tile, and floats per partial state (m, l, 2 unused,
// then o[128], so o starts 16-byte aligned).
#define X0NE_SPLIT_TILE 128
#define X0NE_SPLIT_STATE (X0NE_HEAD_DIM + 4)

// Sparse MoE (GM1): largest expert count of the routing kernel, and the index of no expert.
#define X0NE_MOE_MAX_EXPERTS 1024
#define X0NE_MOE_NO_EXPERT 0xFFFFFFFFu

// The blind batch: the slot of a dummy row of the per-row K/V write (it goes to the spare region).
#define X0NE_BLIND_SPARE 0xFFFFFFFFu

// The session batch (session.cu): positions per K/V page (one tile of the split-K decode), the
// page word that names no page, the lane of a row with no request, the word of such a row.
#define X0NE_SESSION_PAGE 128
#define X0NE_SESSION_NO_PAGE 0xFFFFFFFFu
#define X0NE_SESSION_NO_LANE 0xFFFFFFFFu
#define X0NE_SESSION_DUMMY_WORD 0xFFFFFFFEu

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2bf(float x) { return __float2bfloat16_rn(x); }

// The attention kernels normalize their output, O / l, without the `/` operator: an IEEE float
// division compiles to a fast path under a test of its operands (FCHK) and a call to a slow
// subroutine, and __frcp_rn or 1.0f / x to a range test and a call, so the instructions they
// run follow the values. These two helpers are that fast path alone, every time: one MUFU.RCP
// and one Newton step per divisor (inv_l), then a product and one correction per element
// (div_l). On the operands where the division took its fast path the bits are the same.
// The divisor is never one of the slow path's cases: l is a sum of softmax weights after the
// maximum is subtracted, the largest key adds exp(0), so l is at least 1 and at most the
// number of keys, never zero, infinite, NaN or subnormal. The dividend can be one. A zero O
// occurs and gives +0, as the division does for +0; a -0 would give +0 where the division
// gives -0. An infinite O gives NaN where the division gives an infinity, and a subnormal
// quotient may be 1 ulp off.
// tests/attention_sass.rs reads the cubins back.
__device__ __forceinline__ float inv_l(float l) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(l));
    return fmaf(r, fmaf(-l, r, 1.f), r);
}
// o / l, with inv = inv_l(l).
__device__ __forceinline__ float div_l(float o, float l, float inv) {
    const float q = fmaf(o, inv, 0.f);
    return fmaf(inv, fmaf(-l, q, o), q);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    return warp_sum(lane < nw ? sh[lane] : 0.f);
}
