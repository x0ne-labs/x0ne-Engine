// gpt-oss (GO1): attention with sinks and a sliding window at head_dim 64, MXFP4 experts (OCP MX
// v1.0: E2M1 values, low nibble first, one E8M0 scale per block of 32), bias additions, the
// clamped SwiGLU. Gates in refs/thresholds.json (go1.*), tests in crates/runtime/tests/go1_kernels.rs.
//
// The head size is a template parameter instantiated at 64 under its own symbol names, in the
// same cubin as the head_dim 128 kernels: the loader, the kernel set hash and the head_dim 128
// SASS stay as they are, and the loops still unroll on a compile-time size.
#include "x0ne_kernels.h"

#define GO_WARPS 8

// ---- attention with sinks ----------------------------------------------------------------

// One q head of one query at absolute position ctx - 1, over keys [start, ctx), start =
// ctx - window when window is non-zero and smaller than ctx (the query's own key included, as
// transformers keeps kv_idx > q_idx - window). Block 256: warp w scores keys start + w*32 +
// lane (+256 per step), then accumulates p_j * v_j with HD / 32 dims per lane. The sink is one
// more logit in the softmax with no value row: it joins the maximum and the sum at the merge.
// Same code for the decode and every prefill row, so a prefill row equals the decode at its
// position bit for bit. RING: position p is row p % ring of the cache (a sliding layer's ring); the
// keys, their order and every operation are those of the flat cache, so the two give the same bits.
template <uint32_t HD, bool RING>
__device__ __forceinline__ void attention_sinks_row(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                                    const bf16* __restrict__ v_cache, float sink,
                                                    bf16* __restrict__ out, uint32_t ctx, uint32_t kh,
                                                    uint32_t kv_heads, uint32_t window, float scale,
                                                    uint32_t ring) {
    static_assert(HD % 32 == 0 && HD <= 256, "lanes hold HD / 32 dims");
    constexpr uint32_t PER = HD / 32;
    __shared__ float qs[HD];
    __shared__ float wm[GO_WARPS], wl[GO_WARPS];
    __shared__ float wacc[GO_WARPS][HD];
    const uint32_t kv_dim = kv_heads * HD;
    const uint32_t start = (window != 0u && ctx > window) ? ctx - window : 0u;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < HD) qs[threadIdx.x] = bf2f(q[threadIdx.x]) * scale;
    __syncthreads();

    float m = -INFINITY, l = 0.f;
    float acc[PER];
#pragma unroll
    for (uint32_t d = 0; d < PER; ++d) acc[d] = 0.f;
    for (uint32_t base = start + warp * 32; base < ctx; base += GO_WARPS * 32) {
        const uint32_t p = base + lane;
        float s = -INFINITY;
        if (p < ctx) {
            const uint32_t row = RING ? p % ring : p;
            const uint4* kr = reinterpret_cast<const uint4*>(k_cache + (size_t)row * kv_dim + kh * HD);
            float dot = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) dot += qs[c * 8 + j] * bf2f(e[j]);
            }
            s = dot;
        }
        // Lane 0 always holds a key (base < ctx), so mn is finite.
        const float mn = fmaxf(m, warp_max(s));
        const float pr = p < ctx ? expf(s - mn) : 0.f;
        const float alpha = expf(m - mn);
        l = l * alpha + warp_sum(pr);
#pragma unroll
        for (uint32_t d = 0; d < PER; ++d) acc[d] *= alpha;
        const uint32_t n = min(32u, ctx - base);
#pragma unroll 4
        for (uint32_t j = 0; j < n; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            const uint32_t row = RING ? (base + j) % ring : base + j;
            const bf16* vr = v_cache + (size_t)row * kv_dim + kh * HD + lane * PER;
#pragma unroll
            for (uint32_t d = 0; d < PER; ++d) acc[d] += pj * bf2f(vr[d]);
        }
        m = mn;
    }

    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
#pragma unroll
    for (uint32_t d = 0; d < PER; ++d) wacc[warp][lane * PER + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < HD) {
        // A warp with no key keeps m = -inf, l = 0, o = 0: exp(-inf - M) = 0 removes it. The
        // sink is finite, so M is; the largest logit adds exp(0), so L >= 1 (inv_l's domain).
        float M = sink;
#pragma unroll
        for (uint32_t w = 0; w < GO_WARPS; ++w) M = fmaxf(M, wm[w]);
        float L = expf(sink - M), O = 0.f;
#pragma unroll
        for (uint32_t w = 0; w < GO_WARPS; ++w) {
            const float a = expf(wm[w] - M);
            L += wl[w] * a;
            O += wacc[w][threadIdx.x] * a;
        }
        out[threadIdx.x] = f2bf(div_l(O, L, inv_l(L)));
    }
}

// Decode: query at pos[0] over keys up to pos[0] (capped by max_ctx), window 0 = every key.
// grid (q_heads), block 256. Cache per layer: K and V each [max_ctx][kv_heads][64] bf16;
// q head h reads kv head h / (q_heads / kv_heads); sinks [q_heads] bf16.
extern "C" __global__ void x0ne_attention_sinks_decode_hd64_bf16(const bf16* __restrict__ q,
                                                                 const bf16* __restrict__ k_cache,
                                                                 const bf16* __restrict__ v_cache,
                                                                 const bf16* __restrict__ sinks, bf16* __restrict__ out,
                                                                 const uint32_t* __restrict__ pos, uint32_t q_heads,
                                                                 uint32_t kv_heads, uint32_t max_ctx, uint32_t window,
                                                                 float scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t ctx = min(pos[0] + 1u, max_ctx);
    attention_sinks_row<64, false>(q + (size_t)h * 64, k_cache, v_cache, bf2f(sinks[h]), out + (size_t)h * 64, ctx,
                                   h / (q_heads / kv_heads), kv_heads, window, scale, 0u);
}

// Prefill: row r of q [rows][q_heads][64] is the query at pos0[0] + r, its keys already in the
// cache. grid (q_heads, rows), block 256. out [rows][q_heads][64].
extern "C" __global__ void x0ne_attention_sinks_prefill_hd64_bf16(const bf16* __restrict__ q,
                                                                  const bf16* __restrict__ k_cache,
                                                                  const bf16* __restrict__ v_cache,
                                                                  const bf16* __restrict__ sinks,
                                                                  bf16* __restrict__ out,
                                                                  const uint32_t* __restrict__ pos0, uint32_t rows,
                                                                  uint32_t q_heads, uint32_t kv_heads,
                                                                  uint32_t max_ctx, uint32_t window, float scale) {
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t ctx = min(pos0[0] + r + 1u, max_ctx);
    const size_t at = ((size_t)r * q_heads + h) * 64;
    attention_sinks_row<64, false>(q + at, k_cache, v_cache, bf2f(sinks[h]), out + at, ctx,
                                   h / (q_heads / kv_heads), kv_heads, window, scale, 0u);
}

// Ring decode (a sliding layer): the query at pos[0], keys [pos[0] + 1 - window, pos[0]] at rows
// p % ring of K and V [ring][kv_heads][64]. No cap on the position. The host keeps
// 0 < window <= ring. grid (q_heads), block 256.
extern "C" __global__ void x0ne_attention_sinks_ring_decode_hd64_bf16(const bf16* __restrict__ q,
                                                                      const bf16* __restrict__ k_cache,
                                                                      const bf16* __restrict__ v_cache,
                                                                      const bf16* __restrict__ sinks,
                                                                      bf16* __restrict__ out,
                                                                      const uint32_t* __restrict__ pos,
                                                                      uint32_t q_heads, uint32_t kv_heads,
                                                                      uint32_t ring, uint32_t window, float scale) {
    const uint32_t h = blockIdx.x;
    attention_sinks_row<64, true>(q + (size_t)h * 64, k_cache, v_cache, bf2f(sinks[h]), out + (size_t)h * 64,
                                  pos[0] + 1u, h / (q_heads / kv_heads), kv_heads, window, scale, ring);
}

// Ring prefill: row r of q [rows][q_heads][64] is the query at pos0[0] + r, the K/V of the chunk
// already written into the ring. The host keeps window + rows - 1 <= ring, so no key a row reads
// was overwritten by a later row of the chunk. grid (q_heads, rows), block 256.
extern "C" __global__ void x0ne_attention_sinks_ring_prefill_hd64_bf16(const bf16* __restrict__ q,
                                                                       const bf16* __restrict__ k_cache,
                                                                       const bf16* __restrict__ v_cache,
                                                                       const bf16* __restrict__ sinks,
                                                                       bf16* __restrict__ out,
                                                                       const uint32_t* __restrict__ pos0,
                                                                       uint32_t rows, uint32_t q_heads,
                                                                       uint32_t kv_heads, uint32_t ring,
                                                                       uint32_t window, float scale) {
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    if (r >= rows) return;
    const size_t at = ((size_t)r * q_heads + h) * 64;
    attention_sinks_row<64, true>(q + at, k_cache, v_cache, bf2f(sinks[h]), out + at, pos0[0] + r + 1u,
                                  h / (q_heads / kv_heads), kv_heads, window, scale, ring);
}

// ---- MXFP4 ------------------------------------------------------------------------------

// E2M1: sign bit 3, exponent bits 1-2 (bias 1), mantissa bit 0. 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t e = (nib >> 1) & 3u, m = nib & 1u;
    const float mag = e == 0u ? 0.5f * (float)m : (1.f + 0.5f * (float)m) * (float)(1u << (e - 1u));
    return (nib & 8u) ? -mag : mag;
}

// E8M0: 2^(s - 127), 0xFF is NaN. 2^-127 is the f32 subnormal 1 << 22.
__device__ __forceinline__ float e8m0(uint32_t s) {
    return s == 0xFFu ? __int_as_float(0x7fc00000) : __int_as_float(s == 0u ? (1 << 22) : (int)(s << 23));
}

// grid (ceil(n_blocks * 16 / 256)), block 256: one byte per thread, two values. out [n_blocks * 32].
// Every finite product is exact in f32 and in bf16; a 0xFF scale writes NaN.
extern "C" __global__ void x0ne_mxfp4_dequant_bf16(const uint8_t* __restrict__ blocks,
                                                   const uint8_t* __restrict__ scales, bf16* __restrict__ out,
                                                   uint32_t n_blocks) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks * 16u) return;
    const uint32_t byte = blocks[i];
    const float s = e8m0(scales[i / 16u]);
    out[2 * (size_t)i] = f2bf(e2m1(byte & 0xFu) * s);
    out[2 * (size_t)i + 1] = f2bf(e2m1(byte >> 4) * s);
}

__device__ __forceinline__ void go_put(bf16* p, float v) { *p = f2bf(v); }
__device__ __forceinline__ void go_put(float* p, float v) { *p = v; }

// The E2M1 values of the 16 nibbles, e2m1(n) itself (nibble 8 is -0), in shared memory: a block's
// products read their values from it instead of computing each one. The same floats, so the same
// products and the same bits, in fewer instructions and with no branch on a weight; 16 words in
// 16 banks, so lanes reading different entries never wait on each other. Every thread of the block
// passes the barrier: call it before any return.
__device__ __forceinline__ void e2m1_table(float* t) {
    if (threadIdx.x < 16) t[threadIdx.x] = e2m1(threadIdx.x);
    __syncthreads();
}

// The E2M1 value at byte offset `off` of the table (an entry is 4 bytes): one shared load.
__device__ __forceinline__ float e2m1_load(const float* t, uint32_t off) {
    return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(t) + off);
}

// The dot of one MXFP4 block (16 bytes, 32 values) with 32 bf16 of x, before its scale: f32
// fused multiply-adds in value order (value 8c + k is nibble k of word c, low nibble first), each
// E2M1 value read from the table `t`, each x the bf16's bits in the upper half of an f32 (what
// bf2f does). Products by the scale, a power of two, are then exact. Per word of 8 nibbles, `lo`
// holds the table offsets of the even nibbles in its 4 bytes and `hi` those of the odd ones.
__device__ __forceinline__ float mxfp4_block_dot(uint4 b, const bf16* __restrict__ x, const float* t) {
    const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float part = 0.f;
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
        const uint4 u = xv[c];
        const uint32_t xw[4] = {u.x, u.y, u.z, u.w};
        const uint32_t lo = (bw[c] << 2) & 0x3C3C3C3Cu, hi = (bw[c] >> 2) & 0x3C3C3C3Cu;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            part = fmaf(e2m1_load(t, __byte_perm(lo, 0u, 0x4440u | i)), __uint_as_float(xw[i] << 16), part);
            part = fmaf(e2m1_load(t, __byte_perm(hi, 0u, 0x4440u | i)), __uint_as_float(xw[i] & 0xFFFF0000u), part);
        }
    }
    return part;
}

// One output row per warp: row r of expert ids[slot] (blocks [experts][rows][cols / 32][16],
// scales [experts][rows][cols / 32], bias [experts][rows] bf16) against the slot's input
// x + (slot / x_group) * x_stride. Lane g takes blocks g, g + 32, ...: per block a dot, times its
// scale, into the lane's f32 sum; then a fixed-order warp sum, plus the bias in f32, one store.
// cols % 32 == 0, 16-byte aligned blocks and x, x_stride % 8 == 0. An id >= experts writes NaN.
template <typename Out>
__device__ __forceinline__ void moe_gemv_mxfp4_row(const uint8_t* __restrict__ blocks,
                                                   const uint8_t* __restrict__ scales,
                                                   const bf16* __restrict__ bias, const uint32_t* __restrict__ ids,
                                                   const bf16* __restrict__ x, Out* __restrict__ y, uint32_t rows,
                                                   uint32_t cols, uint32_t experts, uint32_t x_group,
                                                   uint32_t x_stride) {
    __shared__ float t[16];
    e2m1_table(t);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t slot = blockIdx.y;
    if (r >= rows) return;
    const uint32_t e = ids[slot];
    Out* out = y + (size_t)slot * rows + r;
    if (e >= experts) {
        if (lane == 0) go_put(out, __int_as_float(0x7fc00000));
        return;
    }
    const uint32_t G = cols / 32;
    const size_t row = (size_t)e * rows + r;
    const uint4* br = reinterpret_cast<const uint4*>(blocks + row * G * 16);
    const uint8_t* sr = scales + row * G;
    const bf16* xr = x + (size_t)(slot / x_group) * x_stride;
    float acc = 0.f;
    for (uint32_t g = lane; g < G; g += 32) acc = fmaf(mxfp4_block_dot(br[g], xr + g * 32, t), e8m0(sr[g]), acc);
    acc = warp_sum(acc);
    if (lane == 0) go_put(out, acc + bf2f(bias[row]));
}

// grid (ceil(rows / 8), slots), block 256. y [slots][rows] bf16.
extern "C" __global__ void x0ne_moe_gemv_mxfp4_bf16(const uint8_t* __restrict__ blocks,
                                                    const uint8_t* __restrict__ scales, const bf16* __restrict__ bias,
                                                    const uint32_t* __restrict__ ids, const bf16* __restrict__ x,
                                                    bf16* __restrict__ y, uint32_t rows, uint32_t cols,
                                                    uint32_t experts, uint32_t x_group, uint32_t x_stride) {
    moe_gemv_mxfp4_row<bf16>(blocks, scales, bias, ids, x, y, rows, cols, experts, x_group, x_stride);
}

// grid (ceil(rows / 8), slots), block 256. y [slots][rows] f32 (gate_up before the SwiGLU, down
// before the combination).
extern "C" __global__ void x0ne_moe_gemv_mxfp4_f32(const uint8_t* __restrict__ blocks,
                                                   const uint8_t* __restrict__ scales, const bf16* __restrict__ bias,
                                                   const uint32_t* __restrict__ ids, const bf16* __restrict__ x,
                                                   float* __restrict__ y, uint32_t rows, uint32_t cols,
                                                   uint32_t experts, uint32_t x_group, uint32_t x_stride) {
    moe_gemv_mxfp4_row<float>(blocks, scales, bias, ids, x, y, rows, cols, experts, x_group, x_stride);
}

#define GO_GEMM_TOKENS 8

// Prefill: x [n][cols] bf16 through expert expert[0], y [n][rows] f32. grid (ceil(rows / 8),
// ceil(n / 8)), block 256: warp = one row r, 8 tokens; each block of weights is loaded once for
// the 8. Per token the operations are the GEMV's, in its order, so y equals
// x0ne_moe_gemv_mxfp4_f32 bit for bit. An expert >= experts writes NaN.
extern "C" __global__ void x0ne_gemm_mxfp4_f32(const uint8_t* __restrict__ blocks, const uint8_t* __restrict__ scales,
                                               const bf16* __restrict__ bias, const uint32_t* __restrict__ expert,
                                               const bf16* __restrict__ x, float* __restrict__ y, uint32_t n,
                                               uint32_t rows, uint32_t cols, uint32_t experts) {
    __shared__ float t[16];
    e2m1_table(t);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t t0 = blockIdx.y * GO_GEMM_TOKENS;
    if (r >= rows) return;
    const uint32_t e = expert[0];
    if (e >= experts) {
        if (lane < GO_GEMM_TOKENS && t0 + lane < n) y[(size_t)(t0 + lane) * rows + r] = __int_as_float(0x7fc00000);
        return;
    }
    const uint32_t G = cols / 32;
    const size_t row = (size_t)e * rows + r;
    const uint4* br = reinterpret_cast<const uint4*>(blocks + row * G * 16);
    const uint8_t* sr = scales + row * G;
    float acc[GO_GEMM_TOKENS];
#pragma unroll
    for (uint32_t i = 0; i < GO_GEMM_TOKENS; ++i) acc[i] = 0.f;
    for (uint32_t g = lane; g < G; g += 32) {
        const uint4 b = br[g];
        const float s = e8m0(sr[g]);
#pragma unroll
        for (uint32_t i = 0; i < GO_GEMM_TOKENS; ++i) {
            if (t0 + i < n) acc[i] = fmaf(mxfp4_block_dot(b, x + (size_t)(t0 + i) * cols + g * 32, t), s, acc[i]);
        }
    }
    const float b = bf2f(bias[row]);
#pragma unroll
    for (uint32_t i = 0; i < GO_GEMM_TOKENS; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && t0 + i < n) y[(size_t)(t0 + i) * rows + r] = v + b;
    }
}

// ---- MXFP4 expert products on tensor cores ------------------------------------------------

// One kernel for every token count, the decode's one included (refs/thresholds.json, kernel_mxfp4_mma, whose
// "order" is the contract). mma.sync m16n8k16, BF16 operands, f32 accumulators: A = 16 tokens of x, B = the E2M1
// values of 8 weight rows as exact BF16, their E8M0 scale applied after each block's dot, as the GEMV does.
// mma_bf16 is attention.cu's.
#define GOM_WARPS 8
#define GOM_TILES 4
#define GOM_ROWS (GOM_WARPS * 8)
#define GOM_TOKENS (GOM_TILES * 16)

// The B fragment of one k16 step for weight row g of an n8 tile: byte 0 of w holds the E2M1 values at k 2t and
// 2t + 1, byte 1 those at 2t + 8 and 2t + 9, low nibble first. Each value becomes its exact BF16 (0, 0.5, 1,
// 1.5, 2, 3, 4, 6: high and low bytes picked from two tables by the magnitude), its sign moved to bit 15.
__device__ __forceinline__ void gom_bfrag(uint32_t w, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = w & 0x7777u;
    const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
    const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    b0 = __byte_perm(lo, hi, 0x5140u) | ((w & 0x08u) << 12) | ((w & 0x80u) << 24);
    b1 = __byte_perm(lo, hi, 0x7362u) | ((w & 0x0800u) << 4) | ((w & 0x8000u) << 16);
}

// Slot s = blockIdx.y / tiles takes expert ids[s] and n tokens, x rows (s / x_group) * n + t, y rows s * n + t
// ([.][rows] f32). Block: 8 warps, warp w the 8 weight rows r0 = blockIdx.x * 64 + 8w ..., and the 4 tiles of
// 16 tokens from tok0 = (blockIdx.y % tiles) * 64; a tile without a token is skipped (warp-uniform). Lane
// (g = lane / 4, t = lane % 4) loads the B values of row r0 + g and accumulates the outputs of rows r0 + 2t and
// r0 + 2t + 1 for tokens g and g + 8 of each tile. Per block j of 32 values, in increasing j: p = the mma of
// values 16..31 on the mma of values 0..15 from zero, then acc = fma(p, 2^(scale - 127), acc), acc from +0;
// at the end acc + bias in f32, one store. A token's operations do not depend on n or on the other tokens of
// its tile (step P0: one row of an mma is the same alone and in a tile). An id >= experts writes NaN.
// grid (ceil(rows / 64), slots x ceil(n / 64)), block 256. cols % 32 == 0, 16-byte aligned blocks.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_moe_mma_mxfp4_f32(const uint8_t* __restrict__ blocks, const uint8_t* __restrict__ scales,
                           const bf16* __restrict__ bias, const uint32_t* __restrict__ ids, const bf16* __restrict__ x,
                           float* __restrict__ y, uint32_t rows, uint32_t cols, uint32_t experts, uint32_t x_group,
                           uint32_t n) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t tiles = (n + GOM_TOKENS - 1) / GOM_TOKENS;
    const uint32_t slot = blockIdx.y / tiles, tok0 = (blockIdx.y % tiles) * GOM_TOKENS;
    const uint32_t r0 = blockIdx.x * GOM_ROWS + warp * 8;
    if (r0 >= rows) return;  // warp-uniform; the kernel has no block barrier
    const uint32_t live = min((uint32_t)GOM_TILES, (n - tok0 + 15) / 16);
    const uint32_t ra = r0 + 2 * t, rb = ra + 1;
    const bool sa_ok = ra < rows, sb_ok = rb < rows;
    float* ys = y + (size_t)slot * n * rows;
    const uint32_t e = ids[slot];
    if (e >= experts) {
        const float nan = __int_as_float(0x7fc00000);
#pragma unroll
        for (uint32_t i = 0; i < GOM_TILES; ++i) {
#pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t tok = tok0 + 16 * i + g + 8 * h;
                if (i < live && tok < n) {
                    if (sa_ok) ys[(size_t)tok * rows + ra] = nan;
                    if (sb_ok) ys[(size_t)tok * rows + rb] = nan;
                }
            }
        }
        return;
    }
    const uint32_t G = cols / 32;
    const size_t erow = (size_t)e * rows;
    const bool vw = r0 + g < rows;
    const uint4* bw = reinterpret_cast<const uint4*>(blocks + (erow + (vw ? r0 + g : 0u)) * G * 16);
    const uint8_t* sa = scales + (erow + (sa_ok ? ra : r0)) * G;
    const uint8_t* sb = scales + (erow + (sb_ok ? rb : r0)) * G;
    const bf16* xs = x + (size_t)(slot / x_group) * n * cols;
    const uint32_t* xa[GOM_TILES];
    const uint32_t* xb[GOM_TILES];
    bool va[GOM_TILES], vb[GOM_TILES];
#pragma unroll
    for (uint32_t i = 0; i < GOM_TILES; ++i) {
        const uint32_t ta = tok0 + 16 * i + g, tb = ta + 8;
        va[i] = ta < n;
        vb[i] = tb < n;
        xa[i] = reinterpret_cast<const uint32_t*>(xs + (size_t)(va[i] ? ta : 0u) * cols);
        xb[i] = reinterpret_cast<const uint32_t*>(xs + (size_t)(vb[i] ? tb : 0u) * cols);
    }
    float acc[GOM_TILES][4];
#pragma unroll
    for (uint32_t i = 0; i < GOM_TILES; ++i) {
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) acc[i][c] = 0.f;
    }
    // Byte t of the block's words x and y (z and w): the values of k 2t, 2t + 1 and 2t + 8, 2t + 9 of step 0 (1).
    const uint32_t pick = t | ((t + 4u) << 4);
    for (uint32_t j = 0; j < G; ++j) {
        const uint4 u = vw ? __ldg(bw + j) : make_uint4(0u, 0u, 0u, 0u);
        const float s0 = e8m0(__ldg(sa + j)), s1 = e8m0(__ldg(sb + j));
        uint32_t b[2][2];
        gom_bfrag(__byte_perm(u.x, u.y, pick), b[0][0], b[0][1]);
        gom_bfrag(__byte_perm(u.z, u.w, pick), b[1][0], b[1][1]);
#pragma unroll
        for (uint32_t i = 0; i < GOM_TILES; ++i) {
            if (i >= live) continue;  // warp-uniform
            float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (uint32_t s = 0; s < 2; ++s) {
                // The 32-bit word of x at value k0 + 2t, k0 = 32 j + 16 s.
                const uint32_t wd = j * 16 + s * 8 + t;
                uint32_t a[4];
                a[0] = va[i] ? __ldg(xa[i] + wd) : 0u;
                a[1] = vb[i] ? __ldg(xb[i] + wd) : 0u;
                a[2] = va[i] ? __ldg(xa[i] + wd + 4) : 0u;
                a[3] = vb[i] ? __ldg(xb[i] + wd + 4) : 0u;
                mma_bf16(p, a, b[s][0], b[s][1]);
            }
            acc[i][0] = fmaf(p[0], s0, acc[i][0]);
            acc[i][1] = fmaf(p[1], s1, acc[i][1]);
            acc[i][2] = fmaf(p[2], s0, acc[i][2]);
            acc[i][3] = fmaf(p[3], s1, acc[i][3]);
        }
    }
    const float ba = sa_ok ? bf2f(bias[erow + ra]) : 0.f, bb = sb_ok ? bf2f(bias[erow + rb]) : 0.f;
#pragma unroll
    for (uint32_t i = 0; i < GOM_TILES; ++i) {
        if (i >= live) continue;
        const uint32_t ta = tok0 + 16 * i + g, tb = ta + 8;
        if (va[i]) {
            if (sa_ok) ys[(size_t)ta * rows + ra] = acc[i][0] + ba;
            if (sb_ok) ys[(size_t)ta * rows + rb] = acc[i][1] + bb;
        }
        if (vb[i]) {
            if (sa_ok) ys[(size_t)tb * rows + ra] = acc[i][2] + ba;
            if (sb_ok) ys[(size_t)tb * rows + rb] = acc[i][3] + bb;
        }
    }
}

// ---- SwiGLU and bias ----------------------------------------------------------------------

// gate_up [rows][inter][2] f32 (gate at 2j, up at 2j + 1), out [rows][inter] bf16:
// g = min(gate, limit), u = clamp(up, -limit, limit), out = g sigmoid(alpha g) (u + 1).
// The comparisons keep a NaN, as torch's clamp does. grid (ceil(inter / 256), rows), block 256.
extern "C" __global__ void x0ne_swiglu_clamped_bf16(const float* __restrict__ gate_up, bf16* __restrict__ out,
                                                    uint32_t inter, float alpha, float limit) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= inter) return;
    const float2 p = reinterpret_cast<const float2*>(gate_up)[(size_t)r * inter + i];
    const float g = p.x > limit ? limit : p.x;
    const float u = p.y > limit ? limit : (p.y < -limit ? -limit : p.y);
    const float sg = 1.f / (1.f + expf(-alpha * g));
    out[(size_t)r * inter + i] = f2bf(g * sg * (u + 1.f));
}

// out[r][i] = bf16(y[r][i] + bias[i]): the f32 output of a projection, its bias added in f32,
// one rounding. grid (ceil(n / 256), rows), block 256.
extern "C" __global__ void x0ne_bias_add_bf16(const float* __restrict__ y, const bf16* __restrict__ bias,
                                              bf16* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    const size_t at = (size_t)r * n + i;
    out[at] = f2bf(y[at] + bf2f(bias[i]));
}

// y[r][i] += bias[i] in f32 (the router's logits). grid (ceil(n / 256), rows), block 256.
extern "C" __global__ void x0ne_bias_add_f32(float* __restrict__ y, const bf16* __restrict__ bias, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    y[(size_t)r * n + i] += bf2f(bias[i]);
}

// ---- GO2: K/V write at head_dim 64 --------------------------------------------------------

// x0ne_rope_kv_write_bf16 (rope.cu) at head_dim HD: no q/k norm, rotate-half RoPE on YaRN's
// frequencies with cos and sin times attention_factor, q times q_scale of its position block.
// Kept apart from rope.cu so that the head_dim 128 kernels and their SASS stay as they are.
// grid (q_heads + kv_heads, rows), block HD / 2: thread i owns the pair (i, i + HD / 2).
template <uint32_t HD, bool RING>
__device__ __forceinline__ void go_rope_kv_write(const bf16* __restrict__ qkv, const float* __restrict__ inv_freq,
                                                 const float* __restrict__ q_scale, bf16* __restrict__ q_out,
                                                 bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                 const uint32_t* __restrict__ pos0, uint32_t q_heads,
                                                 uint32_t kv_heads, uint32_t max_ctx, uint32_t scale_period,
                                                 uint32_t scale_blocks, float attention_factor) {
    constexpr uint32_t HALF = HD / 2;
    const uint32_t head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    if (i >= HALF) return;
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD, qkv_dim = q_dim + 2 * kv_dim;
    const uint32_t pos = pos0[0] + row;
    const bool is_q = head < q_heads;
    const uint32_t kh = is_q ? 0 : head - q_heads;
    const bf16* src = qkv + (size_t)row * qkv_dim + (is_q ? head * HD : q_dim + kh * HD);

    const float a = bf2f(src[i]), b = bf2f(src[i + HALF]);
    float s, c;
    sincosf((float)pos * inv_freq[i], &s, &c);
    s *= attention_factor;
    c *= attention_factor;
    const float ra = a * c - b * s;
    const float rb = b * c + a * s;

    if (is_q) {
        const float qs = q_scale[min(pos / scale_period, scale_blocks - 1)];
        bf16* d = q_out + (size_t)row * q_dim + head * HD;
        d[i] = f2bf(ra * qs);
        d[i + HALF] = f2bf(rb * qs);
        return;
    }
    // RING: max_ctx is the ring's row count and position pos goes to row pos % max_ctx.
    if (!RING && pos >= max_ctx) return;
    const uint32_t slot = RING ? pos % max_ctx : pos;
    bf16* kd = k_cache + (size_t)slot * kv_dim + kh * HD;
    kd[i] = f2bf(ra);
    kd[i + HALF] = f2bf(rb);
    const bf16* vs = qkv + (size_t)row * qkv_dim + q_dim + kv_dim + kh * HD;
    bf16* vd = v_cache + (size_t)slot * kv_dim + kh * HD;
    vd[i] = vs[i];
    vd[i + HALF] = vs[i + HALF];
}

extern "C" __global__ void x0ne_rope_kv_write_hd64_bf16(const bf16* __restrict__ qkv, const float* __restrict__ inv_freq,
                                                        const float* __restrict__ q_scale, bf16* __restrict__ q_out,
                                                        bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                        const uint32_t* __restrict__ pos0, uint32_t q_heads,
                                                        uint32_t kv_heads, uint32_t max_ctx, uint32_t scale_period,
                                                        uint32_t scale_blocks, float attention_factor) {
    go_rope_kv_write<64, false>(qkv, inv_freq, q_scale, q_out, k_cache, v_cache, pos0, q_heads, kv_heads, max_ctx,
                                scale_period, scale_blocks, attention_factor);
}

// The same K/V write into a ring of `ring` rows (a sliding layer): position pos at row pos % ring.
extern "C" __global__ void x0ne_rope_kv_write_ring_hd64_bf16(const bf16* __restrict__ qkv,
                                                             const float* __restrict__ inv_freq,
                                                             const float* __restrict__ q_scale, bf16* __restrict__ q_out,
                                                             bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                             const uint32_t* __restrict__ pos0, uint32_t q_heads,
                                                             uint32_t kv_heads, uint32_t ring, uint32_t scale_period,
                                                             uint32_t scale_blocks, float attention_factor) {
    go_rope_kv_write<64, true>(qkv, inv_freq, q_scale, q_out, k_cache, v_cache, pos0, q_heads, kv_heads, ring,
                               scale_period, scale_blocks, attention_factor);
}

// ---- GO2: split-K decode attention with sinks ---------------------------------------------

#define GO_SPLIT_WARPS (X0NE_SPLIT_TILE / 32)
#define GO_SPLIT_STATE (64 + 4)

// Blocks of the split kernel per SM: the decode's split count follows them (split_count of the
// engine: SMs times blocks per SM over the q heads), and the decode's bits follow the split
// count. Before the kernel took rows: 96 registers and 5 blocks of 128 threads per SM on sm_120a,
// 98 and 4 on sm_100a and sm_103a, 44 and 10 on sm_90a. The row index takes 98 on sm_120a, which
// would leave 4 blocks there: a launch bound holds 5. The other architectures keep their
// occupancy unbound (tests/go6_kernels.rs reads it on the GPU it runs on).
#if __CUDA_ARCH__ >= 1200
#define GO_SPLIT_BOUNDS __launch_bounds__(X0NE_SPLIT_TILE, 5)
#else
#define GO_SPLIT_BOUNDS
#endif

// The first key of a query whose context is ctx: ctx - window when a window is set and smaller.
__device__ __forceinline__ uint32_t go_window_start(uint32_t ctx, uint32_t window) {
    return (window != 0u && window < ctx) ? ctx - window : 0u;
}

// Row r of `rows` queries (q [rows][q_heads][64]) is the query at pos[0] + r, over keys
// [start, ctx) of its own position (go_window_start). Tiles of 128 keys at absolute positions,
// from the tile of `start`: block (x, y), x = r * q_heads + h, takes tiles t0 + y, t0 + y + P,
// ...; blocks without a tile exit at once. In a tile warp w scores keys tile * 128 + w * 32 +
// lane (keys before start masked to -inf, their values never read), then accumulates p_j * v_j
// with 2 of the 64 dims per lane, as x0ne_attention_decode_split_bf16 does at head_dim 128. State
// per block at state[((r * q_heads + h) * P + y) * GO_SPLIT_STATE]: [0] m, [1] l, [4..67] o, not
// normalised. A row's blocks run the operations of the decode at its position in the same order:
// the decode is the call at one row, and a chunk's row r gives the decode's bits at pos[0] + r
// with the same P. grid (rows * q_heads, P), block 128. The host keeps max_ctx <= GO_MAX_CTX
// (2^32 - 256), so that ctx + TILE_K - 1 here and in the merge stays within u32.
extern "C" __global__ void GO_SPLIT_BOUNDS x0ne_attention_sinks_split_hd64_bf16(const bf16* __restrict__ q,
                                                                const bf16* __restrict__ k_cache,
                                                                const bf16* __restrict__ v_cache,
                                                                float* __restrict__ state,
                                                                const uint32_t* __restrict__ pos, uint32_t rows,
                                                                uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                                uint32_t window, uint32_t splits, float scale) {
    constexpr uint32_t HD = 64, TILE_K = X0NE_SPLIT_TILE, PER = HD / 32;
    __shared__ float qs[HD];
    __shared__ float wm[GO_SPLIT_WARPS], wl[GO_SPLIT_WARPS];
    __shared__ float wacc[GO_SPLIT_WARPS][HD];
    // blockIdx.x = r * q_heads + h is also the index of the query's row of q and of its states.
    const uint32_t r = blockIdx.x / q_heads, h = blockIdx.x - r * q_heads, y = blockIdx.y;
    if (r >= rows) return;  // block-uniform
    const uint32_t kh = h / (q_heads / kv_heads), kv_dim = kv_heads * HD;
    const uint32_t ctx = min(pos[0] + r + 1u, max_ctx);
    const uint32_t start = go_window_start(ctx, window);
    const uint32_t t0 = start / TILE_K, ntiles = (ctx + TILE_K - 1) / TILE_K;
    if (t0 + y >= ntiles) return;  // block-uniform
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < HD) qs[threadIdx.x] = bf2f(q[(size_t)blockIdx.x * HD + threadIdx.x]) * scale;
    __syncthreads();

    float m = -INFINITY, l = 0.f;
    float acc[PER];
#pragma unroll
    for (uint32_t d = 0; d < PER; ++d) acc[d] = 0.f;
    for (uint32_t t = t0 + y; t < ntiles; t += splits) {
        const uint32_t base = t * TILE_K + warp * 32;
        if (base >= ctx || base + 32u <= start) continue;  // warp-uniform
        const uint32_t p = base + lane;
        const bool live = p >= start && p < ctx;
        float s = -INFINITY;
        if (live) {
            const uint4* kr = reinterpret_cast<const uint4*>(k_cache + (size_t)p * kv_dim + kh * HD);
            float dot = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) dot += qs[c * 8 + j] * bf2f(e[j]);
            }
            s = dot;
        }
        // The warp holds at least one live key (the test above), so mn is finite.
        const float mn = fmaxf(m, warp_max(s));
        const float pr = live ? expf(s - mn) : 0.f;
        const float alpha = expf(m - mn);
        l = l * alpha + warp_sum(pr);
#pragma unroll
        for (uint32_t d = 0; d < PER; ++d) acc[d] *= alpha;
        const uint32_t j0 = start > base ? start - base : 0u;
        const uint32_t n = min(32u, ctx - base);
        for (uint32_t j = j0; j < n; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            const bf16* vr = v_cache + (size_t)(base + j) * kv_dim + kh * HD + lane * PER;
#pragma unroll
            for (uint32_t d = 0; d < PER; ++d) acc[d] += pj * bf2f(vr[d]);
        }
        m = mn;
    }

    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
#pragma unroll
    for (uint32_t d = 0; d < PER; ++d) wacc[warp][lane * PER + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < HD) {
        float mx = -INFINITY;
        for (uint32_t w = 0; w < GO_SPLIT_WARPS; ++w) mx = fmaxf(mx, wm[w]);
        float sum = 0.f, a = 0.f;
        for (uint32_t w = 0; w < GO_SPLIT_WARPS; ++w) {
            // As x0ne_attention_decode_split_bf16: a warp with no key is set aside, a NaN kept.
            if (wm[w] == -INFINITY && wl[w] == 0.f) continue;
            const float f = expf(wm[w] - mx);
            sum += wl[w] * f;
            a += wacc[w][threadIdx.x] * f;
        }
        float* st = state + ((size_t)blockIdx.x * splits + y) * GO_SPLIT_STATE;
        st[4 + threadIdx.x] = a;
        if (threadIdx.x == 0) {
            st[0] = mx;
            st[1] = sum;
        }
    }
}

// Merge of the split states of one q head of one row with its sink, thread d owning dim d: slices
// 0..active-1 in that order, active = min(P, tiles from the tile of start) at the row's position
// pos[0] + r; the sink is one more logit with no value: M = max(sink, m_y), L = exp(sink - M) +
// sum l_y exp(m_y - M), O = sum o_y exp(m_y - M); one rounding of O / L (div_l; L >= 1). States
// [rows][q_heads][P], out [rows][q_heads][64]. grid (q_heads, rows), block 64.
extern "C" __global__ void x0ne_attention_sinks_merge_hd64_bf16(const float* __restrict__ state,
                                                                const bf16* __restrict__ sinks, bf16* __restrict__ out,
                                                                const uint32_t* __restrict__ pos, uint32_t rows,
                                                                uint32_t q_heads, uint32_t max_ctx, uint32_t window,
                                                                uint32_t splits) {
    constexpr uint32_t HD = 64, TILE_K = X0NE_SPLIT_TILE;
    const uint32_t h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (d >= HD || r >= rows) return;
    const size_t row = (size_t)r * q_heads + h;
    const uint32_t ctx = min(pos[0] + r + 1u, max_ctx);
    const uint32_t start = go_window_start(ctx, window);
    const uint32_t ntiles = (ctx + TILE_K - 1) / TILE_K, t0 = start / TILE_K;
    const uint32_t active = min(splits, ntiles - t0);
    const float* s = state + row * splits * GO_SPLIT_STATE;
    const float sink = bf2f(sinks[h]);
    float M = sink;
    for (uint32_t y = 0; y < active; ++y) M = fmaxf(M, __ldcg(s + (size_t)y * GO_SPLIT_STATE));
    float L = expf(sink - M), O = 0.f;
    for (uint32_t y = 0; y < active; ++y) {
        const float* st = s + (size_t)y * GO_SPLIT_STATE;
        const float f = expf(__ldcg(st) - M);
        L += __ldcg(st + 1) * f;
        O += __ldcg(st + 4 + d) * f;
    }
    out[row * HD + d] = f2bf(div_l(O, L, inv_l(L)));
}
