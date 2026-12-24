// Mistral Large 3 (DeepSeek V3's MLA): the decode attention in its absorbed form, BF16 in and out,
// f32 inside. Gates in refs/thresholds-ml3.json (kernel_mla), tests in
// crates/runtime/tests/ml3_mla_kernels.rs.
//
// Rows of queries at positions pos0[0] + r, each over the keys 0 ..= its position. The cache holds
// per position the normed latent (kv_lora) then the rotated shared rope key (rope); wkv_b is
// [heads][nope + v][kv_lora] as published. Three kernels:
//   absorb: q_lat[r][h] = Wk_h^T q_nope[r][h], f32;
//   split:  per (block of MLA_HPB heads, split, row), the tiles split, split + splits, ... of
//           MLA_TILE keys staged in shared memory, one warp per head: scores, an online softmax and
//           the weighted latent sum, in f32, into a state (m, l, 2 unused, acc[kv_lora]);
//   merge:  per (head, row), the splits that hold a key in increasing order, the merged latent
//           normalized, then the value half of wkv_b on it, rounded once to BF16.
// Every sum runs in a fixed order (serial per lane, a fixed shuffle tree, splits in order), and the
// keys a split takes depend on the row's key count and the split count only: a row's bits are the
// same in a launch of one row and in a launch of many.
#include "x0ne_kernels.h"

#define MLA_TILE 32
#define MLA_HPB 8
#define MLA_MAX_LORA 512
#define MLA_MAX_ROPE 64
#define MLA_MAX_DIM 256
#define MLA_MAX_SPLITS 256
#define MLA_STATE_HEAD 4

// The sum of v over the warp in a fixed tree, read by every lane from lane 0.
__device__ __forceinline__ float mla_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Grid (heads, rows), block 256.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_absorb_q_f32(const bf16* __restrict__ q, const bf16* __restrict__ wkv_b, float* __restrict__ q_lat,
                          uint32_t heads, uint32_t kv_lora, uint32_t nope, uint32_t rope, uint32_t v) {
    __shared__ float qn[MLA_MAX_DIM];
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    const bf16* qh = q + ((size_t)r * heads + h) * (nope + rope);
    for (uint32_t i = threadIdx.x; i < nope; i += blockDim.x) qn[i] = bf2f(qh[i]);
    __syncthreads();
    const bf16* wk = wkv_b + (size_t)h * (nope + v) * kv_lora;
    float* out = q_lat + ((size_t)r * heads + h) * kv_lora;
    for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float acc = 0.f;
        for (uint32_t n = 0; n < nope; ++n) acc = fmaf(qn[n], bf2f(wk[(size_t)n * kv_lora + c]), acc);
        out[c] = acc;
    }
}

// Grid (ceil(heads / MLA_HPB), splits x rows), block 256 (MLA_HPB warps). Splits past the row's
// last tile write nothing; the merge reads only the splits that hold a key.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_decode_split_f32(const float* __restrict__ q_lat, const bf16* __restrict__ q,
                              const bf16* __restrict__ cache, float* __restrict__ state,
                              const uint32_t* __restrict__ pos0, uint32_t heads, uint32_t kv_lora, uint32_t nope,
                              uint32_t rope, uint32_t max_ctx, uint32_t splits, float scale) {
    __shared__ __align__(16) bf16 tile[MLA_TILE * (MLA_MAX_LORA + MLA_MAX_ROPE)];
    const uint32_t width = kv_lora + rope;
    const uint32_t r = blockIdx.y / splits, y = blockIdx.y % splits;
    const uint32_t n = min(pos0[0] + r + 1u, max_ctx);
    const uint32_t ntiles = (n + MLA_TILE - 1u) / MLA_TILE;
    if (y >= ntiles) return;  // block-uniform
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t h = blockIdx.x * MLA_HPB + warp;
    const bool live = h < heads;
    const uint32_t nl = kv_lora / 32u;
    const size_t hr = (size_t)r * heads + (live ? h : 0u);

    float qa[MLA_MAX_LORA / 32], acc[MLA_MAX_LORA / 32];
#pragma unroll
    for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t) {
        qa[t] = (live && t < nl) ? q_lat[hr * kv_lora + lane + 32u * t] : 0.f;
        acc[t] = 0.f;
    }
    float qp0 = 0.f, qp1 = 0.f;
    if (live) {
        const bf16* qpe = q + hr * (nope + rope) + nope;
        if (lane < rope) qp0 = bf2f(qpe[lane]);
        if (lane + 32u < rope) qp1 = bf2f(qpe[lane + 32u]);
    }

    float m = -INFINITY, l = 0.f;
    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t k0 = t * MLA_TILE, nk = min((uint32_t)MLA_TILE, n - k0);
        __syncthreads();
        // width is even: the tile's rows are whole 32-bit words.
        const uint32_t words = nk * width / 2u;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(cache + (size_t)k0 * width);
        uint32_t* dst = reinterpret_cast<uint32_t*>(tile);
        for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        if (!live) continue;  // warp-uniform; the warp still joins the next staging
        for (uint32_t j = 0; j < nk; ++j) {
            const bf16* row = tile + j * width;
            float d = 0.f;
#pragma unroll
            for (uint32_t t2 = 0; t2 < MLA_MAX_LORA / 32; ++t2)
                if (t2 < nl) d = fmaf(qa[t2], bf2f(row[lane + 32u * t2]), d);
            if (lane < rope) d = fmaf(qp0, bf2f(row[kv_lora + lane]), d);
            if (lane + 32u < rope) d = fmaf(qp1, bf2f(row[kv_lora + lane + 32u]), d);
            const float s = mla_warp_sum(d) * scale;
            const float mn = fmaxf(m, s);
            const float alpha = expf(m - mn);
            const float p = expf(s - mn);
            l = fmaf(l, alpha, p);
#pragma unroll
            for (uint32_t t2 = 0; t2 < MLA_MAX_LORA / 32; ++t2)
                if (t2 < nl) acc[t2] = fmaf(acc[t2], alpha, p * bf2f(row[lane + 32u * t2]));
            m = mn;
        }
    }
    if (!live) return;
    float* st = state + (hr * splits + y) * (MLA_STATE_HEAD + kv_lora);
    if (lane == 0) {
        st[0] = m;
        st[1] = l;
        st[2] = 0.f;
        st[3] = 0.f;
    }
#pragma unroll
    for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t)
        if (t < nl) st[MLA_STATE_HEAD + lane + 32u * t] = acc[t];
}

// Grid (heads, rows), block 256. The splits that hold a key are min(splits, tiles); the one with
// the largest m has l >= 1 (its own maximum adds exp(0)), so the merged sum is at least 1.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_merge_v_bf16(const float* __restrict__ state, const bf16* __restrict__ wkv_b, bf16* __restrict__ out,
                          const uint32_t* __restrict__ pos0, uint32_t heads, uint32_t kv_lora, uint32_t nope,
                          uint32_t v, uint32_t max_ctx, uint32_t splits) {
    __shared__ float ctx[MLA_MAX_LORA];
    __shared__ float fac[MLA_MAX_SPLITS];
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    const uint32_t n = min(pos0[0] + r + 1u, max_ctx);
    const uint32_t used = min(splits, (n + MLA_TILE - 1u) / MLA_TILE);
    const size_t stride = MLA_STATE_HEAD + kv_lora;
    const float* st = state + ((size_t)r * heads + h) * splits * stride;
    float mx = -INFINITY;
    for (uint32_t y = 0; y < used; ++y) mx = fmaxf(mx, st[y * stride]);
    for (uint32_t y = threadIdx.x; y < used; y += blockDim.x) fac[y] = expf(st[y * stride] - mx);
    __syncthreads();
    float sum = 0.f;
    for (uint32_t y = 0; y < used; ++y) sum = fmaf(st[y * stride + 1], fac[y], sum);
    const float inv = inv_l(sum);
    for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float a = 0.f;
        for (uint32_t y = 0; y < used; ++y) a = fmaf(st[y * stride + MLA_STATE_HEAD + c], fac[y], a);
        ctx[c] = div_l(a, sum, inv);
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const bf16* wv = wkv_b + ((size_t)h * (nope + v) + nope) * kv_lora;
    bf16* o = out + ((size_t)r * heads + h) * v;
    for (uint32_t i = warp; i < v; i += blockDim.x / 32u) {
        const bf16* wr = wv + (size_t)i * kv_lora;
        float d = 0.f;
        for (uint32_t c = lane; c < kv_lora; c += 32u) d = fmaf(bf2f(wr[c]), ctx[c], d);
        d = mla_warp_sum(d);
        if (lane == 0) o[i] = f2bf(d);
    }
}
