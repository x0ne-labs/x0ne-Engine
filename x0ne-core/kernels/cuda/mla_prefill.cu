// Mistral Large 3 (DeepSeek V3's MLA): the prefill attention, the decode's arithmetic (mla.cu) row by
// row for groups of MLA_PF_ROWS rows. Gates in refs/thresholds-ml3.json (kernel_mla_prefill), tests in
// crates/runtime/tests/ml3_mla_prefill.rs. Included after mla.cu: uses its MLA_* sizes and mla_warp_sum.
//
// A row's output is the decode of its position with the same split count, bit for bit: each of its
// values goes through the operations of mla.cu in the same order (the absorption chain, the lane
// chains of a score and the shuffle tree, the online softmax key after key, tile t in split
// t mod splits, the splits merged in increasing order, the value product, one rounding). No tensor
// cores: an mma sums inside the instruction in an order PTX does not specify. What a group of rows
// shares: the staged tile of keys (8 heads x MLA_PF_ROWS rows, where the decode stages it per row),
// the conversion of a key's latent values, and each head's half of wkv_b in absorb and merge.
#include "x0ne_kernels.h"

#define MLA_PF_ROWS 4

// Grid (heads, ceil(rows / MLA_PF_ROWS)), block 256. q_lat as x0ne_mla_absorb_q_f32 writes it.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_prefill_absorb_q_f32(const bf16* __restrict__ q, const bf16* __restrict__ wkv_b,
                                  float* __restrict__ q_lat, uint32_t heads, uint32_t kv_lora, uint32_t nope,
                                  uint32_t rope, uint32_t v, uint32_t rows) {
    __shared__ float qn[MLA_PF_ROWS][MLA_MAX_DIM];
    const uint32_t h = blockIdx.x, r0 = blockIdx.y * MLA_PF_ROWS;
    const uint32_t nr = min((uint32_t)MLA_PF_ROWS, rows - r0);
    for (uint32_t i = threadIdx.x; i < MLA_PF_ROWS * nope; i += blockDim.x) {
        const uint32_t g = i / nope, n = i % nope;
        qn[g][n] = g < nr ? bf2f(q[((size_t)(r0 + g) * heads + h) * (nope + rope) + n]) : 0.f;
    }
    __syncthreads();
    const bf16* wk = wkv_b + (size_t)h * (nope + v) * kv_lora;
    for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float acc[MLA_PF_ROWS];
#pragma unroll
        for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) acc[g] = 0.f;
        for (uint32_t n = 0; n < nope; ++n) {
            const float w = bf2f(wk[(size_t)n * kv_lora + c]);
#pragma unroll
            for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) acc[g] = fmaf(qn[g][n], w, acc[g]);
        }
#pragma unroll
        for (uint32_t g = 0; g < MLA_PF_ROWS; ++g)
            if (g < nr) q_lat[((size_t)(r0 + g) * heads + h) * kv_lora + c] = acc[g];
    }
}

// One key for one row of one head, the operations of x0ne_mla_decode_split_f32's inner loop: x the
// key's latent values (lane + 32 t), xr0 and xr1 its rope values (lane, lane + 32).
__device__ __forceinline__ void mla_pf_key(const float (&qa)[MLA_MAX_LORA / 32], float (&acc)[MLA_MAX_LORA / 32],
                                           float qp0, float qp1, float& m, float& l,
                                           const float (&x)[MLA_MAX_LORA / 32], float xr0, float xr1,
                                           uint32_t nl, uint32_t rope, uint32_t lane, float scale) {
    float d = 0.f;
#pragma unroll
    for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t)
        if (t < nl) d = fmaf(qa[t], x[t], d);
    if (lane < rope) d = fmaf(qp0, xr0, d);
    if (lane + 32u < rope) d = fmaf(qp1, xr1, d);
    const float s = mla_warp_sum(d) * scale;
    const float mn = fmaxf(m, s);
    const float alpha = expf(m - mn);
    const float p = expf(s - mn);
    l = fmaf(l, alpha, p);
#pragma unroll
    for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t)
        if (t < nl) acc[t] = fmaf(acc[t], alpha, p * x[t]);
    m = mn;
}

// Grid (ceil(heads / MLA_HPB) x ceil(rows / MLA_PF_ROWS), splits), block 256 (MLA_HPB warps): x is
// the block of heads plus ceil(heads / MLA_HPB) times the group of rows. One warp per head carries
// the group's rows; a row past `rows` repeats the last row and is not written. A row's state for
// split y is written when the split holds one of its keys, at the decode's place.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_prefill_split_f32(const float* __restrict__ q_lat, const bf16* __restrict__ q,
                               const bf16* __restrict__ cache, float* __restrict__ state,
                               const uint32_t* __restrict__ pos0, uint32_t heads, uint32_t kv_lora,
                               uint32_t nope, uint32_t rope, uint32_t max_ctx, uint32_t rows, uint32_t splits,
                               float scale) {
    __shared__ __align__(16) bf16 tile[MLA_TILE * (MLA_MAX_LORA + MLA_MAX_ROPE)];
    const uint32_t width = kv_lora + rope;
    const uint32_t hblocks = (heads + MLA_HPB - 1u) / MLA_HPB;
    const uint32_t r0 = blockIdx.x / hblocks * MLA_PF_ROWS, y = blockIdx.y;
    const uint32_t nr = min((uint32_t)MLA_PF_ROWS, rows - r0);
    // Keys of each row, non-decreasing along the group; the last row holds the most.
    uint32_t n[MLA_PF_ROWS];
#pragma unroll
    for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) n[g] = min(pos0[0] + r0 + min(g, nr - 1u) + 1u, max_ctx);
    const uint32_t nmax = n[MLA_PF_ROWS - 1];
    const uint32_t ntiles = (nmax + MLA_TILE - 1u) / MLA_TILE;
    if (y >= ntiles) return;  // block-uniform
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t h = blockIdx.x % hblocks * MLA_HPB + warp;
    const bool live = h < heads;
    const uint32_t nl = kv_lora / 32u;

    float qa[MLA_PF_ROWS][MLA_MAX_LORA / 32], acc[MLA_PF_ROWS][MLA_MAX_LORA / 32];
    float qp0[MLA_PF_ROWS], qp1[MLA_PF_ROWS], m[MLA_PF_ROWS], l[MLA_PF_ROWS];
#pragma unroll
    for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) {
        const size_t hr = (size_t)(r0 + min(g, nr - 1u)) * heads + (live ? h : 0u);
#pragma unroll
        for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t) {
            qa[g][t] = (live && t < nl) ? q_lat[hr * kv_lora + lane + 32u * t] : 0.f;
            acc[g][t] = 0.f;
        }
        qp0[g] = 0.f;
        qp1[g] = 0.f;
        if (live) {
            const bf16* qpe = q + hr * (nope + rope) + nope;
            if (lane < rope) qp0[g] = bf2f(qpe[lane]);
            if (lane + 32u < rope) qp1[g] = bf2f(qpe[lane + 32u]);
        }
        m[g] = -INFINITY;
        l[g] = 0.f;
    }

    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t k0 = t * MLA_TILE, nk = min((uint32_t)MLA_TILE, nmax - k0);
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
            float x[MLA_MAX_LORA / 32];
#pragma unroll
            for (uint32_t t2 = 0; t2 < MLA_MAX_LORA / 32; ++t2) x[t2] = t2 < nl ? bf2f(row[lane + 32u * t2]) : 0.f;
            const float xr0 = lane < rope ? bf2f(row[kv_lora + lane]) : 0.f;
            const float xr1 = lane + 32u < rope ? bf2f(row[kv_lora + lane + 32u]) : 0.f;
            const uint32_t key = k0 + j;
            if (key < n[0]) {
                // Every row of the group holds the key: no branch between the rows' chains.
#pragma unroll
                for (uint32_t g = 0; g < MLA_PF_ROWS; ++g)
                    mla_pf_key(qa[g], acc[g], qp0[g], qp1[g], m[g], l[g], x, xr0, xr1, nl, rope, lane, scale);
            } else {
#pragma unroll
                for (uint32_t g = 0; g < MLA_PF_ROWS; ++g)
                    if (key < n[g])  // warp-uniform
                        mla_pf_key(qa[g], acc[g], qp0[g], qp1[g], m[g], l[g], x, xr0, xr1, nl, rope, lane, scale);
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) {
        if (g >= nr || y >= (n[g] + MLA_TILE - 1u) / MLA_TILE) continue;
        float* st = state + (((size_t)(r0 + g) * heads + h) * splits + y) * (MLA_STATE_HEAD + kv_lora);
        if (lane == 0) {
            st[0] = m[g];
            st[1] = l[g];
            st[2] = 0.f;
            st[3] = 0.f;
        }
#pragma unroll
        for (uint32_t t = 0; t < MLA_MAX_LORA / 32; ++t)
            if (t < nl) st[MLA_STATE_HEAD + lane + 32u * t] = acc[g][t];
    }
}

// Grid (heads, ceil(rows / MLA_PF_ROWS)), block 256. Per row, the merge of x0ne_mla_merge_v_bf16;
// then each value row of wkv_b, read once, against the group's merged latents.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_prefill_merge_v_bf16(const float* __restrict__ state, const bf16* __restrict__ wkv_b,
                                  bf16* __restrict__ out, const uint32_t* __restrict__ pos0, uint32_t heads,
                                  uint32_t kv_lora, uint32_t nope, uint32_t v, uint32_t max_ctx, uint32_t rows,
                                  uint32_t splits) {
    __shared__ float ctx[MLA_PF_ROWS][MLA_MAX_LORA];
    __shared__ float fac[MLA_MAX_SPLITS];
    const uint32_t h = blockIdx.x, r0 = blockIdx.y * MLA_PF_ROWS;
    const uint32_t nr = min((uint32_t)MLA_PF_ROWS, rows - r0);
    const size_t stride = MLA_STATE_HEAD + kv_lora;
    for (uint32_t g = 0; g < nr; ++g) {
        const uint32_t n = min(pos0[0] + r0 + g + 1u, max_ctx);
        const uint32_t used = min(splits, (n + MLA_TILE - 1u) / MLA_TILE);
        const float* st = state + ((size_t)(r0 + g) * heads + h) * splits * stride;
        float mx = -INFINITY;
        for (uint32_t y = 0; y < used; ++y) mx = fmaxf(mx, st[y * stride]);
        __syncthreads();  // the previous row's factors are read no more
        for (uint32_t y = threadIdx.x; y < used; y += blockDim.x) fac[y] = expf(st[y * stride] - mx);
        __syncthreads();
        float sum = 0.f;
        for (uint32_t y = 0; y < used; ++y) sum = fmaf(st[y * stride + 1], fac[y], sum);
        const float inv = inv_l(sum);
        for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
            float a = 0.f;
            for (uint32_t y = 0; y < used; ++y) a = fmaf(st[y * stride + MLA_STATE_HEAD + c], fac[y], a);
            ctx[g][c] = div_l(a, sum, inv);
        }
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const bf16* wv = wkv_b + ((size_t)h * (nope + v) + nope) * kv_lora;
    for (uint32_t i = warp; i < v; i += blockDim.x / 32u) {
        const bf16* wr = wv + (size_t)i * kv_lora;
        float d[MLA_PF_ROWS];
#pragma unroll
        for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) d[g] = 0.f;
        for (uint32_t c = lane; c < kv_lora; c += 32u) {
            const float w = bf2f(wr[c]);
#pragma unroll
            for (uint32_t g = 0; g < MLA_PF_ROWS; ++g)
                if (g < nr) d[g] = fmaf(w, ctx[g][c], d[g]);
        }
#pragma unroll
        for (uint32_t g = 0; g < MLA_PF_ROWS; ++g) {
            if (g >= nr) continue;  // block-uniform
            const float s = mla_warp_sum(d[g]);
            if (lane == 0) out[((size_t)(r0 + g) * heads + h) * v + i] = f2bf(s);
        }
    }
}
