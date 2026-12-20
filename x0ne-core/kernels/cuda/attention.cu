// GQA attention over the KV cache, softmax computed online in f32 (running max and sum).
// Cache layout per layer: K and V each [max_ctx][kv_heads][128] bf16. q head h reads kv head
// h / (q_heads / kv_heads). Scores are q.k * scale; the max is subtracted before every exp.
// The prefill has two kernels: the scalar one (E1, CUDA cores) and the tensor-core one (E4, at
// the end of this file).
#include "x0ne_kernels.h"

#define WARPS 8
#define TILE 32

// Decode: query at pos[0] over keys 0..pos[0]. grid (q_heads), block 256: warp w scores keys
// w*32 + lane (+256 per step), then accumulates p_j * v_j with 4 of the 128 dims per lane.
// The 8 partial softmaxes are merged at the end in shared memory.
extern "C" __global__ void x0ne_attention_decode_bf16(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                                      const bf16* __restrict__ v_cache, bf16* __restrict__ out,
                                                      const uint32_t* __restrict__ pos, uint32_t q_heads,
                                                      uint32_t kv_heads, uint32_t max_ctx, float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM;
    __shared__ float qs[HD];
    __shared__ float wm[WARPS], wl[WARPS];
    __shared__ float wacc[WARPS][HD];
    const uint32_t h = blockIdx.x, kh = h / (q_heads / kv_heads), kv_dim = kv_heads * HD;
    const uint32_t ctx = min(pos[0] + 1u, max_ctx);
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < HD) qs[threadIdx.x] = bf2f(q[(size_t)h * HD + threadIdx.x]) * scale;
    __syncthreads();

    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t base = warp * 32; base < ctx; base += WARPS * 32) {
        const uint32_t p = base + lane;
        float s = -INFINITY;
        if (p < ctx) {
            const uint4* kr = reinterpret_cast<const uint4*>(k_cache + (size_t)p * kv_dim + kh * HD);
            float d = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) d += qs[c * 8 + j] * bf2f(e[j]);
            }
            s = d;
        }
        // Lane 0 always holds a valid key (base < ctx), so mn is finite.
        const float mn = fmaxf(m, warp_max(s));
        const float pr = p < ctx ? expf(s - mn) : 0.f;
        const float alpha = expf(m - mn);
        l = l * alpha + warp_sum(pr);
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] *= alpha;
        const uint32_t n = min(32u, ctx - base);
#pragma unroll 4
        for (uint32_t j = 0; j < n; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            const uint2 vv = *reinterpret_cast<const uint2*>(v_cache + (size_t)(base + j) * kv_dim + kh * HD + lane * 4);
            const bf16* e = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] += pj * bf2f(e[d]);
        }
        m = mn;
    }

    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) wacc[warp][lane * 4 + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < HD) {
        float mx = -INFINITY;
        for (int w = 0; w < WARPS; ++w) mx = fmaxf(mx, wm[w]);
        float sum = 0.f, a = 0.f;
        for (int w = 0; w < WARPS; ++w) {
            if (wm[w] == -INFINITY) continue;  // warp saw no key
            const float f = expf(wm[w] - mx);
            sum += wl[w] * f;
            a += wacc[w][threadIdx.x] * f;
        }
        out[(size_t)h * HD + threadIdx.x] = f2bf(div_l(a, sum, inv_l(sum)));
    }
}

// Prefill: rows at positions pos0[0] + r, causal over the cache (already holding their keys).
// grid (q_heads, ceil(rows / 8)), block 256, warp w owns row blockIdx.y * 8 + w. Keys come in
// tiles of 32 through shared memory; lane j scores key j, then the warp accumulates p_j * v_j.
extern "C" __global__ void x0ne_attention_prefill_bf16(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                                       const bf16* __restrict__ v_cache, bf16* __restrict__ out,
                                                       const uint32_t* __restrict__ pos0, uint32_t rows,
                                                       uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                       float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, KPAD = HD + 2;  // +2: row stride of 65 words, no bank conflict
    __shared__ float qs[WARPS][HD];
    __shared__ __align__(16) bf16 ks[TILE][KPAD];
    __shared__ __align__(16) bf16 vs[TILE][HD];
    const uint32_t h = blockIdx.x, kh = h / (q_heads / kv_heads);
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t p0 = pos0[0];
    const uint32_t r = blockIdx.y * WARPS + warp;
    const bool valid = r < rows;
    const uint32_t rlast = min(blockIdx.y * WARPS + WARPS - 1, rows - 1);
    const uint32_t nk = min(p0 + rlast + 1, max_ctx);
    const uint32_t qlim = valid ? min(p0 + r, max_ctx - 1) : 0;
    if (valid) {
        for (uint32_t d = lane; d < HD; d += 32) qs[warp][d] = bf2f(q[(size_t)r * q_dim + h * HD + d]) * scale;
    }

    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.f, 0.f);
    for (uint32_t t0 = 0; t0 < nk; t0 += TILE) {
        __syncthreads();
        for (uint32_t u = threadIdx.x; u < TILE * HD / 2; u += blockDim.x) {
            const uint32_t kr = u / (HD / 2), c2 = u % (HD / 2), key = t0 + kr;
            __nv_bfloat162 kv = zero2, vv = zero2;
            if (key < nk) {
                kv = reinterpret_cast<const __nv_bfloat162*>(k_cache + (size_t)key * kv_dim + kh * HD)[c2];
                vv = reinterpret_cast<const __nv_bfloat162*>(v_cache + (size_t)key * kv_dim + kh * HD)[c2];
            }
            reinterpret_cast<__nv_bfloat162*>(&ks[kr][0])[c2] = kv;
            reinterpret_cast<__nv_bfloat162*>(&vs[kr][0])[c2] = vv;
        }
        __syncthreads();
        if (!valid || t0 > qlim) continue;  // warp-uniform
        const uint32_t key = t0 + lane;
        float s = -INFINITY;
        if (key <= qlim) {
            float d = 0.f;
            const __nv_bfloat162* kr2 = reinterpret_cast<const __nv_bfloat162*>(&ks[lane][0]);
#pragma unroll 16
            for (uint32_t c = 0; c < HD / 2; ++c) {
                const float2 kf = __bfloat1622float2(kr2[c]);
                d += qs[warp][2 * c] * kf.x + qs[warp][2 * c + 1] * kf.y;
            }
            s = d;
        }
        // Lane 0 holds key t0 <= qlim, so mn is finite.
        const float mn = fmaxf(m, warp_max(s));
        const float pr = key <= qlim ? expf(s - mn) : 0.f;
        const float alpha = expf(m - mn);
        l = l * alpha + warp_sum(pr);
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] *= alpha;
#pragma unroll 8
        for (uint32_t j = 0; j < TILE; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            const uint2 vv = *reinterpret_cast<const uint2*>(&vs[j][lane * 4]);
            const bf16* e = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] += pj * bf2f(e[d]);
        }
        m = mn;
    }
    if (valid) {
        bf16* o = out + (size_t)r * q_dim + h * HD + lane * 4;
        const float inv = inv_l(l);
#pragma unroll
        for (int d = 0; d < 4; ++d) o[d] = f2bf(div_l(acc[d], l, inv));
    }
}

// ---- E3: split-K decode (flash-decoding), iteration 1: one block per (q head, slice) ----

#define SPLIT_WARPS (X0NE_SPLIT_TILE / 32)  // one 32-key chunk of the tile per warp

// Decode, split-K: query at pos[0] over keys 0..pos[0]. grid (q_heads, P), block 128. The keys
// come in tiles of 128 at absolute positions; block (h, y) takes tiles y, y + P, y + 2P, ...
// below ctx, and blocks without a tile exit at once. In a tile, warp w scores keys
// tile * 128 + w * 32 + lane, then accumulates p_j * v_j with 4 of the 128 dims per lane, as
// the E2 kernel does. The 4 warps merge in shared memory and the block writes its state in f32
// at state[(h * P + y) * X0NE_SPLIT_STATE]: [0] the max score m, [1] l = sum exp(s - m),
// [4..131] o = sum exp(s - m) v, not normalised. The result depends on the inputs, ctx and P only.
extern "C" __global__ void x0ne_attention_decode_split_bf16(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                                            const bf16* __restrict__ v_cache, float* __restrict__ state,
                                                            const uint32_t* __restrict__ pos, uint32_t q_heads,
                                                            uint32_t kv_heads, uint32_t max_ctx, uint32_t splits,
                                                            float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, TILE_K = X0NE_SPLIT_TILE;
    __shared__ float qs[HD];
    __shared__ float wm[SPLIT_WARPS], wl[SPLIT_WARPS];
    __shared__ float wacc[SPLIT_WARPS][HD];
    const uint32_t h = blockIdx.x, y = blockIdx.y, kh = h / (q_heads / kv_heads), kv_dim = kv_heads * HD;
    const uint32_t ctx = min(pos[0] + 1u, max_ctx);
    const uint32_t ntiles = (ctx + TILE_K - 1) / TILE_K;
    if (y >= ntiles) return;  // block-uniform
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < HD) qs[threadIdx.x] = bf2f(q[(size_t)h * HD + threadIdx.x]) * scale;
    __syncthreads();

    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t base = t * TILE_K + warp * 32;
        if (base >= ctx) continue;  // warp-uniform: part of the last tile
        const uint32_t p = base + lane;
        float s = -INFINITY;
        if (p < ctx) {
            const uint4* kr = reinterpret_cast<const uint4*>(k_cache + (size_t)p * kv_dim + kh * HD);
            float d = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) d += qs[c * 8 + j] * bf2f(e[j]);
            }
            s = d;
        }
        // Lane 0 holds key base < ctx, so mn is finite.
        const float mn = fmaxf(m, warp_max(s));
        const float pr = p < ctx ? expf(s - mn) : 0.f;
        const float alpha = expf(m - mn);
        l = l * alpha + warp_sum(pr);
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] *= alpha;
        const uint32_t n = min(32u, ctx - base);
#pragma unroll 4
        for (uint32_t j = 0; j < n; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            const uint2 vv = *reinterpret_cast<const uint2*>(v_cache + (size_t)(base + j) * kv_dim + kh * HD + lane * 4);
            const bf16* e = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] += pj * bf2f(e[d]);
        }
        m = mn;
    }

    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) wacc[warp][lane * 4 + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < HD) {
        float mx = -INFINITY;
        for (int w = 0; w < SPLIT_WARPS; ++w) mx = fmaxf(mx, wm[w]);
        float sum = 0.f, a = 0.f;
        for (int w = 0; w < SPLIT_WARPS; ++w) {
            // A warp that saw no key (m = -inf, l = 0) is set aside; one whose scores were all NaN
            // keeps m = -inf (fmaxf drops a NaN) but has l = NaN: kept, so the NaN reaches the output.
            if (wm[w] == -INFINITY && wl[w] == 0.f) continue;
            const float f = expf(wm[w] - mx);
            sum += wl[w] * f;
            a += wacc[w][threadIdx.x] * f;
        }
        float* st = state + ((size_t)h * splits + y) * X0NE_SPLIT_STATE;
        st[4 + threadIdx.x] = a;
        if (threadIdx.x == 0) {
            st[0] = mx;
            st[1] = sum;
        }
    }
}

// Merge of the split-K states of one q head, thread d owning dim d: reads the states of slices
// 0..active-1 in that fixed order (through L2: other blocks wrote them); every active slice saw
// at least one key, so each m is finite. FlashInfer's merge: M = max m_y, f_y = exp(m_y - M),
// l = sum l_y f_y, o = sum o_y f_y; one rounding to bf16, of o / l (div_l).
__device__ __forceinline__ void merge_head(const float* __restrict__ s, bf16* __restrict__ out_h, uint32_t active,
                                           uint32_t d) {
    float mx = -INFINITY;
    for (uint32_t y = 0; y < active; ++y) mx = fmaxf(mx, __ldcg(s + (size_t)y * X0NE_SPLIT_STATE));
    float l = 0.f, o = 0.f;
    for (uint32_t y = 0; y < active; ++y) {
        const float* st = s + (size_t)y * X0NE_SPLIT_STATE;
        const float f = expf(__ldcg(st) - mx);
        l += __ldcg(st + 1) * f;
        o += __ldcg(st + 4 + d) * f;
    }
    out_h[d] = f2bf(div_l(o, l, inv_l(l)));
}

// Merge of the split-K states: grid (q_heads), block 128, active = min(P, ceil(ctx / 128)).
extern "C" __global__ void x0ne_attention_merge_bf16(const float* __restrict__ state, bf16* __restrict__ out,
                                                     const uint32_t* __restrict__ pos, uint32_t max_ctx,
                                                     uint32_t splits) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, TILE_K = X0NE_SPLIT_TILE;
    const uint32_t h = blockIdx.x, d = threadIdx.x;
    const uint32_t ctx = min(pos[0] + 1u, max_ctx);
    const uint32_t active = min(splits, (ctx + TILE_K - 1) / TILE_K);
    if (d < HD) merge_head(state + (size_t)h * splits * X0NE_SPLIT_STATE, out + (size_t)h * HD, active, d);
}

// ---- E3, iteration 2: one block per (kv head, slice), the G q heads of the GQA group together ----

#define SPLIT_KROW (X0NE_HEAD_DIM * 2 + 16)  // bytes per K row in shared memory: 256 + 16 of padding

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, uint32_t src_bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

// Same tiles, slices, state layout and arithmetic as x0ne_attention_decode_split_bf16 (each warp's
// scores, online softmax and V sums are those of the E2 kernel, in the same order), but a block
// serves the G q heads that share kv head blockIdx.x, so each K and V row is read once per kv
// head instead of once per q head. Per 32-key chunk, a warp copies its 32 K rows into shared
// memory with 16-byte cp.async (two whole rows per instruction), issues its 32 V row loads (a
// whole row per instruction, 8 bytes per lane), then each lane scores its key from shared memory.
// grid (kv_heads, P), block 128; writes the states of q heads kh * G .. kh * G + G - 1.
// With counter != 0 (option 7), the last block of a kv head to finish merges the states of its
// G q heads into out, as x0ne_attention_merge_bf16 would (same code, same order, same bits), and
// sets counter[kh] back to 0; with counter == 0, out is unused and the merge kernel follows.
template <int G>
__device__ __forceinline__ void split_group(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                            const bf16* __restrict__ v_cache, float* __restrict__ state,
                                            uint32_t* __restrict__ counter, bf16* __restrict__ out,
                                            const uint32_t* __restrict__ pos, uint32_t kv_heads, uint32_t max_ctx,
                                            uint32_t splits, float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, TILE_K = X0NE_SPLIT_TILE;
    // The K rows of each warp during the tile loop, then the warps' V sums (wacc) for the merge.
    constexpr uint32_t KBYTES = SPLIT_WARPS * 32 * SPLIT_KROW, ABYTES = SPLIT_WARPS * G * HD * 4;
    __shared__ __align__(16) unsigned char smem[KBYTES > ABYTES ? KBYTES : ABYTES];
    __shared__ __align__(16) float qs[G][HD];
    __shared__ float wm[SPLIT_WARPS][G], wl[SPLIT_WARPS][G];
    float(*wacc)[G][HD] = reinterpret_cast<float(*)[G][HD]>(smem);
    const uint32_t kh = blockIdx.x, y = blockIdx.y, kv_dim = kv_heads * HD;
    const uint32_t ctx = min(pos[0] + 1u, max_ctx);
    const uint32_t ntiles = (ctx + TILE_K - 1) / TILE_K;
    if (y >= ntiles) return;  // block-uniform
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (uint32_t i = threadIdx.x; i < G * HD; i += blockDim.x)
        qs[i / HD][i % HD] = bf2f(q[(size_t)kh * G * HD + i]) * scale;
    __syncthreads();

    unsigned char* kw = smem + warp * 32 * SPLIT_KROW;
    float m[G], l[G], acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[g][d] = 0.f;
    }
    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t base = t * TILE_K + warp * 32;
        if (base >= ctx) continue;  // warp-uniform: part of the last tile
        const uint32_t n = min(32u, ctx - base);
        // K rows base + r, r = 2 i + lane / 16, 16 bytes at (lane % 16) * 16; rows past ctx are
        // zero-filled (no global read).
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t r = 2 * i + (lane >> 4), col = (lane & 15) * 16;
            const bool in = r < n;
            const bf16* src = k_cache + (size_t)(base + (in ? r : 0)) * kv_dim + kh * HD;
            cp_async16(kw + r * SPLIT_KROW + col, reinterpret_cast<const unsigned char*>(src) + col, in ? 16u : 0u);
        }
        // V rows base + j: a whole row per load, dims lane * 4 .. lane * 4 + 3.
        uint2 vv[32];
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j)
            vv[j] = j < n ? *reinterpret_cast<const uint2*>(v_cache + (size_t)(base + j) * kv_dim + kh * HD + lane * 4)
                          : make_uint2(0u, 0u);
        cp_async_wait_all();
        __syncwarp();

        const uint32_t p = base + lane;
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = -INFINITY;
        if (p < ctx) {
            const uint4* kr = reinterpret_cast<const uint4*>(kw + lane * SPLIT_KROW);
            float d[G];
#pragma unroll
            for (int g = 0; g < G; ++g) d[g] = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    const float kf = bf2f(e[j]);
#pragma unroll
                    for (int g = 0; g < G; ++g) d[g] += qs[g][c * 8 + j] * kf;
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = d[g];
        }
        __syncwarp();  // the next chunk overwrites kw
        float pr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            // Lane 0 holds key base < ctx, so mn is finite.
            const float mn = fmaxf(m[g], warp_max(s[g]));
            pr[g] = p < ctx ? expf(s[g] - mn) : 0.f;
            const float alpha = expf(m[g] - mn);
            l[g] = l[g] * alpha + warp_sum(pr[g]);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[g][d] *= alpha;
            m[g] = mn;
        }
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j) {
            const bf16* e = reinterpret_cast<const bf16*>(&vv[j]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float pj = __shfl_sync(0xffffffffu, pr[g], j);
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[g][d] += pj * bf2f(e[d]);
            }
        }
    }

    __syncthreads();  // every warp is done with its K rows: smem becomes wacc
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            wm[warp][g] = m[g];
            wl[warp][g] = l[g];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int d = 0; d < 4; ++d) wacc[warp][g][lane * 4 + d] = acc[g][d];
    }
    __syncthreads();
    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float mx = -INFINITY;
            for (int w = 0; w < SPLIT_WARPS; ++w) mx = fmaxf(mx, wm[w][g]);
            float sum = 0.f, a = 0.f;
            for (int w = 0; w < SPLIT_WARPS; ++w) {
                // Set aside only a warp that saw no key (m = -inf, l = 0); all-NaN scores: l NaN, kept.
                if (wm[w][g] == -INFINITY && wl[w][g] == 0.f) continue;
                const float f = expf(wm[w][g] - mx);
                sum += wl[w][g] * f;
                a += wacc[w][g][threadIdx.x] * f;
            }
            float* st = state + ((size_t)(kh * G + g) * splits + y) * X0NE_SPLIT_STATE;
            st[4 + threadIdx.x] = a;
            if (threadIdx.x == 0) {
                st[0] = mx;
                st[1] = sum;
            }
        }
    }
    if (counter == nullptr) return;  // grid-uniform
    __shared__ uint32_t last;
    const uint32_t active = min(splits, ntiles);
    __threadfence();  // this block's states, visible to the block that merges
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter + kh, 1u) == active - 1;
    __syncthreads();
    if (!last) return;  // block-uniform
    __threadfence();
    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint32_t h = kh * G + g;
            merge_head(state + (size_t)h * splits * X0NE_SPLIT_STATE, out + (size_t)h * HD, active, threadIdx.x);
        }
    }
    if (threadIdx.x == 0) counter[kh] = 0;  // ready for the next step
}

#define X0NE_SPLIT_GROUP(G)                                                                                         \
    extern "C" __global__ void x0ne_attention_decode_split_g##G##_bf16(                                             \
        const bf16* __restrict__ q, const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,             \
        float* __restrict__ state, uint32_t* __restrict__ counter, bf16* __restrict__ out,                          \
        const uint32_t* __restrict__ pos, uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx, uint32_t splits,   \
        float scale) {                                                                                              \
        (void)q_heads;                                                                                              \
        split_group<G>(q, k_cache, v_cache, state, counter, out, pos, kv_heads, max_ctx, splits, scale);            \
    }
X0NE_SPLIT_GROUP(1)
X0NE_SPLIT_GROUP(2)
X0NE_SPLIT_GROUP(4)
X0NE_SPLIT_GROUP(8)

// ---- Blind batch: the decode attention of S slots, each over its whole context class ----

// The rounding of the first V term of a chunk for q head g of a group of G, as nvcc 13.3 compiles
// split_group<G>: either the rescaling of the V sums is a multiply of its own and the first term
// is fused onto it ("scaled": fma(v, p, acc * alpha)), or the first term's product is rounded and
// the rescaling fused onto it ("fused": fma(alpha, acc, v * p)). Read on the PTX of the
// targets: for sm_100a, sm_103a and sm_120a, q heads 0..G-2 are scaled, the last fused; for sm_90a,
// every q head is fused. The blind kernel writes the same roundings out, since any other one is a
// bit of difference with split_group; another compiler may choose otherwise, and the blind decode
// tests compare the bits.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define X0NE_BLIND_SCALED(g, G) ((g) + 1 < (G))
#else
#define X0NE_BLIND_SCALED(g, G) false
#endif

// An 8-byte load the compiler can neither drop nor put under a predicate: the blind kernels
// read every row of the class, the rows they set aside included.
__device__ __forceinline__ uint2 ld_kept_v2(const void* p) {
    uint2 r;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

// The two bf16 of w, each whose exponent is all ones (an infinity, a NaN) set to +0 where `sel`
// (all ones or zero) holds, by integer arithmetic: no branch, no predicate, no float operation.
// A field of all ones plus 0x80 carries into the half's sign bit, any other field does not.
__device__ __forceinline__ uint32_t bf16x2_finite(uint32_t w, uint32_t sel) {
    const uint32_t t = ((w & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
    return w & ~((t >> 15) * 0xFFFFu & sel);
}

// Zero at run time, from the launch's parameter `scale` (never the all-ones pattern), unknown to
// the compiler: x & x0ne_blind_hide(scale) keeps a value alive without changing what it is
// combined with. The blind kernels fold their discarded sums into one stored word this way: the
// products of the keys they set aside are computed and never removed as dead code.
__device__ __forceinline__ uint32_t x0ne_blind_hide(float scale) {
    return 0u - (uint32_t)(__float_as_uint(scale) == 0xFFFFFFFFu);
}

// Decode of S slots in one launch, each at its own position pos[s]. grid (S * kv_heads, P),
// block 128: block (x, y) serves kv head x % kv_heads of slot s = x / kv_heads, with the G q
// heads of its GQA group. Slot s has its q rows and its states at s * kv_heads * G q heads, its
// K at kv + s * slot_stride bf16, [cls][kv_heads * 128], and its V the cls rows after its K.
// Block (x, y) takes tiles y, y + P, y + 2P, ... of 128 keys up to cls, every tile of the class
// whatever pos[s] is, and reads every K and V row of them; nothing exits early and no loop
// bound depends on a position. The keys past ctx = min(pos[s], cls - 1) + 1 are set aside by
// selection: score -inf for the maximum, kept weight +0, and their V row kept as read (the
// K/V filler or a dummy row's, in the batch) with its sign set to that of the split kernel's
// row there, + in a chunk that holds a key below ctx (the split kernel zero-fills it, +0), - else
// (-0, the identity of IEEE addition, with alpha = 1), and an infinity or a NaN set to 0: each
// product of a kept weight +0 and that row is the split kernel's +0 x +0 or this kernel's former
// -0 x +0, bit for bit. A chunk without a key below ctx thus leaves m, l and the V sums of its warp
// as they were, bit for bit, and on the keys below ctx every operation and its order are those
// of split_group<G> at the same P: the same bits. Every key's weight is computed
// (its exponent clamped to 0 or below for a key set aside, so expf never takes -inf), the kept
// sums take a visible key's and +0 for one set aside, discarded sums (one FFMA per kept one,
// and a sum of weights) the other way round on the same V values; they are folded into one word
// that x0ne_blind_hide zeroes at run time: computed, never used. A warp, then a slice, that saw
// no key adds -0 in the merges (f = -0), so a slice without a key writes m = -inf, l = 0 and
// o = 0, and the merge kernel sets it aside the same way.
// The state of (slot s, q head h, slice y) is at ((s * q_heads + h) * P + y) * X0NE_SPLIT_STATE.
// cls is a whole number of tiles (the launch checks it).
template <int G>
__device__ __forceinline__ void blind_group(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                            float* __restrict__ state, const uint32_t* __restrict__ pos,
                                            uint32_t kv_heads, uint32_t cls, uint32_t slot_stride, uint32_t splits,
                                            float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, TILE_K = X0NE_SPLIT_TILE;
    constexpr uint32_t KBYTES = SPLIT_WARPS * 32 * SPLIT_KROW, ABYTES = SPLIT_WARPS * G * HD * 4;
    __shared__ __align__(16) unsigned char smem[KBYTES > ABYTES ? KBYTES : ABYTES];
    __shared__ __align__(16) float qs[G][HD];
    __shared__ float wm[SPLIT_WARPS][G], wl[SPLIT_WARPS][G];
    float(*wacc)[G][HD] = reinterpret_cast<float(*)[G][HD]>(smem);
    const uint32_t s = blockIdx.x / kv_heads, kh = blockIdx.x % kv_heads, y = blockIdx.y;
    const uint32_t kv_dim = kv_heads * HD, q_heads = kv_heads * G;
    const bf16* k_cache = kv + (size_t)s * slot_stride;
    const bf16* v_cache = k_cache + (size_t)cls * kv_dim;
    const uint32_t ctx = min(pos[s], cls - 1u) + 1u;
    const uint32_t ntiles = cls / TILE_K;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bf16* qg = q + ((size_t)s * q_heads + kh * G) * HD;
    for (uint32_t i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i / HD][i % HD] = bf2f(qg[i]) * scale;
    __syncthreads();

    unsigned char* kw = smem + warp * 32 * SPLIT_KROW;
    float m[G], l[G], acc[G][4], alpha[G];
    // The discarded sums: of the V values by dimension over the G heads, and of the weights
    // (5 registers, not 5 G: G = 8 is at the register limit).
    float accd[4] = {0.f, 0.f, 0.f, 0.f}, ld = 0.f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[g][d] = 0.f;
    }
    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t base = t * TILE_K + warp * 32;
        const bool any = base < ctx;  // warp-uniform: the chunk holds a key below ctx
        // K rows base + r, r = 2 i + lane / 16, 16 bytes at (lane % 16) * 16, all 32 read.
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t r = 2 * i + (lane >> 4), col = (lane & 15) * 16;
            const bf16* src = k_cache + (size_t)(base + r) * kv_dim + kh * HD;
            cp_async16(kw + r * SPLIT_KROW + col, reinterpret_cast<const unsigned char*>(src) + col, 16u);
        }
        // V rows base + j, all 32 read; a row past ctx kept, finite, its sign that of the split
        // kernel's row there (see above), by selection.
        const uint32_t sign = any ? 0u : 0x80008000u;
        uint2 vv[32];
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j) {
            const uint2 row = ld_kept_v2(v_cache + (size_t)(base + j) * kv_dim + kh * HD + lane * 4);
            const uint32_t past = 0u - (uint32_t)(base + j >= ctx);  // all ones past ctx
            const uint32_t keep = ~past, set = past & 0x7FFF7FFFu;
            vv[j] = make_uint2((row.x & keep) | ((bf16x2_finite(row.x, past) & set) | (sign & past)),
                               (row.y & keep) | ((bf16x2_finite(row.y, past) & set) | (sign & past)));
        }
        cp_async_wait_all();
        __syncwarp();

        const uint32_t p = base + lane;
        const bool live = p < ctx;
        float sc[G];  // every key's score; a key past ctx is set aside for the maximum
        {
            const uint4* kr = reinterpret_cast<const uint4*>(kw + lane * SPLIT_KROW);
            float d[G];
#pragma unroll
            for (int g = 0; g < G; ++g) d[g] = 0.f;
#pragma unroll
            for (uint32_t c = 0; c < HD / 8; ++c) {
                const uint4 u = kr[c];
                const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    const float kf = bf2f(e[j]);
#pragma unroll
                    for (int g = 0; g < G; ++g) d[g] += qs[g][c * 8 + j] * kf;
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] = d[g];
        }
        __syncwarp();  // the next chunk overwrites kw
        float pr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            // With a key below ctx (lane 0's), mn is finite, as in split_group. The weight is
            // computed on every lane and set aside past ctx (0, as split_group's). alpha is
            // split_group's on every chunk, never a selection; the rescaling of the V sums is
            // rounded as split_group's (X0NE_BLIND_SCALED). A chunk without key leaves mn = m, so
            // alpha = exp(0) = 1; a warp that has seen no key yet has m = mn = -inf, whose
            // difference (NaN) fmaxf turns into -inf: alpha = 0, on l = 0 and V sums of 0.
            const float mn = fmaxf(m[g], warp_max(live ? sc[g] : -INFINITY));
            const float x = sc[g] - mn;  // past ctx: any value or NaN, clamped to 0 or below
            const float e = expf(live ? x : fminf(x, 0.f));
            pr[g] = e;  // the weight of every key; the kept and the discarded ones are chosen below
            alpha[g] = expf(fmaxf(m[g] - mn, -INFINITY));
            l[g] = __fmaf_rn(l[g], alpha[g], warp_sum(live ? e : 0.f));
            ld += live ? 0.f : e;
            if (X0NE_BLIND_SCALED(g, G)) {
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[g][d] = __fmul_rn(acc[g][d], alpha[g]);
            }
            m[g] = mn;
        }
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j) {
            const bf16* e = reinterpret_cast<const bf16*>(&vv[j]);
            const bool lj = base + j < ctx;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float wj = __shfl_sync(0xffffffffu, pr[g], j);
                const float pj = lj ? wj : 0.f, qj = lj ? 0.f : wj;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const float v = bf2f(e[d]);
                    acc[g][d] = j == 0 && !X0NE_BLIND_SCALED(g, G)
                                    ? __fmaf_rn(alpha[g], acc[g][d], __fmul_rn(v, pj))
                                    : __fmaf_rn(v, pj, acc[g][d]);
                    accd[d] = __fmaf_rn(v, qj, accd[d]);
                }
            }
        }
    }

    const uint32_t hid = (__float_as_uint(ld) ^ __float_as_uint(accd[0]) ^ __float_as_uint(accd[1]) ^
                          __float_as_uint(accd[2]) ^ __float_as_uint(accd[3])) &
                         x0ne_blind_hide(scale);  // 0
    __syncthreads();  // every warp is done with its K rows: smem becomes wacc
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            wm[warp][g] = m[g];
            wl[warp][g] = l[g];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int d = 0; d < 4; ++d)
            wacc[warp][g][lane * 4 + d] =
                g == 0 && d == 0 ? __uint_as_float(__float_as_uint(acc[g][d]) | hid) : acc[g][d];
    }
    __syncthreads();
    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float mx = -INFINITY;
            for (int w = 0; w < SPLIT_WARPS; ++w) mx = fmaxf(mx, wm[w][g]);
            float sum = 0.f, a = 0.f;
            for (int w = 0; w < SPLIT_WARPS; ++w) {
                const bool none = wm[w][g] == -INFINITY;  // the warp saw no key: f = -0
                const float e = expf(wm[w][g] - mx);  // computed for every warp
                const float f = none ? -0.f : e;
                sum += wl[w][g] * f;
                a += wacc[w][g][threadIdx.x] * f;
            }
            float* st = state + (((size_t)s * q_heads + kh * G + g) * splits + y) * X0NE_SPLIT_STATE;
            st[4 + threadIdx.x] = a;
            if (threadIdx.x == 0) {
                st[0] = mx;
                st[1] = sum;
            }
        }
    }
}

#define X0NE_BLIND_GROUP(G)                                                                                         \
    extern "C" __global__ void x0ne_attention_decode_blind_g##G##_bf16(                                             \
        const bf16* __restrict__ q, const bf16* __restrict__ kv, float* __restrict__ state,                         \
        const uint32_t* __restrict__ pos, uint32_t kv_heads, uint32_t cls, uint32_t slot_stride, uint32_t splits,   \
        float scale) {                                                                                              \
        blind_group<G>(q, kv, state, pos, kv_heads, cls, slot_stride, splits, scale);                               \
    }
X0NE_BLIND_GROUP(1)
X0NE_BLIND_GROUP(2)
X0NE_BLIND_GROUP(4)
X0NE_BLIND_GROUP(8)

// Merge of the blind decode's states: grid (S * q_heads), block 128, thread d owning dim d; block
// x merges the P slices of q head x % q_heads of slot x / q_heads into out[x * 128 + d]. Every
// slice is read, in the fixed order 0..P-1, whatever the positions; a slice without a key
// (m = -inf) is set aside by selection, f = -0, so the bits are those of merge_head over the
// slices that saw one: the slices of the split kernel's merge.
extern "C" __global__ void x0ne_attention_merge_blind_bf16(const float* __restrict__ state, bf16* __restrict__ out,
                                                           uint32_t splits) {
    constexpr uint32_t HD = X0NE_HEAD_DIM;
    const uint32_t d = threadIdx.x;
    if (d >= HD) return;  // block-uniform: the block is 128 threads
    const float* s = state + (size_t)blockIdx.x * splits * X0NE_SPLIT_STATE;
    float mx = -INFINITY;
    for (uint32_t y = 0; y < splits; ++y) mx = fmaxf(mx, __ldcg(s + (size_t)y * X0NE_SPLIT_STATE));
    float l = 0.f, o = 0.f;
    for (uint32_t y = 0; y < splits; ++y) {
        const float* st = s + (size_t)y * X0NE_SPLIT_STATE;
        const float my = __ldcg(st);
        const bool none = my == -INFINITY;  // the slice saw no key: f = -0
        const float e = expf(my - mx);  // computed for every slice
        const float f = none ? -0.f : e;
        l += __ldcg(st + 1) * f;
        o += __ldcg(st + 4 + d) * f;
    }
    out[(size_t)blockIdx.x * HD + d] = f2bf(o / l);
}

// ---- E4: prefill on the tensor cores (FlashAttention-2 tiling, mma.sync m16n8k16) ----

#define MMA_ROWS 64   // query rows per block, 16 per warp
#define MMA_KEYS 64   // keys per K and V tile
#define MMA_PAD 8     // bf16 of padding per shared row: a 272-byte stride, ldmatrix without bank conflict

// 2^x for every weight and alpha of the tensor-core prefill kernels: one ex2.approx.ftz.f32, a
// result below 2^-126 is +0. exp2f runs the same MUFU.EX2 at and above -126, so the same bits,
// but computes a smaller result as a subnormal, (2^(x/2))^2, through a test of x against -126
// and two multiplies under that predicate: instructions run by the lanes whose score lies 126
// below their row's maximum, which followed the prompt. A weight so
// flushed is below 2^-126 where the row's largest is 1: the row sum, at least 1, keeps its
// bits, and the contribution removed from O is at most (keys) x 2^-126 x max|V| in exact
// arithmetic. That bounds what is removed, not the rounded output: a removed term can flip
// roundings of the accumulation, so O may differ by more. -inf gives +0 (a masked key, the
// first tile's alpha), NaN gives NaN. tests/attention_sass.rs reads the cubins back,
// tests/prefill_exp2.rs this function and its callers.
__device__ __forceinline__ float exp2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// d += a b on the tensor cores: a 16x16 bf16 (row), b 16x8 bf16 (col), d 16x8 f32.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const bf16* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const bf16* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Keys tile * 64 .. tile * 64 + 63 of kv head kh into shared memory with 16-byte cp.async, 8 per
// thread; keys at or beyond nk are zero-filled (never read from global memory).
__device__ __forceinline__ void mma_load_tile(bf16 (*dst)[X0NE_HEAD_DIM + MMA_PAD], const bf16* __restrict__ cache,
                                              uint32_t tile, uint32_t nk, uint32_t kv_dim, uint32_t kh) {
#pragma unroll
    for (uint32_t i = 0; i < MMA_KEYS * X0NE_HEAD_DIM * 2 / 16 / 128; ++i) {
        const uint32_t c = threadIdx.x + i * 128, row = c >> 4, col = (c & 15) * 8;
        const uint32_t key = tile * MMA_KEYS + row;
        const bool in = key < nk;
        cp_async16(&dst[row][col], cache + (size_t)(in ? key : 0) * kv_dim + kh * X0NE_HEAD_DIM + col, in ? 16u : 0u);
    }
}

// Prefill on the tensor cores, same arguments, cache layout and result layout as
// x0ne_attention_prefill_bf16: rows at positions pos0[0] + r, row r causal over keys
// 0..min(pos0[0] + r, max_ctx - 1). grid (q_heads, ceil(rows / 64)), block 128: block (h, y)
// takes rows y * 64 .. y * 64 + 63 of q head h, warp w rows y * 64 + w * 16 .. + 15, its Q in
// registers as mma A fragments (bf16 as given). Keys in tiles of 64, K and V of a tile through
// shared memory by cp.async (V of tile t lands while S of tile t is computed, K of tile t + 1
// while the softmax and P V of tile t are). Per tile and warp: S = Q K^T (mma, f32), times
// scale * log2(e); keys above a row's limit set to -inf, only on the tiles that cross the
// block's first limit (the diagonal); the online softmax of FlashAttention-2 in f32 and base 2:
// m' = max(m, max_j s_j), alpha = 2^(m - m'), p_j = 2^(s_j - m'), each by exp2_ftz (+0 below
// 2^-126, no path that depends on the values), l = l alpha + sum_j p_j (from
// the f32 p_j), O = O alpha + P V with P rounded to bf16 for the mma; at the end one
// reciprocal per row and O / l from it (inv_l, div_l: no path that depends on the values), and
// one rounding to bf16. Each lane holds two rows; row max and l are reduced over the 4
// lanes of a row by xor shuffles 1 then 2. Every reduction has a fixed order: a launch is
// bit-reproducible. Rows past `rows` compute with q = 0 and the last row's limit, and are not
// stored.
extern "C" __global__ void x0ne_attention_prefill_mma_bf16(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                                           const bf16* __restrict__ v_cache, bf16* __restrict__ out,
                                                           const uint32_t* __restrict__ pos0, uint32_t rows,
                                                           uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                           float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM;
    __shared__ __align__(16) bf16 ks[MMA_KEYS][HD + MMA_PAD];
    __shared__ __align__(16) bf16 vs[MMA_KEYS][HD + MMA_PAD];
    const uint32_t h = blockIdx.x, kh = h / (q_heads / kv_heads);
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
    const uint32_t p0 = pos0[0];
    const uint32_t rbase = blockIdx.y * MMA_ROWS;
    const uint32_t rlast = min(rbase + MMA_ROWS - 1, rows - 1);
    const uint32_t nk = min(p0 + rlast + 1, max_ctx);
    const uint32_t nt = (nk + MMA_KEYS - 1) / MMA_KEYS;
    // Tiles below `full` are visible to every row of the block: no mask.
    const uint32_t qmin = min(p0 + rbase, max_ctx - 1);
    const uint32_t full = (qmin + 1) / MMA_KEYS;
    // The two rows of this lane: r0 = warp * 16 + g, r1 = r0 + 8 (block-relative).
    const uint32_t r0 = rbase + warp * 16 + g, r1 = r0 + 8;
    const uint32_t lim0 = min(p0 + min(r0, rows - 1), max_ctx - 1);
    const uint32_t lim1 = min(p0 + min(r1, rows - 1), max_ctx - 1);
    const float sl2 = scale * 1.4426950408889634f;  // log2(e)

    // Q: A fragments of the 8 k-steps of 16 dims (a0, a2 row r0; a1, a3 row r1).
    uint32_t qa[HD / 16][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (size_t)r0 * q_dim + h * HD);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (size_t)r1 * q_dim + h * HD);
        const bool v0 = r0 < rows, v1 = r1 < rows;
#pragma unroll
        for (uint32_t kk = 0; kk < HD / 16; ++kk) {
            const uint32_t c = kk * 8 + tq;  // bf16 pair index of dims kk * 16 + tq * 2, +1
            qa[kk][0] = v0 ? q0[c] : 0u;
            qa[kk][1] = v1 ? q1[c] : 0u;
            qa[kk][2] = v0 ? q0[c + 4] : 0u;
            qa[kk][3] = v1 ? q1[c + 4] : 0u;
        }
    }

    float o[HD / 8][4];
#pragma unroll
    for (uint32_t d = 0; d < HD / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    // ldmatrix lanes: matrix mi = lane / 8, row i = lane % 8 of it.
    const uint32_t mi = lane >> 3, li = lane & 7;
    const uint32_t t_first = 0;
    mma_load_tile(ks, k_cache, t_first, nk, kv_dim, kh);
    cp_async_commit();
    for (uint32_t t = t_first; t < nt; ++t) {
        cp_async_wait<0>();  // K of tile t
        __syncthreads();     // K visible; every warp is done with V of tile t - 1
        mma_load_tile(vs, v_cache, t, nk, kv_dim, kh);
        cp_async_commit();

        // S = Q K^T: n-tile j holds keys t * 64 + j * 8 .. + 7.
        float s[MMA_KEYS / 8][4];
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (uint32_t kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
            for (uint32_t j = 0; j < MMA_KEYS / 8; j += 2) {
                uint32_t b[4];  // b0, b1 of n-tile j, then of n-tile j + 1
                ldsm_x4(b, &ks[(j + (mi >> 1)) * 8 + li][kk * 16 + (mi & 1) * 8]);
                mma_bf16(s[j], qa[kk], b[0], b[1]);
                mma_bf16(s[j + 1], qa[kk], b[2], b[3]);
            }
        }
        __syncthreads();  // every warp is done with K of tile t
        if (t + 1 < nt) mma_load_tile(ks, k_cache, t + 1, nk, kv_dim, kh);
        cp_async_commit();  // possibly empty: V of tile t stays the older group

        // Scale, mask, online softmax. Lane values: s[j][0..1] row r0, s[j][2..3] row r1, keys
        // t * 64 + j * 8 + tq * 2, +1.
        const bool diag = t >= full;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) {
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) {
                const uint32_t key = t * MMA_KEYS + j * 8 + tq * 2 + (e & 1);
                const uint32_t lim = e < 2 ? lim0 : lim1;
                float v = s[j][e] * sl2;
                if (diag && key > lim) v = -INFINITY;
                s[j][e] = v;
            }
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // Key 0 is in tile 0 and below every limit, so the new maxima are finite.
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float alpha0 = exp2_ftz(m0 - mn0), alpha1 = exp2_ftz(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) {
            s[j][0] = exp2_ftz(s[j][0] - mn0);
            s[j][1] = exp2_ftz(s[j][1] - mn0);
            s[j][2] = exp2_ftz(s[j][2] - mn1);
            s[j][3] = exp2_ftz(s[j][3] - mn1);
            sum0 += s[j][0] + s[j][1];
            sum1 += s[j][2] + s[j][3];
        }
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;
#pragma unroll
        for (uint32_t d = 0; d < HD / 8; ++d) {
            o[d][0] *= alpha0;
            o[d][1] *= alpha0;
            o[d][2] *= alpha1;
            o[d][3] *= alpha1;
        }

        cp_async_wait<1>();  // V of tile t (K of tile t + 1 may still be in flight)
        __syncthreads();     // V visible
        // O += P V: k-step kk holds keys t * 64 + kk * 16 .. + 15 = S n-tiles 2 kk, 2 kk + 1.
#pragma unroll
        for (uint32_t kk = 0; kk < MMA_KEYS / 16; ++kk) {
            const uint32_t pa[4] = {pack_bf16x2(s[2 * kk][0], s[2 * kk][1]), pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                                    pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (uint32_t d = 0; d < HD / 8; d += 2) {
                uint32_t b[4];  // b0, b1 of dims d * 8 .. + 7, then of dims d * 8 + 8 .. + 15
                ldsm_x4_trans(b, &vs[kk * 16 + (mi & 1) * 8 + li][(d + (mi >> 1)) * 8]);
                mma_bf16(o[d], pa, b[0], b[1]);
                mma_bf16(o[d + 1], pa, b[2], b[3]);
            }
        }
    }
    cp_async_wait<0>();

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = inv_l(l0), inv1 = inv_l(l1);
#pragma unroll
    for (uint32_t d = 0; d < HD / 8; ++d) {
        const uint32_t col = h * HD + d * 8 + tq * 2;
        if (r0 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * q_dim + col) =
                __floats2bfloat162_rn(div_l(o[d][0], l0, inv0), div_l(o[d][1], l0, inv0));
        if (r1 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * q_dim + col) =
                __floats2bfloat162_rn(div_l(o[d][2], l1, inv1), div_l(o[d][3], l1, inv1));
    }
}

// ---- The blind batch: prefill of one chunk of P rows of one slot, over every tile of the class ----

// Keys tile * 64 .. tile * 64 + 63 of kv head kh into shared memory with 16-byte cp.async, 8 per
// thread as mma_load_tile, every key read from global memory: none is skipped or zero-filled.
__device__ __forceinline__ void mma_load_tile_whole(bf16 (*dst)[X0NE_HEAD_DIM + MMA_PAD],
                                                    const bf16* __restrict__ cache, uint32_t tile, uint32_t kv_dim,
                                                    uint32_t kh) {
#pragma unroll
    for (uint32_t i = 0; i < MMA_KEYS * X0NE_HEAD_DIM * 2 / 16 / 128; ++i) {
        const uint32_t c = threadIdx.x + i * 128, row = c >> 4, col = (c & 15) * 8;
        cp_async16(&dst[row][col], cache + (size_t)(tile * MMA_KEYS + row) * kv_dim + kh * X0NE_HEAD_DIM + col, 16u);
    }
}

// The keys at or past nk of tile `tile` in shared memory made finite by selection: each thread
// reads and writes back the 16-byte chunks it loaded (mma_load_tile_whole's), whatever nk, once
// they have landed (after its cp.async wait, before the block's barrier); a value of a key at or
// past nk whose exponent is all ones (an infinity, a NaN) is set to +0 (bf16x2_finite), any other
// value kept. In the batch such a key holds the K/V filler or a dummy row's K/V, finite: the
// tensor cores see it as it is. A NaN there would otherwise reach the output through its weight of
// 0 (0 x NaN = NaN), which the kernel's contract excludes: its output does not depend on what the
// slot holds past nk.
__device__ __forceinline__ void mma_finite_past(bf16 (*dst)[X0NE_HEAD_DIM + MMA_PAD], uint32_t tile, uint32_t nk) {
#pragma unroll
    for (uint32_t i = 0; i < MMA_KEYS * X0NE_HEAD_DIM * 2 / 16 / 128; ++i) {
        const uint32_t c = threadIdx.x + i * 128, row = c >> 4, col = (c & 15) * 8;
        const uint32_t past = 0u - (uint32_t)(tile * MMA_KEYS + row >= nk);  // all ones or zero
        const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(&dst[row][col]));
        uint32_t a, b, e, f;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(e), "=r"(f) : "r"(s) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(s), "r"(bf16x2_finite(a, past)),
                     "r"(bf16x2_finite(b, past)), "r"(bf16x2_finite(e, past)), "r"(bf16x2_finite(f, past))
                     : "memory");
    }
}

// The tile loop of x0ne_attention_prefill_mma_bf16 in three variants of two flags; rows at
// positions p0 + r, row r causal over keys 0..min(p0 + min(r, rows - 1), max_ctx - 1), as there.
// Not BLIND: that kernel's code, line for line (keys past the block's last row zero-filled and
// never read, tiles up to that row, the mask on the diagonal tiles, rows past `rows` with q = 0
// and not stored). BLIND: grid (q_heads, P / 64) for a chunk of P rows, `rows` of them real
// (1 <= rows <= P); max_ctx is the class, a whole number of tiles, and every tile of it is read,
// K and V whole (mma_load_tile_whole), the values of V past the block's last real row kept as
// they are but an infinity or a NaN, set to +0 (mma_finite_past); every key above its row's limit
// set aside by selection on every tile: -inf for the maximum, and its weight goes to a second,
// discarded product instead of the kept one. Each key's weight is computed, its
// exponent clamped to 0 or below for a key set aside (a finite weight of (0, 1], as a visible
// key's); the kept product O += P V takes the weight of a visible key and 0 for one set aside,
// the discarded product the other way round, both on the same V fragments; so the tensor cores
// see every key, visible or set aside, with a weight and a V of the same kind, whatever the
// offset, and the kept product has the other variant's terms plus exact zeros (a weight of 0 on
// a finite V). The discarded products, and the sum of the discarded weights beside the kept row
// sum, are folded into one word per tile, ORed into the lane's first kept sum through
// `x0ne_blind_hide` (an OR of 0 at run time): computed, never used. The q of every row read, the
// padding rows (r >= rows) with the last real row's limit, and every row stored. A tile past the
// other variant's last is an exact no-op on a real row: the maximum stays, alpha = 2^0 = 1, the
// sum of the weights gains 0 and P V adds exact zeros.
// STATES: instead of O / l in bf16 at out, the f32 state of each row stored and q head at
// state[(r * q_heads + h) * X0NE_SPLIT_STATE]: m (base 2, scaled), l, two zero words, then O,
// the unnormalised sum (a test reads it, as x0ne_attention_decode_split_bf16's).
template <bool BLIND, bool STATES>
__device__ __forceinline__ void prefill_mma(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                            const bf16* __restrict__ v_cache, bf16* __restrict__ out,
                                            float* __restrict__ state, uint32_t p0, uint32_t rows, uint32_t q_heads,
                                            uint32_t kv_heads, uint32_t max_ctx, float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM;
    __shared__ __align__(16) bf16 ks[MMA_KEYS][HD + MMA_PAD];
    __shared__ __align__(16) bf16 vs[MMA_KEYS][HD + MMA_PAD];
    const uint32_t h = blockIdx.x, kh = h / (q_heads / kv_heads);
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
    const uint32_t rbase = blockIdx.y * MMA_ROWS;
    const uint32_t rlast = min(rbase + MMA_ROWS - 1, rows - 1);
    const uint32_t nk = min(p0 + rlast + 1, max_ctx);
    const uint32_t nt = BLIND ? max_ctx / MMA_KEYS : (nk + MMA_KEYS - 1) / MMA_KEYS;
    // Tiles below `full` are visible to every row of the block: no mask (not BLIND).
    const uint32_t qmin = min(p0 + rbase, max_ctx - 1);
    const uint32_t full = (qmin + 1) / MMA_KEYS;
    // The two rows of this lane: r0 = warp * 16 + g, r1 = r0 + 8 (block-relative).
    const uint32_t r0 = rbase + warp * 16 + g, r1 = r0 + 8;
    const uint32_t lim0 = min(p0 + min(r0, rows - 1), max_ctx - 1);
    const uint32_t lim1 = min(p0 + min(r1, rows - 1), max_ctx - 1);
    const float sl2 = scale * 1.4426950408889634f;  // log2(e)

    // Q: A fragments of the 8 k-steps of 16 dims (a0, a2 row r0; a1, a3 row r1).
    uint32_t qa[HD / 16][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (size_t)r0 * q_dim + h * HD);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (size_t)r1 * q_dim + h * HD);
        const bool v0 = BLIND || r0 < rows, v1 = BLIND || r1 < rows;
#pragma unroll
        for (uint32_t kk = 0; kk < HD / 16; ++kk) {
            const uint32_t c = kk * 8 + tq;  // bf16 pair index of dims kk * 16 + tq * 2, +1
            qa[kk][0] = v0 ? q0[c] : 0u;
            qa[kk][1] = v1 ? q1[c] : 0u;
            qa[kk][2] = v0 ? q0[c + 4] : 0u;
            qa[kk][3] = v1 ? q1[c + 4] : 0u;
        }
    }

    float o[HD / 8][4];
#pragma unroll
    for (uint32_t d = 0; d < HD / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    // ldmatrix lanes: matrix mi = lane / 8, row i = lane % 8 of it.
    const uint32_t mi = lane >> 3, li = lane & 7;
    const uint32_t t_first = 0;
    if constexpr (BLIND)
        mma_load_tile_whole(ks, k_cache, t_first, kv_dim, kh);
    else
        mma_load_tile(ks, k_cache, t_first, nk, kv_dim, kh);
    cp_async_commit();
    for (uint32_t t = t_first; t < nt; ++t) {
        cp_async_wait<0>();  // K of tile t
        __syncthreads();     // K visible; every warp is done with V of tile t - 1
        if constexpr (BLIND)
            mma_load_tile_whole(vs, v_cache, t, kv_dim, kh);
        else
            mma_load_tile(vs, v_cache, t, nk, kv_dim, kh);
        cp_async_commit();

        // S = Q K^T: n-tile j holds keys t * 64 + j * 8 .. + 7.
        float s[MMA_KEYS / 8][4];
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (uint32_t kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
            for (uint32_t j = 0; j < MMA_KEYS / 8; j += 2) {
                uint32_t b[4];  // b0, b1 of n-tile j, then of n-tile j + 1
                ldsm_x4(b, &ks[(j + (mi >> 1)) * 8 + li][kk * 16 + (mi & 1) * 8]);
                mma_bf16(s[j], qa[kk], b[0], b[1]);
                mma_bf16(s[j + 1], qa[kk], b[2], b[3]);
            }
        }
        __syncthreads();  // every warp is done with K of tile t
        if (t + 1 < nt) {
            if constexpr (BLIND)
                mma_load_tile_whole(ks, k_cache, t + 1, kv_dim, kh);
            else
                mma_load_tile(ks, k_cache, t + 1, nk, kv_dim, kh);
        }
        cp_async_commit();  // possibly empty: V of tile t stays the older group

        // Scale, mask, online softmax. Lane values: s[j][0..1] row r0, s[j][2..3] row r1, keys
        // t * 64 + j * 8 + tq * 2, +1.
        // BLIND: a key above its row's limit is set aside by selection, -inf for the maximum; its
        // weight is computed with its exponent clamped to 0 or below, so the exponential never
        // takes -inf nor a value above 0 (on the RTX 5090, at a fixed clock, a chunk of masked
        // scores through exp2f ran measurably slower than a chunk of visible ones, and exp2f of an
        // argument below -126 slower than above it: exp2_ftz has no path for that range); s
        // keeps the weight of every key, the selection
        // between the kept and the discarded product is made in P V. The product is rounded as in
        // the other variant (__fmul_rn: never fused into the subtraction that follows), so the
        // weights of the visible keys are its bits.
        const bool diag = BLIND || t >= full;
        bool seen[MMA_KEYS / 8][4];
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) {
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) {
                const uint32_t key = t * MMA_KEYS + j * 8 + tq * 2 + (e & 1);
                const uint32_t lim = e < 2 ? lim0 : lim1;
                if constexpr (BLIND) {
                    seen[j][e] = key <= lim;
                    s[j][e] = __fmul_rn(s[j][e], sl2);
                } else {
                    float v = s[j][e] * sl2;
                    if (diag && key > lim) v = -INFINITY;
                    s[j][e] = v;
                }
            }
            if constexpr (BLIND) {
                mx0 = fmaxf(mx0, fmaxf(seen[j][0] ? s[j][0] : -INFINITY, seen[j][1] ? s[j][1] : -INFINITY));
                mx1 = fmaxf(mx1, fmaxf(seen[j][2] ? s[j][2] : -INFINITY, seen[j][3] ? s[j][3] : -INFINITY));
            } else {
                mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // Key 0 is in tile 0 and below every limit, so the new maxima are finite.
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float alpha0 = exp2_ftz(m0 - mn0), alpha1 = exp2_ftz(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
        [[maybe_unused]] float sd = 0.f;  // BLIND: this tile's sum of the discarded weights
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) {
            if constexpr (BLIND) {
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    const float x = s[j][e] - (e < 2 ? mn0 : mn1);
                    // x - (seen ? 0 : max(x, 0)): x for a visible key, NaN and infinities
                    // included; min(x, 0) for a masked one, but NaN for a masked NaN or +inf (a
                    // discarded weight). No predicate: nvcc 13.3 made seen ? x : fminf(x, 0.f) an
                    // FMNMX predicated on seen, whose active count followed the offset, and
                    // blind_prefill_time_ignores_offset told the chunks apart;
                    // fminf(x, seen ? NAN : 0.f) is folded back into it, and
                    // fminf(x, seen ? INFINITY : 0.f) turns a visible NaN into +inf, a weight
                    // that hides it. Its arithmetic: tests/blind_exponent.rs.
                    s[j][e] = exp2_ftz(x - (seen[j][e] ? 0.f : fmaxf(x, 0.f)));
                }
                const float k0 = seen[j][0] ? s[j][0] : 0.f, k1 = seen[j][1] ? s[j][1] : 0.f;
                const float k2 = seen[j][2] ? s[j][2] : 0.f, k3 = seen[j][3] ? s[j][3] : 0.f;
                const float d0 = seen[j][0] ? 0.f : s[j][0], d1 = seen[j][1] ? 0.f : s[j][1];
                const float d2 = seen[j][2] ? 0.f : s[j][2], d3 = seen[j][3] ? 0.f : s[j][3];
                sum0 += k0 + k1;
                sum1 += k2 + k3;
                sd += (d0 + d1) + (d2 + d3);
            } else {
                s[j][0] = exp2_ftz(s[j][0] - mn0);
                s[j][1] = exp2_ftz(s[j][1] - mn0);
                s[j][2] = exp2_ftz(s[j][2] - mn1);
                s[j][3] = exp2_ftz(s[j][3] - mn1);
                sum0 += s[j][0] + s[j][1];
                sum1 += s[j][2] + s[j][3];
            }
        }
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;
#pragma unroll
        for (uint32_t d = 0; d < HD / 8; ++d) {
            o[d][0] *= alpha0;
            o[d][1] *= alpha0;
            o[d][2] *= alpha1;
            o[d][3] *= alpha1;
        }

        cp_async_wait<1>();  // V of tile t (K of tile t + 1 may still be in flight)
        if constexpr (BLIND) mma_finite_past(vs, t, nk);
        __syncthreads();  // V visible
        // O += P V: k-step kk holds keys t * 64 + kk * 16 .. + 15 = S n-tiles 2 kk, 2 kk + 1.
        // BLIND: the kept weight of a key is its weight if visible to its row, else +0, the
        // discarded one the other way round; both products on the same V fragments, the discarded
        // ones in one accumulator, od, a chain through this tile's P V phase (4 registers, not
        // 32: the kernel is at the register limit).
        [[maybe_unused]] float od[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t kk = 0; kk < MMA_KEYS / 16; ++kk) {
            float w[2][4];
            [[maybe_unused]] float wd[2][4];
#pragma unroll
            for (uint32_t n = 0; n < 2; ++n) {
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    if constexpr (BLIND) {
                        const uint32_t key = t * MMA_KEYS + (2 * kk + n) * 8 + tq * 2 + (e & 1);
                        const bool vis = key <= (e < 2 ? lim0 : lim1);
                        w[n][e] = vis ? s[2 * kk + n][e] : 0.f;
                        wd[n][e] = vis ? 0.f : s[2 * kk + n][e];
                    } else {
                        w[n][e] = s[2 * kk + n][e];
                    }
                }
            }
            const uint32_t pa[4] = {pack_bf16x2(w[0][0], w[0][1]), pack_bf16x2(w[0][2], w[0][3]),
                                    pack_bf16x2(w[1][0], w[1][1]), pack_bf16x2(w[1][2], w[1][3])};
            [[maybe_unused]] uint32_t pd[4];
            if constexpr (BLIND) {
                pd[0] = pack_bf16x2(wd[0][0], wd[0][1]);
                pd[1] = pack_bf16x2(wd[0][2], wd[0][3]);
                pd[2] = pack_bf16x2(wd[1][0], wd[1][1]);
                pd[3] = pack_bf16x2(wd[1][2], wd[1][3]);
            }
#pragma unroll
            for (uint32_t d = 0; d < HD / 8; d += 2) {
                uint32_t b[4];  // b0, b1 of dims d * 8 .. + 7, then of dims d * 8 + 8 .. + 15
                ldsm_x4_trans(b, &vs[kk * 16 + (mi & 1) * 8 + li][(d + (mi >> 1)) * 8]);
                mma_bf16(o[d], pa, b[0], b[1]);
                mma_bf16(o[d + 1], pa, b[2], b[3]);
                if constexpr (BLIND) {
                    mma_bf16(od, pd, b[0], b[1]);
                    mma_bf16(od, pd, b[2], b[3]);
                }
            }
        }
        if constexpr (BLIND) {  // an OR of 0: see x0ne_blind_hide
            const uint32_t hid = __float_as_uint(sd) ^ __float_as_uint(od[0]) ^ __float_as_uint(od[1]) ^
                                 __float_as_uint(od[2]) ^ __float_as_uint(od[3]);
            o[0][0] = __uint_as_float(__float_as_uint(o[0][0]) | (hid & x0ne_blind_hide(scale)));
        }
    }
    cp_async_wait<0>();

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const bool w0 = BLIND || r0 < rows, w1 = BLIND || r1 < rows;
    if constexpr (STATES) {
        float* st0 = state + ((size_t)r0 * q_heads + h) * X0NE_SPLIT_STATE;
        float* st1 = state + ((size_t)r1 * q_heads + h) * X0NE_SPLIT_STATE;
        if (tq == 0 && w0) {
            st0[0] = m0;
            st0[1] = l0;
            st0[2] = st0[3] = 0.f;
        }
        if (tq == 0 && w1) {
            st1[0] = m1;
            st1[1] = l1;
            st1[2] = st1[3] = 0.f;
        }
#pragma unroll
        for (uint32_t d = 0; d < HD / 8; ++d) {
            const uint32_t col = 4 + d * 8 + tq * 2;
            if (w0) {
                st0[col] = o[d][0];
                st0[col + 1] = o[d][1];
            }
            if (w1) {
                st1[col] = o[d][2];
                st1[col + 1] = o[d][3];
            }
        }
    } else {
#pragma unroll
        for (uint32_t d = 0; d < HD / 8; ++d) {
            const uint32_t col = h * HD + d * 8 + tq * 2;
            if (w0)
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * q_dim + col) =
                    __floats2bfloat162_rn(o[d][0] / l0, o[d][1] / l0);
            if (w1)
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * q_dim + col) =
                    __floats2bfloat162_rn(o[d][2] / l1, o[d][3] / l1);
        }
    }
}

// The blind variant's arguments from the chunk's descriptor in GPU memory, desc = {slot, offset,
// rows}: the slot clamped to `slots` (the spare region after the slots), the offset to the class,
// the rows to 1..P (P = gridDim.y * 64). Slot s's K [cls][kv_dim] is at kv + s * slot_stride and
// its V right after; a layer of a cache holding several is reached by the caller's kv.
template <bool STATES>
__device__ __forceinline__ void prefill_blind_mma(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                  bf16* __restrict__ out, float* __restrict__ state,
                                                  const uint32_t* __restrict__ desc, uint32_t q_heads,
                                                  uint32_t kv_heads, uint32_t cls, uint32_t slot_stride,
                                                  uint32_t slots, float scale) {
    const uint32_t slot = min(desc[0], slots), off = min(desc[1], cls);
    const uint32_t rows = min(max(desc[2], 1u), gridDim.y * MMA_ROWS);
    const bf16* k = kv + (size_t)slot * slot_stride;
    const bf16* v = k + (size_t)cls * kv_heads * X0NE_HEAD_DIM;
    prefill_mma<true, STATES>(q, k, v, out, state, off, rows, q_heads, kv_heads, cls, scale);
}

// The blind prefill of one chunk of the batch: P = gridDim.y * 64 rows of q (q_heads * 128 bf16
// each) at positions offset + r of slot `slot` (desc, read on the GPU), over the cls keys of the
// slot's region (cls a whole number of 64-key tiles, cls + P below 2^32), every tile read
// whatever the descriptor; real row r has the bits of x0ne_attention_prefill_mma_bf16 on that
// chunk's real rows alone (pos0 = offset, rows), the padding rows compute with their q and the
// last real row's limit; all P rows stored at out. grid (q_heads, P / 64), block 128.
extern "C" __global__ void x0ne_attention_prefill_blind_mma_bf16(const bf16* __restrict__ q,
                                                                 const bf16* __restrict__ kv, bf16* __restrict__ out,
                                                                 const uint32_t* __restrict__ desc, uint32_t q_heads,
                                                                 uint32_t kv_heads, uint32_t cls, uint32_t slot_stride,
                                                                 uint32_t slots, float scale) {
    prefill_blind_mma<false>(q, kv, out, nullptr, desc, q_heads, kv_heads, cls, slot_stride, slots, scale);
}

// For the tests: x0ne_attention_prefill_mma_bf16 (same arguments, launch and arithmetic) writing
// the f32 state of each row and q head instead of its output (prefill_mma's STATES layout).
extern "C" __global__ void x0ne_attention_prefill_mma_states_f32(const bf16* __restrict__ q,
                                                                 const bf16* __restrict__ k_cache,
                                                                 const bf16* __restrict__ v_cache,
                                                                 float* __restrict__ state,
                                                                 const uint32_t* __restrict__ pos0, uint32_t rows,
                                                                 uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                                 float scale) {
    prefill_mma<false, true>(q, k_cache, v_cache, nullptr, state, pos0[0], rows, q_heads, kv_heads, max_ctx, scale);
}

// For the tests: x0ne_attention_prefill_blind_mma_bf16 writing the f32 state of each of its P
// rows and q head instead of its output.
extern "C" __global__ void x0ne_attention_prefill_blind_mma_states_f32(const bf16* __restrict__ q,
                                                                       const bf16* __restrict__ kv,
                                                                       float* __restrict__ state,
                                                                       const uint32_t* __restrict__ desc,
                                                                       uint32_t q_heads, uint32_t kv_heads,
                                                                       uint32_t cls, uint32_t slot_stride,
                                                                       uint32_t slots, float scale) {
    prefill_blind_mma<true>(q, kv, nullptr, state, desc, q_heads, kv_heads, cls, slot_stride, slots, scale);
}
