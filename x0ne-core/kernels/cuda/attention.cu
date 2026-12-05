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
        out[(size_t)h * HD + threadIdx.x] = f2bf(a / sum);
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
#pragma unroll
        for (int d = 0; d < 4; ++d) o[d] = f2bf(acc[d] / l);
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
            if (wm[w] == -INFINITY) continue;  // warp saw no key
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
// l = sum l_y f_y, o = sum o_y f_y; one rounding to bf16, of o / l.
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
    out_h[d] = f2bf(o / l);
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
                if (wm[w][g] == -INFINITY) continue;  // warp saw no key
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

// ---- E4: prefill on the tensor cores (FlashAttention-2 tiling, mma.sync m16n8k16) ----

#define MMA_ROWS 64   // query rows per block, 16 per warp
#define MMA_KEYS 64   // keys per K and V tile
#define MMA_PAD 8     // bf16 of padding per shared row: a 272-byte stride, ldmatrix without bank conflict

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
// m' = max(m, max_j s_j), alpha = 2^(m - m'), p_j = 2^(s_j - m'), l = l alpha + sum_j p_j (from
// the f32 p_j), O = O alpha + P V with P rounded to bf16 for the mma; at the end one division,
// O / l, and one rounding to bf16. Each lane holds two rows; row max and l are reduced over the 4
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
        const float alpha0 = exp2f(m0 - mn0), alpha1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < MMA_KEYS / 8; ++j) {
            s[j][0] = exp2f(s[j][0] - mn0);
            s[j][1] = exp2f(s[j][1] - mn0);
            s[j][2] = exp2f(s[j][2] - mn1);
            s[j][3] = exp2f(s[j][3] - mn1);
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
#pragma unroll
    for (uint32_t d = 0; d < HD / 8; ++d) {
        const uint32_t col = h * HD + d * 8 + tq * 2;
        if (r0 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * q_dim + col) =
                __floats2bfloat162_rn(o[d][0] / l0, o[d][1] / l0);
        if (r1 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * q_dim + col) =
                __floats2bfloat162_rn(o[d][2] / l1, o[d][3] / l1);
    }
}
