// Mistral Large 3 (DeepSeek V3's MLA): the decode attention on tensor cores, mma.sync m16n8k16 with BF16
// operands and f32 accumulators, in the order the prefill takes. Gates in refs/thresholds-ml3.json
// (kernel_mla_mma, whose "order" is the contract), tests in crates/runtime/tests/ml3_mla_mma.rs.
//
// Rows of queries at positions pos0[0] + r, each over the keys 0 ..= its position; the cache and wkv_b as in
// mla.cu. Three kernels:
//   absorb: per (head, row), q_lat by mla.cu's chain, split into hi, mid, lo BF16, then q_pe: the A row;
//   split:  per (16 heads, split, row), 4 warps. The split's tiles of 32 keys are staged in shared memory,
//           keys past the row's count as zeros. Warp w scores keys 8w .. 8w + 7 of the tile (the hi steps
//           dealt to eight accumulators, the mid and lo steps chained in a ninth), the tile's online softmax
//           follows, then warp w adds p times the latent to its n8 tiles of the latent w, w + 4, ... (the
//           tile after the last holds a column of ones: l);
//   merge:  mla.cu's merge over the ceil(n / split_keys) splits that hold a key.
// The prefill (x0ne_mla_mma_prefill_split_f32, at the end) is absorb, its own split kernel in the same order,
// then merge.
// The keys of a split depend on their index and split_keys only, every sum runs in a fixed order and no
// atomic is used: a row's bits are the same in a launch of one row and in a launch of many.
#include "x0ne_kernels.h"

#define MLM_TILE 32
#define MLM_WARPS 4
#define MLM_HEADS 16
#define MLM_MAX_LORA 512
#define MLM_MAX_ROPE 64
#define MLM_MAX_DIM 256
#define MLM_MAX_SPLITS 1024
#define MLM_STATE_HEAD 4
// A staged key row is its width plus 8 BF16: the B loads of a warp then hit 32 distinct banks.
#define MLM_PAD 8
#define MLM_ROW (MLM_MAX_LORA + MLM_MAX_ROPE + MLM_PAD)
#define MLM_PROW 40
// n8 tiles of the latent per warp, the ones tile included: 512 / 8 + 1 over 4 warps.
#define MLM_NT 17
#define MLM_ONE 0x3F80u

// mma_bf16 (d += a b, m16n8k16, BF16 row x col, f32) is attention.cu's.

__device__ __forceinline__ uint32_t mlm_bits(bf16 x) { return (uint32_t)__bfloat16_as_ushort(x); }

__device__ __forceinline__ uint32_t mlm_pack(uint32_t lo, uint32_t hi) { return lo | (hi << 16); }

// The A fragment of the k16 block at BF16 offset k0 of the rows ra (row g of the tile) and rb (row g + 8),
// read as 32-bit words; a row past the head count reads zeros.
__device__ __forceinline__ void mlm_afrag(uint32_t (&a)[4], const uint32_t* ra, const uint32_t* rb, bool va,
                                          bool vb, uint32_t k0, uint32_t t) {
    const uint32_t w = k0 / 2u + t;
    a[0] = va ? __ldg(ra + w) : 0u;
    a[1] = vb ? __ldg(rb + w) : 0u;
    a[2] = va ? __ldg(ra + w + 4u) : 0u;
    a[3] = vb ? __ldg(rb + w + 4u) : 0u;
}

// Grid (heads, rows), block 256. qa [rows][heads][3 kv_lora + rope].
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_mma_absorb_q(const bf16* __restrict__ q, const bf16* __restrict__ wkv_b, bf16* __restrict__ qa,
                          uint32_t heads, uint32_t kv_lora, uint32_t nope, uint32_t rope, uint32_t v) {
    __shared__ float qn[MLM_MAX_DIM];
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    const bf16* qh = q + ((size_t)r * heads + h) * (nope + rope);
    for (uint32_t i = threadIdx.x; i < nope; i += blockDim.x) qn[i] = bf2f(qh[i]);
    __syncthreads();
    const bf16* wk = wkv_b + (size_t)h * (nope + v) * kv_lora;
    bf16* out = qa + ((size_t)r * heads + h) * (3u * kv_lora + rope);
    for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float acc = 0.f;
        for (uint32_t n = 0; n < nope; ++n) acc = fmaf(qn[n], bf2f(wk[(size_t)n * kv_lora + c]), acc);
        // Each difference is exact in f32: hi + mid + lo holds acc to 2^-24.
        const bf16 hi = f2bf(acc);
        const float r1 = __fsub_rn(acc, bf2f(hi));
        const bf16 mid = f2bf(r1);
        out[c] = hi;
        out[kv_lora + c] = mid;
        out[2u * kv_lora + c] = f2bf(__fsub_rn(r1, bf2f(mid)));
    }
    for (uint32_t e = threadIdx.x; e < rope; e += blockDim.x) out[3u * kv_lora + e] = qh[nope + e];
}

// Grid (ceil(heads / 16), ceil(max_ctx / split_keys) x rows), block 128 (4 warps). Splits past the row's
// last key write nothing; the merge reads only the splits that hold a key.
extern "C" __global__ void __launch_bounds__(128)
    x0ne_mla_mma_split_f32(const bf16* __restrict__ qa, const bf16* __restrict__ cache, float* __restrict__ state,
                           const uint32_t* __restrict__ pos0, uint32_t heads, uint32_t kv_lora, uint32_t rope,
                           uint32_t max_ctx, uint32_t split_keys, float scale) {
    __shared__ __align__(16) bf16 tile[MLM_TILE * MLM_ROW];
    __shared__ __align__(16) bf16 pt[2][MLM_HEADS * MLM_PROW];
    __shared__ float red[MLM_WARPS][MLM_HEADS];
    const uint32_t width = kv_lora + rope, stride = width + MLM_PAD;
    const uint32_t nsplits = (max_ctx + split_keys - 1u) / split_keys;
    const uint32_t r = blockIdx.y / nsplits, y = blockIdx.y % nsplits;
    const uint32_t n = min(pos0[0] + r + 1u, max_ctx);
    const uint32_t k_begin = y * split_keys;
    if (k_begin >= n) return;  // block-uniform
    const uint32_t k_end = min(k_begin + split_keys, n);
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t ha = blockIdx.x * MLM_HEADS + g, hb = ha + 8u;
    const bool va = ha < heads, vb = hb < heads;
    const uint32_t arow = 3u * kv_lora + rope;
    const uint32_t* ra = reinterpret_cast<const uint32_t*>(qa + ((size_t)r * heads + (va ? ha : 0u)) * arow);
    const uint32_t* rb = reinterpret_cast<const uint32_t*>(qa + ((size_t)r * heads + (vb ? hb : 0u)) * arow);
    const uint32_t nsteps = kv_lora / 16u, m_hi = nsteps + rope / 16u, ntl = kv_lora / 8u;
    const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(tile);
    const uint32_t* pt0 = reinterpret_cast<const uint32_t*>(pt[0]);
    const uint32_t* pt1 = reinterpret_cast<const uint32_t*>(pt[1]);

    float m_a = -INFINITY, m_b = -INFINITY;
    float o[MLM_NT][4];
#pragma unroll
    for (uint32_t i = 0; i < MLM_NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    for (uint32_t k0 = k_begin; k0 < k_end; k0 += MLM_TILE) {
        __syncthreads();
        // width is a multiple of 16: rows of whole 16-byte words; keys at or past n staged as zeros.
        const uint32_t vec = width / 8u;
        for (uint32_t i = threadIdx.x; i < MLM_TILE * vec; i += blockDim.x) {
            const uint32_t j = i / vec, c = i % vec;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (k0 + j < n) val = *reinterpret_cast<const uint4*>(cache + (size_t)(k0 + j) * width + c * 8u);
            *reinterpret_cast<uint4*>(tile + j * stride + c * 8u) = val;
        }
        __syncthreads();

        // Scores of keys 8 warp .. 8 warp + 7: column g of B is key 8 warp + g.
        const uint32_t* brow = tile32 + (warp * 8u + g) * (stride / 2u);
        float acc[9][4];
#pragma unroll
        for (uint32_t i = 0; i < 9; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        for (uint32_t s0 = 0; s0 < m_hi; s0 += 8u) {
#pragma unroll
            for (uint32_t u = 0; u < 8; ++u) {
                const uint32_t s = s0 + u;
                if (s < m_hi) {
                    uint32_t a[4];
                    mlm_afrag(a, ra, rb, va, vb, s < nsteps ? 16u * s : 2u * kv_lora + 16u * s, t);
                    mma_bf16(acc[u], a, brow[8u * s + t], brow[8u * s + 4u + t]);
                }
            }
        }
        for (uint32_t s = 0; s < nsteps; ++s) {
            const uint32_t b0 = brow[8u * s + t], b1 = brow[8u * s + 4u + t];
            uint32_t a[4];
            mlm_afrag(a, ra, rb, va, vb, kv_lora + 16u * s, t);
            mma_bf16(acc[8], a, b0, b1);
            mlm_afrag(a, ra, rb, va, vb, 2u * kv_lora + 16u * s, t);
            mma_bf16(acc[8], a, b0, b1);
        }
        float sc[4];
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) {
            const float lo4 = __fadd_rn(__fadd_rn(acc[0][e], acc[1][e]), __fadd_rn(acc[2][e], acc[3][e]));
            const float hi4 = __fadd_rn(__fadd_rn(acc[4][e], acc[5][e]), __fadd_rn(acc[6][e], acc[7][e]));
            const float s = __fmul_rn(__fadd_rn(__fadd_rn(lo4, hi4), acc[8][e]), scale);
            sc[e] = (k0 + warp * 8u + 2u * t + (e & 1u) < n) ? s : -INFINITY;
        }

        // The tile's largest score per head: the quad, then the 4 warps (max is exact in any order).
        float mx_a = fmaxf(sc[0], sc[1]), mx_b = fmaxf(sc[2], sc[3]);
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        if (t == 0) {
            red[warp][g] = mx_a;
            red[warp][g + 8u] = mx_b;
        }
        __syncthreads();
        const float mn_a = fmaxf(m_a, fmaxf(fmaxf(red[0][g], red[1][g]), fmaxf(red[2][g], red[3][g])));
        const float mn_b =
            fmaxf(m_b, fmaxf(fmaxf(red[0][g + 8u], red[1][g + 8u]), fmaxf(red[2][g + 8u], red[3][g + 8u])));
        const float alpha_a = expf(m_a - mn_a), alpha_b = expf(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        uint32_t ph[4], pl[4];
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) {
            const bool live = k0 + warp * 8u + 2u * t + (e & 1u) < n;
            const float p = live ? expf(sc[e] - (e < 2 ? mn_a : mn_b)) : 0.f;
            const bf16 h = f2bf(p);
            ph[e] = mlm_bits(h);
            pl[e] = mlm_bits(f2bf(__fsub_rn(p, bf2f(h))));
        }
        {
            uint32_t* w0 = reinterpret_cast<uint32_t*>(pt[0]);
            uint32_t* w1 = reinterpret_cast<uint32_t*>(pt[1]);
            const uint32_t ia = g * (MLM_PROW / 2) + warp * 4u + t, ib = ia + 8u * (MLM_PROW / 2);
            w0[ia] = mlm_pack(ph[0], ph[1]);
            w0[ib] = mlm_pack(ph[2], ph[3]);
            w1[ia] = mlm_pack(pl[0], pl[1]);
            w1[ib] = mlm_pack(pl[2], pl[3]);
        }
        __syncthreads();

        // p_hi and p_lo as A, for the two k16 steps of the tile's keys.
        uint32_t ah[2][4], al[2][4];
#pragma unroll
        for (uint32_t ks = 0; ks < 2; ++ks) {
            const uint32_t w = g * (MLM_PROW / 2) + 8u * ks + t, w8 = w + 8u * (MLM_PROW / 2);
            ah[ks][0] = pt0[w];
            ah[ks][1] = pt0[w8];
            ah[ks][2] = pt0[w + 4u];
            ah[ks][3] = pt0[w8 + 4u];
            al[ks][0] = pt1[w];
            al[ks][1] = pt1[w8];
            al[ks][2] = pt1[w + 4u];
            al[ks][3] = pt1[w8 + 4u];
        }
#pragma unroll
        for (uint32_t i = 0; i < MLM_NT; ++i) {
            const uint32_t nt = warp + MLM_WARPS * i;
            if (nt > ntl) continue;
            o[i][0] = __fmul_rn(o[i][0], alpha_a);
            o[i][1] = __fmul_rn(o[i][1], alpha_a);
            o[i][2] = __fmul_rn(o[i][2], alpha_b);
            o[i][3] = __fmul_rn(o[i][3], alpha_b);
#pragma unroll
            for (uint32_t ks = 0; ks < 2; ++ks) {
                const uint32_t kk = 16u * ks + 2u * t;
                uint32_t b0, b1;
                if (nt < ntl) {
                    const bf16* col = tile + 8u * nt + g;
                    b0 = mlm_pack(mlm_bits(col[kk * stride]), mlm_bits(col[(kk + 1u) * stride]));
                    b1 = mlm_pack(mlm_bits(col[(kk + 8u) * stride]), mlm_bits(col[(kk + 9u) * stride]));
                } else {
                    b0 = mlm_pack(k0 + kk < n ? MLM_ONE : 0u, k0 + kk + 1u < n ? MLM_ONE : 0u);
                    b1 = mlm_pack(k0 + kk + 8u < n ? MLM_ONE : 0u, k0 + kk + 9u < n ? MLM_ONE : 0u);
                }
                mma_bf16(o[i], ah[ks], b0, b1);
                mma_bf16(o[i], al[ks], b0, b1);
            }
        }
    }

    const size_t row = MLM_STATE_HEAD + kv_lora;
    float* st_a = state + (((size_t)r * heads + (va ? ha : 0u)) * nsplits + y) * row;
    float* st_b = state + (((size_t)r * heads + (vb ? hb : 0u)) * nsplits + y) * row;
#pragma unroll
    for (uint32_t i = 0; i < MLM_NT; ++i) {
        const uint32_t nt = warp + MLM_WARPS * i;
        if (nt < ntl) {
            const uint32_t c = MLM_STATE_HEAD + 8u * nt + 2u * t;
            if (va) {
                st_a[c] = o[i][0];
                st_a[c + 1u] = o[i][1];
            }
            if (vb) {
                st_b[c] = o[i][2];
                st_b[c + 1u] = o[i][3];
            }
        } else if (nt == ntl && t == 0) {
            // Column 0 of the ones tile: l of rows g and g + 8.
            if (va) {
                st_a[0] = m_a;
                st_a[1] = o[i][0];
                st_a[2] = 0.f;
                st_a[3] = 0.f;
            }
            if (vb) {
                st_b[0] = m_b;
                st_b[1] = o[i][2];
                st_b[2] = 0.f;
                st_b[3] = 0.f;
            }
        }
    }
}

// Grid (heads, rows), block 256: mla.cu's merge, with the ceil(n / split_keys) splits that hold a key. The
// one with the largest m has l >= 1 (its own maximum adds p = 1 in the ones column), so the sum is at least 1.
extern "C" __global__ void __launch_bounds__(256)
    x0ne_mla_mma_merge_v_bf16(const float* __restrict__ state, const bf16* __restrict__ wkv_b, bf16* __restrict__ out,
                              const uint32_t* __restrict__ pos0, uint32_t heads, uint32_t kv_lora, uint32_t nope,
                              uint32_t v, uint32_t max_ctx, uint32_t split_keys) {
    __shared__ float ctx[MLM_MAX_LORA];
    __shared__ float fac[MLM_MAX_SPLITS];
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    const uint32_t n = min(pos0[0] + r + 1u, max_ctx);
    const uint32_t nsplits = (max_ctx + split_keys - 1u) / split_keys;
    const uint32_t used = (n + split_keys - 1u) / split_keys;
    const size_t stride = MLM_STATE_HEAD + kv_lora;
    const float* st = state + ((size_t)r * heads + h) * nsplits * stride;
    float mx = -INFINITY;
    for (uint32_t y = 0; y < used; ++y) mx = fmaxf(mx, st[y * stride]);
    for (uint32_t y = threadIdx.x; y < used; y += blockDim.x) fac[y] = expf(st[y * stride] - mx);
    __syncthreads();
    float sum = 0.f;
    for (uint32_t y = 0; y < used; ++y) sum = fmaf(st[y * stride + 1], fac[y], sum);
    const float inv = inv_l(sum);
    for (uint32_t c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float a = 0.f;
        for (uint32_t y = 0; y < used; ++y) a = fmaf(st[y * stride + MLM_STATE_HEAD + c], fac[y], a);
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

// ---- The prefill's split kernel ----
// x0ne_mla_mma_split_f32's arguments, grid and order (refs/thresholds-ml3.json, kernel_mla_mma.order and
// kernel_mla_mma_prefill.order): per (16 heads, split, row), 8 warps. What differs is where operands are read and
// which warp issues which chain:
//   - the A rows of the block's 16 heads are staged once in shared memory, for every tile of the split;
//   - every A and B operand is read by ldmatrix, the same 32-bit words the decode loads one by one;
//   - warp w < 4 issues the hi steps (accumulators 0 to 7) of keys 8w .. 8w + 7, warp w + 4 the residual chain
//     (accumulator 8) of the same keys and hands it over through shared memory before the tree;
//   - the n8 tiles of the latent sum are dealt over the 8 warps (tile w, w + 8, ...), the ones tile included;
//   - the next tile of keys is loaded into registers while the current one is used.
#define MLM_PF_WARPS 8
#define MLM_AROW (3 * MLM_MAX_LORA + MLM_MAX_ROPE + MLM_PAD)
#define MLM_PF_A_BYTES (MLM_HEADS * MLM_AROW * 2)
#define MLM_PF_TILE_BYTES (MLM_TILE * MLM_ROW * 2)
#define MLM_PF_PT_BYTES (2 * MLM_HEADS * MLM_PROW * 2)
#define MLM_PF_RED_BYTES (MLM_WARPS * MLM_HEADS * 4)
#define MLM_PF_XCH_BYTES (MLM_WARPS * 32 * 4 * 4)
// crates/kernels/src/lib.rs, MLM_PF_SMEM: the bytes every launch passes.
#define MLM_PF_SMEM (MLM_PF_A_BYTES + MLM_PF_TILE_BYTES + MLM_PF_PT_BYTES + MLM_PF_RED_BYTES + MLM_PF_XCH_BYTES)
static_assert(MLM_PF_SMEM == 93696, "MLM_PF_SMEM differs from crates/kernels/src/lib.rs");
// n8 tiles of the latent sum per warp, the ones tile included: (512 / 8 + 1) over 8 warps.
#define MLM_PF_NT 9
// 16-byte words of a tile of keys per thread: 32 keys x (512 + 64) / 8 over 256 threads.
#define MLM_PF_PRE 9

__device__ __forceinline__ void mlm_ldsm_x2(uint32_t (&r)[4], const bf16* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
    r[2] = 0u;
    r[3] = 0u;
}

// Grid (ceil(heads / 16), ceil(max_ctx / split_keys) x rows), block 256 (8 warps), MLM_PF_SMEM bytes of dynamic
// shared memory. Splits past the row's last key write nothing.
extern "C" __global__ void __launch_bounds__(256, 1)
    x0ne_mla_mma_prefill_split_f32(const bf16* __restrict__ qa, const bf16* __restrict__ cache,
                                   float* __restrict__ state, const uint32_t* __restrict__ pos0, uint32_t heads,
                                   uint32_t kv_lora, uint32_t rope, uint32_t max_ctx, uint32_t split_keys,
                                   float scale) {
    extern __shared__ __align__(16) unsigned char mlm_smem[];
    uint32_t dyn;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
    if (dyn < MLM_PF_SMEM) __trap();
    bf16* as = reinterpret_cast<bf16*>(mlm_smem);
    bf16* tile = reinterpret_cast<bf16*>(mlm_smem + MLM_PF_A_BYTES);
    bf16* pt0 = reinterpret_cast<bf16*>(mlm_smem + MLM_PF_A_BYTES + MLM_PF_TILE_BYTES);
    bf16* pt1 = pt0 + MLM_HEADS * MLM_PROW;
    float* red = reinterpret_cast<float*>(mlm_smem + MLM_PF_A_BYTES + MLM_PF_TILE_BYTES + MLM_PF_PT_BYTES);
    float* xch = red + MLM_WARPS * MLM_HEADS;

    const uint32_t width = kv_lora + rope, stride = width + MLM_PAD;
    const uint32_t arow = 3u * kv_lora + rope, astride = arow + MLM_PAD;
    const uint32_t nsplits = (max_ctx + split_keys - 1u) / split_keys;
    const uint32_t r = blockIdx.y / nsplits, y = blockIdx.y % nsplits;
    const uint32_t n = min(pos0[0] + r + 1u, max_ctx);
    const uint32_t k_begin = y * split_keys;
    if (k_begin >= n) return;  // block-uniform
    const uint32_t k_end = min(k_begin + split_keys, n);
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    // Keys 8 kg .. 8 kg + 7 of a tile: the hi steps on warp kg, the residual chain on warp kg + 4.
    const uint32_t kg = warp & 3u;
    const bool resid = warp >= 4u;
    const uint32_t h0 = blockIdx.x * MLM_HEADS;
    const uint32_t ha = h0 + g, hb = ha + 8u;
    const bool va = ha < heads, vb = hb < heads;
    const uint32_t nsteps = kv_lora / 16u, m_hi = nsteps + rope / 16u, ntl = kv_lora / 8u;
    const uint32_t vec = width / 8u;

    // The A rows of heads h0 .. h0 + 15, once; a head past the count as zeros (the decode reads zeros).
    {
        const uint32_t avec = arow / 8u;
        for (uint32_t i = threadIdx.x; i < MLM_HEADS * avec; i += blockDim.x) {
            const uint32_t m = i / avec, c = i % avec;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (h0 + m < heads)
                val = *reinterpret_cast<const uint4*>(qa + ((size_t)r * heads + h0 + m) * arow + c * 8u);
            *reinterpret_cast<uint4*>(as + m * astride + c * 8u) = val;
        }
    }
    // A tile of keys from k0 into registers, keys at or past n as zeros (the decode stages zeros), then into the
    // shared tile.
    uint4 pre[MLM_PF_PRE];
    auto fetch = [&](uint32_t k0) {
#pragma unroll
        for (uint32_t i = 0; i < MLM_PF_PRE; ++i) {
            const uint32_t idx = threadIdx.x + i * 256u;
            pre[i] = make_uint4(0u, 0u, 0u, 0u);
            if (idx < MLM_TILE * vec) {
                const uint32_t j = idx / vec, c = idx % vec;
                if (k0 + j < n) pre[i] = *reinterpret_cast<const uint4*>(cache + (size_t)(k0 + j) * width + c * 8u);
            }
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (uint32_t i = 0; i < MLM_PF_PRE; ++i) {
            const uint32_t idx = threadIdx.x + i * 256u;
            if (idx < MLM_TILE * vec) {
                const uint32_t j = idx / vec, c = idx % vec;
                *reinterpret_cast<uint4*>(tile + j * stride + c * 8u) = pre[i];
            }
        }
    };
    fetch(k_begin);
    stage();

    // ldmatrix rows: lane L gives row L % 8 of matrix L / 8. Keys: row 8 kg + L % 8, columns + 8 (L / 8). A: head
    // row L % 8 (+ 8 for the matrices 1 and 3), columns + 8 for the matrices 2 and 3.
    const bf16* brow = tile + (kg * 8u + (lane & 7u)) * stride + (lane >> 3) * 8u;
    const bf16* arw = as + ((lane & 7u) + 8u * ((lane >> 3) & 1u)) * astride + 8u * (lane >> 4);
    const uint32_t* pw0 = reinterpret_cast<const uint32_t*>(pt0);
    const uint32_t* pw1 = reinterpret_cast<const uint32_t*>(pt1);

    float m_a = -INFINITY, m_b = -INFINITY;
    float o[MLM_PF_NT][4];
#pragma unroll
    for (uint32_t i = 0; i < MLM_PF_NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    for (uint32_t k0 = k_begin; k0 < k_end; k0 += MLM_TILE) {
        __syncthreads();
        const bool more = k0 + MLM_TILE < k_end;
        if (more) fetch(k0 + MLM_TILE);

        float acc[8][4];
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        if (!resid) {
            // Hi step s to accumulator s mod 8, the steps of an accumulator in increasing s.
            for (uint32_t s0 = 0; s0 < m_hi; s0 += 8u) {
#pragma unroll
                for (uint32_t u = 0; u < 8; u += 2) {
                    const uint32_t s = s0 + u;
                    if (s < m_hi) {
                        uint32_t b[4], a[4];
                        if (s + 1u < m_hi)
                            ldsm_x4(b, brow + 16u * s);
                        else
                            mlm_ldsm_x2(b, brow + 16u * s);
                        ldsm_x4(a, arw + (s < nsteps ? 16u * s : 2u * kv_lora + 16u * s));
                        mma_bf16(acc[u], a, b[0], b[1]);
                        if (s + 1u < m_hi) {
                            const uint32_t s1 = s + 1u;
                            ldsm_x4(a, arw + (s1 < nsteps ? 16u * s1 : 2u * kv_lora + 16u * s1));
                            mma_bf16(acc[u + 1], a, b[2], b[3]);
                        }
                    }
                }
            }
        } else {
            // The residual chain, accumulator 8: mid then lo of each latent step, in increasing order.
            for (uint32_t i = 0; i < nsteps; i += 2u) {
                uint32_t b[4], a[4];
                ldsm_x4(b, brow + 16u * i);
                ldsm_x4(a, arw + kv_lora + 16u * i);
                mma_bf16(acc[0], a, b[0], b[1]);
                ldsm_x4(a, arw + 2u * kv_lora + 16u * i);
                mma_bf16(acc[0], a, b[0], b[1]);
                ldsm_x4(a, arw + kv_lora + 16u * (i + 1u));
                mma_bf16(acc[0], a, b[2], b[3]);
                ldsm_x4(a, arw + 2u * kv_lora + 16u * (i + 1u));
                mma_bf16(acc[0], a, b[2], b[3]);
            }
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) xch[(kg * 32u + lane) * 4u + e] = acc[0][e];
        }
        __syncthreads();

        float sc[4];
        if (!resid) {
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) {
                const float a8 = xch[(kg * 32u + lane) * 4u + e];
                const float lo4 = __fadd_rn(__fadd_rn(acc[0][e], acc[1][e]), __fadd_rn(acc[2][e], acc[3][e]));
                const float hi4 = __fadd_rn(__fadd_rn(acc[4][e], acc[5][e]), __fadd_rn(acc[6][e], acc[7][e]));
                const float s = __fmul_rn(__fadd_rn(__fadd_rn(lo4, hi4), a8), scale);
                sc[e] = (k0 + kg * 8u + 2u * t + (e & 1u) < n) ? s : -INFINITY;
            }
            // The tile's largest score per head: the quad, then the 4 key groups (max is exact in any order).
            float mx_a = fmaxf(sc[0], sc[1]), mx_b = fmaxf(sc[2], sc[3]);
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
            if (t == 0) {
                red[kg * MLM_HEADS + g] = mx_a;
                red[kg * MLM_HEADS + g + 8u] = mx_b;
            }
        }
        __syncthreads();
        const float* ra = red + g;
        const float* rb = red + g + 8u;
        const float mn_a = fmaxf(m_a, fmaxf(fmaxf(ra[0], ra[MLM_HEADS]), fmaxf(ra[2 * MLM_HEADS], ra[3 * MLM_HEADS])));
        const float mn_b = fmaxf(m_b, fmaxf(fmaxf(rb[0], rb[MLM_HEADS]), fmaxf(rb[2 * MLM_HEADS], rb[3 * MLM_HEADS])));
        const float alpha_a = expf(m_a - mn_a), alpha_b = expf(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        if (!resid) {
            uint32_t ph[4], pl[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) {
                const bool live = k0 + kg * 8u + 2u * t + (e & 1u) < n;
                const float p = live ? expf(sc[e] - (e < 2 ? mn_a : mn_b)) : 0.f;
                const bf16 h = f2bf(p);
                ph[e] = mlm_bits(h);
                pl[e] = mlm_bits(f2bf(__fsub_rn(p, bf2f(h))));
            }
            uint32_t* w0 = reinterpret_cast<uint32_t*>(pt0);
            uint32_t* w1 = reinterpret_cast<uint32_t*>(pt1);
            const uint32_t ia = g * (MLM_PROW / 2) + kg * 4u + t, ib = ia + 8u * (MLM_PROW / 2);
            w0[ia] = mlm_pack(ph[0], ph[1]);
            w0[ib] = mlm_pack(ph[2], ph[3]);
            w1[ia] = mlm_pack(pl[0], pl[1]);
            w1[ib] = mlm_pack(pl[2], pl[3]);
        }
        __syncthreads();

        // p_hi and p_lo as A, for the two k16 steps of the tile's keys.
        uint32_t ah[2][4], al[2][4];
#pragma unroll
        for (uint32_t ks = 0; ks < 2; ++ks) {
            const uint32_t w = g * (MLM_PROW / 2) + 8u * ks + t, w8 = w + 8u * (MLM_PROW / 2);
            ah[ks][0] = pw0[w];
            ah[ks][1] = pw0[w8];
            ah[ks][2] = pw0[w + 4u];
            ah[ks][3] = pw0[w8 + 4u];
            al[ks][0] = pw1[w];
            al[ks][1] = pw1[w8];
            al[ks][2] = pw1[w + 4u];
            al[ks][3] = pw1[w8 + 4u];
        }
#pragma unroll
        for (uint32_t i = 0; i < MLM_PF_NT; ++i) {
            const uint32_t nt = warp + MLM_PF_WARPS * i;
            if (nt > ntl) continue;
            o[i][0] = __fmul_rn(o[i][0], alpha_a);
            o[i][1] = __fmul_rn(o[i][1], alpha_a);
            o[i][2] = __fmul_rn(o[i][2], alpha_b);
            o[i][3] = __fmul_rn(o[i][3], alpha_b);
            uint32_t b[4];
            if (nt < ntl) {
                // Keys 0 .. 31 of the latent columns 8 nt .. 8 nt + 7: b0, b1 of the two k16 steps.
                ldsm_x4_trans(b, tile + lane * stride + 8u * nt);
            } else {
                b[0] = mlm_pack(k0 + 2u * t < n ? MLM_ONE : 0u, k0 + 2u * t + 1u < n ? MLM_ONE : 0u);
                b[1] = mlm_pack(k0 + 2u * t + 8u < n ? MLM_ONE : 0u, k0 + 2u * t + 9u < n ? MLM_ONE : 0u);
                b[2] = mlm_pack(k0 + 2u * t + 16u < n ? MLM_ONE : 0u, k0 + 2u * t + 17u < n ? MLM_ONE : 0u);
                b[3] = mlm_pack(k0 + 2u * t + 24u < n ? MLM_ONE : 0u, k0 + 2u * t + 25u < n ? MLM_ONE : 0u);
            }
            mma_bf16(o[i], ah[0], b[0], b[1]);
            mma_bf16(o[i], al[0], b[0], b[1]);
            mma_bf16(o[i], ah[1], b[2], b[3]);
            mma_bf16(o[i], al[1], b[2], b[3]);
        }
        __syncthreads();
        if (more) stage();
    }

    const size_t row = MLM_STATE_HEAD + kv_lora;
    float* st_a = state + (((size_t)r * heads + (va ? ha : 0u)) * nsplits + y) * row;
    float* st_b = state + (((size_t)r * heads + (vb ? hb : 0u)) * nsplits + y) * row;
#pragma unroll
    for (uint32_t i = 0; i < MLM_PF_NT; ++i) {
        const uint32_t nt = warp + MLM_PF_WARPS * i;
        if (nt < ntl) {
            const uint32_t c = MLM_STATE_HEAD + 8u * nt + 2u * t;
            if (va) {
                st_a[c] = o[i][0];
                st_a[c + 1u] = o[i][1];
            }
            if (vb) {
                st_b[c] = o[i][2];
                st_b[c + 1u] = o[i][3];
            }
        } else if (nt == ntl && t == 0) {
            // Column 0 of the ones tile: l of rows g and g + 8.
            if (va) {
                st_a[0] = m_a;
                st_a[1] = o[i][0];
                st_a[2] = 0.f;
                st_a[3] = 0.f;
            }
            if (vb) {
                st_b[0] = m_b;
                st_b[1] = o[i][2];
                st_b[2] = 0.f;
                st_b[3] = 0.f;
            }
        }
    }
}
