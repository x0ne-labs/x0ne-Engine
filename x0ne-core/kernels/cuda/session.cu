// The session batch: the live rows of one client's requests stepped together, not
// blind. Each request (a lane) owns pages of X0NE_SESSION_PAGE positions of K/V named by its row of
// the page table; every kernel here reads only the pages of the rows it serves, up to each row's own
// position, and its per-row arithmetic is the same whatever the other rows: the bits of a row do not
// depend on how many rows run, which ones, or where a row sits (the batch invariance the engine is
// tested for).
//
// K/V layout: pages of [layer][k|v][X0NE_SESSION_PAGE][kv_dim] bf16, page_stride bf16 apart; a
// kernel gets `kv` at its layer in page 0, so that page p of that layer starts at
// kv + p * page_stride, its V X0NE_SESSION_PAGE * kv_dim after its K. The page table holds
// `table_stride` words per lane; position x of lane l is in page table[l * table_stride + x / PAGE]
// at row x % PAGE. Every kernel takes the pool's page count `npages` and refuses a page word at or
// past it (X0NE_SESSION_NO_PAGE among them): it reads and writes nothing through it, and an attention
// whose row needs such a page writes NaN for that row, so that its lane's word is the failed word.
// A lane's capacity is table_stride * PAGE positions, counted without a 32-bit wrap
// (session_capacity); an attention row at a position at or past it reads the keys of the whole
// capacity, as a row at its last position (the K/V write of such a row writes nothing).
//
// The input block the host copies before each step, u32 words, for W decode rows and chunks of up
// to C rows:
//   [0, W)            op of decode row r: 0 none, 1 next token from the device (the lane's last
//                     argmax), 2 from the host
//   [W, 2W)           lane of row r
//   [2W, 3W)          position of row r
//   [3W, 4W)          the host's token of row r (op 2)
//   [4W, 4W + 4)      the chunk descriptor {lane, offset, rows, last}; lane X0NE_SESSION_NO_LANE
//                     when the step has no chunk
//   [4W + 4, 4W + 4 + C)  the chunk's tokens
//   then the page table, lanes x table_stride words
#include "x0ne_kernels.h"

#define X0NE_SESSION_OP_DEVICE 1u
#define X0NE_SESSION_OP_HOST 2u

// grid (ceil((rows + chunk) / 128)), block 128: thread r < rows feeds decode row r (its token,
// lane and position), thread rows + c chunk row c. A row with no request gets token 0, lane
// X0NE_SESSION_NO_LANE and position 0; its K/V is never written and its attention reads nothing.
extern "C" __global__ void x0ne_session_feed_u32(const uint32_t* __restrict__ in, const uint32_t* __restrict__ next_tok,
                                                 uint32_t* __restrict__ dec_tokens, uint32_t* __restrict__ dec_lane,
                                                 uint32_t* __restrict__ dec_pos, uint32_t* __restrict__ chunk_tokens,
                                                 uint32_t* __restrict__ chunk_lane, uint32_t* __restrict__ chunk_pos,
                                                 uint32_t w, uint32_t rows, uint32_t chunk, uint32_t lanes) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const uint32_t op = in[r], lane = in[w + r];
        const bool live = (op == X0NE_SESSION_OP_DEVICE || op == X0NE_SESSION_OP_HOST) && lane < lanes;
        uint32_t t = 0;
        if (live) t = op == X0NE_SESSION_OP_DEVICE ? next_tok[lane] : in[3 * w + r];
        dec_tokens[r] = t;
        dec_lane[r] = live ? lane : X0NE_SESSION_NO_LANE;
        dec_pos[r] = live ? in[2 * w + r] : 0u;
    } else if (r < rows + chunk) {
        const uint32_t c = r - rows;
        const uint32_t lane = in[4 * w], offset = in[4 * w + 1], n = in[4 * w + 2];
        const bool live = lane < lanes && c < n;
        chunk_tokens[c] = live ? in[4 * w + 4 + c] : 0u;
        chunk_lane[c] = live ? lane : X0NE_SESSION_NO_LANE;
        chunk_pos[c] = live ? offset + c : 0u;
    }
}

// The page of position x of lane `lane`, or X0NE_SESSION_NO_PAGE when the lane is not one, the
// position lies past its row of the table, or the table names a page at or past the pool's npages.
__device__ __forceinline__ uint32_t session_page(const uint32_t* __restrict__ table, uint32_t lane, uint32_t x,
                                                 uint32_t lanes, uint32_t table_stride, uint32_t npages) {
    const uint32_t i = x / X0NE_SESSION_PAGE;
    if (lane >= lanes || i >= table_stride) return X0NE_SESSION_NO_PAGE;
    const uint32_t page = table[(size_t)lane * table_stride + i];
    return page < npages ? page : X0NE_SESSION_NO_PAGE;
}

// The positions a lane's row of the page table names, table_stride pages of X0NE_SESSION_PAGE, as far
// as a 32-bit position counts them. The product is taken in 64 bits: in 32 it wraps, and a table of
// 2^32 / X0NE_SESSION_PAGE words would give its lane no position at all, one word more a single page.
// The result stops at the last whole page under 2^32, the largest capacity the entry points accept
// (Kernels::session_decode and session_prefill refuse a table_stride past it): a count of keys taken
// under it is rounded up to a tile without a wrap.
__device__ __forceinline__ uint32_t session_capacity(uint32_t table_stride) {
    constexpr uint64_t TOP = 0xFFFFFFFFull / X0NE_SESSION_PAGE * X0NE_SESSION_PAGE;
    const uint64_t cap = (uint64_t)table_stride * X0NE_SESSION_PAGE;
    return (uint32_t)(cap < TOP ? cap : TOP);
}

// min(a + b, top) with the sum in 64 bits: a position past its lane's capacity is read as the
// capacity's last one whatever its value, also when the 32-bit sum would wrap.
__device__ __forceinline__ uint32_t session_sum(uint32_t a, uint32_t b, uint32_t top) {
    const uint64_t s = (uint64_t)a + b;
    return s < top ? (uint32_t)s : top;
}

// Per-head RMSNorm of q and k, RoPE, and the K/V write of each row at its own lane and position,
// the arithmetic of x0ne_qk_norm_rope_kv_write_rows_bf16. Every row writes its q; a row with no
// lane (X0NE_SESSION_NO_LANE) or whose position has no page in the pool (session_page) writes no K/V.
// grid (q_heads + kv_heads, rows), block 64.
extern "C" __global__ void x0ne_session_kv_write_bf16(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm,
                                                      const bf16* __restrict__ k_norm,
                                                      const float* __restrict__ inv_freq, bf16* __restrict__ q_out,
                                                      bf16* __restrict__ kv, const uint32_t* __restrict__ table,
                                                      const uint32_t* __restrict__ row_lane,
                                                      const uint32_t* __restrict__ row_pos, uint32_t q_heads,
                                                      uint32_t kv_heads, uint32_t lanes, uint32_t table_stride,
                                                      uint32_t page_stride, uint32_t npages, float eps) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, HALF = HD / 2;
    __shared__ float sh[32];
    const uint32_t head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD, qkv_dim = q_dim + 2 * kv_dim;
    const uint32_t lane = row_lane[row], pos = row_pos[row];
    const bool is_q = head < q_heads;
    const uint32_t kh = is_q ? 0 : head - q_heads;
    const bf16* src = qkv + (size_t)row * qkv_dim + (is_q ? head * HD : q_dim + kh * HD);
    const bf16* nw = is_q ? q_norm : k_norm;

    const float a = bf2f(src[i]), b = bf2f(src[i + HALF]);
    const float total = block_sum(a * a + b * b, sh);
    const float scale = 1.0f / sqrtf(total / (float)HD + eps);
    const float na = a * scale * bf2f(nw[i]);
    const float nb = b * scale * bf2f(nw[i + HALF]);
    float s, c;
    sincosf((float)pos * inv_freq[i], &s, &c);
    const float ra = na * c - nb * s;
    const float rb = nb * c + na * s;

    if (is_q) {
        bf16* d = q_out + (size_t)row * q_dim + head * HD;
        d[i] = f2bf(ra);
        d[i + HALF] = f2bf(rb);
        return;
    }
    const uint32_t page = session_page(table, lane, pos, lanes, table_stride, npages);
    if (page == X0NE_SESSION_NO_PAGE) return;  // block-uniform
    bf16* kd = kv + (size_t)page * page_stride + (size_t)(pos % X0NE_SESSION_PAGE) * kv_dim + kh * HD;
    kd[i] = f2bf(ra);
    kd[i + HALF] = f2bf(rb);
    const bf16* vs = qkv + (size_t)row * qkv_dim + q_dim + kv_dim + kh * HD;
    bf16* vd = kd + (size_t)X0NE_SESSION_PAGE * kv_dim;
    vd[i] = vs[i];
    vd[i + HALF] = vs[i + HALF];
}

// Decode attention of every row in one launch, each over the keys 0..row_pos[r] of its own lane:
// the split-K of split_group<G> (attention.cu), same tiles, slices, arithmetic and order, with tile
// t of a row read from page table[lane][t] (a page is one tile: X0NE_SESSION_PAGE equals
// X0NE_SPLIT_TILE). grid (rows * kv_heads, P), block 128: block (x, y) serves kv head x % kv_heads
// of row r = x / kv_heads and its G q heads (G = 5 for Qwen3-14B's 40 q heads over 8). Row r has its q at r * q_heads * HD, its output at the
// same place, its states at ((r * q_heads + h) * P + y) * X0NE_SPLIT_STATE and its counters at
// r * kv_heads; the last block of a (row, kv head) to finish merges its G q heads (merge_head, the
// order of x0ne_attention_merge_bf16) and sets its counter back to 0. A row with no lane reads and
// writes nothing. A tile whose page word is at or past npages is not read, and its block writes a NaN
// state, so the row's output is NaN. A warp is set aside in the block's merge only if it saw no key
// (m = -inf and l = 0); a warp whose scores were all NaN has l = NaN and is kept: a NaN in K, as in V,
// reaches the output. The split of a row's keys depends on its position and P only, never on the other
// rows: its output does not depend on them.
template <int G>
__device__ __forceinline__ void session_decode_group(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                     const uint32_t* __restrict__ table,
                                                     const uint32_t* __restrict__ row_lane,
                                                     const uint32_t* __restrict__ row_pos, float* __restrict__ state,
                                                     uint32_t* __restrict__ counter, bf16* __restrict__ out,
                                                     uint32_t kv_heads, uint32_t lanes, uint32_t table_stride,
                                                     uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                     float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, TILE_K = X0NE_SPLIT_TILE;
    static_assert(X0NE_SESSION_PAGE == X0NE_SPLIT_TILE, "a page is one tile of the split-K decode");
    constexpr uint32_t KBYTES = SPLIT_WARPS * 32 * SPLIT_KROW, ABYTES = SPLIT_WARPS * G * HD * 4;
    __shared__ __align__(16) unsigned char smem[KBYTES > ABYTES ? KBYTES : ABYTES];
    __shared__ __align__(16) float qs[G][HD];
    __shared__ float wm[SPLIT_WARPS][G], wl[SPLIT_WARPS][G];
    float(*wacc)[G][HD] = reinterpret_cast<float(*)[G][HD]>(smem);
    const uint32_t r = blockIdx.x / kv_heads, kh = blockIdx.x % kv_heads, y = blockIdx.y;
    const uint32_t kv_dim = kv_heads * HD, q_heads = kv_heads * G;
    const uint32_t lane_id = row_lane[r];
    if (lane_id >= lanes) return;  // block-uniform: a row with no request
    // The row's keys, its own included: position + 1, at most the lane's capacity (no sum to wrap).
    const uint32_t cap = session_capacity(table_stride);
    const uint32_t ctx = row_pos[r] < cap ? row_pos[r] + 1u : cap;
    const uint32_t ntiles = (ctx + TILE_K - 1) / TILE_K;
    if (y >= ntiles) return;  // block-uniform
    const uint32_t* pages = table + (size_t)lane_id * table_stride;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bf16* qr = q + (size_t)r * q_heads * HD;
    for (uint32_t i = threadIdx.x; i < G * HD; i += blockDim.x)
        qs[i / HD][i % HD] = bf2f(qr[(size_t)kh * G * HD + i]) * scale;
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
    bool bad = false;  // block-uniform: a tile of this block has no page in the pool
    for (uint32_t t = y; t < ntiles; t += splits) {
        const uint32_t page = pages[t];
        if (page >= npages) {  // block-uniform: never for a request's own keys (the host's book)
            bad = true;
            continue;
        }
        const uint32_t base = t * TILE_K + warp * 32;
        if (base >= ctx) continue;  // warp-uniform: part of the last tile
        const bf16* k_cache = kv + (size_t)page * page_stride;
        const bf16* v_cache = k_cache + (size_t)TILE_K * kv_dim;
        const uint32_t in_page = warp * 32;  // base - t * TILE_K
        const uint32_t n = min(32u, ctx - base);
        // K rows base + r, r = 2 i + lane / 16, 16 bytes at (lane % 16) * 16; rows past ctx are
        // zero-filled (no global read).
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t rr = 2 * i + (lane >> 4), col = (lane & 15) * 16;
            const bool in = rr < n;
            const bf16* src = k_cache + (size_t)(in_page + (in ? rr : 0)) * kv_dim + kh * HD;
            cp_async16(kw + rr * SPLIT_KROW + col, reinterpret_cast<const unsigned char*>(src) + col, in ? 16u : 0u);
        }
        // V rows base + j: a whole row per load, dims lane * 4 .. lane * 4 + 3.
        uint2 vv[32];
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j)
            vv[j] = j < n ? *reinterpret_cast<const uint2*>(v_cache + (size_t)(in_page + j) * kv_dim + kh * HD + lane * 4)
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
    float* st_row = state + (size_t)r * q_heads * splits * X0NE_SPLIT_STATE;
    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float mx = -INFINITY;
            for (int w = 0; w < SPLIT_WARPS; ++w) mx = fmaxf(mx, wm[w][g]);
            float sum = 0.f, a = 0.f;
            for (int w = 0; w < SPLIT_WARPS; ++w) {
                if (wm[w][g] == -INFINITY && wl[w][g] == 0.f) continue;  // warp saw no key (all NaN: l NaN, kept)
                const float f = expf(wm[w][g] - mx);
                sum += wl[w][g] * f;
                a += wacc[w][g][threadIdx.x] * f;
            }
            if (bad) {
                mx = __int_as_float(0x7fc00000);
                sum = mx;
                a = mx;
            }
            float* st = st_row + ((size_t)(kh * G + g) * splits + y) * X0NE_SPLIT_STATE;
            st[4 + threadIdx.x] = a;
            if (threadIdx.x == 0) {
                st[0] = mx;
                st[1] = sum;
            }
        }
    }
    __shared__ uint32_t last;
    const uint32_t active = min(splits, ntiles);
    uint32_t* cnt = counter + (size_t)r * kv_heads + kh;
    __threadfence();  // this block's states, visible to the block that merges
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == active - 1;
    __syncthreads();
    if (!last) return;  // block-uniform
    __threadfence();
    bf16* out_r = out + (size_t)r * q_heads * HD;
    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint32_t h = kh * G + g;
            merge_head(st_row + (size_t)h * splits * X0NE_SPLIT_STATE, out_r + (size_t)h * HD, active, threadIdx.x);
        }
    }
    if (threadIdx.x == 0) *cnt = 0;  // ready for the next step
}

#define X0NE_SESSION_DECODE(G)                                                                                       \
    extern "C" __global__ void x0ne_session_decode_g##G##_bf16(                                                      \
        const bf16* __restrict__ q, const bf16* __restrict__ kv, const uint32_t* __restrict__ table,                \
        const uint32_t* __restrict__ row_lane, const uint32_t* __restrict__ row_pos, float* __restrict__ state,     \
        uint32_t* __restrict__ counter, bf16* __restrict__ out, uint32_t kv_heads, uint32_t lanes,                  \
        uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits, float scale) {               \
        session_decode_group<G>(q, kv, table, row_lane, row_pos, state, counter, out, kv_heads, lanes, table_stride, \
                                page_stride, npages, splits, scale);                                                 \
    }
X0NE_SESSION_DECODE(1)
X0NE_SESSION_DECODE(2)
X0NE_SESSION_DECODE(4)
X0NE_SESSION_DECODE(5)
X0NE_SESSION_DECODE(8)

// Keys tile * 64 .. tile * 64 + 63 of kv head kh of one lane into shared memory, as mma_load_tile
// (attention.cu) reads them from a contiguous cache: the tile lies in page pages[tile / 2], at row
// (tile % 2) * 64 of it, K or V by `v_off` (0 or PAGE * kv_dim); keys at or beyond nk, and every key
// of a page at or past npages, are zero-filled (never read from global memory).
__device__ __forceinline__ void session_load_tile(bf16 (*dst)[X0NE_HEAD_DIM + MMA_PAD], const bf16* __restrict__ kv,
                                                  const uint32_t* __restrict__ pages, uint32_t tile, uint32_t nk,
                                                  uint32_t kv_dim, uint32_t kh, uint32_t page_stride,
                                                  uint32_t npages, uint32_t v_off) {
    static_assert(X0NE_SESSION_PAGE == 2 * MMA_KEYS, "a page holds two tiles of the tensor-core prefill");
    const uint32_t page = pages[tile / 2];
    const bf16* base = kv + (size_t)page * page_stride + v_off + (size_t)(tile % 2) * MMA_KEYS * kv_dim;
#pragma unroll
    for (uint32_t i = 0; i < MMA_KEYS * X0NE_HEAD_DIM * 2 / 16 / 128; ++i) {
        const uint32_t c = threadIdx.x + i * 128, row = c >> 4, col = (c & 15) * 8;
        const uint32_t key = tile * MMA_KEYS + row;
        const bool in = key < nk && page < npages;
        cp_async16(&dst[row][col], (in ? base + (size_t)row * kv_dim : kv) + kh * X0NE_HEAD_DIM + col, in ? 16u : 0u);
    }
}

// Prefill of one chunk of one lane on the tensor cores: x0ne_attention_prefill_mma_bf16
// (attention.cu), its tiles, masks, online softmax, order and roundings, with the chunk read from
// the descriptor desc = {lane, offset, rows, last} on the GPU and K/V tiles from the lane's pages
// (session_load_tile). Row r sits at position offset + r and is causal over keys 0..offset + r, at
// most the lane's capacity (session_capacity, session_sum: that kernel's min(p0 + r, max_ctx - 1)
// with no sum that wraps).
// grid (q_heads, ceil(C / 64)) for chunks of at most C rows, block 128: blocks whose first row is
// at or past `rows` exit; rows past `rows` compute with q = 0 and the last row's limit and are not
// stored. No descriptor lane, no work. The keys of the chunk itself are in the pages already (the
// K/V write runs first), so a row's reduction is the same whatever the chunking of its prompt
// before it, as long as the chunk boundaries are. If a tile the block reads has its page word at or
// past npages, nothing is read from that page and the block's rows are written NaN.
extern "C" __global__ void x0ne_session_prefill_bf16(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                     const uint32_t* __restrict__ table,
                                                     const uint32_t* __restrict__ desc, bf16* __restrict__ out,
                                                     uint32_t q_heads, uint32_t kv_heads, uint32_t lanes,
                                                     uint32_t table_stride, uint32_t page_stride, uint32_t npages,
                                                     float scale) {
    constexpr uint32_t HD = X0NE_HEAD_DIM;
    __shared__ __align__(16) bf16 ks[MMA_KEYS][HD + MMA_PAD];
    __shared__ __align__(16) bf16 vs[MMA_KEYS][HD + MMA_PAD];
    const uint32_t lane_id = desc[0], p0 = desc[1], rows = desc[2];
    const uint32_t rbase = blockIdx.y * MMA_ROWS;
    if (lane_id >= lanes || rows == 0 || rbase >= rows) return;  // block-uniform
    const uint32_t max_ctx = session_capacity(table_stride);
    const uint32_t* pages = table + (size_t)lane_id * table_stride;
    const uint32_t h = blockIdx.x, kh = h / (q_heads / kv_heads);
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD;
    const uint32_t v_off = X0NE_SESSION_PAGE * kv_dim;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
    const uint32_t rlast = min(rbase + MMA_ROWS - 1, rows - 1);
    const uint32_t nk = session_sum(p0, rlast + 1, max_ctx);
    const uint32_t nt = (nk + MMA_KEYS - 1) / MMA_KEYS;
    // Tiles below `full` are visible to every row of the block: no mask.
    const uint32_t qmin = session_sum(p0, rbase, max_ctx - 1);
    const uint32_t full = (qmin + 1) / MMA_KEYS;
    // Block-uniform: a tile this block reads has no page in the pool; its rows are then written NaN.
    bool bad = false;
    for (uint32_t t = 0; t < nt; t += 2) bad |= pages[t / 2] >= npages;
    // The two rows of this lane: r0 = warp * 16 + g, r1 = r0 + 8 (block-relative).
    const uint32_t r0 = rbase + warp * 16 + g, r1 = r0 + 8;
    const uint32_t lim0 = session_sum(p0, min(r0, rows - 1), max_ctx - 1);
    const uint32_t lim1 = session_sum(p0, min(r1, rows - 1), max_ctx - 1);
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
    session_load_tile(ks, kv, pages, 0, nk, kv_dim, kh, page_stride, npages, 0);
    cp_async_commit();
    for (uint32_t t = 0; t < nt; ++t) {
        cp_async_wait<0>();  // K of tile t
        __syncthreads();     // K visible; every warp is done with V of tile t - 1
        session_load_tile(vs, kv, pages, t, nk, kv_dim, kh, page_stride, npages, v_off);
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
        if (t + 1 < nt) session_load_tile(ks, kv, pages, t + 1, nk, kv_dim, kh, page_stride, npages, 0);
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
    const float nan = __int_as_float(0x7fc00000);
#pragma unroll
    for (uint32_t d = 0; d < HD / 8; ++d) {
        const uint32_t col = h * HD + d * 8 + tq * 2;
        if (r0 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * q_dim + col) =
                bad ? __floats2bfloat162_rn(nan, nan)
                    : __floats2bfloat162_rn(div_l(o[d][0], l0, inv0), div_l(o[d][1], l0, inv0));
        if (r1 < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * q_dim + col) =
                bad ? __floats2bfloat162_rn(nan, nan)
                    : __floats2bfloat162_rn(div_l(o[d][2], l1, inv1), div_l(o[d][3], l1, inv1));
    }
}

// The chunk's last row (desc[2] - 1) of `normed` into `head`, the head's input; nothing when the
// step has no chunk or the chunk is not its prompt's last (head stays as it was: zero). grid (1),
// block 256; hidden % 8 == 0.
extern "C" __global__ void x0ne_session_last_row_bf16(const uint32_t* __restrict__ desc, const bf16* __restrict__ normed,
                                                      bf16* __restrict__ head, uint32_t lanes, uint32_t hidden) {
    const uint32_t lane = desc[0], rows = desc[2], last = desc[3];
    if (lane >= lanes || rows == 0 || last == 0) return;
    const uint4* src = reinterpret_cast<const uint4*>(normed + (size_t)(rows - 1) * hidden);
    uint4* dst = reinterpret_cast<uint4*>(head);
    for (uint32_t i = threadIdx.x; i < hidden / 8; i += blockDim.x) dst[i] = src[i];
}

// The words of a step: for decode row r < rows with a lane, its argmax into words[r] and into the
// lane's next token; X0NE_SESSION_DUMMY_WORD for a row with none. With `chunk` set, the head row's
// argmax (argmax[rows]... at `head_argmax`) into words[w] and its lane's next token when the
// descriptor names a last chunk. grid (1), block 64 (rows <= 63).
extern "C" __global__ void x0ne_session_out_u32(const uint32_t* __restrict__ dec_lane,
                                                const uint32_t* __restrict__ argmax, const uint32_t* __restrict__ desc,
                                                const uint32_t* __restrict__ head_argmax,
                                                uint32_t* __restrict__ next_tok, uint32_t* __restrict__ words,
                                                uint32_t w, uint32_t rows, uint32_t chunk, uint32_t lanes) {
    const uint32_t r = threadIdx.x;
    if (r < rows) {
        const uint32_t lane = dec_lane[r];
        if (lane < lanes) {
            const uint32_t a = argmax[r];
            words[r] = a;
            next_tok[lane] = a;
        } else {
            words[r] = X0NE_SESSION_DUMMY_WORD;
        }
    } else if (r == rows && chunk != 0) {
        const uint32_t lane = desc[0], last = desc[3];
        if (lane < lanes && last != 0) {
            const uint32_t a = head_argmax[0];
            words[w] = a;
            next_tok[lane] = a;
        } else {
            words[w] = X0NE_SESSION_DUMMY_WORD;
        }
    }
}
