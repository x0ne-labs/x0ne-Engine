// Per-head RMSNorm of q and k, rotate-half RoPE, and the K/V write into the cache.
#include "x0ne_kernels.h"

// grid (q_heads + kv_heads, rows), block 64: thread i owns the pair (i, i + 64) of one head.
// Row r sits at position pos0[0] + r. Blocks of k heads also copy v. A position >= max_ctx
// writes nothing into the cache. inv_freq[i] = theta^(-2i/128), computed on the host in f32.
extern "C" __global__ void x0ne_qk_norm_rope_kv_write_bf16(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm,
                                                           const bf16* __restrict__ k_norm,
                                                           const float* __restrict__ inv_freq, bf16* __restrict__ q_out,
                                                           bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                           const uint32_t* __restrict__ pos0, uint32_t q_heads,
                                                           uint32_t kv_heads, uint32_t max_ctx, float eps) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, HALF = HD / 2;
    __shared__ float sh[32];
    const uint32_t head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD, qkv_dim = q_dim + 2 * kv_dim;
    const uint32_t pos = pos0[0] + row;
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
    if (pos >= max_ctx) return;
    bf16* kd = k_cache + (size_t)pos * kv_dim + kh * HD;
    kd[i] = f2bf(ra);
    kd[i + HALF] = f2bf(rb);
    const bf16* vs = qkv + (size_t)row * qkv_dim + q_dim + kv_dim + kh * HD;
    bf16* vd = v_cache + (size_t)pos * kv_dim + kh * HD;
    vd[i] = vs[i];
    vd[i + HALF] = vs[i + HALF];
}

// The per-row K/V write of the blind batch: the arithmetic above, with row r of qkv at its own
// slot row_slot[r] and position row_pos[r], both read on the GPU, in a cache of slots + 1 regions
// of slot_stride bf16 each (the spare region last), each region's K [cls][kv_dim] at the layer
// the caller's kv points to and its V right after. A row whose slot is not below `slots`
// (X0NE_BLIND_SPARE among them) or whose position is not below cls is a dummy row: it goes to
// the spare at position spare_base + r, which its RoPE uses as well (distinct positions per row:
// dummy rows never write the same place). Every row writes its q, one K row and one V row,
// whatever its slot and position: none is skipped. grid (q_heads + kv_heads, rows), block 64.
extern "C" __global__ void x0ne_qk_norm_rope_kv_write_rows_bf16(
    const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
    const float* __restrict__ inv_freq, bf16* __restrict__ q_out, bf16* __restrict__ kv,
    const uint32_t* __restrict__ row_slot, const uint32_t* __restrict__ row_pos, uint32_t q_heads, uint32_t kv_heads,
    uint32_t cls, uint32_t slot_stride, uint32_t slots, uint32_t spare_base, float eps) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, HALF = HD / 2;
    __shared__ float sh[32];
    const uint32_t head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const uint32_t q_dim = q_heads * HD, kv_dim = kv_heads * HD, qkv_dim = q_dim + 2 * kv_dim;
    const uint32_t want_slot = row_slot[row], want_pos = row_pos[row];
    const bool live = want_slot < slots && want_pos < cls;
    const uint32_t region = live ? want_slot : slots;
    const uint32_t pos = live ? want_pos : spare_base + row;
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
    bf16* kd = kv + (size_t)region * slot_stride + (size_t)pos * kv_dim + kh * HD;
    kd[i] = f2bf(ra);
    kd[i + HALF] = f2bf(rb);
    const bf16* vs = qkv + (size_t)row * qkv_dim + q_dim + kv_dim + kh * HD;
    bf16* vd = kd + (size_t)cls * kv_dim;
    vd[i] = vs[i];
    vd[i + HALF] = vs[i + HALF];
}

// Ministral 3's q and k, which have no norm: rotate-half RoPE whose cos and sin are multiplied
// by attention_factor in f32 (YaRN), then q, and q alone, times the query scale of its position
// (Llama 4's scale): q_scale[min(pos / scale_period, scale_blocks - 1)], a table the host
// computes in f32, constant over each block of scale_period positions; scale_period and
// scale_blocks are at least 1. inv_freq holds YaRN's frequencies, computed on the host in f32.
// Grid, rows, positions and the K/V write as x0ne_qk_norm_rope_kv_write_bf16:
// grid (q_heads + kv_heads, rows), block 64, thread i owns the pair (i, i + 64) of one head.
extern "C" __global__ void x0ne_rope_kv_write_bf16(const bf16* __restrict__ qkv, const float* __restrict__ inv_freq,
                                                   const float* __restrict__ q_scale, bf16* __restrict__ q_out,
                                                   bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                   const uint32_t* __restrict__ pos0, uint32_t q_heads,
                                                   uint32_t kv_heads, uint32_t max_ctx, uint32_t scale_period,
                                                   uint32_t scale_blocks, float attention_factor) {
    constexpr uint32_t HD = X0NE_HEAD_DIM, HALF = HD / 2;
    const uint32_t head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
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
    if (pos >= max_ctx) return;
    bf16* kd = k_cache + (size_t)pos * kv_dim + kh * HD;
    kd[i] = f2bf(ra);
    kd[i + HALF] = f2bf(rb);
    const bf16* vs = qkv + (size_t)row * qkv_dim + q_dim + kv_dim + kh * HD;
    bf16* vd = v_cache + (size_t)pos * kv_dim + kh * HD;
    vd[i] = vs[i];
    vd[i + HALF] = vs[i + HALF];
}
