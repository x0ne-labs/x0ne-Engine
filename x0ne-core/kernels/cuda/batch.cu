// The blind batch's own kernels: the feed of a step's rows, the filling of one K/V region, the
// copy of a chunk's last real row to the head, and the output box. Each one's grid, loop bounds
// and loads follow from the batch's shape only, never from the input block's values: what varies
// is chosen by selection.
//
// The input block the host copies before each step, u32 words, for S slots and chunks of P rows:
//   [0, S)          op of each slot: 0 no real row, 1 next token from the device, 2 from the host
//   [S, 2S)         the host's token of each slot (op 2)
//   [2S, 3S)        the position of each slot's decode row (0 when it has none)
//   [3S, 4S)        output flags of each slot: 1 its word, 2 its row, 4 both from the head row
//   [4S, 4S + 3)    the chunk descriptor {slot, offset, rows}; slot S when the step has no chunk
//   4S + 3          the region to fill: a slot, or S for the spare
//   4S + 4          the step's index, which picks the dummy rows' tokens
//   [4S + 5, 4S + 5 + P)  the chunk's tokens
#include "x0ne_kernels.h"

#define X0NE_BATCH_OP_DEVICE 1u
#define X0NE_BATCH_OP_HOST 2u
#define X0NE_BATCH_EMIT_WORD 1u
#define X0NE_BATCH_EMIT_ROW 2u
#define X0NE_BATCH_EMIT_HEAD 4u
#define X0NE_BATCH_DUMMY_WORD 0xFFFFFFFEu

// A 4-byte load the compiler can neither drop nor merge (a volatile one): the feed reads every word
// a row could take, the ones it sets aside included.
__device__ __forceinline__ uint32_t x0ne_batch_ld_kept(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.volatile.global.u32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
    return r;
}

// a where c holds, b elsewhere, as a bitwise mix through a mask the compiler cannot see into: both
// values are used whatever c, so neither the choice nor the loads behind a and b turn into a branch
// or a predicate (a ternary, even on volatile loads, did: SASS of 2026-12-06; and the outbox's on
// sm_90a, its loop unswitched with one copy that did not load: SASS of 2026-12-07).
__device__ __forceinline__ uint32_t x0ne_batch_pick(bool c, uint32_t a, uint32_t b) {
    uint32_t m = 0u - (uint32_t)c;
    asm("" : "+r"(m));
    return (a & m) | (b & ~m);
}

// The token of dummy row `row` at step `step`: a public sequence of real ids, so that a dummy
// row computes like a real one.
__device__ __forceinline__ uint32_t x0ne_batch_dummy_token(uint32_t step, uint32_t row, uint32_t vocab) {
    uint32_t h = step * 0x9E3779B9u ^ (row + 0x7F4A7C15u) * 0x85EBCA6Bu;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h % vocab;
}

// grid (ceil((S + P) / 128)), block 128: thread r < S feeds decode row r (its token and slot),
// thread S + c chunk row c (its token, slot and position). A row with no real token gets a dummy
// token and the spare's slot (X0NE_BLIND_SPARE). next_tok holds S + 1 words.
extern "C" __global__ void x0ne_batch_feed_u32(const uint32_t* __restrict__ in, const uint32_t* __restrict__ next_tok,
                                               uint32_t* __restrict__ dec_tokens, uint32_t* __restrict__ dec_slot,
                                               uint32_t* __restrict__ chunk_tokens, uint32_t* __restrict__ chunk_slot,
                                               uint32_t* __restrict__ chunk_pos, uint32_t slots, uint32_t chunk,
                                               uint32_t vocab) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = x0ne_batch_ld_kept(in + 4 * slots + 4);
    if (r < slots) {
        const uint32_t op = x0ne_batch_ld_kept(in + r);
        const uint32_t device = x0ne_batch_ld_kept(next_tok + r), host = x0ne_batch_ld_kept(in + slots + r);
        const uint32_t dummy = x0ne_batch_dummy_token(step, r, vocab);
        const bool real = op == X0NE_BATCH_OP_DEVICE || op == X0NE_BATCH_OP_HOST;
        dec_tokens[r] =
            x0ne_batch_pick(op == X0NE_BATCH_OP_DEVICE, device, x0ne_batch_pick(op == X0NE_BATCH_OP_HOST, host, dummy));
        dec_slot[r] = x0ne_batch_pick(real, r, X0NE_BLIND_SPARE);
    } else if (r < slots + chunk) {
        const uint32_t c = r - slots;
        const uint32_t slot = x0ne_batch_ld_kept(in + 4 * slots), offset = x0ne_batch_ld_kept(in + 4 * slots + 1);
        const uint32_t rows = x0ne_batch_ld_kept(in + 4 * slots + 2);
        const uint32_t token = x0ne_batch_ld_kept(in + 4 * slots + 5 + c);
        const uint32_t dummy = x0ne_batch_dummy_token(step, slots + c, vocab);
        const bool real = slot < slots && c < rows;
        chunk_tokens[c] = x0ne_batch_pick(real, token, dummy);
        chunk_slot[c] = x0ne_batch_pick(real, slot, X0NE_BLIND_SPARE);
        chunk_pos[c] = offset + c;
    }
}

// grid (any), block 256: writes the K/V filler over `regions` K/V regions from the one named by
// the input block (a slot, or the spare for any value from S on; a region past the spare is the
// spare again), words16 16-byte words each, every word of them whatever the region; and zeroes the
// first one's word of next_tok (S + 1 words). A step names one region (regions = 1), then ends
// naming the spare alone (an input block of u32::MAX words); at build and in scrub_all the host
// names all S + 1 from region 0 (the input block zeroed). A region is
// [layer][k|v][cls][kv_dim] bf16, row16 16-byte words a row; the filler [layer][k|v][rows][kv_dim]
// (`filler_rows` rows a plane), position p of a plane taking the filler's row p % filler_rows of
// that plane. The filler holds no client data (computed at build from public tokens): no word of
// a request is left, and no word is zero but where the filler is.
extern "C" __global__ void x0ne_batch_scrub_u32(const uint32_t* __restrict__ in, uint4* __restrict__ kv,
                                                const uint4* __restrict__ filler, uint32_t* __restrict__ next_tok,
                                                uint32_t slots, uint32_t words16, uint32_t regions, uint32_t row16,
                                                uint32_t cls, uint32_t filler_rows) {
    const uint32_t t = min(in[4 * slots + 3], slots);
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t r = 0; r < regions; ++r) {
        uint4* base = kv + (size_t)min(t + r, slots) * words16;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words16; i += stride) {
            const uint32_t row = i / row16, col = i - row * row16;  // row over the planes
            const uint32_t plane = row / cls, pos = row - plane * cls;
            base[i] = filler[((size_t)plane * filler_rows + pos % filler_rows) * row16 + col];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) next_tok[t] = 0;
}

// grid (1), block 256: copies row rows - 1 of `normed` (the chunk's last real row, rows read from
// the descriptor and clamped to 1..P) to `head`. hidden % 8 == 0.
extern "C" __global__ void x0ne_batch_last_row_bf16(const uint32_t* __restrict__ in, const bf16* __restrict__ normed,
                                                    bf16* __restrict__ head, uint32_t slots, uint32_t chunk,
                                                    uint32_t hidden) {
    const uint32_t rows = min(max(in[4 * slots + 2], 1u), chunk);
    const uint4* src = reinterpret_cast<const uint4*>(normed + (size_t)(rows - 1) * hidden);
    uint4* dst = reinterpret_cast<uint4*>(head);
    for (uint32_t i = threadIdx.x; i < hidden / 8; i += blockDim.x) dst[i] = src[i];
}

// grid (any, S), block 256: the output box `out`, S words then S rows of vocab f32. Slot s's row
// is logits row s (or row S, the head row, with flag 4), kept with flag 2 and zero otherwise; its
// word is that row's argmax with flag 1, which next_tok[s] takes too, and X0NE_BATCH_DUMMY_WORD
// otherwise. Every logit of every row is read and every word of the box written.
extern "C" __global__ void x0ne_batch_outbox_f32(const uint32_t* __restrict__ in, const float* __restrict__ logits,
                                                 const uint32_t* __restrict__ argmax, uint32_t* __restrict__ next_tok,
                                                 uint32_t* __restrict__ out, uint32_t slots, uint32_t vocab) {
    const uint32_t s = blockIdx.y;
    const uint32_t flags = in[3 * slots + s];
    const uint32_t src = x0ne_batch_pick((flags & X0NE_BATCH_EMIT_HEAD) != 0, slots, s);
    const bool keep = (flags & X0NE_BATCH_EMIT_ROW) != 0;
    const float* row = logits + (size_t)src * vocab;
    uint32_t* dst = out + slots + (size_t)s * vocab;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x) {
        const uint32_t v = __float_as_uint(row[i]);
        dst[i] = x0ne_batch_pick(keep, v, 0u);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t w = argmax[src], prev = next_tok[s];
        const bool word = (flags & X0NE_BATCH_EMIT_WORD) != 0;
        out[s] = x0ne_batch_pick(word, w, X0NE_BATCH_DUMMY_WORD);
        next_tok[s] = x0ne_batch_pick(word, w, prev);
    }
}
