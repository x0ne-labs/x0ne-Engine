// x0ne Core kernel ABI: C linkage, so the cubin symbol is the kernel name.
// Conventions: row-major bf16, f32 accumulation, positions and token ids read from device
// memory, bounds checked without trap. Launch shapes are documented at each definition.
#pragma once
#include "common.cuh"

extern "C" __global__ void x0ne_probe_iota_u32(uint32_t* out, uint32_t n);

extern "C" __global__ void x0ne_copy_u4(const uint4* src, uint4* dst, uint32_t n);

extern "C" __global__ void x0ne_embedding_bf16(const bf16* table, const uint32_t* tokens, bf16* out, uint32_t hidden,
                                               uint32_t vocab);

extern "C" __global__ void x0ne_add_rmsnorm_bf16(float* residual, const bf16* x, const bf16* w, bf16* out,
                                                 uint32_t hidden, float eps);

extern "C" __global__ void x0ne_qk_norm_rope_kv_write_bf16(const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
                                                           const float* inv_freq, bf16* q_out, bf16* k_cache,
                                                           bf16* v_cache, const uint32_t* pos0, uint32_t q_heads,
                                                           uint32_t kv_heads, uint32_t max_ctx, float eps);

extern "C" __global__ void x0ne_qk_norm_rope_kv_write_rows_bf16(const bf16* qkv, const bf16* q_norm,
                                                                const bf16* k_norm, const float* inv_freq,
                                                                bf16* q_out, bf16* kv, const uint32_t* row_slot,
                                                                const uint32_t* row_pos, uint32_t q_heads,
                                                                uint32_t kv_heads, uint32_t cls, uint32_t slot_stride,
                                                                uint32_t slots, uint32_t spare_base, float eps);

extern "C" __global__ void x0ne_attention_decode_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache, bf16* out,
                                                      const uint32_t* pos, uint32_t q_heads, uint32_t kv_heads,
                                                      uint32_t max_ctx, float scale);

extern "C" __global__ void x0ne_attention_decode_split_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                            float* state, const uint32_t* pos, uint32_t q_heads,
                                                            uint32_t kv_heads, uint32_t max_ctx, uint32_t splits,
                                                            float scale);

extern "C" __global__ void x0ne_attention_decode_split_g1_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                               float* state, uint32_t* counter, bf16* out,
                                                               const uint32_t* pos, uint32_t q_heads, uint32_t kv_heads,
                                                               uint32_t max_ctx, uint32_t splits, float scale);

extern "C" __global__ void x0ne_attention_decode_split_g2_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                               float* state, uint32_t* counter, bf16* out,
                                                               const uint32_t* pos, uint32_t q_heads, uint32_t kv_heads,
                                                               uint32_t max_ctx, uint32_t splits, float scale);

extern "C" __global__ void x0ne_attention_decode_split_g4_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                               float* state, uint32_t* counter, bf16* out,
                                                               const uint32_t* pos, uint32_t q_heads, uint32_t kv_heads,
                                                               uint32_t max_ctx, uint32_t splits, float scale);

extern "C" __global__ void x0ne_attention_decode_split_g8_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                               float* state, uint32_t* counter, bf16* out,
                                                               const uint32_t* pos, uint32_t q_heads, uint32_t kv_heads,
                                                               uint32_t max_ctx, uint32_t splits, float scale);

extern "C" __global__ void x0ne_attention_merge_bf16(const float* state, bf16* out, const uint32_t* pos,
                                                     uint32_t max_ctx, uint32_t splits);
extern "C" __global__ void x0ne_attention_decode_blind_g1_bf16(const bf16* q, const bf16* kv, float* state,
                                                            const uint32_t* pos, uint32_t kv_heads, uint32_t cls,
                                                            uint32_t slot_stride, uint32_t splits, float scale);
extern "C" __global__ void x0ne_attention_decode_blind_g2_bf16(const bf16* q, const bf16* kv, float* state,
                                                            const uint32_t* pos, uint32_t kv_heads, uint32_t cls,
                                                            uint32_t slot_stride, uint32_t splits, float scale);
extern "C" __global__ void x0ne_attention_decode_blind_g4_bf16(const bf16* q, const bf16* kv, float* state,
                                                            const uint32_t* pos, uint32_t kv_heads, uint32_t cls,
                                                            uint32_t slot_stride, uint32_t splits, float scale);
extern "C" __global__ void x0ne_attention_decode_blind_g8_bf16(const bf16* q, const bf16* kv, float* state,
                                                            const uint32_t* pos, uint32_t kv_heads, uint32_t cls,
                                                            uint32_t slot_stride, uint32_t splits, float scale);
extern "C" __global__ void x0ne_attention_merge_blind_bf16(const float* state, bf16* out, uint32_t splits);

extern "C" __global__ void x0ne_attention_prefill_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                       bf16* out, const uint32_t* pos0, uint32_t rows, uint32_t q_heads,
                                                       uint32_t kv_heads, uint32_t max_ctx, float scale);

extern "C" __global__ void x0ne_attention_prefill_mma_bf16(const bf16* q, const bf16* k_cache, const bf16* v_cache,
                                                           bf16* out, const uint32_t* pos0, uint32_t rows,
                                                           uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                           float scale);

extern "C" __global__ void x0ne_attention_prefill_blind_mma_bf16(const bf16* q, const bf16* kv, bf16* out,
                                                                 const uint32_t* desc, uint32_t q_heads,
                                                                 uint32_t kv_heads, uint32_t cls, uint32_t slot_stride,
                                                                 uint32_t slots, float scale);

extern "C" __global__ void x0ne_attention_prefill_mma_states_f32(const bf16* q, const bf16* k_cache,
                                                                 const bf16* v_cache, float* state,
                                                                 const uint32_t* pos0, uint32_t rows, uint32_t q_heads,
                                                                 uint32_t kv_heads, uint32_t max_ctx, float scale);

extern "C" __global__ void x0ne_attention_prefill_blind_mma_states_f32(const bf16* q, const bf16* kv, float* state,
                                                                       const uint32_t* desc, uint32_t q_heads,
                                                                       uint32_t kv_heads, uint32_t cls,
                                                                       uint32_t slot_stride, uint32_t slots,
                                                                       float scale);

extern "C" __global__ void x0ne_swiglu_bf16(const bf16* gate_up, bf16* out, uint32_t inter);

extern "C" __global__ void x0ne_argmax_f32(const float* logits, uint32_t n, uint32_t* out);

extern "C" __global__ void x0ne_advance_u32(uint32_t* pos);

extern "C" __global__ void x0ne_moe_route_f32(const float* logits, uint32_t experts, uint32_t top_k, uint32_t* ids,
                                              float* weights);

extern "C" __global__ void x0ne_moe_gemv_bf16(const bf16* w, const uint32_t* ids, const bf16* x, bf16* y, uint32_t rows,
                                              uint32_t cols, uint32_t experts, uint32_t x_group, uint32_t x_stride);

extern "C" __global__ void x0ne_moe_gemv_f32(const bf16* w, const uint32_t* ids, const bf16* x, float* y, uint32_t rows,
                                             uint32_t cols, uint32_t experts, uint32_t x_group, uint32_t x_stride);

extern "C" __global__ void x0ne_moe_combine_bf16(const float* y, const float* weights, bf16* out, uint32_t hidden,
                                                 uint32_t top_k);

extern "C" __global__ void x0ne_batch_feed_u32(const uint32_t* in, const uint32_t* next_tok, uint32_t* dec_tokens,
                                               uint32_t* dec_slot, uint32_t* chunk_tokens, uint32_t* chunk_slot,
                                               uint32_t* chunk_pos, uint32_t slots, uint32_t chunk, uint32_t vocab);

extern "C" __global__ void x0ne_batch_scrub_u32(const uint32_t* in, uint4* kv, const uint4* filler, uint32_t* next_tok,
                                                uint32_t slots, uint32_t words16, uint32_t regions, uint32_t row16,
                                                uint32_t cls, uint32_t filler_rows);

extern "C" __global__ void x0ne_batch_last_row_bf16(const uint32_t* in, const bf16* normed, bf16* head,
                                                    uint32_t slots, uint32_t chunk, uint32_t hidden);

extern "C" __global__ void x0ne_batch_outbox_f32(const uint32_t* in, const float* logits, const uint32_t* argmax,
                                                 uint32_t* next_tok, uint32_t* out, uint32_t slots, uint32_t vocab);

extern "C" __global__ void x0ne_moe_combine_dense_bf16(const float* y, const uint32_t* ids, const float* weights,
                                                       bf16* out, uint32_t hidden, uint32_t experts, uint32_t top_k);

extern "C" __global__ void x0ne_session_feed_u32(const uint32_t* in, const uint32_t* next_tok, uint32_t* dec_tokens,
                                                 uint32_t* dec_lane, uint32_t* dec_pos, uint32_t* chunk_tokens,
                                                 uint32_t* chunk_lane, uint32_t* chunk_pos, uint32_t w, uint32_t rows,
                                                 uint32_t chunk, uint32_t lanes);

extern "C" __global__ void x0ne_session_kv_write_bf16(const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
                                                      const float* inv_freq, bf16* q_out, bf16* kv,
                                                      const uint32_t* table, const uint32_t* row_lane,
                                                      const uint32_t* row_pos, uint32_t q_heads, uint32_t kv_heads,
                                                      uint32_t lanes, uint32_t table_stride, uint32_t page_stride,
                                                      uint32_t npages, float eps);

extern "C" __global__ void x0ne_session_decode_g1_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                       const uint32_t* row_lane, const uint32_t* row_pos, float* state,
                                                       uint32_t* counter, bf16* out, uint32_t kv_heads, uint32_t lanes,
                                                       uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                       float scale);

extern "C" __global__ void x0ne_session_decode_g2_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                       const uint32_t* row_lane, const uint32_t* row_pos, float* state,
                                                       uint32_t* counter, bf16* out, uint32_t kv_heads, uint32_t lanes,
                                                       uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                       float scale);

extern "C" __global__ void x0ne_session_decode_g4_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                       const uint32_t* row_lane, const uint32_t* row_pos, float* state,
                                                       uint32_t* counter, bf16* out, uint32_t kv_heads, uint32_t lanes,
                                                       uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                       float scale);

extern "C" __global__ void x0ne_session_decode_g5_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                       const uint32_t* row_lane, const uint32_t* row_pos, float* state,
                                                       uint32_t* counter, bf16* out, uint32_t kv_heads, uint32_t lanes,
                                                       uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                       float scale);

extern "C" __global__ void x0ne_session_decode_g8_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                       const uint32_t* row_lane, const uint32_t* row_pos, float* state,
                                                       uint32_t* counter, bf16* out, uint32_t kv_heads, uint32_t lanes,
                                                       uint32_t table_stride, uint32_t page_stride, uint32_t npages, uint32_t splits,
                                                       float scale);

extern "C" __global__ void x0ne_session_prefill_bf16(const bf16* q, const bf16* kv, const uint32_t* table,
                                                     const uint32_t* desc, bf16* out, uint32_t q_heads,
                                                     uint32_t kv_heads, uint32_t lanes, uint32_t table_stride,
                                                     uint32_t page_stride, uint32_t npages, float scale);

extern "C" __global__ void x0ne_session_last_row_bf16(const uint32_t* desc, const bf16* normed, bf16* head,
                                                      uint32_t lanes, uint32_t hidden);

extern "C" __global__ void x0ne_session_out_u32(const uint32_t* dec_lane, const uint32_t* argmax, const uint32_t* desc,
                                                const uint32_t* head_argmax, uint32_t* next_tok, uint32_t* words,
                                                uint32_t w, uint32_t rows, uint32_t chunk, uint32_t lanes);

extern "C" __global__ void x0ne_rope_kv_write_bf16(const bf16* qkv, const float* inv_freq, const float* q_scale,
                                                   bf16* q_out, bf16* k_cache, bf16* v_cache, const uint32_t* pos0,
                                                   uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                   uint32_t scale_period, uint32_t scale_blocks,
                                                   float attention_factor);

// gpt-oss (GO1, gpt_oss.cu): head_dim 64 attention with sinks and a sliding window, MXFP4 experts,
// bias additions, the clamped SwiGLU.
extern "C" __global__ void x0ne_attention_sinks_decode_hd64_bf16(const bf16* q, const bf16* k_cache,
                                                                 const bf16* v_cache, const bf16* sinks, bf16* out,
                                                                 const uint32_t* pos, uint32_t q_heads,
                                                                 uint32_t kv_heads, uint32_t max_ctx, uint32_t window,
                                                                 float scale);

extern "C" __global__ void x0ne_attention_sinks_prefill_hd64_bf16(const bf16* q, const bf16* k_cache,
                                                                  const bf16* v_cache, const bf16* sinks, bf16* out,
                                                                  const uint32_t* pos0, uint32_t rows,
                                                                  uint32_t q_heads, uint32_t kv_heads,
                                                                  uint32_t max_ctx, uint32_t window, float scale);

extern "C" __global__ void x0ne_mxfp4_dequant_bf16(const uint8_t* blocks, const uint8_t* scales, bf16* out,
                                                   uint32_t n_blocks);

extern "C" __global__ void x0ne_moe_gemv_mxfp4_bf16(const uint8_t* blocks, const uint8_t* scales, const bf16* bias,
                                                    const uint32_t* ids, const bf16* x, bf16* y, uint32_t rows,
                                                    uint32_t cols, uint32_t experts, uint32_t x_group,
                                                    uint32_t x_stride);

extern "C" __global__ void x0ne_moe_gemv_mxfp4_f32(const uint8_t* blocks, const uint8_t* scales, const bf16* bias,
                                                   const uint32_t* ids, const bf16* x, float* y, uint32_t rows,
                                                   uint32_t cols, uint32_t experts, uint32_t x_group,
                                                   uint32_t x_stride);

extern "C" __global__ void x0ne_gemm_mxfp4_f32(const uint8_t* blocks, const uint8_t* scales, const bf16* bias,
                                               const uint32_t* expert, const bf16* x, float* y, uint32_t n,
                                               uint32_t rows, uint32_t cols, uint32_t experts);

extern "C" __global__ void x0ne_swiglu_clamped_bf16(const float* gate_up, bf16* out, uint32_t inter, float alpha,
                                                    float limit);

extern "C" __global__ void x0ne_bias_add_bf16(const float* y, const bf16* bias, bf16* out, uint32_t n);

extern "C" __global__ void x0ne_bias_add_f32(float* y, const bf16* bias, uint32_t n);

// gpt-oss (GO2, gpt_oss.cu): the K/V write at head_dim 64, the split-K attention with sinks of `rows` queries
// (GO6: row r at pos[0] + r; the decode is the call at one row).
extern "C" __global__ void x0ne_rope_kv_write_hd64_bf16(const bf16* qkv, const float* inv_freq, const float* q_scale,
                                                        bf16* q_out, bf16* k_cache, bf16* v_cache,
                                                        const uint32_t* pos0, uint32_t q_heads, uint32_t kv_heads,
                                                        uint32_t max_ctx, uint32_t scale_period,
                                                        uint32_t scale_blocks, float attention_factor);

extern "C" __global__ void x0ne_attention_sinks_split_hd64_bf16(const bf16* q, const bf16* k_cache,
                                                                const bf16* v_cache, float* state,
                                                                const uint32_t* pos, uint32_t rows,
                                                                uint32_t q_heads, uint32_t kv_heads, uint32_t max_ctx,
                                                                uint32_t window, uint32_t splits, float scale);

extern "C" __global__ void x0ne_attention_sinks_merge_hd64_bf16(const float* state, const bf16* sinks, bf16* out,
                                                                const uint32_t* pos, uint32_t rows, uint32_t q_heads,
                                                                uint32_t max_ctx, uint32_t window, uint32_t splits);

// gpt-oss engine (gpt_oss.cu): a sliding layer's K and V in a ring of `ring` rows, position p at row p % ring.
extern "C" __global__ void x0ne_rope_kv_write_ring_hd64_bf16(const bf16* qkv, const float* inv_freq,
                                                             const float* q_scale, bf16* q_out, bf16* k_cache,
                                                             bf16* v_cache, const uint32_t* pos0, uint32_t q_heads,
                                                             uint32_t kv_heads, uint32_t ring, uint32_t scale_period,
                                                             uint32_t scale_blocks, float attention_factor);

extern "C" __global__ void x0ne_attention_sinks_ring_decode_hd64_bf16(const bf16* q, const bf16* k_cache,
                                                                      const bf16* v_cache, const bf16* sinks,
                                                                      bf16* out, const uint32_t* pos,
                                                                      uint32_t q_heads, uint32_t kv_heads,
                                                                      uint32_t ring, uint32_t window, float scale);

extern "C" __global__ void x0ne_attention_sinks_ring_prefill_hd64_bf16(const bf16* q, const bf16* k_cache,
                                                                       const bf16* v_cache, const bf16* sinks,
                                                                       bf16* out, const uint32_t* pos0,
                                                                       uint32_t rows, uint32_t q_heads,
                                                                       uint32_t kv_heads, uint32_t ring,
                                                                       uint32_t window, float scale);

// Mistral Large 3 (mla.cu): the MLA decode attention in its absorbed form. absorb: q_lat = Wk^T q_nope per
// head; split: split-K over tiles of keys of the latent cache; merge: the splits, then the value half of wkv_b.
extern "C" __global__ void x0ne_mla_absorb_q_f32(const bf16* q, const bf16* wkv_b, float* q_lat, uint32_t heads,
                                                 uint32_t kv_lora, uint32_t nope, uint32_t rope, uint32_t v);

extern "C" __global__ void x0ne_mla_decode_split_f32(const float* q_lat, const bf16* q, const bf16* cache,
                                                     float* state, const uint32_t* pos0, uint32_t heads,
                                                     uint32_t kv_lora, uint32_t nope, uint32_t rope,
                                                     uint32_t max_ctx, uint32_t splits, float scale);

extern "C" __global__ void x0ne_mla_merge_v_bf16(const float* state, const bf16* wkv_b, bf16* out,
                                                 const uint32_t* pos0, uint32_t heads, uint32_t kv_lora,
                                                 uint32_t nope, uint32_t v, uint32_t max_ctx, uint32_t splits);

// Mistral Large 3 (nvfp4.cu): W4A16 products of NVFP4 weights [experts][rows][cols] (packed two E2M1 per byte,
// one E4M3 scale per 16 values, one f32 global scale per expert) with BF16 activations, f32 accumulation.
extern "C" __global__ void x0ne_nvfp4_dequant_f32(const uint8_t* packed, const uint8_t* scales, const float* global,
                                                  float* out, uint32_t bytes, uint32_t expert_groups);

extern "C" __global__ void x0ne_nvfp4_gemv_f32(const uint8_t* packed, const uint8_t* scales, const float* global,
                                               const uint32_t* ids, const bf16* x, float* y, uint32_t rows,
                                               uint32_t cols, uint32_t experts, uint32_t x_group,
                                               uint32_t x_stride);

extern "C" __global__ void x0ne_nvfp4_gemv_bf16(const uint8_t* packed, const uint8_t* scales, const float* global,
                                                const uint32_t* ids, const bf16* x, bf16* y, uint32_t rows,
                                                uint32_t cols, uint32_t experts, uint32_t x_group,
                                                uint32_t x_stride);

extern "C" __global__ void x0ne_nvfp4_gemm_f32(const uint8_t* packed, const uint8_t* scales, const float* global,
                                               const uint32_t* expert, const bf16* x, float* y, uint32_t n,
                                               uint32_t rows, uint32_t cols, uint32_t experts);

extern "C" __global__ void x0ne_nvfp4_gemm_bf16(const uint8_t* packed, const uint8_t* scales, const float* global,
                                                const uint32_t* expert, const bf16* x, bf16* y, uint32_t n,
                                                uint32_t rows, uint32_t cols, uint32_t experts);

// Mistral Large 3 (mla_prefill.cu): the MLA prefill attention, the decode's arithmetic row by row for groups
// of rows. absorb: q_lat per head for a group of rows; split: the tiles of keys of a split for 8 heads and a
// group of rows; merge: the splits of a group of rows, then the value half of wkv_b.
extern "C" __global__ void x0ne_mla_prefill_absorb_q_f32(const bf16* q, const bf16* wkv_b, float* q_lat,
                                                         uint32_t heads, uint32_t kv_lora, uint32_t nope,
                                                         uint32_t rope, uint32_t v, uint32_t rows);

extern "C" __global__ void x0ne_mla_prefill_split_f32(const float* q_lat, const bf16* q, const bf16* cache,
                                                      float* state, const uint32_t* pos0, uint32_t heads,
                                                      uint32_t kv_lora, uint32_t nope, uint32_t rope,
                                                      uint32_t max_ctx, uint32_t rows, uint32_t splits,
                                                      float scale);

extern "C" __global__ void x0ne_mla_prefill_merge_v_bf16(const float* state, const bf16* wkv_b, bf16* out,
                                                         const uint32_t* pos0, uint32_t heads, uint32_t kv_lora,
                                                         uint32_t nope, uint32_t v, uint32_t max_ctx,
                                                         uint32_t rows, uint32_t splits);

// Mistral Large 3 (mla_mma.cu): the MLA decode attention on tensor cores, in the order the prefill takes.
// absorb: q_lat as x0ne_mla_absorb_q_f32, split into hi, mid, lo BF16 beside q_pe (the A rows); split: per 16
// heads, split of split_keys keys and row, mma.sync scores and latent sum into a state; merge: the splits
// that hold a key, then the value half of wkv_b.
extern "C" __global__ void x0ne_mla_mma_absorb_q(const bf16* q, const bf16* wkv_b, bf16* qa, uint32_t heads,
                                                 uint32_t kv_lora, uint32_t nope, uint32_t rope, uint32_t v);

extern "C" __global__ void x0ne_mla_mma_split_f32(const bf16* qa, const bf16* cache, float* state,
                                                  const uint32_t* pos0, uint32_t heads, uint32_t kv_lora,
                                                  uint32_t rope, uint32_t max_ctx, uint32_t split_keys, float scale);

extern "C" __global__ void x0ne_mla_mma_merge_v_bf16(const float* state, const bf16* wkv_b, bf16* out,
                                                     const uint32_t* pos0, uint32_t heads, uint32_t kv_lora,
                                                     uint32_t nope, uint32_t v, uint32_t max_ctx, uint32_t split_keys);

// Mistral Large 3 (mla_mma.cu): the split kernel of the MLA prefill on tensor cores, x0ne_mla_mma_split_f32's
// order and arguments, 8 warps per block and MLM_PF_SMEM bytes of dynamic shared memory (the A rows of the block's
// 16 heads stay in it for every tile of keys); absorb and merge are the decode's.
extern "C" __global__ void x0ne_mla_mma_prefill_split_f32(const bf16* qa, const bf16* cache, float* state,
                                                          const uint32_t* pos0, uint32_t heads, uint32_t kv_lora,
                                                          uint32_t rope, uint32_t max_ctx, uint32_t split_keys,
                                                          float scale);

// gpt-oss (gpt_oss.cu): the MXFP4 expert products on tensor cores, one kernel for every token count. Slot s
// takes expert ids[s] and n tokens, x rows (s / x_group) * n + t, y rows s * n + t, f32 with the bias; each
// token's row the same bits whatever n (refs/thresholds.json, kernel_mxfp4_mma).
extern "C" __global__ void x0ne_moe_mma_mxfp4_f32(const uint8_t* blocks, const uint8_t* scales, const bf16* bias,
                                                  const uint32_t* ids, const bf16* x, float* y, uint32_t rows,
                                                  uint32_t cols, uint32_t experts, uint32_t x_group, uint32_t n);
