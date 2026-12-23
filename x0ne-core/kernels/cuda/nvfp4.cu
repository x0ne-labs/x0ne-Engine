// Mistral Large 3: W4A16 products of NVFP4 weights (compressed-tensors nvfp4-pack-quantized: E2M1
// values two per byte, low nibble first, one E4M3 scale per 16 values of a row, one f32 global scale
// per tensor) with BF16 activations. Gates in refs/thresholds-ml3.json (kernel_nvfp4), tests in
// crates/runtime/tests/ml3_nvfp4_kernels.rs. A weight is [experts][rows][cols]: packed
// [experts][rows][cols / 2], scales [experts][rows][cols / 16], global [experts].
//
// Every weight is the oracle's f32 value (x0ne_core_oracle::nvfp4::dequant): the quotient
// scale / global rounded to f32 first, then the product with the E2M1 value, both correctly
// rounded (__fdiv_rn, __fmul_rn: no contraction, no fast path). E2M1 is gpt_oss.cu's e2m1().

// E4M3 (OCP FP8, bias 7, no infinity), exact. The codes the reader refuses give NaN: 0x7F and 0xFF
// (NaN in E4M3), and every code with its sign bit set (compressed-tensors writes none).
__device__ __forceinline__ float nv_e4m3(uint32_t c) {
    if ((c & 0x7Fu) == 0x7Fu || (c & 0x80u) != 0u) return __int_as_float(0x7fc00000);
    const uint32_t e = (c >> 3) & 0xFu, m = c & 7u;
    // Subnormal: m / 8 x 2^-6 = m x 2^-9, exact.
    if (e == 0u) return (float)m * __int_as_float((127 - 9) << 23);
    return __int_as_float((int)(((e + 120u) << 23) | (m << 20)));
}

// scale / global in f32, rounded once. A global scale that is not a positive normal f32 gives NaN
// (the reader refuses it); a quotient past f32 is an infinity, as the division gives it.
__device__ __forceinline__ float nv_quot(uint32_t code, float global) {
    const uint32_t g = __float_as_uint(global);
    if (g - 0x00800000u >= 0x7F000000u) return __int_as_float(0x7fc00000);
    return __fdiv_rn(nv_e4m3(code), global);
}

// One weight: e2m1 x quotient, rounded once.
__device__ __forceinline__ float nv_w(uint32_t nib, float q) { return __fmul_rn(e2m1(nib), q); }

// grid (ceil(bytes / 256)), block 256: one packed byte per thread, two values. Byte i is in group
// i / 8 of expert (i / 8) / expert_groups. out [experts][rows][cols] f32.
extern "C" __global__ void x0ne_nvfp4_dequant_f32(const uint8_t* __restrict__ packed,
                                                  const uint8_t* __restrict__ scales,
                                                  const float* __restrict__ global, float* __restrict__ out,
                                                  uint32_t bytes, uint32_t expert_groups) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bytes) return;
    const uint32_t grp = i / 8u;
    const float q = nv_quot(scales[grp], global[grp / expert_groups]);
    const uint32_t b = packed[i];
    out[2 * (size_t)i] = nv_w(b & 0xFu, q);
    out[2 * (size_t)i + 1] = nv_w(b >> 4, q);
}

// The 16 weights of one group (lo: bytes 0-3, hi: bytes 4-7 of its 8 packed bytes) at quotient q.
__device__ __forceinline__ void nv_group_weights(uint32_t lo, uint32_t hi, float q, float* w) {
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t byte = ((j < 4 ? lo : hi) >> (8 * (j & 3u))) & 0xFFu;
        w[2 * j] = nv_w(byte & 0xFu, q);
        w[2 * j + 1] = nv_w(byte >> 4, q);
    }
}

// The dot of one group's 16 weights with 16 BF16 of x (32-byte aligned): f32 fused multiply-adds
// in value order, from zero.
__device__ __forceinline__ float nv_group_dot(const float* w, const bf16* __restrict__ x) {
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float part = 0.f;
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
        const uint4 u = xv[c];
        const bf16* xe = reinterpret_cast<const bf16*>(&u);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) part = fmaf(w[c * 8 + j], bf2f(xe[j]), part);
    }
    return part;
}

__device__ __forceinline__ void nv_put(bf16* p, float v) { *p = f2bf(v); }
__device__ __forceinline__ void nv_put(float* p, float v) { *p = v; }

// The weights of one pair of groups (16 packed bytes, 2 scale codes) of a row.
struct NvPair {
    float w[32];
};

__device__ __forceinline__ void nv_pair(const uint4 b, uint32_t codes, float global, NvPair& p) {
    nv_group_weights(b.x, b.y, nv_quot(codes & 0xFFu, global), p.w);
    nv_group_weights(b.z, b.w, nv_quot(codes >> 8, global), p.w + 16);
}

// The pair's contribution to a lane's sum for one token: the two group dots, added in order.
__device__ __forceinline__ float nv_pair_add(const NvPair& p, const bf16* __restrict__ x, float acc) {
    acc = __fadd_rn(acc, nv_group_dot(p.w, x));
    return __fadd_rn(acc, nv_group_dot(p.w + 16, x + 16));
}

// One output row per warp: row r of expert ids[slot] against the slot's input x + (slot / x_group)
// * x_stride. Lane l takes the pairs of groups l, l + 32, ...; then the fixed warp tree, one store.
// cols % 32 == 0, 256-byte aligned buffers, x_stride % 16 == 0. An id >= experts writes NaN.
template <typename Out>
__device__ __forceinline__ void nv_gemv_row(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                            const float* __restrict__ global, const uint32_t* __restrict__ ids,
                                            const bf16* __restrict__ x, Out* __restrict__ y, uint32_t rows,
                                            uint32_t cols, uint32_t experts, uint32_t x_group, uint32_t x_stride) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t slot = blockIdx.y;
    if (r >= rows) return;
    const uint32_t e = ids[slot];
    Out* out = y + (size_t)slot * rows + r;
    if (e >= experts) {
        if (lane == 0) nv_put(out, __int_as_float(0x7fc00000));
        return;
    }
    const uint32_t P = cols / 32;
    const size_t row = (size_t)e * rows + r;
    const uint4* pr = reinterpret_cast<const uint4*>(packed + row * (cols / 2));
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(scales + row * (cols / 16));
    const float g = global[e];
    const bf16* xr = x + (size_t)(slot / x_group) * x_stride;
    float acc = 0.f;
    for (uint32_t p = lane; p < P; p += 32) {
        NvPair w;
        nv_pair(pr[p], sr[p], g, w);
        acc = nv_pair_add(w, xr + (size_t)p * 32, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) nv_put(out, acc);
}

// grid (ceil(rows / 8), slots), block 256. y [slots][rows] f32.
extern "C" __global__ void x0ne_nvfp4_gemv_f32(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                               const float* __restrict__ global, const uint32_t* __restrict__ ids,
                                               const bf16* __restrict__ x, float* __restrict__ y, uint32_t rows,
                                               uint32_t cols, uint32_t experts, uint32_t x_group,
                                               uint32_t x_stride) {
    nv_gemv_row<float>(packed, scales, global, ids, x, y, rows, cols, experts, x_group, x_stride);
}

// grid (ceil(rows / 8), slots), block 256. y [slots][rows] BF16, the f32 row rounded once.
extern "C" __global__ void x0ne_nvfp4_gemv_bf16(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                                const float* __restrict__ global, const uint32_t* __restrict__ ids,
                                                const bf16* __restrict__ x, bf16* __restrict__ y, uint32_t rows,
                                                uint32_t cols, uint32_t experts, uint32_t x_group,
                                                uint32_t x_stride) {
    nv_gemv_row<bf16>(packed, scales, global, ids, x, y, rows, cols, experts, x_group, x_stride);
}

#define NV_GEMM_TOKENS 8

// Prefill: x [n][cols] BF16 through expert expert[0], y [n][rows]. grid (ceil(rows / 8),
// ceil(n / 8)), block 256: warp = one row r, 8 tokens; each pair of groups is loaded and its 32
// weights computed once for the 8. Per token the operations are the gemv's, in its order, so y
// equals the gemv of the same output type bit for bit. An expert >= experts writes NaN.
template <typename Out>
__device__ __forceinline__ void nv_gemm_rows(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                             const float* __restrict__ global, const uint32_t* __restrict__ expert,
                                             const bf16* __restrict__ x, Out* __restrict__ y, uint32_t n,
                                             uint32_t rows, uint32_t cols, uint32_t experts) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t t0 = blockIdx.y * NV_GEMM_TOKENS;
    if (r >= rows) return;
    const uint32_t e = expert[0];
    if (e >= experts) {
        if (lane < NV_GEMM_TOKENS && t0 + lane < n) nv_put(y + (size_t)(t0 + lane) * rows + r, __int_as_float(0x7fc00000));
        return;
    }
    const uint32_t P = cols / 32;
    const size_t row = (size_t)e * rows + r;
    const uint4* pr = reinterpret_cast<const uint4*>(packed + row * (cols / 2));
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(scales + row * (cols / 16));
    const float g = global[e];
    float acc[NV_GEMM_TOKENS];
#pragma unroll
    for (uint32_t i = 0; i < NV_GEMM_TOKENS; ++i) acc[i] = 0.f;
    for (uint32_t p = lane; p < P; p += 32) {
        NvPair w;
        nv_pair(pr[p], sr[p], g, w);
#pragma unroll
        for (uint32_t i = 0; i < NV_GEMM_TOKENS; ++i) {
            if (t0 + i < n) acc[i] = nv_pair_add(w, x + (size_t)(t0 + i) * cols + (size_t)p * 32, acc[i]);
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < NV_GEMM_TOKENS; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && t0 + i < n) nv_put(y + (size_t)(t0 + i) * rows + r, v);
    }
}

extern "C" __global__ void x0ne_nvfp4_gemm_f32(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                               const float* __restrict__ global, const uint32_t* __restrict__ expert,
                                               const bf16* __restrict__ x, float* __restrict__ y, uint32_t n,
                                               uint32_t rows, uint32_t cols, uint32_t experts) {
    nv_gemm_rows<float>(packed, scales, global, expert, x, y, n, rows, cols, experts);
}

extern "C" __global__ void x0ne_nvfp4_gemm_bf16(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                                const float* __restrict__ global, const uint32_t* __restrict__ expert,
                                                const bf16* __restrict__ x, bf16* __restrict__ y, uint32_t n,
                                                uint32_t rows, uint32_t cols, uint32_t experts) {
    nv_gemm_rows<bf16>(packed, scales, global, expert, x, y, n, rows, cols, experts);
}
