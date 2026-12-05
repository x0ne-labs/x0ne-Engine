// Residual add then RMSNorm, one row per block. The residual stream stays in f32.
#include "x0ne_kernels.h"

// Chunks of 8 values each thread keeps in registers on the vector path: rows of up to 8 * 4 * blockDim.x values
// (8192 at the 256 threads of every launch), and at most X0NE_RMS_ROW, the row the shared memory holds.
#define X0NE_RMS_CHUNKS 4
#define X0NE_RMS_ROW 8192

__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float* f) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 t = __bfloat1622float2(p[j]);
        f[2 * j] = t.x;
        f[2 * j + 1] = t.y;
    }
}

// grid (rows), block 256. residual[r] += x[r]; out[r] = bf16(residual[r] / rms * w).
// Vector path, when the row is a whole number of 8-value chunks that fits in registers and the four rows are
// 16-byte aligned: every load of the row is issued before any arithmetic, with 16-byte accesses, and the row stays
// in registers between the sum of squares and the output (decode runs one row: one block, latency-bound, 5.3 us
// per call on the RTX 5090 with the scalar loop alone). Otherwise the scalar loop. Both paths sum the squares in
// the scalar loop's order, each thread values threadIdx.x, threadIdx.x + blockDim.x, ...: the vector path passes
// the row through shared memory for it. So the two paths give the same bits, the ones of the scalar loop alone:
// another order changes about 1.5e-6 of the normed values by one bf16 step, and the model's logits carry them.
extern "C" __global__ void x0ne_add_rmsnorm_bf16(float* __restrict__ residual, const bf16* __restrict__ x,
                                                 const bf16* __restrict__ w, bf16* __restrict__ out, uint32_t hidden,
                                                 float eps) {
    __shared__ float sh[32];
    __shared__ __align__(16) float row[X0NE_RMS_ROW];
    const size_t base = (size_t)blockIdx.x * hidden;
    float* __restrict__ res = residual + base;
    const bf16* __restrict__ xr = x + base;
    bf16* __restrict__ o = out + base;
    const uint32_t chunks = hidden / 8;
    const bool vec = hidden % 8 == 0 && hidden <= X0NE_RMS_ROW && chunks <= X0NE_RMS_CHUNKS * blockDim.x &&
                     (((uintptr_t)res | (uintptr_t)xr | (uintptr_t)w | (uintptr_t)o) & 15) == 0;
    if (vec) {
        float4 ra[X0NE_RMS_CHUNKS], rb[X0NE_RMS_CHUNKS];
        uint4 xv[X0NE_RMS_CHUNKS], wv[X0NE_RMS_CHUNKS];
#pragma unroll
        for (int k = 0; k < X0NE_RMS_CHUNKS; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            if (c < chunks) {
                ra[k] = reinterpret_cast<const float4*>(res)[2 * c];
                rb[k] = reinterpret_cast<const float4*>(res)[2 * c + 1];
                xv[k] = reinterpret_cast<const uint4*>(xr)[c];
                wv[k] = reinterpret_cast<const uint4*>(w)[c];
            }
        }
        float r[X0NE_RMS_CHUNKS][8];
#pragma unroll
        for (int k = 0; k < X0NE_RMS_CHUNKS; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            if (c < chunks) {
                float xf[8];
                bf16x8_to_f32(xv[k], xf);
                const float rv[8] = {ra[k].x, ra[k].y, ra[k].z, ra[k].w, rb[k].x, rb[k].y, rb[k].z, rb[k].w};
#pragma unroll
                for (int j = 0; j < 8; j++) r[k][j] = rv[j] + xf[j];
                const float4 lo = make_float4(r[k][0], r[k][1], r[k][2], r[k][3]);
                const float4 hi = make_float4(r[k][4], r[k][5], r[k][6], r[k][7]);
                reinterpret_cast<float4*>(res)[2 * c] = lo;
                reinterpret_cast<float4*>(res)[2 * c + 1] = hi;
                reinterpret_cast<float4*>(row)[2 * c] = lo;
                reinterpret_cast<float4*>(row)[2 * c + 1] = hi;
            }
        }
        __syncthreads();
        float ss = 0.f;
        for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float v = row[i];
            ss += v * v;
        }
        const float total = block_sum(ss, sh);
        const float scale = 1.0f / sqrtf(total / (float)hidden + eps);
#pragma unroll
        for (int k = 0; k < X0NE_RMS_CHUNKS; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            if (c < chunks) {
                float wf[8];
                bf16x8_to_f32(wv[k], wf);
                uint4 ov;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    op[j] = __halves2bfloat162(f2bf(r[k][2 * j] * scale * wf[2 * j]),
                                               f2bf(r[k][2 * j + 1] * scale * wf[2 * j + 1]));
                }
                reinterpret_cast<uint4*>(o)[c] = ov;
            }
        }
        return;
    }
    float ss = 0.f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float r = res[i] + bf2f(xr[i]);
        res[i] = r;
        ss += r * r;
    }
    const float total = block_sum(ss, sh);
    const float scale = 1.0f / sqrtf(total / (float)hidden + eps);
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        o[i] = f2bf(res[i] * scale * bf2f(w[i]));
    }
}
