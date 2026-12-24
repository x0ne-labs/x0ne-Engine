// Smallest kernel that proves the build path end to end: nvcc -> cubin -> load -> launch; and the
// copy kernel that measures the memory bandwidth a device reaches.
#include "x0ne_kernels.h"

extern "C" __global__ void x0ne_probe_iota_u32(uint32_t* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = i;
    }
}

// The bandwidth probe: dst[i] = src[i] for n 16-byte words, a grid-stride loop, one 16-byte load
// and one 16-byte store per word. Any grid, any block; src and dst 16-byte aligned, apart.
extern "C" __global__ void x0ne_copy_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, uint32_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = src[i];
}
