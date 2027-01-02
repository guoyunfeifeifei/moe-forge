#include "gpu_qwen4_batch.h"
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
__global__ void k_q4_b_dot_sigmoid(const float* __restrict__ w, const float* __restrict__ X, float* __restrict__ out, int T, int n) {
    __shared__ float red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* x = X + (size_t)t * n;
    float s = 0.f;
    for (int i = tid; i < n; i += blockDim.x) s += w[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[wid] = s;
    __syncthreads();
    if (tid == 0) { float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i]; out[t] = 1.f / (1.f + expf(-tot)); }
}
__global__ void k_q4_b_ffn_out(const float* __restrict__ moe_cpu, const float* __restrict__ hot, const float* __restrict__ sh,
                               const float* __restrict__ sg, float* __restrict__ out, int T, int n) {
    int t = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t o = (size_t)t * n + i;
    out[o] = moe_cpu[o] + hot[o] + sh[o] * sg[t];
}
__device__ __forceinline__ float b_h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ void b_sc_dev(const uint8_t* scales, int j, int& sc, int& mc) {
    if (j < 4) { sc = scales[j] & 63; mc = scales[j + 4] & 63; }
    else { sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4); mc = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4); }
}
__device__ __constant__ int8_t B_Q4_KV[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
__device__ __forceinline__ uint32_t b_q6k_ld32_even(const uint8_t* p) {
    return (uint32_t)(*reinterpret_cast<const uint16_t*>(p)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p + 2)) << 16);
}
__device__ __forceinline__ uint32_t b_q6_sub32_bytes(uint32_t q) {
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
// Q4_K x Q8_K: warp-per-row, 32 lanes x 4 qs bytes = full 128B block per load (coalesced)
__device__ __forceinline__ float b_q4k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int g = lane >> 3;
    int boff = (lane & 7) * 4;
    int j0 = 2 * g, j1 = j0 + 1;
    float total = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 144;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
        float dmin = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        int sc0, mc0, sc1, mc1;
        b_sc_dev(blk + 4, j0, sc0, mc0);
        b_sc_dev(blk + 4, j1, sc1, mc1);
        uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + lane * 4);
        uint32_t lo = q & 0x0F0F0F0Fu;
        uint32_t hi = (q >> 4) & 0x0F0F0F0Fu;
        const uint8_t* xp = xqb + g * 64 + boff;
        int xlo = *reinterpret_cast<const int*>(xp);
        int xhi = *reinterpret_cast<const int*>(xp + 32);
        int aL = __dp4a((int)lo, xlo, 0);
        int aH = __dp4a((int)hi, xhi, 0);
        int sL = __dp4a(0x01010101, xlo, 0);
        int sH = __dp4a(0x01010101, xhi, 0);
        total += d * xd * ((float)sc0 * aL + (float)sc1 * aH) - dmin * xd * ((float)mc0 * sL + (float)mc1 * sH);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}
// Q5_K x Q8_K: coalesced 128B qs load per warp; qh high bits expanded with __vcmpeq4
__device__ __forceinline__ float b_q5k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int g = lane >> 3;
    int boff = (lane & 7) * 4;
    int j0 = 2 * g, j1 = j0 + 1;
    uint32_t maskL = (1u << (2 * g)) * 0x01010101u;
    uint32_t maskH = (1u << (2 * g + 1)) * 0x01010101u;
    float total = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 176;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
        float dmin = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        int sc0, mc0, sc1, mc1;
        b_sc_dev(blk + 4, j0, sc0, mc0);
        b_sc_dev(blk + 4, j1, sc1, mc1);
        uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 48 + lane * 4);
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 16 + boff);
        uint32_t selL = __vcmpeq4(qh & maskL, maskL) & 0x10101010u;
        uint32_t selH = __vcmpeq4(qh & maskH, maskH) & 0x10101010u;
        uint32_t lo = (q & 0x0F0F0F0Fu) | selL;
        uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | selH;
        const uint8_t* xp = xqb + g * 64 + boff;
        int xlo = *reinterpret_cast<const int*>(xp);
        int xhi = *reinterpret_cast<const int*>(xp + 32);
        int aL = __dp4a((int)lo, xlo, 0);
        int aH = __dp4a((int)hi, xhi, 0);
        int sL = __dp4a(0x01010101, xlo, 0);
        int sH = __dp4a(0x01010101, xhi, 0);
        total += d * xd * ((float)sc0 * aL + (float)sc1 * aH) - dmin * xd * ((float)mc0 * sL + (float)mc1 * sH);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}
// IQ4_XS x Q8_K: coalesced 128B qs load per warp + warp-shuffle LUT lookup
__device__ __forceinline__ float b_iq4xs_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int lut = (int)B_Q4_KV[lane & 15];
    int ib = lane >> 2;
    int joff = (lane & 3) * 4;
    float total = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 136;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 8 + lane * 4);
        int n0 = q & 0xF, n1 = (q >> 8) & 0xF, n2 = (q >> 16) & 0xF, n3 = (q >> 24) & 0xF;
        int h0 = (q >> 4) & 0xF, h1 = (q >> 12) & 0xF, h2 = (q >> 20) & 0xF, h3 = (q >> 28) & 0xF;
        uint32_t wlo = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n0)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n1) << 8)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n2) << 16)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n3) << 24);
        uint32_t whi = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h0)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h1) << 8)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h2) << 16)
                     | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h3) << 24);
        const uint8_t* xp = xqb + ib * 32 + joff;
        int xlo = *reinterpret_cast<const int*>(xp);
        int xhi = *reinterpret_cast<const int*>(xp + 16);
        int a = __dp4a((int)wlo, xlo, 0) + __dp4a((int)whi, xhi, 0);
        uint32_t sl4 = *reinterpret_cast<const uint32_t*>(blk + 4);
        uint16_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
        int ls = ((sl4 >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        total += d * xd * (float)(ls - 32) * (float)a;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}
// Q6_K x Q8_K: 16 lanes per 256-block (2 blocks per warp), coalesced ql/qh loads, byte-wise -32 bias
__device__ __forceinline__ float b_q6k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int lin = lane & 15;
    int bbase = lane >> 4;
    int h = lin >> 3;
    int c = lin & 7;
    int sub = c >> 2;
    int l0 = c * 4;
    int g0 = h * 8 + sub;
    float total = 0.f;
    for (int b = bbase; b < nblk; b += 2) {
        const uint8_t* blk = wrow + (size_t)b * 210;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint32_t qla = b_q6k_ld32_even(blk + h * 64 + l0);
        uint32_t qlb = b_q6k_ld32_even(blk + h * 64 + 32 + l0);
        uint32_t qh = b_q6k_ld32_even(blk + 128 + h * 32 + l0);
        uint32_t q1 = (qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
        uint32_t q2 = (qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
        uint32_t q3 = ((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
        uint32_t q4 = ((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
        q1 = b_q6_sub32_bytes(q1); q2 = b_q6_sub32_bytes(q2); q3 = b_q6_sub32_bytes(q3); q4 = b_q6_sub32_bytes(q4);
        const uint8_t* xp = xqb + h * 128 + l0;
        int a1 = __dp4a((int)q1, *reinterpret_cast<const int*>(xp), 0);
        int a2v = __dp4a((int)q2, *reinterpret_cast<const int*>(xp + 32), 0);
        int a3 = __dp4a((int)q3, *reinterpret_cast<const int*>(xp + 64), 0);
        int a4 = __dp4a((int)q4, *reinterpret_cast<const int*>(xp + 96), 0);
        float s = (float)a1 * (float)sc[g0] + (float)a2v * (float)sc[g0 + 2]
                + (float)a3 * (float)sc[g0 + 4] + (float)a4 * (float)sc[g0 + 6];
        total += d * xd * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}
__device__ __forceinline__ float b_hot_row_dot(int type, const uint8_t* w, const uint8_t* xq, int K) {
    if (type == 12) return b_q4k_row_dot_q(w, xq, K);
    if (type == 13) return b_q5k_row_dot_q(w, xq, K);
    if (type == 14) return b_q6k_row_dot_q(w, xq, K);
    return b_iq4xs_row_dot_q(w, xq, K);
}

__global__ void k_q4_b_hot_quant(const float* __restrict__ x, uint8_t* __restrict__ out, int T) {
    int t = blockIdx.y, b = blockIdx.x, lane = threadIdx.x;
    const float* xb = x + (size_t)t * 2048 + b * 256 + lane * 8;
    uint8_t* q = out + ((size_t)t * 8 + b) * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { vals[k] = xb[k]; amax = fmaxf(amax, fabsf(vals[k])); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int8_t* qs = reinterpret_cast<int8_t*>(q);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { int v = __float2int_rn(vals[k] * id); v = max(-127, min(127, v)); qs[lane * 8 + k] = (int8_t)v; s += v; }
    float* bs16 = reinterpret_cast<float*>(q + 260);
    float* bs32 = reinterpret_cast<float*>(q + 324);
    int pair = s + __shfl_xor_sync(0xffffffffu, s, 1);
    if ((lane & 1) == 0) bs16[lane >> 1] = (float)pair;
    int quad = pair + __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((lane & 3) == 0) bs32[lane >> 2] = (float)quad;
    if (lane == 0) *reinterpret_cast<float*>(q + 256) = d;
}
template<int TYPE, int R>
__device__ __forceinline__ void b_hot_gateup_rows(const uint8_t* __restrict__ cache, const Q4HotGateItem& it, int gate_bytes,
                                                  const uint8_t* __restrict__ sxq, int lane, int row0, bool is_up, float acc[R]) {
    constexpr int BS = (TYPE == 12) ? 144 : (TYPE == 13 ? 176 : (TYPE == 14 ? 210 : 136));
    constexpr int RB = 8 * BS;
    const uint8_t* w0 = cache + (size_t)it.off + (is_up ? (size_t)gate_bytes : 0) + (size_t)row0 * RB;
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    if constexpr (TYPE == 12 || TYPE == 13) {
        int g = lane >> 3, boff = (lane & 7) * 4, j0 = 2 * g, j1 = j0 + 1;
        uint32_t maskL = 0, maskH = 0;
        if constexpr (TYPE == 13) { maskL = (1u << (2 * g)) * 0x01010101u; maskH = (1u << (2 * g + 1)) * 0x01010101u; }
        for (int b = 0; b < 8; ++b) {
            const uint8_t* xqb = sxq + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + g * 64 + boff;
            int xlo = *reinterpret_cast<const int*>(xp);
            int xhi = *reinterpret_cast<const int*>(xp + 32);
            int sL = __dp4a(0x01010101, xlo, 0);
            int sH = __dp4a(0x01010101, xhi, 0);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
                float dmin = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
                int sc0, mc0, sc1, mc1;
                b_sc_dev(blk + 4, j0, sc0, mc0);
                b_sc_dev(blk + 4, j1, sc1, mc1);
                int aL, aH;
                if constexpr (TYPE == 12) {
                    uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + lane * 4);
                    aL = __dp4a((int)(q & 0x0F0F0F0Fu), xlo, 0);
                    aH = __dp4a((int)((q >> 4) & 0x0F0F0F0Fu), xhi, 0);
                } else {
                    uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 48 + lane * 4);
                    uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 16 + boff);
                    uint32_t selL = __vcmpeq4(qh & maskL, maskL) & 0x10101010u;
                    uint32_t selH = __vcmpeq4(qh & maskH, maskH) & 0x10101010u;
                    uint32_t lo = (q & 0x0F0F0F0Fu) | selL;
                    uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | selH;
                    aL = __dp4a((int)lo, xlo, 0);
                    aH = __dp4a((int)hi, xhi, 0);
                }
                acc[r] += d * xd * ((float)sc0 * aL + (float)sc1 * aH) - dmin * xd * ((float)mc0 * sL + (float)mc1 * sH);
            }
        }
    } else if constexpr (TYPE == 23) {
        int lut = (int)B_Q4_KV[lane & 15];
        int ib = lane >> 2;
        int joff = (lane & 3) * 4;
        for (int b = 0; b < 8; ++b) {
            const uint8_t* xqb = sxq + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + ib * 32 + joff;
            int xlo = *reinterpret_cast<const int*>(xp);
            int xhi = *reinterpret_cast<const int*>(xp + 16);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
                uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 8 + lane * 4);
                int n0 = q & 0xF, n1 = (q >> 8) & 0xF, n2 = (q >> 16) & 0xF, n3 = (q >> 24) & 0xF;
                int h0 = (q >> 4) & 0xF, h1 = (q >> 12) & 0xF, h2 = (q >> 20) & 0xF, h3 = (q >> 28) & 0xF;
                uint32_t wlo = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n0)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n1) << 8)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n2) << 16)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n3) << 24);
                uint32_t whi = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h0)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h1) << 8)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h2) << 16)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h3) << 24);
                int a = __dp4a((int)wlo, xlo, 0) + __dp4a((int)whi, xhi, 0);
                uint32_t sl4 = *reinterpret_cast<const uint32_t*>(blk + 4);
                uint16_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
                int ls = ((sl4 >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                acc[r] += d * xd * (float)(ls - 32) * (float)a;
            }
        }
    } else {
        int lin = lane & 15, bbase = lane >> 4;
        int h = lin >> 3, c = lin & 7, sub = c >> 2, l0 = c * 4, g0 = h * 8 + sub;
        for (int b = bbase; b < 8; b += 2) {
            const uint8_t* xqb = sxq + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + h * 128 + l0;
            int x1 = *reinterpret_cast<const int*>(xp), x2 = *reinterpret_cast<const int*>(xp + 32);
            int x3 = *reinterpret_cast<const int*>(xp + 64), x4 = *reinterpret_cast<const int*>(xp + 96);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint32_t qla = b_q6k_ld32_even(blk + h * 64 + l0);
                uint32_t qlb = b_q6k_ld32_even(blk + h * 64 + 32 + l0);
                uint32_t qh = b_q6k_ld32_even(blk + 128 + h * 32 + l0);
                uint32_t q1 = (qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
                uint32_t q2 = (qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
                uint32_t q3 = ((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                uint32_t q4 = ((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
                q1 = b_q6_sub32_bytes(q1); q2 = b_q6_sub32_bytes(q2); q3 = b_q6_sub32_bytes(q3); q4 = b_q6_sub32_bytes(q4);
                int a1 = __dp4a((int)q1, x1, 0), a2v = __dp4a((int)q2, x2, 0);
                int a3 = __dp4a((int)q3, x3, 0), a4 = __dp4a((int)q4, x4, 0);
                float s = (float)a1 * (float)sc[g0] + (float)a2v * (float)sc[g0 + 2]
                        + (float)a3 * (float)sc[g0 + 4] + (float)a4 * (float)sc[g0 + 6];
                acc[r] += d * xd * s;
            }
        }
    }
}
template<int TYPE>
__global__ void k_q4_b_hot_gateup_t(const Q4HotGateItem* __restrict__ items, int n_items, const uint8_t* __restrict__ cache,
                                    const uint8_t* __restrict__ cache2, const uint8_t* __restrict__ xq, int gate_bytes, __half* __restrict__ gate, __half* __restrict__ up) {
    constexpr int R = 8;
    __shared__ __align__(16) uint8_t sxq[3072];
    int i = blockIdx.x;
    if (i >= n_items) return;
    const Q4HotGateItem it = items[i];
    const int* src = reinterpret_cast<const int*>(xq + (size_t)it.t * 3072);
    int* dst = reinterpret_cast<int*>(sxq);
    #pragma unroll
    for (int k = threadIdx.x; k < 768; k += 256) dst[k] = src[k];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int rowg = (blockIdx.y * 8 + warp) * R;
    bool is_up = rowg >= 512;
    int row0 = is_up ? rowg - 512 : rowg;
    if (row0 >= 512) return;
    float acc[R];
    bool use2 = (it.off & 0x80000000u) != 0u;
    Q4HotGateItem it2 = it;
    it2.off = it.off & 0x7fffffffu;
    b_hot_gateup_rows<TYPE, R>(use2 ? cache2 : cache, it2, gate_bytes, sxq, lane, row0, is_up, acc);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
        if (lane == 0) (is_up ? up : gate)[(size_t)it.orig * 512 + row0 + r] = __float2half(acc[r]);
    }
}
__global__ void k_q4_b_hot_swiglu_quant(int n_items, const __half* __restrict__ gate, const __half* __restrict__ up, uint8_t* __restrict__ xq_h) {
    int i = blockIdx.y; if (i >= n_items) return;
    int b = blockIdx.x, lane = threadIdx.x;
    const __half* gb = gate + (size_t)i * 512 + b * 256 + lane * 8;
    const __half* ub = up + (size_t)i * 512 + b * 256 + lane * 8;
    uint8_t* q = xq_h + ((size_t)i * 2 + b) * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { float g = __half2float(gb[k]); float h = (g / (1.f + __expf(-g))) * __half2float(ub[k]); vals[k] = h; amax = fmaxf(amax, fabsf(h)); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int8_t* qs = reinterpret_cast<int8_t*>(q);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { int v = __float2int_rn(vals[k] * id); v = max(-127, min(127, v)); qs[lane * 8 + k] = (int8_t)v; s += v; }
    float* bs16 = reinterpret_cast<float*>(q + 260);
    float* bs32 = reinterpret_cast<float*>(q + 324);
    int pair = s + __shfl_xor_sync(0xffffffffu, s, 1);
    if ((lane & 1) == 0) bs16[lane >> 1] = (float)pair;
    int quad = pair + __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((lane & 3) == 0) bs32[lane >> 2] = (float)quad;
    if (lane == 0) *reinterpret_cast<float*>(q + 256) = d;
}
template<int TYPE, int R>
__device__ __forceinline__ void b_hot_down_rows(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ sxh_item,
                                                 int lane, float itw, float acc[R]) {
    constexpr int BS = (TYPE == 14) ? 210 : (TYPE == 13 ? 176 : (TYPE == 12 ? 144 : 136));
    constexpr int RB = 2 * BS;
    if constexpr (TYPE == 12 || TYPE == 13) {
        int g = lane >> 3, boff = (lane & 7) * 4, j0 = 2 * g, j1 = j0 + 1;
        uint32_t maskL = 0, maskH = 0;
        if constexpr (TYPE == 13) { maskL = (1u << (2 * g)) * 0x01010101u; maskH = (1u << (2 * g + 1)) * 0x01010101u; }
        for (int b = 0; b < 2; ++b) {
            const uint8_t* xqb = sxh_item + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + g * 64 + boff;
            int xlo = *reinterpret_cast<const int*>(xp);
            int xhi = *reinterpret_cast<const int*>(xp + 32);
            int sL = __dp4a(0x01010101, xlo, 0);
            int sH = __dp4a(0x01010101, xhi, 0);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
                float dmin = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
                int sc0, mc0, sc1, mc1;
                b_sc_dev(blk + 4, j0, sc0, mc0);
                b_sc_dev(blk + 4, j1, sc1, mc1);
                int aL, aH;
                if constexpr (TYPE == 12) {
                    uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + lane * 4);
                    aL = __dp4a((int)(q & 0x0F0F0F0Fu), xlo, 0);
                    aH = __dp4a((int)((q >> 4) & 0x0F0F0F0Fu), xhi, 0);
                } else {
                    uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 48 + lane * 4);
                    uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 16 + boff);
                    uint32_t selL = __vcmpeq4(qh & maskL, maskL) & 0x10101010u;
                    uint32_t selH = __vcmpeq4(qh & maskH, maskH) & 0x10101010u;
                    uint32_t lo = (q & 0x0F0F0F0Fu) | selL;
                    uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | selH;
                    aL = __dp4a((int)lo, xlo, 0);
                    aH = __dp4a((int)hi, xhi, 0);
                }
                float v = d * xd * ((float)sc0 * aL + (float)sc1 * aH) - dmin * xd * ((float)mc0 * sL + (float)mc1 * sH);
                acc[r] += itw * v;
            }
        }
    } else if constexpr (TYPE == 23) {
        int lut = (int)B_Q4_KV[lane & 15];
        int ib = lane >> 2, joff = (lane & 3) * 4;
        for (int b = 0; b < 2; ++b) {
            const uint8_t* xqb = sxh_item + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + ib * 32 + joff;
            int xlo = *reinterpret_cast<const int*>(xp);
            int xhi = *reinterpret_cast<const int*>(xp + 16);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk));
                uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 8 + lane * 4);
                int n0 = q & 0xF, n1 = (q >> 8) & 0xF, n2 = (q >> 16) & 0xF, n3 = (q >> 24) & 0xF;
                int h0 = (q >> 4) & 0xF, h1 = (q >> 12) & 0xF, h2 = (q >> 20) & 0xF, h3 = (q >> 28) & 0xF;
                uint32_t wlo = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n0)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n1) << 8)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n2) << 16)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, n3) << 24);
                uint32_t whi = (uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h0)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h1) << 8)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h2) << 16)
                             | ((uint32_t)(uint8_t)__shfl_sync(0xffffffffu, lut, h3) << 24);
                int a = __dp4a((int)wlo, xlo, 0) + __dp4a((int)whi, xhi, 0);
                uint32_t sl4 = *reinterpret_cast<const uint32_t*>(blk + 4);
                uint16_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
                int ls = ((sl4 >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                acc[r] += itw * d * xd * (float)(ls - 32) * (float)a;
            }
        }
    } else {
        int lin = lane & 15, bbase = lane >> 4;
        int h = lin >> 3, c = lin & 7, sub = c >> 2, l0 = c * 4, g0 = h * 8 + sub;
        for (int b = bbase; b < 2; b += 2) {
            const uint8_t* xqb = sxh_item + b * 384;
            float xd = *reinterpret_cast<const float*>(xqb + 256);
            const uint8_t* xp = xqb + h * 128 + l0;
            int x1 = *reinterpret_cast<const int*>(xp), x2 = *reinterpret_cast<const int*>(xp + 32);
            int x3 = *reinterpret_cast<const int*>(xp + 64), x4 = *reinterpret_cast<const int*>(xp + 96);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w0 + r * RB + b * BS;
                float d = b_h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint32_t qla = b_q6k_ld32_even(blk + h * 64 + l0);
                uint32_t qlb = b_q6k_ld32_even(blk + h * 64 + 32 + l0);
                uint32_t qh = b_q6k_ld32_even(blk + 128 + h * 32 + l0);
                uint32_t q1 = (qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
                uint32_t q2 = (qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
                uint32_t q3 = ((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                uint32_t q4 = ((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
                q1 = b_q6_sub32_bytes(q1); q2 = b_q6_sub32_bytes(q2); q3 = b_q6_sub32_bytes(q3); q4 = b_q6_sub32_bytes(q4);
                int a1 = __dp4a((int)q1, x1, 0), a2v = __dp4a((int)q2, x2, 0);
                int a3 = __dp4a((int)q3, x3, 0), a4 = __dp4a((int)q4, x4, 0);
                float s = (float)a1 * (float)sc[g0] + (float)a2v * (float)sc[g0 + 2]
                        + (float)a3 * (float)sc[g0 + 4] + (float)a4 * (float)sc[g0 + 6];
                acc[r] += itw * d * xd * s;
            }
        }
    }
}
template<int TYPE>
__global__ void k_q4_b_hot_down_t(const Q4HotItem* __restrict__ items, const int* __restrict__ toff, int T,
                                  const uint8_t* __restrict__ cache, const uint8_t* __restrict__ cache2, const uint8_t* __restrict__ xq_h,
                                  int gate_bytes, float* __restrict__ hot_moe) {
    constexpr int R = 8;
    __shared__ __align__(16) uint8_t sxh[8 * 768];
    int t = blockIdx.y;
    if (t >= T) return;
    int i0 = toff[t], i1 = toff[t + 1], n = i1 - i0;
    if (n > 8) n = 8;
    if (n > 0) {
        const int* src = reinterpret_cast<const int*>(xq_h + (size_t)i0 * 768);
        int* dst = reinterpret_cast<int*>(sxh);
        for (int k = threadIdx.x; k < n * 192; k += 256) dst[k] = src[k];
    }
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= 2048) return;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int idx = 0; idx < n; ++idx) {
        const Q4HotItem it = items[i0 + idx];
        constexpr int BS = (TYPE == 14) ? 210 : (TYPE == 13 ? 176 : (TYPE == 12 ? 144 : 136));
        bool use2 = (it.off & 0x80000000u) != 0u;
        size_t offv = (size_t)(it.off & 0x7fffffffu);
        const uint8_t* w0 = (use2 ? cache2 : cache) + offv + (size_t)2 * gate_bytes + (size_t)row0 * (2 * BS);
        b_hot_down_rows<TYPE, R>(w0, sxh + idx * 768, lane, it.weight, acc);
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
        if (lane == 0) hot_moe[(size_t)t * 2048 + row0 + r] = acc[r];
    }
}
__global__ void k_q4_b_router_gemm(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int T, int N, int K) {
    constexpr int BM = 64, TN = 32, BK = 16, TI = TN / 16;
    __shared__ float sW[BM][BK];
    __shared__ float sX[BK][TN + 1];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * BM, t0 = blockIdx.y * TN;
    int ty = tid >> 4, tx = tid & 15;
    float acc[4][TI];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < TI; ++j) acc[i][j] = 0.f;
    int wr = tid >> 2, wk = (tid & 3) * 4;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int row = row0 + wr;
        float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < N) wv = *reinterpret_cast<const float4*>(W + (size_t)row * K + k0 + wk);
        *reinterpret_cast<float4*>(&sW[wr][wk]) = wv;
        for (int idx = tid; idx < TN * 4; idx += 256) {
            int tl = idx >> 2, g4 = (idx & 3) * 4;
            int t = t0 + tl;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) xv = *reinterpret_cast<const float4*>(X + (size_t)t * K + k0 + g4);
            sX[g4 + 0][tl] = xv.x; sX[g4 + 1][tl] = xv.y; sX[g4 + 2][tl] = xv.z; sX[g4 + 3][tl] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float w0 = sW[ty + 0][kk], w1 = sW[ty + 16][kk], w2 = sW[ty + 32][kk], w3 = sW[ty + 48][kk];
            #pragma unroll
            for (int j = 0; j < TI; ++j) {
                float x = sX[kk][tx + 16 * j];
                acc[0][j] = fmaf(w0, x, acc[0][j]);
                acc[1][j] = fmaf(w1, x, acc[1][j]);
                acc[2][j] = fmaf(w2, x, acc[2][j]);
                acc[3][j] = fmaf(w3, x, acc[3][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = row0 + ty + 16 * i;
        if (row < N) {
            #pragma unroll
            for (int j = 0; j < TI; ++j) {
                int t = t0 + tx + 16 * j;
                if (t < T) Y[(size_t)t * N + row] = acc[i][j];
            }
        }
    }
}
__global__ void k_q4_b_router(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int T, int K, int N) {
    int t = blockIdx.x, n = threadIdx.x;
    if (t >= T || n >= N) return;
    const float* x = X + (size_t)t * K;
    const float* w = W + (size_t)n * K;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = 0; i < K; i += 4) {
        float4 wv = *reinterpret_cast<const float4*>(w + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        a0 += wv.x * xv.x; a1 += wv.y * xv.y; a2 += wv.z * xv.z; a3 += wv.w * xv.w;
    }
    Y[(size_t)t * N + n] = (a0 + a1) + (a2 + a3);
}
__global__ void k_q4_b_router_select(const float* __restrict__ lg, int T, int N, int topk,
                                    int* __restrict__ ids, float* __restrict__ wts) {
    __shared__ float p[256], red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wide = tid >> 5;
    if (t >= T) return;
    float v = (tid < N) ? lg[(size_t)t * N + tid] : -1e30f;
    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) red[wide] = mx;
    __syncthreads();
    float m = red[0]; for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    float e = expf(v - m);
    p[tid] = e;
    float ss = e;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wide] = ss;
    __syncthreads();
    float sum = 0.f; for (int i = 0; i < 8; ++i) sum += red[i];
    float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    __syncthreads();
    p[tid] = e * inv;
    __syncthreads();
    if (tid == 0) {
        float sel[16];
        for (int j = 0; j < topk; ++j) {
            float best = -1.f; int bi = 0;
            for (int i = 0; i < N; ++i) {
                if (p[i] > best) { best = p[i]; bi = i; }
            }
            p[bi] = -1.f;
            ids[(size_t)t * topk + j] = bi; sel[j] = best;
        }
        float ws = 0.f; for (int j = 0; j < topk; ++j) ws += sel[j];
        float winv = (ws > 0.f) ? (1.f / ws) : 0.f;
        for (int j = 0; j < topk; ++j) wts[(size_t)t * topk + j] = sel[j] * winv;
    }
}

__global__ void k_q4_b_hc_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int T, int streams, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    size_t off = ((size_t)t * streams + s) * n;
    const float* xs = x + off; float* ys = y + off; const float* ws = w + (size_t)s * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = xs[i]; ss += v * v; }
    #pragma unroll
    for (int off2 = 16; off2 > 0; off2 >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off2);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) ys[i] = xs[i] * inv * ws[i];
}
__global__ void k_q4_b_hc_prep(const float* __restrict__ lo_inj, float* __restrict__ lo, float* __restrict__ inj, int T, int lr, int hc, float inv_hc) {
    int t = blockIdx.x, i = threadIdx.x;
    const float* src = lo_inj + (size_t)t * (lr + hc);
    if (i < lr) { float v = src[i] * inv_hc; lo[(size_t)t * lr + i] = v / (1.f + expf(-v)); }
    if (i < hc) { float v = src[lr + i] * inv_hc; inj[(size_t)t * hc + i] = 2.f / (1.f + expf(-v)); }
}
__global__ void k_q4_b_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int T, int streams, int n, float inv_hc) {
    int t = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t tb = (size_t)t * streams * n;
    float acc = 0.f;
    for (int s = 0; s < streams; ++s) acc += xn[tb + (size_t)s * n + i] * (1.f / (1.f + expf(-gate[tb + (size_t)s * n + i])));
    mixed[(size_t)t * n + i] = acc * inv_hc;
}
__global__ void k_q4_b_hc_combine_norm(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ iw,
                                       const float* __restrict__ normw, float* __restrict__ xn, int T, int streams, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    size_t sb = ((size_t)t * streams + s) * n;
    float* r = res + sb; float* y = xn + sb; const float* nw = normw + (size_t)s * n;
    const float* o = out + (size_t)t * n;
    float w = iw[(size_t)t * streams + s];
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = r[i] + o[i] * w; r[i] = v; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[i] = r[i] * inv * nw[i];
}
__global__ void k_q4_b_hc_combine(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ iw, int T, int streams, int n) {
    int s = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    if (t >= T) return;
    size_t sb = ((size_t)t * streams + s) * n;
    float w = iw[(size_t)t * streams + s];
    const float* o = out + (size_t)t * n;
    for (int j = i; j < n; j += blockDim.x) res[sb + j] += o[j] * w;
}
__global__ void k_q4_b_gdn_conv_norm(const float* __restrict__ xin, float* __restrict__ state, const float* __restrict__ w,
                                     float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vout, int T, float eps) {
    __shared__ float red[4];
    const int C = 8192;
    int blk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int c = blk * 128 + tid;
    for (int t = 0; t < T; ++t) {
        const float* xt = xin + (size_t)t * 12288;
        float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c], x = xt[c];
        float acc = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + x * w[c * 4 + 3];
        state[c] = h1; state[C + c] = h2; state[2 * C + c] = x;
        float y = acc / (1.f + expf(-acc));
        if (blk >= 32) {
            vout[(size_t)t * (32 * 128) + (blk - 32) * 128 + tid] = y;
        } else {
            float ss = y * y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
            if (lane == 0) red[wid] = ss;
            __syncthreads();
            float inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + eps);
            if (blk < 16) qn[(size_t)t * (16 * 128) + blk * 128 + tid] = y * inv * 0.08838834764831845f;
            else kn[(size_t)t * (16 * 128) + (blk - 16) * 128 + tid] = y * inv;
            __syncthreads();
        }
    }
}
__global__ void k_q4_b_gdn_step(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
                                const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                float* __restrict__ state, float* __restrict__ out, int T, int n_kh, int n_vh, int hd) {
    __shared__ float sk[128], sq[128], kvpart[4][32], opart[4][32];
    __shared__ float s_dec, s_bt;
    int node = blockIdx.x, h = node >> 2, col0 = (node & 3) << 5;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int vcol = col0 + lane;
    int kh = h % n_kh;
    float* S = state + (size_t)h * hd * hd;
    int k0 = warp << 5;
    float st[32];
    #pragma unroll
    for (int kk = 0; kk < 32; ++kk) st[kk] = S[(size_t)(k0 + kk) * hd + vcol];
    const float dtb = dt_bias[h], sa = ssm_a[h];
    for (int t = 0; t < T; ++t) {
        const float* knt = kn + (size_t)t * (n_kh * hd) + kh * hd;
        const float* qnt = qn + (size_t)t * (n_kh * hd) + kh * hd;
        if (tid == 0) {
            const float* bat = ba + (size_t)t * (2 * n_vh);
            float b = bat[h]; float a = bat[n_vh + h] + dtb;
            float sp = a > 20.f ? a : log1pf(expf(a));
            s_bt = 1.f / (1.f + expf(-b));
            s_dec = expf(sa * sp);
        }
        if (tid < hd) { sk[tid] = knt[tid]; sq[tid] = qnt[tid]; }
        __syncthreads();
        float dec = s_dec, bt = s_bt;
        float kv = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float sv = st[kk] * dec;
            st[kk] = sv;
            kv = fmaf(sv, sk[k0 + kk], kv);
        }
        kvpart[warp][lane] = kv;
        __syncthreads();
        float total = (kvpart[0][lane] + kvpart[1][lane]) + (kvpart[2][lane] + kvpart[3][lane]);
        float delta = (v[(size_t)t * (n_vh * 128) + h * hd + vcol] - total) * bt;
        float o = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float sv = fmaf(sk[k0 + kk], delta, st[kk]);
            st[kk] = sv;
            o = fmaf(sv, sq[k0 + kk], o);
        }
        opart[warp][lane] = o;
        __syncthreads();
        if (warp == 0) out[(size_t)t * (n_vh * hd) + h * hd + vcol] = (opart[0][lane] + opart[1][lane]) + (opart[2][lane] + opart[3][lane]);
        __syncthreads();
    }
    #pragma unroll
    for (int kk = 0; kk < 32; ++kk) S[(size_t)(k0 + kk) * hd + vcol] = st[kk];
}
__global__ void k_q4_b_gdn_norm_gated(const float* __restrict__ out_f32, const float* __restrict__ z, const float* __restrict__ nw,
                                      float* __restrict__ core, int T, int n_vh, int hd, float eps) {
    __shared__ float red[4];
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* o = out_f32 + (size_t)t * (n_vh * hd) + h * hd;
    const float* zt = z + (size_t)t * 12288 + 8192 + h * hd;
    float ss = o[tid] * o[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    float g = 1.f / (1.f + expf(-zt[tid]));
    core[(size_t)t * (n_vh * hd) + h * hd + tid] = o[tid] * inv * nw[tid] * g;
}

// ---- Hybrid host/GPU-prefix KV attention support ----
#define Q4_B_MAX_SEL 2064
__device__ __forceinline__ void b_store_kv_i8(int8_t* __restrict__ dst, __half* __restrict__ sdst, float v, int row, int tid, int lane, int wid) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float sc = amax / 127.0f;
    float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    dst[(size_t)row * 256 + tid] = (int8_t)q;
    if (lane == 0) sdst[(size_t)row * 8 + wid] = __float2half(sc);
}
__global__ void k_q4_b_attn_prep_hybrid(const float* __restrict__ qgate, const float* __restrict__ kraw, const float* __restrict__ vraw,
    const float* __restrict__ qnorm, const float* __restrict__ knorm, const float* __restrict__ inv_freq,
    const int* __restrict__ d_pos, int8_t* __restrict__ kg, int8_t* __restrict__ vg, __half* __restrict__ ks, __half* __restrict__ vs,
    int gcap, __half* __restrict__ kh, __half* __restrict__ vh, int max_ctx, float* __restrict__ q_out, float eps) {
    __shared__ float buf[256];
    int pos = *d_pos;
    __shared__ float red[8];
    int hb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (hb >= 18) {
        int khd = hb - 18;
        float vv = vraw[khd * 256 + tid];
        if (pos < gcap) b_store_kv_i8(vg, vs, vv, khd * gcap + pos, tid, lane, wid);
        else {
            __half* dst = vh + ((size_t)khd * max_ctx + pos) * 256;
            dst[tid] = __float2half(vv);
        }
        return;
    }
    bool is_q = hb < 16;
    int h = is_q ? hb : hb - 16;
    const float* src = is_q ? (qgate + h * 512) : (kraw + h * 256);
    const float* nw = is_q ? qnorm : knorm;
    float xv = src[tid];
    float ss = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / 256.f + eps);
    buf[tid] = xv * inv * nw[tid];
    __syncthreads();
    if (tid < 32) {
        float x0 = buf[tid], x1 = buf[tid + 32];
        float ang = (float)pos * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        buf[tid] = x0 * c - x1 * s; buf[tid + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    if (is_q) q_out[h * 256 + tid] = buf[tid];
    else if (pos < gcap) b_store_kv_i8(kg, ks, buf[tid], h * gcap + pos, tid, lane, wid);
    else {
        __half* dst = kh + ((size_t)h * max_ctx + pos) * 256;
        dst[tid] = __float2half(buf[tid]);
    }
}
__global__ void k_q4_b_attn_prep_hybrid_batched(const float* __restrict__ qgate, const float* __restrict__ kraw,
    const float* __restrict__ vraw, const float* __restrict__ qnorm, const float* __restrict__ knorm,
    const float* __restrict__ inv_freq, const int* __restrict__ d_pos, int8_t* __restrict__ kg, int8_t* __restrict__ vg,
    __half* __restrict__ ks, __half* __restrict__ vs, int gcap, __half* __restrict__ kh, __half* __restrict__ vh,
    int max_ctx, float* __restrict__ q_out, int T, float eps) {
    __shared__ float buf[256];
    __shared__ float red[8];
    int hb = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (t >= T) return;
    int pos = d_pos[t];
    const float* qg_t = qgate + (size_t)t * 8192;
    const float* kr_t = kraw + (size_t)t * 512;
    const float* vr_t = vraw + (size_t)t * 512;
    float* qo_t = q_out + (size_t)t * 4096;
    if (hb >= 18) {
        int khd = hb - 18;
        float vv = vr_t[khd * 256 + tid];
        if (pos < gcap) b_store_kv_i8(vg, vs, vv, khd * gcap + pos, tid, lane, wid);
        else {
            __half* dst = vh + ((size_t)khd * max_ctx + pos) * 256;
            dst[tid] = __float2half(vv);
        }
        return;
    }
    bool is_q = hb < 16;
    int h = is_q ? hb : hb - 16;
    const float* src = is_q ? (qg_t + h * 512) : (kr_t + h * 256);
    const float* nw = is_q ? qnorm : knorm;
    float xv = src[tid];
    float ss = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / 256.f + eps);
    buf[tid] = xv * inv * nw[tid];
    __syncthreads();
    if (tid < 32) {
        float x0 = buf[tid], x1 = buf[tid + 32];
        float ang = (float)pos * inv_freq[tid]; float sn, c; __sincosf(ang, &sn, &c);
        buf[tid] = x0 * c - x1 * sn; buf[tid + 32] = x0 * sn + x1 * c;
    }
    __syncthreads();
    if (is_q) qo_t[h * 256 + tid] = buf[tid];
    else if (pos < gcap) b_store_kv_i8(kg, ks, buf[tid], h * gcap + pos, tid, lane, wid);
    else {
        __half* dst = kh + ((size_t)h * max_ctx + pos) * 256;
        dst[tid] = __float2half(buf[tid]);
    }
}
__global__ void k_q4_b_qsa_gather_hybrid(const int* __restrict__ sel_idx, const int* __restrict__ n_sel_dev,
    const int8_t* __restrict__ kg, const int8_t* __restrict__ vg, const __half* __restrict__ ks, const __half* __restrict__ vs, int gcap,
    const __half* __restrict__ kh, const __half* __restrict__ vh, int max_ctx, __half* __restrict__ kdst, __half* __restrict__ vdst) {
    int n_sel = *n_sel_dev;
    if (n_sel <= 0) return;
    int lane = threadIdx.x & 31;
    int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int total = n_sel * 4;
    for (int r = gwarp; r < total; r += nwarps) {
        int p = r >> 2;
        int sub = r & 3;
        int kvh = sub & 1;
        int isv = sub >> 1;
        int pos = sel_idx[p];
        __half* dst = (isv ? vdst : kdst) + ((size_t)kvh * Q4_B_MAX_SEL + (size_t)p) * 256 + lane * 8;
        if (pos < gcap) {
            size_t row = (size_t)kvh * gcap + pos;
            const int8_t* src = (isv ? vg : kg) + row * 256 + lane * 8;
            float sc = __half2float((isv ? vs : ks)[row * 8 + (lane >> 2)]);
            uint2 packed = *reinterpret_cast<const uint2*>(src);
            const int8_t* qb = reinterpret_cast<const int8_t*>(&packed);
            __half2 out[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                out[k] = __floats2half2_rn((float)qb[2 * k] * sc, (float)qb[2 * k + 1] * sc);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
        } else {
            const __half* src = (isv ? vh : kh) + ((size_t)kvh * max_ctx + (size_t)pos) * 256 + lane * 8;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }
    }
}
__global__ void k_q4_b_qsa_scores(const float* __restrict__ q_out, const int* __restrict__ n_sel_dev,
                                const __half* __restrict__ ksel, float* __restrict__ scores) {
    __shared__ __align__(16) __half sh[16][256];
    int c = blockIdx.x, kvh = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int n_sel = *n_sel_dev;
    if (n_sel <= 0) return;
    int cs = (n_sel + 31) / 32;
    int start = c * cs, end = start + cs;
    if (end > n_sel) end = n_sel;
    if (start >= end) return;
    int qh = kvh * 8 + wid;
    float qreg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qreg[j] = q_out[qh * 256 + lane * 8 + j];
    const __half* kbase = ksel + (size_t)kvh * Q4_B_MAX_SEL * 256;
    for (int base = start; base < end; base += 16) {
        int nv = end - base; if (nv > 16) nv = 16;
        if (wid < nv) *reinterpret_cast<uint4*>(&sh[wid][lane * 8]) = *reinterpret_cast<const uint4*>(kbase + (size_t)(base + wid) * 256 + lane * 8);
        if (8 + wid < nv) *reinterpret_cast<uint4*>(&sh[8 + wid][lane * 8]) = *reinterpret_cast<const uint4*>(kbase + (size_t)(base + 8 + wid) * 256 + lane * 8);
        __syncthreads();
        for (int r = 0; r < nv; ++r) {
            const __half* row = sh[r] + lane * 8;
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qreg[j], __half2float(row[j]), dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) scores[(size_t)qh * 2060 + base + r] = dot * 0.0625f;
        }
        __syncthreads();
    }
}
__global__ void k_q4_b_qsa_softmax(const int* __restrict__ n_sel_dev, float* __restrict__ scores) {
    __shared__ float red[8];
    int qh = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int n_sel = *n_sel_dev;
    float* sc = scores + (size_t)qh * 2060;
    if (n_sel <= 0) return;
    float mx = -1e30f;
    for (int p = tid; p < n_sel; p += 256) mx = fmaxf(mx, sc[p]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    float gmax = red[0]; for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, red[i]);
    float sum = 0.f;
    for (int p = tid; p < n_sel; p += 256) { float e = __expf(sc[p] - gmax); sc[p] = e; sum += e; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    float gsum = 0.f; for (int i = 0; i < 8; ++i) gsum += red[i];
    float inv = 1.f / gsum;
    for (int p = tid; p < n_sel; p += 256) sc[p] *= inv;
}
__global__ void k_q4_b_qsa_vsum(const float* __restrict__ qgate, const float* __restrict__ scores, const int* __restrict__ n_sel_dev,
                              const __half* __restrict__ vsel, float* __restrict__ out) {
    int h = blockIdx.x >> 2, q = blockIdx.x & 3, tid = threadIdx.x;
    int n_sel = *n_sel_dev;
    int d = q * 64 + tid;
    int kvh = h >> 3;
    const __half* vb = vsel + (size_t)kvh * Q4_B_MAX_SEL * 256;
    const float* sc = scores + (size_t)h * 2060;
    float acc = 0.f;
    int p = 0;
    for (; p + 8 <= n_sel; p += 8) {
        float v0 = __half2float(vb[(size_t)(p + 0) * 256 + d]);
        float v1 = __half2float(vb[(size_t)(p + 1) * 256 + d]);
        float v2 = __half2float(vb[(size_t)(p + 2) * 256 + d]);
        float v3 = __half2float(vb[(size_t)(p + 3) * 256 + d]);
        float v4 = __half2float(vb[(size_t)(p + 4) * 256 + d]);
        float v5 = __half2float(vb[(size_t)(p + 5) * 256 + d]);
        float v6 = __half2float(vb[(size_t)(p + 6) * 256 + d]);
        float v7 = __half2float(vb[(size_t)(p + 7) * 256 + d]);
        acc = fmaf(sc[p + 0], v0, acc); acc = fmaf(sc[p + 1], v1, acc);
        acc = fmaf(sc[p + 2], v2, acc); acc = fmaf(sc[p + 3], v3, acc);
        acc = fmaf(sc[p + 4], v4, acc); acc = fmaf(sc[p + 5], v5, acc);
        acc = fmaf(sc[p + 6], v6, acc); acc = fmaf(sc[p + 7], v7, acc);
    }
    for (; p < n_sel; ++p) acc = fmaf(sc[p], __half2float(vb[(size_t)p * 256 + d]), acc);
    float gate = 1.f / (1.f + __expf(-qgate[h * 512 + 256 + d]));
    out[h * 256 + d] = (n_sel > 0) ? acc * gate : 0.f;
}

// ---- Fast single-block indexer top-k for n_completed <= max_groups_used (<=4096) ----
__device__ __forceinline__ uint32_t b_q4_idx_key(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ bool b_q4_idx_better(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}
__global__ void k_q4_b_idx_score(const float* __restrict__ iq_out, const int8_t* __restrict__ pooled,
    const __half* __restrict__ psc, const int* __restrict__ d_pos, float* __restrict__ scores) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int n_completed = (*d_pos + 1) >> 2;
    if (g >= n_completed) return;
    const int8_t* pg = pooled + (size_t)g * 128;
    const __half* sg = psc + (size_t)g * 4;
    float dots[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int d = 0; d < 128; d += 4) {
        uint32_t w = *reinterpret_cast<const uint32_t*>(pg + d);
        float sc = __half2float(sg[d >> 5]);
        float p0 = (float)(int8_t)(w & 0xFF) * sc;
        float p1 = (float)(int8_t)((w >> 8) & 0xFF) * sc;
        float p2 = (float)(int8_t)((w >> 16) & 0xFF) * sc;
        float p3 = (float)(int8_t)((w >> 24) & 0xFF) * sc;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 qv = *reinterpret_cast<const float4*>(iq_out + h * 128 + d);
            dots[h] = fmaf(qv.x, p0, fmaf(qv.y, p1, fmaf(qv.z, p2, fmaf(qv.w, p3, dots[h]))));
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) if (dots[h] > 0.f) s += dots[h];
    scores[g] = s * rsqrtf(128.0f);
}
__global__ void k_q4_b_idx_select_radix(const float* __restrict__ scores, int top_k_groups,
    int* __restrict__ sel_out, int* __restrict__ n_sel_out, const int* __restrict__ d_pos) {
    __shared__ float ssc[512];
    __shared__ int sid[512];
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_cnt;
    int tid = threadIdx.x, nthreads = blockDim.x;
    int pos = *d_pos;
    int n_completed = (pos + 1) >> 2;
    int tail_start = n_completed << 2;
    int tail_end = pos + 1;
    int kk = n_completed < top_k_groups ? n_completed : top_k_groups;
    if (n_completed <= 0) {
        int tl2 = tail_end - tail_start;
        for (int i = tid; i < tl2; i += nthreads) sel_out[i] = tail_start + i;
        if (tid == 0) *n_sel_out = tl2;
        return;
    }
    if (tid == 0) { s_prefix = 0u; s_rem = kk; }
    __syncthreads();
    uint32_t prefix = 0u; int rem = kk;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += nthreads) sh_hist[i] = 0;
        __syncthreads();
        uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
        for (int g = tid; g < n_completed; g += nthreads) {
            uint32_t k = b_q4_idx_key(scores[g]);
            if ((k & mask) == prefix) atomicAdd(&sh_hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int b = 255; int cum = 0;
            for (; b >= 0; --b) { int cnt = (int)sh_hist[b]; if (cum + cnt >= rem) break; cum += cnt; }
            if (b < 0) b = 0;
            prefix |= ((uint32_t)b) << shift;
            rem -= cum;
            if (rem < 1) rem = 1;
            s_prefix = prefix; s_rem = rem;
        }
        __syncthreads();
        prefix = s_prefix; rem = s_rem;
    }
    uint32_t thr = prefix;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int g = tid; g < n_completed; g += nthreads) {
        uint32_t k = b_q4_idx_key(scores[g]);
        if (k > thr) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < 512) { ssc[idx] = scores[g]; sid[idx] = g; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cnt = s_cnt;
        int need = rem;
        for (int g = 0; g < n_completed && need > 0; ++g) {
            if (b_q4_idx_key(scores[g]) == thr) {
                if (cnt < 512) { ssc[cnt] = scores[g]; sid[cnt] = g; }
                ++cnt; --need;
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    int cntv = s_cnt;
    int P = 1; while (P < cntv) P <<= 1;
    for (int i = cntv + tid; i < P; i += nthreads) { ssc[i] = -1e30f; sid[i] = 0x7fffffff; }
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P; i += nthreads) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool bi = b_q4_idx_better(ssc[i], sid[i], ssc[ixj], sid[ixj]);
                    bool swap = ((i & k) == 0) ? !bi : bi;
                    if (swap) {
                        float ts = ssc[i]; ssc[i] = ssc[ixj]; ssc[ixj] = ts;
                        int ti = sid[i]; sid[i] = sid[ixj]; sid[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < kk; i += nthreads) {
        int g = sid[i]; int base = i * 4;
        sel_out[base + 0] = g * 4; sel_out[base + 1] = g * 4 + 1;
        sel_out[base + 2] = g * 4 + 2; sel_out[base + 3] = g * 4 + 3;
    }
    int tl = tail_end - tail_start;
    for (int i = tid; i < tl; i += nthreads) sel_out[kk * 4 + i] = tail_start + i;
    if (tid == 0) *n_sel_out = kk * 4 + tl;
}

__global__ void k_q4_b_attn_qsa_batched(const float* __restrict__ q_out, const float* __restrict__ qgate,
    const int* __restrict__ sel_idx, const int* __restrict__ n_sel_arr,
    const __half* __restrict__ kc, const __half* __restrict__ vc, int stride_ctx, int T, float* __restrict__ out) {
    __shared__ float qs[256];
    __shared__ float scores[2060];
    __shared__ float red[8];
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (t >= T) return;
    int n_sel = n_sel_arr[t];
    const int* sel = sel_idx + (size_t)t * 2064;
    const float* qo = q_out + (size_t)t * 4096;
    const float* qg = qgate + (size_t)t * 8192;
    float* out_t = out + (size_t)t * 4096;
    if (n_sel <= 0) { out_t[h * 256 + tid] = 0.f; return; }
    qs[tid] = qo[h * 256 + tid];
    __syncthreads();
    int kvh = h >> 3;
    const __half* kbase = kc + (size_t)kvh * stride_ctx * 256;
    const __half* vbase = vc + (size_t)kvh * stride_ctx * 256;
    for (int p = wid; p < n_sel; p += 8) {
        int pos = sel[p];
        const __half* krow = kbase + (size_t)pos * 256;
        int d0 = lane * 8;
        uint4 raw = *reinterpret_cast<const uint4*>(krow + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&raw);
        float dot = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { float2 f = __half22float2(hh[k]); dot = fmaf(qs[d0 + 2 * k], f.x, dot); dot = fmaf(qs[d0 + 2 * k + 1], f.y, dot); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) scores[p] = dot * 0.0625f;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int p = tid; p < n_sel; p += 256) mx = fmaxf(mx, scores[p]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    float gmax = red[0]; for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, red[i]);
    float sum = 0.f;
    for (int p = tid; p < n_sel; p += 256) { float e = __expf(scores[p] - gmax); scores[p] = e; sum += e; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    float gsum = 0.f; for (int i = 0; i < 8; ++i) gsum += red[i];
    float inv = 1.f / gsum;
    for (int p = tid; p < n_sel; p += 256) scores[p] *= inv;
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < n_sel; ++p) acc = fmaf(scores[p], __half2float(vbase[(size_t)sel[p] * 256 + tid]), acc);
    float gate = 1.f / (1.f + __expf(-qg[h * 512 + 256 + tid]));
    out_t[h * 256 + tid] = acc * gate;
}

// 4 query heads sharing one KV head: K/V loaded once per 4 heads, scores kept in shared FP16.
__global__ void k_q4_b_attn_qsa_batched_h4(const float* __restrict__ q_out, const float* __restrict__ qgate,
    const int* __restrict__ sel_idx, const int* __restrict__ n_sel_arr,
    const int8_t* __restrict__ kc, const int8_t* __restrict__ vc, const __half* __restrict__ ks, const __half* __restrict__ vs,
    int stride_ctx, int T, float* __restrict__ out) {
    __shared__ __align__(8) __half sc[2060][4];
    __shared__ float reds[4][8];
    __shared__ __align__(16) int8_t q8[4][256];
    __shared__ float qsc[4][8];
    int g = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (t >= T) return;
    int kvh = g >> 1;
    int h0 = ((g & 1) << 2) + ((g >> 1) << 3);
    int n_sel = n_sel_arr[t];
    const int* sel = sel_idx + (size_t)t * 2064;
    float* out_t = out + (size_t)t * 4096;
    if (n_sel <= 0) {
        for (int i = 0; i < 4; ++i) out_t[(h0 + i) * 256 + tid] = 0.f;
        return;
    }
    const float* qo = q_out + (size_t)t * 4096;
    const float* qg = qgate + (size_t)t * 8192;
    const size_t kv_off = (size_t)kvh * stride_ctx;
    // Quantize the 4 query heads to int8 per 32-dim warp group (same grouping as K/V scales).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = qo[(h0 + i) * 256 + tid];
        float qamax = fabsf(qv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, off));
        float qscale = qamax / 127.0f;
        float qinv = (qscale > 0.f) ? (1.0f / qscale) : 0.f;
        int qi = __float2int_rn(qv * qinv);
        qi = max(-127, min(127, qi));
        q8[i][tid] = (int8_t)qi;
        if (lane == 0) qsc[i][wid] = qscale;
    }
    __syncthreads();
    int d0 = lane * 8;
    int glane = lane >> 2;
    float qsl[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qsl[i] = qsc[i][glane];
    for (int p = wid; p < n_sel; p += 8) {
        int pos = sel[p];
        size_t row = kv_off + pos;
        const int8_t* krow = kc + row * 256;
        uint2 kraw = *reinterpret_cast<const uint2*>(krow + d0);
        int k0 = (int)kraw.x, k1 = (int)kraw.y;
        float ksc = __half2float(ks[row * 8 + glane]);
        float dot[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint2 qraw = *reinterpret_cast<const uint2*>(&q8[i][d0]);
            int di = __dp4a(k0, (int)qraw.x, 0) + __dp4a(k1, (int)qraw.y, 0);
            dot[i] = (float)di * (ksc * qsl[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot[i] += __shfl_down_sync(0xffffffffu, dot[i], off);
            if (lane == 0) sc[p][i] = __float2half(dot[i] * 0.0625f);
        }
    }
    __syncthreads();
    float lmax[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i) lmax[i] = fmaxf(lmax[i], __half2float(sc[p][i]));
    float gmax[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax[i] = fmaxf(lmax[i], __shfl_down_sync(0xffffffffu, lmax[i], off));
        if (lane == 0) reds[i][wid] = lmax[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float m = reds[i][0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, reds[i][w]);
        gmax[i] = m;
    }
    float lsum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i) lsum[i] += __expf(__half2float(sc[p][i]) - gmax[i]);
    float inv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum[i] += __shfl_down_sync(0xffffffffu, lsum[i], off);
        if (lane == 0) reds[i][wid] = lsum[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ssum = 0.f;
        for (int w = 0; w < 8; ++w) ssum += reds[i][w];
        inv[i] = 1.f / ssum;
    }
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sc[p][i] = __float2half(__expf(__half2float(sc[p][i]) - gmax[i]) * inv[i]);
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int8_t* vbase_t = vc + kv_off * 256 + tid;
    const __half* vsbase_t = vs + kv_off * 8 + (tid >> 5);
    #pragma unroll 8
    for (int p = 0; p < n_sel; ++p) {
        int vpos = __ldg(&sel[p]);
        float vv = (float)__ldg(&vbase_t[(size_t)vpos * 256]) * __half2float(__ldg(&vsbase_t[(size_t)vpos * 8]));
        const __half2* ph = reinterpret_cast<const __half2*>(&sc[p][0]);
        float2 f01 = __half22float2(ph[0]);
        float2 f23 = __half22float2(ph[1]);
        acc[0] = fmaf(f01.x, vv, acc[0]);
        acc[1] = fmaf(f01.y, vv, acc[1]);
        acc[2] = fmaf(f23.x, vv, acc[2]);
        acc[3] = fmaf(f23.y, vv, acc[3]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gate = 1.f / (1.f + __expf(-qg[(h0 + i) * 512 + 256 + tid]));
        out_t[(h0 + i) * 256 + tid] = acc[i] * gate;
    }
}

// ---- Batched indexer prep/pool/select for prefill chunks whose completed-group count fits shared scores[4096] ----
__global__ void k_q4_b_idx_prep_batch(const float* __restrict__ iq_in, const float* __restrict__ ik_in, int T,
    const float* __restrict__ iqnorm, const float* __restrict__ inv_freq, int pos0,
    float* __restrict__ iq_out_batch, float* __restrict__ raw_out, float eps) {
    __shared__ float buf[128];
    __shared__ float red[4];
    int b = blockIdx.x, t = blockIdx.y;
    if (t >= T || b >= 4) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (b == 0) raw_out[(size_t)t * 128 + tid] = ik_in[(size_t)t * 128 + tid];
    const float* src = iq_in + (size_t)t * 512 + b * 128;
    float xv = src[tid];
    float ss = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    buf[tid] = xv * inv * iqnorm[tid];
    __syncthreads();
    if (tid < 32) {
        float x0 = buf[tid], x1 = buf[tid + 32];
        float ang = (float)(pos0 + t) * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        buf[tid] = x0 * c - x1 * s; buf[tid + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    iq_out_batch[(size_t)(t * 4 + b) * 128 + tid] = buf[tid];
}
__global__ void k_q4_b_idx_pool_batch(const float* __restrict__ raw_out, const float* __restrict__ prev_ring,
    int T, int pos0, const float* __restrict__ iknorm, const float* __restrict__ inv_freq,
    int8_t* __restrict__ pooled, __half* __restrict__ psc, float eps) {
    __shared__ float buf[128];
    __shared__ float red[4];
    int t = blockIdx.x;
    if (t >= T) return;
    int pos = pos0 + t;
    if ((pos & 3) != 3) return;
    int pos_start = pos - 3;
    int group = pos >> 2;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* r0 = (pos_start + 0 >= pos0) ? raw_out + (size_t)(pos_start + 0 - pos0) * 128 : prev_ring + (size_t)((pos_start + 0) & 3) * 128;
    const float* r1 = (pos_start + 1 >= pos0) ? raw_out + (size_t)(pos_start + 1 - pos0) * 128 : prev_ring + (size_t)((pos_start + 1) & 3) * 128;
    const float* r2 = (pos_start + 2 >= pos0) ? raw_out + (size_t)(pos_start + 2 - pos0) * 128 : prev_ring + (size_t)((pos_start + 2) & 3) * 128;
    const float* r3 = raw_out + (size_t)(t) * 128;
    float m = 0.25f * (r0[tid] + r1[tid] + r2[tid] + r3[tid]);
    float ss = m * m;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    buf[tid] = m * inv * iknorm[tid];
    __syncthreads();
    if (tid < 32) {
        float x0 = buf[tid], x1 = buf[tid + 32];
        float ang = (float)pos_start * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        buf[tid] = x0 * c - x1 * s; buf[tid + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    float qa = fabsf(buf[tid]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qa = fmaxf(qa, __shfl_xor_sync(0xffffffffu, qa, off));
    float qs = qa / 127.0f;
    float qinv = (qs > 0.f) ? (1.0f / qs) : 0.f;
    int qi = __float2int_rn(buf[tid] * qinv);
    qi = max(-127, min(127, qi));
    pooled[(size_t)group * 128 + tid] = (int8_t)qi;
    if (lane == 0) psc[(size_t)group * 4 + wid] = __float2half(qs);
}
__global__ void k_q4_b_idx_ring_update(const float* __restrict__ raw_out, float* __restrict__ ring, int T, int pos0) {
    int tid = threadIdx.x;
    int start = (T > 4) ? (T - 4) : 0;
    for (int t = start; t < T; ++t) {
        int pos = pos0 + t;
        ring[(size_t)(pos & 3) * 128 + tid] = raw_out[(size_t)t * 128 + tid];
    }
}
__global__ void k_q4_b_idx_small_batch(const float* __restrict__ iq_out_batch, const int8_t* __restrict__ pooled,
    const __half* __restrict__ psc, int top_k_groups,
    int* __restrict__ sel_out, int* __restrict__ n_sel_out, int pos0, int T) {
    __shared__ float sc[4096];
    __shared__ float ssc[512];
    __shared__ int sid[512];
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_cnt;
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x, nthreads = blockDim.x;
    int pos = pos0 + t;
    int n_completed = (pos + 1) >> 2;
    int tail_start = n_completed << 2;
    int tail_end = pos + 1;
    int* sel = sel_out + (size_t)t * 2064;
    const float* qb = iq_out_batch + (size_t)t * 512;
    for (int g = tid; g < n_completed; g += nthreads) {
        const int8_t* pg = pooled + (size_t)g * 128;
        const __half* sg = psc + (size_t)g * 4;
        float dots[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int d = 0; d < 128; d += 4) {
            uint32_t w = *reinterpret_cast<const uint32_t*>(pg + d);
            float pscv = __half2float(sg[d >> 5]);
            float p0 = (float)(int8_t)(w & 0xFF) * pscv;
            float p1 = (float)(int8_t)((w >> 8) & 0xFF) * pscv;
            float p2 = (float)(int8_t)((w >> 16) & 0xFF) * pscv;
            float p3 = (float)(int8_t)((w >> 24) & 0xFF) * pscv;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float4 qv = *reinterpret_cast<const float4*>(qb + h * 128 + d);
                dots[h] = fmaf(qv.x, p0, fmaf(qv.y, p1, fmaf(qv.z, p2, fmaf(qv.w, p3, dots[h]))));
            }
        }
        float s = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) if (dots[h] > 0.f) s += dots[h];
        sc[g] = s * rsqrtf(128.f);
    }
    __syncthreads();
    int kk = n_completed < top_k_groups ? n_completed : top_k_groups;
    if (n_completed <= 0) {
        int tl2 = tail_end - tail_start;
        for (int i = tid; i < tl2; i += nthreads) sel[i] = tail_start + i;
        if (tid == 0) n_sel_out[t] = tl2;
        return;
    }
    if (tid == 0) { s_prefix = 0u; s_rem = kk; }
    __syncthreads();
    uint32_t prefix = 0u; int rem = kk;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += nthreads) sh_hist[i] = 0;
        __syncthreads();
        uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
        for (int g = tid; g < n_completed; g += nthreads) {
            uint32_t k = b_q4_idx_key(sc[g]);
            if ((k & mask) == prefix) atomicAdd(&sh_hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int b = 255; int cum = 0;
            for (; b >= 0; --b) { int cnt = (int)sh_hist[b]; if (cum + cnt >= rem) break; cum += cnt; }
            if (b < 0) b = 0;
            prefix |= ((uint32_t)b) << shift;
            rem -= cum;
            if (rem < 1) rem = 1;
            s_prefix = prefix; s_rem = rem;
        }
        __syncthreads();
        prefix = s_prefix; rem = s_rem;
    }
    uint32_t thr = prefix;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int g = tid; g < n_completed; g += nthreads) {
        uint32_t k = b_q4_idx_key(sc[g]);
        if (k > thr) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < 512) { ssc[idx] = sc[g]; sid[idx] = g; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cnt = s_cnt;
        int need = rem;
        for (int g = 0; g < n_completed && need > 0; ++g) {
            if (b_q4_idx_key(sc[g]) == thr) {
                if (cnt < 512) { ssc[cnt] = sc[g]; sid[cnt] = g; }
                ++cnt; --need;
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    int cntv = s_cnt;
    int P = 1; while (P < cntv) P <<= 1;
    for (int i = cntv + tid; i < P; i += nthreads) { ssc[i] = -1e30f; sid[i] = 0x7fffffff; }
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P; i += nthreads) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool bi = b_q4_idx_better(ssc[i], sid[i], ssc[ixj], sid[ixj]);
                    bool swap = ((i & k) == 0) ? !bi : bi;
                    if (swap) {
                        float ts = ssc[i]; ssc[i] = ssc[ixj]; ssc[ixj] = ts;
                        int ti = sid[i]; sid[i] = sid[ixj]; sid[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < kk; i += nthreads) {
        int g = sid[i]; int base = i * 4;
        sel[base + 0] = g * 4; sel[base + 1] = g * 4 + 1;
        sel[base + 2] = g * 4 + 2; sel[base + 3] = g * 4 + 3;
    }
    int tl = tail_end - tail_start;
    for (int i = tid; i < tl; i += nthreads) sel[kk * 4 + i] = tail_start + i;
    if (tid == 0) n_sel_out[t] = kk * 4 + tl;
}
// ---------------- Fast int8 dp4a dense GEMM for batched prefill ----------------
__global__ void k_q8_quant_act(const float* __restrict__ X, uint8_t* __restrict__ Q, int T, int nblk) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int b = blockIdx.x * 8 + warp, t = blockIdx.y;
    if (b >= nblk || t >= T) return;
    const float* xb = X + (size_t)t * (nblk * 32) + b * 32;
    float v = xb[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int q = __float2int_rn(v * id); q = max(-127, min(127, q));
    uint8_t* dst = Q + ((size_t)t * nblk + b) * 36;
    if (lane == 0) *reinterpret_cast<float*>(dst) = d;
    reinterpret_cast<int8_t*>(dst + 4)[lane] = (int8_t)q;
}
// Y[T,N] = X[T,K] * W[N,K]^T for Q8_0 weights (32-elem blocks, 36B) and Q8_0-quantized X.
// Tile: 64 rows x 64 tokens, 256 threads; 4 rows x 4 tokens per thread with dp4a.
template<int TI>
__global__ void k_b_gemm_q8a_t(const uint8_t* __restrict__ W, const uint8_t* __restrict__ XQ,
                               float* __restrict__ Y, int T, int N, int K) {
    constexpr int BM = 64, TN = 16 * TI, SW = 40;
    __shared__ uint8_t sW[BM][SW];
    __shared__ uint8_t sX[TN][SW];
    __shared__ float sWd[BM];
    __shared__ float sXd[TN];
    int nblk = K >> 5;
    int tid = threadIdx.x;
    int row0 = blockIdx.x * BM;
    int t0 = blockIdx.y * TN;
    int ty = tid >> 4, tx = tid & 15;
    float acc[4][TI];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < TI; ++j) acc[i][j] = 0.f;
    int lr = tid >> 2, seg = tid & 3;
    int grow = row0 + lr;
    for (int b = 0; b < nblk; ++b) {
        if (grow < N) {
            const uint8_t* blk = W + ((size_t)grow * nblk + b) * 36;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(blk + 4 + seg * 8);
            uint32_t a = src[0], c = src[1];
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sW[lr][seg * 8]);
            dst[0] = a; dst[1] = c;
            if (seg == 0) sWd[lr] = *reinterpret_cast<const float*>(blk);
        } else {
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sW[lr][seg * 8]);
            dst[0] = 0; dst[1] = 0;
            if (seg == 0) sWd[lr] = 0.f;
        }
        for (int idx = tid; idx < TN * 4; idx += 256) {
            int lt = idx >> 2, sg = idx & 3;
            int gt = t0 + lt;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sX[lt][sg * 8]);
            if (gt < T) {
                const uint8_t* blk = XQ + ((size_t)gt * nblk + b) * 36;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(blk + 4 + sg * 8);
                dst[0] = src[0]; dst[1] = src[1];
                if (sg == 0) sXd[lt] = *reinterpret_cast<const float*>(blk);
            } else {
                dst[0] = 0; dst[1] = 0;
                if (sg == 0) sXd[lt] = 0.f;
            }
        }
        __syncthreads();
        int dot[4][TI];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < TI; ++j) dot[i][j] = 0;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int ko = kk * 4;
            uint32_t wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] = *reinterpret_cast<const uint32_t*>(&sW[ty + 16 * i][ko]);
            uint32_t xv[TI];
            #pragma unroll
            for (int j = 0; j < TI; ++j) xv[j] = *reinterpret_cast<const uint32_t*>(&sX[tx + 16 * j][ko]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < TI; ++j) dot[i][j] = __dp4a((int)wv[i], (int)xv[j], dot[i][j]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float dw = sWd[ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < TI; ++j) acc[i][j] = fmaf(dw * sXd[tx + 16 * j], (float)dot[i][j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = row0 + ty + 16 * i;
        if (row < N) {
            #pragma unroll
            for (int j = 0; j < TI; ++j) {
                int t = t0 + tx + 16 * j;
                if (t < T) Y[(size_t)t * N + row] = acc[i][j];
            }
        }
    }
}
static uint8_t* g_q8a_ws = nullptr;
static size_t g_q8a_ws_cap = 0;
__global__ void k_b_gemm_wmma(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                             int T, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 32, SW = 40;
    __shared__ __half sX[BM][SW];
    __shared__ __half sW[BN][SW];
    __shared__ float sout[8][16][20];
    int nblk = K >> 5;
    int tid = threadIdx.x;
    int row0 = blockIdx.y * BN;
    int t0 = blockIdx.x * BM;
    int lane = tid & 31, warp = tid >> 5;
    int wm = warp >> 2, wn = warp & 3;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);
    int qseg = tid & 7;
    int row_base = tid >> 3;
    for (int b = 0; b < nblk; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int rl = row_base + pass * 32;
            int grow = row0 + rl;
            __half* dst = &sW[rl][qseg * 4];
            if (grow < N) {
                const uint8_t* blk = W + ((size_t)grow * nblk + b) * 36;
                float d = *reinterpret_cast<const float*>(blk);
                uint32_t w = *reinterpret_cast<const uint32_t*>(blk + 4 + qseg * 4);
                dst[0] = __float2half(d * (float)(int8_t)(w & 0xFF));
                dst[1] = __float2half(d * (float)(int8_t)((w >> 8) & 0xFF));
                dst[2] = __float2half(d * (float)(int8_t)((w >> 16) & 0xFF));
                dst[3] = __float2half(d * (float)(int8_t)((w >> 24) & 0xFF));
            } else {
                dst[0] = __float2half(0.f); dst[1] = __float2half(0.f);
                dst[2] = __float2half(0.f); dst[3] = __float2half(0.f);
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int nl = row_base + pass * 32;
            int gt = t0 + nl;
            __half* dx = &sX[nl][qseg * 4];
            if (gt < T) {
                float4 v = *reinterpret_cast<const float4*>(X + (size_t)gt * K + (b << 5) + qseg * 4);
                dx[0] = __float2half(v.x); dx[1] = __float2half(v.y);
                dx[2] = __float2half(v.z); dx[3] = __float2half(v.w);
            } else {
                dx[0] = __float2half(0.f); dx[1] = __float2half(0.f);
                dx[2] = __float2half(0.f); dx[3] = __float2half(0.f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < 32; k16 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af[2];
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf[2];
            nvcuda::wmma::load_matrix_sync(af[0], &sX[wm * 32][k16], SW);
            nvcuda::wmma::load_matrix_sync(af[1], &sX[wm * 32 + 16][k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[0], &sW[wn * 32][k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[1], &sW[wn * 32 + 16][k16], SW);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    nvcuda::wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int tbase = t0 + wm * 32 + i * 16;
            int rbase = row0 + wn * 32 + j * 16;
            if (tbase + 16 <= T && rbase + 16 <= N) {
                nvcuda::wmma::store_matrix_sync(Y + (size_t)tbase * N + rbase, acc[i][j], N, nvcuda::wmma::mem_row_major);
            } else {
                nvcuda::wmma::store_matrix_sync(&sout[warp][0][0], acc[i][j], 20, nvcuda::wmma::mem_row_major);
                __syncwarp();
                int col = lane & 15, rgrp = lane >> 4;
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int rl = rgrp + 2 * kk;
                    int tok = tbase + rl, ex = rbase + col;
                    if (tok < T && ex < N) Y[(size_t)tok * N + ex] = sout[warp][rl][col];
                }
                __syncwarp();
            }
        }
    }
}
__global__ void k_q8_to_half(const uint8_t* __restrict__ W, __half* __restrict__ H, long long nblocks) {
    int tid = threadIdx.x;
    int seg = tid & 7;
    long long blk_i = (long long)blockIdx.x * 32 + (tid >> 3);
    if (blk_i >= nblocks) return;
    const uint8_t* blk = W + blk_i * 36;
    float d = *reinterpret_cast<const float*>(blk);
    uint32_t w = *reinterpret_cast<const uint32_t*>(blk + 4 + seg * 4);
    __half2 h01 = __floats2half2_rn(d * (float)(int8_t)(w & 0xFF), d * (float)(int8_t)((w >> 8) & 0xFF));
    __half2 h23 = __floats2half2_rn(d * (float)(int8_t)((w >> 16) & 0xFF), d * (float)(int8_t)((w >> 24) & 0xFF));
    __half2* dst = reinterpret_cast<__half2*>(H + blk_i * 32 + seg * 4);
    dst[0] = h01; dst[1] = h23;
}
__global__ void k_f32_to_half(const float* __restrict__ X, __half* __restrict__ H, long long n4) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(X)[i];
    __half2 a = __floats2half2_rn(v.x, v.y), c = __floats2half2_rn(v.z, v.w);
    __half2* dst = reinterpret_cast<__half2*>(H) + i * 2;
    dst[0] = a; dst[1] = c;
}
__global__ void __launch_bounds__(512, 2) k_b_gemm_wmma_f16(const __half* __restrict__ Wh, const __half* __restrict__ Xh, float* __restrict__ Y,
                                  int T, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32, SW = 40;
    __shared__ __align__(16) __half smem[BM * SW + BN * SW];
    __half* sX = smem;
    __half* sW = smem + BM * SW;
    int nblk = K >> 5;
    int tid = threadIdx.x;
    int row0 = blockIdx.y * BN;
    int t0 = blockIdx.x * BM;
    int lane = tid & 31, warp = tid >> 5;
    int wm = warp >> 2, wn = warp & 3;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);
    int qseg = tid & 7, row_base = tid >> 3;
    for (int b = 0; b < nblk; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int rl = row_base + pass * 64;
            int grow = row0 + rl;
            uint2* dst = reinterpret_cast<uint2*>(&sW[rl * SW + qseg * 4]);
            if (grow < N) *dst = *reinterpret_cast<const uint2*>(Wh + (size_t)grow * K + (b << 5) + qseg * 4);
            else { dst->x = 0; dst->y = 0; }
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int nl = row_base + pass * 64;
            int gt = t0 + nl;
            uint2* dx = reinterpret_cast<uint2*>(&sX[nl * SW + qseg * 4]);
            if (gt < T) *dx = *reinterpret_cast<const uint2*>(Xh + (size_t)gt * K + (b << 5) + qseg * 4);
            else { dx->x = 0; dx->y = 0; }
        }
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < 32; k16 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af[2];
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf[2];
            nvcuda::wmma::load_matrix_sync(af[0], &sX[(wm * 32) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(af[1], &sX[(wm * 32 + 16) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[0], &sW[(wn * 32) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[1], &sW[(wn * 32 + 16) * SW + k16], SW);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    nvcuda::wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int tbase = t0 + wm * 32 + i * 16;
            int rbase = row0 + wn * 32 + j * 16;
            if (tbase + 16 <= T && rbase + 16 <= N) {
                nvcuda::wmma::store_matrix_sync(Y + (size_t)tbase * N + rbase, acc[i][j], N, nvcuda::wmma::mem_row_major);
            } else {
                float* so = reinterpret_cast<float*>(smem) + warp * 256;
                nvcuda::wmma::store_matrix_sync(so, acc[i][j], 16, nvcuda::wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int idx = lane + 32 * kk;
                    int rl = idx >> 4, col = idx & 15;
                    int tok = tbase + rl, ex = rbase + col;
                    if (tok < T && ex < N) Y[(size_t)tok * N + ex] = so[rl * 16 + col];
                }
                __syncwarp();
            }
        }
    }
}
__global__ void __launch_bounds__(256, 4) k_b_gemm_wmma_f16_small(const __half* __restrict__ Wh, const __half* __restrict__ Xh, float* __restrict__ Y,
                                  int T, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 32, SW = 40;
    __shared__ __align__(16) __half smem[BM * SW + BN * SW];
    __half* sX = smem;
    __half* sW = smem + BM * SW;
    int nblk = K >> 5;
    int tid = threadIdx.x;
    int row0 = blockIdx.y * BN;
    int t0 = blockIdx.x * BM;
    int lane = tid & 31, warp = tid >> 5;
    int wm = warp >> 2, wn = warp & 3;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);
    int qseg = tid & 7, row_base = tid >> 3;
    for (int b = 0; b < nblk; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int rl = row_base + pass * 32;
            int grow = row0 + rl;
            uint2* dst = reinterpret_cast<uint2*>(&sW[rl * SW + qseg * 4]);
            if (grow < N) *dst = *reinterpret_cast<const uint2*>(Wh + (size_t)grow * K + (b << 5) + qseg * 4);
            else { dst->x = 0; dst->y = 0; }
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int nl = row_base + pass * 32;
            int gt = t0 + nl;
            uint2* dx = reinterpret_cast<uint2*>(&sX[nl * SW + qseg * 4]);
            if (gt < T) *dx = *reinterpret_cast<const uint2*>(Xh + (size_t)gt * K + (b << 5) + qseg * 4);
            else { dx->x = 0; dx->y = 0; }
        }
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < 32; k16 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af[2];
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf[2];
            nvcuda::wmma::load_matrix_sync(af[0], &sX[(wm * 32) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(af[1], &sX[(wm * 32 + 16) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[0], &sW[(wn * 32) * SW + k16], SW);
            nvcuda::wmma::load_matrix_sync(bf[1], &sW[(wn * 32 + 16) * SW + k16], SW);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    nvcuda::wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int tbase = t0 + wm * 32 + i * 16;
            int rbase = row0 + wn * 32 + j * 16;
            if (tbase + 16 <= T && rbase + 16 <= N) {
                nvcuda::wmma::store_matrix_sync(Y + (size_t)tbase * N + rbase, acc[i][j], N, nvcuda::wmma::mem_row_major);
            } else {
                float* so = reinterpret_cast<float*>(smem) + warp * 256;
                nvcuda::wmma::store_matrix_sync(so, acc[i][j], 16, nvcuda::wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int idx = lane + 32 * kk;
                    int rl = idx >> 4, col = idx & 15;
                    int tok = tbase + rl, ex = rbase + col;
                    if (tok < T && ex < N) Y[(size_t)tok * N + ex] = so[rl * 16 + col];
                }
                __syncwarp();
            }
        }
    }
}
static __half* g_wh = nullptr;
static __half* g_xh = nullptr;
static size_t g_wh_cap = 0, g_xh_cap = 0;
static bool ensure_half_ws(size_t wh_n, size_t xh_n) {
    if (wh_n > g_wh_cap) {
        if (g_wh) { cudaFree(g_wh); g_wh = nullptr; g_wh_cap = 0; }
        if (cudaMalloc(&g_wh, wh_n * 2) != cudaSuccess) { cudaGetLastError(); g_wh = nullptr; return false; }
        g_wh_cap = wh_n;
    }
    if (xh_n > g_xh_cap) {
        if (g_xh) { cudaFree(g_xh); g_xh = nullptr; g_xh_cap = 0; }
        if (cudaMalloc(&g_xh, xh_n * 2) != cudaSuccess) { cudaGetLastError(); g_xh = nullptr; return false; }
        g_xh_cap = xh_n;
    }
    return true;
}
extern "C" void q4_b_gemm_q8i(const void* W, const float* X, float* Y, int T, int N, int K, cudaStream_t s) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    static const bool old_gemm = (getenv("MOE_OLD_GEMM") != nullptr);
    if (old_gemm) {
        int nblk = K >> 5;
        size_t need = (size_t)T * nblk * 36;
        if (need > g_q8a_ws_cap) {
            if (g_q8a_ws) cudaFree(g_q8a_ws);
            cudaMalloc(&g_q8a_ws, need);
            g_q8a_ws_cap = need;
        }
        k_q8_quant_act<<<dim3((nblk + 7) / 8, T), 256, 0, s>>>(X, g_q8a_ws, T, nblk);
        k_b_gemm_q8a_t<4><<<dim3((N + 63) / 64, (T + 63) / 64), 256, 0, s>>>((const uint8_t*)W, g_q8a_ws, Y, T, N, K);
        return;
    }
    size_t wh_n = (size_t)N * K, xh_n = (size_t)T * K;
    if (!ensure_half_ws(wh_n, xh_n)) {
        k_b_gemm_wmma<<<dim3((T + 63) / 64, (N + 127) / 128), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
        return;
    }
    long long nblocks = (long long)N * (K >> 5);
    k_q8_to_half<<<dim3((unsigned)((nblocks + 31) / 32), 1), 256, 0, s>>>((const uint8_t*)W, g_wh, nblocks);
    long long n4 = (long long)T * K / 4;
    k_f32_to_half<<<dim3((unsigned)((n4 + 255) / 256), 1), 256, 0, s>>>(X, g_xh, n4);
    if (T <= 128 || N <= 4096)
        k_b_gemm_wmma_f16_small<<<dim3((T + 63) / 64, (N + 127) / 128), 256, 0, s>>>(g_wh, g_xh, Y, T, N, K);
    else
        k_b_gemm_wmma_f16<<<dim3((T + 127) / 128, (N + 127) / 128), 512, 0, s>>>(g_wh, g_xh, Y, T, N, K);
}
extern "C" void* q4_b_prepare_stream_ws(size_t min_bytes) {
    size_t halfs = (min_bytes + 1) / 2;
    if (!ensure_half_ws(halfs, 0)) return nullptr;
    return g_wh;
}

__global__ void k_q4_b_attn_qsa_batched_h4_f16(const float* __restrict__ q_out, const float* __restrict__ qgate,
    const int* __restrict__ sel_idx, const int* __restrict__ n_sel_arr,
    const __half* __restrict__ kc, const __half* __restrict__ vc, int stride_ctx, int T, float* __restrict__ out) {
    __shared__ __half sc[4][2060];
    __shared__ float reds[4][8];
    int g = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (t >= T) return;
    int kvh = g >> 1;
    int h0 = ((g & 1) << 2) + ((g >> 1) << 3);
    int n_sel = n_sel_arr[t];
    const int* sel = sel_idx + (size_t)t * 2064;
    float* out_t = out + (size_t)t * 4096;
    if (n_sel <= 0) {
        for (int i = 0; i < 4; ++i) out_t[(h0 + i) * 256 + tid] = 0.f;
        return;
    }
    const float* qo = q_out + (size_t)t * 4096;
    const float* qg = qgate + (size_t)t * 8192;
    const __half* kbase = kc + (size_t)kvh * stride_ctx * 256;
    const __half* vbase = vc + (size_t)kvh * stride_ctx * 256;
    int d0 = lane * 8;
    float qr[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int k = 0; k < 8; ++k) qr[i][k] = qo[(h0 + i) * 256 + d0 + k];
    for (int p = wid; p < n_sel; p += 8) {
        int pos = sel[p];
        const __half* krow = kbase + (size_t)pos * 256;
        uint4 raw = *reinterpret_cast<const uint4*>(krow + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&raw);
        float kf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { float2 f = __half22float2(hh[k]); kf[2 * k] = f.x; kf[2 * k + 1] = f.y; }
        float dot[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) a = fmaf(qr[i][k], kf[k], a);
            dot[i] = a;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot[i] += __shfl_down_sync(0xffffffffu, dot[i], off);
            if (lane == 0) sc[i][p] = __float2half(dot[i] * 0.0625f);
        }
    }
    __syncthreads();
    float lmax[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i) lmax[i] = fmaxf(lmax[i], __half2float(sc[i][p]));
    float gmax[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax[i] = fmaxf(lmax[i], __shfl_down_sync(0xffffffffu, lmax[i], off));
        if (lane == 0) reds[i][wid] = lmax[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float m = reds[i][0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, reds[i][w]);
        gmax[i] = m;
    }
    float lsum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i) lsum[i] += __expf(__half2float(sc[i][p]) - gmax[i]);
    float inv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum[i] += __shfl_down_sync(0xffffffffu, lsum[i], off);
        if (lane == 0) reds[i][wid] = lsum[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ssum = 0.f;
        for (int w = 0; w < 8; ++w) ssum += reds[i][w];
        inv[i] = 1.f / ssum;
    }
    for (int p = tid; p < n_sel; p += 256)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sc[i][p] = __float2half(__expf(__half2float(sc[i][p]) - gmax[i]) * inv[i]);
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = 0; p < n_sel; ++p) {
        float vv = __half2float(vbase[(size_t)sel[p] * 256 + tid]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(__half2float(sc[i][p]), vv, acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gate = 1.f / (1.f + __expf(-qg[(h0 + i) * 512 + 256 + tid]));
        out_t[(h0 + i) * 256 + tid] = acc[i] * gate;
    }
}

// ---- Batched indexer prep/pool/select for prefill chunks whose completed-group count fits shared scores[4096] ----

extern "C" {
void q4_b_dot_sigmoid(const float* w, const float* X, float* sg, int T, int n, cudaStream_t s) {
    k_q4_b_dot_sigmoid<<<T, 256, 0, s>>>(w, X, sg, T, n);
}
void q4_b_ffn_out(const float* moe_cpu, const float* hot, const float* sh, const float* sg, float* out, int T, int n, cudaStream_t s) {
    k_q4_b_ffn_out<<<dim3(T, (n + 255) / 256), 256, 0, s>>>(moe_cpu, hot, sh, sg, out, T, n);
}
void q4_b_router(const float* W, const float* X, float* Y, int T, int K, int N, cudaStream_t s) {
    if (T >= 8) k_q4_b_router_gemm<<<dim3((N + 63) / 64, (T + 31) / 32), 256, 0, s>>>(W, X, Y, T, N, K);
    else k_q4_b_router<<<T, 256, 0, s>>>(W, X, Y, T, K, N);
}
void q4_b_router_select(const float* lg, int T, int N, int topk, int* ids, float* wts, cudaStream_t s) {
    k_q4_b_router_select<<<T, 256, 0, s>>>(lg, T, N, topk, ids, wts);
}
void q4_b_hot_quant(const float* X, void* xq, int T, cudaStream_t s) {
    k_q4_b_hot_quant<<<dim3(8, T), 32, 0, s>>>(X, (uint8_t*)xq, T);
}
void q4_b_hot_gateup(const Q4HotGateItem* items, int n_items, const void* cache, const void* cache2, const void* xq, int gate_type, int gate_bytes,
                     void* gate, void* up, cudaStream_t s) {
    if (n_items <= 0) return;
    dim3 gd((unsigned)n_items, 16);
    if (gate_type == 12) k_q4_b_hot_gateup_t<12><<<gd, 256, 0, s>>>(items, n_items, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq, gate_bytes, (__half*)gate, (__half*)up);
    else if (gate_type == 13) k_q4_b_hot_gateup_t<13><<<gd, 256, 0, s>>>(items, n_items, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq, gate_bytes, (__half*)gate, (__half*)up);
    else if (gate_type == 14) k_q4_b_hot_gateup_t<14><<<gd, 256, 0, s>>>(items, n_items, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq, gate_bytes, (__half*)gate, (__half*)up);
    else k_q4_b_hot_gateup_t<23><<<gd, 256, 0, s>>>(items, n_items, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq, gate_bytes, (__half*)gate, (__half*)up);
}
void q4_b_hot_swiglu_quant(int n_items, const void* gate, const void* up, void* xq_h, cudaStream_t s) {
    if (n_items <= 0) return;
    k_q4_b_hot_swiglu_quant<<<dim3(2, n_items), 32, 0, s>>>(n_items, (const __half*)gate, (const __half*)up, (uint8_t*)xq_h);
}
void q4_b_hot_down_fused(const Q4HotItem* items, const int* toff, int T, const void* cache, const void* cache2, const void* xq_h,
                         int gate_bytes, int down_type, float* hot_moe, cudaStream_t s) {
    dim3 gd(32, T);
    if (down_type == 14) k_q4_b_hot_down_t<14><<<gd, 256, 0, s>>>(items, toff, T, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq_h, gate_bytes, hot_moe);
    else if (down_type == 13) k_q4_b_hot_down_t<13><<<gd, 256, 0, s>>>(items, toff, T, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq_h, gate_bytes, hot_moe);
    else if (down_type == 12) k_q4_b_hot_down_t<12><<<gd, 256, 0, s>>>(items, toff, T, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq_h, gate_bytes, hot_moe);
    else k_q4_b_hot_down_t<23><<<gd, 256, 0, s>>>(items, toff, T, (const uint8_t*)cache, (const uint8_t*)cache2, (const uint8_t*)xq_h, gate_bytes, hot_moe);
}
void q4_b_hc_rmsnorm(const float* x, const float* w, float* y, int T, int streams, int n, float eps, cudaStream_t s) {
    k_q4_b_hc_rmsnorm<<<dim3(streams, T), 256, 0, s>>>(x, w, y, T, streams, n, eps);
}
void q4_b_hc_prep(const float* lo_inj, float* lo, float* inj_w, int T, int lr, int hc, float inv_hc, cudaStream_t s) {
    k_q4_b_hc_prep<<<T, 256, 0, s>>>(lo_inj, lo, inj_w, T, lr, hc, inv_hc);
}
void q4_b_hc_mix(const float* xn, const float* gate, float* mixed, int T, int streams, int n, float inv_hc, cudaStream_t s) {
    k_q4_b_hc_mix<<<dim3(T, (n + 255) / 256), 256, 0, s>>>(xn, gate, mixed, T, streams, n, inv_hc);
}
void q4_b_hc_combine_norm(float* res, const float* out, const float* iw, const float* normw, float* xn, int T, int streams, int n, float eps, cudaStream_t s) {
    k_q4_b_hc_combine_norm<<<dim3(streams, T), 256, 0, s>>>(res, out, iw, normw, xn, T, streams, n, eps);
}
void q4_b_hc_combine(float* res, const float* out, const float* iw, int T, int streams, int n, cudaStream_t s) {
    k_q4_b_hc_combine<<<dim3(streams, T), 256, 0, s>>>(res, out, iw, T, streams, n);
}
void q4_b_gdn_conv_norm(const float* xin, float* state, const float* w, float* qn, float* kn, float* vout, int T, float eps, cudaStream_t s) {
    k_q4_b_gdn_conv_norm<<<64, 128, 0, s>>>(xin, state, w, qn, kn, vout, T, eps);
}
void q4_b_gdn_step(const float* qn, const float* kn, const float* v, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out, int T, int n_kh, int n_vh, int hd, cudaStream_t s) {
    k_q4_b_gdn_step<<<n_vh * 4, 128, 0, s>>>(qn, kn, v, ba, dt_bias, ssm_a, state, out, T, n_kh, n_vh, hd);
}
void q4_b_gdn_norm_gated(const float* out_f32, const float* z, const float* nw, float* core, int T, int n_vh, int hd, float eps, cudaStream_t s) {
    k_q4_b_gdn_norm_gated<<<dim3(n_vh, T), 128, 0, s>>>(out_f32, z, nw, core, T, n_vh, hd, eps);
}

void q4_b_attn_prep_hybrid(const float* qgate, const float* kraw, const float* vraw, const float* qnorm, const float* knorm,
                           const float* inv_freq, const int* d_pos, void* kg, void* vg, void* ks, void* vs, int gcap, void* kh, void* vh,
                           int max_ctx, float* q_out, float eps, cudaStream_t s) {
    k_q4_b_attn_prep_hybrid<<<20, 256, 0, s>>>(qgate, kraw, vraw, qnorm, knorm, inv_freq, d_pos, (int8_t*)kg, (int8_t*)vg,
                                               (__half*)ks, (__half*)vs, gcap, (__half*)kh, (__half*)vh, max_ctx, q_out, eps);
}
void q4_b_attn_prep_hybrid_batched(const float* qgate, const float* kraw, const float* vraw, const float* qnorm, const float* knorm,
                                      const float* inv_freq, const int* d_pos, void* kg, void* vg, void* ks, void* vs, int gcap, void* kh, void* vh,
                                      int max_ctx, float* q_out, int T, float eps, cudaStream_t s) {
    k_q4_b_attn_prep_hybrid_batched<<<dim3(20, T), 256, 0, s>>>(qgate, kraw, vraw, qnorm, knorm, inv_freq, d_pos,
        (int8_t*)kg, (int8_t*)vg, (__half*)ks, (__half*)vs, gcap, (__half*)kh, (__half*)vh, max_ctx, q_out, T, eps);
}
void q4_b_attn_qsa_host_hybrid(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev,
                               const void* kg, const void* vg, const void* ks, const void* vs, int gcap, const void* kh, const void* vh, int max_ctx,
                               void* kbuf, void* vbuf, float* scores, float* out, cudaStream_t s) {
    k_q4_b_qsa_gather_hybrid<<<64, 256, 0, s>>>(sel_idx, n_sel_dev, (const int8_t*)kg, (const int8_t*)vg, (const __half*)ks, (const __half*)vs, gcap,
                                                 (const __half*)kh, (const __half*)vh, max_ctx, (__half*)kbuf, (__half*)vbuf);
    k_q4_b_qsa_scores<<<dim3(32, 2), 256, 0, s>>>(q_out, n_sel_dev, (const __half*)kbuf, scores);
    k_q4_b_qsa_softmax<<<16, 256, 0, s>>>(n_sel_dev, scores);
    k_q4_b_qsa_vsum<<<64, 64, 0, s>>>(qgate, scores, n_sel_dev, (const __half*)vbuf, out);
}

void q4_b_idx_select_small(const float* iq_out, const void* pooled, const void* psc, int top_k_groups, int* sel_out, int* n_sel_out,
                           const int* d_pos, int max_groups_used, cudaStream_t s) {
    static float* d_scores = nullptr;
    const int need = 131080;
    if (!d_scores) {
        if (cudaMalloc(&d_scores, (size_t)need * sizeof(float)) != cudaSuccess) { fprintf(stderr, "q4_b_idx_select_small cudaMalloc failed\n"); exit(1); }
    }
    if (max_groups_used < 1) max_groups_used = 1;
    if (max_groups_used > need - 8) max_groups_used = need - 8;
    int blocks = (max_groups_used + 255) / 256;
    if (blocks < 1) blocks = 1;
    k_q4_b_idx_score<<<blocks, 256, 0, s>>>(iq_out, (const int8_t*)pooled, (const __half*)psc, d_pos, d_scores);
    k_q4_b_idx_select_radix<<<1, 256, 0, s>>>(d_scores, top_k_groups, sel_out, n_sel_out, d_pos);
}

void q4_b_attn_qsa_batched(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_arr,
                           const void* kc, const void* vc, const void* ks, const void* vs, int stride_ctx, int T, float* out, cudaStream_t s) {
    k_q4_b_attn_qsa_batched_h4<<<dim3(4, T), 256, 0, s>>>(q_out, qgate, sel_idx, n_sel_arr, (const int8_t*)kc, (const int8_t*)vc,
                                                          (const __half*)ks, (const __half*)vs, stride_ctx, T, out);
}
void q4_b_attn_qsa_batched_f16(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_arr,
                               const void* kc, const void* vc, int stride_ctx, int T, float* out, cudaStream_t s) {
    k_q4_b_attn_qsa_batched_h4_f16<<<dim3(4, T), 256, 0, s>>>(q_out, qgate, sel_idx, n_sel_arr, (const __half*)kc, (const __half*)vc, stride_ctx, T, out);
}

void q4_b_idx_prep_pool_batch(const float* iq_in, const float* ik_in, int T,
                              const float* iqnorm, const float* iknorm, const float* inv_freq, int pos0,
                              float* iq_out_batch, float* raw_out, void* pooled, void* psc, float* ring, float eps, cudaStream_t s) {
    if (T <= 0) return;
    k_q4_b_idx_prep_batch<<<dim3(4, T), 128, 0, s>>>(iq_in, ik_in, T, iqnorm, inv_freq, pos0, iq_out_batch, raw_out, eps);
    k_q4_b_idx_pool_batch<<<T, 128, 0, s>>>(raw_out, ring, T, pos0, iknorm, inv_freq, (int8_t*)pooled, (__half*)psc, eps);
    k_q4_b_idx_ring_update<<<1, 128, 0, s>>>(raw_out, ring, T, pos0);
}
void q4_b_idx_small_batch(const float* iq_out_batch, const void* pooled, const void* psc, int top_k_groups, int* sel_out, int* n_sel_out,
                          int pos0, int T, cudaStream_t s) {
    if (T <= 0) return;
    k_q4_b_idx_small_batch<<<T, 256, 0, s>>>(iq_out_batch, (const int8_t*)pooled, (const __half*)psc, top_k_groups, sel_out, n_sel_out, pos0, T);
}
__global__ void k_q4_idx_pool_half(const float* __restrict__ raw_cache, const float* __restrict__ iknorm, const float* __restrict__ inv_freq,
    int8_t* __restrict__ pooled, __half* __restrict__ psc, float eps, const int* __restrict__ d_pos) {
    int pos = *d_pos;
    if ((pos & 3) != 3) return;
    int pos_start = pos - 3; int group = pos >> 2;
    __shared__ float buf[128];
    __shared__ float red[4];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float m = 0.25f * (raw_cache[0 * 128 + tid] + raw_cache[1 * 128 + tid] +
                       raw_cache[2 * 128 + tid] + raw_cache[3 * 128 + tid]);
    float ss = m * m;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    buf[tid] = m * inv * iknorm[tid];
    __syncthreads();
    if (tid < 32) {
        float x0 = buf[tid], x1 = buf[tid + 32];
        float ang = (float)pos_start * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        buf[tid] = x0 * c - x1 * s; buf[tid + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    float qa = fabsf(buf[tid]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qa = fmaxf(qa, __shfl_xor_sync(0xffffffffu, qa, off));
    float qs = qa / 127.0f;
    float qinv = (qs > 0.f) ? (1.0f / qs) : 0.f;
    int qi = __float2int_rn(buf[tid] * qinv);
    qi = max(-127, min(127, qi));
    pooled[(size_t)group * 128 + tid] = (int8_t)qi;
    if (lane == 0) psc[(size_t)group * 4 + wid] = __float2half(qs);
}
void q4_idx_pool_half(const float* raw_cache, const float* iknorm, const float* inv_freq, void* pooled, void* psc, float eps, const int* d_pos, cudaStream_t s) {
    k_q4_idx_pool_half<<<1, 128, 0, s>>>(raw_cache, iknorm, inv_freq, (int8_t*)pooled, (__half*)psc, eps, d_pos);
}
void q4_idx_select_half(const float* iq_out, const void* pooled, const void* psc, int top_k_groups, int* sel_out, int* n_sel_out, const int* d_pos, int max_groups, cudaStream_t s) {
    q4_b_idx_select_small(iq_out, pooled, psc, top_k_groups, sel_out, n_sel_out, d_pos, max_groups, s);
}
}

// ================= Qwen3.5-MoE (qwen35moe) helpers =================
__global__ void k_q35_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xs = x + (size_t)t * n; float* ys = y + (size_t)t * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = xs[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) ys[i] = xs[i] * inv * w[i];
}
__global__ void k_q35_add(float* __restrict__ x, const float* __restrict__ y, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_q35_attn_prep_q(const float* __restrict__ qraw, const float* __restrict__ qnorm,
                                  const float* __restrict__ inv_freq, const int* __restrict__ d_pos,
                                  float* __restrict__ q_out, float* __restrict__ gate_out, int T, float eps) {
    __shared__ float sh[256], red[8];
    int h = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* qr = qraw + (size_t)t * 8192 + h * 512;
    float qv = qr[tid];
    gate_out[((size_t)t * 16 + h) * 256 + tid] = qr[256 + tid];
    float ss = qv * qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float inv = rsqrtf(tot / 256.f + eps);
    sh[tid] = qv * inv * qnorm[tid];
    __syncthreads();
    float* o = q_out + ((size_t)t * 16 + h) * 256;
    int pos = d_pos[t];
    if (tid < 32) {
        float a = sh[tid], b = sh[tid + 32];
        float ang = (float)pos * inv_freq[tid];
        float s, c; __sincosf(ang, &s, &c);
        o[tid] = a * c - b * s;
        o[tid + 32] = a * s + b * c;
    } else if (tid >= 64) {
        o[tid] = sh[tid];
    }
}
__global__ void k_q35_attn_prep_kv(const float* __restrict__ kraw, const float* __restrict__ vraw,
                                   const float* __restrict__ knorm, const float* __restrict__ inv_freq,
                                   const int* __restrict__ d_pos, __half* __restrict__ kc, __half* __restrict__ vc,
                                   int max_ctx, int T, float eps) {
    __shared__ float sh[256], red[8];
    int kvh = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* kr = kraw + (size_t)t * 512 + kvh * 256;
    float kv = kr[tid];
    float ss = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float inv = rsqrtf(tot / 256.f + eps);
    sh[tid] = kv * inv * knorm[tid];
    __syncthreads();
    int pos = d_pos[t];
    __half* ko = kc + ((size_t)kvh * max_ctx + pos) * 256;
    if (tid < 32) {
        float a = sh[tid], b = sh[tid + 32];
        float ang = (float)pos * inv_freq[tid];
        float s, c; __sincosf(ang, &s, &c);
        ko[tid] = __float2half(a * c - b * s);
        ko[tid + 32] = __float2half(a * s + b * c);
    } else if (tid >= 64) {
        ko[tid] = __float2half(sh[tid]);
    }
    __half* vo = vc + ((size_t)kvh * max_ctx + pos) * 256;
    vo[tid] = __float2half(vraw[(size_t)t * 512 + kvh * 256 + tid]);
}
__global__ void k_q35_attn_dense(const float* __restrict__ q_out, const float* __restrict__ gate,
                                  const __half* __restrict__ kc, const __half* __restrict__ vc,
                                  int max_ctx, int pos0, int T, float* __restrict__ out) {
    __shared__ float sq[256];
    __shared__ float sm[8], sl[8];
    __shared__ float sacc[8][256];
    int h = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int pos = pos0 + t;
    const float* qh = q_out + ((size_t)t * 16 + h) * 256;
    sq[tid] = qh[tid];
    __syncthreads();
    int kvh = h >> 3;
    const __half* kb = kc + (size_t)kvh * max_ctx * 256;
    const __half* vb = vc + (size_t)kvh * max_ctx * 256;
    int d0 = lane * 8;
    float q8[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) q8[k] = sq[d0 + k];
    float m = -1e30f, l = 0.f;
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    for (int p = wid; p <= pos; p += 8) {
        uint4 kv = *reinterpret_cast<const uint4*>(kb + (size_t)p * 256 + d0);
        const __half* kh = reinterpret_cast<const __half*>(&kv);
        float dot = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q8[k], __half2float(kh[k]), dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float sc = dot * 0.0625f;
        float mn = fmaxf(m, sc);
        float alpha = (m > -1e29f) ? __expf(m - mn) : 0.f;
        float beta = __expf(sc - mn);
        l = l * alpha + beta;
        uint4 vv = *reinterpret_cast<const uint4*>(vb + (size_t)p * 256 + d0);
        const __half* vh = reinterpret_cast<const __half*>(&vv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(beta, __half2float(vh[k]), acc[k] * alpha);
        m = mn;
    }
    sacc[wid][d0 + 0] = acc[0]; sacc[wid][d0 + 1] = acc[1]; sacc[wid][d0 + 2] = acc[2]; sacc[wid][d0 + 3] = acc[3];
    sacc[wid][d0 + 4] = acc[4]; sacc[wid][d0 + 5] = acc[5]; sacc[wid][d0 + 6] = acc[6]; sacc[wid][d0 + 7] = acc[7];
    if (lane == 0) { sm[wid] = m; sl[wid] = l; }
    __syncthreads();
    float M = sm[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, sm[w]);
    float val = 0.f, den = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float e = __expf(sm[w] - M);
        den += sl[w] * e;
        val += sacc[w][tid] * e;
    }
    float o = val / den;
    float g = gate[((size_t)t * 16 + h) * 256 + tid];
    out[((size_t)t * 16 + h) * 256 + tid] = o / (1.f + __expf(-g));
}
extern "C" void q35_rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t s) {
    k_q35_rmsnorm<<<T, 256, 0, s>>>(x, w, y, n, eps);
}
extern "C" void q35_add(float* x, const float* y, long long n, cudaStream_t s) {
    int blocks = (int)((n + 255) / 256);
    k_q35_add<<<blocks, 256, 0, s>>>(x, y, n);
}
extern "C" void q35_attn_prep(const float* qraw, const float* kraw, const float* vraw, const float* qnorm, const float* knorm,
                   const float* inv_freq, const int* d_pos, void* kcache, void* vcache, int max_ctx,
                   float* q_out, float* gate_out, int T, float eps, cudaStream_t s) {
    k_q35_attn_prep_q<<<dim3(16, T), 256, 0, s>>>(qraw, qnorm, inv_freq, d_pos, q_out, gate_out, T, eps);
    k_q35_attn_prep_kv<<<dim3(2, T), 256, 0, s>>>(kraw, vraw, knorm, inv_freq, d_pos, (__half*)kcache, (__half*)vcache, max_ctx, T, eps);
}
extern "C" void q35_attn_dense(const float* q_out, const float* gate, const void* kcache, const void* vcache,
                    int max_ctx, int pos0, int T, float* out, cudaStream_t s) {
    k_q35_attn_dense<<<dim3(16, T), 256, 0, s>>>(q_out, gate, (const __half*)kcache, (const __half*)vcache, max_ctx, pos0, T, out);
}

__global__ void k_q35_gdn_norm_gated(const float* __restrict__ out_f32, const float* __restrict__ z, const float* __restrict__ nw,
                                     float* __restrict__ core, int T, int n_vh, int hd, float eps) {
    __shared__ float red[4];
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* o = out_f32 + (size_t)t * (n_vh * hd) + h * hd;
    const float* zt = z + (size_t)t * 12288 + 8192 + h * hd;
    float ss = o[tid] * o[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    float zg = zt[tid];
    float g = zg / (1.f + __expf(-zg));
    core[(size_t)t * (n_vh * hd) + h * hd + tid] = o[tid] * inv * nw[tid] * g;
}
extern "C" void q35_gdn_norm_gated(const float* out_f32, const float* z, const float* nw, float* core, int T, int n_vh, int hd, float eps, cudaStream_t s) {
    k_q35_gdn_norm_gated<<<dim3(n_vh, T), 128, 0, s>>>(out_f32, z, nw, core, T, n_vh, hd, eps);
}

__global__ void k_q4_b_argmax_rows(const float* __restrict__ logits, int n, int* __restrict__ out) {
    int t = blockIdx.x;
    const float* x = logits + (size_t)t * n;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ float sv[8]; __shared__ int si[8];
    float mv = -1e30f; int mi = 0;
    for (int i = tid; i < n; i += blockDim.x) { float v = x[i]; if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; } }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mv, off);
        int oi = __shfl_down_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { sv[wid] = mv; si[wid] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        out[t] = bi;
    }
}
extern "C" void q4_b_argmax_rows(const float* logits, int T, int n, int* out, cudaStream_t s) {
    k_q4_b_argmax_rows<<<T, 256, 0, s>>>(logits, n, out);
}

__global__ void k_q4_hc_stream_mean(const float* __restrict__ x, float* __restrict__ out, int T, int hc, int n, int slot, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || i >= n) return;
    float sum = 0.f;
    for (int s = 0; s < hc; ++s) sum += x[(size_t)t * (hc * n) + (size_t)s * n + i];
    out[(size_t)t * total + (size_t)slot * n + i] = sum / (float)hc;
}
extern "C" void q4_hc_stream_mean(const float* res, float* out, int T, int hc, int n, int slot, int total, cudaStream_t s) {
    k_q4_hc_stream_mean<<<dim3((n + 255) / 256, T), 256, 0, s>>>(res, out, T, hc, n, slot, total);
}
