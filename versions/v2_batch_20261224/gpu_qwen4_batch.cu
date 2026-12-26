#include "gpu_qwen4_batch.h"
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
__global__ void k_q4_b_hot_gateup(const Q4HotItem* __restrict__ items, int n_items, const uint8_t* __restrict__ cache,
                                  const uint8_t* __restrict__ xq, int gate_type, int gate_bytes, float* __restrict__ gate, float* __restrict__ up) {
    int i = blockIdx.y; if (i >= n_items) return;
    int z = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= 512) return;
    const Q4HotItem it = items[i];
    const uint8_t* w = cache + (size_t)it.off + (z ? (size_t)gate_bytes : 0);
    int rb = (gate_type == 12) ? 8 * 144 : (gate_type == 13 ? 8 * 176 : 8 * 136);
    const uint8_t* xqt = xq + (size_t)it.t * 8 * 384;
    float v = b_hot_row_dot(gate_type, w + (size_t)row * rb, xqt, 2048);
    if (lane == 0) (z ? up : gate)[(size_t)i * 512 + row] = v;
}
__global__ void k_q4_b_hot_swiglu_quant(int n_items, const float* __restrict__ gate, const float* __restrict__ up, uint8_t* __restrict__ xq_h) {
    int i = blockIdx.y; if (i >= n_items) return;
    int b = blockIdx.x, lane = threadIdx.x;
    const float* gb = gate + (size_t)i * 512 + b * 256 + lane * 8;
    const float* ub = up + (size_t)i * 512 + b * 256 + lane * 8;
    uint8_t* q = xq_h + ((size_t)i * 2 + b) * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { float g = gb[k]; float h = (g / (1.f + __expf(-g))) * ub[k]; vals[k] = h; amax = fmaxf(amax, fabsf(h)); }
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
__global__ void k_q4_b_hot_down_fused(const Q4HotItem* __restrict__ items, const int* __restrict__ toff, int T,
                                      const uint8_t* __restrict__ cache, const uint8_t* __restrict__ xq_h,
                                      int gate_bytes, int down_type, float* __restrict__ hot_moe) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp;
    int t = blockIdx.y;
    if (row >= 2048 || t >= T) return;
    int i0 = toff[t], i1 = toff[t + 1];
    int rb = (down_type == 14) ? 2 * 210 : 2 * 176;
    float sum = 0.f;
    for (int i = i0; i < i1; ++i) {
        const Q4HotItem it = items[i];
        const uint8_t* w = cache + (size_t)it.off + (size_t)gate_bytes * 2;
        const uint8_t* xq = xq_h + (size_t)i * 2 * 384;
        float v = b_hot_row_dot(down_type, w + (size_t)row * rb, xq, 512);
        if (lane == 0) sum += it.weight * v;
    }
    if (lane == 0) hot_moe[(size_t)t * 2048 + row] = sum;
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
    __shared__ float sk[128], sq[128], Ssh[128 * 32], kvpart[4][32], opart[4][32];
    int node = blockIdx.x, h = node >> 2, col0 = (node & 3) << 5;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int vcol = col0 + lane;
    int kh = h % n_kh;
    float* S = state + (size_t)h * hd * hd;
    for (int idx = tid; idx < hd * 32; idx += blockDim.x) { int k = idx >> 5, l = idx & 31; Ssh[idx] = S[k * hd + col0 + l]; }
    __syncthreads();
    int k0 = warp << 5, k1 = k0 + 32;
    for (int t = 0; t < T; ++t) {
        const float* knt = kn + (size_t)t * (n_kh * hd) + kh * hd;
        const float* qnt = qn + (size_t)t * (n_kh * hd) + kh * hd;
        for (int j = tid; j < hd; j += blockDim.x) { sk[j] = knt[j]; sq[j] = qnt[j]; }
        __syncthreads();
        const float* bat = ba + (size_t)t * (2 * n_vh);
        float b = bat[h]; float a = bat[n_vh + h] + dt_bias[h];
        float sp = a > 20.f ? a : log1pf(expf(a));
        float bt = 1.f / (1.f + expf(-b));
        float dec = expf(ssm_a[h] * sp);
        float kv = 0.f;
        for (int kk = k0; kk < k1; ++kk) {
            float s = Ssh[kk * 32 + lane] * dec;
            Ssh[kk * 32 + lane] = s;
            kv = fmaf(s, sk[kk], kv);
        }
        kvpart[warp][lane] = kv;
        __syncthreads();
        float total = (kvpart[0][lane] + kvpart[1][lane]) + (kvpart[2][lane] + kvpart[3][lane]);
        float delta = (v[(size_t)t * (n_vh * 128) + h * hd + vcol] - total) * bt;
        float o = 0.f;
        for (int kk = k0; kk < k1; ++kk) {
            float s = fmaf(sk[kk], delta, Ssh[kk * 32 + lane]);
            Ssh[kk * 32 + lane] = s;
            o = fmaf(s, sq[kk], o);
        }
        opart[warp][lane] = o;
        __syncthreads();
        if (warp == 0) out[(size_t)t * (n_vh * hd) + h * hd + vcol] = (opart[0][lane] + opart[1][lane]) + (opart[2][lane] + opart[3][lane]);
        __syncthreads();
    }
    for (int idx = tid; idx < hd * 32; idx += blockDim.x) { int k = idx >> 5, l = idx & 31; S[k * hd + col0 + l] = Ssh[idx]; }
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
__global__ void k_q4_b_attn_prep_hybrid(const float* __restrict__ qgate, const float* __restrict__ kraw, const float* __restrict__ vraw,
    const float* __restrict__ qnorm, const float* __restrict__ knorm, const float* __restrict__ inv_freq,
    const int* __restrict__ d_pos, __half* __restrict__ kg, __half* __restrict__ vg, int gcap,
    __half* __restrict__ kh, __half* __restrict__ vh, int max_ctx, float* __restrict__ q_out, float eps) {
    __shared__ float buf[256];
    int pos = *d_pos;
    __shared__ float red[8];
    int hb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (hb >= 18) {
        int khd = hb - 18;
        __half* dst = (pos < gcap) ? vg + ((size_t)khd * gcap + pos) * 256 : vh + ((size_t)khd * max_ctx + pos) * 256;
        dst[tid] = __float2half(vraw[khd * 256 + tid]);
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
    else {
        __half* dst = (pos < gcap) ? kg + ((size_t)h * gcap + pos) * 256 : kh + ((size_t)h * max_ctx + pos) * 256;
        dst[tid] = __float2half(buf[tid]);
    }
}
__global__ void k_q4_b_qsa_gather_hybrid(const int* __restrict__ sel_idx, const int* __restrict__ n_sel_dev,
                                const __half* __restrict__ kg, const __half* __restrict__ vg, int gcap,
                                const __half* __restrict__ kh, const __half* __restrict__ vh, int max_ctx,
                                __half* __restrict__ kdst, __half* __restrict__ vdst) {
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
        const __half* src;
        if (pos < gcap) src = (isv ? vg : kg) + ((size_t)kvh * gcap + (size_t)pos) * 256 + lane * 8;
        else src = (isv ? vh : kh) + ((size_t)kvh * max_ctx + (size_t)pos) * 256 + lane * 8;
        __half* dst = (isv ? vdst : kdst) + ((size_t)kvh * Q4_B_MAX_SEL + (size_t)p) * 256 + lane * 8;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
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
__global__ void k_q4_b_idx_score(const float* __restrict__ iq_out, const float* __restrict__ pooled, const int* __restrict__ d_pos, float* __restrict__ scores) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int n_completed = (*d_pos + 1) >> 2;
    if (g >= n_completed) return;
    const float* pg = pooled + (size_t)g * 128;
    const float scale = rsqrtf(128.0f);
    float s = 0.f;
    for (int h = 0; h < 4; ++h) {
        const float* qh = iq_out + h * 128;
        float dot = 0.f;
        for (int d = 0; d < 128; d += 4) {
            float4 qv = *reinterpret_cast<const float4*>(qh + d);
            float4 pv = *reinterpret_cast<const float4*>(pg + d);
            dot = fmaf(qv.x, pv.x, fmaf(qv.y, pv.y, fmaf(qv.z, pv.z, fmaf(qv.w, pv.w, dot))));
        }
        if (dot > 0.f) s += dot;
    }
    scores[g] = s * scale;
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
extern "C" {
void q4_b_dot_sigmoid(const float* w, const float* X, float* sg, int T, int n, cudaStream_t s) {
    k_q4_b_dot_sigmoid<<<T, 256, 0, s>>>(w, X, sg, T, n);
}
void q4_b_ffn_out(const float* moe_cpu, const float* hot, const float* sh, const float* sg, float* out, int T, int n, cudaStream_t s) {
    k_q4_b_ffn_out<<<dim3(T, (n + 255) / 256), 256, 0, s>>>(moe_cpu, hot, sh, sg, out, T, n);
}
void q4_b_router(const float* W, const float* X, float* Y, int T, int K, int N, cudaStream_t s) {
    k_q4_b_router<<<T, 256, 0, s>>>(W, X, Y, T, K, N);
}
void q4_b_hot_quant(const float* X, void* xq, int T, cudaStream_t s) {
    k_q4_b_hot_quant<<<dim3(8, T), 32, 0, s>>>(X, (uint8_t*)xq, T);
}
void q4_b_hot_gateup(const Q4HotItem* items, int n_items, const void* cache, const void* xq, int gate_type, int gate_bytes,
                     float* gate, float* up, cudaStream_t s) {
    if (n_items <= 0) return;
    k_q4_b_hot_gateup<<<dim3(64, n_items, 2), 256, 0, s>>>(items, n_items, (const uint8_t*)cache, (const uint8_t*)xq, gate_type, gate_bytes, gate, up);
}
void q4_b_hot_swiglu_quant(int n_items, const float* gate, const float* up, void* xq_h, cudaStream_t s) {
    if (n_items <= 0) return;
    k_q4_b_hot_swiglu_quant<<<dim3(2, n_items), 32, 0, s>>>(n_items, gate, up, (uint8_t*)xq_h);
}
void q4_b_hot_down_fused(const Q4HotItem* items, const int* toff, int T, const void* cache, const void* xq_h,
                         int gate_bytes, int down_type, float* hot_moe, cudaStream_t s) {
    k_q4_b_hot_down_fused<<<dim3(256, T), 256, 0, s>>>(items, toff, T, (const uint8_t*)cache, (const uint8_t*)xq_h, gate_bytes, down_type, hot_moe);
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
                           const float* inv_freq, const int* d_pos, void* kg, void* vg, int gcap, void* kh, void* vh,
                           int max_ctx, float* q_out, float eps, cudaStream_t s) {
    k_q4_b_attn_prep_hybrid<<<20, 256, 0, s>>>(qgate, kraw, vraw, qnorm, knorm, inv_freq, d_pos, (__half*)kg, (__half*)vg, gcap,
                                               (__half*)kh, (__half*)vh, max_ctx, q_out, eps);
}
void q4_b_attn_qsa_host_hybrid(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev,
                               const void* kg, const void* vg, int gcap, const void* kh, const void* vh, int max_ctx,
                               void* kbuf, void* vbuf, float* scores, float* out, cudaStream_t s) {
    k_q4_b_qsa_gather_hybrid<<<64, 256, 0, s>>>(sel_idx, n_sel_dev, (const __half*)kg, (const __half*)vg, gcap,
                                                 (const __half*)kh, (const __half*)vh, max_ctx, (__half*)kbuf, (__half*)vbuf);
    k_q4_b_qsa_scores<<<dim3(32, 2), 256, 0, s>>>(q_out, n_sel_dev, (const __half*)kbuf, scores);
    k_q4_b_qsa_softmax<<<16, 256, 0, s>>>(n_sel_dev, scores);
    k_q4_b_qsa_vsum<<<64, 64, 0, s>>>(qgate, scores, n_sel_dev, (const __half*)vbuf, out);
}

void q4_b_idx_select_small(const float* iq_out, const float* pooled, int top_k_groups, int* sel_out, int* n_sel_out,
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
    k_q4_b_idx_score<<<blocks, 256, 0, s>>>(iq_out, pooled, d_pos, d_scores);
    k_q4_b_idx_select_radix<<<1, 256, 0, s>>>(d_scores, top_k_groups, sel_out, n_sel_out, d_pos);
}

void q4_b_attn_qsa_batched(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_arr,
                           const void* kc, const void* vc, int stride_ctx, int T, float* out, cudaStream_t s) {
    k_q4_b_attn_qsa_batched<<<dim3(16, T), 256, 0, s>>>(q_out, qgate, sel_idx, n_sel_arr, (const __half*)kc, (const __half*)vc, stride_ctx, T, out);
}
}
