#include "gpu.h"
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); } } while (0)

__global__ void k_gemv_half(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    // 4 rows per warp; N must be a multiple of 32
    constexpr int R = 4;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (r0 >= N) return;
    float a[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) a[r] = 0.f;
    for (int i = lane * 8; i < K; i += 256) {
        float4 xv0 = *reinterpret_cast<const float4*>(x + i);
        float4 xv1 = *reinterpret_cast<const float4*>(x + i + 4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            uint4 raw = *reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + i);
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
            float2 w0 = __half22float2(h[0]), w1 = __half22float2(h[1]), w2 = __half22float2(h[2]), w3 = __half22float2(h[3]);
            float acc = a[r];
            acc = fmaf(w0.x, xv0.x, acc); acc = fmaf(w0.y, xv0.y, acc);
            acc = fmaf(w1.x, xv0.z, acc); acc = fmaf(w1.y, xv0.w, acc);
            acc = fmaf(w2.x, xv1.x, acc); acc = fmaf(w2.y, xv1.y, acc);
            acc = fmaf(w3.x, xv1.z, acc); acc = fmaf(w3.y, xv1.w, acc);
            a[r] = acc;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = a[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) y[r0 + r] = s;
    }
}

__global__ void k_gemv_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float* wrow = W + (size_t)row * K;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = lane * 4; i < K; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wrow + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        a0 = fmaf(wv.x, xv.x, a0); a1 = fmaf(wv.y, xv.y, a1);
        a2 = fmaf(wv.z, xv.z, a2); a3 = fmaf(wv.w, xv.w, a3);
    }
    float acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float red[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = x[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

__global__ void k_rmsnorm_heads(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int head_dim, float eps) {
    __shared__ float red[4];
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xp = x + (size_t)h * head_dim;
    float* yp = y + (size_t)h * head_dim;
    float ss = xp[tid] * xp[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = red[0] + red[1] + red[2] + red[3];
    float inv = rsqrtf(total / (float)head_dim + eps);
    yp[tid] = xp[tid] * inv * w[tid];
}

__global__ void k_rope(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ inv_freq, const int* __restrict__ pos_seq, int n_qh, int n_kvh, int hd) {
    int pos = pos_seq[0];
    int half = hd / 2, total = (n_qh + n_kvh) * half;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int i = idx % half, h = idx / half;
        bool isq = h < n_qh; int hh = isq ? h : h - n_qh;
        float* p = (isq ? q : k) + (size_t)hh * hd;
        float ang = (float)pos * inv_freq[i];
        float s, c; __sincosf(ang, &s, &c);
        float x0 = p[i], x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
    }
}

__global__ void k_kv_store(__half* __restrict__ kc, __half* __restrict__ vc, const float* __restrict__ k, const float* __restrict__ v, const int* __restrict__ pos_seq, int n_kv, int hd, int max_ctx) {
    int pos = pos_seq[0];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_kv * hd;
    if (idx >= total) return;
    int h = idx / hd, d = idx % hd;
    size_t off = ((size_t)h * max_ctx + pos) * hd + d;
    kc[off] = __float2half(k[idx]);
    vc[off] = __float2half(v[idx]);
}

__global__ void k_attention(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, float* __restrict__ out,
                            const int* __restrict__ pos_seq, int n_qh, int n_kv, int hd, int max_ctx, float scale) {
    int seq_len = pos_seq[1];
    extern __shared__ float smem[];
    float* qs = smem; float* scores = smem + hd;
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int g = n_qh / n_kv, kvh = h / g;
    qs[tid] = q[(size_t)h * hd + tid];
    __syncthreads();
    const __half* kbase = kc + (size_t)kvh * max_ctx * hd;
    const __half* vbase = vc + (size_t)kvh * max_ctx * hd;
    float q0 = qs[lane * 4 + 0], q1 = qs[lane * 4 + 1], q2 = qs[lane * 4 + 2], q3 = qs[lane * 4 + 3];
    for (int p = wid; p < seq_len; p += 4) {
        const __half2* kp = reinterpret_cast<const __half2*>(kbase + (size_t)p * hd);
        float2 a = __half22float2(kp[lane * 2]);
        float2 b = __half22float2(kp[lane * 2 + 1]);
        float s = q0 * a.x + q1 * a.y + q2 * b.x + q3 * b.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) scores[p] = s * scale;
    }
    __syncthreads();
    __shared__ float red[4];
    float mx = -1e30f;
    for (int p = tid; p < seq_len; p += blockDim.x) mx = fmaxf(mx, scores[p]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    float gmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sum = 0.f;
    for (int p = tid; p < seq_len; p += blockDim.x) { float e = __expf(scores[p] - gmax); scores[p] = e; sum += e; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    float gsum = red[0] + red[1] + red[2] + red[3];
    float inv = 1.0f / gsum;
    for (int p = tid; p < seq_len; p += blockDim.x) scores[p] *= inv;
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < seq_len; ++p) acc += scores[p] * __half2float(vbase[(size_t)p * hd + tid]);
    out[(size_t)h * hd + tid] = acc;
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}
__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] += src[i];
}
__global__ void k_add3_inplace(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] += a[i] + b[i];
}


__global__ void k_qknorm_rope_kv(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ inv_freq,
    const int* __restrict__ pos_seq, __half* __restrict__ kc, __half* __restrict__ vc,
    int n_qh, int n_kv, int hd, int max_ctx, float eps) {
    __shared__ float buf[128];
    __shared__ float red[4];
    int blk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int half = hd / 2;
    bool is_q = blk < n_qh;
    int h = is_q ? blk : blk - n_qh;
    const float* src = is_q ? (q + (size_t)h * hd) : (k + (size_t)h * hd);
    const float* w = is_q ? qw : kw;
    float xv = src[tid];
    float ss = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    buf[tid] = xv * inv * w[tid];
    __syncthreads();
    int pos = pos_seq[0];
    if (is_q) {
        if (tid < half) {
            float x0 = buf[tid], x1 = buf[tid + half];
            float ang = (float)pos * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
            q[(size_t)h * hd + tid] = x0 * c - x1 * s;
            q[(size_t)h * hd + tid + half] = x0 * s + x1 * c;
        }
    } else {
        __half* kdst = kc + ((size_t)h * max_ctx + pos) * hd;
        __half* vdst = vc + ((size_t)h * max_ctx + pos) * hd;
        vdst[tid] = __float2half(v[(size_t)h * hd + tid]);
        if (tid < half) {
            float x0 = buf[tid], x1 = buf[tid + half];
            float ang = (float)pos * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
            kdst[tid] = __float2half(x0 * c - x1 * s);
            kdst[tid + half] = __float2half(x0 * s + x1 * c);
        }
    }
}

__global__ void k_add_rmsnorm(float* __restrict__ hidden, const float* __restrict__ add, const float* __restrict__ w, float* __restrict__ out, int n, float eps) {
    __shared__ float red[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float h = hidden[i] + add[i]; hidden[i] = h; ss += h * h; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) out[i] = hidden[i] * inv * w[i];
}

__global__ void k_add_moe_shared_rmsnorm(float* __restrict__ hidden, const float* __restrict__ moe, const float* __restrict__ sh, const float* __restrict__ moe_gpu, const float* __restrict__ w, float* __restrict__ normed, int n, float eps, int do_norm) {
    __shared__ float red[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float h = hidden[i] + moe[i] + moe_gpu[i] + sh[i]; hidden[i] = h; ss += h * h; }
    if (!do_norm) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) normed[i] = hidden[i] * inv * w[i];
}

__global__ void k_wait_ready(const int* __restrict__ target, const int* __restrict__ ready) {
    int t = *target;
    while (*(volatile const int*)ready != t) { __nanosleep(64); }
    __threadfence_system();
}
__global__ void k_copy_router_signal(const float* __restrict__ router, const float* __restrict__ x, float* __restrict__ rh, float* __restrict__ xh, int* __restrict__ flag, int n_router, int n_embd) {
    int tid = threadIdx.x;
    int v = *flag + 1;
    for (int i = tid; i < n_router; i += blockDim.x) rh[i] = router[i];
    for (int i = tid; i < n_embd; i += blockDim.x) xh[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) { *flag = v; __threadfence_system(); }
}

__global__ void k_swiglu_split(const float* __restrict__ gu, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gu[i];
        out[i] = (g / (1.0f + __expf(-g))) * gu[n + i];
    }
}



// ---------------- int8 (Q8_0-style) weights x int8 activations ----------------
__global__ void k_quant_x8(const float* __restrict__ x, uint8_t* __restrict__ out, int K) {
    int b = blockIdx.x, lane = threadIdx.x;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.f ? 1.0f / d : 0.f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    uint8_t* blk = out + (size_t)b * 36;
    if (lane == 0) *reinterpret_cast<float*>(blk) = d;
    blk[4 + lane] = (uint8_t)(int8_t)q;
}

__global__ void k_gemv_q8i(const uint8_t* __restrict__ W, const uint8_t* __restrict__ xq, float* __restrict__ y, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    int nblk = K >> 5;
    const uint8_t* wrow = W + (size_t)row * (size_t)nblk * 36;
    float total = 0.f;
    for (int b = lane; b < nblk; b += 32) {
        const uint8_t* wb = wrow + (size_t)b * 36;
        const uint8_t* xb = xq + (size_t)b * 36;
        const uint32_t* wq = reinterpret_cast<const uint32_t*>(wb + 4);
        const uint32_t* xq4 = reinterpret_cast<const uint32_t*>(xb + 4);
        int acc = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = __dp4a((int)wq[k], (int)xq4[k], acc);
        total += (*reinterpret_cast<const float*>(wb)) * (*reinterpret_cast<const float*>(xb)) * (float)acc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    if (lane == 0) y[row] = total;
}


// ============================ batched prefill kernels ============================
__global__ void k_b_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int T, int n, float eps) {
    __shared__ float red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xp = x + (size_t)t * n; float* yp = y + (size_t)t * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = xp[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) yp[i] = xp[i] * inv * w[i];
}

__global__ void k_b_add_rmsnorm(float* __restrict__ hidden, const float* __restrict__ add, const float* __restrict__ w, float* __restrict__ out, int T, int n, float eps) {
    __shared__ float red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float* hp = hidden + (size_t)t * n;
    const float* ap = add + (size_t)t * n; float* op = out + (size_t)t * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float h = hp[i] + ap[i]; hp[i] = h; ss += h * h; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) op[i] = hp[i] * inv * w[i];
}

// Tiled batched GEMM: Y[T,N] = X[T,K] * W[N,K]^T ; block tile BM=64 rows x BK=16 K-chunk x TN tokens.
// Each thread computes a 4-row x (TN/16)-token register tile; weights dequantized cooperatively to shared.
template <int Q8I, int TN>
__global__ void k_b_gemm_tiled(const uint8_t* __restrict__ Wraw, const float* __restrict__ X, float* __restrict__ Y, int T, int N, int K) {
    constexpr int BM = 64, BK = 16, TI = TN / 16;
    __shared__ float sW[BM][BK];
    __shared__ float sXt[BK][TN + 1];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * BM;
    int t0 = blockIdx.y * TN;
    int ty = tid >> 4, tx = tid & 15;
    int nblk = K >> 5;
    float acc[4][TI];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < TI; ++j) acc[i][j] = 0.f;
    int wr = tid >> 2, wk = (tid & 3) * 4;
    for (int k0 = 0; k0 < K; k0 += BK) {
        // dequantize W[row0..row0+63][k0..k0+15] -> sW
        int row = row0 + wr;
        float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < N) {
            int kg = k0 + wk;
            if (Q8I) {
                const uint8_t* blk = Wraw + ((size_t)row * nblk + (kg >> 5)) * 36;
                float d = *reinterpret_cast<const float*>(blk);
                int o = 4 + (kg & 31);
                wv.x = d * (float)(int8_t)blk[o]; wv.y = d * (float)(int8_t)blk[o + 1];
                wv.z = d * (float)(int8_t)blk[o + 2]; wv.w = d * (float)(int8_t)blk[o + 3];
            } else {
                const __half* wp = reinterpret_cast<const __half*>(Wraw) + (size_t)row * K + kg;
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(wp));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(wp + 2));
                wv = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }
        *reinterpret_cast<float4*>(&sW[wr][wk]) = wv;
        // load X[t0..t0+TN-1][k0..k0+15] transposed -> sXt[k][t]
        for (int idx = tid; idx < TN * 4; idx += 256) {
            int tl = idx >> 2, g4 = (idx & 3) * 4;
            int t = t0 + tl;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) xv = *reinterpret_cast<const float4*>(X + (size_t)t * K + k0 + g4);
            sXt[g4 + 0][tl] = xv.x; sXt[g4 + 1][tl] = xv.y; sXt[g4 + 2][tl] = xv.z; sXt[g4 + 3][tl] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float w0 = sW[ty + 0][kk], w1 = sW[ty + 16][kk], w2 = sW[ty + 32][kk], w3 = sW[ty + 48][kk];
            #pragma unroll
            for (int j = 0; j < TI; ++j) {
                float x = sXt[kk][tx + 16 * j];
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

// grid (40, T) block 128: 0..31 Q heads, 32..35 K heads (rmsnorm+rope+write kv), 36..39 V heads (write kv)
__global__ void k_b_qknorm_rope_kv(float* __restrict__ qkv, const float* __restrict__ qw, const float* __restrict__ kw,
    const float* __restrict__ inv_freq, __half* __restrict__ kc, __half* __restrict__ vc, int T, int pos0, int max_ctx, float eps) {
    __shared__ float buf[128];
    __shared__ float red[4];
    int hb = blockIdx.x, t = blockIdx.y;
    int pos = pos0 + t;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float* row = qkv + (size_t)t * 5120;
    if (hb >= 36) {
        int h = hb - 36;
        const float* v = row + 4608 + h * 128;
        vc[((size_t)h * max_ctx + pos) * 128 + tid] = __float2half(v[tid]);
        return;
    }
    bool is_k = hb >= 32;
    int h = is_k ? hb - 32 : hb;
    const float* src = row + (is_k ? 4096 : 0) + h * 128;
    const float* w = is_k ? kw : qw;
    float xv = src[tid];
    float ss = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    buf[tid] = xv * inv * w[tid];
    __syncthreads();
    if (tid < 64) {
        float x0 = buf[tid], x1 = buf[tid + 64];
        float ang = (float)pos * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
        if (is_k) { __half* kd = kc + ((size_t)h * max_ctx + pos) * 128; kd[tid] = __float2half(y0); kd[tid + 64] = __float2half(y1); }
        else { float* qd = row + h * 128; qd[tid] = y0; qd[tid + 64] = y1; }
    }
}

// grid (32, T) block 128 ; causal attention for token t at pos = pos0 + t
__global__ void k_b_attention(const float* __restrict__ qkv, const __half* __restrict__ kc, const __half* __restrict__ vc,
                              float* __restrict__ out, int T, int pos0, int max_ctx, float scale) {
    extern __shared__ float smem[];
    int h = blockIdx.x, t = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int pos = pos0 + t; int seq = pos + 1;
    float* qs = smem; float* scores = smem + 128;
    const float* qp = qkv + (size_t)t * 5120 + h * 128;
    qs[tid] = qp[tid];
    __syncthreads();
    int kvh = h >> 3;
    const __half* kbase = kc + (size_t)kvh * max_ctx * 128;
    const __half* vbase = vc + (size_t)kvh * max_ctx * 128;
    for (int p = tid; p < seq; p += blockDim.x) {
        const __half* kp = kbase + (size_t)p * 128;
        float s = 0.f;
        for (int i = 0; i < 128; i += 2) {
            float2 kv = __half22float2(*reinterpret_cast<const __half2*>(kp + i));
            s = fmaf(qs[i], kv.x, s); s = fmaf(qs[i + 1], kv.y, s);
        }
        scores[p] = s * scale;
    }
    __syncthreads();
    __shared__ float red[4];
    float mx = -1e30f;
    for (int p = tid; p < seq; p += blockDim.x) mx = fmaxf(mx, scores[p]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    float gmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sum = 0.f;
    for (int p = tid; p < seq; p += blockDim.x) { float e = __expf(scores[p] - gmax); scores[p] = e; sum += e; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    float inv = 1.0f / (red[0] + red[1] + red[2] + red[3]);
    for (int p = tid; p < seq; p += blockDim.x) scores[p] *= inv;
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < seq; ++p) acc += scores[p] * __half2float(vbase[(size_t)p * 128 + tid]);
    out[(size_t)t * 4096 + h * 128 + tid] = acc;
}

// grid T, block 128: thread n computes row n of gate_inp over X[t]
__global__ void k_b_router(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int T, int K, int N) {
    int t = blockIdx.x; int n = threadIdx.x;
    if (n >= N) return;
    const float* xt = X + (size_t)t * K;
    const float* w = W + (size_t)n * K;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = 0; i < K; i += 4) {
        float4 wv = *reinterpret_cast<const float4*>(w + i); float4 xv = *reinterpret_cast<const float4*>(xt + i);
        a0 += wv.x * xv.x; a1 += wv.y * xv.y; a2 += wv.z * xv.z; a3 += wv.w * xv.w;
    }
    Y[(size_t)t * N + n] = (a0 + a1) + (a2 + a3);
}

// grid T, block 256: hidden[t] += shared[t] + moe[t] ; optional rmsnorm -> normed[t]
__global__ void k_b_finish(float* __restrict__ hidden, const float* __restrict__ moe, const float* __restrict__ hot_moe, const float* __restrict__ sh,
                           const float* __restrict__ w, float* __restrict__ normed, int T, int n, float eps, int do_norm) {
    __shared__ float red[8];
    int t = blockIdx.x; int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float* hp = hidden + (size_t)t * n;
    const float* sp = sh + (size_t)t * n;
    const float* mp = moe + (size_t)t * n;
    const float* hm = hot_moe ? (hot_moe + (size_t)t * n) : nullptr;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        float h = hp[i] + sp[i] + mp[i] + (hm ? hm[i] : 0.f);
        hp[i] = h; ss += h * h;
    }
    if (!do_norm) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    float* op = normed + (size_t)t * n;
    for (int i = tid; i < n; i += blockDim.x) op[i] = hp[i] * inv * w[i];
}

// grid T, block 256: gu rows of length 2n -> swiglu out rows of length n
__global__ void k_b_swiglu(const float* __restrict__ gu, float* __restrict__ out, int T, int n) {
    int t = blockIdx.x;
    const float* g = gu + (size_t)t * 2 * n;
    float* o = out + (size_t)t * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = g[i];
        o[i] = (v / (1.0f + __expf(-v))) * g[n + i];
    }
}


// ============================ GPU hot-expert cache kernels ============================
__device__ __forceinline__ float h2f_u16(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }

__device__ __forceinline__ void q4k_scales_dev(const uint8_t* scales, int j, int& sc, int& mc) {
    if (j < 4) { sc = scales[j] & 63; mc = scales[j + 4] & 63; }
    else { sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4); mc = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4); }
}

__device__ __forceinline__ float q4k_row_dot(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    float total = 0.f;
    for (int c = lane; c < nblk * 4; c += 32) {
        int b = c >> 2, g = c & 3;
        const uint8_t* blk = wrow + (size_t)b * 144;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(blk + 16 + g * 32);
        const uint8_t* scales = blk + 4;
        float d = h2f_u16(*reinterpret_cast<const uint16_t*>(blk));
        float dmin = h2f_u16(*reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t* xqb = xq + (size_t)b * 384;
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        const uint32_t* xlo = reinterpret_cast<const uint32_t*>(xqb + g * 64);
        const uint32_t* xhi = reinterpret_cast<const uint32_t*>(xqb + g * 64 + 32);
        int accLo = 0, accHi = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = qs[k];
            accLo = __dp4a((int)(v & 0x0F0F0F0Fu), (int)xlo[k], accLo);
            accHi = __dp4a((int)((v >> 4) & 0x0F0F0F0Fu), (int)xhi[k], accHi);
        }
        int sc0, mc0, sc1, mc1;
        q4k_scales_dev(scales, 2 * g, sc0, mc0);
        q4k_scales_dev(scales, 2 * g + 1, sc1, mc1);
        const float* bs32 = reinterpret_cast<const float*>(xqb + 324);
        total += d * xd * ((float)sc0 * accLo + (float)sc1 * accHi) - dmin * xd * ((float)mc0 * bs32[2 * g] + (float)mc1 * bs32[2 * g + 1]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}

__device__ __forceinline__ float q6k_row_dot(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    float total = 0.f;
    int nchunks = nblk * 8;
    for (int c = lane; c < nchunks; c += 32) {
        int b = c >> 3, r = c & 7, h = r >> 2, qg = r & 3;
        const uint8_t* blk = wrow + (size_t)b * 210;
        float d = h2f_u16(*reinterpret_cast<const uint16_t*>(blk + 208));
        const uint8_t* qlp = blk + h * 64 + ((qg == 0 || qg == 2) ? 0 : 32);
        const uint8_t* qhp = blk + 128 + h * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + h * 8;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(xqb + h * 128 + qg * 32);
        int acc0 = 0, acc1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t ql = (uint32_t)(*(const uint16_t*)(qlp + k * 4)) | ((uint32_t)(*(const uint16_t*)(qlp + k * 4 + 2)) << 16);
            uint32_t qh = (uint32_t)(*(const uint16_t*)(qhp + k * 4)) | ((uint32_t)(*(const uint16_t*)(qhp + k * 4 + 2)) << 16);
            uint32_t q;
            if (qg == 0) q = (ql & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            else if (qg == 1) q = (ql & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
            else if (qg == 2) q = ((ql >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            else q = ((ql >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
            if (k < 4) acc0 = __dp4a((int)q, (int)xw[k], acc0);
            else acc1 = __dp4a((int)q, (int)xw[k], acc1);
        }
        float s0 = (float)sc[2 * qg], s1 = (float)sc[2 * qg + 1];
        const float* bs16 = reinterpret_cast<const float*>(xqb + 260) + h * 8;
        float dot = d * xd * (s0 * acc0 + s1 * acc1);
        float mn = 32.0f * d * xd * (s0 * bs16[2 * qg] + s1 * bs16[2 * qg + 1]);
        total += dot - mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    return total;
}

__global__ void k_hot_gateup(const HotPlan* __restrict__ plan, const uint8_t* __restrict__ cache, size_t slot_bytes,
                             const uint8_t* __restrict__ d_xq, float* __restrict__ gate_out, float* __restrict__ up_out) {
    int i = blockIdx.y;
    if (i >= plan->n) return;
    int z = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    const uint8_t* w = cache + (size_t)plan->e[i].slot * slot_bytes + (z ? HOT_UP_OFF : 0);
    float v = q4k_row_dot(w + (size_t)row * (8 * 144), d_xq, 2048);
    if (lane == 0) (z ? up_out : gate_out)[i * 768 + row] = v;
}

__global__ void k_hot_swiglu(const HotPlan* __restrict__ plan, const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h) {
    int i = blockIdx.y;
    if (i >= plan->n) return;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 768) return;
    float g = gate[i * 768 + j];
    h[i * 768 + j] = (g / (1.0f + __expf(-g))) * up[i * 768 + j];
}

__global__ void k_hot_quantize(const HotPlan* __restrict__ plan, const float* __restrict__ h, uint8_t* __restrict__ xq_out) {
    int i = blockIdx.x;
    if (i >= plan->n) return;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float* x = h + i * 768 + w * 256;
    uint8_t* q = xq_out + (size_t)i * 3 * 384 + w * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { vals[k] = x[lane * 8 + k]; amax = fmaxf(amax, fabsf(vals[k])); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int8_t* qs = reinterpret_cast<int8_t*>(q);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int v = __float2int_rn(vals[k] * id);
        v = max(-127, min(127, v));
        qs[lane * 8 + k] = (int8_t)v; s += v;
    }
    float* bs16 = reinterpret_cast<float*>(q + 260);
    float* bs32 = reinterpret_cast<float*>(q + 324);
    int pair = s + __shfl_xor_sync(0xffffffffu, s, 1);
    if ((lane & 1) == 0) bs16[lane >> 1] = (float)pair;
    int quad = pair + __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((lane & 3) == 0) bs32[lane >> 2] = (float)quad;
    if (lane == 0) *reinterpret_cast<float*>(q + 256) = d;
}

template <int Q6K>
__global__ void k_hot_down(const HotPlan* __restrict__ plan, const uint8_t* __restrict__ cache, size_t slot_bytes,
                           const uint8_t* __restrict__ d_xq_h, float* __restrict__ down_out) {
    int i = blockIdx.y;
    if (i >= plan->n) return;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    const uint8_t* w = cache + (size_t)plan->e[i].slot * slot_bytes + HOT_DOWN_OFF;
    const uint8_t* xq = d_xq_h + (size_t)i * 3 * 384;
    float v = Q6K ? q6k_row_dot(w + (size_t)row * (3 * 210), xq, 768) : q4k_row_dot(w + (size_t)row * (3 * 144), xq, 768);
    if (lane == 0) down_out[i * 2048 + row] = plan->e[i].weight * v;
}

__global__ void k_hot_sum(const HotPlan* __restrict__ plan, const float* __restrict__ down_out, float* __restrict__ gpu_moe) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2048) return;
    int n = plan->n; float s = 0.f;
    for (int i = 0; i < n; ++i) s += down_out[i * 2048 + j];
    gpu_moe[j] = s;
}

// ---------------- batched hot-expert prefill kernels ----------------
__global__ void k_b_hot_quant(const float* __restrict__ X, uint8_t* __restrict__ out, int T) {
    int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* x = X + (size_t)t * 2048 + w * 256;
    uint8_t* q = out + ((size_t)t * 8 + w) * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { vals[k] = x[lane * 8 + k]; amax = fmaxf(amax, fabsf(vals[k])); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int8_t* qs = reinterpret_cast<int8_t*>(q);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int v = __float2int_rn(vals[k] * id); v = max(-127, min(127, v));
        qs[lane * 8 + k] = (int8_t)v; s += v;
    }
    float* bs16 = reinterpret_cast<float*>(q + 260);
    float* bs32 = reinterpret_cast<float*>(q + 324);
    int pair = s + __shfl_xor_sync(0xffffffffu, s, 1);
    if ((lane & 1) == 0) bs16[lane >> 1] = (float)pair;
    int quad = pair + __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((lane & 3) == 0) bs32[lane >> 2] = (float)quad;
    if (lane == 0) *reinterpret_cast<float*>(q + 256) = d;
}
__global__ void k_hotb_gateup(const HotBItem* __restrict__ items, const uint8_t* __restrict__ cache, size_t slot_bytes,
                              const uint8_t* __restrict__ xq_all, float* __restrict__ gate_out, float* __restrict__ up_out) {
    int i = blockIdx.y, z = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    HotBItem it = items[i];
    const uint8_t* w = cache + (size_t)it.slot * slot_bytes + (z ? HOT_UP_OFF : 0);
    const uint8_t* xq = xq_all + (size_t)it.tok * 8 * 384;
    float v = q4k_row_dot(w + (size_t)row * (8 * 144), xq, 2048);
    if (lane == 0) (z ? up_out : gate_out)[(size_t)i * 768 + row] = v;
}
__global__ void k_hotb_swiglu(int n_items, float* __restrict__ gate, const float* __restrict__ up) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_items * 768) return;
    float g = gate[j];
    gate[j] = (g / (1.0f + __expf(-g))) * up[j];
}
__global__ void k_hotb_quantize(int n_items, const float* __restrict__ h, uint8_t* __restrict__ xq_out) {
    int i = blockIdx.x;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float* x = h + (size_t)i * 768 + w * 256;
    uint8_t* q = xq_out + (size_t)i * 3 * 384 + w * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { vals[k] = x[lane * 8 + k]; amax = fmaxf(amax, fabsf(vals[k])); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f; float id = d > 0.f ? 1.0f / d : 0.f;
    int8_t* qs = reinterpret_cast<int8_t*>(q);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int v = __float2int_rn(vals[k] * id); v = max(-127, min(127, v));
        qs[lane * 8 + k] = (int8_t)v; s += v;
    }
    float* bs16 = reinterpret_cast<float*>(q + 260);
    float* bs32 = reinterpret_cast<float*>(q + 324);
    int pair = s + __shfl_xor_sync(0xffffffffu, s, 1);
    if ((lane & 1) == 0) bs16[lane >> 1] = (float)pair;
    int quad = pair + __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((lane & 3) == 0) bs32[lane >> 2] = (float)quad;
    if (lane == 0) *reinterpret_cast<float*>(q + 256) = d;
}
template <int Q6K>
__global__ void k_hotb_down(const HotBItem* __restrict__ items, const uint8_t* __restrict__ cache, size_t slot_bytes,
                            const uint8_t* __restrict__ xq_h, float* __restrict__ down_out) {
    int i = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    HotBItem it = items[i];
    const uint8_t* w = cache + (size_t)it.slot * slot_bytes + HOT_DOWN_OFF;
    const uint8_t* xq = xq_h + (size_t)i * 3 * 384;
    float v = Q6K ? q6k_row_dot(w + (size_t)row * (3 * 210), xq, 768) : q4k_row_dot(w + (size_t)row * (3 * 144), xq, 768);
    if (lane == 0) down_out[(size_t)i * 2048 + row] = it.weight * v;
}
__global__ void k_hotb_sum(const int* __restrict__ toff, const float* __restrict__ down_out, float* __restrict__ hot_moe, int T) {
    int t = blockIdx.x;
    int i0 = toff[t], i1 = toff[t + 1];
    for (int j = threadIdx.x; j < 2048; j += blockDim.x) {
        float s = 0.f;
        for (int i = i0; i < i1; ++i) s += down_out[(size_t)i * 2048 + j];
        hot_moe[(size_t)t * 2048 + j] = s;
    }
}

extern "C" {
void gpu_gemv_half(const void* W, const float* x, float* y, int N, int K, cudaStream_t s) {
    int warps = 8, blocks = (N + warps * 4 - 1) / (warps * 4);
    k_gemv_half<<<blocks, warps * 32, 0, s>>>((const __half*)W, x, y, N, K);
}
void gpu_gemv_f32(const float* W, const float* x, float* y, int N, int K, cudaStream_t s) {
    int warps = 8, blocks = (N + warps - 1) / warps;
    k_gemv_f32<<<blocks, warps * 32, 0, s>>>(W, x, y, N, K);
}
void gpu_rmsnorm(const float* x, const float* w, float* y, int n, float eps, cudaStream_t s) {
    k_rmsnorm<<<1, 256, 0, s>>>(x, w, y, n, eps);
}
void gpu_rmsnorm_heads(const float* x, const float* w, float* y, int n_heads, int head_dim, float eps, cudaStream_t s) {
    k_rmsnorm_heads<<<n_heads, head_dim, 0, s>>>(x, w, y, head_dim, eps);
}
void gpu_rope(float* q, float* k, const float* inv_freq, const int* d_pos_seq, int n_qh, int n_kvh, int head_dim, cudaStream_t s) {
    int total = (n_qh + n_kvh) * (head_dim / 2);
    k_rope<<<(total + 255) / 256, 256, 0, s>>>(q, k, inv_freq, d_pos_seq, n_qh, n_kvh, head_dim);
}
void gpu_kv_store(void* kcache, void* vcache, const float* k, const float* v, const int* d_pos_seq, int n_kv, int head_dim, int max_ctx, cudaStream_t s) {
    int total = n_kv * head_dim;
    k_kv_store<<<(total + 255) / 256, 256, 0, s>>>((__half*)kcache, (__half*)vcache, k, v, d_pos_seq, n_kv, head_dim, max_ctx);
}
void gpu_prepare() {
    cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(k_b_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
}
void gpu_attention(const float* q, const void* kcache, const void* vcache, float* out, const int* d_pos_seq, int n_qh, int n_kv, int head_dim, int max_ctx, float scale, cudaStream_t s) {
    size_t shmem = (size_t)(head_dim + max_ctx) * sizeof(float);
    k_attention<<<n_qh, head_dim, shmem, s>>>(q, (const __half*)kcache, (const __half*)vcache, out, d_pos_seq, n_qh, n_kv, head_dim, max_ctx, scale);
}
void gpu_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s) {
    k_swiglu<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}
void gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t s) {
    k_add_inplace<<<(n + 255) / 256, 256, 0, s>>>(dst, src, n);
}
void gpu_add3_inplace(float* dst, const float* a, const float* b, int n, cudaStream_t s) {
    k_add3_inplace<<<(n + 255) / 256, 256, 0, s>>>(dst, a, b, n);
}

void gpu_qknorm_rope_kv(float* q, float* k, const float* v, const float* qnorm, const float* knorm, const float* inv_freq, const int* d_pos_seq, void* kcache, void* vcache, int n_qh, int n_kv, int hd, int max_ctx, float eps, cudaStream_t s) {
    k_qknorm_rope_kv<<<n_qh + n_kv, hd, 0, s>>>(q, k, v, qnorm, knorm, inv_freq, d_pos_seq, (__half*)kcache, (__half*)vcache, n_qh, n_kv, hd, max_ctx, eps);
}
void gpu_add_rmsnorm(float* hidden, const float* add, const float* w, float* out, int n, float eps, cudaStream_t s) {
    k_add_rmsnorm<<<1, 256, 0, s>>>(hidden, add, w, out, n, eps);
}
void gpu_add_moe_shared_rmsnorm(float* hidden, const float* moe, const float* sh, const float* moe_gpu, const float* w, float* normed, int n, float eps, int do_norm, cudaStream_t s) {
    k_add_moe_shared_rmsnorm<<<1, 256, 0, s>>>(hidden, moe, sh, moe_gpu, w, normed, n, eps, do_norm);
}
void gpu_wait_ready(const int* target_map, const int* ready_map, cudaStream_t s) {
    k_wait_ready<<<1, 1, 0, s>>>(target_map, ready_map);
}
void gpu_copy_router_signal(const float* router, const float* x, float* router_host_map, float* x_host_map, int* flag_map, int n_router, int n_embd, cudaStream_t s) {
    k_copy_router_signal<<<1, 256, 0, s>>>(router, x, router_host_map, x_host_map, flag_map, n_router, n_embd);
}
void gpu_swiglu_split(const float* gu, float* out, int n, cudaStream_t s) {
    k_swiglu_split<<<(n + 255) / 256, 256, 0, s>>>(gu, out, n);
}


void gpu_quant_x8(const float* x, void* d_x8, int K, cudaStream_t s) {
    k_quant_x8<<<K >> 5, 32, 0, s>>>(x, (uint8_t*)d_x8, K);
}
void gpu_gemv_q8i(const void* W, const void* d_x8, float* y, int N, int K, cudaStream_t s) {
    int blocks = (N + 7) / 8;
    k_gemv_q8i<<<blocks, 256, 0, s>>>((const uint8_t*)W, (const uint8_t*)d_x8, y, N, K);
}
void gpu_hot_stage(const void* d_plan, const void* d_cache, size_t slot_bytes, const void* d_xq_in, void* d_xq_h, float* gate, float* up, float* h, float* down_out, float* gpu_moe, int down_type, cudaStream_t s) {
    const HotPlan* plan = (const HotPlan*)d_plan;
    k_hot_gateup<<<dim3(96, 8, 2), 256, 0, s>>>(plan, (const uint8_t*)d_cache, slot_bytes, (const uint8_t*)d_xq_in, gate, up);
    k_hot_swiglu<<<dim3(3, 8), 256, 0, s>>>(plan, gate, up, h);
    k_hot_quantize<<<8, 96, 0, s>>>(plan, h, (uint8_t*)d_xq_h);
    if (down_type == 14) k_hot_down<1><<<dim3(256, 8), 256, 0, s>>>(plan, (const uint8_t*)d_cache, slot_bytes, (const uint8_t*)d_xq_h, down_out);
    else k_hot_down<0><<<dim3(256, 8), 256, 0, s>>>(plan, (const uint8_t*)d_cache, slot_bytes, (const uint8_t*)d_xq_h, down_out);
    k_hot_sum<<<8, 256, 0, s>>>(plan, down_out, gpu_moe);
}


void gpu_b_rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t s) {
    k_b_rmsnorm<<<T, 256, 0, s>>>(x, w, y, T, n, eps);
}
void gpu_b_add_rmsnorm(const float* hidden, const float* add, const float* w, float* out, int T, int n, float eps, cudaStream_t s) {
    k_b_add_rmsnorm<<<T, 256, 0, s>>>(const_cast<float*>(hidden), add, w, out, T, n, eps);
}
void gpu_b_gemm_half(const void* W, const float* X, float* Y, int T, int N, int K, cudaStream_t s) {
    if (T <= 32) k_b_gemm_tiled<0, 32><<<dim3((N + 63) / 64, 1), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
    else if (T <= 64) k_b_gemm_tiled<0, 64><<<dim3((N + 63) / 64, 1), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
    else k_b_gemm_tiled<0, 128><<<dim3((N + 63) / 64, (T + 127) / 128), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
}
void gpu_b_gemm_q8i(const void* W, const float* X, float* Y, int T, int N, int K, cudaStream_t s) {
    if (T <= 32) k_b_gemm_tiled<1, 32><<<dim3((N + 63) / 64, 1), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
    else if (T <= 64) k_b_gemm_tiled<1, 64><<<dim3((N + 63) / 64, 1), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
    else k_b_gemm_tiled<1, 128><<<dim3((N + 63) / 64, (T + 127) / 128), 256, 0, s>>>((const uint8_t*)W, X, Y, T, N, K);
}
void gpu_b_qknorm_rope_kv(float* qkv, const float* qnorm, const float* knorm, const float* inv_freq, void* kcache, void* vcache, int T, int pos0, int max_ctx, float eps, cudaStream_t s) {
    k_b_qknorm_rope_kv<<<dim3(40, T), 128, 0, s>>>(qkv, qnorm, knorm, inv_freq, (__half*)kcache, (__half*)vcache, T, pos0, max_ctx, eps);
}
void gpu_b_attention(const float* qkv, const void* kcache, const void* vcache, float* out, int T, int pos0, int max_ctx, float scale, cudaStream_t s) {
    size_t shmem = (size_t)(128 + max_ctx) * sizeof(float);
    k_b_attention<<<dim3(32, T), 128, shmem, s>>>(qkv, (const __half*)kcache, (const __half*)vcache, out, T, pos0, max_ctx, scale);
}
void gpu_b_router(const float* W, const float* X, float* Y, int T, int K, int N, cudaStream_t s) {
    k_b_router<<<T, 128, 0, s>>>(W, X, Y, T, K, N);
}
void gpu_b_finish(float* hidden, const float* moe, const float* hot_moe, const float* sh, const float* w, float* normed, int T, int n, float eps, int do_norm, cudaStream_t s) {
    k_b_finish<<<T, 256, 0, s>>>(hidden, moe, hot_moe, sh, w, normed, T, n, eps, do_norm);
}
void gpu_b_swiglu(const float* gu, float* out, int T, int n, cudaStream_t s) {
    k_b_swiglu<<<T, 256, 0, s>>>(gu, out, T, n);
}
void gpu_b_hot_prefill(const void* items, int n_items, const void* cache, size_t slot_bytes, const float* ffn_x, void* xq, void* xq_h,
                       float* gate, float* up, float* down_out, const int* toff, float* hot_moe, int T, int down_type, cudaStream_t s) {
    if (n_items <= 0) return;
    k_b_hot_quant<<<T, 256, 0, s>>>(ffn_x, (uint8_t*)xq, T);
    k_hotb_gateup<<<dim3(96, n_items, 2), 256, 0, s>>>((const HotBItem*)items, (const uint8_t*)cache, slot_bytes, (const uint8_t*)xq, gate, up);
    int sw = n_items * 768;
    k_hotb_swiglu<<<(sw + 255) / 256, 256, 0, s>>>(n_items, gate, up);
    k_hotb_quantize<<<n_items, 96, 0, s>>>(n_items, gate, (uint8_t*)xq_h);
    if (down_type == 14) k_hotb_down<1><<<dim3(256, n_items), 256, 0, s>>>((const HotBItem*)items, (const uint8_t*)cache, slot_bytes, (const uint8_t*)xq_h, down_out);
    else k_hotb_down<0><<<dim3(256, n_items), 256, 0, s>>>((const HotBItem*)items, (const uint8_t*)cache, slot_bytes, (const uint8_t*)xq_h, down_out);
    k_hotb_sum<<<T, 256, 0, s>>>(toff, down_out, hot_moe, T);
}

}
