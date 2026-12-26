#include "gpu_qwen4.h"
#include <cuda_fp16.h>
#include "gpu_qwen4.h"
#include <cstdio>
#define Q4CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float sigf(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void k_q4_group_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xs = x + (size_t)s * n; float* ys = y + (size_t)s * n; const float* ws = w + (size_t)s * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = xs[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) ys[i] = xs[i] * inv * ws[i];
}

__global__ void k_q4_hc_prep(const float* __restrict__ lo_inj, float* __restrict__ lo, float* __restrict__ inj_w, int lr, int hc, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < lr) { float v = lo_inj[i] * inv_hc; lo[i] = v / (1.f + expf(-v)); }
    if (i < hc) { float v = lo_inj[lr + i] * inv_hc; inj_w[i] = 2.f / (1.f + expf(-v)); }
}

__global__ void k_q4_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int streams, int n, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float acc = 0.f;
    for (int s = 0; s < streams; ++s) acc += xn[(size_t)s * n + i] * sigf(gate[(size_t)s * n + i]);
    mixed[i] = acc * inv_hc;
}

__global__ void k_q4_hc_combine(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ w, int streams, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; int total = streams * n; if (idx >= total) return;
    int s = idx / n, i = idx - s * n;
    res[idx] += out[i] * w[s];
}

__global__ void k_q4_hc_combine_norm_quant(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ iw,
                                                 const float* __restrict__ normw, float* __restrict__ y, uint8_t* __restrict__ xq, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int sb = s * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = res[sb + i] + out[i] * iw[s];
        res[sb + i] = v; ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[sb + i] = res[sb + i] * inv * normw[sb + i];
    __syncthreads();
    int nblk = n >> 5;
    for (int b = wid; b < nblk; b += 8) {
        float v = y[sb + b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
        int q = __float2int_rn(v * id); q = max(-127, min(127, q));
        uint8_t* blk = xq + (size_t)(s * nblk + b) * 36;
        if (lane == 0) *reinterpret_cast<float*>(blk) = d;
        blk[4 + lane] = (uint8_t)(int8_t)q;
    }
}
__global__ void k_q4_add_shared_hc_norm_quant(float* __restrict__ res, const float* __restrict__ moe_cpu, const float* __restrict__ hot_moe,
                                              const float* __restrict__ sh_out, const float* __restrict__ sg_ptr, const float* __restrict__ iw,
                                              const float* __restrict__ normw, float* __restrict__ y, uint8_t* __restrict__ xq, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int sb = s * n;
    float sg = sg_ptr[0];
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        float ffn = moe_cpu[i] + hot_moe[i] + sh_out[i] * sg;
        float v = res[sb + i] + ffn * iw[s];
        res[sb + i] = v; ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[sb + i] = res[sb + i] * inv * normw[sb + i];
    __syncthreads();
    int nblk = n >> 5;
    for (int b = wid; b < nblk; b += 8) {
        float v = y[sb + b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
        int q = __float2int_rn(v * id); q = max(-127, min(127, q));
        uint8_t* blk = xq + (size_t)(s * nblk + b) * 36;
        if (lane == 0) *reinterpret_cast<float*>(blk) = d;
        blk[4 + lane] = (uint8_t)(int8_t)q;
    }
}
__global__ void k_q4_shared_swiglu_quant(const float* __restrict__ gu, uint8_t* __restrict__ xq, int n) {
    int wid = (blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nblk = n >> 5;
    for (int b = wid; b < nblk; b += gridDim.x * 8) {
        int i = b * 32 + lane;
        float g = gu[i];
        float h = (g / (1.f + __expf(-g))) * gu[n + i];
        float amax = fabsf(h);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
        int q = __float2int_rn(h * id); q = max(-127, min(127, q));
        uint8_t* blk = xq + (size_t)b * 36;
        if (lane == 0) *reinterpret_cast<float*>(blk) = d;
        blk[4 + lane] = (uint8_t)(int8_t)q;
    }
}

__global__ void k_q4_add_shared_hc_norm_quant_gate(float* __restrict__ res, const float* __restrict__ moe_cpu, const float* __restrict__ hot_moe,
                                                   const float* __restrict__ sh_out, const float* __restrict__ gate_w, const float* __restrict__ pre_x,
                                                   const float* __restrict__ iw, const float* __restrict__ normw, float* __restrict__ y, uint8_t* __restrict__ xq,
                                                   int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int sb = s * n;
    float dot = 0.f;
    for (int i = tid; i < n; i += blockDim.x) dot += gate_w[i] * pre_x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) red[wid] = dot;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    float sg = 1.f / (1.f + expf(-tot));
    __syncthreads();
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        float ffn = moe_cpu[i] + hot_moe[i] + sh_out[i] * sg;
        float v = res[sb + i] + ffn * iw[s];
        res[sb + i] = v; ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[sb + i] = res[sb + i] * inv * normw[sb + i];
    __syncthreads();
    int nblk = n >> 5;
    for (int b = wid; b < nblk; b += 8) {
        float v = y[sb + b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
        int q = __float2int_rn(v * id); q = max(-127, min(127, q));
        uint8_t* blk = xq + (size_t)(s * nblk + b) * 36;
        if (lane == 0) *reinterpret_cast<float*>(blk) = d;
        blk[4 + lane] = (uint8_t)(int8_t)q;
    }
}
__global__ void k_q4_gemv_hc_up_from_f32(const uint8_t* __restrict__ W, const float* __restrict__ lo, float* __restrict__ y, int N) {
    __shared__ uint8_t sxq[8 * 36];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float v = lo[wid * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
    int q = __float2int_rn(v * id); q = max(-127, min(127, q));
    uint8_t* sblk = sxq + wid * 36;
    if (lane == 0) *reinterpret_cast<float*>(sblk) = d;
    sblk[4 + lane] = (uint8_t)(int8_t)q;
    __syncthreads();
    int sub = lane & 7, rslot = lane >> 3;
    int row = (blockIdx.x * 8 + wid) * 4 + rslot;
    if (row >= N) return;
    const uint8_t* wb = W + ((size_t)row * 8 + sub) * 36;
    const uint8_t* xb = sxq + sub * 36;
    const uint32_t* wq = reinterpret_cast<const uint32_t*>(wb + 4);
    const uint32_t* xq4 = reinterpret_cast<const uint32_t*>(xb + 4);
    int acc = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc = __dp4a((int)wq[k], (int)xq4[k], acc);
    float total = (*reinterpret_cast<const float*>(wb)) * (*reinterpret_cast<const float*>(xb)) * (float)acc;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off, 8);
    if ((lane & 7) == 0) y[row] = total;
}

__global__ void k_q4_silu_inv(const float* __restrict__ in, float* __restrict__ out, int n, float inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float v = in[i] * inv; out[i] = v / (1.f + expf(-v));
}

__global__ void k_q4_gdn_conv(const float* __restrict__ xin, float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= C) return;
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c], x = xin[c];
    float acc = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    state[c] = h1; state[C + c] = h2; state[2 * C + c] = x;
    out[c] = acc / (1.f + expf(-acc));
}

__global__ void k_q4_gdn_norm_qk(const float* __restrict__ convout, float* __restrict__ qn, float* __restrict__ kn, int key_dim, float eps) {
    __shared__ float redq[4], redk[4];
    int kh = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float q = convout[kh * 128 + tid], k = convout[key_dim + kh * 128 + tid];
    float sq = q * q, sk = k * k;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_down_sync(0xffffffffu, sq, off); sk += __shfl_down_sync(0xffffffffu, sk, off); }
    if (lane == 0) { redq[wid] = sq; redk[wid] = sk; }
    __syncthreads();
    float tq = redq[0] + redq[1] + redq[2] + redq[3], tk = redk[0] + redk[1] + redk[2] + redk[3];
    float iq = rsqrtf(tq + eps), ik = rsqrtf(tk + eps);
    qn[kh * 128 + tid] = q * iq * 0.08838834764831845f;
    kn[kh * 128 + tid] = k * ik;
}

__global__ void k_q4_gdn_gates(const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ beta, float* __restrict__ decay, int n_vh) {
    int h = blockIdx.x * blockDim.x + threadIdx.x; if (h >= n_vh) return;
    float b = ba[h]; float a = ba[n_vh + h] + dt_bias[h];
    float sp = a > 20.f ? a : log1pf(expf(a));
    beta[h] = 1.f / (1.f + expf(-b));
    decay[h] = expf(ssm_a[h] * sp);
}

__global__ void k_q4_gdn_step(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ ba,
                              const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ state, float* __restrict__ out, int n_kh, int n_vh, int hd) {
    __shared__ float sk[128], sq[128], Ssh[128 * 32], kvpart[4][32], opart[4][32];
    int node = blockIdx.x;
    int h = node >> 2;
    int col0 = (node & 3) << 5;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int vcol = col0 + lane;
    int kh = h % n_kh;
    for (int j = tid; j < hd; j += blockDim.x) { sk[j] = kn[kh * hd + j]; sq[j] = qn[kh * hd + j]; }
    float b = ba[h]; float a = ba[n_vh + h] + dt_bias[h];
    float sp = a > 20.f ? a : log1pf(expf(a));
    float bt = 1.f / (1.f + expf(-b));
    float dec = expf(ssm_a[h] * sp);
    float* S = state + (size_t)h * hd * hd;
    for (int idx = tid; idx < hd * 32; idx += blockDim.x) {
        int k = idx >> 5, l = idx & 31;
        Ssh[idx] = S[k * hd + col0 + l];
    }
    __syncthreads();
    int k0 = warp << 5, k1 = k0 + 32;
    float kv = 0.f;
    for (int kk = k0; kk < k1; ++kk) {
        float s = Ssh[kk * 32 + lane] * dec;
        Ssh[kk * 32 + lane] = s;
        kv = fmaf(s, sk[kk], kv);
    }
    kvpart[warp][lane] = kv;
    __syncthreads();
    float total = (kvpart[0][lane] + kvpart[1][lane]) + (kvpart[2][lane] + kvpart[3][lane]);
    float delta = (v[h * hd + vcol] - total) * bt;
    float o = 0.f;
    for (int kk = k0; kk < k1; ++kk) {
        float s = fmaf(sk[kk], delta, Ssh[kk * 32 + lane]);
        Ssh[kk * 32 + lane] = s;
        o = fmaf(s, sq[kk], o);
    }
    opart[warp][lane] = o;
    __syncthreads();
    if (warp == 0) out[h * hd + vcol] = (opart[0][lane] + opart[1][lane]) + (opart[2][lane] + opart[3][lane]);
    __syncthreads();
    for (int idx = tid; idx < hd * 32; idx += blockDim.x) {
        int k = idx >> 5, l = idx & 31;
        S[k * hd + col0 + l] = Ssh[idx];
    }
}

__global__ void k_q4_gdn_conv_norm(const float* __restrict__ xin, float* __restrict__ state, const float* __restrict__ w,
                                   float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vout, float eps) {
    __shared__ float red[4];
    int blk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int C = 8192;
    int c = blk * 128 + tid;
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c], x = xin[c];
    float acc = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    state[c] = h1; state[C + c] = h2; state[2 * C + c] = x;
    float y = acc / (1.f + expf(-acc));
    if (blk >= 32) { vout[(blk - 32) * 128 + tid] = y; return; }
    float ss = y * y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + eps);
    if (blk < 16) qn[blk * 128 + tid] = y * inv * 0.08838834764831845f;
    else kn[(blk - 16) * 128 + tid] = y * inv;
}

__global__ void k_q4_gdn_norm_gated_quant(const float* __restrict__ out_f32, const float* __restrict__ z, const float* __restrict__ nw,
                                          uint8_t* __restrict__ xq, int n_vh, int hd, float eps) {
    __shared__ float red[4];
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float o = out_f32[h * hd + tid];
    float ss = o * o;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    float g = 1.f / (1.f + expf(-z[h * hd + tid]));
    float core = o * inv * nw[tid] * g;
    float amax = fabsf(core);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
    int q = __float2int_rn(core * id); q = max(-127, min(127, q));
    uint8_t* qb = xq + (size_t)(h * 4 + wid) * 36;
    if (lane == 0) *reinterpret_cast<float*>(qb) = d;
    qb[4 + lane] = (uint8_t)(int8_t)q;
}

__global__ void k_q4_gdn_norm_gated(const float* __restrict__ out_f32, const float* __restrict__ z, const float* __restrict__ nw, float* __restrict__ core, int n_vh, int hd, float eps) {
    __shared__ float red[4];
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* o = out_f32 + h * hd;
    float ss = o[tid] * o[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    float g = 1.f / (1.f + expf(-z[h * hd + tid]));
    core[h * hd + tid] = o[tid] * inv * nw[tid] * g;
}

__global__ void k_q4_attn_prep(const float* __restrict__ qgate, const float* __restrict__ kraw, const float* __restrict__ vraw,
    const float* __restrict__ qnorm, const float* __restrict__ knorm, const float* __restrict__ inv_freq,
    const int* __restrict__ d_pos, __half* __restrict__ kc, __half* __restrict__ vc, float* __restrict__ q_out, int max_ctx, float eps) {
    __shared__ float buf[256];
    int pos = *d_pos;
    __shared__ float red[8];
    int hb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (hb >= 18) {
        int kh = hb - 18;
        vc[((size_t)kh * max_ctx + pos) * 256 + tid] = __float2half(vraw[kh * 256 + tid]);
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
    else kc[((size_t)h * max_ctx + pos) * 256 + tid] = __float2half(buf[tid]);
}

__global__ void k_q4_idx_prep(const float* __restrict__ iq_in, const float* __restrict__ ik_in, const float* __restrict__ iqnorm, const float* __restrict__ inv_freq,
    const int* __restrict__ d_pos, float* __restrict__ raw_cache, float* __restrict__ iq_out, float eps) {
    __shared__ float buf[128];
    int pos = *d_pos;
    __shared__ float red[4];
    int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (b == 4) { raw_cache[(size_t)(pos & 3) * 128 + tid] = ik_in[tid]; return; }
    const float* src = iq_in + b * 128;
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
        float ang = (float)pos * inv_freq[tid]; float s, c; __sincosf(ang, &s, &c);
        buf[tid] = x0 * c - x1 * s; buf[tid + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    iq_out[b * 128 + tid] = buf[tid];
}

__global__ void k_q4_idx_pool(const float* __restrict__ raw_cache, const float* __restrict__ iknorm, const float* __restrict__ inv_freq,
    float* __restrict__ pooled, float eps, const int* __restrict__ d_pos) {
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
    pooled[(size_t)group * 128 + tid] = buf[tid];
}

__device__ __forceinline__ uint32_t q4_idx_key(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void k_q4_idx_score(const float* __restrict__ iq_out, const float* __restrict__ pooled, const int* __restrict__ d_pos, float* __restrict__ scores) {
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
__device__ __forceinline__ bool q4_idx_better(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}
__global__ void k_q4_idx_select_radix(const float* __restrict__ scores, int top_k_groups,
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
            uint32_t k = q4_idx_key(scores[g]);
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
        uint32_t k = q4_idx_key(scores[g]);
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
            if (q4_idx_key(scores[g]) == thr) {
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
                    bool bi = q4_idx_better(ssc[i], sid[i], ssc[ixj], sid[ixj]);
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

// ---- Multi-block 8-bit radix top-k (exact same selection/sort semantics as k_q4_idx_select_radix) ----
struct Q4IdxSelState {
    uint32_t prefix;
    int rem, kk;
    uint32_t thr;
    int n_gt, wr_gt;
    int blk_cnt[64], blk_base[64], blk_take[64];
};
__global__ void k_q4_idx_sel_init(Q4IdxSelState* st, uint32_t* hist, const int* d_pos, int top_k_groups) {
    int tid = threadIdx.x;
    hist[tid] = 0u;
    if (tid == 0) {
        int pos = *d_pos;
        int n_completed = (pos + 1) >> 2;
        int kk = n_completed < top_k_groups ? n_completed : top_k_groups;
        if (kk < 0) kk = 0;
        st->prefix = 0u; st->rem = kk; st->kk = kk; st->thr = 0u; st->n_gt = 0; st->wr_gt = 0;
    }
}
__global__ void k_q4_idx_hist(const float* __restrict__ scores, const int* __restrict__ d_pos, const Q4IdxSelState* __restrict__ st,
                              uint32_t* __restrict__ hist, int pass) {
    if (st->kk <= 0) return;
    __shared__ uint32_t sh[256];
    int tid = threadIdx.x;
    sh[tid] = 0u;
    __syncthreads();
    int n_completed = (*d_pos + 1) >> 2;
    int shift = 24 - 8 * pass;
    uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
    uint32_t prefix = st->prefix;
    int stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + tid; g < n_completed; g += stride) {
        uint32_t k = q4_idx_key(scores[g]);
        if ((k & mask) == prefix) atomicAdd(&sh[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&hist[tid], sh[tid]);
}
__global__ void k_q4_idx_hist_scan(Q4IdxSelState* st, uint32_t* hist, int pass) {
    __shared__ uint32_t sh[256];
    int tid = threadIdx.x;
    sh[tid] = hist[tid];
    __syncthreads();
    hist[tid] = 0u;
    if (st->kk <= 0) return;
    if (tid == 0) {
        int rem = st->rem;
        int b = 255, cum = 0;
        for (; b >= 0; --b) { int cnt = (int)sh[b]; if (cum + cnt >= rem) break; cum += cnt; }
        if (b < 0) b = 0;
        int shift = 24 - 8 * pass;
        uint32_t prefix = st->prefix | ((uint32_t)b << shift);
        int nrem = rem - cum; if (nrem < 1) nrem = 1;
        st->prefix = prefix; st->rem = nrem;
        if (pass == 3) { st->thr = prefix; st->n_gt = st->kk - nrem; st->wr_gt = 0; }
    }
}
__global__ void k_q4_idx_collect_gt(const float* __restrict__ scores, const int* __restrict__ d_pos, Q4IdxSelState* st,
                                    float* __restrict__ tsc, int* __restrict__ tid_out) {
    if (st->kk <= 0) return;
    int n_completed = (*d_pos + 1) >> 2;
    uint32_t thr = st->thr;
    int stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < n_completed; g += stride) {
        if (q4_idx_key(scores[g]) > thr) {
            int idx = atomicAdd(&st->wr_gt, 1);
            if (idx < 512) { tsc[idx] = scores[g]; tid_out[idx] = g; }
        }
    }
}
__global__ void k_q4_idx_tie_count(const float* __restrict__ scores, const int* __restrict__ d_pos, Q4IdxSelState* st) {
    if (st->kk <= 0) return;
    __shared__ int cnt;
    int tid = threadIdx.x;
    if (tid == 0) cnt = 0;
    __syncthreads();
    int n_completed = (*d_pos + 1) >> 2;
    int b = blockIdx.x;
    int chunk = (n_completed + 63) / 64; if (chunk < 1) chunk = 1;
    int s = b * chunk, e = s + chunk; if (e > n_completed) e = n_completed;
    uint32_t thr = st->thr;
    for (int g = s + tid; g < e; g += blockDim.x) if (q4_idx_key(scores[g]) == thr) atomicAdd(&cnt, 1);
    __syncthreads();
    if (tid == 0) st->blk_cnt[b] = cnt;
}
__global__ void k_q4_idx_tie_scan(Q4IdxSelState* st) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || st->kk <= 0) return;
    int prefix = 0, rem = st->rem;
    for (int b = 0; b < 64; ++b) {
        int c = st->blk_cnt[b];
        int take = rem > c ? c : rem;
        st->blk_base[b] = prefix; st->blk_take[b] = take;
        prefix += c; rem -= take; if (rem < 0) rem = 0;
    }
}
__global__ void k_q4_idx_collect_ties(const float* __restrict__ scores, const int* __restrict__ d_pos, const Q4IdxSelState* __restrict__ st,
                                      float* __restrict__ tsc, int* __restrict__ tid_out) {
    if (st->kk <= 0 || threadIdx.x != 0) return;
    int b = blockIdx.x;
    int need = st->blk_take[b]; if (need <= 0) return;
    int n_completed = (*d_pos + 1) >> 2;
    int chunk = (n_completed + 63) / 64; if (chunk < 1) chunk = 1;
    int s = b * chunk, e = s + chunk; if (e > n_completed) e = n_completed;
    uint32_t thr = st->thr;
    int base = st->n_gt + st->blk_base[b];
    int cnt = 0;
    for (int g = s; g < e && cnt < need; ++g) if (q4_idx_key(scores[g]) == thr) {
        if (base + cnt < 512) { tsc[base + cnt] = scores[g]; tid_out[base + cnt] = g; }
        ++cnt;
    }
}
__global__ void k_q4_idx_sort_finalize(const float* __restrict__ tsc, const int* __restrict__ tin, int* __restrict__ sel_out,
                                       int* __restrict__ n_sel_out, const int* __restrict__ d_pos, int top_k_groups) {
    __shared__ float ssc[512];
    __shared__ int sid[512];
    int tid = threadIdx.x, nthreads = blockDim.x;
    int pos = *d_pos;
    int n_completed = (pos + 1) >> 2;
    int kk = n_completed < top_k_groups ? n_completed : top_k_groups;
    if (kk < 0) kk = 0;
    if (kk > 0) {
        int P = 1; while (P < kk) P <<= 1;
        for (int i = tid; i < P; i += nthreads) {
            if (i < kk) { ssc[i] = tsc[i]; sid[i] = tin[i]; }
            else { ssc[i] = -1e30f; sid[i] = 0x7fffffff; }
        }
        __syncthreads();
        for (int k = 2; k <= P; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < P; i += nthreads) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool bi = q4_idx_better(ssc[i], sid[i], ssc[ixj], sid[ixj]);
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
    }
    int tail_start = n_completed << 2;
    int tail_end = pos + 1;
    int tl = tail_end - tail_start; if (tl < 0) tl = 0;
    for (int i = tid; i < tl; i += nthreads) sel_out[kk * 4 + i] = tail_start + i;
    if (tid == 0) *n_sel_out = kk * 4 + tl;
}

// ---- Host-KV QSA via compact VRAM staging (each K/V row crosses PCIe exactly once) ----
// Selected K/V rows (2 KV heads, up to 2051 positions) are gathered into a contiguous 2 MiB FP16 staging
// buffer per tensor with many warps in flight (optimal streaming over PCIe). Attention itself then runs
// from VRAM with the exact arithmetic order of k_q4_attn_qsa, so results are bitwise identical.
#define Q4_QSA_MAX_SEL 2064
__global__ void k_q4_qsa_gather(const int* __restrict__ sel_idx, const int* __restrict__ n_sel_dev,
                                const __half* __restrict__ kc, const __half* __restrict__ vc, int max_ctx,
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
        const __half* src = (isv ? vc : kc) + ((size_t)kvh * max_ctx + (size_t)pos) * 256 + lane * 8;
        __half* dst = (isv ? vdst : kdst) + ((size_t)kvh * Q4_QSA_MAX_SEL + (size_t)p) * 256 + lane * 8;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
}
// Phase 1: compact K -> per-head scores (K rows shared across the 8 heads of a kv-head, exact dot order)
__global__ void k_q4_qsa_scores(const float* __restrict__ q_out, const int* __restrict__ n_sel_dev,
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
    const __half* kbase = ksel + (size_t)kvh * Q4_QSA_MAX_SEL * 256;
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
__global__ void k_q4_qsa_softmax(const int* __restrict__ n_sel_dev, float* __restrict__ scores) {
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
// Phase 3: exact sequential V accumulation, one dim per thread, 4 blocks per head (64 blocks total)
__global__ void k_q4_qsa_vsum(const float* __restrict__ qgate, const float* __restrict__ scores, const int* __restrict__ n_sel_dev,
                              const __half* __restrict__ vsel, float* __restrict__ out) {
    int h = blockIdx.x >> 2, q = blockIdx.x & 3, tid = threadIdx.x;
    int n_sel = *n_sel_dev;
    int d = q * 64 + tid;
    int kvh = h >> 3;
    const __half* vb = vsel + (size_t)kvh * Q4_QSA_MAX_SEL * 256;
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
__global__ void k_q4_attn_qsa(const float* __restrict__ q_out, const float* __restrict__ qgate, const int* __restrict__ sel_idx, const int* __restrict__ n_sel_dev,
    const __half* __restrict__ kc, const __half* __restrict__ vc, int max_ctx, float* __restrict__ out) {
    __shared__ float qs[256];
    __shared__ float scores[2060];
    __shared__ float red[8];
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int n_sel = *n_sel_dev;
    if (n_sel <= 0) { out[h * 256 + tid] = 0.f; return; }
    qs[tid] = q_out[h * 256 + tid];
    __syncthreads();
    int kvh = h >> 3;
    const __half* kbase = kc + (size_t)kvh * max_ctx * 256;
    const __half* vbase = vc + (size_t)kvh * max_ctx * 256;
    for (int p = wid; p < n_sel; p += 8) {
        int pos = sel_idx[p];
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
    for (int p = 0; p < n_sel; ++p) acc = fmaf(scores[p], __half2float(vbase[(size_t)sel_idx[p] * 256 + tid]), acc);
    float gate = 1.f / (1.f + __expf(-qgate[h * 512 + 256 + tid]));
    out[h * 256 + tid] = acc * gate;
}

__global__ void k_q4_ple_gate(const float* __restrict__ key_raw, const float* __restrict__ res, const float* __restrict__ norm_key, const float* __restrict__ norm_query,
    const float* __restrict__ val, float* __restrict__ gv, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* kx = key_raw + (size_t)s * n; const float* qx = res + (size_t)s * n;
    const float* wk = norm_key + (size_t)s * n; const float* wq = norm_query + (size_t)s * n;
    float ssk = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float a = kx[i]; ssk += a * a; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssk += __shfl_down_sync(0xffffffffu, ssk, off);
    if (lane == 0) red[wid] = ssk;
    __syncthreads();
    float totk = 0.f; for (int i = 0; i < 8; ++i) totk += red[i];
    __syncthreads();
    float ssq = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float b = qx[i]; ssq += b * b; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xffffffffu, ssq, off);
    if (lane == 0) red[wid] = ssq;
    __syncthreads();
    float totq = 0.f; for (int i = 0; i < 8; ++i) totq += red[i];
    __syncthreads();
    float invk = rsqrtf(totk / (float)n + eps), invq = rsqrtf(totq / (float)n + eps);
    float dot = 0.f;
    for (int i = tid; i < n; i += blockDim.x) dot += (kx[i] * invk * wk[i]) * (qx[i] * invq * wq[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) red[wid] = dot;
    __syncthreads();
    float totd = 0.f; for (int i = 0; i < 8; ++i) totd += red[i];
    float sd = totd * rsqrtf((float)n);
    float mag = sqrtf(fmaxf(fabsf(sd), 1e-6f));
    float sgn = sd > 0.f ? 1.f : (sd < 0.f ? -1.f : 0.f);
    float g = 1.f / (1.f + expf(-(mag * sgn)));
    for (int i = tid; i < n; i += blockDim.x) gv[(size_t)s * n + i] = g * val[i];
}

__global__ void k_q4_ple_conv_add(const float* __restrict__ gv_norm, float* __restrict__ state, const float* __restrict__ w, const float* __restrict__ gv, float* __restrict__ res, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= C) return;
    float acc = state[0 * C + c] * w[c * 4 + 0] + state[3 * C + c] * w[c * 4 + 1] + state[6 * C + c] * w[c * 4 + 2] + gv_norm[c] * w[c * 4 + 3];
    for (int r = 0; r < 8; ++r) state[r * C + c] = state[(r + 1) * C + c];
    state[8 * C + c] = gv_norm[c];
    float out = acc / (1.f + expf(-acc));
    res[c] += gv[c] + out;
}

__global__ void k_q4_add_shared_gate(const float* __restrict__ moe_cpu, const float* __restrict__ hot_moe, const float* __restrict__ sh_out, const float* __restrict__ sg_ptr, float* __restrict__ ffn_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    ffn_out[i] = moe_cpu[i] + hot_moe[i] + sh_out[i] * sg_ptr[0];
}


__global__ void k_q4_dot_sigmoid(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int n) {
    __shared__ float red[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float s = 0.f;
    for (int i = tid; i < n; i += blockDim.x) s += w[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[wid] = s;
    __syncthreads();
    if (tid == 0) { float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i]; out[0] = 1.f / (1.f + expf(-tot)); }
}

__global__ void k_q4_signal(const float* __restrict__ cur, const float* __restrict__ router, float* __restrict__ h_cur, float* __restrict__ h_router,
                            int* __restrict__ flag, int n_embd, int n_expert) {
    int tid = threadIdx.x;
    for (int i = tid; i < n_embd; i += blockDim.x) h_cur[i] = cur[i];
    for (int i = tid; i < n_expert; i += blockDim.x) h_router[i] = router[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) { int v = *flag + 1; *flag = v; __threadfence_system(); }
}


// ---------------- GPU hot-expert kernels for Qwen4 MoE ----------------
__device__ __forceinline__ float q4_h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ void q4_sc_dev(const uint8_t* scales, int j, int& sc, int& mc) {
    if (j < 4) { sc = scales[j] & 63; mc = scales[j + 4] & 63; }
    else { sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4); mc = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4); }
}
__device__ __constant__ int8_t Q4_KV[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
__device__ __forceinline__ uint32_t q6k_ld32_even(const uint8_t* p) {
    return (uint32_t)(*reinterpret_cast<const uint16_t*>(p)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p + 2)) << 16);
}
__device__ __forceinline__ uint32_t q6_sub32_bytes(uint32_t q) {
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
// Q4_K x Q8_K: warp-per-row, 32 lanes x 4 qs bytes = full 128B block per load (coalesced)
__device__ __forceinline__ float q4k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int g = lane >> 3;
    int boff = (lane & 7) * 4;
    int j0 = 2 * g, j1 = j0 + 1;
    float total = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 144;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = q4_h2f(*reinterpret_cast<const uint16_t*>(blk));
        float dmin = q4_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        int sc0, mc0, sc1, mc1;
        q4_sc_dev(blk + 4, j0, sc0, mc0);
        q4_sc_dev(blk + 4, j1, sc1, mc1);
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
__device__ __forceinline__ float q5k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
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
        float d = q4_h2f(*reinterpret_cast<const uint16_t*>(blk));
        float dmin = q4_h2f(*reinterpret_cast<const uint16_t*>(blk + 2));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        int sc0, mc0, sc1, mc1;
        q4_sc_dev(blk + 4, j0, sc0, mc0);
        q4_sc_dev(blk + 4, j1, sc1, mc1);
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
__device__ __forceinline__ float iq4xs_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
    int lane = threadIdx.x & 31;
    int nblk = K >> 8;
    int lut = (int)Q4_KV[lane & 15];
    int ib = lane >> 2;
    int joff = (lane & 3) * 4;
    float total = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 136;
        const uint8_t* xqb = xq + (size_t)b * 384;
        float d = q4_h2f(*reinterpret_cast<const uint16_t*>(blk));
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
__device__ __forceinline__ float q6k_row_dot_q(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ xq, int K) {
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
        float d = q4_h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        float xd = *reinterpret_cast<const float*>(xqb + 256);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint32_t qla = q6k_ld32_even(blk + h * 64 + l0);
        uint32_t qlb = q6k_ld32_even(blk + h * 64 + 32 + l0);
        uint32_t qh = q6k_ld32_even(blk + 128 + h * 32 + l0);
        uint32_t q1 = (qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
        uint32_t q2 = (qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
        uint32_t q3 = ((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
        uint32_t q4 = ((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
        q1 = q6_sub32_bytes(q1); q2 = q6_sub32_bytes(q2); q3 = q6_sub32_bytes(q3); q4 = q6_sub32_bytes(q4);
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
__device__ __forceinline__ float q4_hot_row_dot(int type, const uint8_t* w, const uint8_t* xq, int K) {
    if (type == 12) return q4k_row_dot_q(w, xq, K);
    if (type == 13) return q5k_row_dot_q(w, xq, K);
    if (type == 14) return q6k_row_dot_q(w, xq, K);
    return iq4xs_row_dot_q(w, xq, K);
}
__global__ void k_q4_hot_quant(const float* __restrict__ x, uint8_t* __restrict__ out, int K) {
    int b = blockIdx.x, lane = threadIdx.x; // one warp per 256 block, blockDim 32
    const float* xb = x + b * 256 + lane * 8;
    uint8_t* q = out + (size_t)b * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { vals[k] = xb[k]; amax = fmaxf(amax, fabsf(vals[k])); }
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
__global__ void k_q4_hot_gateup(const HotPlanQ* __restrict__ plan, const uint8_t* __restrict__ cache,
                                const uint8_t* __restrict__ xq, float* __restrict__ gate_out, float* __restrict__ up_out) {
    int i = blockIdx.y; if (i >= plan->n) return;
    int z = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp; // 0..511
    const uint8_t* w = cache + (size_t)plan->off[i] + (z ? (size_t)plan->gate_bytes : 0);
    int rb = (plan->gate_type == 12) ? 8 * 144 : (plan->gate_type == 13 ? 8 * 176 : 8 * 136);
    float v = q4_hot_row_dot(plan->gate_type, w + (size_t)row * rb, xq, 2048);
    if (lane == 0) (z ? up_out : gate_out)[i * 512 + row] = v;
}
__global__ void k_q4_hot_swiglu(const HotPlanQ* __restrict__ plan, float* __restrict__ gate, const float* __restrict__ up) {
    int i = blockIdx.x; if (i >= plan->n) return;
    int j = threadIdx.x; if (j >= 512) return;
    float g = gate[i * 512 + j];
    gate[i * 512 + j] = (g / (1.f + __expf(-g))) * up[i * 512 + j];
}
__global__ void k_q4_hot_swiglu_quant(const HotPlanQ* __restrict__ plan, const float* __restrict__ gate, const float* __restrict__ up, uint8_t* __restrict__ xq_h) {
    int i = blockIdx.y; if (i >= plan->n) return;
    int b = blockIdx.x;
    int lane = threadIdx.x;
    const float* gb = gate + i * 512 + b * 256 + lane * 8;
    const float* ub = up + i * 512 + b * 256 + lane * 8;
    uint8_t* q = xq_h + (size_t)(i * 2 + b) * 384;
    float vals[8]; float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float g = gb[k];
        float h = (g / (1.f + __expf(-g))) * ub[k];
        vals[k] = h; amax = fmaxf(amax, fabsf(h));
    }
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
__global__ void k_q4_hot_quant_h(const HotPlanQ* __restrict__ plan, const float* __restrict__ h, uint8_t* __restrict__ xq_h) {
    int i = blockIdx.y; if (i >= plan->n) return;
    int b = blockIdx.x; // 0..1
    int lane = threadIdx.x; // blockDim 32
    const float* xb = h + i * 512 + b * 256 + lane * 8;
    uint8_t* q = xq_h + (size_t)(i * 2 + b) * 384;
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
__global__ void k_q4_hot_down(const HotPlanQ* __restrict__ plan, const uint8_t* __restrict__ cache,
                              const uint8_t* __restrict__ xq_h, float* __restrict__ down_out) {
    int i = blockIdx.y; if (i >= plan->n) return;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp; // 0..2047
    const uint8_t* w = cache + (size_t)plan->off[i] + (size_t)plan->gate_bytes * 2;
    int rb = (plan->down_type == 14) ? 2 * 210 : 2 * 176;
    const uint8_t* xq = xq_h + (size_t)i * 2 * 384;
    float v = q4_hot_row_dot(plan->down_type, w + (size_t)row * rb, xq, 512);
    if (lane == 0) down_out[i * 2048 + row] = plan->weight[i] * v;
}
__global__ void k_q4_hot_sum(const HotPlanQ* __restrict__ plan, const float* __restrict__ down_out, float* __restrict__ hot_moe) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= 2048) return;
    int n = plan->n; float s = 0.f;
    for (int i = 0; i < n; ++i) s += down_out[i * 2048 + j];
    hot_moe[j] = s;
}
__global__ void k_q4_hot_down_fused(const HotPlanQ* __restrict__ plan, const uint8_t* __restrict__ cache,
                                       const uint8_t* __restrict__ xq_h, float* __restrict__ hot_moe) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp;
    if (row >= 2048) return;
    int n = plan->n;
    int rb = (plan->down_type == 14) ? 2 * 210 : 2 * 176;
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        const uint8_t* w = cache + (size_t)plan->off[i] + (size_t)plan->gate_bytes * 2;
        const uint8_t* xq = xq_h + (size_t)i * 2 * 384;
        float v = q4_hot_row_dot(plan->down_type, w + (size_t)row * rb, xq, 512);
        if (lane == 0) sum += plan->weight[i] * v;
    }
    if (lane == 0) hot_moe[row] = sum;
}


__global__ void k_q4_gemv_q8i_k256(const uint8_t* __restrict__ W, const uint8_t* __restrict__ xq, float* __restrict__ y, int N) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int sub = lane & 7, rslot = lane >> 3;
    int row = (blockIdx.x * 8 + warp) * 4 + rslot;
    const uint8_t* wb = W + ((size_t)row * 8 + sub) * 36;
    const uint8_t* xb = xq + (size_t)sub * 36;
    const uint32_t* wq = reinterpret_cast<const uint32_t*>(wb + 4);
    const uint32_t* xq4 = reinterpret_cast<const uint32_t*>(xb + 4);
    int acc = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc = __dp4a((int)wq[k], (int)xq4[k], acc);
    float total = (*reinterpret_cast<const float*>(wb)) * (*reinterpret_cast<const float*>(xb)) * (float)acc;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off, 8);
    if ((lane & 7) == 0) y[row] = total;
}


__global__ void k_q4_group_rmsnorm_quant(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, uint8_t* __restrict__ xq, int n, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xs = x + (size_t)s * n; float* ys = y + (size_t)s * n; const float* ws = w + (size_t)s * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) { float v = xs[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float total = 0.f; for (int i = 0; i < 8; ++i) total += red[i];
    float inv = rsqrtf(total / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) ys[i] = xs[i] * inv * ws[i];
    __syncthreads();
    int nblk = n >> 5;
    for (int b = wid; b < nblk; b += 8) {
        float v = ys[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
        int q = __float2int_rn(v * id); q = max(-127, min(127, q));
        uint8_t* blk = xq + (size_t)(s * nblk + b) * 36;
        if (lane == 0) *reinterpret_cast<float*>(blk) = d;
        blk[4 + lane] = (uint8_t)(int8_t)q;
    }
}
__global__ void k_q4_hc_down_inj_gemv(const uint8_t* __restrict__ W, const uint8_t* __restrict__ xq, float* __restrict__ lo, float* __restrict__ inj, int N, int K, float inv_hc) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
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
    if (lane == 0) {
        float v = total * inv_hc;
        if (row < 256) lo[row] = v / (1.f + expf(-v));
        else inj[row - 256] = 2.f / (1.f + expf(-v));
    }
}
__global__ void k_q4_hc_mix_quant(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, uint8_t* __restrict__ xq, int streams, int n, float inv_hc) {
    int tid = threadIdx.x, lane = tid & 31;
    int i = blockIdx.x * 256 + tid;
    if (i >= n) return;
    float acc = 0.f;
    for (int s = 0; s < streams; ++s) acc += xn[(size_t)s * n + i] * (1.f / (1.f + expf(-gate[(size_t)s * n + i])));
    acc *= inv_hc;
    mixed[i] = acc;
    float amax = fabsf(acc);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
    int q = __float2int_rn(acc * id); q = max(-127, min(127, q));
    int blk = blockIdx.x * 8 + (tid >> 5);
    uint8_t* qb = xq + (size_t)blk * 36;
    if (lane == 0) *reinterpret_cast<float*>(qb) = d;
    qb[4 + lane] = (uint8_t)(int8_t)q;
}


__global__ void k_q4_argmax1(const float* __restrict__ x, int n, float* __restrict__ vals, int* __restrict__ idxs) {
    __shared__ float sv[8]; __shared__ int si[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float best = -1e30f; int bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = x[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = best; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        if (lane < 8) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffu, v, off);
                int oi = __shfl_down_sync(0xffu, id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
        }
        if (lane == 0) { vals[blockIdx.x] = v; idxs[blockIdx.x] = id; }
    }
}
__global__ void k_q4_argmax2(const float* __restrict__ vals, const int* __restrict__ idxs, int nb, int* __restrict__ out) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float best = -1e30f; int bi = 0;
    for (int i = tid; i < nb; i += blockDim.x) {
        float v = vals[i]; int id = idxs[i];
        if (v > best || (v == best && id < bi)) { best = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[wid] = best; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        if (lane < 8) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffu, v, off);
                int oi = __shfl_down_sync(0xffu, id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
        }
        if (lane == 0) *out = id;
    }
}

extern "C" {
void q4_argmax(const float* x, int n, float* part_vals, int* part_idx, int* out, cudaStream_t s) {
    int nb = 64;
    k_q4_argmax1<<<nb, 256, 0, s>>>(x, n, part_vals, part_idx);
    k_q4_argmax2<<<1, 256, 0, s>>>(part_vals, part_idx, nb, out);
}
void q4_group_rmsnorm_quant(const float* x, const float* w, float* y, void* xq, int streams, int n, float eps, cudaStream_t s) {
    k_q4_group_rmsnorm_quant<<<streams, 256, 0, s>>>(x, w, y, (uint8_t*)xq, n, eps);
}
void q4_hc_down_inj_gemv(const void* W, const void* xq, float* lo, float* inj, int N, int K, float inv_hc, cudaStream_t s) {
    k_q4_hc_down_inj_gemv<<<(N + 3) / 4, 128, 0, s>>>((const uint8_t*)W, (const uint8_t*)xq, lo, inj, N, K, inv_hc);
}
void q4_hc_mix_quant(const float* xn, const float* gate, float* mixed, void* xq, int streams, int n, float inv_hc, cudaStream_t s) {
    k_q4_hc_mix_quant<<<(n + 255) / 256, 256, 0, s>>>(xn, gate, mixed, (uint8_t*)xq, streams, n, inv_hc);
}
void q4_gemv_q8i_k256(const void* W, const void* xq, float* y, int N, cudaStream_t s) {
    k_q4_gemv_q8i_k256<<<(N + 31) / 32, 256, 0, s>>>((const uint8_t*)W, (const uint8_t*)xq, y, N);
}
void q4_hc_combine_norm_quant(float* res, const float* out, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s) {
    k_q4_hc_combine_norm_quant<<<streams, 256, 0, s>>>(res, out, iw, normw, y, (uint8_t*)xq, n, eps);
}
void q4_add_shared_hc_norm_quant(float* res, const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* sg_ptr, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s) {
    k_q4_add_shared_hc_norm_quant<<<streams, 256, 0, s>>>(res, moe_cpu, hot_moe, sh_out, sg_ptr, iw, normw, y, (uint8_t*)xq, n, eps);
}
void q4_shared_swiglu_quant(const float* gu, void* xq, int n, cudaStream_t s) {
    int blocks = (n / 32 + 7) / 8;
    k_q4_shared_swiglu_quant<<<blocks, 256, 0, s>>>(gu, (uint8_t*)xq, n);
}
void q4_add_shared_hc_norm_quant_gate(float* res, const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* gate_w, const float* pre_x, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s) {
    k_q4_add_shared_hc_norm_quant_gate<<<streams, 256, 0, s>>>(res, moe_cpu, hot_moe, sh_out, gate_w, pre_x, iw, normw, y, (uint8_t*)xq, n, eps);
}
void q4_gemv_hc_up_from_f32(const void* W, const float* lo, float* y, int N, cudaStream_t s) {
    k_q4_gemv_hc_up_from_f32<<<(N + 31) / 32, 256, 0, s>>>((const uint8_t*)W, lo, y, N);
}
void q4_group_rmsnorm(const float* x, const float* w, float* y, int streams, int n, float eps, cudaStream_t s) {
    k_q4_group_rmsnorm<<<streams, 256, 0, s>>>(x, w, y, n, eps);
}
void q4_hc_prep(const float* lo_inj, float* lo, float* inj_w, int lr, int hc, float inv_hc, cudaStream_t s) {
    k_q4_hc_prep<<<1, 256, 0, s>>>(lo_inj, lo, inj_w, lr, hc, inv_hc);
}
void q4_hc_mix(const float* xn, const float* gate, float* mixed, int streams, int n, float inv_hc, cudaStream_t s) {
    k_q4_hc_mix<<<(n + 255) / 256, 256, 0, s>>>(xn, gate, mixed, streams, n, inv_hc);
}
void q4_hc_combine(float* res, const float* out, const float* w, int streams, int n, cudaStream_t s) {
    int total = streams * n;
    k_q4_hc_combine<<<(total + 255) / 256, 256, 0, s>>>(res, out, w, streams, n);
}
void q4_silu_inv(const float* in, float* out, int n, float inv, cudaStream_t s) {
    k_q4_silu_inv<<<(n + 255) / 256, 256, 0, s>>>(in, out, n, inv);
}
void q4_gdn_conv(const float* xin, float* state, const float* w, float* out, int C, cudaStream_t s) {
    k_q4_gdn_conv<<<(C + 255) / 256, 256, 0, s>>>(xin, state, w, out, C);
}
void q4_gdn_norm_qk(const float* convout, float* qn, float* kn, int key_dim, float eps, cudaStream_t s) {
    k_q4_gdn_norm_qk<<<16, 128, 0, s>>>(convout, qn, kn, key_dim, eps);
}
void q4_gdn_gates(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* decay, int n_vh, cudaStream_t s) {
    k_q4_gdn_gates<<<1, 32, 0, s>>>(ba, dt_bias, ssm_a, beta, decay, n_vh);
}
void q4_gdn_step(const float* qn, const float* kn, const float* v, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out, int n_kh, int n_vh, int hd, cudaStream_t s) {
    k_q4_gdn_step<<<n_vh * 4, 128, 0, s>>>(qn, kn, v, ba, dt_bias, ssm_a, state, out, n_kh, n_vh, hd);
}
void q4_gdn_conv_norm(const float* xin, float* state, const float* w, float* qn, float* kn, float* vout, int C, float eps, cudaStream_t s) {
    (void)C;
    k_q4_gdn_conv_norm<<<64, 128, 0, s>>>(xin, state, w, qn, kn, vout, eps);
}
void q4_gdn_norm_gated_quant(const float* out_f32, const float* z, const float* nw, void* xq, int n_vh, int hd, float eps, cudaStream_t s) {
    k_q4_gdn_norm_gated_quant<<<n_vh, hd, 0, s>>>(out_f32, z, nw, (uint8_t*)xq, n_vh, hd, eps);
}
void q4_gdn_norm_gated(const float* out_f32, const float* z, const float* nw, float* core, int n_vh, int hd, float eps, cudaStream_t s) {
    k_q4_gdn_norm_gated<<<n_vh, hd, 0, s>>>(out_f32, z, nw, core, n_vh, hd, eps);
}
void q4_attn_prep(const float* qgate, const float* kraw, const float* vraw, const float* qnorm, const float* knorm, const float* inv_freq,
                  const int* d_pos, void* kc, void* vc, float* q_out, int max_ctx, float eps, cudaStream_t s) {
    k_q4_attn_prep<<<20, 256, 0, s>>>(qgate, kraw, vraw, qnorm, knorm, inv_freq, d_pos, (__half*)kc, (__half*)vc, q_out, max_ctx, eps);
}
void q4_idx_prep(const float* iq_in, const float* ik_in, const float* iqnorm, const float* inv_freq, const int* d_pos, float* raw_cache, float* iq_out, int max_ctx, float eps, cudaStream_t s) {
    (void)max_ctx;
    k_q4_idx_prep<<<5, 128, 0, s>>>(iq_in, ik_in, iqnorm, inv_freq, d_pos, raw_cache, iq_out, eps);
}
void q4_idx_pool(const float* raw_cache, const float* iknorm, const float* inv_freq, float* pooled, float eps, const int* d_pos, cudaStream_t s) {
    k_q4_idx_pool<<<1, 128, 0, s>>>(raw_cache, iknorm, inv_freq, pooled, eps, d_pos);
}
void q4_idx_select(const float* iq_out, const float* pooled, int top_k_groups, int* sel_out, int* n_sel_out, const int* d_pos, int max_groups, cudaStream_t s) {
    static float* d_scores = nullptr;
    static uint32_t* d_hist = nullptr;
    static Q4IdxSelState* d_st = nullptr;
    static float* d_tmp_s = nullptr;
    static int* d_tmp_id = nullptr;
    const int need = 524288 / 4 + 8;
    if (max_groups + 4 > need) { fprintf(stderr, "idx_select max context exceeded\n"); exit(1); }
    if (!d_scores) {
        if (cudaMalloc(&d_scores, (size_t)need * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_hist, 256 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_st, sizeof(Q4IdxSelState)) != cudaSuccess ||
            cudaMalloc(&d_tmp_s, 512 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_tmp_id, 512 * sizeof(int)) != cudaSuccess) {
            fprintf(stderr, "idx_select cudaMalloc failed\n"); exit(1);
        }
    }
    int threads = 256;
    int blocks = (max_groups + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    k_q4_idx_score<<<blocks, threads, 0, s>>>(iq_out, pooled, d_pos, d_scores);
    if (max_groups <= 4096) {
        // small/medium context: single-block radix avoids extra graph nodes and is faster
        k_q4_idx_select_radix<<<1, 256, 0, s>>>(d_scores, top_k_groups, sel_out, n_sel_out, d_pos);
        return;
    }
    int hb = (max_groups + 2047) / 2048;
    if (hb < 1) hb = 1;
    if (hb > 32) hb = 32;
    k_q4_idx_sel_init<<<1, 256, 0, s>>>(d_st, d_hist, d_pos, top_k_groups);
    for (int pass = 0; pass < 4; ++pass) {
        k_q4_idx_hist<<<hb, 256, 0, s>>>(d_scores, d_pos, d_st, d_hist, pass);
        k_q4_idx_hist_scan<<<1, 256, 0, s>>>(d_st, d_hist, pass);
    }
    k_q4_idx_collect_gt<<<hb, 256, 0, s>>>(d_scores, d_pos, d_st, d_tmp_s, d_tmp_id);
    k_q4_idx_tie_count<<<64, 128, 0, s>>>(d_scores, d_pos, d_st);
    k_q4_idx_tie_scan<<<1, 32, 0, s>>>(d_st);
    k_q4_idx_collect_ties<<<64, 32, 0, s>>>(d_scores, d_pos, d_st, d_tmp_s, d_tmp_id);
    k_q4_idx_sort_finalize<<<1, 256, 0, s>>>(d_tmp_s, d_tmp_id, sel_out, n_sel_out, d_pos, top_k_groups);
}
void q4_attn_qsa_host(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev, const void* kc, const void* vc,
                      int max_ctx, void* kbuf, void* vbuf, float* scores, float* out, cudaStream_t s) {
    k_q4_qsa_gather<<<64, 256, 0, s>>>(sel_idx, n_sel_dev, (const __half*)kc, (const __half*)vc, max_ctx, (__half*)kbuf, (__half*)vbuf);
    k_q4_qsa_scores<<<dim3(32, 2), 256, 0, s>>>(q_out, n_sel_dev, (const __half*)kbuf, scores);
    k_q4_qsa_softmax<<<16, 256, 0, s>>>(n_sel_dev, scores);
    k_q4_qsa_vsum<<<64, 64, 0, s>>>(qgate, scores, n_sel_dev, (const __half*)vbuf, out);
}
void q4_attn_qsa(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev, const void* kc, const void* vc, int max_ctx, float* out, cudaStream_t s) {
    k_q4_attn_qsa<<<16, 256, 0, s>>>(q_out, qgate, sel_idx, n_sel_dev, (const __half*)kc, (const __half*)vc, max_ctx, out);
}
void q4_ple_gate(const float* key_raw, const float* res, const float* norm_key, const float* norm_query, const float* val, float* gv, int n, float eps, cudaStream_t s) {
    k_q4_ple_gate<<<4, 256, 0, s>>>(key_raw, res, norm_key, norm_query, val, gv, n, eps);
}
void q4_ple_conv_add(const float* gv_norm, float* state, const float* w, const float* gv, float* res, int C, cudaStream_t s) {
    k_q4_ple_conv_add<<<(C + 255) / 256, 256, 0, s>>>(gv_norm, state, w, gv, res, C);
}
void q4_add_shared_gate(const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* sg_ptr, float* ffn_out, int n, cudaStream_t s) {
    k_q4_add_shared_gate<<<(n + 255) / 256, 256, 0, s>>>(moe_cpu, hot_moe, sh_out, sg_ptr, ffn_out, n);
}
void q4_dot_sigmoid(const float* w, const float* x, float* out, int n, cudaStream_t s) {
    k_q4_dot_sigmoid<<<1, 256, 0, s>>>(w, x, out, n);
}
void q4_signal(const float* cur, const float* router, float* h_cur, float* h_router, int* flag, int n_embd, int n_expert, cudaStream_t s) {
    k_q4_signal<<<1, 256, 0, s>>>(cur, router, h_cur, h_router, flag, n_embd, n_expert);
}
void q4_hot_prepare(const HotPlanQ* d_plan, const void* cache, const float* ffn_x, void* xq, float* gate_buf, float* up_buf, void* xq_h, float* down_buf, float* hot_moe, cudaStream_t s) {
    k_q4_hot_quant<<<8, 32, 0, s>>>(ffn_x, (uint8_t*)xq, 2048);
    k_q4_hot_gateup<<<dim3(64, 8, 2), 256, 0, s>>>(d_plan, (const uint8_t*)cache, (const uint8_t*)xq, gate_buf, up_buf);
    k_q4_hot_swiglu_quant<<<dim3(2, 8), 32, 0, s>>>(d_plan, gate_buf, up_buf, (uint8_t*)xq_h);
    (void)down_buf;
    k_q4_hot_down_fused<<<256, 256, 0, s>>>(d_plan, (const uint8_t*)cache, (const uint8_t*)xq_h, hot_moe);
}
}
