#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <functional>
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA err %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

template<int ROWS>
__global__ void k_gemv_half_multi(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * ROWS;
    if (r0 >= N) return;
    const __half* wrows[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) wrows[r] = W + (size_t)(r0 + r) * K;
    float acc[ROWS]; 
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
    for (int i = lane * 8; i < K; i += 256) {
        float2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) xv[j] = *reinterpret_cast<const float2*>(x + i + j * 2);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            uint4 raw = *reinterpret_cast<const uint4*>(wrows[r] + i);
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
            float a = acc[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 wv = __half22float2(h[j]); a = fmaf(wv.x, xv[j].x, a); a = fmaf(wv.y, xv[j].y, a); }
            acc[r] = a;
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) y[r0 + r] = a;
    }
}

template<int ROWS>
__global__ void k_gemv_half_multi2(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    // each warp handles ROWS rows; each lane handles 8 halfs per iteration; two independent accumulators per row
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * ROWS;
    if (r0 >= N) return;
    float a[ROWS], b[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { a[r] = 0.f; b[r] = 0.f; }
    for (int i = lane * 8; i < K; i += 256) {
        float4 xv0 = *reinterpret_cast<const float4*>(x + i);
        float4 xv1 = *reinterpret_cast<const float4*>(x + i + 4);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            uint4 raw = *reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + i);
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
            float2 w0 = __half22float2(h[0]), w1 = __half22float2(h[1]), w2 = __half22float2(h[2]), w3 = __half22float2(h[3]);
            a[r] = fmaf(w0.x, xv0.x, a[r]); b[r] = fmaf(w0.y, xv0.y, b[r]);
            a[r] = fmaf(w1.x, xv0.z, a[r]); b[r] = fmaf(w1.y, xv0.w, b[r]);
            a[r] = fmaf(w2.x, xv1.x, a[r]); b[r] = fmaf(w2.y, xv1.y, b[r]);
            a[r] = fmaf(w3.x, xv1.z, a[r]); b[r] = fmaf(w3.y, xv1.w, b[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float s = a[r] + b[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) y[r0 + r] = s;
    }
}

__global__ void k_gemv_half_block(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    // one block (128 threads = 4 warps) per row; warps split K
    int row = blockIdx.x; int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const __half* wrow = W + (size_t)row * K;
    float a = 0.f;
    for (int i = (wid * 32 + lane) * 8; i < K; i += 128 * 8) {
        uint4 raw = *reinterpret_cast<const uint4*>(wrow + i);
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 wv = __half22float2(h[j]); a = fmaf(wv.x, x[i + j * 2], a); a = fmaf(wv.y, x[i + j * 2 + 1], a); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    __shared__ float red[4];
    if (lane == 0) red[wid] = a;
    __syncthreads();
    if (tid == 0) y[row] = red[0] + red[1] + red[2] + red[3];
}

static void bench(const char* name, double bytes, int iters, std::function<void()> fn) {
    for (int i = 0; i < 5; ++i) fn(); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a)); for (int i = 0; i < iters; ++i) fn(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    double us = ms * 1000.0 / iters;
    printf("%-34s %8.2f us   %7.1f GB/s\n", name, us, bytes / (us * 1e-6) / 1e9);
}
int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const int V = 120832;
    __half* W; CK(cudaMalloc(&W, (size_t)V * 2048 * 2)); CK(cudaMemset(W, 0, (size_t)V * 2048 * 2));
    float *x, *y; CK(cudaMalloc(&x, 8192 * 4)); CK(cudaMemset(x, 0, 8192 * 4)); CK(cudaMalloc(&y, V * 4));
    struct Case { const char* n; int N, K; };
    Case cases[] = { {"5120x2048", 5120, 2048}, {"2048x4096", 2048, 4096}, {"1536x2048", 1536, 2048}, {"2048x768", 2048, 768}, {"120832x2048", 120832, 2048} };
    for (auto& c : cases) {
        double bytes = (double)c.N * c.K * 2;
        char nm[128];
        printf("--- %s ---\n", c.n);
        snprintf(nm, sizeof(nm), "1row/warp (current)");
        bench(nm, bytes, 100, [&]{ int warps=8; k_gemv_half_multi<1><<<(c.N + warps - 1)/warps, warps*32, 0, s>>>(W, x, y, c.N, c.K); });
        snprintf(nm, sizeof(nm), "2row/warp");
        bench(nm, bytes, 100, [&]{ int warps=8; k_gemv_half_multi<2><<<(c.N + 2*warps - 1)/(2*warps), warps*32, 0, s>>>(W, x, y, c.N, c.K); });
        snprintf(nm, sizeof(nm), "4row/warp");
        bench(nm, bytes, 100, [&]{ int warps=8; k_gemv_half_multi<4><<<(c.N + 4*warps - 1)/(4*warps), warps*32, 0, s>>>(W, x, y, c.N, c.K); });
        snprintf(nm, sizeof(nm), "2row/warp v2 (split acc)");
        bench(nm, bytes, 100, [&]{ int warps=8; k_gemv_half_multi2<2><<<(c.N + 2*warps - 1)/(2*warps), warps*32, 0, s>>>(W, x, y, c.N, c.K); });
        snprintf(nm, sizeof(nm), "4row/warp v2 (split acc)");
        bench(nm, bytes, 100, [&]{ int warps=8; k_gemv_half_multi2<4><<<(c.N + 4*warps - 1)/(4*warps), warps*32, 0, s>>>(W, x, y, c.N, c.K); });
        snprintf(nm, sizeof(nm), "block/row 128thr");
        bench(nm, bytes, 100, [&]{ k_gemv_half_block<<<c.N, 128, 0, s>>>(W, x, y, c.N, c.K); });
    }
    return 0;
}
