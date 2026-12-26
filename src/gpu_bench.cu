#include "gpu.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <functional>
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA err %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

static void bench(const char* name, double bytes, int iters, std::function<void()> fn) {
    for (int i = 0; i < 5; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    double us = ms * 1000.0 / iters;
    printf("%-22s %8.2f us/launch   %8.1f GB/s\n", name, us, bytes / (us * 1e-6) / 1e9);
}
int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    gpu_prepare();
    const int V = 120832;
    __half *W = nullptr; CK(cudaMalloc(&W, (size_t)V * 2048 * 2)); CK(cudaMemset(W, 0, (size_t)V * 2048 * 2));
    float *x = nullptr, *y = nullptr, *tmp = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ctx = nullptr, *w = nullptr;
    CK(cudaMalloc(&x, 8192 * 4)); CK(cudaMemset(x, 0, 8192 * 4));
    CK(cudaMalloc(&y, V * 4)); CK(cudaMalloc(&tmp, 8192 * 4)); CK(cudaMalloc(&q, 4096 * 4)); CK(cudaMalloc(&k, 512 * 4)); CK(cudaMalloc(&v, 512 * 4)); CK(cudaMalloc(&ctx, 4096 * 4));
    CK(cudaMalloc(&w, 2048 * 4)); CK(cudaMemset(w, 0, 2048 * 4));
    float* inv; CK(cudaMalloc(&inv, 64 * 4)); CK(cudaMemset(inv, 0, 64 * 4));
    int* pos; CK(cudaMalloc(&pos, 8)); int hp[2] = {0, 1}; CK(cudaMemcpy(pos, hp, 8, cudaMemcpyHostToDevice));
    __half *kc = nullptr, *vc = nullptr; const int MAXC = 4096; CK(cudaMalloc(&kc, (size_t)4 * MAXC * 128 * 2)); CK(cudaMalloc(&vc, (size_t)4 * MAXC * 128 * 2)); CK(cudaMemset(kc, 0, (size_t)4*MAXC*128*2)); CK(cudaMemset(vc, 0, (size_t)4*MAXC*128*2));
    bench("gemv_half 4096x2048", 4096.0*2048*2, 200, [&]{ gpu_gemv_half(W, x, tmp, 4096, 2048, s); });
    bench("gemv_half 2048x4096", 2048.0*4096*2, 200, [&]{ gpu_gemv_half(W, x, tmp, 2048, 4096, s); });
    bench("gemv_half 768x2048", 768.0*2048*2, 500, [&]{ gpu_gemv_half(W, x, tmp, 768, 2048, s); });
    bench("gemv_half 2048x768", 2048.0*768*2, 500, [&]{ gpu_gemv_half(W, x, tmp, 2048, 768, s); });
    bench("gemv_half 512x2048", 512.0*2048*2, 500, [&]{ gpu_gemv_half(W, x, tmp, 512, 2048, s); });
    bench("gemv_half 120832x2048", (double)V*2048*2, 30, [&]{ gpu_gemv_half(W, x, y, V, 2048, s); });
    bench("gemv_f32 128x2048", 128.0*2048*4, 500, [&]{ gpu_gemv_f32((const float*)W, x, tmp, 128, 2048, s); });
    bench("rmsnorm 2048", 2048.0*12, 1000, [&]{ gpu_rmsnorm(x, w, tmp, 2048, 1e-5f, s); });
    bench("rmsnorm_heads 32x128", 32.0*128*8, 1000, [&]{ gpu_rmsnorm_heads(q, w, q, 32, 128, 1e-5f, s); });
    bench("rope 32+4x128", 36.0*128*12, 1000, [&]{ gpu_rope(q, k, inv, pos, 32, 4, 128, s); });
    bench("kv_store 512", 512.0*12, 1000, [&]{ gpu_kv_store(kc, vc, k, v, pos, 4, 128, MAXC, s); });
    int hp1[2] = {0, 1}; CK(cudaMemcpy(pos, hp1, 8, cudaMemcpyHostToDevice));
    bench("attention seq=1", 32.0*128*16, 500, [&]{ gpu_attention(q, kc, vc, ctx, pos, 32, 4, 128, MAXC, 0.088f, s); });
    int hp64[2] = {63, 64}; CK(cudaMemcpy(pos, hp64, 8, cudaMemcpyHostToDevice));
    bench("attention seq=64", 32.0*64*128*8, 200, [&]{ gpu_attention(q, kc, vc, ctx, pos, 32, 4, 128, MAXC, 0.088f, s); });
    bench("swiglu 768", 768.0*12, 1000, [&]{ gpu_swiglu(x, x, tmp, 768, s); });
    bench("add 2048", 2048.0*12, 1000, [&]{ gpu_add_inplace(x, tmp, 2048, s); });
    return 0;
}
