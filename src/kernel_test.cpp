#include "common.h"
#include "quant_ref.h"
#include "kernels.h"
#include <vector>
#include <random>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cmath>
#include <functional>
#include <windows.h>

static void compute_sx(const float* x, float* sx, int64_t n_in) {
    for (int64_t b = 0; b < n_in / 32; ++b) {
        float s = 0; for (int i = 0; i < 32; ++i) s += x[b * 32 + i]; sx[b] = s;
    }
}

static std::vector<uint8_t> make_raw(uint32_t type, int n_in, int n_out, std::mt19937& rng) {
    int blk = ggml_blck_size(type), tsz = ggml_type_size(type);
    size_t row_bytes = (size_t)(n_in / blk) * tsz;
    std::vector<uint8_t> raw(row_bytes * n_out);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)(rng() & 0xFF);
    if (type == 30) {
        std::uniform_real_distribution<float> bd(-2.f, 2.f);
        for (size_t i = 0; i < raw.size() / 2; ++i) { float f = bd(rng); uint32_t u; memcpy(&u, &f, 4); uint16_t h = (uint16_t)(u >> 16); memcpy(&raw[2 * i], &h, 2); }
        return raw;
    }
    size_t block_bytes = (size_t)tsz;
    for (int r = 0; r < n_out; ++r) for (size_t off = 0; off < row_bytes; off += block_bytes) {
        uint8_t* p = raw.data() + (size_t)r * row_bytes + off;
        if (type == 12) { uint16_t h = fp32_to_fp16(0.002f); memcpy(p, &h, 2); h = fp32_to_fp16(0.001f); memcpy(p + 2, &h, 2); }
        else if (type == 14) { uint16_t h = fp32_to_fp16(0.002f); memcpy(p + 208, &h, 2); }
        else if (type == 8) { uint16_t h = fp32_to_fp16(0.01f); memcpy(p, &h, 2); }
    }
    return raw;
}

static std::vector<float> dequant_all(uint32_t type, const std::vector<uint8_t>& raw, int64_t n) {
    std::vector<float> w(n);
    if (type == 12) dequant_q4_k(raw.data(), w.data(), n);
    else if (type == 14) dequant_q6_k(raw.data(), w.data(), n);
    else if (type == 8) dequant_q8_0(raw.data(), w.data(), n);
    else if (type == 30) dequant_bf16(raw.data(), w.data(), n);
    return w;
}

static void check_fp32(const char* name, uint32_t type, int n_in, int n_out, const std::vector<float>& w, const std::vector<float>& x, const std::vector<float>& y) {
    double max_abs = 0, max_ref = 0;
    for (int r = 0; r < n_out; ++r) {
        double ref = 0; const float* wr = w.data() + (size_t)r * n_in;
        for (int i = 0; i < n_in; ++i) ref += (double)wr[i] * x[i];
        double err = fabs(ref - y[r]); max_abs = fmax(max_abs, err); max_ref = fmax(max_ref, fabs(ref));
    }
    printf("%-10s fp32-path  max_abs=%.3e max_ref=%.3e rel=%.2e %s\n", name, max_abs, max_ref, max_abs / fmax(1e-9, max_ref), max_abs / fmax(1e-9, max_ref) < 2e-4 ? "PASS" : "FAIL");
}

static void check_q8k(const char* name, int n_in, int n_out, const std::vector<float>& w, const std::vector<float>& x, const std::vector<Q8KAct>& xq, const std::vector<float>& y) {
    double max_abs = 0, rms_ref = 0;
    for (int r = 0; r < n_out; ++r) {
        double ref = 0; const float* wr = w.data() + (size_t)r * n_in;
        for (int i = 0; i < n_in; ++i) ref += (double)wr[i] * x[i];
        double err = fabs(ref - y[r]); if (!(err == err) || !(y[r] == y[r])) err = 1e30; max_abs = fmax(max_abs, err); rms_ref += ref * ref;
    }
    rms_ref = sqrt(rms_ref / n_out);
    printf("%-10s q8k-path   max_abs=%.3e rms_ref=%.3e rel=%.2e %s\n", name, max_abs, rms_ref, max_abs / fmax(1e-9, rms_ref), max_abs / fmax(1e-9, rms_ref) < 2e-2 ? "PASS" : "FAIL");
}

static void bench8(const char* name, int n_in, int n_out, size_t row_bytes, const std::vector<uint8_t>& raw, int iters, DWORD_PTR mask,
                   const std::function<void(int t, const uint8_t* w, float* y)>& fn) {
    std::vector<std::vector<float>> ys(8, std::vector<float>(n_out));
    size_t copies = raw.size() / (row_bytes * n_out);
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t) th.emplace_back([&, t]() { if (mask) SetThreadAffinityMask(GetCurrentThread(), mask); for (int it = 0; it < iters; ++it) { size_t c = ((size_t)t + (size_t)it * 8) % copies; fn(t, raw.data() + c * row_bytes * n_out, ys[t].data()); } });
    for (auto& v : th) v.join();
    double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    double bytes = 8.0 * iters * row_bytes * n_out;
    printf("BENCH %-12s 8T mask=%04llx  %.3f ms/expert-set  aggregate %.2f GB/s\n", name, (unsigned long long)mask, dt * 1000.0 / iters, bytes / dt / 1e9);
    volatile float sink = ys[0][0]; (void)sink;
}


static void bench16(const char* name, int n_in, int n_out, size_t row_bytes, const std::vector<uint8_t>& raw, int iters, DWORD_PTR mask,
                    const std::function<void(int t, int half, const uint8_t* w, float* y)>& fn) {
    std::vector<std::vector<float>> ys(16, std::vector<float>(n_out));
    size_t copies = raw.size() / (row_bytes * n_out);
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < 16; ++t) th.emplace_back([&, t]() {
        if (mask) SetThreadAffinityMask(GetCurrentThread(), mask);
        int expert = t / 2, half = t % 2;
        for (int it = 0; it < iters; ++it) { size_t c = ((size_t)expert + (size_t)it * 8) % copies; fn(half, expert, raw.data() + c * row_bytes * n_out, ys[t].data()); }
    });
    for (auto& v : th) v.join();
    double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    double bytes = 8.0 * iters * row_bytes * n_out;
    printf("BENCH %-12s 16T mask=%04llx  %.3f ms/expert-set  aggregate %.2f GB/s\n", name, (unsigned long long)mask, dt * 1000.0 / iters, bytes / dt / 1e9);
    volatile float sink = ys[0][0] + ys[1][0]; (void)sink;
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("start\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    const int n_in = 2048, n_out = 768;
    std::vector<float> x(n_in), sx(n_in / 32); for (auto& v : x) v = dist(rng); compute_sx(x.data(), sx.data(), n_in);
    std::vector<Q8KAct> xq(n_in / 256); quantize_q8k(x.data(), n_in, xq.data());

    // correctness (n_in=512, n_out=16)
    {
        int ni = 512, no = 16;
        std::vector<float> xx(ni), sxx(ni / 32); for (auto& v : xx) v = dist(rng); compute_sx(xx.data(), sxx.data(), ni);
        std::vector<Q8KAct> xxq(ni / 256); quantize_q8k(xx.data(), ni, xxq.data());
        auto raw4 = make_raw(12, ni, no, rng); auto w4 = dequant_all(12, raw4, (int64_t)ni * no);
        auto raw6 = make_raw(14, ni, no, rng); auto w6 = dequant_all(14, raw6, (int64_t)ni * no);
        auto raw8 = make_raw(8, ni, no, rng); auto w8 = dequant_all(8, raw8, (int64_t)ni * no);
        auto rawb = make_raw(30, ni, no, rng); auto wb = dequant_all(30, rawb, (int64_t)ni * no);
        std::vector<float> y(no);
        printf("A\n"); gemv_q4k_f32(raw4.data(), xx.data(), sxx.data(), y.data(), ni, no); printf("B\n"); check_fp32("Q4_K", 12, ni, no, w4, xx, y);
        gemv_q6k_f32(raw6.data(), xx.data(), y.data(), ni, no); check_fp32("Q6_K", 14, ni, no, w6, xx, y);
        gemv_q8_0_f32(raw8.data(), xx.data(), y.data(), ni, no); check_fp32("Q8_0", 8, ni, no, w8, xx, y);
        gemv_bf16_f32(rawb.data(), xx.data(), y.data(), ni, no); check_fp32("BF16", 30, ni, no, wb, xx, y);
        printf("C\n"); gemv_q4k_q8k_f32(raw4.data(), xxq.data(), y.data(), ni, no); printf("D\n"); check_q8k("Q4_K", ni, no, w4, xx, xxq, y);
        printf("E\n"); gemv_q6k_q8k_f32(raw6.data(), xxq.data(), y.data(), ni, no); printf("F\n"); check_q8k("Q6_K", ni, no, w6, xx, xxq, y);
    }

    // multi-token check (2,3,4 tokens) vs single-token kernel
    {
        int ni = 512, no = 16;
        auto raw4 = make_raw(12, ni, no, rng);
        auto raw6 = make_raw(14, ni, no, rng);
        auto w4 = dequant_all(12, raw4, (int64_t)ni * no);
        auto w6 = dequant_all(14, raw6, (int64_t)ni * no);
        for (int M = 2; M <= 4; ++M) {
            int nb = ni / 256;
            std::vector<Q8KAct> xq(M * nb); std::vector<float> xx(M * ni);
            for (int m = 0; m < M; ++m) { for (int i = 0; i < ni; ++i) xx[m * ni + i] = dist(rng); quantize_q8k(&xx[m * ni], ni, &xq[m * nb]); }
            std::vector<float> y4(M * no), y6(M * no), yref4(M * no), yref6(M * no);
            gemv_q4k_q8k_multi(raw4.data(), xq.data(), y4.data(), ni, no, M);
            gemv_q6k_q8k_multi(raw6.data(), xq.data(), y6.data(), ni, no, M);
            for (int m = 0; m < M; ++m) {
                gemv_q4k_q8k_f32(raw4.data(), &xq[m * nb], &yref4[m * no], ni, no);
                gemv_q6k_q8k_f32(raw6.data(), &xq[m * nb], &yref6[m * no], ni, no);
            }
            double e4 = 0, e6 = 0, r4 = 0, r6 = 0;
            for (int i = 0; i < M * no; ++i) { e4 = fmax(e4, fabs(y4[i] - yref4[i])); e6 = fmax(e6, fabs(y6[i] - yref6[i])); r4 = fmax(r4, fabs(yref4[i])); r6 = fmax(r6, fabs(yref6[i])); }
            printf("multi M=%d Q4_K: max_abs=%.3e rel=%.2e %s | Q6_K: max_abs=%.3e rel=%.2e %s\n", M, e4, e4 / fmax(1e-9, r4), e4 / fmax(1e-9, r4) < 1e-5 ? "PASS" : "FAIL", e6, e6 / fmax(1e-9, r6), e6 / fmax(1e-9, r6) < 1e-5 ? "PASS" : "FAIL");
        }
    }
    // benchmarks: DRAM-resident (many copies), affinity sweep
    {
        auto one = make_raw(12, 2048, 768, rng); std::vector<uint8_t> raw; for (int c = 0; c < 64; ++c) raw.insert(raw.end(), one.begin(), one.end());
        for (DWORD_PTR m : { (DWORD_PTR)0, (DWORD_PTR)0xFF, (DWORD_PTR)0xFF00, (DWORD_PTR)0x55, (DWORD_PTR)0xAA }) {
            bench8("Q4K-q8k", 2048, 768, 8 * 144, raw, 16, m, [&](int, const uint8_t* w, float* y) { gemv_q4k_q8k_f32(w, xq.data(), y, 2048, 768); });
        }
        bench8("Q4K-fp32", 2048, 768, 8 * 144, raw, 16, 0, [&](int, const uint8_t* w, float* y) { gemv_q4k_f32(w, x.data(), sx.data(), y, 2048, 768); });
        for (DWORD_PTR m : { (DWORD_PTR)0, (DWORD_PTR)0xFFFF, (DWORD_PTR)0x00FF, (DWORD_PTR)0xFF00 }) {
            bench16("Q4K-q8k", 2048, 768, 8 * 144, raw, 16, m, [&](int half, int, const uint8_t* w, float* y) {
                const uint8_t* wh = w + (size_t)half * 384 * 8 * 144; float* yh = y + half * 384;
                gemv_q4k_q8k_f32(wh, xq.data(), yh, 2048, 384);
            });
        }
    }
    {
        int di = 768, dout = 2048;
        std::vector<float> xd(di), sxd(di / 32); for (auto& v : xd) v = dist(rng); compute_sx(xd.data(), sxd.data(), di);
        std::vector<Q8KAct> xdq(di / 256); quantize_q8k(xd.data(), di, xdq.data());
        auto one = make_raw(14, di, dout, rng); std::vector<uint8_t> raw; for (int c = 0; c < 32; ++c) raw.insert(raw.end(), one.begin(), one.end());
        for (DWORD_PTR m : { (DWORD_PTR)0, (DWORD_PTR)0xFF, (DWORD_PTR)0xFF00, (DWORD_PTR)0x55, (DWORD_PTR)0xAA }) {
            bench8("Q6K-q8k", di, dout, 3 * 210, raw, 12, m, [&](int, const uint8_t* w, float* y) { gemv_q6k_q8k_f32(w, xdq.data(), y, di, dout); });
        }
        bench8("Q6K-fp32", di, dout, 3 * 210, raw, 12, 0, [&](int, const uint8_t* w, float* y) { gemv_q6k_f32(w, xd.data(), y, di, dout); });
        for (DWORD_PTR m : { (DWORD_PTR)0, (DWORD_PTR)0xFFFF, (DWORD_PTR)0x00FF, (DWORD_PTR)0xFF00 }) {
            bench16("Q6K-q8k", di, dout, 3 * 210, raw, 12, m, [&](int half, int, const uint8_t* w, float* y) {
                const uint8_t* wh = w + (size_t)half * 1024 * 3 * 210; float* yh = y + half * 1024;
                gemv_q6k_q8k_f32(wh, xdq.data(), yh, di, 1024);
            });
        }
    }
    return 0;
}
