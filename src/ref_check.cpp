#include "common.h"
#include "quant_ref.h"
#include "kernels.h"
#include "gguf.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>
#include <chrono>

static GgufFile gf;
static const GgufTensor* T(const std::string& n) { const GgufTensor* t = gf.tensor(n); if (!t) { fprintf(stderr, "missing %s\n", n.c_str()); exit(1); } return t; }
static std::string tn(int l, const char* s) { char b[128]; snprintf(b, sizeof(b), "blk.%d.%s", l, s); return b; }
static void compute_sx(const std::vector<float>& x, std::vector<float>& sx) {
    int nb = (int)x.size() / 32; sx.assign(nb, 0.f);
    for (int b = 0; b < nb; ++b) { float s = 0; for (int i = 0; i < 32; ++i) s += x[b * 32 + i]; sx[b] = s; }
}
static std::vector<float> deq_tensor(const GgufTensor* t) {
    std::vector<float> w((size_t)t->n_elements);
    if (t->type == 12) dequant_q4_k(gf.tensor_ptr(t), w.data(), t->n_elements);
    else if (t->type == 14) dequant_q6_k(gf.tensor_ptr(t), w.data(), t->n_elements);
    else if (t->type == 8) dequant_q8_0(gf.tensor_ptr(t), w.data(), t->n_elements);
    else if (t->type == 30) dequant_bf16(gf.tensor_ptr(t), w.data(), t->n_elements);
    else if (t->type == 0) memcpy(w.data(), gf.tensor_ptr(t), t->n_elements * 4);
    else { fprintf(stderr, "bad type %u\n", t->type); exit(1); }
    return w;
}
static void gemv(const float* W, const std::vector<float>& x, float* y, int N, int K) {
    std::vector<float> sx; compute_sx(x, sx);
    for (int n = 0; n < N; ++n) {
        double s = 0; const float* w = W + (size_t)n * K;
        for (int k = 0; k < K; ++k) s += (double)w[k] * x[k];
        y[n] = (float)s;
    }
}
static void gemv_t(const GgufTensor* t, const std::vector<float>& x, float* y, int N, int K) {
    std::vector<float> sx; compute_sx(x, sx);
    if (t->type == 12) gemv_q4k_f32(gf.tensor_ptr(t), x.data(), sx.data(), y, K, N);
    else if (t->type == 14) gemv_q6k_f32(gf.tensor_ptr(t), x.data(), y, K, N);
    else if (t->type == 8) gemv_q8_0_f32(gf.tensor_ptr(t), x.data(), y, K, N);
    else if (t->type == 30) gemv_bf16_f32(gf.tensor_ptr(t), x.data(), y, K, N);
    else { auto w = deq_tensor(t); gemv(w.data(), x, y, N, K); }
}
static void rmsnorm(const std::vector<float>& x, const float* w, std::vector<float>& y, float eps) {
    double ss = 0; for (float v : x) ss += (double)v * v;
    float inv = 1.0f / sqrtf((float)(ss / x.size()) + eps);
    y.resize(x.size()); for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
}
static void rmsnorm_heads(std::vector<float>& x, const float* w, int n_heads, int hd, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        double ss = 0; for (int i = 0; i < hd; ++i) { float v = x[h * hd + i]; ss += (double)v * v; }
        float inv = 1.0f / sqrtf((float)(ss / hd) + eps);
        for (int i = 0; i < hd; ++i) x[h * hd + i] = x[h * hd + i] * inv * w[i];
    }
}
static std::vector<float> load_f32(const std::string& name) { const GgufTensor* t = T(name); std::vector<float> v(t->n_elements); memcpy(v.data(), gf.tensor_ptr(t), t->n_elements * 4); return v; }

int main(int argc, char** argv) {
    int token = argc > 1 ? atoi(argv[1]) : 16883;
    std::string mpath = argc > 2 ? argv[2] : "D:/AI/models/Hy-MT3-30B-A3B-GGUF/Hy-MT3-30B-A3B-Q4_K_M.gguf";
    int n_layer = argc > 3 ? atoi(argv[3]) : 48;
    std::string prefix = argc > 4 ? argv[4] : "D:/llm-bench/ref";
    std::string err; if (!gf.open(mpath.c_str(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int n_embd = 2048, n_head = 32, n_kv = 4, hd = 128, n_expert = 128, ktop = 8, n_ff = 6912, n_ff_exp = 768;
    float eps = 1e-5f, scale = 2.826f;
    std::string VAR = getenv("REF_VARIANT") ? getenv("REF_VARIANT") : "";
    bool do_routed = VAR != "norouted" && VAR != "nofnn", do_shared = VAR != "noshared" && VAR != "nofnn";
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> hidden(n_embd);
    { const GgufTensor* te = T("token_embd.weight"); const uint8_t* row = gf.tensor_ptr(te) + (size_t)token * n_embd * 2;
      for (int i = 0; i < n_embd; ++i) { uint32_t u = (uint32_t)row[2*i] | ((uint32_t)row[2*i+1] << 8); u <<= 16; memcpy(&hidden[i], &u, 4); } }
    printf("emb[0..3] = %.5f %.5f %.5f %.5f\n", hidden[0], hidden[1], hidden[2], hidden[3]);
    for (int l = 0; l < n_layer; ++l) {
        auto an = load_f32(tn(l, "attn_norm.weight"));
        auto qn = load_f32(tn(l, "attn_q_norm.weight"));
        auto kn = load_f32(tn(l, "attn_k_norm.weight"));
        auto fn = load_f32(tn(l, "ffn_norm.weight"));
        std::vector<float> x, q(n_head * hd), k(n_kv * hd), v(n_kv * hd), attn(n_head * hd), proj(n_embd);
        rmsnorm(hidden, an.data(), x, eps);
        gemv_t(T(tn(l, "attn_q.weight")), x, q.data(), n_head * hd, n_embd);
        gemv_t(T(tn(l, "attn_k.weight")), x, k.data(), n_kv * hd, n_embd);
        gemv_t(T(tn(l, "attn_v.weight")), x, v.data(), n_kv * hd, n_embd);
        rmsnorm_heads(q, qn.data(), n_head, hd, eps);
        rmsnorm_heads(k, kn.data(), n_kv, hd, eps);
        // pos 0, seq_len 1: attention output per q head = V of its kv head (no rope at pos 0)
        for (int h = 0; h < n_head; ++h) { int kh = h / (n_head / n_kv); for (int i = 0; i < hd; ++i) attn[h * hd + i] = v[kh * hd + i]; }
        gemv_t(T(tn(l, "attn_output.weight")), attn, proj.data(), n_embd, n_head * hd);
        for (int i = 0; i < n_embd; ++i) hidden[i] += proj[i];
        std::vector<float> fx; rmsnorm(hidden, fn.data(), fx, eps);
        if (l == 0) {
            std::vector<float> g(n_ff), u(n_ff), h(n_ff), d(n_embd);
            gemv_t(T(tn(0, "ffn_gate.weight")), fx, g.data(), n_ff, n_embd);
            gemv_t(T(tn(0, "ffn_up.weight")), fx, u.data(), n_ff, n_embd);
            for (int i = 0; i < n_ff; ++i) { float gv = g[i]; h[i] = (gv / (1.0f + expf(-gv))) * u[i]; }
            gemv_t(T(tn(0, "ffn_down.weight")), h, d.data(), n_embd, n_ff);
            for (int i = 0; i < n_embd; ++i) hidden[i] += d[i];
        } else {
            const GgufTensor* tgi = T(tn(l, "ffn_gate_inp.weight"));
            std::vector<float> logits(n_expert);
            { const float* W = (const float*)gf.tensor_ptr(tgi); for (int e = 0; e < n_expert; ++e) { double s = 0; for (int i = 0; i < n_embd; ++i) s += (double)W[(size_t)e * n_embd + i] * fx[i]; logits[e] = (float)s; } }
            auto bias = load_f32(tn(l, "exp_probs_b"));
            struct Cand { float sel, p; int idx; }; std::vector<Cand> c(n_expert);
            for (int e = 0; e < n_expert; ++e) {
                float p;
                if (VAR == "softmaxg") { float mx = -1e30f; for (int q = 0; q < n_expert; ++q) mx = fmaxf(mx, logits[q]); float ss = 0; for (int q = 0; q < n_expert; ++q) ss += expf(logits[q] - mx); p = expf(logits[e] - mx) / ss; }
                else if (VAR == "sigbias") p = 1.0f / (1.0f + expf(-(logits[e] + bias[e])));
                else p = 1.0f / (1.0f + expf(-logits[e]));
                c[e] = { p + bias[e], p, e };
            }
            std::partial_sort(c.begin(), c.begin() + ktop, c.end(), [](const Cand& a, const Cand& b) { return a.sel != b.sel ? a.sel > b.sel : a.idx < b.idx; });
            float sum = 0; for (int j = 0; j < ktop; ++j) sum += c[j].p;
            std::vector<float> moe(n_embd, 0.f);
            if (VAR == "softmax") { float mx = -1e30f; for (int e = 0; e < n_expert; ++e) mx = fmaxf(mx, logits[e]); float ss = 0; for (int e = 0; e < n_expert; ++e) { logits[e] = expf(logits[e] - mx); ss += logits[e]; } for (int e = 0; e < n_expert; ++e) logits[e] = logf(logits[e] / ss); }
            if (VAR == "logitbias") { for (int e = 0; e < n_expert; ++e) logits[e] += bias[e]; }
            const GgufTensor* tg = T(tn(l, "ffn_gate_exps.weight")); const GgufTensor* tu = T(tn(l, "ffn_up_exps.weight")); const GgufTensor* td = T(tn(l, "ffn_down_exps.weight"));
            size_t gb = (size_t)n_ff_exp * (n_embd / 256) * 144; size_t db = (size_t)n_embd * (n_ff_exp / 256) * (td->type == 12 ? 144 : 210);
            std::vector<float> sx; compute_sx(fx, sx);
            for (int j = 0; j < (do_routed ? ktop : 0); ++j) {
                int e = c[j].idx; float wt;
                if (VAR == "rawp") wt = c[j].p;
                else if (VAR == "rawscale") wt = c[j].p * scale;
                else if (VAR == "sump128") { float sa = 0; for (int q = 0; q < n_expert; ++q) sa += c[q].p; wt = c[j].p / sa * scale; }
                else wt = (VAR == "biasedweights" ? c[j].sel / sum : c[j].p / sum) * (VAR == "noscale" ? 1.0f : scale);
                if (VAR == "swapgu") { /* handled below */ }
                std::vector<float> g(n_ff_exp), u(n_ff_exp), h(n_ff_exp), d(n_embd);
                if (VAR == "swapgu") { gemv_q4k_f32(gf.tensor_ptr(tu) + e * gb, fx.data(), sx.data(), g.data(), n_embd, n_ff_exp); gemv_q4k_f32(gf.tensor_ptr(tg) + e * gb, fx.data(), sx.data(), u.data(), n_embd, n_ff_exp); }
                else { gemv_q4k_f32(gf.tensor_ptr(tg) + e * gb, fx.data(), sx.data(), g.data(), n_embd, n_ff_exp); gemv_q4k_f32(gf.tensor_ptr(tu) + e * gb, fx.data(), sx.data(), u.data(), n_embd, n_ff_exp); }
                for (int i = 0; i < n_ff_exp; ++i) { float gv = g[i]; h[i] = (gv / (1.0f + expf(-gv))) * u[i]; }
                if (td->type == 12) { std::vector<float> sh; compute_sx(h, sh); gemv_q4k_f32(gf.tensor_ptr(td) + e * db, h.data(), sh.data(), d.data(), n_ff_exp, n_embd); }
                else gemv_q6k_f32(gf.tensor_ptr(td) + e * db, h.data(), d.data(), n_ff_exp, n_embd);
                for (int i = 0; i < n_embd; ++i) moe[i] += wt * d[i];
                if (l == 1) printf("L1 expert[%d]=%d wt=%.4f p=%.4f sel=%.4f\n", j, e, wt, c[j].p, c[j].sel);
            }
            std::vector<float> sg(n_ff_exp), su(n_ff_exp), sh(n_ff_exp), sd(n_embd, 0.f);
            if (do_shared) {
            gemv_t(T(tn(l, "ffn_gate_shexp.weight")), fx, sg.data(), n_ff_exp, n_embd);
            gemv_t(T(tn(l, "ffn_up_shexp.weight")), fx, su.data(), n_ff_exp, n_embd);
            for (int i = 0; i < n_ff_exp; ++i) { float gv = sg[i]; sh[i] = (gv / (1.0f + expf(-gv))) * su[i]; }
            gemv_t(T(tn(l, "ffn_down_shexp.weight")), sh, sd.data(), n_embd, n_ff_exp);
            }
            for (int i = 0; i < n_embd; ++i) hidden[i] += moe[i] + sd[i];
            if (l == 1) printf("L1 hidden[0..3] = %.5f %.5f %.5f %.5f\n", hidden[0], hidden[1], hidden[2], hidden[3]);
        }
        if (l == 0) printf("L0 hidden[0..3] = %.5f %.5f %.5f %.5f\n", hidden[0], hidden[1], hidden[2], hidden[3]);
        if (l % 8 == 0) { double nrm = 0; for (float v : hidden) nrm += (double)v*v; printf("layer %d hidden norm %.4f\n", l, sqrt(nrm)); fflush(stdout); }
    }
    auto on = load_f32("output_norm.weight"); std::vector<float> fnorm; rmsnorm(hidden, on.data(), fnorm, eps);
    printf("ref fnorm[0:8]: "); for (int i = 0; i < 8; ++i) printf("%.5f ", fnorm[i]); printf("\n");
    { FILE* fo = fopen((prefix + "_fnorm.bin").c_str(), "wb"); fwrite(fnorm.data(), 4, n_embd, fo); fclose(fo); }
    const GgufTensor* to = T("output.weight");
    std::vector<float> logits(120832);
    // chunked logits: dequant 512 rows at a time
    const int V = 120832; std::vector<float> chunk((size_t)512 * n_embd);
    for (int r0 = 0; r0 < V; r0 += 512) {
        int rows = std::min(512, V - r0);
        dequant_bf16(gf.tensor_ptr(to) + (size_t)r0 * n_embd * 2, chunk.data(), (int64_t)rows * n_embd);
        for (int r = 0; r < rows; ++r) { double s = 0; const float* w = chunk.data() + (size_t)r * n_embd; for (int i = 0; i < n_embd; ++i) s += (double)w[i] * fnorm[i]; logits[r0 + r] = (float)s; }
    }
    std::vector<int> idx(V); for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    printf("top8:"); for (int j = 0; j < 8; ++j) printf(" %d(%.3f)", idx[j], logits[idx[j]]); printf("\n");
    { FILE* fo = fopen((prefix + "_logits.bin").c_str(), "wb"); fwrite(logits.data(), 4, V, fo); fclose(fo); }
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("ref done in %.2fs\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
