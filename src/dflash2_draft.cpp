#include "dflash2_draft.h"
#include "gguf.h"
#include "quant_ref.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <functional>

static void load_f32(GgufFile& g, const std::string& name, std::vector<float>& dst, std::string& err) {
    const GgufTensor* t = g.tensor(name);
    if (!t) { err = "missing tensor " + name; dst.clear(); return; }
    dst.resize((size_t)t->n_elements);
    dequant_to_f32(t->type, g.tensor_ptr(t), dst.data(), (int64_t)t->n_elements);
}

bool DFlash2Draft::load(const std::string& path, std::string& err) {
    GgufFile g;
    if (!g.open(path.c_str(), err)) return false;
    hidden_dim = (int)g.get_i("dflash.embedding_length", 2048);
    n_layer = (int)g.get_i("dflash.block_count", 5);
    n_head = (int)g.get_i("dflash.attention.head_count", 16);
    n_kv = (int)g.get_i("dflash.attention.head_count_kv", 2);
    head_dim = (int)g.get_i("dflash.attention.key_length", 128);
    n_ff = (int)g.get_i("dflash.feed_forward_length", 6144);
    block_size = (int)g.get_i("dflash.block_size", 8);
    eps = (float)g.get_f("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    load_f32(g, "fc.weight", fc, err); if (!err.empty()) return false;
    load_f32(g, "enc.output_norm.weight", enc_norm, err); if (!err.empty()) return false;
    load_f32(g, "output_norm.weight", out_norm, err); if (!err.empty()) return false;
    layers.resize(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        auto& L = layers[l]; std::string p = "blk." + std::to_string(l) + ".";
        load_f32(g,p+"attn_norm.weight",L.attn_norm,err);
        load_f32(g,p+"attn_conv_proj.weight",L.attn_conv_proj,err);
        load_f32(g,p+"attn_conv_base",L.attn_conv_base,err);
        load_f32(g,p+"attn_q.weight",L.wq,err);
        load_f32(g,p+"attn_k.weight",L.wk,err);
        load_f32(g,p+"attn_v.weight",L.wv,err);
        load_f32(g,p+"attn_output.weight",L.wo,err);
        load_f32(g,p+"attn_q_norm.weight",L.q_norm,err);
        load_f32(g,p+"attn_k_norm.weight",L.k_norm,err);
        load_f32(g,p+"ffn_norm.weight",L.ffn_norm,err);
        load_f32(g,p+"ffn_conv_proj.weight",L.ffn_conv_proj,err);
        load_f32(g,p+"ffn_conv_base",L.ffn_conv_base,err);
        load_f32(g,p+"ffn_gate.weight",L.gate,err);
        load_f32(g,p+"ffn_up.weight",L.up,err);
        load_f32(g,p+"ffn_down.weight",L.down,err);
        if (!err.empty()) { err = p + err; return false; }
    }
    return true;
}

static void linear(const float* X, int T, int IN, const float* W, int OUT, float* Y) {
    for (int t = 0; t < T; ++t) {
        const float* x = X + (size_t)t * IN; float* y = Y + (size_t)t * OUT;
        for (int o = 0; o < OUT; ++o) {
            const float* w = W + (size_t)o * IN; float s = 0.f;
            for (int i = 0; i < IN; ++i) s += w[i] * x[i];
            y[o] = s;
        }
    }
}
static void rmsnorm(const float* x, const float* w, int T, int N, float eps, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * N; float* yt = y + (size_t)t * N;
        double ss = 0.0; for (int i = 0; i < N; ++i) ss += (double)xt[i] * xt[i];
        float inv = 1.0f / sqrtf((float)(ss / N) + eps);
        for (int i = 0; i < N; ++i) yt[i] = xt[i] * inv * w[i];
    }
}
static void rmsnorm_heads(const float* x, const float* w, int T, int H, int D, float eps, float* y) {
    for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
        const float* xr = x + ((size_t)t * H + h) * D; float* yr = y + ((size_t)t * H + h) * D;
        double ss = 0.0; for (int i = 0; i < D; ++i) ss += (double)xr[i] * xr[i];
        float inv = 1.0f / sqrtf((float)(ss / D) + eps);
        for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
    }
}
static void rope_neox(float* x, int T, int H, int D, const int* pos) {
    int half = D / 2; float theta = 1e7f;
    for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
        float* v = x + ((size_t)t * H + h) * D;
        for (int i = 0; i < half; ++i) {
            float inv = 1.0f / powf(theta, (2.0f * i) / (float)D);
            float ang = (float)pos[t] * inv; float c = cosf(ang), s = sinf(ang);
            float a = v[i], b = v[i + half];
            v[i] = a * c - b * s; v[i + half] = a * s + b * c;
        }
    }
}
static void conv_apply(const float* hidden, const float* dyn, const float* base, int side, int T, int H, float* out) {
    int k = 2, gs = 16, G = H / gs;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            int g = h / gs; float s = 0.f;
            for (int off = 0; off < k; ++off) {
                if (t - off < 0) continue;
                float w = base[((size_t)side * k + off) * H + h] + dyn[((size_t)t * 2 * k + (size_t)side * k + off) * G + g];
                s += w * hidden[(size_t)(t - off) * H + h];
            }
            out[(size_t)t * H + h] = s;
        }
    }
}

void DFlash2Draft::forward(const float* feat, int T, const float* block_emb, int B, const int* positions, float* out_hidden) {
    const int H = hidden_dim;
    // inject target features: fc (H x 5H) + rmsnorm
    std::vector<float> g0((size_t)T * H), g((size_t)T * H);
    linear(feat, T, n_target_layers * H, fc.data(), H, g0.data());
    rmsnorm(g0.data(), enc_norm.data(), T, H, eps, g.data());
    std::vector<std::vector<float>> injK(n_layer), injV(n_layer);
    std::vector<int> tpos(T); for (int t = 0; t < T; ++t) tpos[t] = t;
    for (int l = 0; l < n_layer; ++l) {
        auto& L = layers[l];
        injK[l].resize((size_t)T * n_kv * head_dim);
        injV[l].resize((size_t)T * n_kv * head_dim);
        linear(g.data(), T, H, L.wk.data(), n_kv * head_dim, injK[l].data());
        linear(g.data(), T, H, L.wv.data(), n_kv * head_dim, injV[l].data());
        std::vector<float> kn((size_t)T * n_kv * head_dim);
        rmsnorm_heads(injK[l].data(), L.k_norm.data(), T, n_kv, head_dim, eps, kn.data());
        rope_neox(kn.data(), T, n_kv, head_dim, tpos.data());
        injK[l].swap(kn);
    }
    std::vector<float> cur(block_emb, block_emb + (size_t)B * H);
    std::vector<float> x((size_t)B * H), normed((size_t)B * H), dyn((size_t)B * 512), conv((size_t)B * H);
    std::vector<float> Q((size_t)B * n_head * head_dim), K((size_t)B * n_kv * head_dim), V((size_t)B * n_kv * head_dim);
    std::vector<float> attn((size_t)B * n_head * head_dim), proj((size_t)B * H);
    std::vector<float> gate((size_t)B * n_ff), upv((size_t)B * n_ff), ff((size_t)B * H);
    for (int l = 0; l < n_layer; ++l) {
        auto& L = layers[l];
        rmsnorm(cur.data(), L.attn_norm.data(), B, H, eps, normed.data());
        linear(normed.data(), B, H, L.attn_conv_proj.data(), 512, dyn.data());
        conv_apply(normed.data(), dyn.data(), L.attn_conv_base.data(), 0, B, H, x.data());
        linear(x.data(), B, H, L.wq.data(), n_head * head_dim, Q.data());
        linear(x.data(), B, H, L.wk.data(), n_kv * head_dim, K.data());
        linear(x.data(), B, H, L.wv.data(), n_kv * head_dim, V.data());
        rmsnorm_heads(Q.data(), L.q_norm.data(), B, n_head, head_dim, eps, Q.data());
        rmsnorm_heads(K.data(), L.k_norm.data(), B, n_kv, head_dim, eps, K.data());
        rope_neox(Q.data(), B, n_head, head_dim, positions);
        rope_neox(K.data(), B, n_kv, head_dim, positions);
        int S = T + B;
        std::vector<float> Kall((size_t)S * n_kv * head_dim), Vall((size_t)S * n_kv * head_dim);
        memcpy(Kall.data(), injK[l].data(), (size_t)T * n_kv * head_dim * 4);
        memcpy(Kall.data() + (size_t)T * n_kv * head_dim, K.data(), (size_t)B * n_kv * head_dim * 4);
        memcpy(Vall.data(), injV[l].data(), (size_t)T * n_kv * head_dim * 4);
        memcpy(Vall.data() + (size_t)T * n_kv * head_dim, V.data(), (size_t)B * n_kv * head_dim * 4);
        float scale = 1.0f / sqrtf((float)head_dim);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < n_head; ++h) {
                int kvh = h / (n_head / n_kv);
                const float* q = Q.data() + ((size_t)b * n_head + h) * head_dim;
                // DFlash2 config is_causal=true: block token b attends to context [0,T) and block [0..b]
                int s_end = std::min(S, T + b + 1);
                std::vector<float> sc(s_end);
                float mx = -1e30f;
                for (int s = 0; s < s_end; ++s) {
                    const float* k = Kall.data() + ((size_t)s * n_kv + kvh) * head_dim;
                    float d = 0.f; for (int i = 0; i < head_dim; ++i) d += q[i] * k[i];
                    sc[s] = d * scale; if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0.f; for (int s = 0; s < s_end; ++s) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
                float* o = attn.data() + ((size_t)b * n_head + h) * head_dim;
                for (int i = 0; i < head_dim; ++i) o[i] = 0.f;
                for (int s = 0; s < s_end; ++s) {
                    float w = sc[s] / sum;
                    const float* v = Vall.data() + ((size_t)s * n_kv + kvh) * head_dim;
                    for (int i = 0; i < head_dim; ++i) o[i] += w * v[i];
                }
            }
        }
        linear(attn.data(), B, H, L.wo.data(), H, proj.data());
        conv_apply(proj.data(), dyn.data(), L.attn_conv_base.data(), 1, B, H, conv.data());
        for (int i = 0; i < B * H; ++i) cur[i] += conv[i];
        rmsnorm(cur.data(), L.ffn_norm.data(), B, H, eps, normed.data());
        linear(normed.data(), B, H, L.ffn_conv_proj.data(), 512, dyn.data());
        conv_apply(normed.data(), dyn.data(), L.ffn_conv_base.data(), 0, B, H, x.data());
        linear(x.data(), B, H, L.gate.data(), n_ff, gate.data());
        linear(x.data(), B, H, L.up.data(), n_ff, upv.data());
        for (int i = 0; i < B * n_ff; ++i) gate[i] = (gate[i] / (1.0f + expf(-fmaxf(-60.f, fminf(60.f, gate[i]))))) * upv[i];
        linear(gate.data(), B, n_ff, L.down.data(), H, ff.data());
        conv_apply(ff.data(), dyn.data(), L.ffn_conv_base.data(), 1, B, H, conv.data());
        for (int i = 0; i < B * H; ++i) cur[i] += conv[i];
    }
    rmsnorm(cur.data(), out_norm.data(), B, H, eps, out_hidden);
}
