#include "common.h"
#include "quant_ref.h"
#include "kernels.h"
#include "gguf.h"
#include "gpu.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <random>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <immintrin.h>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

struct Config {
    std::string model, tokens, tokens_file, dump_logits;
    int gen = 32, ctx = 4096, workers = 16;
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 1234; int eos_id = 120025; int prio = 1;
    bool bench = false, profile = false, gpu_only = false, gpu_nosync = false, preload = true, stats = false;
    int gpu_hot = -1;          // -1 auto, 0 disabled, >0 max slots
    int gpu_int8 = 1;          // quantize attention projections + lm_head to int8 on GPU
    int promo_budget = 48;     // max hot-expert promotions per token
    int prefill_batch = 64;    // batched prefill chunk size (0 = sequential decode-style prefill)
    std::string hot_load, hot_save;
};

static std::string tname(int l, const char* suffix) { char b[128]; snprintf(b, sizeof(b), "blk.%d.%s", l, suffix); return std::string(b); }

struct Layer {
    uint16_t *wqkv = nullptr, *wo = nullptr;           // FP16 path: wqkv [5120 x 2048] (Q|K|V)
    uint8_t *wqkv_q8 = nullptr, *wo_q8 = nullptr;      // int8 path (Q8_0-style blocks of 32: float scale + 32 int8)
    float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *gate_inp = nullptr;                          // [128 x 2048] F32
    std::vector<float> exp_bias;                        // host [128]
    uint16_t *sh_gateup = nullptr, *sh_down = nullptr;  // [1536 x 2048], [2048 x 768]
    uint16_t *kcache = nullptr, *vcache = nullptr;
    const uint8_t* gate_w = nullptr; const uint8_t* up_w = nullptr; const uint8_t* down_w = nullptr;
    int down_type = 0;
    size_t gate_expert_bytes = 0, down_expert_bytes = 0;
};

struct PrefillItem { int t; int slot; float wt; };
struct PrefillTask { const uint8_t* gate_w; const uint8_t* up_w; const uint8_t* down_w; int down_type; };
struct PrefillJob {
    const Q8KAct* xq;        // [T][8]
    float* slots;            // [T][8][2048] (host)
    const PrefillTask* tasks;
    const PrefillItem* items;
    const int* off;          // n_tasks + 1 offsets into items
    int n_tasks;
};

static inline __m256 exp256_ps(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(z, n);
    __m256 p = _mm256_set1_ps(0.0001540353039338161f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0013333558146428443f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129107628477f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550410866482158f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265069591007f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931471805599453f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
    ni = _mm256_slli_epi32(ni, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
}
static inline void swiglu_avx2(const float* g, const float* u, float* out, int n) {
    __m256 zero = _mm256_setzero_ps();
    __m256 one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < n; i += 8) {
        __m256 gv = _mm256_loadu_ps(g + i);
        __m256 e = exp256_ps(_mm256_sub_ps(zero, gv));
        __m256 r = _mm256_div_ps(gv, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(r, _mm256_loadu_ps(u + i)));
    }
}

struct WorkerPool {
    int n_workers = 16;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::atomic<int> gate_count[8];
    std::atomic<int> h_count[8];
    int gate_expected[8] = {0};
    int h_expected[8] = {0};
    int n_cpu = 0, tpe = 1;
    int e_start[9] = {0};   // e_start[e] = first worker index for expert e ; e_start[n_cpu] = active workers
    int e_parts[8] = {0};
    const uint8_t* gate_w[8]; const uint8_t* up_w[8]; const uint8_t* down_w[8];
    int down_type[8]; float weights[8];
    Q8KAct xq[8];
    // prefill mode (dynamic expert-task queue)
    int mode = 0;                 // 0 = decode, 1 = prefill
    const PrefillJob* pjob = nullptr;
    std::atomic<int> p_next{0};
    std::atomic<int> p_done{0};
    alignas(64) float gate_buf[8][768];
    alignas(64) float up_buf[8][768];
    alignas(64) float h_buf[8][768];
    alignas(64) float out_buf[8][2048];

    static inline void barrier_wait(std::atomic<int>& cnt, int target) {
        cnt.fetch_add(1, std::memory_order_release);
        cnt.notify_all();
        int cur = cnt.load(std::memory_order_acquire);
        while (cur < target) { cnt.wait(cur, std::memory_order_acquire); cur = cnt.load(std::memory_order_acquire); }
    }

    static void worker_main(WorkerPool* p, int w) {
        uint64_t seen = 0;
        while (true) {
            uint64_t g = p->job_gen.load(std::memory_order_acquire);
            while (g == seen) {
                if (p->stop.load(std::memory_order_acquire)) return;
                p->job_gen.wait(g, std::memory_order_acquire);
                g = p->job_gen.load(std::memory_order_acquire);
            }
            if (p->stop.load(std::memory_order_acquire)) return;
            seen = g;
            if (p->mode == 1) {
                const PrefillJob& J = *p->pjob;
                alignas(64) float gate[4][768], up[4][768], h[4][768], dout[4][2048];
                alignas(64) Q8KAct xqb[4 * 8];
                Q8KAct hq[4 * 3];
                while (true) {
                    int ti = p->p_next.fetch_add(1, std::memory_order_relaxed);
                    if (ti >= J.n_tasks) break;
                    const PrefillTask& T = J.tasks[ti];
                    int i0 = J.off[ti], i1 = J.off[ti + 1];
                    for (int ii = i0; ii < i1; ii += 4) {
                        int m = i1 - ii < 4 ? i1 - ii : 4;
                        for (int u = 0; u < m; ++u) memcpy(&xqb[u * 8], J.xq + (size_t)J.items[ii + u].t * 8, 8 * sizeof(Q8KAct));
                        gemv_q4k_q8k_multi(T.gate_w, xqb, &gate[0][0], 2048, 768, m);
                        gemv_q4k_q8k_multi(T.up_w, xqb, &up[0][0], 2048, 768, m);
                        for (int u = 0; u < m; ++u) swiglu_avx2(gate[u], up[u], h[u], 768);
                        for (int u = 0; u < m; ++u) quantize_q8k(h[u], 768, &hq[u * 3]);
                        if (T.down_type == 12) gemv_q4k_q8k_multi(T.down_w, hq, &dout[0][0], 768, 2048, m);
                        else gemv_q6k_q8k_multi(T.down_w, hq, &dout[0][0], 768, 2048, m);
                        for (int u = 0; u < m; ++u) {
                            const PrefillItem& it = J.items[ii + u];
                            float* dst = J.slots + ((size_t)it.t * 8 + it.slot) * 2048;
                            __m256 wv = _mm256_set1_ps(it.wt);
                            const float* src = dout[u];
                            for (int k = 0; k < 2048; k += 8) _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), wv));
                        }
                    }
                }
                int d = p->p_done.fetch_add(1, std::memory_order_release) + 1;
                if (d == p->n_workers) p->p_done.notify_all();
                continue;
            }
            int n_cpu = p->n_cpu;
            int e = 0;
            while (e < n_cpu && w >= p->e_start[e + 1]) ++e;
            if (e < n_cpu) {
                int part = w - p->e_start[e];
                int parts = p->e_parts[e];
                int r0 = part * 768 / parts, r1 = (part + 1) * 768 / parts;
                gemv_q4k_q8k_f32(p->gate_w[e] + (size_t)r0 * 8 * 144, p->xq, p->gate_buf[e] + r0, 2048, r1 - r0);
                gemv_q4k_q8k_f32(p->up_w[e] + (size_t)r0 * 8 * 144, p->xq, p->up_buf[e] + r0, 2048, r1 - r0);
                if (parts > 1) barrier_wait(p->gate_count[e], p->gate_expected[e]);
                float* gb = p->gate_buf[e]; float* ub = p->up_buf[e]; float* hb = p->h_buf[e];
                for (int i = r0; i < r1; ++i) { float v = gb[i]; hb[i] = (v / (1.0f + expf(-v))) * ub[i]; }
                if (parts > 1) barrier_wait(p->h_count[e], p->h_expected[e]);
                Q8KAct hq[3]; quantize_q8k(hb, 768, hq);
                int d0 = part * 2048 / parts, d1 = (part + 1) * 2048 / parts;
                size_t rb = (768 / 256) * (p->down_type[e] == 12 ? 144 : 210);
                if (p->down_type[e] == 12) gemv_q4k_q8k_f32(p->down_w[e] + (size_t)d0 * rb, hq, p->out_buf[e] + d0, 768, d1 - d0);
                else gemv_q6k_q8k_f32(p->down_w[e] + (size_t)d0 * rb, hq, p->out_buf[e] + d0, 768, d1 - d0);
                float wt = p->weights[e]; float* ob = p->out_buf[e];
                for (int i = d0; i < d1; ++i) ob[i] *= wt;
            }
            int d = p->done.fetch_add(1, std::memory_order_release) + 1;
            if (d == p->n_workers) p->done.notify_all();
        }
    }
    void start(int workers) {
        n_workers = workers;
        for (int i = 0; i < 8; ++i) { gate_count[i].store(0); h_count[i].store(0); }
        threads.reserve(n_workers);
        for (int w = 0; w < n_workers; ++w) threads.emplace_back(worker_main, this, w);
    }
    void stop_all() {
        stop.store(true, std::memory_order_release);
        job_gen.fetch_add(1, std::memory_order_release);
        job_gen.notify_all();
        for (auto& t : threads) if (t.joinable()) t.join();
        threads.clear();
    }
    void dispatch_prefill(const PrefillJob* J) {
        mode = 1; pjob = J; p_next.store(0, std::memory_order_relaxed); p_done.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        job_gen.notify_all();
    }
    void wait_prefill() {
        int d = p_done.load(std::memory_order_acquire);
        while (d < n_workers) { p_done.wait(d, std::memory_order_acquire); d = p_done.load(std::memory_order_acquire); }
    }
    void dispatch_async(int n_cpu_, const uint8_t* const gw[8], const uint8_t* const uw[8], const uint8_t* const dw[8], const int dt[8],
                        const float wt[8], const Q8KAct* xq_blocks) {
        mode = 0;
        n_cpu = n_cpu_;
        int base = n_workers / n_cpu, rem = n_workers % n_cpu;
        e_start[0] = 0;
        for (int e = 0; e < n_cpu; ++e) {
            e_parts[e] = base + (e < rem ? 1 : 0);
            e_start[e + 1] = e_start[e] + e_parts[e];
            gate_w[e] = gw[e]; up_w[e] = uw[e]; down_w[e] = dw[e]; down_type[e] = dt[e]; weights[e] = wt[e];
            gate_expected[e] = gate_count[e].load(std::memory_order_relaxed) + e_parts[e];
            h_expected[e] = h_count[e].load(std::memory_order_relaxed) + e_parts[e];
        }
        tpe = e_parts[0];
        memcpy(xq, xq_blocks, sizeof(Q8KAct) * 8);
        done.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        job_gen.notify_all();
    }
    void wait_done() {
        int d = done.load(std::memory_order_acquire);
        while (d < n_workers) { done.wait(d, std::memory_order_acquire); d = done.load(std::memory_order_acquire); }
    }
};

struct alignas(16) HotUpload { HotPlan plan; Q8KAct xq[8]; };

struct Engine {
    Config cfg;
    GgufFile gf;
    int n_layer = 48, n_embd = 2048, n_ff = 6912, n_head = 32, n_head_kv = 4, head_dim = 128;
    int n_expert = 128, n_expert_used = 8, n_ff_exp = 768, n_ff_shexp = 768, vocab = 120832;
    float eps = 1e-5f, rope_theta = 11158840.f, expert_scale = 2.826f;
    bool expert_norm = true;
    std::vector<Layer> layers;
    uint16_t *w0_gateup = nullptr, *w0_down = nullptr, *wout = nullptr;
    uint8_t *wout_q8 = nullptr, *d_x8 = nullptr;
    float *output_norm = nullptr, *inv_freq = nullptr;
    const uint8_t* tok_embd = nullptr;
    // workspace
    float *d_hidden = nullptr, *d_normed = nullptr, *d_qkv = nullptr, *d_attn_ctx = nullptr, *d_proj = nullptr, *d_ffn_x = nullptr;
    float *d_router = nullptr, *d_gateup_out = nullptr, *d_sh_h = nullptr, *d_sh_out = nullptr, *d_dense_gateup = nullptr, *d_dense_h = nullptr, *d_logits = nullptr;
    float *h_x = nullptr, *h_router = nullptr, *h_expert_sum = nullptr, *d_expert_sum_map = nullptr, *h_logits = nullptr, *h_embed = nullptr;
    float *d_x_host_map = nullptr, *d_router_host_map = nullptr;
    int *h_flag = nullptr, *d_flag_map = nullptr;
    int *h_wait_target = nullptr, *d_wait_target_map = nullptr, *h_cpu_ready = nullptr, *d_cpu_ready_map = nullptr;
    int seq_expected = 0, wait_seq = 0;
    int *h_pos_seq = nullptr, *d_pos_seq = nullptr;
    cudaStream_t stream = nullptr; cudaEvent_t ev_router = nullptr;
    WorkerPool pool;
    std::vector<cudaGraphExec_t> g_layer;
    cudaGraphExec_t g_layer0 = nullptr, g_final = nullptr;
    int max_ctx = 4096;
    double t_router_wait = 0, t_select = 0, t_cpu_moe = 0, t_embed = 0, t_finish = 0, t_final = 0, t_promo = 0;
    std::mt19937_64 rng{1234};
    std::vector<int> expert_counts; int total_expert_picks = 0;
    // GPU hot-expert cache
    size_t hot_slot_bytes = HOT_SLOT_BYTES;
    int n_slots = 0;
    uint8_t* d_hot_cache = nullptr;
    HotPlan* h_plans = nullptr;
    HotPlan* d_plans = nullptr;
    HotUpload* h_upload = nullptr;
    HotUpload* d_upload = nullptr;
    float *d_hot_gate = nullptr, *d_hot_up = nullptr, *d_hot_h = nullptr, *d_hot_down = nullptr, *d_hot_moe = nullptr, *d_xq_hot = nullptr, *d_xq_hot_h = nullptr;
    std::vector<cudaGraphExec_t> g_hot;
    std::vector<int> hot_slot_of, hot_ecnt;
    std::vector<int> hot_free;
    int promo_budget = 48;
    long long hot_picks_total = 0, all_picks_total = 0, hot_promotions = 0;
    int hot_victim = -1, hot_victim_cnt = 0;
    uint8_t* hot_stage = nullptr; int hot_stage_n = 32, hot_stage_next = 0;
    std::vector<cudaEvent_t> hot_stage_ev;
    // batched prefill buffers
    int batch_max = 0;
    float *d_b_hidden = nullptr, *d_b_normed = nullptr, *d_b_qkv = nullptr, *d_b_attn_ctx = nullptr, *d_b_proj = nullptr, *d_b_ffn_x = nullptr;
    float *d_b_router = nullptr, *d_b_gateup = nullptr, *d_b_dense_gateup = nullptr, *d_b_dense_h = nullptr, *d_b_shared_out = nullptr, *d_b_sum = nullptr;
    float *h_b_embed = nullptr, *h_b_router = nullptr, *h_b_ffn_x = nullptr, *h_b_sum = nullptr;
    std::vector<float> h_b_slots;
    std::vector<Q8KAct> h_b_xq;
    std::vector<PrefillTask> p_tasks;
    std::vector<PrefillItem> p_items;
    std::vector<int> p_off;
    cudaEvent_t ev_b = nullptr;
    HotBItem* h_hotb_items = nullptr; HotBItem* d_hotb_items = nullptr;
    int* h_hotb_toff = nullptr; int* d_hotb_toff = nullptr;
    uint8_t *d_hotb_xq = nullptr, *d_hotb_xq_h = nullptr;
    float *d_hotb_gate = nullptr, *d_hotb_up = nullptr, *d_hotb_down = nullptr, *d_hotb_moe = nullptr;
    double pb_l0 = 0, pb_gpu = 0, pb_sel = 0, pb_pool = 0, pb_red = 0; int pb_layers = 0, pb_chunks = 0;
    long long pf_hot = 0, pf_all = 0, pf_hot_gpu = 0;

    static const GgufTensor* need(const GgufFile& g, const std::string& name) {
        const GgufTensor* t = g.tensor(name); if (!t) { fprintf(stderr, "missing tensor: %s\n", name.c_str()); exit(1); } return t;
    }
    void upload_half_into(const std::string& name, size_t n_expected, uint16_t* dst, size_t elem_offset) {
        const GgufTensor* t = need(gf, name);
        if (t->n_elements != n_expected) { fprintf(stderr, "tensor %s has %llu elements, expected %zu\n", name.c_str(), (unsigned long long)t->n_elements, n_expected); exit(1); }
        const int blk = ggml_blck_size(t->type), tsz = ggml_type_size(t->type);
        const int64_t chunk = (1 << 22);
        std::vector<uint16_t> stage((size_t)chunk);
        const uint8_t* src = gf.tensor_ptr(t);
        int64_t done = 0;
        while (done < (int64_t)n_expected) {
            int64_t cnt = std::min<int64_t>(chunk, (int64_t)n_expected - done); cnt = cnt / blk * blk;
            dequant_to_f16(t->type, src + (done / blk) * tsz, stage.data(), cnt);
            CK(cudaMemcpy(dst + elem_offset + done, stage.data(), (size_t)cnt * 2, cudaMemcpyHostToDevice));
            done += cnt;
        }
    }
    uint16_t* upload_half(const std::string& name, size_t n_expected) {
        uint16_t* d = nullptr; CK(cudaMalloc(&d, n_expected * 2));
        upload_half_into(name, n_expected, d, 0); return d;
    }
    float* upload_f32(const std::string& name, size_t n_expected) {
        const GgufTensor* t = need(gf, name);
        if (t->type != 0 || t->n_elements != n_expected) { fprintf(stderr, "tensor %s unexpected type/size\n", name.c_str()); exit(1); }
        float* d = nullptr; CK(cudaMalloc(&d, n_expected * 4)); CK(cudaMemcpy(d, gf.tensor_ptr(t), n_expected * 4, cudaMemcpyHostToDevice)); return d;
    }
    void upload_q8_into(const std::string& name, size_t n_expected, uint8_t* dst, size_t byte_offset) {
        const GgufTensor* t = need(gf, name);
        if (t->n_elements != n_expected) { fprintf(stderr, "tensor %s has %llu elements, expected %zu\n", name.c_str(), (unsigned long long)t->n_elements, n_expected); exit(1); }
        const int blk = ggml_blck_size(t->type), tsz = ggml_type_size(t->type);
        const int64_t chunk = (1 << 21);
        std::vector<float> stage((size_t)chunk);
        std::vector<uint8_t> qbuf; qbuf.reserve((size_t)(n_expected / 32) * 36);
        const uint8_t* src = gf.tensor_ptr(t);
        int64_t done = 0;
        while (done < (int64_t)n_expected) {
            int64_t cnt = std::min<int64_t>(chunk, (int64_t)n_expected - done); cnt = cnt / 32 * 32;
            dequant_to_f32(t->type, src + (done / blk) * tsz, stage.data(), cnt);
            for (int64_t b = 0; b < cnt; b += 32) {
                float amax = 0; for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(stage[b + i]));
                float d = amax / 127.0f; float id = d > 0 ? 1.0f / d : 0.0f;
                uint8_t rec[36]; memcpy(rec, &d, 4);
                for (int i = 0; i < 32; ++i) { int v = (int)lrintf(stage[b + i] * id); if (v > 127) v = 127; if (v < -127) v = -127; rec[4 + i] = (uint8_t)(int8_t)v; }
                qbuf.insert(qbuf.end(), rec, rec + 36);
            }
            done += cnt;
        }
        CK(cudaMemcpy(dst + byte_offset, qbuf.data(), qbuf.size(), cudaMemcpyHostToDevice));
    }
    uint8_t* upload_q8(const std::string& name, size_t n_expected) {
        uint8_t* d = nullptr; CK(cudaMalloc(&d, (n_expected / 32) * 36));
        upload_q8_into(name, n_expected, d, 0);
        return d;
    }
    void hot_promote_now(int l, int e, int slot, bool async) {
        Layer& L = layers[l];
        uint8_t* dst = d_hot_cache + (size_t)slot * hot_slot_bytes;
        const uint8_t* g = L.gate_w + (size_t)e * L.gate_expert_bytes;
        const uint8_t* u = L.up_w + (size_t)e * L.gate_expert_bytes;
        const uint8_t* d = L.down_w + (size_t)e * L.down_expert_bytes;
        if (async) {
            size_t total = HOT_DOWN_OFF + L.down_expert_bytes;
            int si = hot_stage_next; hot_stage_next = (hot_stage_next + 1) % hot_stage_n;
            CK(cudaEventSynchronize(hot_stage_ev[si]));
            uint8_t* st = hot_stage + (size_t)si * HOT_SLOT_BYTES;
            memcpy(st, g, HOT_GATE_BYTES);
            memcpy(st + HOT_UP_OFF, u, HOT_GATE_BYTES);
            memcpy(st + HOT_DOWN_OFF, d, L.down_expert_bytes);
            CK(cudaMemcpyAsync(dst, st, total, cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(hot_stage_ev[si], stream));
        } else {
            CK(cudaMemcpy(dst, g, HOT_GATE_BYTES, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst + HOT_UP_OFF, u, HOT_GATE_BYTES, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst + HOT_DOWN_OFF, d, L.down_expert_bytes, cudaMemcpyHostToDevice));
        }
    }
    void load_hot_profile(const std::string& path) {
        FILE* f = fopen(path.c_str(), "r");
        if (!f) return;
        char line[256]; int loaded = 0;
        while (fgets(line, sizeof(line), f)) {
            int l, e, c;
            if (sscanf(line, "%d %d %d", &l, &e, &c) != 3) continue;
            if (l < 1 || l >= n_layer || e < 0 || e >= 128) continue;
            int idx = l * 128 + e;
            if (hot_slot_of[idx] >= 0) continue;
            if (hot_free.empty()) break;
            int slot = hot_free.back(); hot_free.pop_back();
            hot_slot_of[idx] = slot;
            hot_ecnt[idx] = 5;
            hot_promote_now(l, e, slot, false);
            loaded++;
        }
        fclose(f);
        if (loaded) printf("[hot] preloaded %d experts from %s\n", loaded, path.c_str());
    }
    void save_hot_profile(const std::string& path) {
        if (path.empty() || n_slots <= 0) return;
        std::vector<std::pair<int, int>> v;
        for (int idx = 0; idx < n_layer * 128; ++idx) if (hot_slot_of[idx] >= 0 || hot_ecnt[idx] > 0) v.push_back({hot_ecnt[idx], idx});
        std::sort(v.begin(), v.end(), [](const std::pair<int,int>& a, const std::pair<int,int>& b) { return a.first > b.first; });
        FILE* f = fopen(path.c_str(), "w");
        if (!f) return;
        int n = 0;
        for (auto& pr : v) { if (n >= n_slots) break; fprintf(f, "%d %d %d\n", pr.second / 128, pr.second % 128, pr.first); ++n; }
        fclose(f);
        printf("[hot] saved %d hot experts to %s\n", n, path.c_str());
    }
    static void reduce_into(float* dst, const float (*src)[2048], int n) {
        for (int i = 0; i < 2048; ++i) dst[i] = 0.f;
        for (int e = 0; e < n; ++e) { const float* ob = src[e]; for (int i = 0; i < 2048; ++i) dst[i] += ob[i]; }
    }
    void load(const Config& c) {
        cfg = c; max_ctx = c.ctx; rng.seed(c.seed); expert_counts.assign((size_t)48 * 128, 0);
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string err; if (!gf.open(c.model.c_str(), err)) { fprintf(stderr, "open model failed: %s\n", err.c_str()); exit(1); }
        std::string arch = gf.get_s("general.architecture");
        if (arch != "hy_v3") { fprintf(stderr, "unsupported architecture: %s\n", arch.c_str()); exit(1); }
        const std::string P = "hy_v3.";
        n_layer = (int)gf.get_i(P + "block_count", 48); n_embd = (int)gf.get_i(P + "embedding_length", 2048); n_ff = (int)gf.get_i(P + "feed_forward_length", 6912);
        n_head = (int)gf.get_i(P + "attention.head_count", 32); n_head_kv = (int)gf.get_i(P + "attention.head_count_kv", 4); head_dim = (int)gf.get_i(P + "attention.key_length", 128);
        n_expert = (int)gf.get_i(P + "expert_count", 128); n_expert_used = (int)gf.get_i(P + "expert_used_count", 8);
        n_ff_exp = (int)gf.get_i(P + "expert_feed_forward_length", 768); n_ff_shexp = (int)gf.get_i(P + "expert_shared_feed_forward_length", 768);
        eps = (float)gf.get_f(P + "attention.layer_norm_rms_epsilon", 1e-5); rope_theta = (float)gf.get_f(P + "rope.freq_base", 11158840.0);
        expert_scale = (float)gf.get_f(P + "expert_weights_scale", 2.826); expert_norm = gf.get_b(P + "expert_weights_norm", true);
        const GgufTensor* te = need(gf, "token_embd.weight"); tok_embd = gf.tensor_ptr(te); vocab = (int)te->dims[1];
        if (head_dim != 128 || n_embd != 2048 || n_ff_exp != 768 || n_ff_shexp != 768 || n_expert != 128 || n_expert_used != 8 || n_ff != 6912 || n_head != 32 || n_head_kv != 4) {
            fprintf(stderr, "model geometry mismatch for this specialized build\n"); exit(1);
        }
        printf("[load] arch=%s layers=%d embd=%d heads=%d/%d hd=%d experts=%d(top%d,ffn=%d,shared=%d) vocab=%d eps=%.2g theta=%.0f scale=%.3f norm=%d ctx=%d\n",
               arch.c_str(), n_layer, n_embd, n_head, n_head_kv, head_dim, n_expert, n_expert_used, n_ff_exp, n_ff_shexp, vocab, eps, rope_theta, expert_scale, (int)expert_norm, max_ctx);
        CK(cudaStreamCreate(&stream)); CK(cudaEventCreate(&ev_router));
        layers.resize(n_layer);
        const size_t kv_bytes = (size_t)n_head_kv * max_ctx * head_dim * 2;
        const size_t qkv_rows = (size_t)(n_head + 2 * n_head_kv) * head_dim; // 5120
        for (int l = 0; l < n_layer; ++l) {
            Layer& L = layers[l];
            if (cfg.gpu_int8) {
                size_t qb = (size_t)n_head * head_dim * n_embd / 32 * 36, kb = (size_t)n_head_kv * head_dim * n_embd / 32 * 36;
                CK(cudaMalloc(&L.wqkv_q8, 2 * qb + 2 * kb));
                upload_q8_into(tname(l, "attn_q.weight"), (size_t)n_head * head_dim * n_embd, L.wqkv_q8, 0);
                upload_q8_into(tname(l, "attn_k.weight"), (size_t)n_head_kv * head_dim * n_embd, L.wqkv_q8, qb);
                upload_q8_into(tname(l, "attn_v.weight"), (size_t)n_head_kv * head_dim * n_embd, L.wqkv_q8, qb + kb);
                L.wo_q8 = upload_q8(tname(l, "attn_output.weight"), (size_t)n_embd * (n_head * head_dim));
            } else {
                CK(cudaMalloc(&L.wqkv, qkv_rows * n_embd * 2));
                upload_half_into(tname(l, "attn_q.weight"), (size_t)n_head * head_dim * n_embd, L.wqkv, 0);
                upload_half_into(tname(l, "attn_k.weight"), (size_t)n_head_kv * head_dim * n_embd, L.wqkv, (size_t)n_head * head_dim * n_embd);
                upload_half_into(tname(l, "attn_v.weight"), (size_t)n_head_kv * head_dim * n_embd, L.wqkv, (size_t)(n_head + n_head_kv) * head_dim * n_embd);
                L.wo = upload_half(tname(l, "attn_output.weight"), (size_t)n_embd * (n_head * head_dim));
            }
            L.attn_norm = upload_f32(tname(l, "attn_norm.weight"), n_embd);
            L.ffn_norm = upload_f32(tname(l, "ffn_norm.weight"), n_embd);
            L.q_norm = upload_f32(tname(l, "attn_q_norm.weight"), head_dim);
            L.k_norm = upload_f32(tname(l, "attn_k_norm.weight"), head_dim);
            CK(cudaMalloc(&L.kcache, kv_bytes)); CK(cudaMalloc(&L.vcache, kv_bytes));
            if (l == 0) {
                CK(cudaMalloc(&w0_gateup, (size_t)2 * n_ff * n_embd * 2));
                upload_half_into(tname(0, "ffn_gate.weight"), (size_t)n_ff * n_embd, w0_gateup, 0);
                upload_half_into(tname(0, "ffn_up.weight"), (size_t)n_ff * n_embd, w0_gateup, (size_t)n_ff * n_embd);
                w0_down = upload_half(tname(0, "ffn_down.weight"), (size_t)n_embd * n_ff);
            } else {
                L.gate_inp = upload_f32(tname(l, "ffn_gate_inp.weight"), (size_t)n_expert * n_embd);
                const GgufTensor* tb = need(gf, tname(l, "exp_probs_b"));
                if (tb->type != 0 || tb->n_elements != (uint64_t)n_expert) { fprintf(stderr, "bad exp_probs_b at layer %d\n", l); exit(1); }
                L.exp_bias.resize(n_expert); memcpy(L.exp_bias.data(), gf.tensor_ptr(tb), n_expert * 4);
                CK(cudaMalloc(&L.sh_gateup, (size_t)2 * n_ff_shexp * n_embd * 2));
                upload_half_into(tname(l, "ffn_gate_shexp.weight"), (size_t)n_ff_shexp * n_embd, L.sh_gateup, 0);
                upload_half_into(tname(l, "ffn_up_shexp.weight"), (size_t)n_ff_shexp * n_embd, L.sh_gateup, (size_t)n_ff_shexp * n_embd);
                L.sh_down = upload_half(tname(l, "ffn_down_shexp.weight"), (size_t)n_embd * n_ff_shexp);
                const GgufTensor* tg = need(gf, tname(l, "ffn_gate_exps.weight"));
                const GgufTensor* tu = need(gf, tname(l, "ffn_up_exps.weight"));
                const GgufTensor* td = need(gf, tname(l, "ffn_down_exps.weight"));
                if (tg->type != 12 || tu->type != 12 || tg->n_elements != (uint64_t)n_expert * n_ff_exp * n_embd || tu->n_elements != (uint64_t)n_expert * n_ff_exp * n_embd) { fprintf(stderr, "unexpected expert tensor types at layer %d\n", l); exit(1); }
                L.gate_w = gf.tensor_ptr(tg); L.up_w = gf.tensor_ptr(tu); L.down_w = gf.tensor_ptr(td); L.down_type = (int)td->type;
                L.gate_expert_bytes = (size_t)n_ff_exp * (n_embd / 256) * 144;
                L.down_expert_bytes = (size_t)n_embd * (n_ff_exp / 256) * (td->type == 12 ? 144 : 210);
                if (td->n_elements != (uint64_t)n_expert * n_embd * n_ff_exp || (td->type != 12 && td->type != 14)) { fprintf(stderr, "unexpected down expert tensor at layer %d\n", l); exit(1); }
            }
            if ((l + 1) % 12 == 0) { printf("[load] layer %d/%d done\n", l + 1, n_layer); fflush(stdout); }
        }
        output_norm = upload_f32("output_norm.weight", n_embd);
        if (cfg.gpu_int8) wout_q8 = upload_q8("output.weight", (size_t)vocab * n_embd);
        else wout = upload_half("output.weight", (size_t)vocab * n_embd);
        CK(cudaMalloc(&d_x8, 4096 / 32 * 36));
        std::vector<float> hf(head_dim / 2); for (int i = 0; i < head_dim / 2; ++i) hf[i] = powf(rope_theta, -2.0f * i / head_dim);
        CK(cudaMalloc(&inv_freq, hf.size() * 4)); CK(cudaMemcpy(inv_freq, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        // workspace
        CK(cudaMalloc(&d_hidden, n_embd * 4)); CK(cudaMalloc(&d_normed, n_embd * 4));
        CK(cudaMalloc(&d_qkv, qkv_rows * 4)); CK(cudaMalloc(&d_attn_ctx, n_head * head_dim * 4)); CK(cudaMalloc(&d_proj, n_embd * 4)); CK(cudaMalloc(&d_ffn_x, n_embd * 4));
        CK(cudaMalloc(&d_router, n_expert * 4)); CK(cudaMalloc(&d_gateup_out, 2 * n_ff_shexp * 4)); CK(cudaMalloc(&d_sh_h, n_ff_shexp * 4)); CK(cudaMalloc(&d_sh_out, n_embd * 4));
        CK(cudaMalloc(&d_dense_gateup, 2 * n_ff * 4)); CK(cudaMalloc(&d_dense_h, n_ff * 4)); CK(cudaMalloc(&d_logits, (size_t)vocab * 4));
        CK(cudaMallocHost(&h_logits, (size_t)vocab * 4)); CK(cudaMallocHost(&h_embed, n_embd * 4));
        CK(cudaHostAlloc(&h_expert_sum, n_embd * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_expert_sum_map, h_expert_sum, 0));
        CK(cudaHostAlloc(&h_x, n_embd * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_x_host_map, h_x, 0));
        CK(cudaHostAlloc(&h_router, n_expert * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_router_host_map, h_router, 0));
        CK(cudaHostAlloc(&h_flag, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_flag_map, h_flag, 0)); *h_flag = 0;
        CK(cudaHostAlloc(&h_wait_target, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_wait_target_map, h_wait_target, 0)); *h_wait_target = 0;
        CK(cudaHostAlloc(&h_cpu_ready, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_cpu_ready_map, h_cpu_ready, 0)); *h_cpu_ready = 0;
        if (cfg.preload) {
            auto tp0 = std::chrono::high_resolution_clock::now();
            struct Range { const uint8_t* p; size_t n; }; std::vector<Range> ranges;
            for (int l = 1; l < n_layer; ++l) { ranges.push_back({layers[l].gate_w, (size_t)n_expert * layers[l].gate_expert_bytes}); ranges.push_back({layers[l].up_w, (size_t)n_expert * layers[l].gate_expert_bytes}); ranges.push_back({layers[l].down_w, (size_t)n_expert * layers[l].down_expert_bytes}); }
            std::atomic<size_t> next{0}; std::vector<std::thread> pre_th;
            for (int t = 0; t < 8; ++t) pre_th.emplace_back([&]() {
                volatile uint8_t sink = 0;
                for (size_t i = next.fetch_add(1); i < ranges.size(); i = next.fetch_add(1)) { const uint8_t* p = ranges[i].p; size_t n = ranges[i].n; for (size_t off = 0; off < n; off += 4096) sink ^= p[off]; }
            });
            for (auto& th : pre_th) th.join();
            auto tp1 = std::chrono::high_resolution_clock::now();
            printf("[load] preloaded expert pages in %.2fs\n", std::chrono::duration<double>(tp1 - tp0).count());
        }
        CK(cudaMallocHost(&h_pos_seq, 8)); CK(cudaMalloc(&d_pos_seq, 8));
        // ---- GPU hot-expert cache ----
        hot_slot_of.assign((size_t)n_layer * 128, -1);
        hot_ecnt.assign((size_t)n_layer * 128, 0);
        promo_budget = cfg.promo_budget;
        {
            size_t freeb0 = 0, totb0 = 0; CK(cudaMemGetInfo(&freeb0, &totb0));
            long long avail = (long long)freeb0 - 330LL * 1024 * 1024;
            int auto_slots = avail > 0 ? (int)(avail / (long long)hot_slot_bytes) : 0;
            if (cfg.gpu_hot == 0) n_slots = 0; else if (cfg.gpu_hot > 0) n_slots = std::min(cfg.gpu_hot, auto_slots); else n_slots = std::min(700, auto_slots);
            if (n_slots < 0) n_slots = 0;
            CK(cudaMalloc(&d_plans, sizeof(HotPlan) * n_layer)); CK(cudaMemset(d_plans, 0, sizeof(HotPlan) * n_layer));
            CK(cudaMallocHost(&h_plans, sizeof(HotPlan) * n_layer)); memset(h_plans, 0, sizeof(HotPlan) * n_layer);
            CK(cudaMalloc(&d_upload, sizeof(HotUpload) * n_layer)); CK(cudaMemset(d_upload, 0, sizeof(HotUpload) * n_layer));
            CK(cudaMallocHost(&h_upload, sizeof(HotUpload) * n_layer)); memset(h_upload, 0, sizeof(HotUpload) * n_layer);
            CK(cudaMalloc(&d_hot_gate, 8 * 768 * 4)); CK(cudaMalloc(&d_hot_up, 8 * 768 * 4)); CK(cudaMalloc(&d_hot_h, 8 * 768 * 4));
            CK(cudaMalloc(&d_hot_down, 8 * 2048 * 4)); CK(cudaMalloc(&d_hot_moe, 2048 * 4)); CK(cudaMalloc(&d_xq_hot, 8 * 384)); CK(cudaMalloc(&d_xq_hot_h, 8 * 3 * 384)); CK(cudaMemset(d_xq_hot, 0, 8 * 384)); CK(cudaMemset(d_xq_hot_h, 0, 8 * 3 * 384));
            size_t cache_bytes = (size_t)n_slots * hot_slot_bytes;
            if (cache_bytes > 0) CK(cudaMalloc(&d_hot_cache, cache_bytes));
            for (int i = n_slots - 1; i >= 0; --i) hot_free.push_back(i);
            CK(cudaMallocHost(&hot_stage, (size_t)hot_stage_n * HOT_SLOT_BYTES));
            hot_stage_ev.resize(hot_stage_n);
            for (int i = 0; i < hot_stage_n; ++i) CK(cudaEventCreateWithFlags(&hot_stage_ev[i], cudaEventDisableTiming));
            printf("[hot] gpu expert cache slots=%d (%.0f MiB), promo_budget=%d/token\n", n_slots, cache_bytes / 1048576.0, promo_budget);
            if (!cfg.hot_load.empty() && n_slots > 0) load_hot_profile(cfg.hot_load);
        }
        if (cfg.prefill_batch > 0) {
            batch_max = std::min(cfg.prefill_batch, 128);
            size_t B = (size_t)batch_max;
            CK(cudaMalloc(&d_b_hidden, B * n_embd * 4));
            CK(cudaMalloc(&d_b_normed, B * n_embd * 4));
            CK(cudaMalloc(&d_b_qkv, B * qkv_rows * 4));
            CK(cudaMalloc(&d_b_attn_ctx, B * n_head * head_dim * 4));
            CK(cudaMalloc(&d_b_proj, B * n_embd * 4));
            CK(cudaMalloc(&d_b_ffn_x, B * n_embd * 4));
            CK(cudaMalloc(&d_b_router, B * n_expert * 4));
            CK(cudaMalloc(&d_b_gateup, B * 2 * n_ff_shexp * 4));
            CK(cudaMalloc(&d_b_dense_gateup, B * 2 * n_ff * 4));
            CK(cudaMalloc(&d_b_dense_h, B * n_ff * 4));
            CK(cudaMalloc(&d_b_shared_out, B * n_embd * 4));
            CK(cudaMalloc(&d_b_sum, B * n_embd * 4));
            CK(cudaMallocHost(&h_b_embed, B * n_embd * 4));
            CK(cudaMallocHost(&h_b_router, B * n_expert * 4));
            CK(cudaMallocHost(&h_b_ffn_x, B * n_embd * 4));
            CK(cudaMallocHost(&h_b_sum, B * n_embd * 4));
            CK(cudaEventCreate(&ev_b));
            {
                size_t NI = B * 8;
                CK(cudaMalloc(&d_hotb_xq, B * 8 * 384));
                CK(cudaMalloc(&d_hotb_xq_h, NI * 3 * 384));
                CK(cudaMalloc(&d_hotb_gate, NI * 768 * 4));
                CK(cudaMalloc(&d_hotb_up, NI * 768 * 4));
                CK(cudaMalloc(&d_hotb_down, NI * 2048 * 4));
                CK(cudaMalloc(&d_hotb_moe, B * 2048 * 4));
                CK(cudaMalloc(&d_hotb_items, NI * sizeof(HotBItem)));
                CK(cudaMalloc(&d_hotb_toff, (B + 1) * 4));
                CK(cudaMallocHost(&h_hotb_items, NI * sizeof(HotBItem)));
                CK(cudaMallocHost(&h_hotb_toff, (B + 1) * 4));
            }
            h_b_slots.resize(B * 8 * n_embd);
            h_b_xq.resize(B * 8);
            p_tasks.reserve(128);
            p_items.reserve(B * 8);
            p_off.resize(129);
            double mb = (double)(B * (n_embd * 7 + qkv_rows + n_head * head_dim + n_expert + 2 * n_ff_shexp + 2 * n_ff + n_ff) * 4) / 1048576.0;
            printf("[prefill] batch buffers for T<=%d (%.1f MiB GPU), prompt chunking enabled\n", batch_max, mb);
        }
        build_graphs();
        pool.start(cfg.workers);
        size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
        auto t1 = std::chrono::high_resolution_clock::now();
        PROCESS_MEMORY_COUNTERS_EX pmc{}; pmc.cb = sizeof(pmc); GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc));
        printf("[load] done in %.2fs, GPU mem free %.0f MiB / %.0f MiB, workers=%d, working set %.1f GiB\n", std::chrono::duration<double>(t1 - t0).count(), freeb / 1048576.0, totalb / 1048576.0, cfg.workers, pmc.WorkingSetSize / 1073741824.0);
    }

    void embed_token(int token, int pos) {
        (void)pos;
        const uint8_t* row = tok_embd + (size_t)token * n_embd * 2;
        for (int i = 0; i < n_embd; ++i) { uint32_t u = (uint32_t)row[2 * i] | ((uint32_t)row[2 * i + 1] << 8); u <<= 16; memcpy(&h_embed[i], &u, 4); }
        CK(cudaMemcpyAsync(d_hidden, h_embed, n_embd * 4, cudaMemcpyHostToDevice, stream));
    }
    void select_experts(const float* logits, const float* bias, int* ids, float* weights) {
        struct Cand { float sel, p; int idx; };
        Cand top[8];
        for (int j = 0; j < 8; ++j) top[j] = { -1e30f, 0.f, 0 };
        for (int i = 0; i < n_expert; ++i) {
            float p = 1.0f / (1.0f + expf(-logits[i]));
            float sel = p + bias[i];
            if (top[7].sel > sel || (top[7].sel == sel && top[7].idx < i)) continue; // not better than current 8th
            int pos = 7;
            while (pos > 0 && (top[pos - 1].sel < sel || (top[pos - 1].sel == sel && top[pos - 1].idx > i))) { top[pos] = top[pos - 1]; --pos; }
            top[pos] = { sel, p, i };
        }
        float sum = 0.f; for (int j = 0; j < n_expert_used; ++j) sum += top[j].p;
        for (int j = 0; j < n_expert_used; ++j) { ids[j] = top[j].idx; weights[j] = (expert_norm ? (top[j].p / sum) : top[j].p) * expert_scale; }
    }
    void cap_begin() { CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); }
    cudaGraphExec_t cap_end() { cudaGraph_t g = nullptr; CK(cudaStreamEndCapture(stream, &g)); cudaGraphExec_t ex = nullptr; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g)); return ex; }
    void attn_qkv(Layer& L) {
        if (L.wqkv_q8) { gpu_quant_x8(d_normed, d_x8, n_embd, stream); gpu_gemv_q8i(L.wqkv_q8, d_x8, d_qkv, 5120, n_embd, stream); }
        else gpu_gemv_half(L.wqkv, d_normed, d_qkv, 5120, 2048, stream);
    }
    void attn_wo(Layer& L) {
        if (L.wo_q8) { gpu_quant_x8(d_attn_ctx, d_x8, n_head * head_dim, stream); gpu_gemv_q8i(L.wo_q8, d_x8, d_proj, n_embd, n_head * head_dim, stream); }
        else gpu_gemv_half(L.wo, d_attn_ctx, d_proj, n_embd, n_head * head_dim, stream);
    }
    void lm_head() {
        if (wout_q8) { gpu_quant_x8(d_normed, d_x8, n_embd, stream); gpu_gemv_q8i(wout_q8, d_x8, d_logits, vocab, n_embd, stream); }
        else gpu_gemv_half(wout, d_normed, d_logits, vocab, n_embd, stream);
    }
    void enqueue_attn_block(int l) {
        Layer& L = layers[l];
        attn_qkv(L);
        gpu_qknorm_rope_kv(d_qkv, d_qkv + 4096, d_qkv + 4608, L.q_norm, L.k_norm, inv_freq, d_pos_seq, L.kcache, L.vcache, n_head, n_head_kv, head_dim, max_ctx, eps, stream);
        gpu_attention(d_qkv, L.kcache, L.vcache, d_attn_ctx, d_pos_seq, n_head, n_head_kv, head_dim, max_ctx, 1.0f / sqrtf((float)head_dim), stream);
        attn_wo(L);
        gpu_add_rmsnorm(d_hidden, d_proj, L.ffn_norm, d_ffn_x, n_embd, eps, stream);
        gpu_gemv_f32(L.gate_inp, d_ffn_x, d_router, n_expert, n_embd, stream);
        gpu_copy_router_signal(d_router, d_ffn_x, d_router_host_map, d_x_host_map, d_flag_map, n_expert, n_embd, stream);
    }
    void enqueue_shared_block(int l) {
        Layer& L = layers[l];
        gpu_gemv_half(L.sh_gateup, d_ffn_x, d_gateup_out, 2 * n_ff_shexp, n_embd, stream);
        gpu_swiglu_split(d_gateup_out, d_sh_h, n_ff_shexp, stream);
        gpu_gemv_half(L.sh_down, d_sh_h, d_sh_out, n_embd, n_ff_shexp, stream);
    }
    void warmup_kernels() {
        h_pos_seq[0] = 0; h_pos_seq[1] = 1;
        CK(cudaMemcpyAsync(d_pos_seq, h_pos_seq, 8, cudaMemcpyHostToDevice, stream));
        Layer& L = layers[0];
        gpu_rmsnorm(d_hidden, L.attn_norm, d_normed, n_embd, eps, stream);
        attn_qkv(L);
        gpu_qknorm_rope_kv(d_qkv, d_qkv + 4096, d_qkv + 4608, L.q_norm, L.k_norm, inv_freq, d_pos_seq, L.kcache, L.vcache, n_head, n_head_kv, head_dim, max_ctx, eps, stream);
        gpu_attention(d_qkv, L.kcache, L.vcache, d_attn_ctx, d_pos_seq, n_head, n_head_kv, head_dim, max_ctx, 1.0f / sqrtf((float)head_dim), stream);
        attn_wo(L);
        gpu_add_rmsnorm(d_hidden, d_proj, L.ffn_norm, d_ffn_x, n_embd, eps, stream);
        gpu_gemv_half(w0_gateup, d_ffn_x, d_dense_gateup, 2 * n_ff, n_embd, stream);
        gpu_swiglu_split(d_dense_gateup, d_dense_h, n_ff, stream);
        gpu_gemv_half(w0_down, d_dense_h, d_proj, n_embd, n_ff, stream);
        gpu_add_rmsnorm(d_hidden, d_proj, layers[1].attn_norm, d_normed, n_embd, eps, stream);
        gpu_gemv_f32(layers[1].gate_inp, d_ffn_x, d_router, n_expert, n_embd, stream);
        gpu_copy_router_signal(d_router, d_ffn_x, d_router_host_map, d_x_host_map, d_flag_map, n_expert, n_embd, stream);
        gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
        gpu_gemv_half(layers[1].sh_gateup, d_ffn_x, d_gateup_out, 2 * n_ff_shexp, n_embd, stream);
        gpu_swiglu_split(d_gateup_out, d_sh_h, n_ff_shexp, stream);
        gpu_gemv_half(layers[1].sh_down, d_sh_h, d_sh_out, n_embd, n_ff_shexp, stream);
        gpu_add_moe_shared_rmsnorm(d_hidden, d_expert_sum_map, d_sh_out, d_hot_moe, layers[2].attn_norm, d_normed, n_embd, eps, 1, stream);
        gpu_hot_stage(d_plans, d_hot_cache, hot_slot_bytes, d_xq_hot, d_xq_hot_h, d_hot_gate, d_hot_up, d_hot_h, d_hot_down, d_hot_moe, 12, stream);
        gpu_hot_stage(d_plans, d_hot_cache, hot_slot_bytes, d_xq_hot, d_xq_hot_h, d_hot_gate, d_hot_up, d_hot_h, d_hot_down, d_hot_moe, 14, stream);
        lm_head();
        CK(cudaStreamSynchronize(stream));
        *h_flag = 0; seq_expected = 0; *h_wait_target = 0; *h_cpu_ready = 0; wait_seq = 0;
    }
    void build_graphs() {
        auto tg0 = std::chrono::high_resolution_clock::now();
        gpu_prepare(); warmup_kernels();
        Layer& L0 = layers[0];
        cap_begin();
        CK(cudaMemcpyAsync(d_pos_seq, h_pos_seq, 8, cudaMemcpyHostToDevice, stream));
        gpu_rmsnorm(d_hidden, L0.attn_norm, d_normed, n_embd, eps, stream);
        attn_qkv(L0);
        gpu_qknorm_rope_kv(d_qkv, d_qkv + 4096, d_qkv + 4608, L0.q_norm, L0.k_norm, inv_freq, d_pos_seq, L0.kcache, L0.vcache, n_head, n_head_kv, head_dim, max_ctx, eps, stream);
        gpu_attention(d_qkv, L0.kcache, L0.vcache, d_attn_ctx, d_pos_seq, n_head, n_head_kv, head_dim, max_ctx, 1.0f / sqrtf((float)head_dim), stream);
        attn_wo(L0);
        gpu_add_rmsnorm(d_hidden, d_proj, L0.ffn_norm, d_ffn_x, n_embd, eps, stream);
        gpu_gemv_half(w0_gateup, d_ffn_x, d_dense_gateup, 2 * n_ff, n_embd, stream);
        gpu_swiglu_split(d_dense_gateup, d_dense_h, n_ff, stream);
        gpu_gemv_half(w0_down, d_dense_h, d_proj, n_embd, n_ff, stream);
        gpu_add_rmsnorm(d_hidden, d_proj, layers[1].attn_norm, d_normed, n_embd, eps, stream);
        g_layer0 = cap_end();
        g_layer.assign(n_layer, nullptr);
        for (int l = 1; l < n_layer; ++l) {
            cap_begin();
            CK(cudaMemcpyAsync(d_pos_seq, h_pos_seq, 8, cudaMemcpyHostToDevice, stream));
            if (l >= 2) { gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream); gpu_add_moe_shared_rmsnorm(d_hidden, d_expert_sum_map, d_sh_out, d_hot_moe, layers[l].attn_norm, d_normed, n_embd, eps, 1, stream); }
            enqueue_attn_block(l);
            enqueue_shared_block(l);
            g_layer[l] = cap_end();
        }
        cap_begin();
        gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
        gpu_add_moe_shared_rmsnorm(d_hidden, d_expert_sum_map, d_sh_out, d_hot_moe, output_norm, d_normed, n_embd, eps, 1, stream);
        lm_head();
        CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, stream));
        g_final = cap_end();
        g_hot.assign(n_layer, nullptr);
        for (int l = 1; l < n_layer; ++l) {
            cap_begin();
            gpu_hot_stage(&d_upload[l].plan, d_hot_cache, hot_slot_bytes, d_upload[l].xq, d_xq_hot_h, d_hot_gate, d_hot_up, d_hot_h, d_hot_down, d_hot_moe, layers[l].down_type, stream);
            g_hot[l] = cap_end();
        }
        auto tg1 = std::chrono::high_resolution_clock::now();
        printf("[load] CUDA graphs built in %.2fs (%d layer graphs + layer0 + final + hot)\n", std::chrono::duration<double>(tg1 - tg0).count(), n_layer - 1);
    }

    void prefill_chunk(const int* tokens, int start_pos, int T, bool do_lm_head) {
        using pclk = std::chrono::high_resolution_clock;
        pb_chunks++;
        auto p0 = pclk::now();
        for (int t = 0; t < T; ++t) {
            const uint8_t* row = tok_embd + (size_t)tokens[t] * n_embd * 2;
            float* dst = h_b_embed + (size_t)t * n_embd;
            for (int i = 0; i < n_embd; ++i) { uint32_t u = (uint32_t)row[2 * i] | ((uint32_t)row[2 * i + 1] << 8); u <<= 16; memcpy(&dst[i], &u, 4); }
        }
        CK(cudaMemcpyAsync(d_b_hidden, h_b_embed, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, stream));
        const float attn_scale = 1.0f / sqrtf((float)head_dim);
        {
            Layer& L = layers[0];
            gpu_b_rmsnorm(d_b_hidden, L.attn_norm, d_b_normed, T, n_embd, eps, stream);
            if (L.wqkv_q8) gpu_b_gemm_q8i(L.wqkv_q8, d_b_normed, d_b_qkv, T, 5120, n_embd, stream);
            else gpu_b_gemm_half(L.wqkv, d_b_normed, d_b_qkv, T, 5120, n_embd, stream);
            gpu_b_qknorm_rope_kv(d_b_qkv, L.q_norm, L.k_norm, inv_freq, L.kcache, L.vcache, T, start_pos, max_ctx, eps, stream);
            gpu_b_attention(d_b_qkv, L.kcache, L.vcache, d_b_attn_ctx, T, start_pos, max_ctx, attn_scale, stream);
            if (L.wo_q8) gpu_b_gemm_q8i(L.wo_q8, d_b_attn_ctx, d_b_proj, T, n_embd, n_head * head_dim, stream);
            else gpu_b_gemm_half(L.wo, d_b_attn_ctx, d_b_proj, T, n_embd, n_head * head_dim, stream);
            gpu_b_add_rmsnorm(d_b_hidden, d_b_proj, L.ffn_norm, d_b_ffn_x, T, n_embd, eps, stream);
            gpu_b_gemm_half(w0_gateup, d_b_ffn_x, d_b_dense_gateup, T, 2 * n_ff, n_embd, stream);
            gpu_b_swiglu(d_b_dense_gateup, d_b_dense_h, T, n_ff, stream);
            gpu_b_gemm_half(w0_down, d_b_dense_h, d_b_proj, T, n_embd, n_ff, stream);
            gpu_b_add_rmsnorm(d_b_hidden, d_b_proj, layers[1].attn_norm, d_b_normed, T, n_embd, eps, stream);
        }
        pb_l0 += std::chrono::duration<double>(pclk::now() - p0).count();
        for (int l = 1; l < n_layer; ++l) {
            auto q0 = pclk::now();
            Layer& L = layers[l];
            if (L.wqkv_q8) gpu_b_gemm_q8i(L.wqkv_q8, d_b_normed, d_b_qkv, T, 5120, n_embd, stream);
            else gpu_b_gemm_half(L.wqkv, d_b_normed, d_b_qkv, T, 5120, n_embd, stream);
            gpu_b_qknorm_rope_kv(d_b_qkv, L.q_norm, L.k_norm, inv_freq, L.kcache, L.vcache, T, start_pos, max_ctx, eps, stream);
            gpu_b_attention(d_b_qkv, L.kcache, L.vcache, d_b_attn_ctx, T, start_pos, max_ctx, attn_scale, stream);
            if (L.wo_q8) gpu_b_gemm_q8i(L.wo_q8, d_b_attn_ctx, d_b_proj, T, n_embd, n_head * head_dim, stream);
            else gpu_b_gemm_half(L.wo, d_b_attn_ctx, d_b_proj, T, n_embd, n_head * head_dim, stream);
            gpu_b_add_rmsnorm(d_b_hidden, d_b_proj, L.ffn_norm, d_b_ffn_x, T, n_embd, eps, stream);
            gpu_b_router(L.gate_inp, d_b_ffn_x, d_b_router, T, n_embd, n_expert, stream);
            CK(cudaMemcpyAsync(h_b_router, d_b_router, (size_t)T * n_expert * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(h_b_ffn_x, d_b_ffn_x, (size_t)T * n_embd * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaEventRecord(ev_b, stream));
            gpu_b_gemm_half(L.sh_gateup, d_b_ffn_x, d_b_gateup, T, 2 * n_ff_shexp, n_embd, stream);
            gpu_b_swiglu(d_b_gateup, d_b_dense_h, T, n_ff_shexp, stream);
            gpu_b_gemm_half(L.sh_down, d_b_dense_h, d_b_shared_out, T, n_embd, n_ff_shexp, stream);
            CK(cudaEventSynchronize(ev_b));
            auto q1 = pclk::now(); pb_gpu += std::chrono::duration<double>(q1 - q0).count();
            // select experts; split hot-GPU vs CPU picks
            int sel[128 * 8]; float selw[128 * 8];
            unsigned char cpu_mask[128];
            int counts[128] = {0};
            int n_hot_items = 0;
            const bool use_hot = (n_slots > 0) && !cfg.gpu_only;
            for (int t = 0; t < T; ++t) {
                int ids[8]; float wt[8];
                select_experts(h_b_router + (size_t)t * n_expert, L.exp_bias.data(), ids, wt);
                if (cfg.stats) for (int j = 0; j < 8; ++j) { expert_counts[(size_t)l * 128 + ids[j]]++; total_expert_picks++; }
                if (!cfg.gpu_only && n_slots > 0) for (int j = 0; j < 8; ++j) { int ex = ids[j]; hot_ecnt[l * 128 + ex]++; pf_all++; if (hot_slot_of[l * 128 + ex] >= 0) pf_hot++; }
                h_hotb_toff[t] = n_hot_items;
                unsigned mask = 0;
                for (int j = 0; j < 8; ++j) {
                    int ex = ids[j]; int idx = l * 128 + ex;
                    sel[t * 8 + j] = ex; selw[t * 8 + j] = wt[j];
                    int hslot = use_hot ? hot_slot_of[idx] : -1;
                    if (hslot >= 0) { h_hotb_items[n_hot_items++] = HotBItem{ hslot, t, j, wt[j] }; }
                    else { mask |= (1u << j); counts[ex]++; }
                }
                cpu_mask[t] = (unsigned char)mask;
                quantize_q8k(h_b_ffn_x + (size_t)t * n_embd, n_embd, &h_b_xq[(size_t)t * 8]);
            }
            h_hotb_toff[T] = n_hot_items;
            if (n_hot_items > 0) pf_hot_gpu += n_hot_items;
            int order[128]; int n_tasks = 0, total_cpu = 0;
            for (int ex = 0; ex < 128; ++ex) { if (counts[ex] > 0) order[n_tasks++] = ex; total_cpu += counts[ex]; }
            std::sort(order, order + n_tasks, [&](int a, int b) { return counts[a] > counts[b]; });
            p_tasks.resize(n_tasks); p_items.resize(total_cpu); p_off.resize(n_tasks + 1);
            int cursor[128]; p_off[0] = 0;
            for (int ti = 0; ti < n_tasks; ++ti) {
                int ex = order[ti];
                p_tasks[ti].gate_w = L.gate_w + (size_t)ex * L.gate_expert_bytes;
                p_tasks[ti].up_w = L.up_w + (size_t)ex * L.gate_expert_bytes;
                p_tasks[ti].down_w = L.down_w + (size_t)ex * L.down_expert_bytes;
                p_tasks[ti].down_type = L.down_type;
                cursor[ex] = p_off[ti];
                p_off[ti + 1] = p_off[ti] + counts[ex];
            }
            for (int t = 0; t < T; ++t) {
                unsigned mask = cpu_mask[t];
                for (int j = 0; j < 8; ++j) if (mask & (1u << j)) {
                    int ex = sel[t * 8 + j];
                    p_items[cursor[ex]++] = PrefillItem{ t, j, selw[t * 8 + j] };
                }
            }
            PrefillJob job;
            job.xq = h_b_xq.data(); job.slots = h_b_slots.data();
            job.tasks = p_tasks.data(); job.items = p_items.data(); job.off = p_off.data(); job.n_tasks = n_tasks;
            auto q2 = pclk::now(); pb_sel += std::chrono::duration<double>(q2 - q1).count();
            if (n_tasks > 0) pool.dispatch_prefill(&job);
            if (n_hot_items > 0) {
                CK(cudaMemcpyAsync(d_hotb_items, h_hotb_items, (size_t)n_hot_items * sizeof(HotBItem), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_hotb_toff, h_hotb_toff, (size_t)(T + 1) * 4, cudaMemcpyHostToDevice, stream));
                gpu_b_hot_prefill(d_hotb_items, n_hot_items, d_hot_cache, hot_slot_bytes, d_b_ffn_x, d_hotb_xq, d_hotb_xq_h,
                                  d_hotb_gate, d_hotb_up, d_hotb_down, d_hotb_toff, d_hotb_moe, T, L.down_type, stream);
            }
            if (n_tasks > 0) pool.wait_prefill();
            auto q3 = pclk::now(); pb_pool += std::chrono::duration<double>(q3 - q2).count();
            for (int t = 0; t < T; ++t) {
                const float* base = h_b_slots.data() + (size_t)t * 8 * n_embd;
                float* dst = h_b_sum + (size_t)t * n_embd;
                unsigned mask = cpu_mask[t];
                for (int i = 0; i < n_embd; i += 8) {
                    __m256 s = _mm256_setzero_ps();
                    for (int j = 0; j < 8; ++j) if (mask & (1u << j)) s = _mm256_add_ps(s, _mm256_loadu_ps(base + (size_t)j * n_embd + i));
                    _mm256_storeu_ps(dst + i, s);
                }
            }
            CK(cudaMemcpyAsync(d_b_sum, h_b_sum, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, stream));
            const float* next_norm = (l + 1 < n_layer) ? layers[l + 1].attn_norm : output_norm;
            gpu_b_finish(d_b_hidden, d_b_sum, (n_hot_items > 0 ? d_hotb_moe : nullptr), d_b_shared_out, next_norm, d_b_normed, T, n_embd, eps, 1, stream);
            pb_red += std::chrono::duration<double>(pclk::now() - q3).count();
            pb_layers++;
        }
        if (do_lm_head) {
            CK(cudaMemcpyAsync(d_normed, d_b_normed + (size_t)(T - 1) * n_embd, (size_t)n_embd * 4, cudaMemcpyDeviceToDevice, stream));
            lm_head();
            CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, stream));
        }
        CK(cudaStreamSynchronize(stream));
    }

    int forward_token(int token, int pos, bool do_sample) {
        using clk = std::chrono::high_resolution_clock;
        auto te0 = clk::now();
        embed_token(token, pos);
        h_pos_seq[0] = pos; h_pos_seq[1] = pos + 1;
        CK(cudaGraphLaunch(g_layer0, stream));
        if (cfg.profile) t_embed += std::chrono::duration<double>(clk::now() - te0).count();
        if (cfg.gpu_nosync) {
            *h_wait_target = 1; *h_cpu_ready = 1;
            for (int l = 1; l < n_layer; ++l) CK(cudaGraphLaunch(g_layer[l], stream));
            CK(cudaGraphLaunch(g_final, stream)); CK(cudaStreamSynchronize(stream));
            *h_wait_target = 0; *h_cpu_ready = 0;
            return 0;
        }
        promo_budget = cfg.promo_budget;
        CK(cudaGraphLaunch(g_layer[1], stream));
        {
            auto ta = clk::now();
            int exp = ++seq_expected;
            while (*(volatile int*)h_flag != exp) { _mm_pause(); }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (cfg.profile) t_router_wait += std::chrono::duration<double>(clk::now() - ta).count();
        }
        for (int l = 1; l < n_layer; ++l) {
            Layer& L = layers[l];
            auto tb = clk::now();
            int ids[8]; float wt[8];
            select_experts(h_router, L.exp_bias.data(), ids, wt);
            if (cfg.stats) { for (int j = 0; j < 8; ++j) { expert_counts[(size_t)l * 128 + ids[j]]++; total_expert_picks++; } }
            // ---- hot cache decisions (counts, promotion, eviction) ----
            if (!cfg.gpu_only && n_slots > 0) {
                for (int j = 0; j < 8; ++j) hot_ecnt[l * 128 + ids[j]]++;
                if (promo_budget > 0) {
                    int cand[8], nc = 0;
                    for (int j = 0; j < 8; ++j) {
                        int ex = ids[j]; int idx = l * 128 + ex;
                        if (hot_slot_of[idx] >= 0 || hot_ecnt[idx] < 3) continue;
                        bool dup = false; for (int q = 0; q < nc; ++q) if (cand[q] == ex) dup = true;
                        if (!dup) cand[nc++] = ex;
                    }
                    std::sort(cand, cand + nc, [&](int a, int b) { return hot_ecnt[l * 128 + a] > hot_ecnt[l * 128 + b]; });
                    for (int c = 0; c < nc && promo_budget > 0; ++c) {
                        int ex = cand[c]; int idx = l * 128 + ex;
                        if (!hot_free.empty()) {
                            int slot = hot_free.back(); hot_free.pop_back();
                            auto tp0 = std::chrono::high_resolution_clock::now();
                            hot_slot_of[idx] = slot; hot_promote_now(l, ex, slot, true); promo_budget--; hot_promotions++;
                            t_promo += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tp0).count();
                        } else {
                            if (hot_victim < 0 || hot_slot_of[hot_victim] < 0) {
                                int vc = INT_MAX; hot_victim = -1;
                                for (int k = 0; k < n_layer * 128; ++k) { int s = hot_slot_of[k]; if (s >= 0 && hot_ecnt[k] < vc) { vc = hot_ecnt[k]; hot_victim = k; } }
                                hot_victim_cnt = vc;
                            }
                            if (hot_victim >= 0 && hot_ecnt[idx] >= 2 * hot_victim_cnt + 6) {
                                int slot = hot_slot_of[hot_victim]; hot_slot_of[hot_victim] = -1; hot_victim = -1;
                                auto tp0 = std::chrono::high_resolution_clock::now();
                                hot_slot_of[idx] = slot; hot_promote_now(l, ex, slot, true); promo_budget--; hot_promotions++;
                                t_promo += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tp0).count();
                            }
                        }
                    }
                }
            }
            // ---- split 8 picks into GPU-cached and CPU experts ----
            HotUpload& hu = h_upload[l]; HotPlan& hp = hu.plan; hp.n = 0;
            int n_cpu = 0;
            const uint8_t* gw[8]; const uint8_t* uw[8]; const uint8_t* dw[8]; int dt[8]; float wtc[8];
            for (int j = 0; j < 8; ++j) {
                int ex = ids[j]; int idx = l * 128 + ex;
                int slot = (cfg.gpu_only || cfg.gpu_nosync) ? -1 : hot_slot_of[idx];
                if (slot >= 0) { hp.e[hp.n].slot = slot; hp.e[hp.n].weight = wt[j]; hp.n++; hot_picks_total++; }
                else {
                    gw[n_cpu] = L.gate_w + (size_t)ex * L.gate_expert_bytes;
                    uw[n_cpu] = L.up_w + (size_t)ex * L.gate_expert_bytes;
                    dw[n_cpu] = L.down_w + (size_t)ex * L.down_expert_bytes;
                    dt[n_cpu] = L.down_type; wtc[n_cpu] = wt[j];
                    n_cpu++;
                }
                all_picks_total++;
            }
            if (cfg.gpu_only) { hp.n = 0; n_cpu = 0; }
            quantize_q8k(h_x, n_embd, hu.xq);
            auto tc = clk::now();
            if (n_cpu > 0) pool.dispatch_async(n_cpu, gw, uw, dw, dt, wtc, hu.xq);
            // single combined upload (plan + xq) and launch GPU hot-expert graph (after any promotion copies enqueued above)
            CK(cudaMemcpyAsync(d_upload + l, &hu, sizeof(HotUpload), cudaMemcpyHostToDevice, stream));
            CK(cudaGraphLaunch(g_hot[l], stream));
            int T = ++wait_seq;
            *h_wait_target = T;
            if (l + 1 < n_layer) CK(cudaGraphLaunch(g_layer[l + 1], stream));
            else CK(cudaGraphLaunch(g_final, stream));
            if (n_cpu > 0) { pool.wait_done(); reduce_into(h_expert_sum, pool.out_buf, n_cpu); }
            else { for (int i = 0; i < n_embd; ++i) h_expert_sum[i] = 0.f; }
            std::atomic_thread_fence(std::memory_order_release);
            *h_cpu_ready = T;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            auto td = clk::now();
            if (cfg.profile) { t_select += std::chrono::duration<double>(tc - tb).count(); t_cpu_moe += std::chrono::duration<double>(td - tc).count(); }
            if (l + 1 < n_layer) {
                auto ta = clk::now();
                int exp = ++seq_expected;
                while (*(volatile int*)h_flag != exp) { _mm_pause(); }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (cfg.profile) t_router_wait += std::chrono::duration<double>(clk::now() - ta).count();
            } else {
                auto tf0 = clk::now();
                CK(cudaStreamSynchronize(stream));
                if (cfg.profile) t_final += std::chrono::duration<double>(clk::now() - tf0).count();
            }
        }
        (void)do_sample; return 0;
    }

    int sample(int* ids_out, float* weights_out) {
        (void)ids_out; (void)weights_out;
        if (cfg.temp <= 0.0f) { int best = 0; float bv = h_logits[0]; for (int i = 1; i < vocab; ++i) if (h_logits[i] > bv) { bv = h_logits[i]; best = i; } return best; }
        struct VI { float v; int i; }; static std::vector<VI> v; v.resize(vocab);
        for (int i = 0; i < vocab; ++i) v[i] = { h_logits[i] / cfg.temp, i };
        int k = cfg.top_k > 0 ? std::min(cfg.top_k, vocab) : vocab;
        if (k < vocab) std::partial_sort(v.begin(), v.begin() + k, v.end(), [](const VI& a, const VI& b) { return a.v > b.v; });
        else std::sort(v.begin(), v.end(), [](const VI& a, const VI& b) { return a.v > b.v; });
        float mx = v[0].v; double sum = 0; std::vector<double> probs(k);
        for (int i = 0; i < k; ++i) { probs[i] = exp((double)(v[i].v - mx)); sum += probs[i]; }
        int n = k; if (cfg.top_p < 1.0f) { double acc = 0; for (int i = 0; i < k; ++i) { acc += probs[i] / sum; n = i + 1; if (acc >= cfg.top_p) break; } }
        double acc = 0; for (int i = 0; i < n; ++i) acc += probs[i];
        std::uniform_real_distribution<double> U(0.0, acc); double r = U(rng), c = 0; int pick = v[0].i;
        for (int i = 0; i < n; ++i) { c += probs[i]; if (r <= c) { pick = v[i].i; break; } }
        return pick;
    }
    void shutdown() { pool.stop_all(); if (stream) cudaStreamSynchronize(stream); }
};

static std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out; const char* p = s.c_str();
    while (*p) { while (*p && !(*p >= '0' && *p <= '9') && *p != '-') ++p; if (!*p) break; char* e; long v = strtol(p, &e, 10); out.push_back((int)v); p = e; }
    return out;
}

int main(int argc, char** argv) {
    Config cfg;
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--model") cfg.model = next();
        else if (a == "--tokens") cfg.tokens = next();
        else if (a == "--tokens-file") cfg.tokens_file = next();
        else if (a == "--gen") cfg.gen = atoi(next().c_str());
        else if (a == "--ctx") cfg.ctx = atoi(next().c_str());
        else if (a == "--workers") cfg.workers = atoi(next().c_str());
        else if (a == "--temp") cfg.temp = (float)atof(next().c_str());
        else if (a == "--top-p") cfg.top_p = (float)atof(next().c_str());
        else if (a == "--top-k") cfg.top_k = atoi(next().c_str());
        else if (a == "--seed") cfg.seed = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--eos") cfg.eos_id = atoi(next().c_str());
        else if (a == "--bench") cfg.bench = true;
        else if (a == "--profile") cfg.profile = true;
        else if (a == "--gpu-only") cfg.gpu_only = true;
        else if (a == "--gpu-nosync") cfg.gpu_nosync = true;
        else if (a == "--no-preload") cfg.preload = false;
        else if (a == "--dump-logits") cfg.dump_logits = next();
        else if (a == "--stats") cfg.stats = true;
        else if (a == "--gpu-hot") cfg.gpu_hot = atoi(next().c_str());
        else if (a == "--gpu-int8") cfg.gpu_int8 = atoi(next().c_str());
        else if (a == "--promo-budget") cfg.promo_budget = atoi(next().c_str());
        else if (a == "--hot-load") cfg.hot_load = next();
        else if (a == "--hot-save") cfg.hot_save = next();
        else if (a == "--prio") cfg.prio = atoi(next().c_str());
        else if (a == "--prefill-batch") cfg.prefill_batch = atoi(next().c_str());
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (cfg.prio >= 2) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    else if (cfg.prio <= 0) SetPriorityClass(GetCurrentProcess(), NORMAL_PRIORITY_CLASS);
    if (cfg.model.empty()) { fprintf(stderr, "usage: moe-forge --model <gguf> --tokens \"1 2 3\" [--gen N] [--ctx 4096] [--workers 16] [--temp 0] [--prefill-batch 64] [--bench] [--profile]\n"); return 1; }
    if (cfg.workers != 8 && cfg.workers != 16) { fprintf(stderr, "--workers must be 8 or 16\n"); return 1; }
    if (cfg.ctx < 64 || cfg.ctx > 8192) { fprintf(stderr, "--ctx must be in [64, 8192]\n"); return 1; }
    std::vector<int> prompt = parse_tokens(cfg.tokens);
    if (!cfg.tokens_file.empty()) { FILE* f = fopen(cfg.tokens_file.c_str(), "rb"); if (!f) { perror("tokens file"); return 1; } std::string all; char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof(buf), f)) > 0) all.append(buf, n); fclose(f); auto more = parse_tokens(all); prompt.insert(prompt.end(), more.begin(), more.end()); }
    if (prompt.empty()) { fprintf(stderr, "no prompt tokens given (--tokens)\n"); return 1; }
    if ((int)prompt.size() + cfg.gen > cfg.ctx) { fprintf(stderr, "prompt+gen exceeds ctx\n"); return 1; }
    Engine eng; eng.load(cfg);
    auto t0 = std::chrono::high_resolution_clock::now();
    if (cfg.prefill_batch > 0 && eng.batch_max > 0 && prompt.size() > 1) {
        for (size_t s = 0; s < prompt.size(); s += (size_t)eng.batch_max) {
            int T = (int)std::min((size_t)eng.batch_max, prompt.size() - s);
            bool last = (s + (size_t)T == prompt.size());
            eng.prefill_chunk(prompt.data() + s, (int)s, T, last);
        }
    } else {
        for (size_t i = 0; i < prompt.size(); ++i) eng.forward_token(prompt[i], (int)i, i + 1 == prompt.size());
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double pdt = std::chrono::duration<double>(t1 - t0).count();
    printf("[prefill] %zu tokens in %.3fs (%.2f tok/s)\n", prompt.size(), pdt, prompt.size() / pdt);
    if (cfg.profile && eng.pb_chunks > 0) {
        double nl = (double)eng.pb_layers;
        printf("[prefill-profile] chunks=%d, per layer avg (%.2f layers*chunks): layer0=%.2f ms, gpu-attn+router=%.2f ms, select+quant=%.2f ms, cpu-pool-moe=%.2f ms, reduce+finish=%.2f ms\n",
            eng.pb_chunks, nl, eng.pb_l0 / eng.pb_chunks * 1000.0, eng.pb_gpu / nl * 1000.0, eng.pb_sel / nl * 1000.0, eng.pb_pool / nl * 1000.0, eng.pb_red / nl * 1000.0);
        printf("[prefill-hot] cache hits %lld / %lld (%.1f%%)\n", eng.pf_hot, eng.pf_all, eng.pf_all ? 100.0 * eng.pf_hot / eng.pf_all : 0.0);
        printf("[prefill-hot-gpu] offloaded %lld expert-token evals to GPU hot cache\n", eng.pf_hot_gpu);
    }
    if (!cfg.dump_logits.empty()) { FILE* f = fopen(cfg.dump_logits.c_str(), "wb"); fwrite(eng.h_logits, 4, eng.vocab, f); fclose(f); printf("[dump] logits written to %s\n", cfg.dump_logits.c_str()); }
    int pos = (int)prompt.size();
    int tok = eng.sample(nullptr, nullptr);
    if (!cfg.bench && cfg.gen > 0) {
        printf("[gen]");
        for (int g = 0; g < cfg.gen; ++g) {
            if (tok == cfg.eos_id) break;
            printf(" %d", tok);
            if (g + 1 == cfg.gen) break;
            eng.forward_token(tok, pos++, true); tok = eng.sample(nullptr, nullptr);
        }
        printf("\n");
    } else if (cfg.bench) {
        eng.t_router_wait = eng.t_select = eng.t_cpu_moe = eng.t_embed = eng.t_finish = eng.t_final = eng.t_promo = 0;
        auto tb0 = std::chrono::high_resolution_clock::now();
        for (int g = 0; g < cfg.gen; ++g) { eng.forward_token(tok, pos++, true); tok = eng.sample(nullptr, nullptr); }
        auto tb1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(tb1 - tb0).count();
        printf("[bench] gen=%d time=%.3fs  %.2f tok/s  (%.1f ms/token)\n", cfg.gen, dt, cfg.gen / dt, dt * 1000.0 / cfg.gen);
        if (cfg.profile) printf("[profile] per-token: gpu-attn+flag=%.2f ms, select+quant=%.2f ms (promo=%.2f ms), cpu-moe=%.2f ms, embed=%.2f ms, final+sync=%.2f ms\n",
            eng.t_router_wait * 1000.0 / cfg.gen, eng.t_select * 1000.0 / cfg.gen, eng.t_promo * 1000.0 / cfg.gen, eng.t_cpu_moe * 1000.0 / cfg.gen, eng.t_embed * 1000.0 / cfg.gen, eng.t_final * 1000.0 / cfg.gen);
    }
    if (cfg.stats) {
        std::vector<int> sorted = eng.expert_counts; std::sort(sorted.begin(), sorted.end(), std::greater<int>());
        int tot = eng.total_expert_picks; long long cum = 0;
        printf("[stats] total picks=%d (%.1f per token), nonzero experts=%d\n", tot, tot / (double)(cfg.gen + 1), (int)std::count_if(sorted.begin(), sorted.end(), [](int v){return v>0;}));
        for (int k : {64, 128, 160, 200, 256, 320, 400, 512, 768}) { cum = 0; for (int i = 0; i < k && i < (int)sorted.size(); ++i) cum += sorted[i]; printf("[stats] top %4d experts cover %.1f%% of picks (top count=%d)\n", k, 100.0 * cum / tot, sorted[0]); }
    }
    if (cfg.stats || cfg.profile) printf("[hot] gpu-cached picks %lld / %lld (%.1f%%), slots=%d, promotions=%lld\n", eng.hot_picks_total, eng.all_picks_total, eng.all_picks_total ? 100.0 * eng.hot_picks_total / eng.all_picks_total : 0.0, eng.n_slots, eng.hot_promotions);
    if (!cfg.hot_save.empty()) eng.save_hot_profile(cfg.hot_save);
    eng.shutdown();
    return 0;
}
