#include "common.h"
#include "quant_ref.h"
#include "kernels.h"
#include "gguf.h"
#include "gpu.h"
#include "gpu_qwen4.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <sstream>
#include <iostream>
#include <random>
#include <functional>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

struct Config {
    std::string model, model2, tokens, tokens_file, dump_logits;
    int gen = 32, ctx = 4096, workers = 8, prio = 2;
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 1234; int eos_id = 248046;
    bool bench = false, profile = false, stats = false, selftest = false, preload = true, no_hot = false, serve = false;
    int gpu_hot = -1, promo_budget = 48;
    std::string hot_load, hot_save, cold_load, cold_save;
};

// ---------------- expert thread pool ----------------
struct ExpertPool {
    int n = 8;
    std::vector<std::thread> th;
    std::mutex mu; std::condition_variable cv_start, cv_done;
    std::function<void(int)> fn;
    uint64_t gen = 0; int done = 0; bool stop = false;
    void start(int nw, bool high_threads) {
        n = nw; th.reserve(n);
        for (int i = 0; i < n; ++i) th.emplace_back([this, i, high_threads]() { worker(i, high_threads); });
    }
    void worker(int id, bool high_threads) {
        if (high_threads) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)> f;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return gen != seen || stop; });
                if (stop) return;
                seen = gen; f = fn;
            }
            f(id);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++done == n) cv_done.notify_one();
            }
        }
    }
    void start_job(const std::function<void(int)>& f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = f; done = 0; gen++;
        }
        cv_start.notify_all();
    }
    void wait_job() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done == n; });
        fn = nullptr;
    }
    void run(const std::function<void(int)>& f) { start_job(f); wait_job(); }
    void stop_all() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; gen++; }
        cv_start.notify_all();
        for (auto& t : th) if (t.joinable()) t.join();
        th.clear();
    }
};

struct QLayer {
    float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    uint8_t *hc_attn_up = nullptr, *hc_attn_down_inj = nullptr, *hc_ffn_up = nullptr, *hc_ffn_down_inj = nullptr;
    float *gate_inp = nullptr;
    float *gate_inp_shexp_dev = nullptr;
    std::vector<float> gate_inp_shexp;
    uint8_t *sh_gateup = nullptr, *sh_down = nullptr;
    bool is_linear = true;
    // linear attention
    uint8_t *wqkv_z = nullptr, *ssm_out = nullptr, *ssm_beta_alpha = nullptr;
    float *ssm_conv_w = nullptr, *ssm_dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float *ssm_state = nullptr, *ssm_conv_state = nullptr;
    // full attention
    uint8_t *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_wo = nullptr;
    uint16_t *idx_q_proj = nullptr, *idx_k_proj = nullptr;
    float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    uint16_t *kcache = nullptr, *vcache = nullptr;
    void *kcache_h = nullptr, *vcache_h = nullptr; bool kv_host = false;
    float *idx_raw = nullptr, *idx_pooled = nullptr;
    // PLE (layer 1)
    bool has_ple = false;
    uint16_t *ple_key = nullptr, *ple_value = nullptr;
    float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv_w = nullptr;
    float *ple_conv_state = nullptr;
    // experts raw host
    const uint8_t* gate_exps = nullptr; const uint8_t* up_exps = nullptr; const uint8_t* down_exps = nullptr;
    int gate_type = 0, down_type = 0; size_t gate_expert_bytes = 0, down_expert_bytes = 0;
};


// Asynchronous graph launcher thread: overlaps cudaGraphLaunch host cost with CPU expert dispatch/compute.
struct LaunchHelper {
    std::atomic<uint32_t> seq{0};
    std::atomic<uint32_t> ack{0};
    std::atomic<bool> stop{false};
    std::atomic<int> err{0};
    std::thread th;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    std::mutex hm;
    std::condition_variable hcv;
    void start(cudaStream_t st) {
        stream = st;
        th = std::thread([this]() {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            SetThreadAffinityMask(GetCurrentThread(), 1ULL << 15);
            uint32_t seen = 0;
            int idle_spins = 0;
            for (;;) {
                uint32_t q = seq.load(std::memory_order_acquire);
                while (q == seen) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    if (idle_spins < 200000) {
                        _mm_pause();
                        ++idle_spins;
                        q = seq.load(std::memory_order_acquire);
                    } else {
                        std::unique_lock<std::mutex> lk(hm);
                        hcv.wait(lk, [&]() { return seq.load(std::memory_order_acquire) != seen || stop.load(std::memory_order_relaxed); });
                        lk.unlock();
                        q = seq.load(std::memory_order_acquire);
                    }
                }
                idle_spins = 0;
                if (stop.load(std::memory_order_relaxed)) return;
                seen = q;
                cudaError_t e = cudaGraphLaunch(graph, stream);
                if (e != cudaSuccess) err.store((int)e, std::memory_order_release);
                ack.store(seen, std::memory_order_release);
            }
        });
    }
    void launch(cudaGraphExec_t g) {
        {
            std::lock_guard<std::mutex> lk(hm);
            graph = g;
            seq.fetch_add(1, std::memory_order_release);
        }
        hcv.notify_one();
    }
    void wait_launch() {
        uint32_t want = seq.load(std::memory_order_acquire);
        while (ack.load(std::memory_order_acquire) < want) _mm_pause();
        int le = err.load(std::memory_order_relaxed);
        if (le != 0) { fprintf(stderr, "async graph launch failed: %s\n", cudaGetErrorString((cudaError_t)le)); exit(1); }
    }
    void stop_all() {
        {
            std::lock_guard<std::mutex> lk(hm);
            stop.store(true, std::memory_order_release);
            seq.fetch_add(1, std::memory_order_release);
        }
        hcv.notify_one();
        if (th.joinable()) th.join();
    }
};

struct Qwen4Engine {
    Config cfg;
    LaunchHelper launch_helper;
    GgufFile g1, g2;
    int n_layer = 40, n_embd = 2048, hc = 4, hc_dim = 8192, hc_lr = 256;
    int n_head = 16, n_head_kv = 2, head_dim = 256, rope_dim = 64; float rope_theta = 1e7f;
    int n_expert = 256, topk = 8, n_ff = 512, n_shexp = 512, vocab = 248320;
    int ssm_nk = 16, ssm_nv = 32, ssm_hd = 128, ssm_conv_k = 4;
    int ple_layer = 1, ple_ngram = 3, ple_hpr = 8, ple_nheads = 16, ple_row_dim = 128, ple_embd_dim = 2048, ple_conv_k = 4, ple_eos = 248044;
    uint64_t ple_mult[3] = {0,0,0}; uint64_t ple_off[16] = {0}; uint64_t ple_vsz[16] = {0};
    float eps = 1e-6f;
    int idx_nhead = 4, idx_hdim = 128, idx_topk = 2048, idx_comp = 4;
    int max_ctx = 4096;
    std::vector<uint8_t> is_recur;
    std::vector<QLayer> layers;
    cudaStream_t stream = nullptr;
    ExpertPool pool;
    // global weights
    float *head_norm = nullptr; uint8_t *head_down = nullptr, *head_up = nullptr, *wout = nullptr;
    float *inv_freq = nullptr;
    const uint8_t* tok_embd = nullptr; int tok_embd_type = 0; size_t tok_embd_row_bytes = 0;
    const uint8_t* ple_table = nullptr; size_t ple_table_rows = 0;
    // scratch device
    float *d_res = nullptr, *d_xn = nullptr, *d_gate = nullptr, *d_convout = nullptr, *d_qgate = nullptr;
    float *d_ple_a = nullptr, *d_ple_b = nullptr, *d_ple_c = nullptr, *d_lo_inj = nullptr, *d_lo = nullptr, *d_inj_w = nullptr;
    float *d_qkvz = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_ba = nullptr, *d_beta = nullptr, *d_decay = nullptr, *d_delta_out = nullptr, *d_core = nullptr;
    float *d_attn_pre = nullptr, *d_cur = nullptr, *d_attn_out = nullptr, *d_moe_cpu = nullptr, *d_ffn_out = nullptr, *d_sh_out = nullptr;
    float *d_sh_gu = nullptr, *d_sh_h = nullptr, *d_router = nullptr, *d_q_out = nullptr, *d_kraw = nullptr, *d_vraw = nullptr;
    float *d_iq_in = nullptr, *d_ik_in = nullptr, *d_iq_out = nullptr, *d_ple_emb = nullptr, *d_ple_val = nullptr;
    float *d_logits = nullptr; uint16_t *d_convout_alias = nullptr;
    float* d_argmax_vals = nullptr; int *d_argmax_idx = nullptr, *d_argmax = nullptr, *h_argmax = nullptr;
    int *d_sel = nullptr, *d_nsel = nullptr;
    void *d_qsa_k = nullptr, *d_qsa_v = nullptr;
    float *d_qsa_scores = nullptr;
    uint8_t *d_x8 = nullptr;
    // pinned host
    float *h_logits = nullptr, *h_cur = nullptr, *h_router = nullptr, *h_moe_cpu = nullptr, *h_res_init = nullptr, *h_ple_emb = nullptr;
    float *d_cur_host_map = nullptr, *d_router_host_map = nullptr, *d_moe_cpu_host_map = nullptr;
    float *d_inj_w2 = nullptr, *d_sg = nullptr;
    int *d_pos = nullptr, *h_flag = nullptr, *d_flag_map = nullptr, *h_wait_target = nullptr, *d_wait_target_map = nullptr, *h_cpu_ready = nullptr, *d_cpu_ready_map = nullptr;
    std::vector<cudaGraphExec_t> g_layer; cudaGraphExec_t g_layer0 = nullptr, g_final = nullptr;
    int seq_expected = 0, wait_seq = 0;
    std::vector<int> tok_hist;
    std::vector<float> exp_xq_host; // unused
    // expert per-worker scratch
    std::vector<float> w_gate, w_up, w_h, w_down; // [workers][...]
    std::vector<Q8KAct> w_hq; // workers*2
    float* out_slots = nullptr; float* out_slots_cpu = nullptr; // device & pinned host [8*2048]
    alignas(64) float exp_gate[8][512], exp_up[8][512], exp_h[8][512];
    std::atomic<int> b2_cnt[8]; int b2_target[8];
    double t_router=0,t_select=0,t_cpu=0,t_ffn=0,t_head=0,t_gpu=0;
    std::vector<int> expert_counts, run_counts; int total_picks = 0;
    // GPU hot-expert cache (variable-size slots, one size class per expert layout)
    size_t hot_slot_bytes = 2301952; // largest expert (staging stride)
    struct HotClass { size_t size = 0; int cap = 0; int nlayers = 0; uint32_t base = 0; std::vector<uint32_t> free_off; int victim_idx = -1; int victim_cnt = 0; };
    std::vector<HotClass> hot_classes;
    std::vector<int> layer_class;
    std::vector<uint32_t> hot_off_of;
    std::vector<int> hot_ecnt;
    int n_slots = 0, max_slots = 1100;
    size_t hot_cache_bytes = 0;
    uint8_t* d_hot_cache = nullptr;
    HotPlanQ* h_hot_plan = nullptr; HotPlanQ* d_hot_plan = nullptr;
    uint8_t *d_hot_xq = nullptr, *d_hot_xq_h = nullptr;
    float *d_hot_gate = nullptr, *d_hot_up = nullptr, *d_hot_down = nullptr, *d_hot_moe = nullptr;
    cudaGraphExec_t g_hot = nullptr;
    int promo_budget = 48;
    uint8_t* hot_stage = nullptr; int hot_stage_n = 8, hot_stage_next = 0;
    std::vector<cudaEvent_t> hot_stage_ev;
    long long hot_picks_total = 0, all_picks_total = 0, hot_promotions = 0;
    std::mt19937_64 rng{1234};

    const GgufTensor* T(const std::string& name) {
        const GgufTensor* t = g1.tensor(name);
        if (!t) t = g2.tensor(name);
        if (!t) { fprintf(stderr, "missing tensor: %s\n", name.c_str()); exit(1); }
        return t;
    }
    const uint8_t* P(const GgufTensor* t) {
        if (g2.tensor(t->name) == t) return g2.tensor_ptr(t);
        return g1.tensor_ptr(t);
    }
    static void ck(cudaError_t e) { if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(e)); exit(1); } }

    uint8_t* upload_q8i(const GgufTensor* t, size_t n_expected) {
        if (t->type != 8 || t->n_elements != n_expected) { fprintf(stderr, "upload_q8i bad tensor %s type=%d n=%llu exp=%zu\n", t->name.c_str(), t->type, (unsigned long long)t->n_elements, n_expected); exit(1); }
        size_t nblk = n_expected / 32;
        uint8_t* d = nullptr; CK(cudaMalloc(&d, nblk * 36));
        const uint8_t* src = P(t);
        size_t chunk = 1 << 16;
        std::vector<uint8_t> buf(chunk * 36);
        for (size_t b0 = 0; b0 < nblk; b0 += chunk) {
            size_t nb = std::min(chunk, nblk - b0);
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* s = src + (b0 + i) * 34; uint8_t* o = buf.data() + i * 36;
                float dv = fp16_to_fp32(*(const uint16_t*)s); memcpy(o, &dv, 4); memcpy(o + 4, s + 2, 32);
            }
            CK(cudaMemcpy(d + b0 * 36, buf.data(), nb * 36, cudaMemcpyHostToDevice));
            if ((b0 & ((chunk << 6) - 1)) == 0) { /* progress every 64 chunks */ }
        }
        return d;
    }
    void upload_q8i_into(const GgufTensor* t, size_t n_expected, uint8_t* d_dst, size_t byte_off) {
        if (t->type != 8 || t->n_elements != n_expected) { fprintf(stderr, "upload_q8i bad tensor %s\n", t->name.c_str()); exit(1); }
        size_t nblk = n_expected / 32;
        const uint8_t* src = P(t);
        size_t chunk = 1 << 16;
        std::vector<uint8_t> buf(chunk * 36);
        for (size_t b0 = 0; b0 < nblk; b0 += chunk) {
            size_t nb = std::min(chunk, nblk - b0);
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* s = src + (b0 + i) * 34; uint8_t* o = buf.data() + i * 36;
                float dv = fp16_to_fp32(*(const uint16_t*)s); memcpy(o, &dv, 4); memcpy(o + 4, s + 2, 32);
            }
            CK(cudaMemcpy(d_dst + byte_off + b0 * 36, buf.data(), nb * 36, cudaMemcpyHostToDevice));
        }
    }
    uint16_t* upload_f16(const GgufTensor* t, size_t n_expected) {
        if (t->n_elements != n_expected) { fprintf(stderr, "upload_f16 size mismatch %s\n", t->name.c_str()); exit(1); }
        uint16_t* d = nullptr; CK(cudaMalloc(&d, n_expected * 2));
        const uint8_t* src = P(t);
        int blk = ggml_blck_size(t->type), tsz = ggml_type_size(t->type);
        size_t chunk = 1 << 20;
        std::vector<uint16_t> stage(std::min(chunk, n_expected));
        size_t off = 0;
        while (off < n_expected) {
            size_t cnt = std::min(chunk, n_expected - off); cnt = cnt / blk * blk;
            dequant_to_f16(t->type, src + (off / blk) * tsz, stage.data(), (int64_t)cnt);
            CK(cudaMemcpy(d + off, stage.data(), cnt * 2, cudaMemcpyHostToDevice));
            off += cnt;
        }
        return d;
    }
    float* upload_f32(const GgufTensor* t, size_t n_expected) {
        if (t->n_elements != n_expected) { fprintf(stderr, "upload_f32 size mismatch %s\n", t->name.c_str()); exit(1); }
        float* d = nullptr; CK(cudaMalloc(&d, n_expected * 4));
        const uint8_t* src = P(t);
        if (t->type == 0) {
            CK(cudaMemcpy(d, src, n_expected * 4, cudaMemcpyHostToDevice));
        } else {
            int blk = ggml_blck_size(t->type), tsz = ggml_type_size(t->type);
            size_t chunk = 1 << 20;
            std::vector<float> stage(std::min(chunk, n_expected));
            size_t off = 0;
            while (off < n_expected) {
                size_t cnt = std::min(chunk, n_expected - off); cnt = cnt / blk * blk;
                dequant_to_f32(t->type, src + (off / blk) * tsz, stage.data(), (int64_t)cnt);
                CK(cudaMemcpy(d + off, stage.data(), cnt * 4, cudaMemcpyHostToDevice));
                off += cnt;
            }
        }
        return d;
    }
    int64_t meta_arr_i(const std::string& key, int idx) {
        auto it = g1.meta_.find(key); if (it == g1.meta_.end()) { fprintf(stderr, "missing meta %s\n", key.c_str()); exit(1); }
        const auto& m = it->second;
        if (!m.iarr.empty()) return m.iarr[idx];
        if (!m.uarr.empty()) return (int64_t)m.uarr[idx];
        return 0;
    }
    size_t meta_arr_n(const std::string& key) {
        auto it = g1.meta_.find(key); if (it == g1.meta_.end()) return 0;
        const auto& m = it->second;
        return !m.iarr.empty() ? m.iarr.size() : m.uarr.size();
    }
    uint64_t meta_arr_u(const std::string& key, int idx) {
        auto it = g1.meta_.find(key); if (it == g1.meta_.end()) { fprintf(stderr, "missing meta %s\n", key.c_str()); exit(1); }
        const auto& m = it->second;
        if (!m.uarr.empty()) return m.uarr[idx];
        if (!m.iarr.empty()) return (uint64_t)m.iarr[idx];
        return 0;
    }

    void hot_promote_now(int l, int ex, uint32_t off, bool async) {
        QLayer& L = layers[l];
        uint8_t* dst = d_hot_cache + off;
        const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
        const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
        const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
        size_t total = 2 * L.gate_expert_bytes + L.down_expert_bytes;
        if (async) {
            int si = hot_stage_next; hot_stage_next = (hot_stage_next + 1) % hot_stage_n;
            CK(cudaEventSynchronize(hot_stage_ev[si]));
            uint8_t* st = hot_stage + (size_t)si * hot_slot_bytes;
            memcpy(st, g, L.gate_expert_bytes);
            memcpy(st + L.gate_expert_bytes, u, L.gate_expert_bytes);
            memcpy(st + 2 * L.gate_expert_bytes, d, L.down_expert_bytes);
            CK(cudaMemcpyAsync(dst, st, total, cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(hot_stage_ev[si], stream));
        } else {
            CK(cudaMemcpy(dst, g, L.gate_expert_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst + L.gate_expert_bytes, u, L.gate_expert_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst + 2 * L.gate_expert_bytes, d, L.down_expert_bytes, cudaMemcpyHostToDevice));
        }
    }
    void setup_hot_cache(const Config& c, size_t freeb) {
        layer_class.assign(n_layer, -1);
        for (int l = 0; l < n_layer; ++l) {
            size_t sz = 2 * layers[l].gate_expert_bytes + layers[l].down_expert_bytes;
            int cid = -1;
            for (int k = 0; k < (int)hot_classes.size(); ++k) if (hot_classes[k].size == sz) { cid = k; break; }
            if (cid < 0) { cid = (int)hot_classes.size(); HotClass hc; hc.size = sz; hot_classes.push_back(hc); }
            hot_classes[cid].nlayers++;
            layer_class[l] = cid;
        }
        // read profile entries (dedup, keep file order = descending count)
        struct ProfEntry { int l, ex, cnt; };
        std::vector<ProfEntry> prof;
        if (!c.hot_load.empty()) {
            FILE* f = fopen(c.hot_load.c_str(), "r");
            if (f) {
                std::vector<uint8_t> seen((size_t)n_layer * 256, 0);
                char line[256]; int l, ex, cnt;
                while (fgets(line, sizeof(line), f)) {
                    if (sscanf(line, "%d %d %d", &l, &ex, &cnt) != 3) continue;
                    if (l < 0 || l >= n_layer || ex < 0 || ex >= 256) continue;
                    size_t idx = (size_t)l * 256 + ex;
                    if (seen[idx]) continue; seen[idx] = 1;
                    prof.push_back({l, ex, cnt});
                }
                fclose(f);
            }
        }
        const int nc = (int)hot_classes.size();
        std::vector<int> caps(nc, 0);
        size_t budget = 0;
        const size_t margin = 128ULL * 1024 * 1024;
        size_t avail = freeb > margin ? freeb - margin : 0;
        if (!c.no_hot && c.gpu_hot != 0) {
            budget = std::min(avail, (size_t)max_slots * hot_slot_bytes);
            if (c.gpu_hot > 0) budget = std::min(avail, (size_t)c.gpu_hot * hot_slot_bytes);
        }
        if (budget > 0 && nc > 0) {
            size_t used = 0;
            bool prof_fits = false;
            if (!prof.empty()) {
                size_t need = 0;
                for (auto& e : prof) need += hot_classes[layer_class[e.l]].size;
                if (need <= budget) {
                    for (auto& e : prof) { caps[layer_class[e.l]]++; used += hot_classes[layer_class[e.l]].size; }
                    prof_fits = true;
                } else {
                    for (auto& e : prof) {
                        int cid = layer_class[e.l]; size_t sz = hot_classes[cid].size;
                        if (used + sz <= budget) { caps[cid]++; used += sz; }
                    }
                }
            }
            // with a matching profile, cache exactly the profile experts (stable mapping, no early promotions);
            // without a profile, spread the remaining memory evenly across size classes
            for (; !prof_fits;) {
                int best = -1; double best_ratio = 1e30;
                for (int k = 0; k < nc; ++k) {
                    if (used + hot_classes[k].size > budget) continue;
                    double r = (double)caps[k] / std::max(1, hot_classes[k].nlayers);
                    if (r < best_ratio - 1e-12) { best_ratio = r; best = k; }
                }
                if (best < 0) break;
                caps[best]++; used += hot_classes[best].size;
            }
        }
        size_t off = 0;
        for (int k = 0; k < nc; ++k) {
            hot_classes[k].cap = caps[k];
            hot_classes[k].base = (uint32_t)off;
            off += (size_t)caps[k] * hot_classes[k].size;
        }
        hot_cache_bytes = off;
        n_slots = 0; for (auto& hc : hot_classes) n_slots += hc.cap;
        if (hot_cache_bytes > 0) {
            CK(cudaMalloc(&d_hot_cache, hot_cache_bytes));
            for (auto& hc : hot_classes) for (int i = 0; i < hc.cap; ++i) hc.free_off.push_back(hc.base + (uint32_t)((size_t)i * hc.size));
        }
        hot_off_of.assign((size_t)n_layer * 256, 0xFFFFFFFFu);
        hot_ecnt.assign((size_t)n_layer * 256, 0);
        if (n_slots > 0) {
            CK(cudaMallocHost(&hot_stage, (size_t)hot_stage_n * hot_slot_bytes));
            hot_stage_ev.resize(hot_stage_n);
            for (int i = 0; i < hot_stage_n; ++i) CK(cudaEventCreateWithFlags(&hot_stage_ev[i], cudaEventDisableTiming));
        }
        printf("[hot] gpu expert cache slots=%d (%.0f MiB), promo_budget=%d/token, free before cache=%.0f MiB\n", n_slots, hot_cache_bytes / 1048576.0, c.promo_budget, freeb / 1048576.0);
        if (n_slots > 0) {
            printf("[hot] size classes:");
            for (auto& hc : hot_classes) printf(" %zuB x%d (%dL)", hc.size, hc.cap, hc.nlayers);
            printf("\n");
        }
        promo_budget = c.promo_budget;
        if (!prof.empty() && n_slots > 0) {
            int loaded = 0;
            for (auto& e : prof) {
                int idx = e.l * 256 + e.ex;
                if (hot_off_of[idx] != 0xFFFFFFFFu) continue;
                auto& hc = hot_classes[layer_class[e.l]];
                if (hc.free_off.empty()) continue;
                uint32_t offv = hc.free_off.back(); hc.free_off.pop_back();
                hot_off_of[idx] = offv; hot_ecnt[idx] = e.cnt > 0 ? e.cnt : 1;
                hot_promote_now(e.l, e.ex, offv, false);
                loaded++;
            }
            if (loaded) printf("[hot] preloaded %d experts from %s\n", loaded, c.hot_load.c_str());
        }
    }
    void save_hot_profile(const std::string& path) {
        if (path.empty() || n_slots <= 0) return;
        long long run_total = 0; for (int c : run_counts) run_total += c;
        std::vector<std::pair<int, int>> v;
        if (run_total > 0) {
            for (int idx = 0; idx < n_layer * 256; ++idx) if (run_counts[idx] > 0) v.push_back({run_counts[idx], idx});
        } else {
            for (int idx = 0; idx < n_layer * 256; ++idx) if (hot_off_of[idx] != 0xFFFFFFFFu || hot_ecnt[idx] > 0) v.push_back({hot_ecnt[idx], idx});
        }
        std::sort(v.begin(), v.end(), [](const std::pair<int,int>& a, const std::pair<int,int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        long long total = 0; for (auto& pr : v) total += pr.first;
        FILE* f = fopen(path.c_str(), "w");
        if (!f) return;
        int n = 0;
        for (auto& pr : v) { if (n >= n_slots) break; fprintf(f, "%d %d %d\n", pr.second / 256, pr.second % 256, pr.first); ++n; }
        fclose(f);
        printf("[hot] saved %d hot experts to %s (based on run picks=%lld)\n", n, path.c_str(), total);
        if (!cfg.cold_save.empty()) {
            FILE* fc = fopen(cfg.cold_save.c_str(), "w");
            if (fc) { int nc = 0; for (auto& pr : v) { fprintf(fc, "%d %d %d\n", pr.second / 256, pr.second % 256, pr.first); ++nc; if (nc >= 10240) break; } fclose(fc); printf("[hot] saved full profile (%d experts) to %s\n", nc, cfg.cold_save.c_str()); }
        }
    }

    // Large-context RAM allocation: pin only the KV cache in host memory and spend the remaining
    // available physical RAM on the cold experts most likely to be executed by CPU workers.
    // Ranked candidates come from --cold-load (full run-frequency profile); hot GPU experts are skipped.
    void partial_preload(const Config& c) {
        if (!c.preload || max_ctx <= 65536) return;
        using clk = std::chrono::high_resolution_clock;
        auto tp0 = clk::now();
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms); GlobalMemoryStatusEx(&ms);
        const size_t reserve = 2ULL * 1024 * 1024 * 1024;
        size_t budget = ms.ullAvailPhys > reserve ? (size_t)ms.ullAvailPhys - reserve : 0;
        size_t total_expert = 0;
        for (int l = 0; l < n_layer; ++l) total_expert += (size_t)n_expert * (2 * layers[l].gate_expert_bytes + layers[l].down_expert_bytes);
        if (budget > total_expert) budget = total_expert;
        if (budget < (256ULL << 20)) {
            printf("[preload] large ctx (%d): availPhys=%.1f GiB, too little for partial preload\n", max_ctx, ms.ullAvailPhys / 1073741824.0);
            return;
        }
        struct Task { const uint8_t* p[3]; size_t n[3]; };
        std::vector<Task> tasks;
        std::vector<uint8_t> chosen((size_t)n_layer * 256, 0);
        auto add_expert = [&](int l, int ex) {
            size_t idx = (size_t)l * 256 + ex;
            if (chosen[idx] || hot_off_of[idx] != 0xFFFFFFFFu) return false;
            chosen[idx] = 1;
            QLayer& L = layers[l];
            Task t{};
            t.p[0] = L.gate_exps + (size_t)ex * L.gate_expert_bytes; t.n[0] = L.gate_expert_bytes;
            t.p[1] = L.up_exps + (size_t)ex * L.gate_expert_bytes; t.n[1] = L.gate_expert_bytes;
            t.p[2] = L.down_exps + (size_t)ex * L.down_expert_bytes; t.n[2] = L.down_expert_bytes;
            tasks.push_back(t);
            return true;
        };
        auto expert_bytes = [&](int l) { return 2 * layers[l].gate_expert_bytes + layers[l].down_expert_bytes; };
        size_t used = 0; int n_ranked = 0, n_uniform = 0;
        if (!c.cold_load.empty()) {
            FILE* f = fopen(c.cold_load.c_str(), "r");
            if (f) {
                char line[256]; int l, ex, cnt;
                while (fgets(line, sizeof(line), f)) {
                    if (sscanf(line, "%d %d %d", &l, &ex, &cnt) != 3) continue;
                    if (l < 0 || l >= n_layer || ex < 0 || ex >= 256) continue;
                    size_t idx = (size_t)l * 256 + ex;
                    if (chosen[idx] || hot_off_of[idx] != 0xFFFFFFFFu) continue;
                    size_t sz = expert_bytes(l);
                    if (used + sz > budget) break;
                    if (add_expert(l, ex)) { used += sz; ++n_ranked; }
                }
                fclose(f);
            }
        }
        // spend any remaining RAM round-robin over the other cold experts
        for (int ex = 0; ex < 256 && used + (64ULL << 20) < budget; ++ex) {
            for (int l = 0; l < n_layer; ++l) {
                size_t idx = (size_t)l * 256 + ex;
                if (chosen[idx] || hot_off_of[idx] != 0xFFFFFFFFu) continue;
                size_t sz = expert_bytes(l);
                if (used + sz > budget) continue;
                if (add_expert(l, ex)) { used += sz; ++n_uniform; }
            }
        }
        if (tasks.empty()) return;
        std::atomic<size_t> next{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < 8; ++t) ths.emplace_back([&]() {
            volatile uint8_t sink = 0;
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= tasks.size()) break;
                const Task& tk = tasks[i];
                for (int k = 0; k < 3; ++k) for (size_t off = 0; off < tk.n[k]; off += 4096) sink ^= tk.p[k][off];
            }
        });
        for (auto& th : ths) th.join();
        printf("[preload] large ctx (%d): avail=%.1f GiB budget=%.1f GiB, preloaded %d ranked + %d uniform cold experts (%.2f GiB) in %.1fs (hot GPU experts excluded)\n",
               max_ctx, ms.ullAvailPhys / 1073741824.0, budget / 1073741824.0, n_ranked, n_uniform, used / 1073741824.0,
               std::chrono::duration<double>(clk::now() - tp0).count());
    }

    void load(const Config& c) {
        cfg = c; max_ctx = c.ctx; rng.seed(c.seed); expert_counts.assign((size_t)40 * 256, 0); run_counts.assign((size_t)40 * 256, 0); total_picks = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string err;
        if (!g1.open(c.model.c_str(), err)) { fprintf(stderr, "open model failed: %s\n", err.c_str()); exit(1); }
        std::string m2 = c.model2;
        if (m2.empty()) {
            m2 = c.model; size_t p = m2.find("00001-of-00002"); if (p != std::string::npos) m2.replace(p, 14, "00002-of-00002");
        }
        if (!g2.open(m2.c_str(), err)) { fprintf(stderr, "open model2 failed (%s): %s\n", m2.c_str(), err.c_str()); exit(1); }
        std::string arch = g1.get_s("general.architecture");
        if (arch != "qwen4exp") { fprintf(stderr, "unsupported architecture: %s\n", arch.c_str()); exit(1); }
        const char* Q = "qwen4exp.";
        auto S = [&](const char* k) { return std::string(Q) + k; };
        n_embd = (int)g1.get_i(S("embedding_length"), 2048);
        n_layer = (int)g1.get_i(S("block_count"), 41) - (int)g1.get_i(S("nextn_predict_layers"), 1);
        hc = (int)g1.get_i(S("hyper_connection.count"), 4); hc_lr = (int)g1.get_i(S("hyper_connection.low_rank"), 256);
        hc_dim = hc * n_embd;
        n_head = (int)g1.get_i(S("attention.head_count"), 16); n_head_kv = (int)g1.get_i(S("attention.head_count_kv"), 2);
        head_dim = (int)g1.get_i(S("attention.key_length"), 256); rope_dim = (int)g1.get_i(S("rope.dimension_count"), 64);
        rope_theta = (float)g1.get_f(S("rope.freq_base"), 1e7);
        eps = (float)g1.get_f(S("attention.layer_norm_rms_epsilon"), 1e-6);
        n_expert = (int)g1.get_i(S("expert_count"), 256); topk = (int)g1.get_i(S("expert_used_count"), 8);
        n_ff = (int)g1.get_i(S("expert_feed_forward_length"), 512); n_shexp = (int)g1.get_i(S("expert_shared_feed_forward_length"), 512);
        ssm_conv_k = (int)g1.get_i(S("ssm.conv_kernel"), 4); ssm_hd = (int)g1.get_i(S("ssm.state_size"), 128);
        ssm_nk = (int)g1.get_i(S("ssm.group_count"), 16); ssm_nv = (int)g1.get_i(S("ssm.time_step_rank"), 32);
        idx_nhead = (int)g1.get_i(S("attention.indexer.head_count"), 4);
        idx_hdim = (int)g1.get_i(S("attention.indexer.key_length"), 128);
        idx_topk = (int)g1.get_i(S("attention.indexer.top_k"), 2048);
        idx_comp = (int)g1.get_i(S("attention.compress_ratios"), 4); // scalar isn't key; read array below
        ple_layer = 1; ple_ngram = (int)g1.get_i(S("ple.ngram_size"), 3); ple_hpr = (int)g1.get_i(S("ple.heads_per_ngram"), 8);
        ple_conv_k = (int)g1.get_i(S("ple.conv_kernel"), 4); ple_eos = (int)g1.get_i(S("ple.eos_token_id"), 248044);
        ple_row_dim = (int)g1.get_i(S("embedding_length_per_layer_input"), 128);
        ple_nheads = (ple_ngram - 1) * ple_hpr;
        size_t nl = meta_arr_n(S("ple.layers"));
        if (nl > 0) ple_layer = (int)meta_arr_i(S("ple.layers"), 0);
        for (int i = 0; i < ple_ngram; ++i) ple_mult[i] = meta_arr_u(S("ple.layer_multipliers"), i);
        for (int i = 0; i < ple_nheads; ++i) { ple_off[i] = meta_arr_u(S("ple.head_offsets"), i); ple_vsz[i] = meta_arr_u(S("ple.head_vocab_sizes"), i); }
        ple_embd_dim = ple_nheads * ple_row_dim;
        // recurrent layers + compress ratios
        is_recur.assign(n_layer, 1);
        size_t nr = meta_arr_n(S("attention.recurrent_layers"));
        if (nr >= (size_t)n_layer) for (int l = 0; l < n_layer; ++l) is_recur[l] = (uint8_t)(meta_arr_i(S("attention.recurrent_layers"), l) != 0);
        else for (int l = 0; l < n_layer; ++l) is_recur[l] = ((l + 1) % 4 != 0);
        size_t nc = meta_arr_n(S("attention.compress_ratios"));
        int comp = 4;
        if (nc > 0) { for (int l = 0; l < n_layer; ++l) { int r = (int)meta_arr_i(S("attention.compress_ratios"), l); if (r > 0) { comp = r; break; } } }
        idx_comp = comp;
        printf("[load] qwen4exp layers=%d embd=%d hc=%d/%d head=%d/%d hd=%d rope=%d theta=%.0f eps=%.1g experts=%d top%d ffn=%d shexp=%d vocab=%d idx=%d/%d comp=%d topk=%d\n",
               n_layer, n_embd, hc, hc_lr, n_head, n_head_kv, head_dim, rope_dim, rope_theta, eps, n_expert, topk, n_ff, n_shexp, vocab, idx_nhead, idx_hdim, idx_comp, idx_topk);
        CK(cudaStreamCreate(&stream));
        layers.resize(n_layer);
        const GgufTensor* te = T("token_embd.weight");
        tok_embd = P(te); tok_embd_type = (int)te->type; vocab = (int)te->dims[1];
        tok_embd_row_bytes = n_embd / ggml_blck_size(te->type) * ggml_type_size(te->type);
        {
            const GgufTensor* pt = T("per_layer_token_embd.weight");
            ple_table = P(pt); ple_table_rows = (size_t)pt->dims[1];
            if (pt->type != 20) { fprintf(stderr, "PLE table type %d unsupported\n", pt->type); exit(1); }
            printf("[load] PLE table rows=%zu raw type=IQ4_NL (%.2f GiB)\n", ple_table_rows, (double)pt->n_bytes / 1073741824.0);
        }
        double t_load0 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            auto nm = [&](const char* s) { char b[128]; snprintf(b, sizeof(b), "blk.%d.%s", l, s); return std::string(b); };
            L.is_linear = is_recur[l] != 0;
            L.hc_attn_norm = upload_f32(T(nm("hc_attn_norm.weight")), hc_dim);
            L.hc_ffn_norm = upload_f32(T(nm("hc_ffn_norm.weight")), hc_dim);
            L.hc_attn_up = upload_q8i(T(nm("hc_attn_up.weight")), (size_t)hc_lr * hc_dim);
            L.hc_attn_down_inj = upload_q8i(T(nm("hc_attn_down_inject.weight")), (size_t)(hc_lr + hc) * hc_dim);
            L.hc_ffn_up = upload_q8i(T(nm("hc_ffn_up.weight")), (size_t)hc_lr * hc_dim);
            L.hc_ffn_down_inj = upload_q8i(T(nm("hc_ffn_down_inject.weight")), (size_t)(hc_lr + hc) * hc_dim);
            L.gate_inp = upload_f32(T(nm("ffn_gate_inp.weight")), (size_t)n_expert * n_embd);
            { const GgufTensor* gs = T(nm("ffn_gate_inp_shexp.weight")); if (gs->n_elements != (uint64_t)n_embd) { fprintf(stderr, "bad shexp gate\n"); exit(1); } L.gate_inp_shexp.resize(n_embd); memcpy(L.gate_inp_shexp.data(), P(gs), n_embd * 4); CK(cudaMalloc(&L.gate_inp_shexp_dev, n_embd * 4)); CK(cudaMemcpy(L.gate_inp_shexp_dev, L.gate_inp_shexp.data(), n_embd * 4, cudaMemcpyHostToDevice)); }
            CK(cudaMalloc(&L.sh_gateup, (size_t)2 * n_shexp * n_embd / 32 * 36));
            upload_q8i_into(T(nm("ffn_gate_shexp.weight")), (size_t)n_shexp * n_embd, L.sh_gateup, 0);
            upload_q8i_into(T(nm("ffn_up_shexp.weight")), (size_t)n_shexp * n_embd, L.sh_gateup, (size_t)n_shexp * n_embd / 32 * 36);
            L.sh_down = upload_q8i(T(nm("ffn_down_shexp.weight")), (size_t)n_embd * n_shexp);
            // experts
            const GgufTensor* tg = T(nm("ffn_gate_exps.weight"));
            const GgufTensor* tu = T(nm("ffn_up_exps.weight"));
            const GgufTensor* td = T(nm("ffn_down_exps.weight"));
            L.gate_exps = P(tg); L.up_exps = P(tu); L.down_exps = P(td);
            L.gate_type = (int)tg->type; L.down_type = (int)td->type;
            L.gate_expert_bytes = (size_t)n_ff * (n_embd / ggml_blck_size(tg->type)) * ggml_type_size(tg->type);
            L.down_expert_bytes = (size_t)n_embd * (n_ff / ggml_blck_size(td->type)) * ggml_type_size(td->type);
            if (tg->n_elements != (uint64_t)n_expert * n_ff * n_embd || tu->n_elements != tg->n_elements || td->n_elements != tg->n_elements) { fprintf(stderr, "bad expert sizes layer %d\n", l); exit(1); }
            if (L.gate_type == 13) { if (!(L.gate_expert_bytes == (size_t)n_ff * n_embd / 256 * 176)) {} }
            if (L.is_linear) {
                L.wqkv_z = upload_q8i(T(nm("attn_qkv_gate.weight")), (size_t)(2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd) * n_embd); // 8192+4096=12288 rows
                L.ssm_out = upload_q8i(T(nm("ssm_out.weight")), (size_t)(ssm_nv * ssm_hd) * n_embd);
                L.ssm_beta_alpha = upload_q8i(T(nm("ssm_beta_alpha.weight")), (size_t)2 * ssm_nv * n_embd);
                L.ssm_conv_w = upload_f32(T(nm("ssm_conv1d.weight")), (size_t)ssm_conv_k * (2 * ssm_nk * ssm_hd + ssm_nv * ssm_hd));
                L.ssm_dt = upload_f32(T(nm("ssm_dt.bias")), ssm_nv);
                L.ssm_a = upload_f32(T(nm("ssm_a")), ssm_nv);
                L.ssm_norm = upload_f32(T(nm("ssm_norm.weight")), ssm_hd);
                CK(cudaMalloc(&L.ssm_state, (size_t)ssm_nv * ssm_hd * ssm_hd * 4)); CK(cudaMemset(L.ssm_state, 0, (size_t)ssm_nv * ssm_hd * ssm_hd * 4));
                CK(cudaMalloc(&L.ssm_conv_state, (size_t)3 * (2 * ssm_nk * ssm_hd + ssm_nv * ssm_hd) * 4)); CK(cudaMemset(L.ssm_conv_state, 0, (size_t)3 * (2 * ssm_nk * ssm_hd + ssm_nv * ssm_hd) * 4));
            } else {
                L.attn_q = upload_q8i(T(nm("attn_q.weight")), (size_t)n_head * head_dim * 2 * n_embd);
                L.attn_k = upload_q8i(T(nm("attn_k.weight")), (size_t)n_head_kv * head_dim * n_embd);
                L.attn_v = upload_q8i(T(nm("attn_v.weight")), (size_t)n_head_kv * head_dim * n_embd);
                L.attn_wo = upload_q8i(T(nm("attn_output.weight")), (size_t)n_embd * n_head * head_dim);
                L.attn_q_norm = upload_f32(T(nm("attn_q_norm.weight")), head_dim);
                L.attn_k_norm = upload_f32(T(nm("attn_k_norm.weight")), head_dim);
                L.idx_q_proj = upload_f16(T(nm("indexer.q_proj.weight")), (size_t)idx_nhead * idx_hdim * n_embd);
                L.idx_k_proj = upload_f16(T(nm("indexer.k_proj.weight")), (size_t)idx_hdim * n_embd);
                L.idx_q_norm = upload_f32(T(nm("indexer.q_norm.weight")), idx_hdim);
                L.idx_k_norm = upload_f32(T(nm("indexer.k_norm.weight")), idx_hdim);
                size_t kv_bytes = (size_t)n_head_kv * max_ctx * head_dim * 2;
                const bool use_host_kv = (max_ctx > 65536);
                L.kv_host = use_host_kv;
                if (use_host_kv) {
                    CK(cudaHostAlloc(&L.kcache_h, kv_bytes, cudaHostAllocMapped));
                    CK(cudaHostAlloc(&L.vcache_h, kv_bytes, cudaHostAllocMapped));
                    // Host KV is written before it is ever read (positions are appended in order); no memset
                    // avoids touching/committing 5-10 GiB of pinned pages on short prompts.
                    void* dk = nullptr; void* dv = nullptr;
                    CK(cudaHostGetDevicePointer(&dk, L.kcache_h, 0));
                    CK(cudaHostGetDevicePointer(&dv, L.vcache_h, 0));
                    L.kcache = (uint16_t*)dk; L.vcache = (uint16_t*)dv;
                } else {
                    CK(cudaMalloc(&L.kcache, kv_bytes)); CK(cudaMemset(L.kcache, 0, kv_bytes));
                    CK(cudaMalloc(&L.vcache, kv_bytes)); CK(cudaMemset(L.vcache, 0, kv_bytes));
                }
                CK(cudaMalloc(&L.idx_raw, (size_t)4 * idx_hdim * 4)); CK(cudaMemset(L.idx_raw, 0, (size_t)4 * idx_hdim * 4));
                CK(cudaMalloc(&L.idx_pooled, (size_t)(max_ctx / idx_comp + 2) * idx_hdim * 4)); CK(cudaMemset(L.idx_pooled, 0, (size_t)(max_ctx / idx_comp + 2) * idx_hdim * 4));
            }
            if (l == ple_layer) {
                L.has_ple = true;
                L.ple_key = upload_f16(T(nm("ple_key.weight")), (size_t)hc_dim * ple_embd_dim);
                L.ple_value = upload_f16(T(nm("ple_value.weight")), (size_t)n_embd * ple_embd_dim);
                L.ple_norm_key = upload_f32(T(nm("ple_norm_key.weight")), hc_dim);
                L.ple_norm_query = upload_f32(T(nm("ple_norm_query.weight")), hc_dim);
                L.ple_norm_conv = upload_f32(T(nm("ple_norm_conv.weight")), hc_dim);
                L.ple_conv_w = upload_f32(T(nm("ple_conv1d.weight")), (size_t)ple_conv_k * hc_dim);
                size_t ple_state = (size_t)(ple_conv_k - 1) * ple_ngram * hc_dim;
                CK(cudaMalloc(&L.ple_conv_state, ple_state * 4)); CK(cudaMemset(L.ple_conv_state, 0, ple_state * 4));
            }
            if ((l + 1) % 10 == 0) { printf("[load] layer %d/%d done (%.1fs)\n", l + 1, n_layer, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count()); }
        }
        if (cfg.preload && max_ctx <= 65536) {
            auto tp0 = std::chrono::high_resolution_clock::now();
            std::vector<std::thread> ths; std::atomic<int> next{0};
            for (int t = 0; t < 8; ++t) ths.emplace_back([&]() {
                volatile uint8_t sink = 0;
                for (int l = next.fetch_add(1); l < n_layer; l = next.fetch_add(1)) {
                    QLayer& L = layers[l];
                    const uint8_t* ps[3] = { L.gate_exps, L.up_exps, L.down_exps };
                    size_t ns[3] = { (size_t)n_expert * L.gate_expert_bytes, (size_t)n_expert * L.gate_expert_bytes, (size_t)n_expert * L.down_expert_bytes };
                    for (int k = 0; k < 3; ++k) for (size_t off = 0; off < ns[k]; off += 4096) sink ^= ps[k][off];
                }
            });
            for (auto& th : ths) th.join();
            printf("[load] preloaded expert pages in %.1fs\n", std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tp0).count());
        }
        head_norm = upload_f32(T("output_hc_norm.weight"), hc_dim);
        head_down = upload_q8i(T("output_hc_down.weight"), (size_t)hc_lr * hc_dim);
        head_up = upload_q8i(T("output_hc_up.weight"), (size_t)hc_dim * hc_lr);
        { const GgufTensor* ow = T("output.weight"); wout = upload_q8i(ow, (size_t)vocab * n_embd); }
        {
            std::vector<float> hf(rope_dim / 2);
            for (int i = 0; i < rope_dim / 2; ++i) hf[i] = powf(rope_theta, -2.0f * i / (float)rope_dim);
            CK(cudaMalloc(&inv_freq, hf.size() * 4)); CK(cudaMemcpy(inv_freq, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        }
        // scratch
        auto alloc = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); };
        alloc(&d_res, hc_dim); alloc(&d_xn, hc_dim); alloc(&d_gate, hc_dim); alloc(&d_convout, 2 * ssm_nk * ssm_hd + ssm_nv * ssm_hd);
        alloc(&d_qgate, (size_t)n_head * head_dim * 2);
        alloc(&d_ple_a, hc_dim); alloc(&d_ple_b, hc_dim); alloc(&d_ple_c, hc_dim);
        alloc(&d_lo_inj, hc_lr + hc); alloc(&d_lo, hc_lr); alloc(&d_inj_w, hc); alloc(&d_inj_w2, hc); alloc(&d_sg, 1);
        alloc(&d_qkvz, (size_t)(2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd));
        alloc(&d_qn, ssm_nk * ssm_hd); alloc(&d_kn, ssm_nk * ssm_hd);
        alloc(&d_ba, 2 * ssm_nv); alloc(&d_beta, ssm_nv); alloc(&d_decay, ssm_nv);
        alloc(&d_delta_out, ssm_nv * ssm_hd); alloc(&d_core, ssm_nv * ssm_hd);
        alloc(&d_attn_pre, n_head * head_dim); alloc(&d_cur, n_embd); alloc(&d_attn_out, n_embd);
        alloc(&d_moe_cpu, n_embd); alloc(&d_ffn_out, n_embd); alloc(&d_sh_out, n_embd);
        alloc(&d_sh_gu, 2 * n_shexp); alloc(&d_sh_h, n_shexp); alloc(&d_router, n_expert);
        alloc(&d_q_out, n_head * head_dim); alloc(&d_kraw, n_head_kv * head_dim); alloc(&d_vraw, n_head_kv * head_dim);
        alloc(&d_iq_in, idx_nhead * idx_hdim); alloc(&d_ik_in, idx_hdim); alloc(&d_iq_out, idx_nhead * idx_hdim);
        alloc(&d_ple_emb, ple_embd_dim); alloc(&d_ple_val, n_embd);
        alloc(&d_logits, vocab); alloc(&d_argmax_vals, 64); CK(cudaMalloc(&d_argmax_idx, 64 * 4)); CK(cudaMalloc(&d_argmax, 4)); CK(cudaHostAlloc(&h_argmax, 4, cudaHostAllocDefault));
        CK(cudaMalloc(&d_sel, (idx_topk + 16) * 4)); CK(cudaMalloc(&d_nsel, 4));
        CK(cudaMalloc(&d_qsa_k, (size_t)2 * 2064 * 256 * 2));
        CK(cudaMalloc(&d_qsa_v, (size_t)2 * 2064 * 256 * 2));
        CK(cudaMalloc(&d_qsa_scores, (size_t)n_head * 2060 * 4));
        CK(cudaMalloc(&d_x8, (hc_dim / 32) * 36 + 64));
        CK(cudaMallocHost(&h_logits, (size_t)vocab * 4));
        CK(cudaHostAlloc(&h_cur, n_embd * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_cur_host_map, h_cur, 0));
        CK(cudaHostAlloc(&h_router, n_expert * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_router_host_map, h_router, 0));
        CK(cudaHostAlloc(&h_moe_cpu, n_embd * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_moe_cpu_host_map, h_moe_cpu, 0));
        CK(cudaHostAlloc(&h_flag, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_flag_map, h_flag, 0)); *h_flag = 0;
        CK(cudaHostAlloc(&h_wait_target, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_wait_target_map, h_wait_target, 0)); *h_wait_target = 0;
        CK(cudaHostAlloc(&h_cpu_ready, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d_cpu_ready_map, h_cpu_ready, 0)); *h_cpu_ready = 0;
        CK(cudaMalloc(&d_pos, 4)); { int z = 0; CK(cudaMemcpy(d_pos, &z, 4, cudaMemcpyHostToDevice)); }
        CK(cudaMallocHost(&h_res_init, hc * n_embd * 4));
        CK(cudaMallocHost(&h_ple_emb, ple_embd_dim * 4));
        CK(cudaMalloc(&out_slots, 8 * n_embd * 4)); CK(cudaMallocHost(&out_slots_cpu, 8 * n_embd * 4));
        // ---- GPU hot expert cache for Qwen4 experts ----
        CK(cudaMalloc(&d_hot_plan, sizeof(HotPlanQ))); CK(cudaMallocHost(&h_hot_plan, sizeof(HotPlanQ))); memset(h_hot_plan, 0, sizeof(HotPlanQ));
        CK(cudaMalloc(&d_hot_moe, n_embd * 4));
        CK(cudaMalloc(&d_hot_xq, 8 * 384)); CK(cudaMalloc(&d_hot_xq_h, 8 * 2 * 384));
        CK(cudaMalloc(&d_hot_gate, 8 * 512 * 4)); CK(cudaMalloc(&d_hot_up, 8 * 512 * 4)); CK(cudaMalloc(&d_hot_down, 8 * 2048 * 4));
        {
            size_t freeb = 0, totb = 0; CK(cudaMemGetInfo(&freeb, &totb));
            setup_hot_cache(cfg, freeb);
        }
        partial_preload(cfg);
        int nw = cfg.workers;
        w_gate.assign((size_t)nw * n_ff, 0.f); w_up.assign((size_t)nw * n_ff, 0.f); w_h.assign((size_t)nw * n_ff, 0.f);
        w_down.assign((size_t)nw * n_embd, 0.f); w_hq.resize((size_t)nw * 2);
        pool.start(nw, cfg.prio >= 2);
        for (int i = 0; i < 8; ++i) b2_cnt[i].store(0);
        // init buffers that must be zero
        CK(cudaMemset(d_res, 0, hc_dim * 4));
        CK(cudaStreamSynchronize(stream));
        build_graphs();
        if (!cfg.selftest) launch_helper.start(stream);
        { MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms); GlobalMemoryStatusEx(&ms); PROCESS_MEMORY_COUNTERS_EX pmc{}; pmc.cb = sizeof(pmc); GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc)); printf("[load] done in %.1fs availablePhys=%.1f GiB, WS=%.1f GiB, pagefaults=%llu\n", std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(), ms.ullAvailPhys / 1073741824.0, pmc.WorkingSetSize / 1073741824.0, (unsigned long long)pmc.PageFaultCount); }
    }

    void host_embed(int token) {
        const uint8_t* row = tok_embd + (size_t)token * tok_embd_row_bytes;
        float* dst = h_res_init; // first 2048 floats as temp
        dequant_to_f32(tok_embd_type, row, dst, n_embd);
        for (int s = 1; s < hc; ++s) memcpy(h_res_init + (size_t)s * n_embd, h_res_init, n_embd * 4);
        CK(cudaMemcpyAsync(d_res, h_res_init, hc * n_embd * 4, cudaMemcpyHostToDevice, stream));
    }

    void host_ple_emb(int token, int pos) {
        int ctx[3]; ctx[0] = token;
        int p1 = pos >= 1 ? tok_hist[pos - 1] : -1;
        int p2 = pos >= 2 ? tok_hist[pos - 2] : -1;
        bool cut = false; int t1 = cut ? -1 : p1; cut = cut || t1 < 0 || t1 == ple_eos; ctx[1] = cut ? ple_eos : t1;
        int t2 = cut ? -1 : p2; cut = cut || t2 < 0 || t2 == ple_eos; ctx[2] = cut ? ple_eos : t2;
        uint64_t mixed2 = (uint64_t)ctx[0] * ple_mult[0] ^ (uint64_t)ctx[1] * ple_mult[1];
        uint64_t mixed3 = mixed2 ^ (uint64_t)ctx[2] * ple_mult[2];
        int ngram = ple_ngram;
        for (int n = 2; n <= ngram; ++n) {
            uint64_t mixed = (n == 2) ? mixed2 : mixed3;
            int base = (n - 2) * ple_hpr;
            for (int g = 0; g < ple_hpr; ++g) {
                int hi = base + g;
                uint64_t row = mixed % ple_vsz[hi] + ple_off[hi];
                const uint8_t* raw = ple_table + (size_t)row * (ple_row_dim / 32) * 18;
                dequant_iq4_nl(raw, h_ple_emb + (size_t)hi * ple_row_dim, ple_row_dim);
            }
        }
        CK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, ple_embd_dim * 4, cudaMemcpyHostToDevice, stream));
    }

    inline int vhead_khead(int vh) const { return vh % ssm_nk; }

    static inline void expert_gemv(int type, int n_in, int n_out, const uint8_t* w, const void* xq, float* y) {
        if (type == 12) gemv_q4k_q8k_f32(w, xq, y, n_in, n_out);
        else if (type == 13) gemv_q5k_q8k_f32(w, xq, y, n_in, n_out);
        else if (type == 14) gemv_q6k_q8k_f32(w, xq, y, n_in, n_out);
        else if (type == 23) gemv_iq4xs_q8k_f32(w, xq, y, n_in, n_out);
        else { fprintf(stderr, "unsupported expert type %d\n", type); exit(1); }
    }

    int cpu_n = 0; int cpu_ids[8] = {0}; float cpu_wts[8] = {0}; int cpu_e_start[9] = {0};
    int cpu_nthreads = 0;
    QLayer* cpu_layer = nullptr; std::vector<Q8KAct> cpu_xq;
    void cpu_worker_part(int id) {
        QLayer& L = *cpu_layer;
        const int nw = cpu_nthreads;
        const int nc = cpu_n;
        const int gb = n_embd / ggml_blck_size(L.gate_type) * ggml_type_size(L.gate_type);
        const int db = n_ff / ggml_blck_size(L.down_type) * ggml_type_size(L.down_type);
        if (nw >= nc) {
            if (id >= nw) return;
            int e = 0; while (e < nc && id >= cpu_e_start[e + 1]) ++e;
            if (e >= nc) return;
            int part = id - cpu_e_start[e], parts = cpu_e_start[e + 1] - cpu_e_start[e];
            const int r0 = part * n_ff / parts, r1 = (part + 1) * n_ff / parts;
            const int ex = cpu_ids[e]; const float wt = cpu_wts[e];
            const uint8_t* gw = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
            const uint8_t* uw = L.up_exps + (size_t)ex * L.gate_expert_bytes;
            const uint8_t* dw = L.down_exps + (size_t)ex * L.down_expert_bytes;
            float* gate = exp_gate[e]; float* up = exp_up[e]; float* h = exp_h[e];
            expert_gemv(L.gate_type, n_embd, r1 - r0, gw + (size_t)r0 * gb, cpu_xq.data(), gate + r0);
            expert_gemv(L.gate_type, n_embd, r1 - r0, uw + (size_t)r0 * gb, cpu_xq.data(), up + r0);
            for (int i = r0; i < r1; ++i) { float v = gate[i]; h[i] = (v / (1.f + expf(-v))) * up[i]; }
            if (parts > 1) {
                b2_cnt[e].fetch_add(1, std::memory_order_release); b2_cnt[e].notify_all();
                int cur = b2_cnt[e].load(std::memory_order_acquire);
                while (cur < b2_target[e]) { b2_cnt[e].wait(cur, std::memory_order_acquire); cur = b2_cnt[e].load(std::memory_order_acquire); }
            }
            Q8KAct hq[2]; quantize_q8k(h, n_ff, hq);
            const int d0 = part * n_embd / parts, d1 = (part + 1) * n_embd / parts;
            float* slot = out_slots_cpu + (size_t)e * n_embd;
            expert_gemv(L.down_type, n_ff, d1 - d0, dw + (size_t)d0 * db, hq, slot + d0);
            for (int i = d0; i < d1; ++i) slot[i] *= wt;
        } else {
            for (int e = id; e < nc; e += nw) {
                const int ex = cpu_ids[e]; const float wt = cpu_wts[e];
                const uint8_t* gw = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
                const uint8_t* uw = L.up_exps + (size_t)ex * L.gate_expert_bytes;
                const uint8_t* dw = L.down_exps + (size_t)ex * L.down_expert_bytes;
                float* gate = exp_gate[e]; float* up = exp_up[e]; float* h = exp_h[e];
                expert_gemv(L.gate_type, n_embd, n_ff, gw, cpu_xq.data(), gate);
                expert_gemv(L.gate_type, n_embd, n_ff, uw, cpu_xq.data(), up);
                for (int i = 0; i < n_ff; ++i) { float v = gate[i]; h[i] = (v / (1.f + expf(-v))) * up[i]; }
                Q8KAct hq[2]; quantize_q8k(h, n_ff, hq);
                float* slot = out_slots_cpu + (size_t)e * n_embd;
                expert_gemv(L.down_type, n_ff, n_embd, dw, hq, slot);
                for (int i = 0; i < n_embd; ++i) slot[i] *= wt;
            }
        }
    }
    void cpu_experts_start(QLayer& L, const float* cur, const int* ex_ids, const float* wts, int n_cpu) {
        cpu_n = n_cpu; cpu_layer = &L;
        if (n_cpu <= 0) return;
        memcpy(cpu_ids, ex_ids, sizeof(int) * n_cpu); memcpy(cpu_wts, wts, sizeof(float) * n_cpu);
        cpu_xq.resize(n_embd / 256); quantize_q8k(cur, n_embd, cpu_xq.data());
        const int nw = cfg.workers;
        cpu_nthreads = nw;
        if (nw >= n_cpu) {
            int base = nw / n_cpu, rem = nw % n_cpu;
            cpu_e_start[0] = 0;
            for (int e = 0; e < n_cpu; ++e) {
                int parts = base + (e < rem ? 1 : 0);
                cpu_e_start[e + 1] = cpu_e_start[e] + parts;
                b2_target[e] = b2_cnt[e].load() + parts;
            }
        }
        pool.start_job([this](int id) { cpu_worker_part(id); });
    }
    void cpu_experts_wait(float* out2048) {
        if (cpu_n <= 0) { memset(out2048, 0, n_embd * 4); return; }
        pool.wait_job();
        for (int i = 0; i < n_embd; ++i) {
            float sum = 0.f;
            for (int e = 0; e < cpu_n; ++e) sum += out_slots_cpu[(size_t)e * n_embd + i];
            out2048[i] = sum;
        }
    }
    void run_cpu_experts_n(QLayer& L, const float* cur, const int* ex_ids, const float* wts, int n_cpu, float* out2048) {
        cpu_experts_start(L, cur, ex_ids, wts, n_cpu);
        cpu_experts_wait(out2048);
    }

    void run_cpu_experts(QLayer& L, const float* cur, const int* ids, const float* wts, float* out2048) {
        run_cpu_experts_n(L, cur, ids, wts, 8, out2048);
    }

    void select_experts(const float* logits, int* ids, float* wts) {
        float probs[256];
        float mx = logits[0]; for (int i = 1; i < n_expert; ++i) mx = fmaxf(mx, logits[i]);
        double sum = 0; for (int i = 0; i < n_expert; ++i) { probs[i] = expf(logits[i] - mx); sum += probs[i]; }
        float inv = (float)(1.0 / sum); for (int i = 0; i < n_expert; ++i) probs[i] *= inv;
        bool used[256] = {false};
        float wsum = 0.f;
        for (int j = 0; j < topk; ++j) {
            float best = -1.f; int bi = 0;
            for (int i = 0; i < n_expert; ++i) if (!used[i] && (probs[i] > best)) { best = probs[i]; bi = i; }
            used[bi] = true; ids[j] = bi; wts[j] = best; wsum += best;
        }
        float winv = 1.f / wsum;
        for (int j = 0; j < topk; ++j) wts[j] *= winv;
    }

    void enqueue_attn_hc(QLayer& L, bool skip_norm = false) {
        cudaStream_t st = stream;
        if (!skip_norm) q4_group_rmsnorm_quant(d_res, L.hc_attn_norm, d_xn, d_x8, hc, n_embd, eps, st);
        q4_hc_down_inj_gemv(L.hc_attn_down_inj, d_x8, d_lo, d_inj_w, hc_lr + hc, hc_dim, 1.0f / hc, st);
        q4_gemv_hc_up_from_f32(L.hc_attn_up, d_lo, d_gate, hc_dim, st);
        q4_hc_mix_quant(d_xn, d_gate, d_cur, d_x8, hc, n_embd, 1.0f / hc, st);
    }
    void enqueue_attention(QLayer& L) {
        cudaStream_t st = stream;
        if (L.is_linear) {
            gpu_gemv_q8i(L.wqkv_z, d_x8, d_qkvz, 12288, n_embd, st);
            gpu_gemv_q8i(L.ssm_beta_alpha, d_x8, d_ba, 64, n_embd, st);
            q4_gdn_conv_norm(d_qkvz, L.ssm_conv_state, L.ssm_conv_w, d_qn, d_kn, d_convout + 4096, 8192, eps, st);
            q4_gdn_step(d_qn, d_kn, d_convout + 4096, d_ba, L.ssm_dt, L.ssm_a, L.ssm_state, d_delta_out, 16, 32, 128, st);
            q4_gdn_norm_gated_quant(d_delta_out, d_qkvz + 8192, L.ssm_norm, d_x8, 32, 128, eps, st);
            gpu_gemv_q8i(L.ssm_out, d_x8, d_attn_out, n_embd, 4096, st);
        } else {
            gpu_gemv_q8i(L.attn_q, d_x8, d_qgate, 8192, n_embd, st);
            gpu_gemv_q8i(L.attn_k, d_x8, d_kraw, 512, n_embd, st);
            gpu_gemv_q8i(L.attn_v, d_x8, d_vraw, 512, n_embd, st);
            gpu_gemv_half(L.idx_q_proj, d_cur, d_iq_in, 512, n_embd, st);
            gpu_gemv_half(L.idx_k_proj, d_cur, d_ik_in, 128, n_embd, st);
            q4_attn_prep(d_qgate, d_kraw, d_vraw, L.attn_q_norm, L.attn_k_norm, inv_freq, d_pos, L.kcache, L.vcache, d_q_out, max_ctx, eps, st);
            q4_idx_prep(d_iq_in, d_ik_in, L.idx_q_norm, inv_freq, d_pos, L.idx_raw, d_iq_out, max_ctx, eps, st);
            q4_idx_pool(L.idx_raw, L.idx_k_norm, inv_freq, L.idx_pooled, eps, d_pos, st);
            q4_idx_select(d_iq_out, L.idx_pooled, idx_topk / idx_comp, d_sel, d_nsel, d_pos, max_ctx / 4 + 4, st);
            if (L.kv_host) q4_attn_qsa_host(d_q_out, d_qgate, d_sel, d_nsel, L.kcache, L.vcache, max_ctx, d_qsa_k, d_qsa_v, d_qsa_scores, d_attn_pre, st);
            else q4_attn_qsa(d_q_out, d_qgate, d_sel, d_nsel, L.kcache, L.vcache, max_ctx, d_attn_pre, st);
            gpu_quant_x8(d_attn_pre, d_x8, 4096, st);
            gpu_gemv_q8i(L.attn_wo, d_x8, d_attn_out, n_embd, 4096, st);
        }
    }
    void enqueue_ple(QLayer& L) {
        cudaStream_t st = stream;
        gpu_gemv_half(L.ple_key, d_ple_emb, d_ple_a, hc_dim, ple_embd_dim, st);
        gpu_gemv_half(L.ple_value, d_ple_emb, d_ple_val, n_embd, ple_embd_dim, st);
        q4_ple_gate(d_ple_a, d_res, L.ple_norm_key, L.ple_norm_query, d_ple_val, d_ple_b, n_embd, eps, st);
        q4_group_rmsnorm(d_ple_b, L.ple_norm_conv, d_ple_c, hc, n_embd, eps, st);
        q4_ple_conv_add(d_ple_c, L.ple_conv_state, L.ple_conv_w, d_ple_b, d_res, hc_dim, st);
    }
    void enqueue_ffn_hc_router_shared(QLayer& L, bool skip_norm = false, bool compute_sg = true) {
        cudaStream_t st = stream;
        if (!skip_norm) q4_group_rmsnorm_quant(d_res, L.hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, st);
        q4_hc_down_inj_gemv(L.hc_ffn_down_inj, d_x8, d_lo, d_inj_w2, hc_lr + hc, hc_dim, 1.0f / hc, st);
        q4_gemv_hc_up_from_f32(L.hc_ffn_up, d_lo, d_gate, hc_dim, st);
        q4_hc_mix_quant(d_xn, d_gate, d_cur, d_x8, hc, n_embd, 1.0f / hc, st);
        gpu_gemv_f32(L.gate_inp, d_cur, d_router, n_expert, n_embd, st);
        q4_signal(d_cur, d_router, d_cur_host_map, d_router_host_map, d_flag_map, n_embd, n_expert, st);
        gpu_gemv_q8i(L.sh_gateup, d_x8, d_sh_gu, 2 * n_shexp, n_embd, st);
        q4_shared_swiglu_quant(d_sh_gu, d_x8, n_shexp, st);
        gpu_gemv_q8i(L.sh_down, d_x8, d_sh_out, n_embd, n_shexp, st);
        if (compute_sg) q4_dot_sigmoid(L.gate_inp_shexp_dev, d_cur, d_sg, n_embd, st);
    }
    void enqueue_head(bool skip_norm = false) {
        cudaStream_t st = stream;
        if (!skip_norm) q4_group_rmsnorm_quant(d_res, head_norm, d_xn, d_x8, hc, n_embd, eps, st);
        q4_hc_down_inj_gemv(head_down, d_x8, d_lo, d_inj_w2, hc_lr, hc_dim, 1.0f / hc, st);
        q4_gemv_hc_up_from_f32(head_up, d_lo, d_gate, hc_dim, st);
        q4_hc_mix_quant(d_xn, d_gate, d_cur, d_x8, hc, n_embd, 1.0f / hc, st);
        gpu_gemv_q8i(wout, d_x8, d_logits, vocab, n_embd, st);
        q4_argmax(d_logits, vocab, d_argmax_vals, d_argmax_idx, d_argmax, st);
    }
    void enqueue_hot_plan() {
        CK(cudaMemcpyAsync(d_hot_plan, h_hot_plan, sizeof(HotPlanQ), cudaMemcpyHostToDevice, stream));
        q4_hot_prepare(d_hot_plan, d_hot_cache, d_cur, d_hot_xq, d_hot_gate, d_hot_up, d_hot_xq_h, d_hot_down, d_hot_moe, stream);
    }
    // Prefix snapshots for API request reuse (system prompt + last full prompt in agent loop).
    struct PrefixSnapshot {
        std::string key;
        int pos = 0;
        std::vector<int> tok_hist;
        std::vector<std::vector<uint8_t>> ssm, ssmconv, pleconv, kvk, kvv, idxpool, idxraw;
    };
    std::unordered_map<std::string, std::unique_ptr<PrefixSnapshot>> psnaps;

    static size_t snapshot_est_bytes(int pos) {
        return (size_t)70000000u + (size_t)pos * 22000u;
    }

    bool save_prefix_snapshot(const std::string& key, int pos) {
        size_t est = snapshot_est_bytes(pos);
        if (est > (size_t)760u * 1024 * 1024) return false;
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms); GlobalMemoryStatusEx(&ms);
        if (ms.ullAvailPhys < est + (size_t)700u * 1024 * 1024) return false;
        launch_helper.wait_launch();
        CK(cudaStreamSynchronize(stream));
        auto snap = std::make_unique<PrefixSnapshot>();
        snap->key = key; snap->pos = pos; snap->tok_hist = tok_hist;
        snap->ssm.resize(n_layer); snap->ssmconv.resize(n_layer); snap->pleconv.resize(n_layer);
        snap->kvk.resize(n_layer); snap->kvv.resize(n_layer); snap->idxpool.resize(n_layer); snap->idxraw.resize(n_layer);
        int groups = pos / 4;
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            if (L.ssm_state) {
                size_t b = (size_t)ssm_nv * ssm_hd * ssm_hd * 4;
                snap->ssm[l].resize(b);
                CK(cudaMemcpy(snap->ssm[l].data(), L.ssm_state, b, cudaMemcpyDeviceToHost));
            }
            if (L.ssm_conv_state) {
                size_t b = (size_t)3 * 8192 * 4;
                snap->ssmconv[l].resize(b);
                CK(cudaMemcpy(snap->ssmconv[l].data(), L.ssm_conv_state, b, cudaMemcpyDeviceToHost));
            }
            if (L.ple_conv_state) {
                size_t b = (size_t)9 * hc_dim * 4;
                snap->pleconv[l].resize(b);
                CK(cudaMemcpy(snap->pleconv[l].data(), L.ple_conv_state, b, cudaMemcpyDeviceToHost));
            }
            if (L.kcache) {
                if (!L.kv_host) return false;
                size_t rowb = (size_t)head_dim * 2;
                size_t seg = (size_t)pos * rowb;
                snap->kvk[l].resize(seg * n_head_kv);
                snap->kvv[l].resize(seg * n_head_kv);
                for (int h = 0; h < n_head_kv; ++h) {
                    const uint8_t* sk = (const uint8_t*)L.kcache_h + (size_t)h * max_ctx * rowb;
                    const uint8_t* sv = (const uint8_t*)L.vcache_h + (size_t)h * max_ctx * rowb;
                    memcpy(snap->kvk[l].data() + (size_t)h * seg, sk, seg);
                    memcpy(snap->kvv[l].data() + (size_t)h * seg, sv, seg);
                }
                size_t pb = (size_t)groups * idx_hdim * 4;
                snap->idxpool[l].resize(pb);
                if (pb) CK(cudaMemcpy(snap->idxpool[l].data(), L.idx_pooled, pb, cudaMemcpyDeviceToHost));
                size_t rb = (size_t)4 * idx_hdim * 4;
                snap->idxraw[l].resize(rb);
                CK(cudaMemcpy(snap->idxraw[l].data(), L.idx_raw, rb, cudaMemcpyDeviceToHost));
            }
        }
        bool is_sys = key.rfind("sys:", 0) == 0;
        for (auto it = psnaps.begin(); it != psnaps.end();) {
            bool cur_sys = it->first.rfind("sys:", 0) == 0;
            if ((!is_sys && !cur_sys) || (is_sys && cur_sys && it->first != key)) it = psnaps.erase(it);
            else ++it;
        }
        psnaps[key] = std::move(snap);
        return true;
    }

    int load_prefix_snapshot(const std::string& key) {
        auto it = psnaps.find(key);
        if (it == psnaps.end()) return -1;
        PrefixSnapshot* psnap = it->second.get();
        int pos = psnap->pos;
        launch_helper.wait_launch();
        CK(cudaStreamSynchronize(stream));
        int groups = pos / 4;
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            if (!psnap->ssm[l].empty()) CK(cudaMemcpy(L.ssm_state, psnap->ssm[l].data(), psnap->ssm[l].size(), cudaMemcpyHostToDevice));
            if (!psnap->ssmconv[l].empty()) CK(cudaMemcpy(L.ssm_conv_state, psnap->ssmconv[l].data(), psnap->ssmconv[l].size(), cudaMemcpyHostToDevice));
            if (!psnap->pleconv[l].empty()) CK(cudaMemcpy(L.ple_conv_state, psnap->pleconv[l].data(), psnap->pleconv[l].size(), cudaMemcpyHostToDevice));
            if (!psnap->kvk[l].empty()) {
                size_t rowb = (size_t)head_dim * 2;
                size_t seg = (size_t)pos * rowb;
                for (int h = 0; h < n_head_kv; ++h) {
                    uint8_t* dk = (uint8_t*)L.kcache_h + (size_t)h * max_ctx * rowb;
                    uint8_t* dv = (uint8_t*)L.vcache_h + (size_t)h * max_ctx * rowb;
                    memcpy(dk, psnap->kvk[l].data() + (size_t)h * seg, seg);
                    memcpy(dv, psnap->kvv[l].data() + (size_t)h * seg, seg);
                }
                size_t pb = (size_t)groups * idx_hdim * 4;
                if (pb) CK(cudaMemcpy(L.idx_pooled, psnap->idxpool[l].data(), pb, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(L.idx_raw, psnap->idxraw[l].data(), psnap->idxraw[l].size(), cudaMemcpyHostToDevice));
            }
        }
        tok_hist = psnap->tok_hist;
        *h_flag = 0; *h_wait_target = 0; *h_cpu_ready = 0; seq_expected = 0; wait_seq = 0;
        CK(cudaStreamSynchronize(stream));
        return pos;
    }

    // Reset conversational/KV state between API requests without reallocating model/weights.
    // Host KV and pooled indexer entries are write-before-read for positions 0..pos, so no large memsets needed.
    void reset_context() {
        launch_helper.wait_launch();
        CK(cudaStreamSynchronize(stream));
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            if (L.ssm_state) CK(cudaMemset(L.ssm_state, 0, (size_t)ssm_nv * ssm_hd * ssm_hd * 4));
            if (L.ssm_conv_state) CK(cudaMemset(L.ssm_conv_state, 0, (size_t)3 * 8192 * 4));
            if (L.ple_conv_state) CK(cudaMemset(L.ple_conv_state, 0, (size_t)9 * hc_dim * 4));
        }
        CK(cudaMemset(d_res, 0, hc_dim * 4));
        *h_flag = 0; *h_wait_target = 0; *h_cpu_ready = 0;
        seq_expected = 0; wait_seq = 0;
        tok_hist.clear();
        CK(cudaStreamSynchronize(stream));
    }

    void build_graphs() {
        using clk = std::chrono::high_resolution_clock;
        auto tg0 = clk::now();
        // warmup all kernels outside capture
        { int p3 = 3; CK(cudaMemcpyAsync(d_pos, &p3, 4, cudaMemcpyHostToDevice, stream)); }
        enqueue_attn_hc(layers[0]); enqueue_attention(layers[0]);
        q4_hc_combine(d_res, d_attn_out, d_inj_w, hc, n_embd, stream);
        enqueue_ple(layers[ple_layer]);
        enqueue_attn_hc(layers[ple_layer]); enqueue_attention(layers[ple_layer]);
        q4_hc_combine(d_res, d_attn_out, d_inj_w, hc, n_embd, stream);
        enqueue_attn_hc(layers[3]); enqueue_attention(layers[3]);
        q4_hc_combine(d_res, d_attn_out, d_inj_w, hc, n_embd, stream);
        enqueue_ffn_hc_router_shared(layers[0]);
        q4_add_shared_gate(d_moe_cpu_host_map, d_hot_moe, d_sh_out, d_sg, d_ffn_out, n_embd, stream);
        q4_hc_combine(d_res, d_ffn_out, d_inj_w2, hc, n_embd, stream);
        q4_hc_combine_norm_quant(d_res, d_attn_out, d_inj_w, layers[0].hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        q4_add_shared_hc_norm_quant(d_res, d_moe_cpu_host_map, d_hot_moe, d_sh_out, d_sg, d_inj_w2, layers[0].hc_attn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        q4_add_shared_hc_norm_quant_gate(d_res, d_moe_cpu_host_map, d_hot_moe, d_sh_out, layers[0].gate_inp_shexp_dev, d_cur, d_inj_w2, layers[0].hc_attn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
        enqueue_head();
        { HotPlanQ z{}; *h_hot_plan = z; CK(cudaMemcpy(d_hot_plan, h_hot_plan, sizeof(HotPlanQ), cudaMemcpyHostToDevice)); enqueue_hot_plan(); }
        CK(cudaStreamSynchronize(stream));
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            if (L.ssm_state) CK(cudaMemset(L.ssm_state, 0, (size_t)ssm_nv * ssm_hd * ssm_hd * 4));
            if (L.ssm_conv_state) CK(cudaMemset(L.ssm_conv_state, 0, (size_t)3 * 8192 * 4));
            if (L.ple_conv_state) CK(cudaMemset(L.ple_conv_state, 0, (size_t)9 * hc_dim * 4));
            if (L.kcache) { if (!L.kv_host) { CK(cudaMemset(L.kcache, 0, (size_t)n_head_kv * max_ctx * head_dim * 2)); CK(cudaMemset(L.vcache, 0, (size_t)n_head_kv * max_ctx * head_dim * 2)); } CK(cudaMemset(L.idx_raw, 0, (size_t)4 * idx_hdim * 4)); CK(cudaMemset(L.idx_pooled, 0, (size_t)(max_ctx / idx_comp + 2) * idx_hdim * 4)); }
        }
        CK(cudaMemset(d_res, 0, hc_dim * 4));
        *h_flag = 0; *h_wait_target = 0; *h_cpu_ready = 0; seq_expected = 0; wait_seq = 0;
        CK(cudaStreamSynchronize(stream));
        auto begin_cap = [&]() { CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); };
        auto end_cap = [&]() { cudaGraph_t g = nullptr; CK(cudaStreamEndCapture(stream, &g)); cudaGraphExec_t ex = nullptr; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g)); return ex; };
        begin_cap();
        enqueue_attn_hc(layers[0]); enqueue_attention(layers[0]);
        q4_hc_combine_norm_quant(d_res, d_attn_out, d_inj_w, layers[0].hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        enqueue_ffn_hc_router_shared(layers[0], true, true);
        g_layer0 = end_cap();
        g_layer.assign(n_layer, nullptr);
        for (int l = 1; l < n_layer; ++l) {
            begin_cap();
            enqueue_hot_plan();
            gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
            if (l == ple_layer) {
                q4_add_shared_gate(d_moe_cpu_host_map, d_hot_moe, d_sh_out, d_sg, d_ffn_out, n_embd, stream);
                q4_hc_combine(d_res, d_ffn_out, d_inj_w2, hc, n_embd, stream);
                enqueue_ple(layers[l]);
                enqueue_attn_hc(layers[l]);
            } else {
                q4_add_shared_hc_norm_quant_gate(d_res, d_moe_cpu_host_map, d_hot_moe, d_sh_out, layers[l - 1].gate_inp_shexp_dev, d_cur, d_inj_w2, layers[l].hc_attn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
                enqueue_attn_hc(layers[l], true);
            }
            enqueue_attention(layers[l]);
            q4_hc_combine_norm_quant(d_res, d_attn_out, d_inj_w, layers[l].hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
            enqueue_ffn_hc_router_shared(layers[l], true, false);
            g_layer[l] = end_cap();
        }
        begin_cap();
        enqueue_hot_plan();
        gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
        q4_add_shared_hc_norm_quant_gate(d_res, d_moe_cpu_host_map, d_hot_moe, d_sh_out, layers[n_layer - 1].gate_inp_shexp_dev, d_cur, d_inj_w2, head_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        enqueue_head(true);
        g_final = end_cap();
        printf("[load] CUDA graphs built in %.2fs (%d layer graphs + layer0 + final)\n", std::chrono::duration<double>(clk::now() - tg0).count(), n_layer - 1);
    }

    int forward_token(int token, int pos) {
        using clk = std::chrono::high_resolution_clock;
        tok_hist.push_back(token);
        promo_budget = cfg.promo_budget;
        cudaStream_t st = stream;
        host_embed(token);
        CK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(g_layer0, st));
        int exp = ++seq_expected;
        for (int l = 0; l < n_layer; ++l) {
            auto ta = clk::now();
            while (*(volatile int*)h_flag != exp) {
                int le = launch_helper.err.load(std::memory_order_relaxed);
                if (le != 0) { fprintf(stderr, "async graph launch failed: %s\n", cudaGetErrorString((cudaError_t)le)); exit(1); }
                _mm_pause();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (cfg.profile) t_router += std::chrono::duration<double>(clk::now() - ta).count();
            auto tb = clk::now();
            int ids[8]; float wts[8];
            select_experts(h_router, ids, wts);
            if (cfg.stats) { for (int j = 0; j < 8; ++j) { expert_counts[(size_t)l * 256 + ids[j]]++; total_picks++; } }
            for (int j = 0; j < 8; ++j) run_counts[(size_t)l * 256 + ids[j]]++;
            QLayer& L = layers[l];
            if (n_slots > 0) {
                for (int j = 0; j < 8; ++j) hot_ecnt[(size_t)l * 256 + ids[j]]++;
                if (promo_budget > 0) {
                    int cand[8], nc = 0;
                    for (int j = 0; j < 8; ++j) {
                        int ex = ids[j]; int idx = l * 256 + ex;
                        if (hot_off_of[idx] != 0xFFFFFFFFu || hot_ecnt[idx] < 3) continue;
                        bool dup = false; for (int q = 0; q < nc; ++q) if (cand[q] == ex) dup = true;
                        if (!dup) cand[nc++] = ex;
                    }
                    std::sort(cand, cand + nc, [&](int a, int b) { return hot_ecnt[l * 256 + a] > hot_ecnt[l * 256 + b]; });
                    const int cid = layer_class[l];
                    auto& hc = hot_classes[cid];
                    for (int c = 0; c < nc && promo_budget > 0; ++c) {
                        int ex = cand[c]; int idx = l * 256 + ex;
                        if (!hc.free_off.empty()) {
                            uint32_t offv = hc.free_off.back(); hc.free_off.pop_back();
                            hot_off_of[idx] = offv; hot_promote_now(l, ex, offv, true); promo_budget--; hot_promotions++;
                        } else {
                            if (hc.victim_idx < 0 || hot_off_of[hc.victim_idx] == 0xFFFFFFFFu) {
                                int vc = 1 << 30, vk = -1;
                                for (int k = 0; k < n_layer * 256; ++k) {
                                    if (layer_class[k >> 8] != cid) continue;
                                    if (hot_off_of[k] != 0xFFFFFFFFu && hot_ecnt[k] < vc) { vc = hot_ecnt[k]; vk = k; }
                                }
                                hc.victim_idx = vk; hc.victim_cnt = vk >= 0 ? vc : 0;
                            }
                            if (hc.victim_idx >= 0 && hot_ecnt[idx] >= 2 * hot_ecnt[hc.victim_idx] + 6) {
                                uint32_t offv = hot_off_of[hc.victim_idx]; hot_off_of[hc.victim_idx] = 0xFFFFFFFFu;
                                hot_off_of[idx] = offv; hc.victim_idx = -1;
                                hot_promote_now(l, ex, offv, true); promo_budget--; hot_promotions++;
                            }
                        }
                    }
                }
            }
            HotPlanQ hp{}; hp.gate_type = L.gate_type; hp.down_type = L.down_type; hp.gate_bytes = (int)L.gate_expert_bytes; hp.down_bytes = (int)L.down_expert_bytes;
            int n_cpu = 0; int cpu_ex[8]; float cpu_wt[8];
            for (int j = 0; j < 8; ++j) {
                int ex = ids[j]; int idx = l * 256 + ex;
                uint32_t offv = (n_slots > 0) ? hot_off_of[idx] : 0xFFFFFFFFu;
                if (offv != 0xFFFFFFFFu) { hp.off[hp.n] = offv; hp.weight[hp.n] = wts[j]; hp.n++; hot_picks_total++; }
                else { cpu_ex[n_cpu] = ex; cpu_wt[n_cpu] = wts[j]; n_cpu++; }
                all_picks_total++;
            }
            *h_hot_plan = hp;
            auto tc = clk::now();
            if (cfg.profile) t_select += std::chrono::duration<double>(tc - tb).count();
            if (l + 1 == ple_layer) host_ple_emb(token, pos);
            int T = ++wait_seq;
            *h_wait_target = T;
            std::atomic_thread_fence(std::memory_order_release);
            if (l + 1 < n_layer) launch_helper.launch(g_layer[l + 1]);
            else launch_helper.launch(g_final);
            std::atomic_thread_fence(std::memory_order_release);
            cpu_experts_start(L, h_cur, cpu_ex, cpu_wt, n_cpu);
            cpu_experts_wait(h_moe_cpu);
            auto td = clk::now();
            if (cfg.profile) t_cpu += std::chrono::duration<double>(td - tc).count();
            std::atomic_thread_fence(std::memory_order_release);
            *h_cpu_ready = T;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (l + 1 < n_layer) exp = ++seq_expected;
        }
        auto th = clk::now();
        launch_helper.wait_launch();
        if (cfg.temp <= 0.0f) {
            CK(cudaMemcpyAsync(h_argmax, d_argmax, 4, cudaMemcpyDeviceToHost, st));
            if (!cfg.dump_logits.empty()) CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, st));
        } else {
            CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        if (cfg.profile) t_head += std::chrono::duration<double>(clk::now() - th).count();
        return 0;
    }

    int sample() {
        if (cfg.temp <= 0.0f) return *h_argmax;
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

    void selftest() {
        // test Q5_K and IQ4_XS gemv vs dequant+fp32 dot
        for (int l : {0, 8, 32}) {
            QLayer& L = layers[l];
            const GgufTensor* tg = T("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            const GgufTensor* td = T("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            printf("[selftest] layer %d gate_type=%d down_type=%d gate_bytes=%zu down_bytes=%zu\n", l, L.gate_type, L.down_type, L.gate_expert_bytes, L.down_expert_bytes);
            std::vector<float> x(2048); for (int i = 0; i < 2048; ++i) x[i] = sinf(i * 0.013f + l) * 0.5f;
            std::vector<Q8KAct> xq(8); quantize_q8k(x.data(), 2048, xq.data());
            std::vector<float> y(512, 0.f);
            if (L.gate_type == 13) gemv_q5k_q8k_f32(L.gate_exps, xq.data(), y.data(), 2048, 512);
            else if (L.gate_type == 23) gemv_iq4xs_q8k_f32(L.gate_exps, xq.data(), y.data(), 2048, 512);
            else if (L.gate_type == 12) gemv_q4k_q8k_f32(L.gate_exps, (const uint8_t*)xq.data(), y.data(), 2048, 512);
            // reference: dequantize first expert gate tensor (all 512 rows) to float
            int blk = ggml_blck_size(tg->type), tsz = ggml_type_size(tg->type);
            std::vector<float> wf((size_t)512 * 2048);
            dequant_to_f32(tg->type, L.gate_exps, wf.data(), (int64_t)512 * 2048);
            double maxerr = 0, maxref = 0;
            for (int r = 0; r < 512; ++r) {
                float ref = 0.f; for (int i = 0; i < 2048; ++i) ref += wf[(size_t)r * 2048 + i] * x[i];
                maxerr = fmax(maxerr, fabs(ref - y[r])); maxref = fmax(maxref, fabs(ref));
            }
            printf("[selftest] layer %d gate maxabs=%.4e rel=%.3e\n", l, maxerr, maxerr / fmax(1e-9, maxref));
            // down test
            std::vector<float> h(512); for (int i = 0; i < 512; ++i) h[i] = cosf(i * 0.021f) * 0.5f;
            std::vector<Q8KAct> hq(2); quantize_q8k(h.data(), 512, hq.data());
            std::vector<float> yd(2048, 0.f);
            if (L.down_type == 13) gemv_q5k_q8k_f32(L.down_exps, hq.data(), yd.data(), 512, 2048);
            else if (L.down_type == 14) gemv_q6k_q8k_f32(L.down_exps, (const uint8_t*)hq.data(), yd.data(), 512, 2048);
            else if (L.down_type == 12) gemv_q4k_q8k_f32(L.down_exps, (const uint8_t*)hq.data(), yd.data(), 512, 2048);
            std::vector<float> wd((size_t)2048 * 512);
            dequant_to_f32(td->type, L.down_exps, wd.data(), (int64_t)2048 * 512);
            double e2 = 0, r2 = 0;
            for (int r = 0; r < 2048; ++r) {
                float ref = 0.f; for (int i = 0; i < 512; ++i) ref += wd[(size_t)r * 512 + i] * h[i];
                e2 = fmax(e2, fabs(ref - yd[r])); r2 = fmax(r2, fabs(ref));
            }
            printf("[selftest] layer %d down maxabs=%.4e rel=%.3e\n", l, e2, e2 / fmax(1e-9, r2));
        }
        {
            std::vector<float> cur(n_embd, 0.01f), out(n_embd); int ids[8] = {0,1,2,3,4,5,6,7}; float wts[8] = {0.125f,0.125f,0.125f,0.125f,0.125f,0.125f,0.125f,0.125f};
            for (int l : {0, 8, 32}) {
                for (int it = 0; it < 2; ++it) run_cpu_experts(layers[l], cur.data(), ids, wts, out.data());
                auto ta = std::chrono::high_resolution_clock::now();
                for (int it = 0; it < 5; ++it) run_cpu_experts(layers[l], cur.data(), ids, wts, out.data());
                double ms = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ta).count() * 1000.0 / 5.0;
                printf("[selftest] cpu-moe layer %d (gate=%d down=%d): %.2f ms/layer\n", l, layers[l].gate_type, layers[l].down_type, ms);
                for (int nc : {4, 2}) {
                    for (int it = 0; it < 2; ++it) run_cpu_experts_n(layers[l], cur.data(), ids, wts, nc, out.data());
                    auto t2 = std::chrono::high_resolution_clock::now();
                    for (int it = 0; it < 5; ++it) run_cpu_experts_n(layers[l], cur.data(), ids, wts, nc, out.data());
                    double ms2 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t2).count() * 1000.0 / 5.0;
                    printf("[selftest] cpu-moe layer %d n_cpu=%d: %.2f ms/layer\n", l, nc, ms2);
                }
            }
            if (n_slots > 0) {
                for (int l : {0, 8, 32}) {
                    QLayer& L = layers[l];
                    std::vector<float> cur(n_embd), gpu_out(n_embd), cpu_out(n_embd);
                    for (int i = 0; i < n_embd; ++i) cur[i] = sinf(i * 0.017f + l * 0.3f) * 0.4f;
                    CK(cudaMemcpy(d_cur, cur.data(), n_embd * 4, cudaMemcpyHostToDevice));
                    hot_promote_now(l, 0, 0, false);
                    HotPlanQ hp{}; hp.n = 1; hp.gate_type = L.gate_type; hp.down_type = L.down_type;
                    hp.gate_bytes = (int)L.gate_expert_bytes; hp.down_bytes = (int)L.down_expert_bytes;
                    hp.off[0] = 0; hp.weight[0] = 1.0f;
                    *h_hot_plan = hp; CK(cudaMemcpy(d_hot_plan, h_hot_plan, sizeof(HotPlanQ), cudaMemcpyHostToDevice));
                    q4_hot_prepare(d_hot_plan, d_hot_cache, d_cur, d_hot_xq, d_hot_gate, d_hot_up, d_hot_xq_h, d_hot_down, d_hot_moe, stream);
                    CK(cudaStreamSynchronize(stream));
                    CK(cudaMemcpy(gpu_out.data(), d_hot_moe, n_embd * 4, cudaMemcpyDeviceToHost));
                    int id0 = 0; float w1 = 1.0f;
                    run_cpu_experts_n(L, cur.data(), &id0, &w1, 1, cpu_out.data());
                    double e2 = 0, r2 = 0;
                    for (int i = 0; i < n_embd; ++i) { double d = gpu_out[i] - cpu_out[i]; e2 += d * d; r2 += (double)cpu_out[i] * cpu_out[i]; }
                    printf("[selftest] gpu-hot vs cpu layer %d: rel=%.3e\n", l, sqrt(e2 / fmax(1e-20, r2)));
                    hp.n = 8;
                    for (int i = 0; i < 8; ++i) { hp.off[i] = 0; hp.weight[i] = 0.125f; }
                    *h_hot_plan = hp; CK(cudaMemcpy(d_hot_plan, h_hot_plan, sizeof(HotPlanQ), cudaMemcpyHostToDevice));
                    q4_hot_prepare(d_hot_plan, d_hot_cache, d_cur, d_hot_xq, d_hot_gate, d_hot_up, d_hot_xq_h, d_hot_down, d_hot_moe, stream);
                    CK(cudaStreamSynchronize(stream));
                    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                    CK(cudaEventRecord(e0, stream));
                    for (int it = 0; it < 10; ++it) q4_hot_prepare(d_hot_plan, d_hot_cache, d_cur, d_hot_xq, d_hot_gate, d_hot_up, d_hot_xq_h, d_hot_down, d_hot_moe, stream);
                    CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
                    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                    printf("[selftest] gpu-hot layer %d (gate=%d down=%d): %.3f ms/layer (n=8)\n", l, L.gate_type, L.down_type, ms / 10.0);
                    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                }
            }
        }
    }
    void shutdown() { launch_helper.stop_all(); pool.stop_all(); if (stream) cudaStreamSynchronize(stream); }
};

static std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out; const char* p = s.c_str();
    while (*p) { while (*p && !(*p >= '0' && *p <= '9') && *p != '-') ++p; if (!*p) break; char* e; long v = strtol(p, &e, 10); out.push_back((int)v); p = e; }
    return out;
}

int main(int argc, char** argv) {
    Config cfg;
    setvbuf(stdout, NULL, _IONBF, 0);
    bool want_help = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--model") cfg.model = next();
        else if (a == "--model2") cfg.model2 = next();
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
        else if (a == "--stats") cfg.stats = true;
        else if (a == "--selftest") cfg.selftest = true;
        else if (a == "--serve") cfg.serve = true;
        else if (a == "--no-preload") cfg.preload = false;
        else if (a == "--prio") cfg.prio = atoi(next().c_str());
        else if (a == "--no-hot") cfg.no_hot = true;
        else if (a == "--gpu-hot") cfg.gpu_hot = atoi(next().c_str());
        else if (a == "--promo-budget") cfg.promo_budget = atoi(next().c_str());
        else if (a == "--hot-load") cfg.hot_load = next();
        else if (a == "--hot-save") cfg.hot_save = next();
        else if (a == "--cold-load") cfg.cold_load = next();
        else if (a == "--cold-save") cfg.cold_save = next();
        else if (a == "--dump-logits") cfg.dump_logits = next();
        else if (a == "--help" || a == "-h") want_help = true;
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (cfg.model.empty() || argc == 1 || want_help) {
        fprintf(stderr,
            "moe-forge-qwen4 (Qwen4-35B-A3B qwen4exp, AVX2/NASM + CUDA)\n"
            "usage: moe-forge-qwen4 --model <shard1.gguf> [--model2 <shard2.gguf>] --tokens \"id id ...\" [options]\n"
            "  --tokens-file <file>     extra whitespace-separated token ids\n"
            "  --gen N                  tokens to generate (default 32)\n"
            "  --ctx N                  context length 64..524288 (default 4096)\n"
            "  --workers N              CPU expert worker threads (default 8; 8-12 tested best)\n"
            "  --temp F --top-p F --top-k N --seed N --eos ID   sampling (default greedy, eos 248046)\n"
            "  --hot-load <file>        preload GPU hot-expert profile\n"
            "  --hot-save <file>        save hot profile after run\n"
            "  --cold-load <file>       rank host-side cold-expert preload for large context (large-ctx only)\n"
            "  --cold-save <file>       save full expert-frequency profile (all observed experts)\n"
            "  --gpu-hot N              explicit GPU expert cache slots (0 disables, default auto)\n"
            "  --no-hot                 disable GPU hot-expert cache\n"
            "  --promo-budget N         max online promotions per token (default 48)\n"
            "  --no-preload             skip faulting all expert pages into RAM\n"
            "  --prio 0|1|2             NORMAL / ABOVE_NORMAL / HIGH process priority (default 2)\n"
            "  --serve                   persistent stdin/stdout protocol for API frontend (GEN ...)\n"
            "  --bench --profile --stats --dump-logits <file> --selftest\n");
        return want_help ? 0 : 1;
    }
    SetPriorityClass(GetCurrentProcess(), cfg.prio <= 0 ? NORMAL_PRIORITY_CLASS : (cfg.prio == 1 ? ABOVE_NORMAL_PRIORITY_CLASS : HIGH_PRIORITY_CLASS));
    if (cfg.prio >= 2) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    if (cfg.prio >= 2) SetThreadAffinityMask(GetCurrentThread(), 0x7FFFULL); // keep main off helper CPU15
    if (cfg.ctx < 64 || cfg.ctx > 524288) { fprintf(stderr, "--ctx in [64,524288] supported in this build\n"); return 1; }
    if (cfg.workers < 1 || cfg.workers > 32) { fprintf(stderr, "--workers in [1,32]\n"); return 1; }
    if (cfg.selftest) { cfg.tokens = "0"; }
    std::vector<int> prompt = parse_tokens(cfg.tokens);
    if (!cfg.tokens_file.empty()) { FILE* f = fopen(cfg.tokens_file.c_str(), "rb"); if (!f) { perror("tokens file"); return 1; } std::string all; char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof(buf), f)) > 0) all.append(buf, n); fclose(f); auto more = parse_tokens(all); prompt.insert(prompt.end(), more.begin(), more.end()); }
    if (!cfg.serve && prompt.empty()) { fprintf(stderr, "no prompt tokens\n"); return 1; }
    Qwen4Engine eng; eng.load(cfg);
    if (cfg.selftest) { eng.selftest(); eng.shutdown(); return 0; }
    if (cfg.serve) {
        printf("[api] READY\n"); fflush(stdout);
        std::string line;
        int srv_pos = 0;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "PING") { printf("PONG\n"); fflush(stdout); continue; }
            if (line == "QUIT" || line == "EXIT") break;
            if (line == "RESET") {
                eng.reset_context(); srv_pos = 0;
                printf("OK 0\n"); fflush(stdout); continue;
            }
            if (line.rfind("LOAD ", 0) == 0) {
                std::string key = line.substr(5);
                int p = eng.load_prefix_snapshot(key);
                if (p < 0) { printf("ERR no_snapshot\n"); fflush(stdout); continue; }
                srv_pos = p;
                printf("OK %d\n", srv_pos); fflush(stdout); continue;
            }
            if (line.rfind("SAVE ", 0) == 0) {
                std::string key = line.substr(5);
                if (!eng.save_prefix_snapshot(key, srv_pos)) { printf("ERR snapshot_failed\n"); fflush(stdout); continue; }
                printf("OK %d\n", srv_pos); fflush(stdout); continue;
            }
            if (line.rfind("PREFILL ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd; int n = 0;
                if (!(iss >> cmd >> n) || n < 0) { printf("ERR bad_args\n"); fflush(stdout); continue; }
                if (srv_pos + n >= eng.max_ctx) { printf("ERR context_full\n"); fflush(stdout); continue; }
                bool ok = true; int done = 0;
                for (int i = 0; i < n; ++i) {
                    int tok = 0;
                    if (!(iss >> tok)) { ok = false; break; }
                    eng.forward_token(tok, srv_pos++); ++done;
                    if (n >= 1024 && done % 1024 == 0 && done < n) {
                        printf("PROGRESS prefill %d/%d\n", done, n); fflush(stdout);
                    }
                }
                if (!ok) { printf("ERR bad_tokens\n"); fflush(stdout); continue; }
                printf("OK %d\n", srv_pos); fflush(stdout); continue;
            }
            if (line.rfind("GENSTEP ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd; int max_gen = 0, top_k = 0; double temp = 0.0, top_p = 1.0; uint64_t seed = 1234;
                if (!(iss >> cmd >> max_gen >> temp >> top_p >> top_k >> seed) || max_gen < 0) {
                    printf("ERR bad_args\n"); fflush(stdout); continue;
                }
                if (srv_pos <= 0) { printf("ERR empty_prompt\n"); fflush(stdout); continue; }
                eng.cfg.temp = (float)temp; eng.cfg.top_p = (float)top_p; eng.cfg.top_k = top_k; eng.cfg.seed = seed;
                eng.rng.seed(seed);
                int tok = eng.sample();
                int generated = 0;
                int budget = max_gen;
                if (budget > eng.max_ctx - srv_pos) budget = eng.max_ctx - srv_pos;
                for (int g = 0; g < budget; ++g) {
                    if (tok == eng.cfg.eos_id) break;
                    printf("TOK %d\n", tok); fflush(stdout); generated++;
                    if (g + 1 >= budget) break;
                    eng.forward_token(tok, srv_pos++);
                    tok = eng.sample();
                }
                printf("DONE %d %d\n", generated, srv_pos); fflush(stdout);
                continue;
            }
            printf("ERR bad_command\n"); fflush(stdout);
        }
        eng.shutdown();
        return 0;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < prompt.size(); ++i) eng.forward_token(prompt[i], (int)i);
    auto t1 = std::chrono::high_resolution_clock::now();
    double pdt = std::chrono::duration<double>(t1 - t0).count();
    printf("[prefill] %zu tokens in %.3fs (%.2f tok/s)\n", prompt.size(), pdt, prompt.size() / pdt);
    if (!cfg.dump_logits.empty()) { FILE* f = fopen(cfg.dump_logits.c_str(), "wb"); fwrite(eng.h_logits, 4, eng.vocab, f); fclose(f); printf("[dump] logits written to %s\n", cfg.dump_logits.c_str()); }
    int pos = (int)prompt.size();
    int tok = eng.sample();
    if (!cfg.bench && cfg.gen > 0) {
        printf("[gen]");
        for (int g = 0; g < cfg.gen; ++g) {
            if (tok == cfg.eos_id) break;
            printf(" %d", tok);
            if (g + 1 == cfg.gen) break;
            eng.forward_token(tok, pos++); tok = eng.sample();
        }
        printf("\n");
    } else if (cfg.bench) {
        eng.t_router = eng.t_select = eng.t_cpu = eng.t_head = 0;
        auto tb0 = std::chrono::high_resolution_clock::now();
        for (int g = 0; g < cfg.gen; ++g) { eng.forward_token(tok, pos++); tok = eng.sample(); }
        auto tb1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(tb1 - tb0).count();
        printf("[bench] gen=%d time=%.3fs %.2f tok/s (%.1f ms/token)\n", cfg.gen, dt, cfg.gen / dt, dt * 1000.0 / cfg.gen);
        if (cfg.profile) printf("[profile] per-token: gpu-attn+flag=%.2f ms, select=%.2f ms, cpu-moe=%.2f ms, head+sync=%.2f ms\n",
            eng.t_router * 1000.0 / cfg.gen, eng.t_select * 1000.0 / cfg.gen, eng.t_cpu * 1000.0 / cfg.gen, eng.t_head * 1000.0 / cfg.gen);
    }
    if (cfg.stats) {
        std::vector<int> sorted = eng.expert_counts; std::sort(sorted.begin(), sorted.end(), std::greater<int>());
        int tot = eng.total_picks; long long cum = 0;
        printf("[stats] total picks=%d (%.1f per token), nonzero experts=%d\n", tot, tot / (double)(cfg.gen + 1), (int)std::count_if(sorted.begin(), sorted.end(), [](int v){return v>0;}));
        for (int k : {128, 256, 384, 512, 700, 900, 1200, 1600, 2048, 3072}) { cum = 0; for (int i = 0; i < k && i < (int)sorted.size(); ++i) cum += sorted[i]; printf("[stats] top %4d experts cover %.1f%% of picks (top count=%d)\n", k, 100.0 * cum / tot, sorted[0]); }
    }
    if (cfg.stats || cfg.profile) printf("[hot] gpu-cached picks %lld / %lld (%.1f%%), slots=%d, promotions=%lld\n", eng.hot_picks_total, eng.all_picks_total, eng.all_picks_total ? 100.0 * eng.hot_picks_total / eng.all_picks_total : 0.0, eng.n_slots, eng.hot_promotions);
    if (!cfg.hot_save.empty()) eng.save_hot_profile(cfg.hot_save);
    eng.shutdown();
    return 0;
}
