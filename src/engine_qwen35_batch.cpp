#include "common.h"
#include "quant_ref.h"
#include "kernels.h"
#include "gguf.h"
#include "gpu.h"
#include "gpu_qwen4.h"
#include "gpu.h"
#include "gpu_qwen4_batch.h"
#include "cpu_moe_batch.h"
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

static constexpr int Q4_BATCH_MAX = 512;

struct Config {
    std::string model, model2, tokens, tokens_file, dump_logits;
    int gen = 32, ctx = 4096, workers = 16, prio = 2;
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 1234; int eos_id = 248046;
    bool bench = false, profile = false, stats = false, selftest = false, preload = true, no_hot = false, serve = false;
    int gpu_hot = -1, promo_budget = 48;
    int prefill_batch = 32;
    int gpu_kv_prefix = 16384;
    std::string hot_load, hot_save, cold_load, cold_save;
    std::string snapshot_dir = "E:/qwen4_snapshots";
    int snapshot_disk = 1;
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
        if (getenv("MOE_PIN") && !getenv("MOE_NO_PIN")) { int pcpu = 15; const char* ev = getenv("MOE_PIN_CPUS"); if (ev) { int v = atoi(ev); if (v >= 1 && v <= 15) pcpu = v; } DWORD_PTR mask = (DWORD_PTR)1 << (id % pcpu); SetThreadAffinityMask(GetCurrentThread(), mask); }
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
    float *attn_norm = nullptr, *post_attn_norm = nullptr;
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
    int8_t *kcache_gpu = nullptr, *vcache_gpu = nullptr; uint16_t *kscale_gpu = nullptr, *vscale_gpu = nullptr;
    float *idx_raw = nullptr; int8_t *idx_pooled = nullptr; uint16_t *idx_pool_scales = nullptr;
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
    bool is_q35 = false;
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
    int batch_max = 0;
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
    std::vector<cudaGraphExec_t> g_layer_gpu; cudaGraphExec_t g_layer0_gpu = nullptr;
    int kv_gpu_cap = 0;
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
    double cpu_q_acc=0, cpu_c_acc=0, cpu_comb_acc=0, cpu_w_wall=0, cpu_w_max=0, cpu_w_sum=0;
    double cpu_gu_acc=0, cpu_sw_acc=0, cpu_dn_acc=0;
    long long cpu_nchunks_acc=0, cpu_nmax=0, cpu_navg=0;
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
    uint8_t* hot_stage = nullptr; int hot_stage_n = 32, hot_stage_next = 0;
    void* d_stream_cache = nullptr; uint8_t* h_stream_stage = nullptr; int stream_slots = 20;
    std::vector<cudaEvent_t> hot_stage_ev;
    long long hot_picks_total = 0, all_picks_total = 0, hot_promotions = 0;
    std::mt19937_64 rng{1234};
    // ---- batched prefill buffers ----
    float *b_res = nullptr, *b_xn = nullptr, *b_gate = nullptr, *b_cur = nullptr, *b_gate_work = nullptr;
    float *b_attn_out = nullptr, *b_core = nullptr, *b_attn_pre = nullptr;
    float *b_qgate = nullptr, *b_kraw = nullptr, *b_vraw = nullptr, *b_iq_in = nullptr, *b_ik_in = nullptr;
    float *b_qkvz = nullptr, *b_ba = nullptr, *b_router = nullptr, *b_sh_gu = nullptr, *b_sh_h = nullptr, *b_sh_out = nullptr;
    float *b_hot_moe = nullptr, *b_moe_cpu = nullptr, *b_ffn = nullptr, *b_ple_emb = nullptr, *b_ple_a = nullptr, *b_ple_val = nullptr;
    float *b_sg = nullptr, *b_inj_w = nullptr, *b_inj_w2 = nullptr, *b_q_out = nullptr, *b_gate_out = nullptr, *b_idx_iq = nullptr, *b_idx_raw = nullptr;
    int *b_sel = nullptr, *b_nsel = nullptr;
    uint8_t *b_x8 = nullptr;
    int *d_b_pos = nullptr;
    float *h_res_batch = nullptr, *h_cur_batch = nullptr, *h_router_batch = nullptr, *h_moe_cpu_batch = nullptr, *h_ple_batch = nullptr;
    int *h_b_pos = nullptr;
    HotPlanQ *h_batch_plans = nullptr, *d_batch_plans = nullptr;
    Q4HotItem *h_b_items = nullptr, *d_b_items = nullptr;
    Q4HotGateItem *h_b_gitems = nullptr, *d_b_gitems = nullptr;
    int *h_b_toff = nullptr, *d_b_toff = nullptr;
    int *h_b_sel_ids = nullptr, *d_b_sel_ids = nullptr;
    float *h_b_sel_wts = nullptr, *d_b_sel_wts = nullptr;
    uint8_t *b_hot_xq = nullptr, *b_hot_xq_h = nullptr;
    uint16_t *b_hot_gate = nullptr, *b_hot_up = nullptr;
    float *b_lo_inj = nullptr, *b_lo = nullptr, *b_gdn_qn = nullptr, *b_gdn_kn = nullptr, *b_gdn_v = nullptr, *b_delta = nullptr;
    std::vector<float> cpu_task_out;
    std::vector<float> cpu_chunk_gate, cpu_chunk_up, cpu_chunk_h;
    std::vector<Q8KAct> cpu_chunk_hq;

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

    double g_prom_sync = 0, g_prom_copy = 0, g_prom_async = 0;
    void hot_promote_now(int l, int ex, uint32_t off, bool async) {
        QLayer& L = layers[l];
        uint8_t* dst = d_hot_cache + off;
        const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
        const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
        const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
        size_t total = 2 * L.gate_expert_bytes + L.down_expert_bytes;
        if (async) {
            int si = hot_stage_next; hot_stage_next = (hot_stage_next + 1) % hot_stage_n;
            auto hp0 = std::chrono::high_resolution_clock::now();
            CK(cudaEventSynchronize(hot_stage_ev[si]));
            auto hp1 = std::chrono::high_resolution_clock::now();
            uint8_t* st = hot_stage + (size_t)si * hot_slot_bytes;
            memcpy(st, g, L.gate_expert_bytes);
            memcpy(st + L.gate_expert_bytes, u, L.gate_expert_bytes);
            memcpy(st + 2 * L.gate_expert_bytes, d, L.down_expert_bytes);
            auto hp2 = std::chrono::high_resolution_clock::now();
            CK(cudaMemcpyAsync(dst, st, total, cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(hot_stage_ev[si], stream));
            auto hp3 = std::chrono::high_resolution_clock::now();
            if (cfg.profile) {
                g_prom_sync += std::chrono::duration<double>(hp1 - hp0).count();
                g_prom_copy += std::chrono::duration<double>(hp2 - hp1).count();
                g_prom_async += std::chrono::duration<double>(hp3 - hp2).count();
            }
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
        const size_t margin = 64ULL * 1024 * 1024;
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
            // after loading profile entries, also fill any remaining budget uniformly so free slots can be used by adaptation
            for (;;) {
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
            CK(cudaHostAlloc(&hot_stage, (size_t)hot_stage_n * hot_slot_bytes, cudaHostAllocWriteCombined));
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

    uint8_t* upload_q8i_any(const GgufTensor* t, size_t n_expected, uint8_t* dst = nullptr, size_t byte_off = 0) {
        if (t->n_elements != n_expected) { fprintf(stderr, "upload_q8i_any size mismatch %s n=%llu exp=%zu\n", t->name.c_str(), (unsigned long long)t->n_elements, n_expected); exit(1); }
        const size_t nblk = n_expected / 32;
        if (!dst) CK(cudaMalloc(&dst, nblk * 36));
        const uint8_t* src = P(t);
        const size_t chunk = 1u << 18;
        std::vector<float> fb;
        std::vector<uint8_t> qb;
        if (t->type != 8) fb.resize(chunk);
        qb.resize((chunk / 32) * 36);
        const int blk = ggml_blck_size(t->type), tsz = ggml_type_size(t->type);
        for (size_t off = 0; off < n_expected; off += chunk) {
            size_t cnt = std::min(chunk, n_expected - off);
            cnt = cnt / 32 * 32;
            size_t nb = cnt / 32;
            if (t->type == 8) {
                const uint8_t* sp = src + (off / 32) * 34;
                for (size_t i = 0; i < nb; ++i) {
                    const uint8_t* s = sp + i * 34; uint8_t* o = qb.data() + i * 36;
                    float dv = fp16_to_fp32(*(const uint16_t*)s); memcpy(o, &dv, 4); memcpy(o + 4, s + 2, 32);
                }
            } else {
                dequant_to_f32(t->type, src + (off / blk) * tsz, fb.data(), (int64_t)cnt);
                for (size_t b = 0; b < nb; ++b) {
                    const float* v = fb.data() + b * 32;
                    float amax = 0.f; for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
                    float d = amax / 127.f; float id = d > 0.f ? 1.f / d : 0.f;
                    uint8_t* o = qb.data() + b * 36; memcpy(o, &d, 4);
                    for (int i = 0; i < 32; ++i) { int q = (int)lrintf(v[i] * id); q = std::max(-127, std::min(127, q)); o[4 + i] = (uint8_t)(int8_t)q; }
                }
            }
            CK(cudaMemcpy(dst + byte_off + (off / 32) * 36, qb.data(), nb * 36, cudaMemcpyHostToDevice));
        }
        return dst;
    }

    void load_q35(const Config& c) {
        cfg = c; max_ctx = c.ctx; rng.seed(c.seed); is_q35 = true;
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string Q = "qwen35moe.";
        auto G = [&](const char* k, double dv) { return g1.get_f(Q + k, dv); };
        auto GI = [&](const char* k, long long dv) { return g1.get_i(Q + k, dv); };
        n_layer = (int)GI("block_count", 40);
        n_embd = (int)GI("embedding_length", 2048);
        n_head = (int)GI("attention.head_count", 16); n_head_kv = (int)GI("attention.head_count_kv", 2);
        head_dim = (int)GI("attention.key_length", 256); rope_dim = (int)GI("rope.dimension_count", 64);
        rope_theta = (float)G("rope.freq_base", 1e7);
        eps = (float)G("attention.layer_norm_rms_epsilon", 1e-6);
        n_expert = (int)GI("expert_count", 256); topk = (int)GI("expert_used_count", 8);
        n_ff = (int)GI("expert_feed_forward_length", 512); n_shexp = (int)GI("expert_shared_feed_forward_length", 512);
        ssm_conv_k = (int)GI("ssm.conv_kernel", 4); ssm_nk = (int)GI("ssm.group_count", 16);
        ssm_nv = (int)GI("ssm.time_step_rank", 32); ssm_hd = (int)GI("ssm.state_size", 128);
        hc = 1; hc_dim = n_embd; hc_lr = 0;
        expert_counts.assign((size_t)n_layer * 256, 0); run_counts.assign((size_t)n_layer * 256, 0); total_picks = 0;
        is_recur.assign(n_layer, 1);
        int fai = (int)GI("full_attention_interval", 4);
        for (int l = 0; l < n_layer; ++l) is_recur[l] = ((l + 1) % fai != 0) ? 1 : 0;
        CK(cudaStreamCreate(&stream));
        pool.start(c.workers, c.prio >= 2);
        layers.resize(n_layer);
        const GgufTensor* te = T("token_embd.weight");
        tok_embd = P(te); tok_embd_type = (int)te->type; vocab = (int)te->dims[1];
        tok_embd_row_bytes = n_embd / ggml_blck_size(te->type) * ggml_type_size(te->type);
        printf("[load] qwen35moe layers=%d embd=%d head=%d/%d hd=%d rope=%d theta=%.0f eps=%.1g experts=%d top%d ffn=%d shexp=%d vocab=%d\n",
               n_layer, n_embd, n_head, n_head_kv, head_dim, rope_dim, rope_theta, eps, n_expert, topk, n_ff, n_shexp, vocab);
        const size_t rowb = (size_t)(n_embd / 32) * 36;
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            auto nm = [&](const char* s) { char b[128]; snprintf(b, sizeof(b), "blk.%d.%s", l, s); return std::string(b); };
            L.is_linear = is_recur[l] != 0;
            L.attn_norm = upload_f32(T(nm("attn_norm.weight")), n_embd);
            L.post_attn_norm = upload_f32(T(nm("post_attention_norm.weight")), n_embd);
            L.gate_inp = upload_f32(T(nm("ffn_gate_inp.weight")), (size_t)n_expert * n_embd);
            { const GgufTensor* gs = T(nm("ffn_gate_inp_shexp.weight")); if (gs->n_elements != (uint64_t)n_embd) { fprintf(stderr, "bad shexp gate\n"); exit(1); } std::vector<float> tmp(n_embd); dequant_to_f32(gs->type, P(gs), tmp.data(), n_embd); CK(cudaMalloc(&L.gate_inp_shexp_dev, n_embd * 4)); CK(cudaMemcpy(L.gate_inp_shexp_dev, tmp.data(), n_embd * 4, cudaMemcpyHostToDevice)); }
            CK(cudaMalloc(&L.sh_gateup, (size_t)2 * n_shexp * n_embd / 32 * 36));
            upload_q8i_any(T(nm("ffn_gate_shexp.weight")), (size_t)n_shexp * n_embd, L.sh_gateup, 0);
            upload_q8i_any(T(nm("ffn_up_shexp.weight")), (size_t)n_shexp * n_embd, L.sh_gateup, (size_t)n_shexp * n_embd / 32 * 36);
            L.sh_down = upload_q8i_any(T(nm("ffn_down_shexp.weight")), (size_t)n_embd * n_shexp);
            const GgufTensor* tg = T(nm("ffn_gate_exps.weight"));
            const GgufTensor* tu = T(nm("ffn_up_exps.weight"));
            const GgufTensor* td = T(nm("ffn_down_exps.weight"));
            L.gate_exps = P(tg); L.up_exps = P(tu); L.down_exps = P(td);
            L.gate_type = (int)tg->type; L.down_type = (int)td->type;
            L.gate_expert_bytes = (size_t)n_ff * (n_embd / ggml_blck_size(tg->type)) * ggml_type_size(tg->type);
            L.down_expert_bytes = (size_t)n_embd * (n_ff / ggml_blck_size(td->type)) * ggml_type_size(td->type);
            if (tg->n_elements != (uint64_t)n_expert * n_ff * n_embd || td->n_elements != tg->n_elements) { fprintf(stderr, "bad expert sizes layer %d\n", l); exit(1); }
            if (L.is_linear) {
                CK(cudaMalloc(&L.wqkv_z, (size_t)12288 * rowb));
                upload_q8i_any(T(nm("attn_qkv.weight")), (size_t)8192 * n_embd, L.wqkv_z, 0);
                upload_q8i_any(T(nm("attn_gate.weight")), (size_t)4096 * n_embd, L.wqkv_z, (size_t)8192 * rowb);
                L.ssm_out = upload_q8i_any(T(nm("ssm_out.weight")), (size_t)n_embd * (ssm_nv * ssm_hd));
                CK(cudaMalloc(&L.ssm_beta_alpha, (size_t)2 * ssm_nv * rowb));
                upload_q8i_any(T(nm("ssm_beta.weight")), (size_t)ssm_nv * n_embd, L.ssm_beta_alpha, 0);
                upload_q8i_any(T(nm("ssm_alpha.weight")), (size_t)ssm_nv * n_embd, L.ssm_beta_alpha, (size_t)ssm_nv * rowb);
                L.ssm_conv_w = upload_f32(T(nm("ssm_conv1d.weight")), (size_t)ssm_conv_k * (2 * ssm_nk * ssm_hd + ssm_nv * ssm_hd));
                L.ssm_dt = upload_f32(T(nm("ssm_dt.bias")), ssm_nv);
                L.ssm_a = upload_f32(T(nm("ssm_a")), ssm_nv);
                L.ssm_norm = upload_f32(T(nm("ssm_norm.weight")), ssm_hd);
                CK(cudaMalloc(&L.ssm_state, (size_t)ssm_nv * ssm_hd * ssm_hd * 4)); CK(cudaMemset(L.ssm_state, 0, (size_t)ssm_nv * ssm_hd * ssm_hd * 4));
                CK(cudaMalloc(&L.ssm_conv_state, (size_t)3 * 8192 * 4)); CK(cudaMemset(L.ssm_conv_state, 0, (size_t)3 * 8192 * 4));
            } else {
                L.attn_q = upload_q8i_any(T(nm("attn_q.weight")), (size_t)n_head * head_dim * 2 * n_embd);
                L.attn_k = upload_q8i_any(T(nm("attn_k.weight")), (size_t)n_head_kv * head_dim * n_embd);
                L.attn_v = upload_q8i_any(T(nm("attn_v.weight")), (size_t)n_head_kv * head_dim * n_embd);
                L.attn_wo = upload_q8i_any(T(nm("attn_output.weight")), (size_t)n_embd * n_head * head_dim);
                L.attn_q_norm = upload_f32(T(nm("attn_q_norm.weight")), head_dim);
                L.attn_k_norm = upload_f32(T(nm("attn_k_norm.weight")), head_dim);
                size_t kv_bytes = (size_t)n_head_kv * max_ctx * head_dim * 2;
                CK(cudaHostAlloc(&L.kcache_h, kv_bytes, cudaHostAllocMapped));
                CK(cudaHostAlloc(&L.vcache_h, kv_bytes, cudaHostAllocMapped));
                void* dk = nullptr; void* dv = nullptr;
                CK(cudaHostGetDevicePointer(&dk, L.kcache_h, 0)); CK(cudaHostGetDevicePointer(&dv, L.vcache_h, 0));
                L.kcache = (uint16_t*)dk; L.vcache = (uint16_t*)dv; L.kv_host = true;
            }
            if ((l + 1) % 10 == 0) printf("[load] layer %d/%d done (%.1fs)\n", l + 1, n_layer, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count());
        }
        head_norm = upload_f32(T("output_norm.weight"), n_embd);
        wout = upload_q8i_any(T("output.weight"), (size_t)vocab * n_embd);
        {
            std::vector<float> hf(rope_dim / 2);
            for (int i = 0; i < rope_dim / 2; ++i) hf[i] = powf(rope_theta, -2.0f * i / (float)rope_dim);
            CK(cudaMalloc(&inv_freq, hf.size() * 4)); CK(cudaMemcpy(inv_freq, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        }
        // head scratch
        CK(cudaMalloc(&d_xn, n_embd * 4)); CK(cudaMalloc(&d_x8, (n_embd / 32) * 36 + 64));
        CK(cudaMalloc(&d_logits, (size_t)vocab * 4)); CK(cudaMalloc(&d_argmax_vals, 64 * 4)); CK(cudaMalloc(&d_argmax_idx, 64 * 4));
        CK(cudaMalloc(&d_argmax, 4)); CK(cudaHostAlloc(&h_argmax, 4, cudaHostAllocDefault));
        CK(cudaMallocHost(&h_logits, (size_t)vocab * 4));
        batch_max = cfg.prefill_batch <= 0 ? 0 : std::min(cfg.prefill_batch, Q4_BATCH_MAX);
        if (batch_max < 1) batch_max = 1;
        {
            size_t B = (size_t)batch_max;
            auto balloc = [&](float** p, size_t per) { CK(cudaMalloc(p, B * per * sizeof(float))); };
            balloc(&b_res, n_embd); balloc(&b_cur, n_embd);
            balloc(&b_qgate, n_head * head_dim * 2); balloc(&b_q_out, n_head * head_dim); balloc(&b_gate_out, n_head * head_dim);
            balloc(&b_kraw, n_head_kv * head_dim); balloc(&b_vraw, n_head_kv * head_dim);
            balloc(&b_qkvz, 2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd); balloc(&b_ba, 2 * ssm_nv);
            balloc(&b_gdn_qn, ssm_nk * ssm_hd); balloc(&b_gdn_kn, ssm_nk * ssm_hd);
            balloc(&b_gdn_v, ssm_nv * ssm_hd); balloc(&b_delta, ssm_nv * ssm_hd); balloc(&b_core, ssm_nv * ssm_hd);
            balloc(&b_attn_pre, n_head * head_dim); balloc(&b_attn_out, n_embd);
            balloc(&b_router, n_expert); balloc(&b_sh_gu, 2 * n_shexp); balloc(&b_sh_h, n_shexp); balloc(&b_sh_out, n_embd);
            balloc(&b_ffn, n_embd); balloc(&b_hot_moe, n_embd); balloc(&b_moe_cpu, n_embd); balloc(&b_sg, 1);
            CK(cudaMalloc(&b_hot_xq, B * 8 * 384)); CK(cudaMalloc(&b_hot_xq_h, B * 8 * 2 * 384));
            CK(cudaMalloc(&b_hot_gate, B * 8 * 512 * sizeof(uint16_t))); CK(cudaMalloc(&b_hot_up, B * 8 * 512 * sizeof(uint16_t)));
            CK(cudaMalloc(&d_b_pos, B * sizeof(int)));
            CK(cudaMallocHost(&h_res_batch, B * n_embd * sizeof(float)));
            CK(cudaMallocHost(&h_cur_batch, B * n_embd * sizeof(float)));
            CK(cudaMallocHost(&h_moe_cpu_batch, B * n_embd * sizeof(float)));
            CK(cudaMallocHost(&h_b_pos, B * sizeof(int)));
            CK(cudaMallocHost(&h_b_items, B * 8 * sizeof(Q4HotItem))); CK(cudaMalloc(&d_b_items, B * 8 * sizeof(Q4HotItem)));
            CK(cudaMallocHost(&h_b_gitems, B * 8 * sizeof(Q4HotGateItem))); CK(cudaMalloc(&d_b_gitems, B * 8 * sizeof(Q4HotGateItem)));
            CK(cudaMallocHost(&h_b_toff, (B + 1) * sizeof(int))); CK(cudaMalloc(&d_b_toff, (B + 1) * sizeof(int)));
            CK(cudaMallocHost(&h_b_sel_ids, B * 8 * sizeof(int))); CK(cudaMalloc(&d_b_sel_ids, B * 8 * sizeof(int)));
            CK(cudaMallocHost(&h_b_sel_wts, B * 8 * sizeof(float))); CK(cudaMalloc(&d_b_sel_wts, B * 8 * sizeof(float)));
            CK(cudaHostAlloc(&h_stream_stage, (size_t)stream_slots * hot_slot_bytes, cudaHostAllocWriteCombined));
            printf("[load] batched prefill buffers T<=%d allocated\n", batch_max);
        }
        size_t freeb = 0, tot = 0; CK(cudaMemGetInfo(&freeb, &tot));
        max_slots = 500;
        setup_hot_cache(c, freeb);
        printf("[load] done in %.2fs\n", std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count());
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
        if (arch == "qwen35moe") { load_q35(c); return; }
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
                    if (cfg.gpu_kv_prefix > 0) {
                        if (kv_gpu_cap == 0) kv_gpu_cap = std::min(max_ctx, cfg.gpu_kv_prefix);
                        size_t gbytes = (size_t)n_head_kv * kv_gpu_cap * head_dim;
                        size_t sbytes = (size_t)n_head_kv * kv_gpu_cap * 8 * sizeof(uint16_t);
                        CK(cudaMalloc(&L.kcache_gpu, gbytes)); CK(cudaMemset(L.kcache_gpu, 0, gbytes));
                        CK(cudaMalloc(&L.vcache_gpu, gbytes)); CK(cudaMemset(L.vcache_gpu, 0, gbytes));
                        CK(cudaMalloc(&L.kscale_gpu, sbytes)); CK(cudaMemset(L.kscale_gpu, 0, sbytes));
                        CK(cudaMalloc(&L.vscale_gpu, sbytes)); CK(cudaMemset(L.vscale_gpu, 0, sbytes));
                    }
                } else {
                    CK(cudaMalloc(&L.kcache, kv_bytes)); CK(cudaMemset(L.kcache, 0, kv_bytes));
                    CK(cudaMalloc(&L.vcache, kv_bytes)); CK(cudaMemset(L.vcache, 0, kv_bytes));
                }
                CK(cudaMalloc(&L.idx_raw, (size_t)4 * idx_hdim * 4)); CK(cudaMemset(L.idx_raw, 0, (size_t)4 * idx_hdim * 4));
                CK(cudaMalloc(&L.idx_pooled, (size_t)(max_ctx / idx_comp + 2) * idx_hdim)); CK(cudaMemset(L.idx_pooled, 0, (size_t)(max_ctx / idx_comp + 2) * idx_hdim)); CK(cudaMalloc(&L.idx_pool_scales, (size_t)(max_ctx / idx_comp + 2) * 4 * sizeof(uint16_t))); CK(cudaMemset(L.idx_pool_scales, 0, (size_t)(max_ctx / idx_comp + 2) * 4 * sizeof(uint16_t)));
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
        batch_max = cfg.prefill_batch <= 0 ? 0 : std::min(cfg.prefill_batch, Q4_BATCH_MAX);
        if (batch_max > 0) {
            size_t B = (size_t)batch_max;
            auto balloc = [&](float** p, size_t per) { CK(cudaMalloc(p, B * per * sizeof(float))); };
            balloc(&b_res, hc_dim); balloc(&b_xn, hc_dim); balloc(&b_gate_work, hc_dim); balloc(&b_cur, n_embd);
            balloc(&b_attn_out, n_embd); balloc(&b_attn_pre, n_head * head_dim);
            balloc(&b_kraw, n_head_kv * head_dim); balloc(&b_vraw, n_head_kv * head_dim);
            balloc(&b_iq_in, idx_nhead * idx_hdim); balloc(&b_ik_in, idx_hdim); balloc(&b_qkvz, 2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd);
            balloc(&b_ba, 2 * ssm_nv); balloc(&b_router, n_expert); balloc(&b_sh_gu, 2 * n_shexp); balloc(&b_sh_h, n_shexp);
            balloc(&b_ffn, n_embd); balloc(&b_ple_emb, ple_embd_dim);
            // Same-stride buffer aliasing (disjoint lifetimes inside each layer):
            // gate/qgate/ple_a (T*hc_dim); core/attn_pre/gdn_v (T*4096); ple_val/cur/hot_moe (T*n_embd);
            // sh_out/attn_out/gdn_qn (T*n_embd); ffn/gdn_kn (T*n_embd).
            b_gate = b_gate_work; b_qgate = b_gate_work; b_ple_a = b_gate_work;
            b_core = b_attn_pre; b_gdn_v = b_attn_pre; b_delta = b_attn_pre;
            b_moe_cpu = b_attn_pre;
            b_ple_val = b_cur; b_hot_moe = b_cur;
            b_sh_out = b_attn_out; b_gdn_qn = b_attn_out;
            b_gdn_kn = b_ffn;
            balloc(&b_sg, 1); balloc(&b_inj_w, hc); balloc(&b_inj_w2, hc); balloc(&b_q_out, n_head * head_dim);
            balloc(&b_idx_iq, idx_nhead * idx_hdim); balloc(&b_idx_raw, idx_hdim);
            CK(cudaMalloc(&b_sel, B * 2064 * sizeof(int))); CK(cudaMalloc(&b_nsel, B * sizeof(int)));
            CK(cudaMalloc(&b_x8, B * ((hc_dim / 32) * 36)));
            CK(cudaMalloc(&d_b_pos, B * sizeof(int)));
            CK(cudaMallocHost(&h_res_batch, B * hc_dim * sizeof(float)));
            CK(cudaMallocHost(&h_cur_batch, B * n_embd * sizeof(float)));
            CK(cudaMallocHost(&h_router_batch, B * n_expert * sizeof(float)));
            CK(cudaMallocHost(&h_moe_cpu_batch, B * n_embd * sizeof(float)));
            CK(cudaMallocHost(&h_ple_batch, B * ple_embd_dim * sizeof(float)));
            CK(cudaMallocHost(&h_b_pos, B * sizeof(int)));
            CK(cudaMallocHost(&h_batch_plans, B * sizeof(HotPlanQ)));
            CK(cudaMalloc(&d_batch_plans, B * sizeof(HotPlanQ)));
            CK(cudaMallocHost(&h_b_items, B * 8 * sizeof(Q4HotItem)));
            CK(cudaMalloc(&d_b_items, B * 8 * sizeof(Q4HotItem)));
    CK(cudaMallocHost(&h_b_gitems, B * 8 * sizeof(Q4HotGateItem)));
    CK(cudaMalloc(&d_b_gitems, B * 8 * sizeof(Q4HotGateItem)));
            CK(cudaMallocHost(&h_b_toff, (B + 1) * sizeof(int)));
            CK(cudaMalloc(&d_b_toff, (B + 1) * sizeof(int)));
            CK(cudaMallocHost(&h_b_sel_ids, B * 8 * sizeof(int)));
            CK(cudaMalloc(&d_b_sel_ids, B * 8 * sizeof(int)));
            CK(cudaMallocHost(&h_b_sel_wts, B * 8 * sizeof(float)));
            CK(cudaMalloc(&d_b_sel_wts, B * 8 * sizeof(float)));
            CK(cudaMalloc(&b_hot_xq, B * 8 * 384));
            CK(cudaMalloc(&b_hot_xq_h, B * 8 * 2 * 384));
            CK(cudaMalloc(&b_hot_gate, B * 8 * 512 * sizeof(uint16_t)));
            CK(cudaMalloc(&b_hot_up, B * 8 * 512 * sizeof(uint16_t)));
            balloc(&b_lo_inj, hc_lr + hc); balloc(&b_lo, hc_lr);
            cpu_task_out.resize(B * 8 * (size_t)n_embd);
            printf("[load] batched prefill buffers T<=%d allocated\n", batch_max);
        }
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
        {
            const char* sv = getenv("MOE_STREAM_SLOTS");
            int want = sv ? atoi(sv) : 20;
            if (want < 0) want = 0;
            if (want > 20) want = 20;
            stream_slots = want;
            if (stream_slots > 0) {
                size_t need = (size_t)stream_slots * hot_slot_bytes;
                CK(cudaHostAlloc(&h_stream_stage, need, cudaHostAllocWriteCombined));
                printf("[stream] CPU-expert GPU offload slots=%d (%.1f MiB) using g_wh staging\n", stream_slots, need / 1048576.0);
            }
        }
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
    void enqueue_attention(QLayer& L, bool gpu_kv_path = false) {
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
            if (L.kv_host && kv_gpu_cap > 0)
                q4_b_attn_prep_hybrid(d_qgate, d_kraw, d_vraw, L.attn_q_norm, L.attn_k_norm, inv_freq, d_pos,
                                      L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, L.kcache, L.vcache, max_ctx, d_q_out, eps, st);
            else
                q4_attn_prep(d_qgate, d_kraw, d_vraw, L.attn_q_norm, L.attn_k_norm, inv_freq, d_pos, L.kcache, L.vcache, d_q_out, max_ctx, eps, st);
            q4_idx_prep(d_iq_in, d_ik_in, L.idx_q_norm, inv_freq, d_pos, L.idx_raw, d_iq_out, max_ctx, eps, st);
            q4_idx_pool_half(L.idx_raw, L.idx_k_norm, inv_freq, L.idx_pooled, L.idx_pool_scales, eps, d_pos, st);
            if (L.kv_host && kv_gpu_cap > 0 && gpu_kv_path)
                q4_b_idx_select_small(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, d_sel, d_nsel, d_pos, (kv_gpu_cap + 3) / 4 + 1, st);
            else
                q4_idx_select_half(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, d_sel, d_nsel, d_pos, max_ctx / 4 + 4, st);
            if (L.kv_host && kv_gpu_cap > 0) {
                if (gpu_kv_path) q4_b_attn_qsa_batched(d_q_out, d_qgate, d_sel, d_nsel, L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, 1, d_attn_pre, st);
                else q4_b_attn_qsa_host_hybrid(d_q_out, d_qgate, d_sel, d_nsel, L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap,
                                               L.kcache, L.vcache, max_ctx, d_qsa_k, d_qsa_v, d_qsa_scores, d_attn_pre, st);
            } else if (L.kv_host) q4_attn_qsa_host(d_q_out, d_qgate, d_sel, d_nsel, L.kcache, L.vcache, max_ctx, d_qsa_k, d_qsa_v, d_qsa_scores, d_attn_pre, st);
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
        int last_argmax = 0;
        std::vector<float> last_logits;
        std::vector<std::vector<uint8_t>> ssm, ssmconv, pleconv, kvk, kvv, idxpool, idxraw;
        int kv_ver = 6;
    };
    std::unordered_map<std::string, std::unique_ptr<PrefixSnapshot>> psnaps;

    static size_t snapshot_est_bytes(int pos) {
        return (size_t)70000000u + (size_t)pos * 22000u;
    }

    static std::string snapshot_safe_key(const std::string& key) {
        std::string out;
        for (unsigned char ch : key) out.push_back((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' ? (char)ch : '_');
        return out;
    }
    std::string snapshot_disk_path(const std::string& key) const {
        return cfg.snapshot_dir + "/" + snapshot_safe_key(key) + ".bin";
    }
    static bool snapshot_window(FILE* f, const void* p, size_t n) { return n == 0 || fwrite(p, 1, n, f) == n; }
    static bool snapshot_read(FILE* f, void* p, size_t n) { return n == 0 || fread(p, 1, n, f) == n; }
    bool save_snapshot_disk(const PrefixSnapshot& s) {
        if (!cfg.snapshot_disk) return false;
        CreateDirectoryA(cfg.snapshot_dir.c_str(), nullptr);
        std::string path = snapshot_disk_path(s.key);
        std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint32_t hdr[8];
        hdr[0] = 0x51534E42u; hdr[1] = (uint32_t)s.kv_ver; hdr[2] = (uint32_t)s.pos; hdr[3] = (uint32_t)0;
        hdr[4] = (uint32_t)s.tok_hist.size(); hdr[5] = (uint32_t)s.last_argmax; hdr[6] = (uint32_t)s.last_logits.size(); hdr[7] = 0;
        bool ok = snapshot_window(f, hdr, sizeof(hdr));
        if (ok && !s.tok_hist.empty()) ok = snapshot_window(f, s.tok_hist.data(), s.tok_hist.size() * sizeof(int));
        if (ok && !s.last_logits.empty()) ok = snapshot_window(f, s.last_logits.data(), s.last_logits.size() * sizeof(float));
        const std::vector<std::vector<uint8_t>>* arrs[7] = {&s.ssm, &s.ssmconv, &s.pleconv, &s.kvk, &s.kvv, &s.idxpool, &s.idxraw};
        for (int a = 0; a < 7 && ok; ++a) for (int l = 0; l < (int)arrs[a]->size() && ok; ++l) {
            uint64_t len = (uint64_t)(*arrs[a])[l].size();
            ok = snapshot_window(f, &len, sizeof(len));
            if (ok && len) ok = snapshot_window(f, (*arrs[a])[l].data(), (size_t)len);
        }
        if (fclose(f) != 0) ok = false;
        if (!ok) { remove(tmp.c_str()); return false; }
        remove(path.c_str());
        if (rename(tmp.c_str(), path.c_str()) != 0) { remove(tmp.c_str()); return false; }
        if (cfg.serve) printf("PROGRESS [snap] saved %s (pos=%d, ~%.0f MiB)\n", path.c_str(), s.pos, snapshot_est_bytes(s.pos) / 1048576.0);
        else printf("[snap] saved %s (pos=%d, ~%.0f MiB)\n", path.c_str(), s.pos, snapshot_est_bytes(s.pos) / 1048576.0);
        fflush(stdout);
        return true;
    }
    bool load_snapshot_disk(const std::string& key, std::unique_ptr<PrefixSnapshot>& out) {
        if (!cfg.snapshot_disk) return false;
        FILE* f = fopen(snapshot_disk_path(key).c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[8] = {};
        bool ok = snapshot_read(f, hdr, sizeof(hdr)) && hdr[0] == 0x51534E42u && (hdr[1] == 2u || hdr[1] == 3u || hdr[1] == 4u || hdr[1] == 5u || hdr[1] == 6u);
        int pos = (int)hdr[2]; size_t nth = hdr[4]; int larg = (int)hdr[5]; size_t nlg = hdr[6];
        if (!ok || pos < 0 || pos >= max_ctx || nth > (size_t)max_ctx + 8 || nlg != (size_t)vocab) { fclose(f); return false; }
        auto snap = std::make_unique<PrefixSnapshot>();
        snap->kv_ver = (int)hdr[1];
        snap->key = key; snap->pos = pos; snap->tok_hist.resize(nth);
        snap->last_argmax = larg; snap->last_logits.resize(nlg);
        if (ok && nth) ok = snapshot_read(f, snap->tok_hist.data(), nth * sizeof(int));
        if (ok && nlg) ok = snapshot_read(f, snap->last_logits.data(), nlg * sizeof(float));
        snap->ssm.resize(n_layer); snap->ssmconv.resize(n_layer); snap->pleconv.resize(n_layer);
        snap->kvk.resize(n_layer); snap->kvv.resize(n_layer); snap->idxpool.resize(n_layer); snap->idxraw.resize(n_layer);
        std::vector<std::vector<uint8_t>>* arrs[7] = {&snap->ssm, &snap->ssmconv, &snap->pleconv, &snap->kvk, &snap->kvv, &snap->idxpool, &snap->idxraw};
        for (int a = 0; a < 7 && ok; ++a) for (int l = 0; l < n_layer && ok; ++l) {
            uint64_t len = 0;
            ok = snapshot_read(f, &len, sizeof(len));
            if (!ok || len > (uint64_t)1024 * 1024 * 1024 * 2ULL) { ok = false; break; }
            (*arrs[a])[l].resize((size_t)len);
            if (len) ok = snapshot_read(f, (*arrs[a])[l].data(), (size_t)len);
        }
        fclose(f);
        if (!ok) return false;
        out = std::move(snap);
        if (cfg.serve) printf("PROGRESS [snap] loaded %s (pos=%d) from disk\n", key.c_str(), pos);
        else printf("[snap] loaded %s (pos=%d) from disk\n", key.c_str(), pos);
        fflush(stdout);
        return true;
    }

    bool save_prefix_snapshot(const std::string& key, int pos) {
        if (is_q35) return false;
        size_t est = snapshot_est_bytes(pos);
        if (est > (size_t)1200u * 1024 * 1024) return false;
        bool is_sys = key.rfind("sys:", 0) == 0;
        // Drop superseded snapshots *before* building the new one so peak memory is only one copy.
        for (auto it = psnaps.begin(); it != psnaps.end();) {
            bool cur_sys = it->first.rfind("sys:", 0) == 0;
            if ((!is_sys && !cur_sys) || (is_sys && cur_sys && it->first != key) || it->first == key) it = psnaps.erase(it);
            else ++it;
        }
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms); GlobalMemoryStatusEx(&ms);
        if (ms.ullAvailPhys < est + (size_t)64u * 1024 * 1024) {
            // Mapped GGUF pages are pageable; trim the process working set so the snapshot allocation succeeds
            // instead of rejecting the cache save (which would force a multi-minute full re-prefill next turn).
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        }
        launch_helper.wait_launch();
        CK(cudaStreamSynchronize(stream));
        try {
        auto snap = std::make_unique<PrefixSnapshot>();
        snap->key = key; snap->pos = pos; snap->tok_hist = tok_hist;
        snap->last_argmax = *h_argmax;
        snap->last_logits.resize(vocab);
        CK(cudaMemcpy(snap->last_logits.data(), d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost));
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
                int pgpu = (kv_gpu_cap > 0) ? std::min(pos, kv_gpu_cap) : 0;
                int phost = pos - pgpu;
                size_t kvng = (size_t)pgpu * 256;
                size_t kvns = (size_t)pgpu * 8;
                size_t dataBytes = (size_t)n_head_kv * kvng;
                size_t scaleBytes = (size_t)n_head_kv * kvns * sizeof(uint16_t);
                size_t hostBytes = (size_t)n_head_kv * phost * rowb;
                snap->kvk[l].resize(dataBytes + scaleBytes + hostBytes);
                snap->kvv[l].resize(dataBytes + scaleBytes + hostBytes);
                uint8_t* bk = snap->kvk[l].data();
                uint8_t* bv = snap->kvv[l].data();
                for (int h = 0; h < n_head_kv; ++h) {
                    if (pgpu > 0) {
                        CK(cudaMemcpy(bk + (size_t)h * kvng, L.kcache_gpu + (size_t)h * kv_gpu_cap * 256, kvng, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(bv + (size_t)h * kvng, L.vcache_gpu + (size_t)h * kv_gpu_cap * 256, kvng, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(bk + dataBytes + (size_t)h * kvns * 2, L.kscale_gpu + (size_t)h * kv_gpu_cap * 8, kvns * 2, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(bv + dataBytes + (size_t)h * kvns * 2, L.vscale_gpu + (size_t)h * kv_gpu_cap * 8, kvns * 2, cudaMemcpyDeviceToHost));
                    }
                    if (phost > 0) {
                        size_t hseg = (size_t)phost * rowb;
                        const uint8_t* sk = (const uint8_t*)L.kcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                        const uint8_t* sv = (const uint8_t*)L.vcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                        memcpy(bk + dataBytes + scaleBytes + (size_t)h * hseg, sk, hseg);
                        memcpy(bv + dataBytes + scaleBytes + (size_t)h * hseg, sv, hseg);
                    }
                }
                size_t ng = (size_t)groups * idx_hdim;
                size_t db = ng;
                size_t sb = (size_t)groups * 4 * sizeof(uint16_t);
                snap->idxpool[l].resize(db + sb);
                if (db) {
                    CK(cudaMemcpy(snap->idxpool[l].data(), L.idx_pooled, db, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(snap->idxpool[l].data() + db, L.idx_pool_scales, sb, cudaMemcpyDeviceToHost));
                }
                size_t rb = (size_t)4 * idx_hdim * 4;
                snap->idxraw[l].resize(rb);
                CK(cudaMemcpy(snap->idxraw[l].data(), L.idx_raw, rb, cudaMemcpyDeviceToHost));
            }
        }
        psnaps[key] = std::move(snap);
        if (is_sys) save_snapshot_disk(*psnaps[key]);
        return true;
        } catch (const std::bad_alloc&) {
            if (cfg.serve) { printf("PROGRESS [snap] out of memory while saving snapshot pos=%d\n", pos); fflush(stdout); }
            else fprintf(stderr, "[snap] out of memory while saving snapshot pos=%d\n", pos);
            return false;
        }
    }

    int load_prefix_snapshot(const std::string& key) {
        if (is_q35) return -1;
        auto it = psnaps.find(key);
        if (it == psnaps.end()) {
            std::unique_ptr<PrefixSnapshot> disk;
            if (!load_snapshot_disk(key, disk)) return -1;
            bool is_sys = key.rfind("sys:", 0) == 0;
            for (auto jt = psnaps.begin(); jt != psnaps.end();) {
                bool cur_sys = jt->first.rfind("sys:", 0) == 0;
                if ((is_sys && cur_sys && jt->first != key) || jt->first == key) jt = psnaps.erase(jt);
                else ++jt;
            }
            psnaps[key] = std::move(disk);
            it = psnaps.find(key);
        }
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
                int pgpu = (kv_gpu_cap > 0) ? std::min(pos, kv_gpu_cap) : 0;
                int phost = pos - pgpu;
                size_t kvng = (size_t)pgpu * 256;
                size_t kvns = (size_t)pgpu * 8;
                size_t dataBytes = (size_t)n_head_kv * kvng;
                size_t kvScaleElem = (psnap->kv_ver >= 5) ? sizeof(uint16_t) : sizeof(float);
                size_t scaleBytes = (size_t)n_head_kv * kvns * kvScaleElem;
                const uint8_t* bk = psnap->kvk[l].data();
                const uint8_t* bv = psnap->kvv[l].data();
                if (psnap->kv_ver >= 3) {
                    for (int h = 0; h < n_head_kv; ++h) {
                        if (pgpu > 0) {
                            CK(cudaMemcpy(L.kcache_gpu + (size_t)h * kv_gpu_cap * 256, bk + (size_t)h * kvng, kvng, cudaMemcpyHostToDevice));
                            CK(cudaMemcpy(L.vcache_gpu + (size_t)h * kv_gpu_cap * 256, bv + (size_t)h * kvng, kvng, cudaMemcpyHostToDevice));
                            if (psnap->kv_ver >= 5) {
                                CK(cudaMemcpy(L.kscale_gpu + (size_t)h * kv_gpu_cap * 8, bk + dataBytes + (size_t)h * kvns * 2, kvns * 2, cudaMemcpyHostToDevice));
                                CK(cudaMemcpy(L.vscale_gpu + (size_t)h * kv_gpu_cap * 8, bv + dataBytes + (size_t)h * kvns * 2, kvns * 2, cudaMemcpyHostToDevice));
                            } else {
                                const float* sfk = reinterpret_cast<const float*>(bk + dataBytes + (size_t)h * kvns * 4);
                                const float* sfv = reinterpret_cast<const float*>(bv + dataBytes + (size_t)h * kvns * 4);
                                std::vector<uint16_t> hfk(kvns), hfv(kvns);
                                for (size_t si = 0; si < kvns; ++si) { hfk[si] = fp32_to_fp16(sfk[si]); hfv[si] = fp32_to_fp16(sfv[si]); }
                                CK(cudaMemcpy(L.kscale_gpu + (size_t)h * kv_gpu_cap * 8, hfk.data(), kvns * 2, cudaMemcpyHostToDevice));
                                CK(cudaMemcpy(L.vscale_gpu + (size_t)h * kv_gpu_cap * 8, hfv.data(), kvns * 2, cudaMemcpyHostToDevice));
                            }
                        }
                        if (phost > 0) {
                            size_t hseg = (size_t)phost * rowb;
                            uint8_t* dk = (uint8_t*)L.kcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                            uint8_t* dv = (uint8_t*)L.vcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                            memcpy(dk, bk + dataBytes + scaleBytes + (size_t)h * hseg, hseg);
                            memcpy(dv, bv + dataBytes + scaleBytes + (size_t)h * hseg, hseg);
                        }
                    }
                } else {
                    // Legacy v2 snapshot: KV stored as FP16. Quantize GPU-prefix part to int8+per-32 scales on load.
                    size_t seg = (size_t)pos * rowb;
                    for (int h = 0; h < n_head_kv; ++h) {
                        const uint8_t* sk = bk + (size_t)h * seg;
                        const uint8_t* sv = bv + (size_t)h * seg;
                        if (pgpu > 0) {
                            std::vector<uint8_t> qk(kvng), qv(kvng);
                            std::vector<float> fk(kvns), fv(kvns);
                            const uint16_t* hk = reinterpret_cast<const uint16_t*>(sk);
                            const uint16_t* hv = reinterpret_cast<const uint16_t*>(sv);
                            for (int i = 0; i < pgpu; ++i) {
                                for (int g = 0; g < 8; ++g) {
                                    float amk = 0.f, amv = 0.f;
                                    for (int d = 0; d < 32; ++d) {
                                        size_t idx = (size_t)i * 256 + g * 32 + d;
                                        amk = fmaxf(amk, fabsf(fp16_to_fp32(hk[idx])));
                                        amv = fmaxf(amv, fabsf(fp16_to_fp32(hv[idx])));
                                    }
                                    float sck = amk / 127.0f, scv = amv / 127.0f;
                                    float ik = sck > 0.f ? 1.f / sck : 0.f, iv = scv > 0.f ? 1.f / scv : 0.f;
                                    fk[(size_t)i * 8 + g] = sck; fv[(size_t)i * 8 + g] = scv;
                                    for (int d = 0; d < 32; ++d) {
                                        size_t idx = (size_t)i * 256 + g * 32 + d;
                                        int q1 = (int)nearbyintf(fp16_to_fp32(hk[idx]) * ik); q1 = std::max(-127, std::min(127, q1));
                                        int q2 = (int)nearbyintf(fp16_to_fp32(hv[idx]) * iv); q2 = std::max(-127, std::min(127, q2));
                                        qk[idx] = (uint8_t)(int8_t)q1; qv[idx] = (uint8_t)(int8_t)q2;
                                    }
                                }
                            }
                            CK(cudaMemcpy(L.kcache_gpu + (size_t)h * kv_gpu_cap * 256, qk.data(), kvng, cudaMemcpyHostToDevice));
                            CK(cudaMemcpy(L.vcache_gpu + (size_t)h * kv_gpu_cap * 256, qv.data(), kvng, cudaMemcpyHostToDevice));
                            std::vector<uint16_t> hfk(kvns), hfv(kvns);
                            for (size_t si = 0; si < kvns; ++si) { hfk[si] = fp32_to_fp16(fk[si]); hfv[si] = fp32_to_fp16(fv[si]); }
                            CK(cudaMemcpy(L.kscale_gpu + (size_t)h * kv_gpu_cap * 8, hfk.data(), kvns * 2, cudaMemcpyHostToDevice));
                            CK(cudaMemcpy(L.vscale_gpu + (size_t)h * kv_gpu_cap * 8, hfv.data(), kvns * 2, cudaMemcpyHostToDevice));
                        }
                        if (phost > 0) {
                            uint8_t* dk = (uint8_t*)L.kcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                            uint8_t* dv = (uint8_t*)L.vcache_h + ((size_t)h * max_ctx + pgpu) * rowb;
                            memcpy(dk, sk + (size_t)pgpu * rowb, (size_t)phost * rowb);
                            memcpy(dv, sv + (size_t)pgpu * rowb, (size_t)phost * rowb);
                        }
                    }
                }
                size_t ng = (size_t)groups * idx_hdim;
                if (psnap->kv_ver >= 4) {
                    size_t db = ng;
                    CK(cudaMemcpy(L.idx_pooled, psnap->idxpool[l].data(), db, cudaMemcpyHostToDevice));
                    if (psnap->kv_ver >= 6) {
                        size_t sb = (size_t)groups * 4 * sizeof(uint16_t);
                        if (sb) CK(cudaMemcpy(L.idx_pool_scales, psnap->idxpool[l].data() + db, sb, cudaMemcpyHostToDevice));
                    } else {
                        size_t fb = (size_t)groups * 4 * sizeof(float);
                        if (fb) {
                            const float* sf = reinterpret_cast<const float*>(psnap->idxpool[l].data() + db);
                            size_t nsc = (size_t)groups * 4;
                            std::vector<uint16_t> hs(nsc);
                            for (size_t si = 0; si < nsc; ++si) hs[si] = fp32_to_fp16(sf[si]);
                            CK(cudaMemcpy(L.idx_pool_scales, hs.data(), nsc * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        }
                    }
                } else if (ng) {
                    // Legacy v2/v3 snapshot: pooled is FP32; quantize to int8 + per-32 scales on load.
                    const float* src = reinterpret_cast<const float*>(psnap->idxpool[l].data());
                    std::vector<int8_t> qi(ng);
                    std::vector<uint16_t> qs((size_t)groups * 4);
                    for (size_t gi = 0; gi < (size_t)groups; ++gi) {
                        for (int k = 0; k < 4; ++k) {
                            const float* p32 = src + gi * 128 + k * 32;
                            float amax = 0.f;
                            for (int d = 0; d < 32; ++d) amax = fmaxf(amax, fabsf(p32[d]));
                            float sc = amax / 127.0f;
                            float inv = sc > 0.f ? 1.f / sc : 0.f;
                            qs[gi * 4 + k] = fp32_to_fp16(sc);
                            for (int d = 0; d < 32; ++d) {
                                int q = (int)nearbyintf(p32[d] * inv);
                                q = std::max(-127, std::min(127, q));
                                qi[gi * 128 + k * 32 + d] = (int8_t)q;
                            }
                        }
                    }
                    CK(cudaMemcpy(L.idx_pooled, qi.data(), ng, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(L.idx_pool_scales, qs.data(), qs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                }
                CK(cudaMemcpy(L.idx_raw, psnap->idxraw[l].data(), psnap->idxraw[l].size(), cudaMemcpyHostToDevice));
            }
        }
        tok_hist = psnap->tok_hist;
        *h_argmax = psnap->last_argmax;
        if ((int)psnap->last_logits.size() == vocab) memcpy(h_logits, psnap->last_logits.data(), (size_t)vocab * 4);
        *h_flag = 0; *h_wait_target = 0; *h_cpu_ready = 0; seq_expected = 0; wait_seq = 0;
        CK(cudaStreamSynchronize(stream));
        return pos;
    }

    // Reset conversational/KV state between API requests without reallocating model/weights.
    // Host KV and pooled indexer entries are write-before-read for positions 0..pos, so no large memsets needed.
    void reset_context() {
        if (is_q35) {
            CK(cudaStreamSynchronize(stream));
            for (int l = 0; l < n_layer; ++l) {
                QLayer& L = layers[l];
                if (L.ssm_state) CK(cudaMemset(L.ssm_state, 0, (size_t)ssm_nv * ssm_hd * ssm_hd * 4));
                if (L.ssm_conv_state) CK(cudaMemset(L.ssm_conv_state, 0, (size_t)3 * 8192 * 4));
            }
            for (int i = 0; i < 4; ++i) { int z = 0; CK(cudaMemcpy(d_b_pos, &z, 4, cudaMemcpyHostToDevice)); }
            tok_hist.clear();
            CK(cudaStreamSynchronize(stream));
            return;
        }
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

    void host_ple_emb_host(const std::vector<int>& hist, int pos, int token, float* dst) {
        int ctx[3]; ctx[0] = token;
        int p1 = pos >= 1 ? hist[pos - 1] : -1;
        int p2 = pos >= 2 ? hist[pos - 2] : -1;
        bool cut = false; int t1 = cut ? -1 : p1; cut = cut || t1 < 0 || t1 == ple_eos; ctx[1] = cut ? ple_eos : t1;
        int t2 = cut ? -1 : p2; cut = cut || t2 < 0 || t2 == ple_eos; ctx[2] = cut ? ple_eos : t2;
        uint64_t mixed2 = (uint64_t)ctx[0] * ple_mult[0] ^ (uint64_t)ctx[1] * ple_mult[1];
        uint64_t mixed3 = mixed2 ^ (uint64_t)ctx[2] * ple_mult[2];
        for (int n = 2; n <= ple_ngram; ++n) {
            uint64_t mixed = (n == 2) ? mixed2 : mixed3;
            int base = (n - 2) * ple_hpr;
            for (int g = 0; g < ple_hpr; ++g) {
                int hi = base + g;
                uint64_t row = mixed % ple_vsz[hi] + ple_off[hi];
                const uint8_t* raw = ple_table + (size_t)row * (ple_row_dim / 32) * 18;
                dequant_iq4_nl(raw, dst + (size_t)hi * ple_row_dim, ple_row_dim);
            }
        }
    }

    // Runtime hot-cache adaptation for batched prefill: replace cold/static profile entries with the
    // experts that are actually hot in the current prompt (LFU with hysteresis, spread over chunks).
    struct PendingPromo { int ex; uint32_t off; int si; uint8_t* st; const uint8_t* g; const uint8_t* u; const uint8_t* d; size_t gb, db, total; };
    PendingPromo pending_promos[128]; int npending_promos = 0;
    void exec_pending_promos_pool() {
        if (npending_promos <= 0) return;
        struct CopyTask { uint8_t* dst; const uint8_t* src; size_t n; };
        CopyTask tasks[384]; int ntask = 0;
        auto tp0 = std::chrono::high_resolution_clock::now();
        for (int pi = 0; pi < npending_promos; ++pi) {
            const PendingPromo& pp = pending_promos[pi];
            CK(cudaEventSynchronize(hot_stage_ev[pp.si]));
            tasks[ntask++] = CopyTask{pp.st, pp.g, pp.gb};
            tasks[ntask++] = CopyTask{pp.st + pp.gb, pp.u, pp.gb};
            tasks[ntask++] = CopyTask{pp.st + 2 * pp.gb, pp.d, pp.db};
        }
        auto tp1 = std::chrono::high_resolution_clock::now();
        std::atomic<int> pcopy{0};
        pool.start_job([&](int id) {
            (void)id;
            for (;;) {
                int ti = pcopy.fetch_add(1, std::memory_order_relaxed);
                if (ti >= ntask) break;
                memcpy(tasks[ti].dst, tasks[ti].src, tasks[ti].n);
            }
        });
        pool.wait_job();
        auto tp2 = std::chrono::high_resolution_clock::now();
        for (int pi = 0; pi < npending_promos; ++pi) {
            const PendingPromo& pp = pending_promos[pi];
            CK(cudaMemcpyAsync(d_hot_cache + pp.off, pp.st, pp.total, cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(hot_stage_ev[pp.si], stream));
        }
        auto tp3 = std::chrono::high_resolution_clock::now();
        if (cfg.profile) {
            g_prom_sync += std::chrono::duration<double>(tp1 - tp0).count();
            g_prom_copy += std::chrono::duration<double>(tp2 - tp1).count();
            g_prom_async += std::chrono::duration<double>(tp3 - tp2).count();
        }
    }
    void exec_pending_promos_single() {
        if (npending_promos <= 0) return;
        for (int pi = 0; pi < npending_promos; ++pi) {
            const PendingPromo& pp = pending_promos[pi];
            CK(cudaEventSynchronize(hot_stage_ev[pp.si]));
            memcpy(pp.st, pp.g, pp.gb);
            memcpy(pp.st + pp.gb, pp.u, pp.gb);
            memcpy(pp.st + 2 * pp.gb, pp.d, pp.db);
            CK(cudaMemcpyAsync(d_hot_cache + pp.off, pp.st, pp.total, cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(hot_stage_ev[pp.si], stream));
        }
    }
    int adapt_hot_chunk(int l, const int* chunk_cnt, int& budget_left) {
        npending_promos = 0;
        if (n_slots <= 0 || budget_left <= 0) return 0;
        int cid = layer_class[l];
        auto& hc = hot_classes[cid];
        if (hc.cap <= 0) return 0;
        struct Cand { int ex; int cnt; };
        Cand cands[256]; int ncand = 0;
        for (int ex = 0; ex < 256; ++ex) {
            if (chunk_cnt[ex] <= 0) continue;
            int idx = l * 256 + ex;
            if (hot_off_of[idx] != 0xFFFFFFFFu) continue;
            int rc = run_counts[idx];
            static const int promo_min = []() { const char* v = getenv("MOE_PROMO_MIN"); int m = v ? atoi(v) : 8; if (m < 1) m = 1; return m; }();
            if (rc >= promo_min) cands[ncand++] = Cand{ex, rc};
        }
        if (ncand == 0) return 0;
        std::sort(cands, cands + ncand, [](const Cand& a, const Cand& b) { return a.cnt > b.cnt || (a.cnt == b.cnt && a.ex < b.ex); });
        QLayer& L = layers[l];
        for (int ci = 0; ci < ncand && budget_left > 0 && npending_promos < 128; ++ci) {
            int ex = cands[ci].ex; int idx = l * 256 + ex;
            if (hot_off_of[idx] != 0xFFFFFFFFu) continue;
            uint32_t offv;
            if (!hc.free_off.empty()) {
                offv = hc.free_off.back(); hc.free_off.pop_back();
                hot_off_of[idx] = offv;
                hot_ecnt[idx] = run_counts[idx];
            } else {
                int vk = -1, vcnt = 0x7fffffff;
                for (int k = 0; k < n_layer * 256; ++k) {
                    if (layer_class[k >> 8] != cid) continue;
                    if (hot_off_of[k] == 0xFFFFFFFFu) continue;
                    int rc = run_counts[k];
                    if (rc < vcnt || (rc == vcnt && k > vk)) { vcnt = rc; vk = k; }
                }
                if (vk < 0) break;
                int need = vcnt * 2 + 8;
                if (run_counts[idx] < need) break;
                offv = hot_off_of[vk];
                hot_off_of[vk] = 0xFFFFFFFFu;
                hot_off_of[idx] = offv;
                hot_ecnt[vk] = run_counts[vk];
                hot_ecnt[idx] = run_counts[idx];
            }
            hot_promotions++;
            budget_left--;
            int si = hot_stage_next; hot_stage_next = (hot_stage_next + 1) % hot_stage_n;
            uint8_t* st = hot_stage + (size_t)si * hot_slot_bytes;
            const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
            const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
            const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
            pending_promos[npending_promos++] = PendingPromo{ex, offv, si, st, g, u, d,
                L.gate_expert_bytes, L.down_expert_bytes, 2 * L.gate_expert_bytes + L.down_expert_bytes};
        }
        if (npending_promos > 0) exec_pending_promos_pool();
        return npending_promos;
    }

    void run_cpu_batch(QLayer& L, int T, int cpu_ids[Q4_BATCH_MAX][8], float cpu_wts[Q4_BATCH_MAX][8], int cpu_n[Q4_BATCH_MAX],
                       const float* cur_batch, float* out_batch) {
        using cpclk = std::chrono::high_resolution_clock;
        auto cnow = [&]() { return cpclk::now(); };
        auto cms = [&](cpclk::time_point x0) { return std::chrono::duration<double>(cnow() - x0).count() * 1000.0; };
        struct Task { int t, ex; float wt; };
        std::vector<Task> tasks;
        tasks.reserve((size_t)T * 8);
        for (int t = 0; t < T; ++t) for (int j = 0; j < cpu_n[t]; ++j) tasks.push_back(Task{t, cpu_ids[t][j], cpu_wts[t][j]});
        memset(out_batch, 0, (size_t)T * n_embd * 4);
        if (tasks.empty()) return;
        std::sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.ex < b.ex || (a.ex == b.ex && a.t < b.t); });
        const int nblocks_in = n_embd / 256;
        const int nblocks_ff = n_ff / 256;
        cpclk::time_point cq0; if (cfg.profile) cq0 = cnow();
        std::vector<Q8KAct> pxq((size_t)T * nblocks_in);
        {
            std::atomic<int> qnext{0};
            pool.start_job([&](int id) {
                (void)id;
                for (;;) {
                    int t0 = qnext.fetch_add(8, std::memory_order_relaxed);
                    if (t0 >= T) break;
                    int t1 = std::min(T, t0 + 8);
                    for (int t = t0; t < t1; ++t)
                        quantize_q8k(cur_batch + (size_t)t * n_embd, n_embd, pxq.data() + (size_t)t * nblocks_in);
                }
            });
            pool.wait_job();
        }
        if (cfg.profile) cpu_q_acc += cms(cq0);
        struct Chunk { int ex, s, m; };
        std::vector<Chunk> chunks;
        chunks.reserve(tasks.size());
        for (int i = 0; i < (int)tasks.size();) {
            int j = i + 1; while (j < (int)tasks.size() && tasks[j].ex == tasks[i].ex) ++j;
            static const int chunk_cap = []() { const char* v = getenv("MOE_CHUNK_CAP"); int c = v ? atoi(v) : CPU_MOE_MAX_TOKEN_CHUNK; if (c < 1 || c > CPU_MOE_MAX_TOKEN_CHUNK) c = CPU_MOE_MAX_TOKEN_CHUNK; return c; }();
            for (int s = i; s < j; s += chunk_cap)
                chunks.push_back(Chunk{tasks[i].ex, s, std::min(chunk_cap, j - s)});
            i = j;
        }
        // Longest-processing-time first: larger token groups first avoids a long tail at the barrier.
        std::sort(chunks.begin(), chunks.end(), [](const Chunk& a, const Chunk& b) {
            return a.m > b.m || (a.m == b.m && a.ex < b.ex);
        });
        const int ntask = (int)tasks.size();
        if ((int)(cpu_task_out.size() / n_embd) < ntask + 8) cpu_task_out.resize((size_t)(ntask + 8) * n_embd);
        const int nw = std::max(1, pool.n);
        const size_t gate_up_need = (size_t)nw * CPU_MOE_MAX_TOKEN_CHUNK * n_ff;
        const size_t hq_need = (size_t)nw * CPU_MOE_MAX_TOKEN_CHUNK * nblocks_ff;
        if (cpu_chunk_gate.size() < gate_up_need) {
            cpu_chunk_gate.resize(gate_up_need);
            cpu_chunk_up.resize(gate_up_need);
            cpu_chunk_h.resize(gate_up_need);
            cpu_chunk_hq.resize(hq_need);
        }
        std::atomic<int> next{0};
        std::atomic<double> cgu{0.0}, csw{0.0}, cdn{0.0};
        double wdur[64]; for (int wi = 0; wi < 64; ++wi) wdur[wi] = 0.0;
        cpclk::time_point cwork0; if (cfg.profile) cwork0 = cnow();
        pool.start_job([&](int id) {
            if (id >= nw) return;
            cpclk::time_point w0; if (cfg.profile) w0 = cnow();
            float* gate_buf = cpu_chunk_gate.data() + (size_t)id * CPU_MOE_MAX_TOKEN_CHUNK * n_ff;
            float* up_buf = cpu_chunk_up.data() + (size_t)id * CPU_MOE_MAX_TOKEN_CHUNK * n_ff;
            float* h_buf = cpu_chunk_h.data() + (size_t)id * CPU_MOE_MAX_TOKEN_CHUNK * n_ff;
            Q8KAct* hq_buf = cpu_chunk_hq.data() + (size_t)id * CPU_MOE_MAX_TOKEN_CHUNK * nblocks_ff;
            const Q8KAct* xptrs[CPU_MOE_MAX_TOKEN_CHUNK];
            for (;;) {
                int ci = next.fetch_add(1, std::memory_order_relaxed);
                if (ci >= (int)chunks.size()) break;
                const Chunk& ch = chunks[ci];
                const int m = ch.m;
                const uint8_t* gw = L.gate_exps + (size_t)ch.ex * L.gate_expert_bytes;
                const uint8_t* uw = L.up_exps + (size_t)ch.ex * L.gate_expert_bytes;
                const uint8_t* dw = L.down_exps + (size_t)ch.ex * L.down_expert_bytes;
                for (int u = 0; u < m; ++u) xptrs[u] = pxq.data() + (size_t)tasks[ch.s + u].t * nblocks_in;
                cpclk::time_point t0, t1, t2, t3;
                if (cfg.profile) t0 = cnow();
                cpu_moe_gateup_multi(L.gate_type, n_embd, n_ff, gw, uw, xptrs, m, gate_buf, up_buf);
                if (cfg.profile) t1 = cnow();
                for (int u = 0; u < m; ++u) {
                    const float* gu = gate_buf + (size_t)u * n_ff;
                    const float* uu = up_buf + (size_t)u * n_ff;
                    float* hh = h_buf + (size_t)u * n_ff;
                    for (int i = 0; i < n_ff; ++i) { float v = gu[i]; hh[i] = (v / (1.f + expf(-v))) * uu[i]; }
                    quantize_q8k(hh, n_ff, hq_buf + (size_t)u * nblocks_ff);
                }
                if (cfg.profile) t2 = cnow();
                cpu_moe_down_multi(L.down_type, n_ff, n_embd, dw, hq_buf, m, cpu_task_out.data() + (size_t)ch.s * n_embd);
                if (cfg.profile) { t3 = cnow();
                    cgu.fetch_add(std::chrono::duration<double>(t1 - t0).count() * 1000.0, std::memory_order_relaxed);
                    csw.fetch_add(std::chrono::duration<double>(t2 - t1).count() * 1000.0, std::memory_order_relaxed);
                    cdn.fetch_add(std::chrono::duration<double>(t3 - t2).count() * 1000.0, std::memory_order_relaxed); }
            }
            if (cfg.profile && id < 64) wdur[id] = std::chrono::duration<double>(cnow() - w0).count() * 1000.0;
        });
        pool.wait_job();
        if (cfg.profile) {
            cpu_gu_acc += cgu.load(); cpu_sw_acc += csw.load(); cpu_dn_acc += cdn.load();
            double wall = cms(cwork0); cpu_c_acc += wall; cpu_w_wall += wall;
            double mx = 0, sm = 0;
            for (int wi = 0; wi < nw && wi < 64; ++wi) { mx = std::max(mx, wdur[wi]); sm += wdur[wi]; }
            cpu_w_max += mx; cpu_w_sum += sm;
            cpu_nchunks_acc += (long long)chunks.size();
            if (!chunks.empty()) { long long mm = chunks[0].m; cpu_nmax += mm; cpu_navg += (long long)tasks.size() / (long long)chunks.size(); }
        }
        cpclk::time_point ccomb0; if (cfg.profile) ccomb0 = cnow();
        // Combine task outputs into per-token rows in parallel (each worker owns disjoint token rows).
        std::vector<int> tok_off(T + 1, 0);
        for (int t = 0; t < T; ++t) tok_off[t + 1] = tok_off[t] + cpu_n[t];
        std::vector<int> tok_tasks(ntask);
        {
            std::vector<int> cur(tok_off.begin(), tok_off.begin() + T);
            for (int ti = 0; ti < ntask; ++ti) {
                int t = tasks[ti].t;
                if (cur[t] < tok_off[t + 1]) tok_tasks[cur[t]++] = ti;
            }
        }
        const int total_slots = tok_off[T];
        if (total_slots != ntask) {
            // Fallback (should not happen): serial combine over sorted tasks.
            for (int ti = 0; ti < ntask; ++ti) {
                float* dst = out_batch + (size_t)tasks[ti].t * n_embd;
                const float* src = cpu_task_out.data() + (size_t)ti * n_embd;
                float wt = tasks[ti].wt;
                for (int i = 0; i < n_embd; ++i) dst[i] += wt * src[i];
            }
        } else {
            std::atomic<int> cnext{0};
            pool.start_job([&](int id) {
                (void)id;
                for (;;) {
                    int t0 = cnext.fetch_add(16, std::memory_order_relaxed);
                    if (t0 >= T) break;
                    int t1 = std::min(T, t0 + 16);
                    for (int t = t0; t < t1; ++t) {
                        float* dst = out_batch + (size_t)t * n_embd;
                        for (int k = tok_off[t]; k < tok_off[t + 1]; ++k) {
                            int ti = tok_tasks[k];
                            const float* src = cpu_task_out.data() + (size_t)ti * n_embd;
                            const float wt = tasks[ti].wt;
                            for (int i = 0; i < n_embd; ++i) dst[i] += wt * src[i];
                        }
                    }
                }
            });
            pool.wait_job();
        }
        if (cfg.profile) cpu_comb_acc += cms(ccomb0);
    }

    // Batched prefill: T tokens are processed layer-by-layer. All large dense projections use tiled batch GEMM;
    // recurrent/attention/MoE steps keep their exact per-token math and persistent state ordering.
    void prefill_batch_q35(const int* toks, int pos0, int T, bool do_head) {
        if (T <= 0) return;
        if (T > batch_max) { fprintf(stderr, "prefill_batch_q35 T=%d > batch_max=%d\n", T, batch_max); exit(1); }
        cudaStream_t st = stream;
        {
            std::atomic<int> pnext{0};
            pool.start_job([&](int id) {
                (void)id;
                for (;;) {
                    int t = pnext.fetch_add(1, std::memory_order_relaxed);
                    if (t >= T) break;
                    dequant_to_f32(tok_embd_type, tok_embd + (size_t)toks[t] * tok_embd_row_bytes, h_res_batch + (size_t)t * n_embd, n_embd);
                    h_b_pos[t] = pos0 + t;
                }
            });
            pool.wait_job();
        }
        CK(cudaMemcpyAsync(b_res, h_res_batch, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_b_pos, h_b_pos, (size_t)T * 4, cudaMemcpyHostToDevice, st));
        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            q35_rmsnorm(b_res, L.attn_norm, b_cur, T, n_embd, eps, st);
            if (L.is_linear) {
                q4_b_gemm_q8i(L.wqkv_z, b_cur, b_qkvz, T, 2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd, n_embd, st);
                q4_b_gemm_q8i(L.ssm_beta_alpha, b_cur, b_ba, T, 2 * ssm_nv, n_embd, st);
                q4_b_gdn_conv_norm(b_qkvz, L.ssm_conv_state, L.ssm_conv_w, b_gdn_qn, b_gdn_kn, b_gdn_v, T, eps, st);
                q4_b_gdn_step(b_gdn_qn, b_gdn_kn, b_gdn_v, b_ba, L.ssm_dt, L.ssm_a, L.ssm_state, b_delta, T, 16, 32, 128, st);
                q35_gdn_norm_gated(b_delta, b_qkvz, L.ssm_norm, b_core, T, 32, 128, eps, st);
                q4_b_gemm_q8i(L.ssm_out, b_core, b_attn_out, T, n_embd, ssm_nv * ssm_hd, st);
            } else {
                q4_b_gemm_q8i(L.attn_q, b_cur, b_qgate, T, n_head * head_dim * 2, n_embd, st);
                q4_b_gemm_q8i(L.attn_k, b_cur, b_kraw, T, n_head_kv * head_dim, n_embd, st);
                q4_b_gemm_q8i(L.attn_v, b_cur, b_vraw, T, n_head_kv * head_dim, n_embd, st);
                q35_attn_prep(b_qgate, b_kraw, b_vraw, L.attn_q_norm, L.attn_k_norm, inv_freq, d_b_pos, L.kcache, L.vcache, max_ctx, b_q_out, b_gate_out, T, eps, st);
                q35_attn_dense(b_q_out, b_gate_out, L.kcache, L.vcache, max_ctx, pos0, T, b_attn_pre, st);
                q4_b_gemm_q8i(L.attn_wo, b_attn_pre, b_attn_out, T, n_embd, n_head * head_dim, st);
            }
            q35_add(b_res, b_attn_out, (long long)T * n_embd, st);
            q35_rmsnorm(b_res, L.post_attn_norm, b_cur, T, n_embd, eps, st);
            q4_b_router(L.gate_inp, b_cur, b_router, T, n_embd, n_expert, st);
            q4_b_gemm_q8i(L.sh_gateup, b_cur, b_sh_gu, T, 2 * n_shexp, n_embd, st);
            gpu_b_swiglu(b_sh_gu, b_sh_h, T, n_shexp, st);
            q4_b_gemm_q8i(L.sh_down, b_sh_h, b_sh_out, T, n_embd, n_shexp, st);
            q4_b_dot_sigmoid(L.gate_inp_shexp_dev, b_cur, b_sg, T, n_embd, st);
            q4_b_router_select(b_router, T, n_expert, topk, d_b_sel_ids, d_b_sel_wts, st);
            CK(cudaMemcpyAsync(h_b_sel_ids, d_b_sel_ids, (size_t)T * topk * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_b_sel_wts, d_b_sel_wts, (size_t)T * topk * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_cur_batch, b_cur, (size_t)T * n_embd * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            int cpu_ids_all[Q4_BATCH_MAX][8]; float cpu_wts_all[Q4_BATCH_MAX][8]; int cpu_n_all[Q4_BATCH_MAX];
            int tok_ids[Q4_BATCH_MAX][8]; float tok_wts[Q4_BATCH_MAX][8]; int chunk_cnt[256] = {};
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < topk; ++j) { tok_ids[t][j] = h_b_sel_ids[(size_t)t * topk + j]; tok_wts[t][j] = h_b_sel_wts[(size_t)t * topk + j]; }
                for (int j = 0; j < 8; ++j) {
                    int ex = tok_ids[t][j];
                    run_counts[(size_t)l * 256 + ex]++;
                    if (cfg.stats) { expert_counts[(size_t)l * 256 + ex]++; total_picks++; }
                    chunk_cnt[ex]++;
                }
            }
            static const int promo_div = []() { const char* v = getenv("MOE_PROMO_DIV"); int d = v ? atoi(v) : 32; if (d < 8) d = 8; if (d > 512) d = 512; return d; }();
            int layer_promo = (n_slots > 0 && promo_budget > 0) ? std::max(4, (4 * T + promo_div - 1) / promo_div) : 0;
            if (layer_promo > 128) layer_promo = 128;
            adapt_hot_chunk(l, chunk_cnt, layer_promo);
            int offload_slot[256];
            for (int e = 0; e < 256; ++e) offload_slot[e] = -1;
            void* stream_cache = nullptr;
            if (h_stream_stage && stream_slots > 0 && T >= 16)
                stream_cache = q4_b_prepare_stream_ws((size_t)stream_slots * hot_slot_bytes);
            if (stream_cache) {
                int cpu_cnt[256] = {};
                for (int t = 0; t < T; ++t) for (int j = 0; j < 8; ++j) {
                    int ex = tok_ids[t][j];
                    if (hot_off_of[(size_t)l * 256 + ex] == 0xFFFFFFFFu) cpu_cnt[ex]++;
                }
                struct OCand { int ex, cnt; };
                OCand oc[256]; int noc = 0;
                static const int stream_min = []() { const char* v = getenv("MOE_STREAM_MIN"); int m = v ? atoi(v) : 8; if (m < 1) m = 1; return m; }();
                for (int ex = 0; ex < 256; ++ex) if (cpu_cnt[ex] >= stream_min) oc[noc++] = OCand{ex, cpu_cnt[ex]};
                std::sort(oc, oc + noc, [](const OCand& a, const OCand& b) { return a.cnt > b.cnt || (a.cnt == b.cnt && a.ex < b.ex); });
                int noff = std::min(stream_slots, noc);
                if (noff > 0) {
                    struct OTask { uint8_t* dst; const uint8_t* src; size_t n; };
                    OTask ot[64 * 3]; int notask = 0;
                    for (int i = 0; i < noff; ++i) {
                        int ex = oc[i].ex;
                        offload_slot[ex] = i;
                        uint8_t* stb = h_stream_stage + (size_t)i * hot_slot_bytes;
                        const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
                        const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
                        const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
                        ot[notask++] = OTask{stb, g, L.gate_expert_bytes};
                        ot[notask++] = OTask{stb + L.gate_expert_bytes, u, L.gate_expert_bytes};
                        ot[notask++] = OTask{stb + 2 * L.gate_expert_bytes, d, L.down_expert_bytes};
                    }
                    std::atomic<int> onext{0};
                    pool.start_job([&](int id) {
                        (void)id;
                        for (;;) {
                            int ti = onext.fetch_add(1, std::memory_order_relaxed);
                            if (ti >= notask) break;
                            memcpy(ot[ti].dst, ot[ti].src, ot[ti].n);
                        }
                    });
                    pool.wait_job();
                    for (int i = 0; i < noff; ++i) {
                        size_t total = 2 * L.gate_expert_bytes + L.down_expert_bytes;
                        CK(cudaMemcpyAsync((uint8_t*)stream_cache + (size_t)i * hot_slot_bytes,
                                           h_stream_stage + (size_t)i * hot_slot_bytes, total, cudaMemcpyHostToDevice, st));
                    }
                }
            }
            int n_items = 0;
            h_b_toff[0] = 0;
            for (int t = 0; t < T; ++t) {
                int n_cpu = 0;
                for (int j = 0; j < 8; ++j) {
                    int ex = tok_ids[t][j]; uint32_t offv = 0xFFFFFFFFu;
                    if (n_slots > 0) offv = hot_off_of[(size_t)l * 256 + ex];
                    if (offv != 0xFFFFFFFFu) {
                        h_b_items[n_items++] = Q4HotItem{offv, t, tok_wts[t][j]};
                        hot_picks_total++; all_picks_total++;
                    } else if (offload_slot[ex] >= 0) {
                        uint32_t soff = 0x80000000u | (uint32_t)((size_t)offload_slot[ex] * hot_slot_bytes);
                        h_b_items[n_items++] = Q4HotItem{soff, t, tok_wts[t][j]};
                        all_picks_total++;
                    } else {
                        cpu_ids_all[t][n_cpu] = ex; cpu_wts_all[t][n_cpu] = tok_wts[t][j]; n_cpu++; all_picks_total++;
                    }
                }
                cpu_n_all[t] = n_cpu;
                h_b_toff[t + 1] = n_items;
            }
            if (n_items > 0) CK(cudaMemcpyAsync(d_b_items, h_b_items, (size_t)n_items * sizeof(Q4HotItem), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_b_toff, h_b_toff, (size_t)(T + 1) * sizeof(int), cudaMemcpyHostToDevice, st));
            if (n_items > 0) {
                for (int ii = 0; ii < n_items; ++ii) h_b_gitems[ii] = Q4HotGateItem{h_b_items[ii].off, h_b_items[ii].t, ii};
                std::sort(h_b_gitems, h_b_gitems + n_items, [](const Q4HotGateItem& a, const Q4HotGateItem& b) {
                    return a.off < b.off || (a.off == b.off && (a.t < b.t || (a.t == b.t && a.orig < b.orig)));
                });
                CK(cudaMemcpyAsync(d_b_gitems, h_b_gitems, (size_t)n_items * sizeof(Q4HotGateItem), cudaMemcpyHostToDevice, st));
                q4_b_hot_quant(b_cur, b_hot_xq, T, st);
                q4_b_hot_gateup(d_b_gitems, n_items, d_hot_cache, stream_cache, b_hot_xq, L.gate_type, (int)L.gate_expert_bytes, b_hot_gate, b_hot_up, st);
                q4_b_hot_swiglu_quant(n_items, b_hot_gate, b_hot_up, b_hot_xq_h, st);
                q4_b_hot_down_fused(d_b_items, d_b_toff, T, d_hot_cache, stream_cache, b_hot_xq_h, (int)L.gate_expert_bytes, L.down_type, b_hot_moe, st);
            } else {
                CK(cudaMemsetAsync(b_hot_moe, 0, (size_t)T * n_embd * 4, st));
            }
            run_cpu_batch(L, T, cpu_ids_all, cpu_wts_all, cpu_n_all, h_cur_batch, h_moe_cpu_batch);
            CK(cudaMemcpyAsync(b_moe_cpu, h_moe_cpu_batch, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, st));
            q4_b_ffn_out(b_moe_cpu, b_hot_moe, b_sh_out, b_sg, b_ffn, T, n_embd, st);
            q35_add(b_res, b_ffn, (long long)T * n_embd, st);
        }
        if (do_head) {
            int t = T - 1;
            q4_group_rmsnorm_quant(b_res + (size_t)t * n_embd, head_norm, d_xn, d_x8, 1, n_embd, eps, st);
            gpu_gemv_q8i(wout, d_x8, d_logits, vocab, n_embd, st);
            q4_argmax(d_logits, vocab, d_argmax_vals, d_argmax_idx, d_argmax, st);
            CK(cudaMemcpyAsync(h_argmax, d_argmax, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, st));
        }
        tok_hist.insert(tok_hist.end(), toks, toks + T);
        CK(cudaStreamSynchronize(st));
    }

    void prefill_batch_chunk(const int* toks, int pos0, int T, bool do_head) {
        if (is_q35) { prefill_batch_q35(toks, pos0, T, do_head); return; }
        if (T <= 0) return;
        if (T > batch_max) { fprintf(stderr, "prefill_batch_chunk T=%d > batch_max=%d\n", T, batch_max); exit(1); }
        cudaStream_t st = stream;
        using pclk = std::chrono::high_resolution_clock;
        double pt_hc=0,pt_gdn=0,pt_qsa=0,pt_moe=0,pt_hot=0,pt_cpu=0,pt_comb=0;
        double pt_hq=0,pt_hg=0,pt_hs=0,pt_hd=0,pt_sel=0,pt_adapt=0,pt_build=0;
        auto hnow = [&]() { return pclk::now(); };
        auto hacc = [&](double& acc, pclk::time_point& t0) { auto t1 = hnow(); acc += std::chrono::duration<double>(t1 - t0).count(); t0 = t1; };
        std::vector<cudaEvent_t> hev, gev, mev, hcv, qev;
        if (cfg.profile) {
            hev.resize((size_t)n_layer * 5); gev.resize((size_t)n_layer * 8); mev.resize((size_t)n_layer * 8); hcv.resize((size_t)n_layer * 12); qev.resize((size_t)n_layer * 8);
            for (auto& ev : hev) cudaEventCreate(&ev);
            for (auto& ev : gev) cudaEventCreate(&ev);
            for (auto& ev : mev) cudaEventCreate(&ev);
            for (auto& ev : hcv) cudaEventCreate(&ev);
            for (auto& ev : qev) cudaEventCreate(&ev);
        }
        pclk::time_point pmark = pclk::now();
        auto mark = [&](double& acc) { if (cfg.profile) { CK(cudaStreamSynchronize(st)); auto nw = pclk::now(); acc += std::chrono::duration<double>(nw - pmark).count(); pmark = nw; } };
        const float inv_hc = 1.0f / (float)hc;
        std::vector<int> hist = tok_hist;
        hist.insert(hist.end(), toks, toks + T);
        {
            std::atomic<int> pnext{0};
            pool.start_job([&](int id) {
                (void)id;
                for (;;) {
                    int t = pnext.fetch_add(1, std::memory_order_relaxed);
                    if (t >= T) break;
                    host_ple_emb_host(hist, pos0 + t, toks[t], h_ple_batch + (size_t)t * ple_embd_dim);
                    dequant_to_f32(tok_embd_type, tok_embd + (size_t)toks[t] * tok_embd_row_bytes, h_res_batch + (size_t)t * hc_dim, n_embd);
                    for (int s = 1; s < hc; ++s) memcpy(h_res_batch + (size_t)t * hc_dim + (size_t)s * n_embd, h_res_batch + (size_t)t * hc_dim, n_embd * 4);
                    h_b_pos[t] = pos0 + t;
                }
            });
            pool.wait_job();
        }
        CK(cudaMemcpyAsync(b_res, h_res_batch, (size_t)T * hc_dim * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(b_ple_emb, h_ple_batch, (size_t)T * ple_embd_dim * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_b_pos, h_b_pos, (size_t)T * 4, cudaMemcpyHostToDevice, st));

        for (int l = 0; l < n_layer; ++l) {
            QLayer& L = layers[l];
            if (l == ple_layer) {
                gpu_b_gemm_half(L.ple_key, b_ple_emb, b_ple_a, T, hc_dim, ple_embd_dim, st);
                gpu_b_gemm_half(L.ple_value, b_ple_emb, b_ple_val, T, n_embd, ple_embd_dim, st);
                for (int t = 0; t < T; ++t) {
                    float* res_t = b_res + (size_t)t * hc_dim;
                    float* ple_a_t = b_ple_a + (size_t)t * hc_dim;
                    float* ple_val_t = b_ple_val + (size_t)t * n_embd;
                    q4_ple_gate(ple_a_t, res_t, L.ple_norm_key, L.ple_norm_query, ple_val_t, d_ple_b, n_embd, eps, st);
                    q4_group_rmsnorm(d_ple_b, L.ple_norm_conv, d_ple_c, hc, n_embd, eps, st);
                    q4_ple_conv_add(d_ple_c, L.ple_conv_state, L.ple_conv_w, d_ple_b, res_t, hc_dim, st);
                }
            }
            // HC attention prep (batched)
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 0], st);
            q4_b_hc_rmsnorm(b_res, L.hc_attn_norm, b_xn, T, hc, n_embd, eps, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 1], st);
            q4_b_gemm_q8i(L.hc_attn_down_inj, b_xn, b_lo_inj, T, hc_lr + hc, hc_dim, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 2], st);
            q4_b_hc_prep(b_lo_inj, b_lo, b_inj_w, T, hc_lr, hc, inv_hc, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 3], st);
            q4_b_gemm_q8i(L.hc_attn_up, b_lo, b_gate, T, hc_dim, hc_lr, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 4], st);
            q4_b_hc_mix(b_xn, b_gate, b_cur, T, hc, n_embd, inv_hc, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 5], st);
            mark(pt_hc);
            if (L.is_linear) {
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 0], st);
                q4_b_gemm_q8i(L.wqkv_z, b_cur, b_qkvz, T, 2 * ssm_nk * ssm_hd + 2 * ssm_nv * ssm_hd, n_embd, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 1], st);
                q4_b_gemm_q8i(L.ssm_beta_alpha, b_cur, b_ba, T, 2 * ssm_nv, n_embd, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 2], st);
                q4_b_gdn_conv_norm(b_qkvz, L.ssm_conv_state, L.ssm_conv_w, b_gdn_qn, b_gdn_kn, b_gdn_v, T, eps, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 3], st);
                q4_b_gdn_step(b_gdn_qn, b_gdn_kn, b_gdn_v, b_ba, L.ssm_dt, L.ssm_a, L.ssm_state, b_delta, T, 16, 32, 128, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 4], st);
                q4_b_gdn_norm_gated(b_delta, b_qkvz, L.ssm_norm, b_core, T, 32, 128, eps, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 5], st);
                q4_b_gemm_q8i(L.ssm_out, b_core, b_attn_out, T, n_embd, ssm_nv * ssm_hd, st);
                if (cfg.profile) cudaEventRecord(gev[(size_t)l * 8 + 6], st);
                mark(pt_gdn);
            } else {
                if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 0], st);
                q4_b_gemm_q8i(L.attn_q, b_cur, b_qgate, T, n_head * head_dim * 2, n_embd, st);
                q4_b_gemm_q8i(L.attn_k, b_cur, b_kraw, T, n_head_kv * head_dim, n_embd, st);
                q4_b_gemm_q8i(L.attn_v, b_cur, b_vraw, T, n_head_kv * head_dim, n_embd, st);
                gpu_b_gemm_half(L.idx_q_proj, b_cur, b_iq_in, T, idx_nhead * idx_hdim, n_embd, st);
                gpu_b_gemm_half(L.idx_k_proj, b_cur, b_ik_in, T, idx_hdim, n_embd, st);
                if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 1], st);
                const bool fast_batch_attn = (!L.kv_host) || (kv_gpu_cap > 0 && pos0 + T <= kv_gpu_cap);
                const bool batch_indexer = (!L.kv_host && max_ctx <= 16384) ||
                                           (L.kv_host && kv_gpu_cap > 0 && kv_gpu_cap <= 16384 && pos0 + T <= kv_gpu_cap);
                if (fast_batch_attn) {
                    if (L.kv_host)
                        q4_b_attn_prep_hybrid_batched(b_qgate, b_kraw, b_vraw, L.attn_q_norm, L.attn_k_norm, inv_freq, d_b_pos,
                                                      L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, L.kcache, L.vcache, max_ctx, b_q_out, T, eps, st);
                    else
                        for (int t = 0; t < T; ++t) {
                            float* qgate_t = b_qgate + (size_t)t * (n_head * head_dim * 2);
                            float* kraw_t = b_kraw + (size_t)t * (n_head_kv * head_dim);
                            float* vraw_t = b_vraw + (size_t)t * (n_head_kv * head_dim);
                            float* qo_t = b_q_out + (size_t)t * (n_head * head_dim);
                            q4_attn_prep(qgate_t, kraw_t, vraw_t, L.attn_q_norm, L.attn_k_norm, inv_freq, d_b_pos + t, L.kcache, L.vcache, qo_t, max_ctx, eps, st);
                        }
                    if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 2], st);
                    if (batch_indexer) {
                        q4_b_idx_prep_pool_batch(b_iq_in, b_ik_in, T, L.idx_q_norm, L.idx_k_norm, inv_freq, pos0,
                                                 b_idx_iq, b_idx_raw, L.idx_pooled, L.idx_pool_scales, L.idx_raw, eps, st);
                        q4_b_idx_small_batch(b_idx_iq, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, b_sel, b_nsel, pos0, T, st);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            float* iq_t = b_iq_in + (size_t)t * (idx_nhead * idx_hdim);
                            float* ik_t = b_ik_in + (size_t)t * idx_hdim;
                            q4_idx_prep(iq_t, ik_t, L.idx_q_norm, inv_freq, d_b_pos + t, L.idx_raw, d_iq_out, max_ctx, eps, st);
                            q4_idx_pool_half(L.idx_raw, L.idx_k_norm, inv_freq, L.idx_pooled, L.idx_pool_scales, eps, d_b_pos + t, st);
                            int* sel_t = b_sel + (size_t)t * 2064;
                            int* nsel_t = b_nsel + t;
                            if (L.kv_host)
                                q4_b_idx_select_small(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, sel_t, nsel_t, d_b_pos + t, (kv_gpu_cap + 3) / 4 + 1, st);
                            else
                                q4_idx_select_half(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, sel_t, nsel_t, d_b_pos + t, max_ctx / 4 + 4, st);
                        }
                    }
                    if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 3], st);
                    if (L.kv_host)
                        q4_b_attn_qsa_batched(b_q_out, b_qgate, b_sel, b_nsel, L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, T, b_attn_pre, st);
                    else
                        q4_b_attn_qsa_batched_f16(b_q_out, b_qgate, b_sel, b_nsel, L.kcache, L.vcache, max_ctx, T, b_attn_pre, st);
                    if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 4], st);
                } else {
                    for (int t = 0; t < T; ++t) {
                        float* qgate_t = b_qgate + (size_t)t * (n_head * head_dim * 2);
                        float* kraw_t = b_kraw + (size_t)t * (n_head_kv * head_dim);
                        float* vraw_t = b_vraw + (size_t)t * (n_head_kv * head_dim);
                        float* iq_t = b_iq_in + (size_t)t * (idx_nhead * idx_hdim);
                        float* ik_t = b_ik_in + (size_t)t * idx_hdim;
                        float* attn_pre_t = b_attn_pre + (size_t)t * (n_head * head_dim);
                        if (L.kv_host && kv_gpu_cap > 0)
                            q4_b_attn_prep_hybrid(qgate_t, kraw_t, vraw_t, L.attn_q_norm, L.attn_k_norm, inv_freq, d_b_pos + t,
                                                  L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, L.kcache, L.vcache, max_ctx, d_q_out, eps, st);
                        else
                            q4_attn_prep(qgate_t, kraw_t, vraw_t, L.attn_q_norm, L.attn_k_norm, inv_freq, d_b_pos + t, L.kcache, L.vcache, d_q_out, max_ctx, eps, st);
                        q4_idx_prep(iq_t, ik_t, L.idx_q_norm, inv_freq, d_b_pos + t, L.idx_raw, d_iq_out, max_ctx, eps, st);
                        q4_idx_pool_half(L.idx_raw, L.idx_k_norm, inv_freq, L.idx_pooled, L.idx_pool_scales, eps, d_b_pos + t, st);
                        if (L.kv_host && kv_gpu_cap > 0 && pos0 + t < kv_gpu_cap)
                            q4_b_idx_select_small(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, d_sel, d_nsel, d_b_pos + t, (kv_gpu_cap + 3) / 4 + 1, st);
                        else
                            q4_idx_select_half(d_iq_out, L.idx_pooled, L.idx_pool_scales, idx_topk / idx_comp, d_sel, d_nsel, d_b_pos + t, max_ctx / 4 + 4, st);
                        if (L.kv_host && kv_gpu_cap > 0) {
                            if (pos0 + t < kv_gpu_cap) q4_b_attn_qsa_batched(d_q_out, qgate_t, d_sel, d_nsel, L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap, 1, attn_pre_t, st);
                            else q4_b_attn_qsa_host_hybrid(d_q_out, qgate_t, d_sel, d_nsel, L.kcache_gpu, L.vcache_gpu, L.kscale_gpu, L.vscale_gpu, kv_gpu_cap,
                                                           L.kcache, L.vcache, max_ctx, d_qsa_k, d_qsa_v, d_qsa_scores, attn_pre_t, st);
                        } else if (L.kv_host) q4_attn_qsa_host(d_q_out, qgate_t, d_sel, d_nsel, L.kcache, L.vcache, max_ctx, d_qsa_k, d_qsa_v, d_qsa_scores, attn_pre_t, st);
                        else q4_attn_qsa(d_q_out, qgate_t, d_sel, d_nsel, L.kcache, L.vcache, max_ctx, attn_pre_t, st);
                    }
                }
                q4_b_gemm_q8i(L.attn_wo, b_attn_pre, b_attn_out, T, n_embd, n_head * head_dim, st);
                if (cfg.profile) cudaEventRecord(qev[(size_t)l * 8 + 5], st);
                mark(pt_qsa);
            }
            if (cfg.profile) { cudaEventRecord(mev[(size_t)l * 8 + 0], st); cudaEventRecord(hcv[(size_t)l * 12 + 6], st); }
            q4_b_hc_combine_norm(b_res, b_attn_out, b_inj_w, L.hc_ffn_norm, b_xn, T, hc, n_embd, eps, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 7], st);
            q4_b_gemm_q8i(L.hc_ffn_down_inj, b_xn, b_lo_inj, T, hc_lr + hc, hc_dim, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 8], st);
            q4_b_hc_prep(b_lo_inj, b_lo, b_inj_w2, T, hc_lr, hc, inv_hc, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 9], st);
            q4_b_gemm_q8i(L.hc_ffn_up, b_lo, b_gate, T, hc_dim, hc_lr, st);
            if (cfg.profile) cudaEventRecord(hcv[(size_t)l * 12 + 10], st);
            q4_b_hc_mix(b_xn, b_gate, b_cur, T, hc, n_embd, inv_hc, st);
            if (cfg.profile) { cudaEventRecord(hcv[(size_t)l * 12 + 11], st); cudaEventRecord(mev[(size_t)l * 8 + 1], st); }
            q4_b_router(L.gate_inp, b_cur, b_router, T, n_embd, n_expert, st);
            if (cfg.profile) cudaEventRecord(mev[(size_t)l * 8 + 2], st);
            q4_b_gemm_q8i(L.sh_gateup, b_cur, b_sh_gu, T, 2 * n_shexp, n_embd, st);
            if (cfg.profile) cudaEventRecord(mev[(size_t)l * 8 + 3], st);
            gpu_b_swiglu(b_sh_gu, b_sh_h, T, n_shexp, st);
            if (cfg.profile) cudaEventRecord(mev[(size_t)l * 8 + 4], st);
            q4_b_gemm_q8i(L.sh_down, b_sh_h, b_sh_out, T, n_embd, n_shexp, st);
            if (cfg.profile) cudaEventRecord(mev[(size_t)l * 8 + 5], st);
            q4_b_dot_sigmoid(L.gate_inp_shexp_dev, b_cur, b_sg, T, n_embd, st);
            q4_b_router_select(b_router, T, n_expert, topk, d_b_sel_ids, d_b_sel_wts, st);
            if (cfg.profile) cudaEventRecord(mev[(size_t)l * 8 + 6], st);
            mark(pt_moe);
            CK(cudaMemcpyAsync(h_b_sel_ids, d_b_sel_ids, (size_t)T * topk * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_b_sel_wts, d_b_sel_wts, (size_t)T * topk * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_cur_batch, b_cur, (size_t)T * n_embd * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            mark(pt_moe);
            pclk::time_point hb0; if (cfg.profile) hb0 = hnow();
            int cpu_ids_all[Q4_BATCH_MAX][8]; float cpu_wts_all[Q4_BATCH_MAX][8]; int cpu_n_all[Q4_BATCH_MAX];
            int tok_ids[Q4_BATCH_MAX][8]; float tok_wts[Q4_BATCH_MAX][8]; int chunk_cnt[256] = {};
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < topk; ++j) { tok_ids[t][j] = h_b_sel_ids[(size_t)t * topk + j]; tok_wts[t][j] = h_b_sel_wts[(size_t)t * topk + j]; }
                for (int j = 0; j < 8; ++j) {
                    int ex = tok_ids[t][j];
                    run_counts[(size_t)l * 256 + ex]++;
                    if (cfg.stats) { expert_counts[(size_t)l * 256 + ex]++; total_picks++; }
                    chunk_cnt[ex]++;
                }
            }
            static const int promo_div = []() { const char* v = getenv("MOE_PROMO_DIV"); int d = v ? atoi(v) : 32; if (d < 8) d = 8; if (d > 512) d = 512; return d; }();
            int layer_promo = (n_slots > 0 && promo_budget > 0) ? std::max(4, (4 * T + promo_div - 1) / promo_div) : 0;
            if (layer_promo > 128) layer_promo = 128;
            if (cfg.profile) { hacc(pt_sel, hb0); }
            int npromo = adapt_hot_chunk(l, chunk_cnt, layer_promo);
            if (cfg.profile) { hacc(pt_adapt, hb0); }
            int offload_slot[256];
            for (int e = 0; e < 256; ++e) offload_slot[e] = -1;
            void* stream_cache = nullptr;
            if (h_stream_stage && stream_slots > 0 && T >= 16)
                stream_cache = q4_b_prepare_stream_ws((size_t)stream_slots * hot_slot_bytes);
            if (stream_cache) {
                int cpu_cnt[256] = {};
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j < 8; ++j) {
                        int ex = tok_ids[t][j];
                        if (hot_off_of[(size_t)l * 256 + ex] == 0xFFFFFFFFu) cpu_cnt[ex]++;
                    }
                }
                struct OCand { int ex, cnt; };
                OCand oc[256]; int noc = 0;
                static const int stream_min = []() { const char* v = getenv("MOE_STREAM_MIN"); int m = v ? atoi(v) : 8; if (m < 1) m = 1; return m; }();
                for (int ex = 0; ex < 256; ++ex) if (cpu_cnt[ex] >= stream_min) oc[noc++] = OCand{ex, cpu_cnt[ex]};
                std::sort(oc, oc + noc, [](const OCand& a, const OCand& b) { return a.cnt > b.cnt || (a.cnt == b.cnt && a.ex < b.ex); });
                int noff = std::min(stream_slots, noc);
                if (noff > 0) {
                    static const bool stream_direct = (getenv("MOE_STREAM_DIRECT") != nullptr);
                    if (stream_direct) {
                        for (int i = 0; i < noff; ++i) {
                            int ex = oc[i].ex;
                            offload_slot[ex] = i;
                            uint8_t* dst = (uint8_t*)stream_cache + (size_t)i * hot_slot_bytes;
                            const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
                            const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
                            const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
                            CK(cudaMemcpyAsync(dst, g, L.gate_expert_bytes, cudaMemcpyHostToDevice, st));
                            CK(cudaMemcpyAsync(dst + L.gate_expert_bytes, u, L.gate_expert_bytes, cudaMemcpyHostToDevice, st));
                            CK(cudaMemcpyAsync(dst + 2 * L.gate_expert_bytes, d, L.down_expert_bytes, cudaMemcpyHostToDevice, st));
                        }
                    } else {
                        struct OTask { uint8_t* dst; const uint8_t* src; size_t n; };
                        OTask ot[64 * 3]; int notask = 0;
                        for (int i = 0; i < noff; ++i) {
                            int ex = oc[i].ex;
                            offload_slot[ex] = i;
                            uint8_t* stb = h_stream_stage + (size_t)i * hot_slot_bytes;
                            const uint8_t* g = L.gate_exps + (size_t)ex * L.gate_expert_bytes;
                            const uint8_t* u = L.up_exps + (size_t)ex * L.gate_expert_bytes;
                            const uint8_t* d = L.down_exps + (size_t)ex * L.down_expert_bytes;
                            ot[notask++] = OTask{stb, g, L.gate_expert_bytes};
                            ot[notask++] = OTask{stb + L.gate_expert_bytes, u, L.gate_expert_bytes};
                            ot[notask++] = OTask{stb + 2 * L.gate_expert_bytes, d, L.down_expert_bytes};
                        }
                        std::atomic<int> onext{0};
                        pool.start_job([&](int id) {
                            (void)id;
                            for (;;) {
                                int ti = onext.fetch_add(1, std::memory_order_relaxed);
                                if (ti >= notask) break;
                                memcpy(ot[ti].dst, ot[ti].src, ot[ti].n);
                            }
                        });
                        pool.wait_job();
                        for (int i = 0; i < noff; ++i) {
                            size_t total = 2 * L.gate_expert_bytes + L.down_expert_bytes;
                            CK(cudaMemcpyAsync((uint8_t*)stream_cache + (size_t)i * hot_slot_bytes,
                                               h_stream_stage + (size_t)i * hot_slot_bytes, total, cudaMemcpyHostToDevice, st));
                        }
                    }
                }
            }
            int n_items = 0;
            h_b_toff[0] = 0;
            for (int t = 0; t < T; ++t) {
                int n_cpu = 0;
                for (int j = 0; j < 8; ++j) {
                    int ex = tok_ids[t][j]; uint32_t offv = 0xFFFFFFFFu;
                    if (n_slots > 0) offv = hot_off_of[(size_t)l * 256 + ex];
                    if (offv != 0xFFFFFFFFu) {
                        h_b_items[n_items++] = Q4HotItem{offv, t, tok_wts[t][j]};
                        hot_picks_total++; all_picks_total++;
                    } else if (offload_slot[ex] >= 0) {
                        uint32_t soff = 0x80000000u | (uint32_t)((size_t)offload_slot[ex] * hot_slot_bytes);
                        h_b_items[n_items++] = Q4HotItem{soff, t, tok_wts[t][j]};
                        all_picks_total++;
                    } else {
                        cpu_ids_all[t][n_cpu] = ex; cpu_wts_all[t][n_cpu] = tok_wts[t][j]; n_cpu++; all_picks_total++;
                    }
                }
                cpu_n_all[t] = n_cpu;
                h_b_toff[t + 1] = n_items;
            }
            if (n_items > 0) CK(cudaMemcpyAsync(d_b_items, h_b_items, (size_t)n_items * sizeof(Q4HotItem), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_b_toff, h_b_toff, (size_t)(T + 1) * sizeof(int), cudaMemcpyHostToDevice, st));
            if (cfg.profile) { hacc(pt_build, hb0); cudaEventRecord(hev[(size_t)l * 5 + 0], st); }
            if (n_items > 0) {
                for (int ii = 0; ii < n_items; ++ii) h_b_gitems[ii] = Q4HotGateItem{h_b_items[ii].off, h_b_items[ii].t, ii};
                std::sort(h_b_gitems, h_b_gitems + n_items, [](const Q4HotGateItem& a, const Q4HotGateItem& b) {
                    return a.off < b.off || (a.off == b.off && (a.t < b.t || (a.t == b.t && a.orig < b.orig)));
                });
                CK(cudaMemcpyAsync(d_b_gitems, h_b_gitems, (size_t)n_items * sizeof(Q4HotGateItem), cudaMemcpyHostToDevice, st));
                q4_b_hot_quant(b_cur, b_hot_xq, T, st);
                if (cfg.profile) cudaEventRecord(hev[(size_t)l * 5 + 1], st);
                q4_b_hot_gateup(d_b_gitems, n_items, d_hot_cache, stream_cache, b_hot_xq, L.gate_type, (int)L.gate_expert_bytes, b_hot_gate, b_hot_up, st);
                if (cfg.profile) cudaEventRecord(hev[(size_t)l * 5 + 2], st);
                q4_b_hot_swiglu_quant(n_items, b_hot_gate, b_hot_up, b_hot_xq_h, st);
                if (cfg.profile) cudaEventRecord(hev[(size_t)l * 5 + 3], st);
                q4_b_hot_down_fused(d_b_items, d_b_toff, T, d_hot_cache, stream_cache, b_hot_xq_h, (int)L.gate_expert_bytes, L.down_type, b_hot_moe, st);
                if (cfg.profile) cudaEventRecord(hev[(size_t)l * 5 + 4], st);
            } else {
                CK(cudaMemsetAsync(b_hot_moe, 0, (size_t)T * n_embd * 4, st));
                if (cfg.profile) for (int k = 1; k < 5; ++k) cudaEventRecord(hev[(size_t)l * 5 + k], st);
            }
            mark(pt_hot);
            run_cpu_batch(L, T, cpu_ids_all, cpu_wts_all, cpu_n_all, h_cur_batch, h_moe_cpu_batch);
            mark(pt_cpu);
            CK(cudaMemcpyAsync(b_moe_cpu, h_moe_cpu_batch, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, st));
            q4_b_ffn_out(b_moe_cpu, b_hot_moe, b_sh_out, b_sg, b_ffn, T, n_embd, st);
            q4_b_hc_combine(b_res, b_ffn, b_inj_w2, T, hc, n_embd, st);
            mark(pt_comb);
        }
        if (cfg.profile) {
            for (int ll = 0; ll < n_layer; ++ll) {
                float ms[4];
                for (int k = 0; k < 4; ++k) { cudaEventElapsedTime(&ms[k], hev[(size_t)ll * 5 + k], hev[(size_t)ll * 5 + k + 1]); }
                pt_hq += ms[0]; pt_hg += ms[1]; pt_hs += ms[2]; pt_hd += ms[3];
            }
            std::vector<double> gsum(6, 0.0), msum(6, 0.0), hsum(11, 0.0), qsum(5, 0.0);
            for (int ll = 0; ll < n_layer; ++ll) {
                if (layers[ll].is_linear) {
                    float ms[6];
                    for (int k = 0; k < 6; ++k) { cudaEventElapsedTime(&ms[k], gev[(size_t)ll * 8 + k], gev[(size_t)ll * 8 + k + 1]); gsum[k] += ms[k]; }
                }
                {
                    float ms[6];
                    for (int k = 0; k < 6; ++k) { cudaEventElapsedTime(&ms[k], mev[(size_t)ll * 8 + k], mev[(size_t)ll * 8 + k + 1]); msum[k] += ms[k]; }
                }
                {
                    float ms[11];
                    for (int k = 0; k < 11; ++k) { cudaEventElapsedTime(&ms[k], hcv[(size_t)ll * 12 + k], hcv[(size_t)ll * 12 + k + 1]); hsum[k] += ms[k]; }
                }
                if (!layers[ll].is_linear) {
                    float ms[5];
                    for (int k = 0; k < 5; ++k) { cudaEventElapsedTime(&ms[k], qev[(size_t)ll * 8 + k], qev[(size_t)ll * 8 + k + 1]); qsum[k] += ms[k]; }
                }
            }
            for (auto& ev : hev) cudaEventDestroy(ev);
            for (auto& ev : gev) cudaEventDestroy(ev);
            for (auto& ev : mev) cudaEventDestroy(ev);
            for (auto& ev : hcv) cudaEventDestroy(ev);
            for (auto& ev : qev) cudaEventDestroy(ev);
            printf("[batch-prof] T=%d hc=%.1f gdn=%.1f qsa=%.1f moe_prep=%.1f hot=%.1f cpu=%.1f combine=%.1f ms\n",
                   T, pt_hc*1000, pt_gdn*1000, pt_qsa*1000, pt_moe*1000, pt_hot*1000, pt_cpu*1000, pt_comb*1000);
            printf("[hot-prof] quant=%.1f gateup=%.1f swiglu=%.1f down=%.1f ms | host sel=%.1f adapt=%.1f build=%.1f ms | prom sync=%.1f copy=%.1f async=%.1f ns=%d\n", pt_hq, pt_hg, pt_hs, pt_hd, pt_sel*1000, pt_adapt*1000, pt_build*1000, g_prom_sync*1000, g_prom_copy*1000, g_prom_async*1000, hot_promotions);
            printf("[gdn-prof] wqkv=%.1f beta=%.1f conv=%.1f step=%.1f norm=%.1f out=%.1f ms\n", gsum[0], gsum[1], gsum[2], gsum[3], gsum[4], gsum[5]);
            printf("[qsa-prof] gemms=%.1f prep=%.1f indexer=%.1f qsa=%.1f wo=%.1f ms\n", qsum[0], qsum[1], qsum[2], qsum[3], qsum[4]);
            printf("[hc-prof] rms=%.1f down=%.1f prep=%.1f up=%.1f mix=%.1f | cnorm=%.1f fdown=%.1f fprep=%.1f fup=%.1f fmix=%.1f ms\n", hsum[0], hsum[1], hsum[2], hsum[3], hsum[4], hsum[5], hsum[6], hsum[7], hsum[8], hsum[9]);
            printf("[moe-prof] hc=%.1f router=%.1f shgu=%.1f swiglu=%.1f shdown=%.1f dotsig=%.1f ms\n", msum[0], msum[1], msum[2], msum[3], msum[4], msum[5]);
            printf("[cpu-prof] q=%.1f work=%.1f comb=%.1f ms | worker wall_sum=%.1f max_sum=%.1f chunks=%lld maxm_last=%lld avgm_last=%lld | gu=%.1f sw=%.1f dn=%.1f ms\n", cpu_q_acc, cpu_c_acc, cpu_comb_acc, cpu_w_sum, cpu_w_max, cpu_nchunks_acc, cpu_nmax, cpu_navg, cpu_gu_acc, cpu_sw_acc, cpu_dn_acc);
            cpu_gu_acc = cpu_sw_acc = cpu_dn_acc = 0;
            cpu_q_acc = cpu_c_acc = cpu_comb_acc = cpu_w_sum = cpu_w_max = 0; cpu_nchunks_acc = cpu_nmax = cpu_navg = 0;
        }
        if (do_head) {
            int t = T - 1;
            float* res_t = b_res + (size_t)t * hc_dim;
            float* xn_t = b_xn + (size_t)t * hc_dim;
            uint8_t* x8_t = b_x8 + (size_t)t * ((hc_dim / 32) * 36);
            float* gate_t = b_gate + (size_t)t * hc_dim;
            float* cur_t = b_cur + (size_t)t * n_embd;
            q4_group_rmsnorm_quant(res_t, head_norm, xn_t, x8_t, hc, n_embd, eps, st);
            q4_hc_down_inj_gemv(head_down, x8_t, d_lo, b_inj_w2 + (size_t)t * hc, hc_lr, hc_dim, inv_hc, st);
            q4_gemv_hc_up_from_f32(head_up, d_lo, gate_t, hc_dim, st);
            q4_hc_mix_quant(xn_t, gate_t, cur_t, x8_t, hc, n_embd, inv_hc, st);
            gpu_gemv_q8i(wout, x8_t, d_logits, vocab, n_embd, st);
            q4_argmax(d_logits, vocab, d_argmax_vals, d_argmax_idx, d_argmax, st);
            CK(cudaMemcpyAsync(h_argmax, d_argmax, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, st));
        }
        tok_hist = hist;
        CK(cudaStreamSynchronize(st));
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
        enqueue_attn_hc(layers[3]); enqueue_attention(layers[3], false);
        if (kv_gpu_cap > 0) enqueue_attention(layers[3], true);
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
            if (L.kcache) { if (!L.kv_host) { CK(cudaMemset(L.kcache, 0, (size_t)n_head_kv * max_ctx * head_dim * 2)); CK(cudaMemset(L.vcache, 0, (size_t)n_head_kv * max_ctx * head_dim * 2)); } if (L.kcache_gpu) { size_t gb = (size_t)n_head_kv * kv_gpu_cap * head_dim; size_t sb = (size_t)n_head_kv * kv_gpu_cap * 8 * sizeof(uint16_t); CK(cudaMemset(L.kcache_gpu, 0, gb)); CK(cudaMemset(L.vcache_gpu, 0, gb)); CK(cudaMemset(L.kscale_gpu, 0, sb)); CK(cudaMemset(L.vscale_gpu, 0, sb)); } CK(cudaMemset(L.idx_raw, 0, (size_t)4 * idx_hdim * 4)); CK(cudaMemset(L.idx_pooled, 0, (size_t)(max_ctx / idx_comp + 2) * idx_hdim)); CK(cudaMemset(L.idx_pool_scales, 0, (size_t)(max_ctx / idx_comp + 2) * 4 * sizeof(uint16_t))); }
        }
        CK(cudaMemset(d_res, 0, hc_dim * 4));
        *h_flag = 0; *h_wait_target = 0; *h_cpu_ready = 0; seq_expected = 0; wait_seq = 0;
        CK(cudaStreamSynchronize(stream));
        auto begin_cap = [&]() { CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); };
        auto end_cap = [&]() { cudaGraph_t g = nullptr; CK(cudaStreamEndCapture(stream, &g)); cudaGraphExec_t ex = nullptr; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g)); return ex; };
        auto capture_set = [&](bool gpu_path, cudaGraphExec_t& lay0, std::vector<cudaGraphExec_t>& glayer) {
            begin_cap();
            enqueue_attn_hc(layers[0]); enqueue_attention(layers[0], gpu_path);
            q4_hc_combine_norm_quant(d_res, d_attn_out, d_inj_w, layers[0].hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
            enqueue_ffn_hc_router_shared(layers[0], true, true);
            lay0 = end_cap();
            glayer.assign(n_layer, nullptr);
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
                enqueue_attention(layers[l], gpu_path);
                q4_hc_combine_norm_quant(d_res, d_attn_out, d_inj_w, layers[l].hc_ffn_norm, d_xn, d_x8, hc, n_embd, eps, stream);
                enqueue_ffn_hc_router_shared(layers[l], true, false);
                glayer[l] = end_cap();
            }
        };
        capture_set(false, g_layer0, g_layer);
        if (kv_gpu_cap > 0) capture_set(true, g_layer0_gpu, g_layer_gpu);
        begin_cap();
        enqueue_hot_plan();
        gpu_wait_ready(d_wait_target_map, d_cpu_ready_map, stream);
        q4_add_shared_hc_norm_quant_gate(d_res, d_moe_cpu_host_map, d_hot_moe, d_sh_out, layers[n_layer - 1].gate_inp_shexp_dev, d_cur, d_inj_w2, head_norm, d_xn, d_x8, hc, n_embd, eps, stream);
        enqueue_head(true);
        g_final = end_cap();
        printf("[load] CUDA graphs built in %.2fs (%d layer graphs + layer0 + final%s)\n", std::chrono::duration<double>(clk::now() - tg0).count(), n_layer - 1, kv_gpu_cap > 0 ? ", dual KV graph sets" : "");
    }

    int forward_token(int token, int pos) {
        if (is_q35) { prefill_batch_q35(&token, pos, 1, true); return 0; }
        using clk = std::chrono::high_resolution_clock;
        tok_hist.push_back(token);
        promo_budget = cfg.promo_budget;
        cudaStream_t st = stream;
        host_embed(token);
        CK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        const bool kv_gpu_path = (kv_gpu_cap > 0 && !g_layer_gpu.empty() && pos < kv_gpu_cap);
        CK(cudaGraphLaunch(kv_gpu_path ? g_layer0_gpu : g_layer0, st));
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
            if (l + 1 < n_layer) launch_helper.launch(kv_gpu_path ? g_layer_gpu[l + 1] : g_layer[l + 1]);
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
        else if (a == "--prefill-batch") cfg.prefill_batch = atoi(next().c_str());
        else if (a == "--gpu-kv-prefix") cfg.gpu_kv_prefix = atoi(next().c_str());
        else if (a == "--snapshot-dir") cfg.snapshot_dir = next();
        else if (a == "--no-snapshot-disk") cfg.snapshot_disk = 0;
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
            "  --workers N              CPU expert worker threads (default 16 for expert-major CPU MoE)\n"
            "  --prefill-batch N         batched prefill chunk size (default 32; 0 disables; max 512; API default 512)\n"
            "  --gpu-kv-prefix N         large-ctx: keep first N tokens of full-attn KV in GPU RAM (default 16384; 0 disables)\n"
            "  --snapshot-dir <dir>     prefix snapshot disk cache dir (default E:/qwen4_snapshots)\n"
            "  --no-snapshot-disk       disable disk persistence for system-prefix snapshots\n"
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
            if (line == "CANCEL") continue; // client aborted an in-flight GENSTEP; no reply expected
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
                std::vector<int> toks(n);
                bool ok = true;
                for (int i = 0; i < n; ++i) { if (!(iss >> toks[i])) { ok = false; break; } }
                if (!ok) { printf("ERR bad_tokens\n"); fflush(stdout); continue; }
                int done = 0;
                if (eng.batch_max > 0) {
                    while (done < n) {
                        int T = std::min(eng.batch_max, n - done);
                        bool last = (done + T >= n);
                        eng.prefill_batch_chunk(toks.data() + done, srv_pos, T, last);
                        srv_pos += T; done += T;
                        if (n >= 1024 && (done % 1024 < eng.batch_max) && done < n) {
                            printf("PROGRESS prefill %d/%d\n", done, n); fflush(stdout);
                        }
                    }
                } else {
                    for (int i = 0; i < n; ++i) {
                        eng.forward_token(toks[i], srv_pos++);
                        if (n >= 1024 && (i + 1) % 1024 == 0 && i + 1 < n) { printf("PROGRESS prefill %d/%d\n", i + 1, n); fflush(stdout); }
                    }
                }
                if (eng.all_picks_total > 0) {
                    printf("PROGRESS hot-prefill picks %lld/%lld (%.1f%%) slots=%d promotions=%lld\n",
                           eng.hot_picks_total, eng.all_picks_total,
                           eng.all_picks_total ? 100.0 * eng.hot_picks_total / eng.all_picks_total : 0.0,
                           eng.n_slots, eng.hot_promotions);
                    fflush(stdout);
                }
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
                    {
                        HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
                        DWORD navail = 0;
                        if (hin != INVALID_HANDLE_VALUE && PeekNamedPipe(hin, nullptr, 0, nullptr, &navail, nullptr) && navail > 0) {
                            printf("PROGRESS gen canceled\n"); fflush(stdout);
                            break;
                        }
                    }
                    eng.forward_token(tok, srv_pos++);
                    tok = eng.sample();
                }
                if (eng.all_picks_total > 0) {
                    printf("PROGRESS hot-total picks %lld/%lld (%.1f%%) slots=%d promotions=%lld\n",
                           eng.hot_picks_total, eng.all_picks_total,
                           eng.all_picks_total ? 100.0 * eng.hot_picks_total / eng.all_picks_total : 0.0,
                           eng.n_slots, eng.hot_promotions);
                    fflush(stdout);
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
    if (eng.batch_max > 0 && prompt.size() > 1) {
        int done = 0; int n = (int)prompt.size();
        while (done < n) {
            int T = std::min(eng.batch_max, n - done);
            eng.prefill_batch_chunk(prompt.data() + done, done, T, done + T >= n);
            done += T;
        }
    } else {
        for (size_t i = 0; i < prompt.size(); ++i) eng.forward_token(prompt[i], (int)i);
    }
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
