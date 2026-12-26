#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#define HOT_GATE_BYTES 884736u
#define HOT_UP_OFF     884736u
#define HOT_DOWN_OFF   1769472u
#define HOT_MAX_DOWN   1290240u
#define HOT_SLOT_BYTES (HOT_DOWN_OFF + HOT_MAX_DOWN)

struct HotEntry { int slot; float weight; };
struct alignas(16) HotPlan { int n; int _pad[3]; HotEntry e[8]; };
struct alignas(16) HotBItem { int slot; int tok; int slot_j; float weight; };

extern "C" {
void gpu_prepare();
void gpu_gemv_half(const void* W, const float* x, float* y, int N, int K, cudaStream_t s);
void gpu_gemv_f32(const float* W, const float* x, float* y, int N, int K, cudaStream_t s);
void gpu_rmsnorm(const float* x, const float* w, float* y, int n, float eps, cudaStream_t s);
void gpu_rmsnorm_heads(const float* x, const float* w, float* y, int n_heads, int head_dim, float eps, cudaStream_t s);
void gpu_rope(float* q, float* k, const float* inv_freq, const int* d_pos_seq, int n_qh, int n_kvh, int head_dim, cudaStream_t s);
void gpu_kv_store(void* kcache, void* vcache, const float* k, const float* v, const int* d_pos_seq, int n_kv, int head_dim, int max_ctx, cudaStream_t s);
void gpu_attention(const float* q, const void* kcache, const void* vcache, float* out, const int* d_pos_seq, int n_qh, int n_kv, int head_dim, int max_ctx, float scale, cudaStream_t s);
void gpu_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s);
void gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t s);
void gpu_add3_inplace(float* dst, const float* a, const float* b, int n, cudaStream_t s);
void gpu_qknorm_rope_kv(float* q, float* k, const float* v, const float* qnorm, const float* knorm, const float* inv_freq, const int* d_pos_seq, void* kcache, void* vcache, int n_qh, int n_kv, int hd, int max_ctx, float eps, cudaStream_t s);
void gpu_add_rmsnorm(float* hidden, const float* add, const float* w, float* out, int n, float eps, cudaStream_t s);
void gpu_add_moe_shared_rmsnorm(float* hidden, const float* moe, const float* sh, const float* moe_gpu, const float* w, float* normed, int n, float eps, int do_norm, cudaStream_t s);
void gpu_quant_x8(const float* x, void* d_x8, int K, cudaStream_t s);
void gpu_gemv_q8i(const void* W, const void* d_x8, float* y, int N, int K, cudaStream_t s);
void gpu_b_rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t s);
void gpu_b_add_rmsnorm(const float* hidden, const float* add, const float* w, float* out, int T, int n, float eps, cudaStream_t s);
void gpu_b_gemm_half(const void* W, const float* X, float* Y, int T, int N, int K, cudaStream_t s);
void gpu_b_gemm_q8i(const void* W, const float* X, float* Y, int T, int N, int K, cudaStream_t s);
void gpu_b_qknorm_rope_kv(float* qkv, const float* qnorm, const float* knorm, const float* inv_freq, void* kcache, void* vcache, int T, int pos0, int max_ctx, float eps, cudaStream_t s);
void gpu_b_attention(const float* qkv, const void* kcache, const void* vcache, float* out, int T, int pos0, int max_ctx, float scale, cudaStream_t s);
void gpu_b_router(const float* W, const float* X, float* Y, int T, int K, int N, cudaStream_t s);
void gpu_b_finish(float* hidden, const float* moe, const float* hot_moe, const float* sh, const float* w, float* normed, int T, int n, float eps, int do_norm, cudaStream_t s);
void gpu_b_hot_prefill(const void* items, int n_items, const void* cache, size_t slot_bytes, const float* ffn_x, void* xq, void* xq_h,
                       float* gate, float* up, float* down_out, const int* toff, float* hot_moe, int T, int down_type, cudaStream_t s);
void gpu_b_swiglu(const float* gu, float* out, int T, int n, cudaStream_t s);
void gpu_hot_stage(const void* d_plan, const void* d_cache, size_t slot_bytes, const void* d_xq_in, void* d_xq_h, float* gate, float* up, float* h, float* down_out, float* gpu_moe, int down_type, cudaStream_t s);
void gpu_swiglu_split(const float* gu, float* out, int n, cudaStream_t s);
void gpu_wait_ready(const int* target_map, const int* ready_map, cudaStream_t s);
void gpu_copy_router_signal(const float* router, const float* x, float* router_host_map, float* x_host_map, int* flag_map, int n_router, int n_embd, cudaStream_t s);
}
