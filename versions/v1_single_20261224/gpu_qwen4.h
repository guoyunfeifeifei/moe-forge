#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct alignas(16) HotPlanQ {
    int n; int gate_type; int down_type; int gate_bytes; int down_bytes; int pad[3];
    uint32_t off[8];
    float weight[8];
};
extern "C" {
void q4_argmax(const float* x, int n, float* part_vals, int* part_idx, int* out, cudaStream_t s);
void q4_group_rmsnorm_quant(const float* x, const float* w, float* y, void* xq, int streams, int n, float eps, cudaStream_t s);
void q4_hc_down_inj_gemv(const void* W, const void* xq, float* lo, float* inj, int N, int K, float inv_hc, cudaStream_t s);
void q4_hc_mix_quant(const float* xn, const float* gate, float* mixed, void* xq, int streams, int n, float inv_hc, cudaStream_t s);
void q4_gemv_q8i_k256(const void* W, const void* xq, float* y, int N, cudaStream_t s);
void q4_group_rmsnorm(const float* x, const float* w, float* y, int streams, int n, float eps, cudaStream_t s);
void q4_hc_prep(const float* lo_inj, float* lo, float* inj_w, int lr, int hc, float inv_hc, cudaStream_t s);
void q4_hc_mix(const float* xn, const float* gate, float* mixed, int streams, int n, float inv_hc, cudaStream_t s);
void q4_hc_combine_norm_quant(float* res, const float* out, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s);
void q4_add_shared_hc_norm_quant(float* res, const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* sg_ptr, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s);
void q4_shared_swiglu_quant(const float* gu, void* xq, int n, cudaStream_t s);
void q4_add_shared_hc_norm_quant_gate(float* res, const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* gate_w, const float* pre_x, const float* iw, const float* normw, float* y, void* xq, int streams, int n, float eps, cudaStream_t s);
void q4_gemv_hc_up_from_f32(const void* W, const float* lo, float* y, int N, cudaStream_t s);
void q4_hc_combine(float* res, const float* out, const float* w, int streams, int n, cudaStream_t s);
void q4_silu_inv(const float* in, float* out, int n, float inv, cudaStream_t s);
void q4_gdn_conv(const float* xin, float* state, const float* w, float* out, int C, cudaStream_t s);
void q4_gdn_norm_qk(const float* convout, float* qn, float* kn, int key_dim, float eps, cudaStream_t s);
void q4_gdn_gates(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* decay, int n_vh, cudaStream_t s);
void q4_gdn_step(const float* qn, const float* kn, const float* v, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out, int n_kh, int n_vh, int hd, cudaStream_t s);
void q4_gdn_conv_norm(const float* xin, float* state, const float* w, float* qn, float* kn, float* vout, int C, float eps, cudaStream_t s);
void q4_gdn_norm_gated_quant(const float* out_f32, const float* z, const float* nw, void* xq, int n_vh, int hd, float eps, cudaStream_t s);
void q4_gdn_norm_gated(const float* out_f32, const float* z, const float* nw, float* core, int n_vh, int hd, float eps, cudaStream_t s);
void q4_attn_prep(const float* qgate, const float* kraw, const float* vraw, const float* qnorm, const float* knorm, const float* inv_freq,
                  const int* d_pos, void* kc, void* vc, float* q_out, int max_ctx, float eps, cudaStream_t s);
void q4_idx_prep(const float* iq_in, const float* ik_in, const float* iqnorm, const float* inv_freq, const int* d_pos, float* raw_cache, float* iq_out, int max_ctx, float eps, cudaStream_t s);
void q4_idx_pool(const float* raw_cache, const float* iknorm, const float* inv_freq, float* pooled, float eps, const int* d_pos, cudaStream_t s);
void q4_idx_select(const float* iq_out, const float* pooled, int top_k_groups, int* sel_out, int* n_sel_out, const int* d_pos, int max_groups, cudaStream_t s);
void q4_attn_qsa_host(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev, const void* kc, const void* vc, int max_ctx, void* kbuf, void* vbuf, float* scores, float* out, cudaStream_t s);
void q4_attn_qsa(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev, const void* kc, const void* vc, int max_ctx, float* out, cudaStream_t s);
void q4_ple_gate(const float* key_raw, const float* res, const float* norm_key, const float* norm_query, const float* val, float* gv, int n, float eps, cudaStream_t s);
void q4_ple_conv_add(const float* gv_norm, float* state, const float* w, const float* gv, float* res, int C, cudaStream_t s);
void q4_add_shared_gate(const float* moe_cpu, const float* hot_moe, const float* sh_out, const float* sg_ptr, float* ffn_out, int n, cudaStream_t s);
void q4_hot_prepare(const HotPlanQ* d_plan, const void* cache, const float* ffn_x, void* xq, float* gate_buf, float* up_buf, void* xq_h, float* down_buf, float* hot_moe, cudaStream_t s);
void q4_dot_sigmoid(const float* w, const float* x, float* out, int n, cudaStream_t s);
void q4_signal(const float* cur, const float* router, float* h_cur, float* h_router, int* flag, int n_embd, int n_expert, cudaStream_t s);
}
