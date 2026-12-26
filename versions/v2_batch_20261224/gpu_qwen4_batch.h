#pragma once
#include <cuda_runtime.h>
struct Q4HotItem { unsigned int off; int t; float weight; };
extern "C" {
void q4_b_dot_sigmoid(const float* w, const float* X, float* sg, int T, int n, cudaStream_t s);
void q4_b_ffn_out(const float* moe_cpu, const float* hot, const float* sh, const float* sg, float* out, int T, int n, cudaStream_t s);
void q4_b_router(const float* W, const float* X, float* Y, int T, int K, int N, cudaStream_t s);
void q4_b_hot_quant(const float* X, void* xq, int T, cudaStream_t s);
void q4_b_hot_gateup(const Q4HotItem* items, int n_items, const void* cache, const void* xq, int gate_type, int gate_bytes,
                     float* gate, float* up, cudaStream_t s);
void q4_b_hot_swiglu_quant(int n_items, const float* gate, const float* up, void* xq_h, cudaStream_t s);
void q4_b_hot_down_fused(const Q4HotItem* items, const int* toff, int T, const void* cache, const void* xq_h,
                         int gate_bytes, int down_type, float* hot_moe, cudaStream_t s);
void q4_b_hc_rmsnorm(const float* x, const float* w, float* y, int T, int streams, int n, float eps, cudaStream_t s);
void q4_b_hc_prep(const float* lo_inj, float* lo, float* inj_w, int T, int lr, int hc, float inv_hc, cudaStream_t s);
void q4_b_hc_mix(const float* xn, const float* gate, float* mixed, int T, int streams, int n, float inv_hc, cudaStream_t s);
void q4_b_hc_combine_norm(float* res, const float* out, const float* iw, const float* normw, float* xn, int T, int streams, int n, float eps, cudaStream_t s);
void q4_b_hc_combine(float* res, const float* out, const float* iw, int T, int streams, int n, cudaStream_t s);
void q4_b_gdn_conv_norm(const float* xin, float* state, const float* w, float* qn, float* kn, float* vout, int T, float eps, cudaStream_t s);
void q4_b_gdn_step(const float* qn, const float* kn, const float* v, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out, int T, int n_kh, int n_vh, int hd, cudaStream_t s);
void q4_b_gdn_norm_gated(const float* out_f32, const float* z, const float* nw, float* core, int T, int n_vh, int hd, float eps, cudaStream_t s);
void q4_b_attn_prep_hybrid(const float* qgate, const float* kraw, const float* vraw, const float* qnorm, const float* knorm,
                           const float* inv_freq, const int* d_pos, void* kg, void* vg, int gcap, void* kh, void* vh,
                           int max_ctx, float* q_out, float eps, cudaStream_t s);
void q4_b_attn_qsa_batched(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_arr,
                           const void* kc, const void* vc, int stride_ctx, int T, float* out, cudaStream_t s);
void q4_b_idx_select_small(const float* iq_out, const float* pooled, int top_k_groups, int* sel_out, int* n_sel_out,
                           const int* d_pos, int max_groups_used, cudaStream_t s);
void q4_b_attn_qsa_host_hybrid(const float* q_out, const float* qgate, const int* sel_idx, const int* n_sel_dev,
                               const void* kg, const void* vg, int gcap, const void* kh, const void* vh, int max_ctx,
                               void* kbuf, void* vbuf, float* scores, float* out, cudaStream_t s);

}
