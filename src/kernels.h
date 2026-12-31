#pragma once
#include <cstdint>
extern "C" {
void gemv_q4k_f32(const void* w, const float* x, const float* sx, float* y, int64_t n_in, int64_t n_out);
void gemv_q6k_f32(const void* w, const float* x, float* y, int64_t n_in, int64_t n_out);
void gemv_q8_0_f32(const void* w, const float* x, float* y, int64_t n_in, int64_t n_out);
void gemv_bf16_f32(const void* w, const float* x, float* y, int64_t n_in, int64_t n_out);
void gemv_q4k_q8k_f32(const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out);
void gemv_q6k_q8k_f32(const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out);
void gemv_q5k_q8k_f32(const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out);
void gemv_iq4xs_q8k_f32(const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out);
void gemv_iq4xs_q8k_multi1(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out);
void gemv_iq4xs_q8k_multi2(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out);
void gemv_iq4xs_q8k_multi3(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out);
void gemv_iq4xs_q8k_multi4(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out);
void gemv_q4k_q8k_multi(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q6k_q8k_multi(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q5k_q8k_multi(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q4k_q8k_multi_g(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q5k_q8k_multi_g(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q4k_q8k_multi8(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
void gemv_q5k_q8k_multi8(const void* w, const void* xq_base, float* y_base, int64_t n_in, int64_t n_out, int64_t M);
}
