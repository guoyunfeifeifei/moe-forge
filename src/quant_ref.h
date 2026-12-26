#pragma once
#include "common.h"
void dequant_q4_k(const uint8_t* src, float* dst, int64_t n);
void dequant_q6_k(const uint8_t* src, float* dst, int64_t n);
void dequant_q8_0(const uint8_t* src, float* dst, int64_t n);
void dequant_bf16(const uint8_t* src, float* dst, int64_t n);
void dequant_f16(const uint8_t* src, float* dst, int64_t n);
void dequant_q5_k(const uint8_t* src, float* dst, int64_t n);
void dequant_iq4_nl(const uint8_t* src, float* dst, int64_t n);
void dequant_iq4_xs(const uint8_t* src, float* dst, int64_t n);
void dequant_to_f16(uint32_t type, const uint8_t* src, uint16_t* dst, int64_t n);
void dequant_to_f32(uint32_t type, const uint8_t* src, float* dst, int64_t n);
const char* ggml_type_name(uint32_t t);
int ggml_blck_size(uint32_t t);
int ggml_type_size(uint32_t t);

void quantize_q8k(const float* x, int64_t n, Q8KAct* out);
