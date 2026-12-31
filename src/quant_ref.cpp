#include "quant_ref.h"

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_q4_k(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const BlockQ4_K* x = reinterpret_cast<const BlockQ4_K*>(src + b * 144);
        float d = fp16_to_fp32(x->d), dmin = fp16_to_fp32(x->dmin);
        const uint8_t* q = x->qs; int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x->scales, &sc, &m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, x->scales, &sc, &m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

void dequant_q6_k(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const BlockQ6_K* x = reinterpret_cast<const BlockQ6_K*>(src + b * 210);
        float d = fp16_to_fp32(x->d);
        float* y = dst + b * 256;
        const uint8_t* ql = x->ql; const uint8_t* qh = x->qh; const int8_t* sc = x->scales;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void dequant_q8_0(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const BlockQ8_0* x = reinterpret_cast<const BlockQ8_0*>(src + b * 34);
        float d = fp16_to_fp32(x->d);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * x->qs[i];
    }
}

void dequant_bf16(const uint8_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        uint32_t u = (uint32_t)src[2 * i] | ((uint32_t)src[2 * i + 1] << 8);
        u <<= 16; float f; std::memcpy(&f, &u, 4); dst[i] = f;
    }
}

void dequant_to_f16(uint32_t type, const uint8_t* src, uint16_t* dst, int64_t n) {
    float* tmp = new float[n];
    if (type == 12) dequant_q4_k(src, tmp, n);
    else if (type == 14) dequant_q6_k(src, tmp, n);
    else if (type == 8) dequant_q8_0(src, tmp, n);
    else if (type == 30) dequant_bf16(src, tmp, n);
    else if (type == 0) std::memcpy(tmp, src, n * 4);
    else if (type == 1) dequant_f16(src, tmp, n);
    else if (type == 13) dequant_q5_k(src, tmp, n);
    else if (type == 20) dequant_iq4_nl(src, tmp, n);
    else if (type == 23) dequant_iq4_xs(src, tmp, n);
    else { delete[] tmp; return; }
    for (int64_t i = 0; i < n; ++i) dst[i] = fp32_to_fp16(tmp[i]);
    delete[] tmp;
}

const char* ggml_type_name(uint32_t t) {
    switch (t) { case 0: return "F32"; case 1: return "F16"; case 8: return "Q8_0"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; case 20: return "IQ4_NL"; case 23: return "IQ4_XS"; case 30: return "BF16"; default: return "?"; }
}
int ggml_blck_size(uint32_t t) { switch (t) { case 0: case 1: case 30: return 1; case 8: case 20: return 32; case 12: case 13: case 14: case 23: return 256; default: return 0; } }
int ggml_type_size(uint32_t t) { switch (t) { case 0: return 4; case 1: case 30: return 2; case 8: return 34; case 12: return 144; case 13: return 176; case 14: return 210; case 20: return 18; case 23: return 136; default: return 0; } }


static const int8_t kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
void dequant_f16(const uint8_t* src, float* dst, int64_t n) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(s[i]);
}
void dequant_q5_k(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 176;
        float d = fp16_to_fp32(*(const uint16_t*)blk), dmin = fp16_to_fp32(*(const uint16_t*)(blk + 2));
        const uint8_t* sc = blk + 4; const uint8_t* qh = blk + 16; const uint8_t* qs = blk + 48;
        int is = 0; int u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(is + 0, sc, &s1, &m1); get_scale_min_k4(is + 1, sc, &s2, &m2);
            float d1 = d * s1, mn1 = dmin * m1, d2 = d * s2, mn2 = dmin * m2;
            const uint8_t* q = qs + j * 32;
            float* y = dst + b * 256 + j * 64;
            for (int l = 0; l < 32; ++l) {
                int qlo = (q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                int qhi = (q[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                y[l] = d1 * qlo - mn1;
                y[l + 32] = d2 * qhi - mn2;
            }
            is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}
void dequant_iq4_nl(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        float* y = dst + b * 32;
        for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_iq4nl[qs[j] & 0xF]; y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4]; }
    }
}
void dequant_iq4_xs(const uint8_t* src, float* dst, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 136;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint16_t sh = *(const uint16_t*)(blk + 2);
        const uint8_t* sl = blk + 4; const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t* q = qs + ib * 16;
            float* y = dst + b * 256 + ib * 32;
            for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[q[j] & 0xF]; y[j + 16] = dl * kvalues_iq4nl[q[j] >> 4]; }
        }
    }
}

void quantize_q8k(const float* x, int64_t n, Q8KAct* out) {
    const int64_t nb = n / 256;
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m128i sign8 = _mm_set1_epi8((char)0x80);
    const __m128i zero = _mm_setzero_si128();
    for (int64_t b = 0; b < nb; ++b) {
        Q8KAct* q = out + b;
        const float* xb = x + b * 256;
        __m256 am = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) { __m256 v = _mm256_andnot_ps(signmask, _mm256_loadu_ps(xb + i)); am = _mm256_max_ps(am, v); }
        alignas(32) float amf[8]; _mm256_store_ps(amf, am);
        float amax = amf[0]; for (int i = 1; i < 8; ++i) amax = fmaxf(amax, amf[i]);
        float d = amax / 127.0f; q->d = d; float id = d ? 1.0f / d : 0.0f;
        __m256 idv = _mm256_set1_ps(id);
        for (int i = 0; i < 256; i += 8) {
            __m256i iv = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), idv));
            iv = _mm256_min_epi32(_mm256_max_epi32(iv, lo), hi);
            __m128i ilo = _mm256_castsi256_si128(iv);
            __m128i ihi = _mm256_extracti128_si256(iv, 1);
            __m128i p16 = _mm_packs_epi32(ilo, ihi);
            __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q->qs + i), p8);
        }
        for (int g = 0; g < 16; ++g) {
            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q->qs + g * 16));
            __m128i sad = _mm_sad_epu8(_mm_xor_si128(bytes, sign8), zero);
            int s = (int)_mm_cvtsi128_si64(sad) + (int)_mm_extract_epi64(sad, 1) - 2048;
            q->bs16[g] = (float)s;
        }
        for (int j = 0; j < 8; ++j) q->bs32[j] = q->bs16[2 * j] + q->bs16[2 * j + 1];
    }
}

void dequant_to_f32(uint32_t type, const uint8_t* src, float* dst, int64_t n) {
    if (type == 12) dequant_q4_k(src, dst, n);
    else if (type == 14) dequant_q6_k(src, dst, n);
    else if (type == 8) dequant_q8_0(src, dst, n);
    else if (type == 30) dequant_bf16(src, dst, n);
    else if (type == 0) memcpy(dst, src, (size_t)n * 4);
    else if (type == 1) dequant_f16(src, dst, n);
    else if (type == 13) dequant_q5_k(src, dst, n);
    else if (type == 20) dequant_iq4_nl(src, dst, n);
    else if (type == 23) dequant_iq4_xs(src, dst, n);
}
