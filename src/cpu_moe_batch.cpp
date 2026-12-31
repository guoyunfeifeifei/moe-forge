#include "cpu_moe_batch.h"
#include "kernels.h"
#include <immintrin.h>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline void get_scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static inline void decode_q45_scales(const uint8_t* q, int sv[8], int mv[8]) {
    const int q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    const int q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
    const int q8 = q[8], q9 = q[9], q10 = q[10], q11 = q[11];
    sv[0] = q0 & 63; sv[1] = q1 & 63; sv[2] = q2 & 63; sv[3] = q3 & 63;
    sv[4] = (q8 & 0xF) | ((q0 >> 6) << 4);
    sv[5] = (q9 & 0xF) | ((q1 >> 6) << 4);
    sv[6] = (q10 & 0xF) | ((q2 >> 6) << 4);
    sv[7] = (q11 & 0xF) | ((q3 >> 6) << 4);
    mv[0] = q4 & 63; mv[1] = q5 & 63; mv[2] = q6 & 63; mv[3] = q7 & 63;
    mv[4] = (q8 >> 4) | ((q4 >> 6) << 4);
    mv[5] = (q9 >> 4) | ((q5 >> 6) << 4);
    mv[6] = (q10 >> 4) | ((q6 >> 6) << 4);
    mv[7] = (q11 >> 4) | ((q7 >> 6) << 4);
}

static inline __m256 dot32_quant_to_f(__m256i w_bytes, const int8_t* q8, __m256i ones16) {
    __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
    __m256i p16 = _mm256_maddubs_epi16(w_bytes, qv);
    __m256i p32 = _mm256_madd_epi16(p16, ones16);
    return _mm256_cvtepi32_ps(p32);
}

static inline __m256 dot32_iq4_to_f(__m256i w_signed, const int8_t* q8, __m256i ones16) {
    __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
    __m256i qs = _mm256_sign_epi8(qv, w_signed);
    __m256i wa = _mm256_abs_epi8(w_signed);
    __m256i p16 = _mm256_maddubs_epi16(wa, qs);
    __m256i p32 = _mm256_madd_epi16(p16, ones16);
    return _mm256_cvtepi32_ps(p32);
}

// Adds weight-scaled dot terms of group g to a per-block accumulator (no x->d factor yet).
static inline void q45_dot_lane(__m256& bal, const Q8KAct* x, int g,
                                __m256i wlo, __m256i whi, __m256 scl, __m256 sch, __m256i ones16) {
    __m256 dlo = dot32_quant_to_f(wlo, x->qs + g * 64, ones16);
    __m256 dhi = dot32_quant_to_f(whi, x->qs + g * 64 + 32, ones16);
    bal = _mm256_fmadd_ps(dlo, scl, bal);
    bal = _mm256_fmadd_ps(dhi, sch, bal);
}

static inline void q6_dot_lane(__m256& bal, const Q8KAct* x, int qoff, __m256i wv, __m256 scl, __m256 sch, __m256i ones16) {
    __m256 f = dot32_quant_to_f(wv, x->qs + qoff, ones16);
    bal = _mm256_fmadd_ps(f, _mm256_set_m128(_mm256_castps256_ps128(sch), _mm256_castps256_ps128(scl)), bal);
}

#define Q45_ADD4(WLO, WHI, G, SCL, SCH) do { \
    q45_dot_lane(b0, xp[m0 + 0] + b, (G), (WLO), (WHI), (SCL), (SCH), ones16); \
    q45_dot_lane(b1, xp[m0 + 1] + b, (G), (WLO), (WHI), (SCL), (SCH), ones16); \
    q45_dot_lane(b2, xp[m0 + 2] + b, (G), (WLO), (WHI), (SCL), (SCH), ones16); \
    q45_dot_lane(b3, xp[m0 + 3] + b, (G), (WLO), (WHI), (SCL), (SCH), ones16); \
} while (0)
#define Q4_GROUP_BODY(G) do { \
    __m256 scl = _mm256_set1_ps(dw * (float)sv[2 * (G)]); \
    __m256 sch = _mm256_set1_ps(dw * (float)sv[2 * (G) + 1]); \
    __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (G) * 32)); \
    __m256i wlo = _mm256_and_si256(qb, mask0f); \
    __m256i whi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f); \
    Q45_ADD4(wlo, whi, (G), scl, sch); \
} while (0)
#define Q5_GROUP_BODY(G) do { \
    __m256 scl = _mm256_set1_ps(dw * (float)sv[2 * (G)]); \
    __m256 sch = _mm256_set1_ps(dw * (float)sv[2 * (G) + 1]); \
    __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (G) * 32)); \
    __m256i qlo = _mm256_and_si256(qb, mask0f); \
    __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f); \
    __m256i blo = _mm256_and_si256(_mm256_srli_epi16(qhv, 2 * (G)), one); \
    __m256i bhi = _mm256_and_si256(_mm256_srli_epi16(qhv, 2 * (G) + 1), one); \
    blo = _mm256_slli_epi16(blo, 4); bhi = _mm256_slli_epi16(bhi, 4); \
    qlo = _mm256_or_si256(qlo, blo); qhi = _mm256_or_si256(qhi, bhi); \
    Q45_ADD4(qlo, qhi, (G), scl, sch); \
} while (0)

static void gemm_q4k(const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    const int nb = n_in / 256;
    const size_t row_bytes = (size_t)nb * 144;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int fullM = M & ~3;
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* wrow = W + (size_t)r * row_bytes;
        for (int m0 = 0; m0 < fullM; m0 += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = wrow + (size_t)b * 144;
                const float dw = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk));
                const float dm = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk + 2));
                const uint8_t* sc = blk + 4;
                const uint8_t* qs = blk + 16;
                int sv[8], mv[8];
                decode_q45_scales(sc, sv, mv);
                __m256 mc_vec = _mm256_setr_ps(dm * mv[0], dm * mv[1], dm * mv[2], dm * mv[3],
                                               dm * mv[4], dm * mv[5], dm * mv[6], dm * mv[7]);
                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                Q4_GROUP_BODY(0); Q4_GROUP_BODY(1); Q4_GROUP_BODY(2); Q4_GROUP_BODY(3);
                const Q8KAct* x0 = xp[m0 + 0] + b; const Q8KAct* x1 = xp[m0 + 1] + b;
                const Q8KAct* x2 = xp[m0 + 2] + b; const Q8KAct* x3 = xp[m0 + 3] + b;
                b0 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x0->bs32), b0);
                b1 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x1->bs32), b1);
                b2 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x2->bs32), b2);
                b3 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x3->bs32), b3);
                a0 = _mm256_fmadd_ps(b0, _mm256_set1_ps(x0->d), a0);
                a1 = _mm256_fmadd_ps(b1, _mm256_set1_ps(x1->d), a1);
                a2 = _mm256_fmadd_ps(b2, _mm256_set1_ps(x2->d), a2);
                a3 = _mm256_fmadd_ps(b3, _mm256_set1_ps(x3->d), a3);
            }
            out[(size_t)(m0 + 0) * n_out + r] = hsum256_ps(a0);
            out[(size_t)(m0 + 1) * n_out + r] = hsum256_ps(a1);
            out[(size_t)(m0 + 2) * n_out + r] = hsum256_ps(a2);
            out[(size_t)(m0 + 3) * n_out + r] = hsum256_ps(a3);
        }
    }
    for (int m0 = fullM; m0 < M; ++m0) {
        gemv_q4k_q8k_f32(W, xp[m0], out + (size_t)m0 * n_out, n_in, n_out);
    }
}

static void gemm_q5k(const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    const int nb = n_in / 256;
    const size_t row_bytes = (size_t)nb * 176;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i sixteen = _mm256_set1_epi8(16);
    const __m256i one = _mm256_set1_epi8(1);
    const int fullM = M & ~3;
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* wrow = W + (size_t)r * row_bytes;
        for (int m0 = 0; m0 < fullM; m0 += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = wrow + (size_t)b * 176;
                const float dw = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk));
                const float dm = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk + 2));
                const uint8_t* sc = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                int sv[8], mv[8];
                decode_q45_scales(sc, sv, mv);
                __m256 mc_vec = _mm256_setr_ps(dm * mv[0], dm * mv[1], dm * mv[2], dm * mv[3],
                                               dm * mv[4], dm * mv[5], dm * mv[6], dm * mv[7]);
                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                Q5_GROUP_BODY(0); Q5_GROUP_BODY(1); Q5_GROUP_BODY(2); Q5_GROUP_BODY(3);
                const Q8KAct* x0 = xp[m0 + 0] + b; const Q8KAct* x1 = xp[m0 + 1] + b;
                const Q8KAct* x2 = xp[m0 + 2] + b; const Q8KAct* x3 = xp[m0 + 3] + b;
                b0 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x0->bs32), b0);
                b1 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x1->bs32), b1);
                b2 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x2->bs32), b2);
                b3 = _mm256_fnmadd_ps(mc_vec, _mm256_loadu_ps(x3->bs32), b3);
                a0 = _mm256_fmadd_ps(b0, _mm256_set1_ps(x0->d), a0);
                a1 = _mm256_fmadd_ps(b1, _mm256_set1_ps(x1->d), a1);
                a2 = _mm256_fmadd_ps(b2, _mm256_set1_ps(x2->d), a2);
                a3 = _mm256_fmadd_ps(b3, _mm256_set1_ps(x3->d), a3);
            }
            out[(size_t)(m0 + 0) * n_out + r] = hsum256_ps(a0);
            out[(size_t)(m0 + 1) * n_out + r] = hsum256_ps(a1);
            out[(size_t)(m0 + 2) * n_out + r] = hsum256_ps(a2);
            out[(size_t)(m0 + 3) * n_out + r] = hsum256_ps(a3);
        }
    }
    for (int m0 = fullM; m0 < M; ++m0) {
        gemv_q5k_q8k_f32(W, xp[m0], out + (size_t)m0 * n_out, n_in, n_out);
    }
}

static inline __m256i q6_group_weights(__m256i ql, __m256i qh, int shift_qh, bool high_nibble) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    __m256i q = high_nibble ? _mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f) : _mm256_and_si256(ql, mask0f);
    __m256i h = qh;
    if (shift_qh) h = _mm256_srli_epi16(h, shift_qh);
    h = _mm256_and_si256(h, mask03);
    h = _mm256_slli_epi16(h, 4);
    return _mm256_or_si256(q, h);
}

#define Q6_ADD_LANES(WV, QOFF, SCL, SCH) do { \
    q6_dot_lane(b0, xp[m0 + 0] + b, (QOFF), (WV), (SCL), (SCH), ones16); \
    q6_dot_lane(b1, xp[m0 + 1] + b, (QOFF), (WV), (SCL), (SCH), ones16); \
    q6_dot_lane(b2, xp[m0 + 2] + b, (QOFF), (WV), (SCL), (SCH), ones16); \
    q6_dot_lane(b3, xp[m0 + 3] + b, (QOFF), (WV), (SCL), (SCH), ones16); \
} while (0)

static void gemm_q6k_1token(const uint8_t* W, int n_in, int n_out, const Q8KAct* x, float* out) {
    const int nb = n_in / 256;
    const size_t row_bytes = (size_t)nb * 210;
    const __m256 c32 = _mm256_set1_ps(32.0f);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* wrow = W + (size_t)r * row_bytes;
        __m256 a = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
            const float dw = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk + 208));
            __m128i slo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales));
            __m128i shi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + 8));
            __m256 s0f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(slo));
            __m256 s1f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(shi));
            __m256i acc = _mm256_setzero_si256();
            for (int half = 0; half < 2; ++half) {
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + half * 32));
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + half * 64));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + half * 64 + 32));
                const int8_t* sh = scales + half * 8;
                __m256i wv[4];
                wv[0] = q6_group_weights(ql0, qhv, 0, false);
                wv[1] = q6_group_weights(ql1, qhv, 2, false);
                wv[2] = q6_group_weights(ql0, qhv, 4, true);
                wv[3] = q6_group_weights(ql1, qhv, 6, true);
                const int qbase = half * 128;
                const Q8KAct* xb = x + b;
                for (int k = 0; k < 4; ++k) {
                    __m128i sl = _mm_set1_epi16((short)sh[2 * k]);
                    __m128i shh = _mm_set1_epi16((short)sh[2 * k + 1]);
                    __m256i sv = _mm256_inserti128_si256(_mm256_castsi128_si256(sl), shh, 1);
                    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs + qbase + k * 32));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[k], v), sv));
                }
            }
            __m256 f = _mm256_cvtepi32_ps(acc);
            const Q8KAct* xb = x + b;
            __m256 c = _mm256_add_ps(_mm256_mul_ps(s0f, _mm256_loadu_ps(xb->bs16)), _mm256_mul_ps(s1f, _mm256_loadu_ps(xb->bs16 + 8)));
            f = _mm256_fnmadd_ps(c, c32, f);
            a = _mm256_fmadd_ps(f, _mm256_set1_ps(dw * xb->d), a);
        }
        out[r] = hsum256_ps(a);
    }
}

static void gemm_q6k(const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    const int nb = n_in / 256;
    const size_t row_bytes = (size_t)nb * 210;
    const __m256 c32 = _mm256_set1_ps(32.0f);
    const int fullM = M & ~3;
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* wrow = W + (size_t)r * row_bytes;
        for (int m0 = 0; m0 < fullM; m0 += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = wrow + (size_t)b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
                const float dw = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(blk + 208));
                __m128i slo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales));
                __m128i shi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + 8));
                __m256 s0f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(slo));
                __m256 s1f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(shi));
                __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                __m256i i2 = _mm256_setzero_si256(), i3 = _mm256_setzero_si256();
                for (int half = 0; half < 2; ++half) {
                    __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + half * 32));
                    __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + half * 64));
                    __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + half * 64 + 32));
                    const int8_t* sh = scales + half * 8;
                    __m256i wv[4];
                    wv[0] = q6_group_weights(ql0, qhv, 0, false);
                    wv[1] = q6_group_weights(ql1, qhv, 2, false);
                    wv[2] = q6_group_weights(ql0, qhv, 4, true);
                    wv[3] = q6_group_weights(ql1, qhv, 6, true);
                    const int qbase = half * 128;
                    for (int k = 0; k < 4; ++k) {
                        __m128i sl = _mm_set1_epi16((short)sh[2 * k]);
                        __m128i shh = _mm_set1_epi16((short)sh[2 * k + 1]);
                        __m256i sv = _mm256_inserti128_si256(_mm256_castsi128_si256(sl), shh, 1);
                        const int off = qbase + k * 32;
                        const Q8KAct* x0 = xp[m0 + 0] + b; const Q8KAct* x1 = xp[m0 + 1] + b;
                        const Q8KAct* x2 = xp[m0 + 2] + b; const Q8KAct* x3 = xp[m0 + 3] + b;
                        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0->qs + off));
                        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1->qs + off));
                        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2->qs + off));
                        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3->qs + off));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[k], v0), sv));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[k], v1), sv));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[k], v2), sv));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[k], v3), sv));
                    }
                }
                const Q8KAct* x0 = xp[m0 + 0] + b; const Q8KAct* x1 = xp[m0 + 1] + b;
                const Q8KAct* x2 = xp[m0 + 2] + b; const Q8KAct* x3 = xp[m0 + 3] + b;
                __m256 f0 = _mm256_cvtepi32_ps(i0), f1 = _mm256_cvtepi32_ps(i1);
                __m256 f2 = _mm256_cvtepi32_ps(i2), f3 = _mm256_cvtepi32_ps(i3);
                __m256 c0 = _mm256_add_ps(_mm256_mul_ps(s0f, _mm256_loadu_ps(x0->bs16)), _mm256_mul_ps(s1f, _mm256_loadu_ps(x0->bs16 + 8)));
                __m256 c1 = _mm256_add_ps(_mm256_mul_ps(s0f, _mm256_loadu_ps(x1->bs16)), _mm256_mul_ps(s1f, _mm256_loadu_ps(x1->bs16 + 8)));
                __m256 c2 = _mm256_add_ps(_mm256_mul_ps(s0f, _mm256_loadu_ps(x2->bs16)), _mm256_mul_ps(s1f, _mm256_loadu_ps(x2->bs16 + 8)));
                __m256 c3 = _mm256_add_ps(_mm256_mul_ps(s0f, _mm256_loadu_ps(x3->bs16)), _mm256_mul_ps(s1f, _mm256_loadu_ps(x3->bs16 + 8)));
                f0 = _mm256_fnmadd_ps(c0, c32, f0); f1 = _mm256_fnmadd_ps(c1, c32, f1);
                f2 = _mm256_fnmadd_ps(c2, c32, f2); f3 = _mm256_fnmadd_ps(c3, c32, f3);
                a0 = _mm256_fmadd_ps(f0, _mm256_set1_ps(dw * x0->d), a0);
                a1 = _mm256_fmadd_ps(f1, _mm256_set1_ps(dw * x1->d), a1);
                a2 = _mm256_fmadd_ps(f2, _mm256_set1_ps(dw * x2->d), a2);
                a3 = _mm256_fmadd_ps(f3, _mm256_set1_ps(dw * x3->d), a3);
            }
            out[(size_t)(m0 + 0) * n_out + r] = hsum256_ps(a0);
            out[(size_t)(m0 + 1) * n_out + r] = hsum256_ps(a1);
            out[(size_t)(m0 + 2) * n_out + r] = hsum256_ps(a2);
            out[(size_t)(m0 + 3) * n_out + r] = hsum256_ps(a3);
        }
    }
    if (M - fullM >= 2) {
        const int rem = M - fullM;
        static thread_local std::vector<Q8KAct> xg6;
        const size_t need = (size_t)rem * nb;
        if (xg6.size() < need) xg6.resize(need);
        for (int t = 0; t < rem; ++t) memcpy(&xg6[(size_t)t * nb], xp[fullM + t], (size_t)nb * sizeof(Q8KAct));
        gemv_q6k_q8k_multi(W, xg6.data(), out + (size_t)fullM * n_out, n_in, n_out, rem);
    } else if (M - fullM == 1) {
        gemm_q6k_1token(W, n_in, n_out, xp[fullM], out + (size_t)fullM * n_out);
    }
}

#define IQ4_ADD_IB(IB) do { \
    const int ls = ((sl[(IB) / 2] >> (4 * ((IB) % 2))) & 0xF) | (((sh >> (2 * (IB))) & 3) << 4); \
    const __m256 wsc = _mm256_set1_ps(dw * (float)(ls - 32)); \
    __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + (IB) * 16)); \
    __m128i ilo = _mm_and_si128(q16, mask0f); \
    __m128i ihi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f); \
    __m256i wv = _mm256_set_m128i(_mm_shuffle_epi8(lut, ihi), _mm_shuffle_epi8(lut, ilo)); \
    __m256 d0 = dot32_iq4_to_f(wv, (xp[m0 + 0] + b)->qs + (IB) * 32, ones16); b0 = _mm256_fmadd_ps(d0, wsc, b0); \
    __m256 d1 = dot32_iq4_to_f(wv, (xp[m0 + 1] + b)->qs + (IB) * 32, ones16); b1 = _mm256_fmadd_ps(d1, wsc, b1); \
    __m256 d2 = dot32_iq4_to_f(wv, (xp[m0 + 2] + b)->qs + (IB) * 32, ones16); b2 = _mm256_fmadd_ps(d2, wsc, b2); \
    __m256 d3 = dot32_iq4_to_f(wv, (xp[m0 + 3] + b)->qs + (IB) * 32, ones16); b3 = _mm256_fmadd_ps(d3, wsc, b3); \
} while (0)

static const alignas(16) int8_t kIq4Lut[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static void gemm_iq4xs(const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    const int nb = n_in / 256;
    static thread_local std::vector<Q8KAct> xg;
    const size_t need = (size_t)4 * nb;
    if (xg.size() < need) xg.resize(need);
    int m0 = 0;
    while (M - m0 >= 4) {
        for (int t = 0; t < 4; ++t) memcpy(&xg[(size_t)t * nb], xp[m0 + t], (size_t)nb * sizeof(Q8KAct));
        gemv_iq4xs_q8k_multi4(W, xg.data(), out + (size_t)m0 * n_out, n_in, n_out);
        m0 += 4;
    }
    const int rem = M - m0;
    if (rem == 3) {
        for (int t = 0; t < 3; ++t) memcpy(&xg[(size_t)t * nb], xp[m0 + t], (size_t)nb * sizeof(Q8KAct));
        gemv_iq4xs_q8k_multi3(W, xg.data(), out + (size_t)m0 * n_out, n_in, n_out);
    } else if (rem == 2) {
        for (int t = 0; t < 2; ++t) memcpy(&xg[(size_t)t * nb], xp[m0 + t], (size_t)nb * sizeof(Q8KAct));
        gemv_iq4xs_q8k_multi2(W, xg.data(), out + (size_t)m0 * n_out, n_in, n_out);
    } else if (rem == 1) {
        memcpy(&xg[0], xp[m0], (size_t)nb * sizeof(Q8KAct));
        gemv_iq4xs_q8k_multi1(W, xg.data(), out + (size_t)m0 * n_out, n_in, n_out);
    }
}

static void gemm_asm_multi(int type, const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    const int nblocks = n_in / 256;
    int m0 = 0;
    static const bool use_fused = (getenv("MOE_NO_FUSED") == nullptr);
    if (use_fused && (type == 12 || type == 13) && M >= 8) {
        const int mg = (M / 4) * 4;
        static thread_local std::vector<Q8KAct> xg;
        const size_t need = (size_t)mg * nblocks;
        if (xg.size() < need) xg.resize(need);
        for (int u = 0; u < mg; ++u) memcpy(&xg[(size_t)u * nblocks], xp[u], (size_t)nblocks * sizeof(Q8KAct));
        for (int g0 = 0; g0 < mg; g0 += 4) {
            if (type == 12) gemv_q4k_q8k_multi(W, xg.data() + (size_t)g0 * nblocks, out + (size_t)g0 * n_out, n_in, n_out, 4);
            else gemv_q5k_q8k_multi(W, xg.data() + (size_t)g0 * nblocks, out + (size_t)g0 * n_out, n_in, n_out, 4);
        }
        m0 = mg;
    }
    static const bool use_m8 = (getenv("MOE_NO_M8") == nullptr);
    if (use_m8 && (type == 12 || type == 13)) {
        static thread_local std::vector<Q8KAct> x8buf;
        const size_t need8 = (size_t)8 * nblocks;
        if (x8buf.size() < need8) x8buf.resize(need8);
        while (M - m0 >= 8) {
            for (int u = 0; u < 8; ++u) memcpy(&x8buf[(size_t)u * nblocks], xp[m0 + u], (size_t)nblocks * sizeof(Q8KAct));
            if (type == 12) gemv_q4k_q8k_multi8(W, x8buf.data(), out + (size_t)m0 * n_out, n_in, n_out, 8);
            else gemv_q5k_q8k_multi8(W, x8buf.data(), out + (size_t)m0 * n_out, n_in, n_out, 8);
            m0 += 8;
        }
    }
    for (; m0 < M; m0 += 4) {
        const int m = (M - m0 < 4) ? (M - m0) : 4;
        alignas(32) Q8KAct xbuf[4 * 8];
        for (int u = 0; u < m; ++u) memcpy(&xbuf[(size_t)u * nblocks], xp[m0 + u], (size_t)nblocks * sizeof(Q8KAct));
        if (type == 12) gemv_q4k_q8k_multi(W, xbuf, out + (size_t)m0 * n_out, n_in, n_out, m);
        else if (type == 13) gemv_q5k_q8k_multi(W, xbuf, out + (size_t)m0 * n_out, n_in, n_out, m);
        else gemv_q6k_q8k_multi(W, xbuf, out + (size_t)m0 * n_out, n_in, n_out, m);
    }
}

static void gemm_dispatch(int type, const uint8_t* W, int n_in, int n_out, const Q8KAct* const* xp, int M, float* out) {
    if (type == 12 || type == 13) gemm_asm_multi(type, W, n_in, n_out, xp, M, out);
    else if (type == 14) gemm_q6k(W, n_in, n_out, xp, M, out);
    else if (type == 23) gemm_iq4xs(W, n_in, n_out, xp, M, out);
    else { fprintf(stderr, "cpu_moe_batch: unsupported quant type %d\n", type); exit(1); }
}

} // namespace

void cpu_moe_gateup_multi(int type, int n_in, int n_out,
                          const uint8_t* gate_w, const uint8_t* up_w,
                          const Q8KAct* const* xq_ptrs, int M,
                          float* gate_out, float* up_out) {
    if (M <= 0) return;
    gemm_dispatch(type, gate_w, n_in, n_out, xq_ptrs, M, gate_out);
    gemm_dispatch(type, up_w, n_in, n_out, xq_ptrs, M, up_out);
}

void cpu_moe_down_multi(int type, int n_in, int n_out,
                        const uint8_t* down_w, const Q8KAct* hq_in, int M,
                        float* down_out) {
    if (M <= 0) return;
    const Q8KAct* ptrs[CPU_MOE_MAX_TOKEN_CHUNK];
    const int nb = n_in / 256;
    for (int m = 0; m < M; ++m) ptrs[m] = hq_in + (size_t)m * nb;
    gemm_dispatch(type, down_w, n_in, n_out, ptrs, M, down_out);
}
