#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <immintrin.h>

#pragma pack(push, 1)
struct BlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BlockIQ4_NL { uint16_t d; uint8_t qs[16]; };
struct BlockIQ4_XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
#pragma pack(pop)
static_assert(sizeof(BlockQ4_K) == 144, "q4k size");
static_assert(sizeof(BlockQ6_K) == 210, "q6k size");
static_assert(sizeof(BlockQ8_0) == 34, "q8_0 size");
static_assert(sizeof(BlockQ5_K) == 176, "q5k size");
static_assert(sizeof(BlockIQ4_NL) == 18, "iq4nl size");
static_assert(sizeof(BlockIQ4_XS) == 136, "iq4xs size");

struct alignas(32) Q8KAct {
    int8_t qs[256];
    float d;
    float bs16[16];
    float bs32[8];
    uint8_t pad[28];
};
static_assert(sizeof(Q8KAct) == 384, "Q8KAct size");

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            int e = 1;
            while ((man & 0x400) == 0) { man <<= 1; e--; }
            man &= 0x3FF;
            u = sign | (uint32_t)(e + 112) << 23 | (man << 13);
        }
    } else if (exp == 31) u = sign | 0x7F800000u | (man << 13);
    else u = sign | ((exp + 112) << 23) | (man << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000;
    uint32_t e = (u >> 23) & 0xFF;
    int32_t exp = (int32_t)e - 127 + 15;
    uint32_t man = u & 0x7FFFFF;
    if (e == 0xFF) return (uint16_t)(sign | 0x7C00 | (man ? 0x200 : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000;
        int shift = 14 - exp;
        uint32_t half = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) half++;
        return (uint16_t)(sign | half);
    } else if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    uint32_t half = ((uint32_t)exp << 10) | (man >> 13);
    uint32_t rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) half++;
    return (uint16_t)(sign | half);
}
