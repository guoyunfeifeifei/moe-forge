#include "dflash_selector.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdio>

static float fp16_to_f32_local(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; std::memcpy(&f, &bits, 4); return f;
}

bool DFlash2Selector::load(const std::string& path, std::string& err) {
    GgufFile g;
    if (!g.open(path.c_str(), err)) return false;
    const GgufTensor* th = g.tensor("selector_hidden.weight");
    const GgufTensor* tp = g.tensor("selector_predecessor.weight");
    const GgufTensor* tn = g.tensor("selector_successor.weight");
    if (!th || !tp || !tn) { err = "missing selector tensors"; return false; }
    if (th->type != 8 || tp->type != 8 || tn->type != 8) { err = "selector tensors are not Q8_0"; return false; }
    hidden_dim = (int)th->dims[0];
    rank = (int)th->dims[1];
    vocab = (int)tp->dims[1];
    if ((int)tp->dims[0] != rank || (int)tn->dims[0] != rank || (int)tn->dims[1] != vocab) {
        err = "selector codebook shape mismatch"; return false;
    }
    if (hidden_dim % 32 != 0 || rank % 32 != 0) { err = "selector dims not block aligned"; return false; }
    const int hb = hidden_dim / 32;
    hidden_w.assign((size_t)rank * hidden_dim, 0.f);
    // Q8_0: rows = ne1, each row has ne0/32 blocks of 34 bytes (fp16 scale + 32 int8)
    for (int r = 0; r < rank; ++r) {
        const uint8_t* rowp = g.tensor_ptr(th) + (size_t)r * hb * 34;
        for (int b = 0; b < hb; ++b) {
            const uint8_t* blk = rowp + (size_t)b * 34;
            uint16_t hs; std::memcpy(&hs, blk, 2);
            float d = fp16_to_f32_local(hs);
            for (int i = 0; i < 32; ++i) {
                int8_t q = (int8_t)blk[2 + i];
                hidden_w[(size_t)r * hidden_dim + b * 32 + i] = d * (float)q;
            }
        }
    }
    codebook_row_bytes = (size_t)(rank / 32) * 34;
    prev_raw = g.tensor_ptr(tp);
    next_raw = g.tensor_ptr(tn);
    // keep file mapping alive: store a copy of the two codebooks (2 x 248320 x 272 B ~ 135 MB)
    prev_copy.assign(prev_raw, prev_raw + (size_t)vocab * codebook_row_bytes);
    next_copy.assign(next_raw, next_raw + (size_t)vocab * codebook_row_bytes);
    prev_raw = prev_copy.data(); next_raw = next_copy.data();
    g.close();
    return true;
}

void DFlash2Selector::dequant_row(const uint8_t* raw, int row, float* out) const {
    const uint8_t* rp = raw + (size_t)row * codebook_row_bytes;
    int nb = rank / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rp + (size_t)b * 34;
        uint16_t hs; std::memcpy(&hs, blk, 2);
        float d = fp16_to_f32_local(hs);
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float)(int8_t)blk[2 + i];
    }
}

void DFlash2Selector::select(const float* hidden_block, const float* logits, int B, int anchor, int* path) const {
    std::vector<float> gates((size_t)B * rank, 0.f);
    for (int b = 0; b < B; ++b) {
        const float* h = hidden_block + (size_t)b * hidden_dim;
        for (int r = 0; r < rank; ++r) {
            const float* w = hidden_w.data() + (size_t)r * hidden_dim;
            float s = 0.f;
            for (int i = 0; i < hidden_dim; ++i) s += h[i] * w[i];
            gates[(size_t)b * rank + r] = s;
        }
    }
    std::vector<float> pred_c(rank), succ_c(rank), ah(rank);
    int pred = anchor;
    std::vector<int> cand(topk);
    std::vector<float> unary(topk);
    std::vector<float> scores(topk);
    for (int b = 0; b < B; ++b) {
        const float* lg = logits + (size_t)b * vocab;
        // maintain top-k sorted descending
        std::fill(unary.begin(), unary.end(), -1e30f);
        std::fill(cand.begin(), cand.end(), -1);
        for (int i = 0; i < vocab; ++i) {
            float v = lg[i];
            if (v <= unary[topk - 1]) continue;
            int pos = topk - 1;
            while (pos > 0 && v > unary[pos - 1]) { unary[pos] = unary[pos - 1]; cand[pos] = cand[pos - 1]; --pos; }
            unary[pos] = v; cand[pos] = i;
        }
        dequant_row(prev_raw, pred, pred_c.data());
        for (int r = 0; r < rank; ++r) ah[r] = pred_c[r] * gates[(size_t)b * rank + r];
        for (int k = 0; k < topk; ++k) {
            dequant_row(next_raw, cand[k], succ_c.data());
            float s = unary[k];
            for (int r = 0; r < rank; ++r) s += ah[r] * succ_c[r];
            scores[k] = s;
        }
        int best = 0;
        for (int k = 1; k < topk; ++k) if (scores[k] > scores[best]) best = k;
        pred = cand[best];
        path[b] = pred;
    }
}
