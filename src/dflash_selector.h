#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct DFlash2Selector {
    int vocab = 248320;
    int rank = 256;
    int topk = 16;
    int hidden_dim = 2048;
    std::vector<float> hidden_w;          // [rank][hidden_dim]
    const uint8_t* prev_raw = nullptr;    // Q8_0 rows: vocab x (rank/32)*34 bytes
    const uint8_t* next_raw = nullptr;
    size_t codebook_row_bytes = 0;
    std::vector<uint8_t> prev_copy, next_copy;

    bool load(const std::string& gguf_path, std::string& err);
    void dequant_row(const uint8_t* raw, int row, float* out) const;
    void select(const float* hidden_block, const float* logits, int B, int anchor, int* path) const;
};
