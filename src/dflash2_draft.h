#pragma once
#include <string>
#include <vector>
#include <cstdint>

struct DFlash2Draft {
    int hidden_dim = 2048;
    int n_layer = 5;
    int n_head = 16, n_kv = 2, head_dim = 128;
    int n_ff = 6144;
    int block_size = 8;
    int n_target_layers = 5;
    float eps = 1e-6f;
    // weights (F32, row-major [out][in])
    std::vector<float> fc, enc_norm, out_norm;
    struct Layer {
        std::vector<float> attn_norm, attn_conv_proj, attn_conv_base;
        std::vector<float> wq, wk, wv, wo, q_norm, k_norm;
        std::vector<float> ffn_norm, ffn_conv_proj, ffn_conv_base;
        std::vector<float> gate, up, down;
    };
    std::vector<Layer> layers;
    bool load(const std::string& gguf_path, std::string& err);
    // feat: [T, 5*2048]; block_emb: [B, 2048]; positions: [B]; out_hidden: [B, 2048]
    void forward(const float* feat, int T, const float* block_emb, int B, const int* positions, float* out_hidden);
};
