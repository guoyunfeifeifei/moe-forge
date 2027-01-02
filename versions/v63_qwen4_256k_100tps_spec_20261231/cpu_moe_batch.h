#pragma once
#include "common.h"

// Expert-major CPU MoE kernels: weight blocks are loaded once per row/block and reused across M token activations.
constexpr int CPU_MOE_MAX_TOKEN_CHUNK = 64;

void cpu_moe_gateup_multi(int type, int n_in, int n_out,
                          const uint8_t* gate_w, const uint8_t* up_w,
                          const Q8KAct* const* xq_ptrs, int M,
                          float* gate_out, float* up_out);
void cpu_moe_down_multi(int type, int n_in, int n_out,
                        const uint8_t* down_w, const Q8KAct* hq_in, int M,
                        float* down_out);
