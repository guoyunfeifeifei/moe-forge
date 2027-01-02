# Final Inference Performance Comparison (2027-01-01)

Hardware: Lenovo R7000P 2020H, AMD Ryzen 7 4800H, 32 GB DDR4, NVIDIA RTX 2060 Laptop 6 GB.
Model: Qwen4-35B-A3B UD-Q4_K_M (same D:\AI\Qwen4-35B-A3B\UD-Q4_K_M GGUF for all engines).

## Runtimes / configs

| Runtime | Config |
|---|---|
| moe-forge | build\moe-forge-qwen4-batch.exe; CLI --bench gen=32; --ctx 262144; --workers 32; --prefill-batch 512; --no-preload; adaptive GPU hot cache (no hot profile); spec-k=0 (normal decode) |
| llama.cpp | b13602 (f59b660b5), llama-completion.exe; -ngl 99 -ncmoe 99 -t 8 -tb 8 -fa on; -no-cnv --ignore-eos -n 16; --temp 0 |
| Strata | Terminal 0.1.96, engine 0.1.94 q4-lite (CUDA 13); --max-context 262144 --kv int8 --prefill 4096 --vram-reserve-mib 512 --kv-resident 8192 --expert-cache auto; STRATA_RAM_KEEP_GIB=12 (file-tier expert RAM to fit 32GB); OpenAI streaming API |

Measurement definitions:
- moe-forge: engine internal [prefill] time and [bench] decode time.
- llama.cpp: common_perf_print prompt eval time and eval time.
- Strata: OpenAI streaming TTFT (first_content - request start) for prefill, (completion_tokens - 1)/(total - first_content) for decode.
- Prompt token counts differ slightly because tokenizer/chat template differ; token counts are reported.

## Table 1. Fixed 256K max context, growing prompt / context length

| Prompt / context | Runtime | Prompt tokens | Prefill time | Prefill tok/s | Decode tok/s | Decode ms/tok | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| p512 | moe-forge | 538 | 4.118 s | 130.64 | 16.53 | 60.5 | gen 32 |
| p512 | llama.cpp | 515 | 24.107 s | 21.36 | 9.17 | 109.1 | 15 runs |
| p512 | Strata | 538 | 11.276 s | 47.71 | 5.43 | 184.2 | completion 8 (EOS) |
| p4096 | moe-forge | 4089 | 25.922 s | 157.74 | 18.58 | 53.8 | gen 32 |
| p4096 | llama.cpp | 4065 | 116.902 s | 34.77 | 8.80 | 113.6 | 15 runs |
| p4096 | Strata | 4089 | 34.881 s | 117.23 | 5.33 | 187.6 | completion 8 |
| p10240 | moe-forge | 10250 | 56.504 s | 181.40 | 21.50 | 46.5 | gen 32 |
| p10240 | llama.cpp | 10225 | 283.343 s | 36.09 | 8.03 | 124.5 | 15 runs |
| p10240 | Strata | 10250 | 97.344 s | 105.30 | 6.71 | 149.0 | completion 8 |
| p20480 | moe-forge | 20480 | 122.503 s | 167.18 | 22.53 | 44.4 | gen 32 |
| p20480 | llama.cpp | - | not run | - | - | - | expected ~9 min at CPU-MoE speed |
| p20480 | Strata | - | not run | - | - | - | expected ~3 min |

### Speed ratios (moe-forge vs others)

| Prompt | Prefill: moe-forge / Strata | Prefill: moe-forge / llama.cpp | Decode: moe-forge / Strata | Decode: moe-forge / llama.cpp |
|---|---:|---:|---:|---:|
| p512 | 2.74x | 6.12x | 3.04x | 1.80x |
| p4096 | 1.35x | 4.54x | 3.49x | 2.11x |
| p10240 | 1.72x | 5.03x | 3.20x | 2.68x |

## Table 2. Long decode test (128 output tokens)

| Runtime | Prompt tokens | Prefill time | Prefill tok/s | Decode tok/s | Note |
|---|---:|---:|---:|---:|---|
| moe-forge | 52 | 2.692 s | 19.32 | 19.30 | CLI bench gen 128, ctx 262144 |
| llama.cpp | 27 | 4.638 s | 5.82 | 9.70 | 127 runs eval time 13.09 s |
| Strata | 50 | 5.724 s | 8.74 | 4.97 | total 31.26 s, 128 completion |

## Table 3. Context-size allocation sweep (short prompt, varying --ctx / --max-context)

Prompt token counts differ across runtimes; this table mainly shows how each runtime handles larger KV/context reservations.

| Max context | moe-forge prefill tok/s | moe-forge decode tok/s | moe-forge hot slots | llama.cpp prefill tok/s | llama.cpp decode tok/s | Strata prefill tok/s | Strata decode tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 135.62 | 20.68 | 868 | 6.16 | 10.16 | 33.35 | 14.72 |
| 8192 | 169.70 | 22.34 | 825 | 6.26 | 10.52 | - | - |
| 16384 | 169.89 | 20.59 | 740 | 6.06 | 9.95 | 32.76 | 13.74 |
| 32768 | 144.97 | 19.49 | 559 | 6.02 | 10.04 | - | - |
| 65536 | 141.54 | 21.58 | 207 | 6.27 | 9.85 | 28.89 | 13.84 |
| 131072 | 168.83 | 21.23 | 793 | 4.98 | 9.62 | - | - |
| 262144 | 91.32 | 15.52 | 772 | 4.58 | 8.02 | 9.64 | 6.17 |

Notes:
- moe-forge sweep used p512 (538 prompt tokens, 32 generated); llama.cpp sweep used the short 12-token prompt; Strata sweep used the 35-token short prompt. Different prompt lengths cause fixed cost differences; cross-runtime absolute values should be compared at matching prompt rows in Table 1.
- moe-forge ctx 262144 row is a colder/noisier single run (prefill 91.32 tok/s / decode 15.52 tok/s); Table 1 matching p512 row measured 130.64 / 16.53. Earlier same-config runs reached ~180 prefill / ~22 decode. Run-to-run thermal/CPU variance is significant on this laptop.
- Strata at 262144 uses a different memory mode (RAM/file-tier expert complement); short-prompt prefill dropped to 9.64 tok/s vs 28-33 tok/s at 4K-64K.

## Key conclusions

1. moe-forge is fastest on every measured point that could be completed: 2.74x-6.12x prefill vs Strata/llama.cpp at p512, 1.35x-5.03x at p4096/p10240; decode 3.0-3.5x faster than Strata and 1.8-2.7x faster than llama.cpp.
2. llama.cpp (CPU MoE, dense GPU) remains slowest on prefill for long prompts (21-36 tok/s) and decode (8-10 tok/s); its short-prompt prefill overhead dominates at 12 tokens.
3. Strata is competitive on long-prompt prefill (105-117 tok/s at 4K-10K) but decode is only 5.3-6.7 tok/s in this 256K context configuration; its 4K context short-prompt decode is 14.72 tok/s.
4. moe-forge long decode reaches 19.3 tok/s at 128 output tokens (vs llama.cpp 9.7, Strata 4.97).

## Raw data files

- final_ours_ctx.json / final_ours_seq.json
- final_strata.json / final_strata_ctx.json
- final_llama_ctx.json / final_llama_seq.json
- final_llama.log, final_ours.log, final_strata.out
