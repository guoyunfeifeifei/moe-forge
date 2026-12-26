# Captions and alt text

## Article caption

Local inference notes: a 35B MoE model at 256K context on a 6GB laptop GPU, with the placement map, decode speed table, and prefill iterations that got it from 553 seconds to a 0.02s cached prefix.

## Short caption (163 chars)

A 35B MoE at 256K on a 6GB laptop GPU: 40.7 tok/s decode, exact FP16 KV, 818 hot experts in VRAM. The placement map is the optimization.

## Cover: cover-5x2.png

Alt text: Dark 5:2 graphic titled "35B MoE at 256K on a 6GB Laptop GPU". Three stat cards show 40.7 tok/s decode, 818 experts at 1,528 MiB VRAM with 80.5% hit, and 0.02s cached prefix prefill. A panel on the right maps 33GB of model storage across RTX 2060 6GB and 32GB host RAM.

Caption: 35B MoE at 256K on a 6GB laptop GPU. Self-written C++ / CUDA / NASM engine, exact FP16 KV.

## Figure 1: fig1-memory-map.png

Alt text: Memory and quantization map for Qwen4-35B-A3B UD-Q4_K_M at 256K. GPU panel shows 1,528 MiB hot expert cache (818 slots), 320 MiB pooled indexer keys, about 300 MiB Q8_0 dense weights plus workspace, and runtime. Host RAM panel shows 5 GiB pinned FP16 KV, 11.1 GiB cold-expert preload, and remaining file-mapped GGUF weights. Bottom chips list quantization by tensor: Q8_0 dense, native IQ4_XS / Q4_K / Q5_K / Q6_K experts, exact FP16 KV, Q8_0 lm_head.

Caption: Where a 33GB model fits on a 6GB card: exact FP16 KV in pinned host memory, native quant experts in a 1,528 MiB VRAM hot cache.

## Figure 2: fig2-prefill-ladder.png

Alt text: Three-panel prefill chart. Panel 1 shows a 515-token prompt at ctx 4096 falling from 17.2s single-token to 10.3s batched v1 to 7.57s batched plus fused HC and GDN. Panel 2 shows a 10.8K-token prompt at ctx 256K falling from 293s to 194s with hybrid GPU KV, batched attention, and adaptive hot cache. Panel 3 shows API latent turn latency: 8.66s fresh request, 0.02s same prompt with source=last and cached_tokens=489, 20 tokens (0.50s) for a new user message with source=sys and cached_tokens=469.

Caption: From 553 seconds to 0.02 seconds: prefill batching, a 16K GPU KV prefix, batched attention, adaptive hot cache, and persistent prefix snapshots.

## Figure 3: fig3-decode-speed.png

Alt text: Horizontal bar chart of greedy decode speed at 256K context on RTX 2060 6GB with the same Qwen4-35B-A3B UD-Q4_K_M GGUF. This engine reaches 40.7 tok/s with full hot cache and cold preload, 21.88 tok/s with no hot cache but cold preload, and 18.24 tok/s with neither. llama.cpp b13132 reaches 10.71 tok/s with lossy q4_0 KV, 9.76 with lossy q8_0 KV, 8.15 with FP16 KV offload (range 7.45 to 8.15), and 1.71 with -nkvo. A callout notes 4.9 to 5.4x versus llama.cpp with exact FP16 KV.

Caption: Same 6GB card, same 35B model, same 256K context: 40.7 tok/s with exact FP16 KV versus 8.15 tok/s for llama.cpp's FP16 KV baseline.
