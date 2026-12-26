# A 35B MoE at 256K on a 6GB Laptop GPU

I built a local inference engine for Qwen4-35B-A3B UD-Q4_K_M on a Lenovo R7000P 2020H: Ryzen 7 4800H, RTX 2060 6GB Laptop, 32GB DDR4-3200, Windows 11. The GGUF is about 33GB, the context is 262,144 tokens, and the engine is my own C++/CUDA/x86-64 NASM code. Python only tokenizes text and serves the OpenAI API. At 256K with exact FP16 KV, it decodes at 39.7 to 40.7 tok/s with an 80.5% GPU expert hit rate.

[FIGURE 1: Memory map and quantization placement]

## Where every byte lives

The model has 30 GatedDeltaNet layers and 10 QSA sparse attention layers, 16 query heads and 2 KV heads at 256 dimensions, 4-stream Hyper-Connections, a layer-1 PLE 3-gram Engram with a 10.73 GiB IQ4_NL table, 256 routed experts (top-8) plus a shared 512 expert, and a Q8_0 lm_head. UD-Q4_K_M is also mixed: layers 0 to 7 use IQ4_XS and Q5_K, layers 8 to 31 use Q4_K and Q5_K, and layers 32 to 39 use Q5_K and Q6_K.

Quantizing the wrong tensor destroys accuracy. Dense projections and the lm_head run as Q8_0 on the GPU, while the hot cache stores experts as raw GGUF bytes and executes each layer with its native integer dot kernel. Keys and values stay exact FP16.

The 6GB card cannot hold 33GB of weights or 5GiB of FP16 KV. The split is deliberate:

- Host pinned mapped memory: 5GiB for the 10 full-attention K/V stacks at 256K (FP16 K+V).
- GPU: 320MiB for pooled indexer keys, 4x smaller through 4-token pooling.
- GPU: 818 variable-size hot-expert slots, 1,528MiB, chosen by a frequency profile.
- GPU: about 300MiB of Q8_0 dense weights and workspace, with a 128MiB margin.
- Host RAM: an 11.1GiB frequency-ranked cold-expert preload. The rest of the weights stay file-mapped.

## Four bottlenecks, four rewrites

**1. Host KV ate the PCIe bus.** Scattered reads of the 5GiB KV turned every QSA layer into a bottleneck. A gather kernel now copies only the selected top-2048 rows into a compact 4MiB GPU staging buffer. Each row crosses PCIe once, 40MB per token instead of 320MB, and 8 query heads share each K row. Indexer selection became an 8-bit radix top-k: 65536 groups went from 3.42ms to 0.38ms per layer, and the 10 full-attention layers dropped from 35.4ms to 7.5ms per token. A real 4,105-token prompt at 256K still generated at 28.4 tok/s.

**2. Every token called 320 experts on CPU.** That cost about 30ms per token. A frequency-trained hot cache keeps 818 whole experts in VRAM; on the France prompt it hits 80.5% of picks, leaving about 62 CPU calls per token. The CPU path uses hand-written AVX2/FMA NASM for Q4_K, Q5_K, Q6_K, and IQ4_XS against Q8_K activations, with 8 workers. With the hot cache disabled but cold experts preloaded, the engine still reaches 21.88 tok/s.

**3. Single-token prefill stalled agents.** An OpenCode request with 9,000 to 11,600 tokens took 523 to 553 seconds before the first token, about 21 tok/s. Batched prefill now runs in chunks of 64 or 128: multi-token NASM kernels reuse each weight load across up to four tokens, GPU projections use tiled batch GEMM, and HC, PLE, GDN, router, shared expert, and attention got batch kernels. A 515-token prompt fell from 17.2s to 7.57s, 30.6 to 68.0 tok/s; a 2,060-token text reached 70.9 tok/s. A 10,796-token 256K prompt went from 293s to 194s, 55.6 tok/s. The common 11K-token prefix lives in a 16K-token GPU KV region of about 320MiB; later tokens use the hybrid host gather.

**4. Cache and streaming bugs wasted minutes.** Snapshot saves were rejected whenever free RAM fell below a fixed threshold, so every turn re-prefilled the 11K system prompt. Snapshots now trim pageable pages, keep one copy, and persist system prefixes to disk. A repeated prompt needs 0.02s prefill and reports cached_tokens=489; a new message under the same system prefix prefills 20 tokens in 0.5 to 0.8s. The old API also buffered the whole SSE response, so one runaway 32,000-token generation sent no bytes for 21 minutes. Streaming is now token-by-token, with a per-token CANCEL check, repetition detection, and cancellation on disconnect. Fixing a budget that starved layers 17 to 39 raised a diverse 2,060-token prompt to 45.6% hot-cache hit.

[FIGURE 2: Prefill iteration ladder]

## Same machine, same model, same 256K context

[FIGURE 3: Decode speed on identical hardware, model, prompt, and 256K context]

Greedy decoding, same 5-token France prompt, same UD-Q4_K_M GGUF, same RTX 2060 6GB. FP16 KV unless marked lossy.

| Engine and KV mode | tok/s | ms/token | Notes |
|---|---:|---:|---|
| This engine, full hot cache, cold preload | 39.7 to 40.7 | 24.6 to 25.2 | 80.5% hit |
| This engine, no hot cache, cold preload | 21.88 | 45.7 | 7.5 to 7.9ms CPU MoE |
| This engine, no hot cache, no preload | 18.24 | 54.8 | 39.4ms CPU MoE |
| llama.cpp b13132, FP16 KV offload | 7.45 to 8.15 | 122.7 to 134.2 | 4.9 to 5.4x slower |
| llama.cpp b13132, q8_0 KV, lossy | 9.76 | 102.5 | accuracy loss |
| llama.cpp b13132, q4_0 KV, lossy | 10.71 | 93.3 | output branches shift |
| llama.cpp b13132, -nkvo, FP16 KV host | 1.71 | 583.6 | scales with context |

## What I would tell the next builder

- Start with a placement budget, not a kernel. Write down KV, indexer, expert, and workspace bytes before coding. On a 6GB card one wrong placement costs more than any micro-optimization.
- Keep exact KV for 256K. A 20 to 30% lossy KV gain is not worth changed answers when a better memory path exists.
- Profile hit rate and CPU calls on your real prompt. A profile tuned on one prompt hit 80.5%; an unrelated 10K prompt hit about 5% until adaptive replacement.
- Fix prefill before blaming the model. Agent first-token latency is mostly prefill and cache misses, not decode.
- Make streaming real and cancellable. A buffered SSE connection looks dead, and a runaway generation can occupy the engine for 20 minutes.

This engine supports one model family and one tuned 256K layout, which is why it holds 40 tok/s on a 6GB laptop GPU. For me the trade is worth it: the model stays local, the context stays at 256K, and KV stays exact.