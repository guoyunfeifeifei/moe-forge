# Qwen4 engine design notes

## Target

- Model: Qwen4-35B-A3B UD-Q4_K_M GGUF, about 33GB, 40 trunk layers (MTP layer not used).
- Main trunk: 30 GatedDeltaNet layers with recurrent state, 10 QSA sparse full-attention layers with 16 query heads and 2 KV heads at dimension 256, partial RoPE over 64 dimensions.
- Other pieces: 4-stream Hyper-Connections with low-rank 256 projections, layer-1 PLE 3-gram Engram table (10.73GiB IQ4_NL, mmap), 256 routed experts with top-8 sigmoid routing plus shared 512 expert, Q8_0 lm_head.
- Mixed expert quantization by layer: L0-7 IQ4_XS + Q5_K, L8-31 Q4_K + Q5_K, L32-39 Q5_K + Q6_K.

## Memory layout

At 256K context the engine places 5GiB of exact FP16 K/V for the 10 full-attention layers in host pinned mapped memory. Pooled indexer keys (320MiB) stay in VRAM. The 6GB card keeps an 818-slot hot-expert cache (1,528MiB, raw GGUF bytes) plus dense Q8_0 projections, router, shared expert, and workspace. Host RAM preloads about 11.1GiB of frequency-ranked cold experts; the rest of the GGUF stays file-mapped. The batched build also reserves a 16K-token GPU KV prefix (about 320MiB) and trades roughly 176 hot slots for faster common long prompts.

## Execution paths

- **Decode**: per-layer CUDA Graphs with a GPU wait flag. The host selects top-8 experts, launches hot GPU experts and CPU cold experts in parallel, and combines the FFN result through a fused shared-gate + HC combine + RMSNorm kernel. Attention dense projections use int8 Q8_0 weights; lm_head is Q8_0.
- **CPU experts**: hand-written NASM AVX2/FMA GEMV kernels in `src/kernels.asm` supporting Q4_K, Q5_K, Q6_K, and IQ4_XS against Q8_K activations, including multi-token variants for batched prefill. Workers scale by core count and priority.
- **Prefill**: tokens are processed layer by layer in chunks of 64 or 128. Large dense projections use tiled batch GPU GEMM. HC, PLE, GDN convolution/recurrence, router, shared expert, MoE output, and attention have batch kernels. CPU experts are grouped by expert and reuse each weight load across up to four tokens.
- **QSA during prefill**: selected indexer groups are scored and top-k selected with radix selection. For tokens inside the GPU KV prefix, sparse attention runs as a batched grid (16 heads x T tokens). Beyond the prefix, a hybrid gather kernel copies each selected KV row across PCIe once into a compact 4MiB staging buffer.
- **Host KV**: each selected row crosses PCIe once (about 40MB per token across 10 layers instead of 320MB), K rows are shared by 8 query heads, and indexer keys are 4x pooled.

## Hot cache and prefix snapshots

A frequency profile chooses 818 candidate experts for VRAM. During batched prefill, runtime counts adapt the cache per layer (up to four promotions per layer per chunk) so prompts that do not match the static profile still converge. Cold experts are preloaded into host RAM in rank order.

The API uses two snapshot classes: a system/tool-prefix snapshot keyed by its token hash, and the previous full prompt snapshot. Snapshots contain recurrent states, GDN conv state, PLE conv state, hybrid KV state, indexer pooled/raw state, token history, and last-token head state. They are saved in memory and system prefixes persist to disk. A request reuses the longest matching snapshot, so repeated prompts prefill zero tokens and new user messages under the same system prefix prefill only the new tokens.

## API

`tools/qwen4_api.py` implements the Qwen4 chat template, BPE tokenization from GGUF vocab, OpenAI-compatible `/v1/chat/completions` and `/v1/completions`, true incremental SSE streaming, tool call parsing, `role=tool` continuation, per-token cancellation, and a repetition guard.
