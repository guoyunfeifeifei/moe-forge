# moe-forge (Qwen4)

A self-written C++/CUDA/x86-64 NASM local inference engine for **Qwen4-35B-A3B UD-Q4_K_M** on a 6GB laptop GPU with 256K context and exact FP16 KV. No llama.cpp or vLLM runtime is used. Python handles BPE tokenization and the OpenAI-compatible API only.

- Benchmark and build write-up with figures: [x-article/article.md](x-article/article.md)
- Detailed measured iteration log: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- Architecture and kernel design notes: [docs/DESIGN.md](docs/DESIGN.md)

## Highlights

- Self-written engine: C++ host runtime, CUDA kernels, and hand-written AVX2/FMA x86-64 NASM expert kernels (`src/kernels.asm`) for Q4_K, Q5_K, Q6_K, and IQ4_XS against Q8_K activations.
- Qwen4 architecture: 30 GatedDeltaNet linear-attention layers, 10 QSA sparse full-attention layers, Hyper-Connections, PLE 3-gram Engram table, 256 routed experts (top-8) plus shared 512 expert, 248,320 vocabulary Q8_0 lm_head.
- 256K context in a 6GB VRAM budget: 5GiB exact FP16 KV in pinned mapped host memory, 320MiB pooled indexer keys in VRAM, and an 818-slot raw-GGUF GPU hot-expert cache (1,528MiB).
- Batched prefill (chunks of 64 or 128 tokens), tiled batch GPU GEMM, batch HC/PLE/GDN/QSA kernels, batched sparse attention, and a 16K-token GPU KV prefix for common long prompts.
- Runtime adaptive hot-expert cache, frequency-ranked cold-expert preload, OpenAI-compatible API with true incremental SSE streaming, tool calls, per-token cancellation, repetition guard, and persistent prefix snapshots.

## Model and profiles

Place the two model shards in `models/` or set `QWEN4_MODEL` to the first shard path. The engine finds shard 2 next to it.

```text
models/
  Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
```

Small frequency tables for the hot and cold expert caches are kept in `build/`:

- `build/hot_profile_qwen4.txt` (952-slot profile)
- `build/hot_profile_qwen4_256k.txt` (818-slot / hybrid-build profile)
- `build/cold_profile_qwen4_256k.txt` (cold expert preload ranking)

Model weights are not included in this repository.

## Build on Windows

Prerequisites: Visual Studio C++ build tools, NVIDIA CUDA Toolkit with `nvcc` (SM 7.5 target in the scripts), NASM, Python 3 standard library only.

The build scripts use installed tools from `PATH` by default. Override `NVCC`, `NASM`, or `VCToolsInstallDir` if needed.

```cmd
build_qwen4_batch.cmd      :: batched prefill engine -> build\moe-forge-qwen4-batch.exe
build_qwen4.cmd            :: preserved single-token engine -> build\moe-forge-qwen4.exe
build_test.cmd             :: CPU kernel self-test
```

```cmd
build\moe-forge-qwen4-batch.exe --model <first-shard.gguf> --tokens "760 6511 314 9338 369" --gen 32 --ctx 512 --prefill-batch 64 --hot-load build\hot_profile_qwen4.txt
```

## OpenAI-compatible API

```cmd
start_qwen4_api_256k.cmd
```

or directly:

```powershell
python tools\qwen4_api.py --ctx 262144 --host 127.0.0.1 --port 8080
```

- Default engine: `build\moe-forge-qwen4-batch.exe` (falls back to `build\moe-forge-qwen4.exe` if absent).
- Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.
- Supports `stream` SSE, `tools` / `tool_calls`, `role=tool` follow-up, and `usage.prompt_tokens_details.cached_tokens`.
- Prefix snapshots persist to disk (default `./qwen4_snapshots`; override with `--snapshot-dir`). Set `--no-snapshot-disk` to disable disk persistence.
- `--prefill-batch` controls batch size (default 128 for the API). `--gpu-kv-prefix` controls the 256K GPU KV prefix (default 16384 tokens; 0 disables).

## Measured decode speed (256K, same machine and model)

Greedy, France prompt, Qwen4-35B-A3B UD-Q4_K_M, Ryzen 7 4800H + RTX 2060 6GB Laptop + 32GB DDR4-3200. Exact FP16 KV unless marked lossy.

| Engine / KV mode | tok/s | ms/token |
|---|---:|---:|
| This engine, hot cache + cold preload | 39.7 to 40.7 | 24.6 to 25.2 |
| This engine, no hot cache, cold preload | 21.88 | 45.7 |
| This engine, no hot cache, no preload | 18.24 | 54.8 |
| llama.cpp b13132, FP16 KV offload | 7.45 to 8.15 | 122.7 to 134.2 |
| llama.cpp b13132, q8_0 KV (lossy) | 9.76 | 102.5 |
| llama.cpp b13132, q4_0 KV (lossy) | 10.71 | 93.3 |
| llama.cpp b13132, -nkvo (FP16 KV on host) | 1.71 | 583.6 |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and the illustrated [x-article/article.md](x-article/article.md) for prefill measurements, pitfalls, and iteration data.

## Repository layout

```text
src/                    engine, CUDA kernels, NASM kernels, GGUF/quantization code
tools/                  OpenAI API / tokenizer frontend and text frontend
build/                  small hot/cold profile tables (no weights)
docs/                   Qwen4 benchmarks and design notes
versions/v1_single_20261224/   preserved single-token version source and API
versions/v2_batch_20261224/    preserved batch version source and API
x-article/              English build/benchmark write-up, cover, and figures
```

## Versions

- `versions/v1_single_20261224/` preserves the single-token Qwen4 engine source, API, and build script.
- `versions/v2_batch_20261224/` preserves the batched-prefill engine source, API, and build scripts.
- Executables are not checked in; build them with the scripts above.
