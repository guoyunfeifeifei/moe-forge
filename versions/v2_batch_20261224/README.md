# v2_batch_20261224

Batch-prefill Qwen4-35B-A3B engine snapshot.

- Source: `engine_qwen4_batch.cpp`, `gpu_qwen4_batch.cu`, `gpu_qwen4_batch.h`
- API: `qwen4_api.py`
- Build script: `build_qwen4_batch.cmd`
- Build output (not checked in): `build/moe-forge-qwen4-batch.exe`

Includes batched prefill, hybrid GPU KV prefix, batched QSA attention, adaptive hot cache, persistent system-prefix snapshots, and incremental SSE streaming. Executables are not checked in.
