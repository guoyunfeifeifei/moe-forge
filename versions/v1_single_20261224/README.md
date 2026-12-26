# v1_single_20261224

Preserved single-token Qwen4-35B-A3B engine snapshot.

- Source: `engine_qwen4.cpp`, `gpu_qwen4.cu`, `gpu_qwen4.h`
- API: `qwen4_api.py`
- Build script: `build_qwen4.cmd`
- Build output (not checked in): `build/moe-forge-qwen4.exe`

This version processes one token per forward pass and keeps the original prefix snapshot protocol and hot-expert cache. Use it as a baseline or fallback via `--engine build/moe-forge-qwen4.exe`.
