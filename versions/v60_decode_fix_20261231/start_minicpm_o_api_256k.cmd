@echo off
setlocal
cd /d F:\AICoding\Rust\x\moe-forge
python -X utf8 tools\minicpm_o_api.py --ctx 262144 --port 8092 --prefill-batch 512 --no-preload
