@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
python "%~dp0tools\minicpm_o_api.py" --ctx 262144 --port 8092 --prefill-batch 512 --no-preload %*
if errorlevel 1 pause
