@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
python "%~dp0tools\qwen4_api.py" --engine "%~dp0build\moe-forge-qwen4.exe" --ctx 262144 --host 127.0.0.1 --port 8080 %*
if errorlevel 1 pause
