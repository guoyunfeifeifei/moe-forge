@echo off
setlocal
if defined VCToolsInstallDir goto :vc_ok
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
:vc_ok
if not defined NASM set NASM=nasm
if not defined NVCC set NVCC=nvcc
if not exist build mkdir build
"%NASM%" -f win64 -o build\kernels.obj src\kernels.asm
if errorlevel 1 exit /b 1
"%NVCC%" -O3 -std=c++20 -arch=sm_75 -Xcompiler "/O2 /EHsc /W3 /utf-8 /arch:AVX2" -Isrc src\gpu.cu src\gpu_qwen4.cu src\gpu_qwen4_batch.cu src\gguf.cpp src\quant_ref.cpp src\cpu_moe_batch.cpp src\engine_qwen4_batch.cpp src\dflash2_draft.cpp src\dflash_selector.cpp build\kernels.obj psapi.lib -o build\moe-forge-qwen4-batch.exe
if errorlevel 1 exit /b 1
echo BUILD OK: build\moe-forge-qwen4-batch.exe
