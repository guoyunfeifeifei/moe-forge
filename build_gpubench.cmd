@echo off
if defined VCToolsInstallDir goto :vc_ok
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
:vc_ok
if not defined NVCC set NVCC=nvcc
"%NVCC%" -O3 -std=c++17 -arch=sm_75 -Xcompiler "/O2 /EHsc" -Isrc src\gpu.cu src\gpu_bench.cu -o build\gpu_bench.exe
if errorlevel 1 exit /b 1
build\gpu_bench.exe
