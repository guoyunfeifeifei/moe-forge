@echo off
setlocal
if defined VCToolsInstallDir goto :vc_ok
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
:vc_ok
if not defined NASM set NASM=nasm
if not exist build mkdir build
"%NASM%" -f win64 -o build\kernels.obj src\kernels.asm
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++17 /utf-8 /Isrc src\kernel_test.cpp src\quant_ref.cpp build\kernels.obj /Fe:build\kernel_test.exe /Fo:build\
if errorlevel 1 exit /b 1
build\kernel_test.exe
