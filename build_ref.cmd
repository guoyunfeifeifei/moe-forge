@echo off
if defined VCToolsInstallDir goto :vc_ok
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
:vc_ok
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++17 /utf-8 /Isrc src\ref_check.cpp src\gguf.cpp src\quant_ref.cpp build\kernels.obj /Fe:build\ref_check.exe /Fo:build\
if errorlevel 1 exit /b 1
build\ref_check.exe %*
