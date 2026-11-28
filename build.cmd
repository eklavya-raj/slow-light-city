@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist obj mkdir obj
cl /nologo /utf-8 /O2 /EHsc /std:c++17 /W3 /MT src\main.cpp /Fe:lightspeed.exe /Fo:obj\ || exit /b 1
