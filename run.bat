@echo off
setlocal
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b %errorlevel%
cmake --build build --parallel
if errorlevel 1 exit /b %errorlevel%
ctest --test-dir build --output-on-failure
if errorlevel 1 exit /b %errorlevel%
build\sycl_uca.exe --mode cpu --sensors-per-ring 72 --rings 7
