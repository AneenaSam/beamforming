@echo off
setlocal
set "PROJECT_DIR=%~dp0"
wsl.exe -d Ubuntu-24.04 --exec test -x /home/aneena/beamforming-cuda-implement-build/sycl_uca
if not errorlevel 1 (
    set "SYCL_UCA_COMMAND=["wsl.exe","-d","Ubuntu-24.04","--cd","/mnt/c/Users/Aneena/OneDrive/Desktop/beamforming","--exec","env","ACPP_CUDA_PATH=/usr/local/cuda-12.8","PATH=/home/aneena/.local/adaptivecpp/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin","LD_LIBRARY_PATH=/home/aneena/.local/adaptivecpp/lib:/home/aneena/.local/adaptivecpp/lib64:/home/aneena/llvm-acpp-build/lib:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib","ACPP_TARGETS=cuda:sm_89","/home/aneena/beamforming-cuda-implement-build/sycl_uca"]"
)
pushd "%PROJECT_DIR%"
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
