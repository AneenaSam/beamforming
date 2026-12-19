@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "RUN_DIR=%PROJECT_DIR%.gpu-dashboard"
set "WSL_RUN_DIR=/mnt/c/Users/Aneena/OneDrive/Desktop/beamforming/.gpu-dashboard"

if not exist "%RUN_DIR%\data" mkdir "%RUN_DIR%\data"
if not exist "%RUN_DIR%\docs" mkdir "%RUN_DIR%\docs"

set "BEAMFORMING_COMMAND=["wsl.exe","-d","Ubuntu-24.04","--cd","%WSL_RUN_DIR%","--exec","env","PATH=/home/aneena/.local/adaptivecpp/bin:/usr/local/cuda-13.3/bin:/usr/bin:/bin","LD_LIBRARY_PATH=/home/aneena/.local/adaptivecpp/lib:/home/aneena/.local/adaptivecpp/lib64:/home/aneena/llvm-acpp-build/lib:/usr/local/cuda-13.3/lib64:/usr/lib/wsl/lib","ACPP_TARGETS=cuda:sm_89","/home/aneena/beamforming-acpp-build/beamforming_app"]"
set "MPLBACKEND=TkAgg"

pushd "%RUN_DIR%"
"%PROJECT_DIR%.venv\Scripts\python.exe" "%PROJECT_DIR%visualization\animated_wavefronts.py"
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
