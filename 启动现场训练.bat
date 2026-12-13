@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
set "PROJECT_PY=.venv\Scripts\python.exe"
set "GPU_PY=现场实验\.venv-gpu\Scripts\python.exe"
if exist "%GPU_PY%" (
    "%GPU_PY%" -B -c "import torch, numpy" >nul 2>&1
    if not errorlevel 1 goto launch
)

if not exist "%PROJECT_PY%" (
    py -3.13 -m venv .venv
    if errorlevel 1 python -m venv .venv
    if errorlevel 1 goto error
)

"%PROJECT_PY%" -c "import numpy, torch" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies. This requires Internet access on first setup.
    "%PROJECT_PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)

:launch
call "现场实验\启动实验工作区.bat"
if errorlevel 1 goto error
exit /b 0

:error
echo Could not open the workspace. Check Python 3.13 and port 8766.
pause
exit /b 1
