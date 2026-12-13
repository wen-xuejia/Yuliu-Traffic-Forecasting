@echo off
setlocal
pushd "%~dp0.."
set "YULIU_PY=%~dp0.venv-gpu\Scripts\python.exe"
if not exist "%YULIU_PY%" goto cpu
"%YULIU_PY%" -B -c "import torch, numpy" >nul 2>&1
if not errorlevel 1 goto ready
:cpu
set "YULIU_PY=%CD%\.venv\Scripts\python.exe"
:ready
"%YULIU_PY%" -B "%~dp0launch.py" --open
if errorlevel 1 pause
popd

