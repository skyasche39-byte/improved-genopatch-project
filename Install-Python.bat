@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Keep the window open for setup troubleshooting.
if /I not "%~1"=="KEEPOPEN" (
    cmd /k "%~f0" KEEPOPEN
    exit /b
)

cd /d "%~dp0"
title Install Genopatch

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

set "REQ=%~dp0requirements.txt"
set "LOG=%~dp0PythonInstallLog.txt"
echo === Genopatch setup === > "%LOG%"
echo Using: %PY% >> "%LOG%"

"%PY%" --version
if errorlevel 1 (
    echo Python was not found. Run Install-Python.bat or install Python 3.12 first.
    echo Python was not found.>>"%LOG%"
    pause
    exit /b 1
)

"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r "%REQ%"
set "ERR=!errorlevel!"
if not "!ERR!"=="0" (
    echo.
    echo Requirements could not be installed.
    echo If PyTorch GPU support is needed, install a matching CUDA or MPS build first.
    echo See PYTORCH_PIPELINE.md for optional GPU setup.
    echo pip install exit code: !ERR!>>"%LOG%"
    pause
    exit /b !ERR!
)

"%PY%" -c "import numpy, scipy, pygame, torch; print('Python dependencies OK'); print('PyTorch', torch.__version__); print('Device:', 'cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu'))"
echo.
echo Setup complete. You can now use Run-Genopatch.bat, Import-Training-Audio.bat,
echo or Run-PyTorch-Pipeline.bat.
pause
endlocal
