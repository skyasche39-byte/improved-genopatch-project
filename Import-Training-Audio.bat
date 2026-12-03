@echo off
setlocal
cd /d "%~dp0"

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Could not install the required packages. Check your Python installation.
    pause
    exit /b 1
)
"%PY%" "%~dp0training_audio_importer.py"
if errorlevel 1 (
    echo The audio importer closed with an error.
    pause
)
endlocal
