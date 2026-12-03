@echo off
setlocal
cd /d "%~dp0"

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Package setup failed.
    pause
    exit /b 1
)

"%PY%" "%~dp0run_longform.py"
exit /b %errorlevel%
