@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Prefer known project installs, then the Windows Python launcher, then PATH.
set "PYTHON=%USERPROFILE%\Desktop\Python\python.exe"
set "PYARGS="
if exist "%PYTHON%" goto python_found
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%PYTHON%" goto python_found
where py >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=py"
    set "PYARGS=-3"
    goto python_found
)
where python >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=python"
    goto python_found
)

echo Python 3 was not found. Install Python 3.10 or newer and enable the Python launcher or add Python to PATH.
pause
exit /b 1

:python_found
"%PYTHON%" %PYARGS% --version
if errorlevel 1 (
    echo Could not start Python. Check the Python installation selected above.
    pause
    exit /b 1
)

echo Checking and installing project dependencies...
"%PYTHON%" %PYARGS% -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Dependency installation failed. Check your internet connection and Python/pip setup.
    pause
    exit /b 1
)

rem No arguments opens the PyTorch desktop UI. Explicit train/match commands stay CLI.
if not "%~1"=="" goto run_command
"%PYTHON%" %PYARGS% "%~dp0torch_pipeline_ui.py"
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo PyTorch UI exited with code %ERR%.
    pause
)
exit /b %ERR%

:run_command
"%PYTHON%" %PYARGS% "%~dp0torch_audio_pipeline.py" %*
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo PyTorch pipeline exited with code %ERR%.
    pause
    exit /b %ERR%
)
echo.
echo Finished successfully.
pause
exit /b 0
