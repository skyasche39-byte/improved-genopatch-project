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

rem This launcher previously skipped dependency installation, so a clean install
rem failed immediately when importing torch, NumPy, or SciPy.
echo Checking and installing project dependencies...
"%PYTHON%" %PYARGS% -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Dependency installation failed. Check your internet connection and Python/pip setup.
    pause
    exit /b 1
)

rem Double-clicking opens a small menu. Command-line arguments are forwarded unchanged.
if not "%~1"=="" goto run_command

:menu
cls
echo === Genopatch PyTorch audio pipeline ===
echo.
echo 1. Train / refresh the PyTorch model
echo 2. Match a WAV file
echo 3. Exit
echo.
set "CHOICE="
set /p "CHOICE=Choose 1, 2, or 3: "
if "%CHOICE%"=="1" goto train
if "%CHOICE%"=="2" goto match
if "%CHOICE%"=="3" exit /b 0
echo Please enter 1, 2, or 3.
pause
goto menu

:train
echo.
echo Training the starter model. This may take a while, especially on CPU.
"%PYTHON%" %PYARGS% "%~dp0torch_audio_pipeline.py" train --synthetic-examples 64 --epochs 10 --device auto
goto finish

:match
echo.
set "INPUT="
set /p "INPUT=Enter the full path to a WAV file (you can drag it here): "
set "INPUT=%INPUT:"=%"
if not defined INPUT (
    echo No input file was entered.
    pause
    goto menu
)
if not exist "%INPUT%" (
    echo File not found: "%INPUT%"
    pause
    goto menu
)
"%PYTHON%" %PYARGS% "%~dp0torch_audio_pipeline.py" match "%INPUT%" --device auto
goto finish

:run_command
"%PYTHON%" %PYARGS% "%~dp0torch_audio_pipeline.py" %*

:finish
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo PyTorch pipeline exited with code %ERR%.
    pause
    exit /b %ERR%
)
echo.
echo Finished successfully.
pause
exit /b 0
