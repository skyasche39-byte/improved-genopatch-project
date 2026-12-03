@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

rem Double-clicking the batch file opens a simple menu instead of invoking argparse
rem without its required train/match command.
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
"%PY%" "%~dp0torch_audio_pipeline.py" train --synthetic-examples 64 --epochs 10 --device auto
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
"%PY%" "%~dp0torch_audio_pipeline.py" match "%INPUT%" --device auto
goto finish

:run_command
"%PY%" "%~dp0torch_audio_pipeline.py" %*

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
