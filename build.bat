@echo off
setlocal ENABLEDELAYEDEXPANSION
cd /d "%~dp0"

echo ==============================================
echo   Building VMP (Visualized Music Player) EXE
echo ==============================================

set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [INFO] Virtual environment not found. Creating .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv. Make sure Python is in PATH.
        goto :fail
    )
)

echo [INFO] Checking required packages...
"%PY%" -c "import pygame, numpy, mutagen, miniaudio" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing application dependencies...
    "%PY%" -m pip install pygame numpy mutagen miniaudio
    if errorlevel 1 (
        echo [ERROR] Failed to install application dependencies.
        goto :fail
    )
)

"%PY%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] PyInstaller not found in .venv. Installing...
    "%PY%" -m pip install pyinstaller
    if errorlevel 1 (
        echo [ERROR] Failed to install PyInstaller.
        goto :fail
    )
)

echo [INFO] Cleaning old build artifacts...
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
if exist "vmp.spec" del /f /q "vmp.spec"

set "ADD_DATA="
if exist "vmp.ttf" set "ADD_DATA=!ADD_DATA! --add-data vmp.ttf;."
if exist "vmp.png" set "ADD_DATA=!ADD_DATA! --add-data vmp.png;."

echo [INFO] Building dist\vmp.exe...
"%PY%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --name vmp ^
    --onefile ^
    --windowed ^
    --collect-all pygame ^
    --collect-all miniaudio ^
    --exclude-module pygame.tests ^
    --exclude-module pygame.examples ^
    --exclude-module tkinter ^
    !ADD_DATA! ^
    vmp.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    goto :fail
)

if not exist "dist\vmp.exe" (
    echo [ERROR] Build finished, but dist\vmp.exe was not found.
    goto :fail
)

echo.
echo [OK] Build succeeded: %CD%\dist\vmp.exe
if /i "%~1" neq "--no-pause" pause
exit /b 0

:fail
echo.
echo [FAILED] Build aborted.
if /i "%~1" neq "--no-pause" pause
exit /b 1
