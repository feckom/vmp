@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -c "import pygame, numpy, mutagen, miniaudio" >nul 2>&1
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install pygame numpy mutagen miniaudio
".venv\Scripts\python.exe" vmp.py --debug --music-dir "music" --backgrounds "backgrounds" %*
