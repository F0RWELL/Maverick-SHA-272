@echo off
setlocal

cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
  py -3 install.py
) else (
  python install.py
)
if errorlevel 1 (
  echo Install failed. Install Python 3.11+ from python.org and enable Add Python to PATH.
  pause
  exit /b 1
)
pause
