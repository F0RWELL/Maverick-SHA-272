@echo off
setlocal

cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
  py -3 run.py %*
) else (
  python run.py %*
)
if errorlevel 1 (
  echo Run failed. Try install_windows.bat first.
  pause
  exit /b 1
)
