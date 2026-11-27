@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and install agent/requirements.txt first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m agent.eval_search --live --calibrate
set "LAB4_EXIT=%ERRORLEVEL%"
pause
exit /b %LAB4_EXIT%
