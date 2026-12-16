@echo off
REM Samyoga - installs what is missing, then starts the app.
setlocal
cd /d "%~dp0"

set PY=python
where python >nul 2>&1 || set PY=py

echo Checking packages...
%PY% -m pip install --quiet --disable-pip-version-check fastapi uvicorn
if errorlevel 1 (
  echo.
  echo Could not install fastapi and uvicorn. Is Python on your PATH?
  pause
  exit /b 1
)

echo.
echo Starting Samyoga at http://127.0.0.1:8000
echo The first prediction takes about 45 seconds while ESM-2 loads.
echo Press Ctrl+C in this window to stop.
echo.
start "" http://127.0.0.1:8000
%PY% api\serve.py
pause
