@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo ERROR: venv not found at: %~dp0venv
    echo Create it with Python 3.10.11:
    echo   py -3.10.11 -m venv venv
    echo   venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

"%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info[:3]==(3,10,11) else 1)" 2>nul
if errorlevel 1 (
    echo ERROR: venv Python must be 3.10.11
    echo Recreate: py -3.10.11 -m venv venv
    pause
    exit /b 1
)

echo ========================================
echo Dementia Classification - Web App
echo Python: 
"%VENV_PY%" -c "import sys; print(' ', sys.version.split()[0], sys.executable)"
echo ========================================
echo.
echo Starting Flask at http://127.0.0.1:5000
echo Press Ctrl+C to stop the server.
echo.

rem Quieter TensorFlow INFO logs (optional)
set TF_CPP_MIN_LOG_LEVEL=2

"%VENV_PY%" app.py
set "exitcode=%ERRORLEVEL%"
if not "%exitcode%"=="0" echo.
if not "%exitcode%"=="0" echo App exited with code %exitcode%.
pause
exit /b %exitcode%
