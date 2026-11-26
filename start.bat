@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo Starting July Backtester...
echo ============================================================

:: Check if virtual environment exists, otherwise use system python
if exist "venv\Scripts\python.exe" (
    set "PYTHON_CMD=venv\Scripts\python.exe"
) else (
    set "PYTHON_CMD=python"
)

:: Run the backtesting engine (forwarding any CLI arguments passed)
"%PYTHON_CMD%" main.py %*

echo.
echo ============================================================
echo Execution finished.
echo ============================================================
pause
