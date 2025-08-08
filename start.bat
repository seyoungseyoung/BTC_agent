@echo off
echo Starting BTC Agent Trading System...
echo.

REM Check Python installation
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    exit /b 1
)

REM Check Redis
echo Checking Redis connection...
redis-cli ping >nul 2>&1
if errorlevel 1 (
    echo Warning: Redis server not responding. Starting Redis...
    start redis-server
    timeout /t 2 >nul
)

REM Activate virtual environment if it exists
if exist .venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) else if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)

REM Install dependencies if needed
echo Checking dependencies...
pip show redis >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

REM Run the trading system
echo.
echo Starting BTC Agent in daemon mode...
echo Press Ctrl+C to stop
echo.

python run_daemon.py --mode daemon

pause