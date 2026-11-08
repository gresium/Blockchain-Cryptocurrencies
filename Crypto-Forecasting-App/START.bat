@echo off
echo === Crypto Research Portfolio Forecaster ===
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python not found. Install it from https://python.org
    pause
    exit
)

echo Installing dependencies...
pip install -r requirements.txt --quiet

echo.
echo Downloading market data...
python download_data.py
if %errorlevel% neq 0 (
    echo.
    echo Download failed. No report was opened.
    pause
    exit /b 1
)

echo.
echo Launching...
python research.py
if %errorlevel% neq 0 (
    echo.
    echo Research run failed. No report was opened.
    pause
    exit /b 1
)

if exist results\report.html (
    start "" results\report.html
)
pause
