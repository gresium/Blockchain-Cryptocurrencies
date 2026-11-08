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
echo Launching...
python research.py

if exist preview.html (
    start preview.html
)
pause
