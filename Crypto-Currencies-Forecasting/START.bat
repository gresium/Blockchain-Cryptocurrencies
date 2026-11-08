@echo off
title Crypto Forecasting App
set "LOG=%TEMP%\crypto-forecasting-app.log"
echo.
echo  ==================================================
echo    Welcome to Crypto Forecasting App
echo  ==================================================
echo.
echo  The first run can take a few minutes.
echo  Please keep this window open.
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  Python was not found. Install it from https://python.org
    echo.
    pause
    exit /b 1
)
echo  [####----------------]  20%%  Python found

echo                                Installing dependencies...
python -m pip install -r requirements.txt --quiet --disable-pip-version-check >"%LOG%" 2>&1
if %errorlevel% neq 0 goto failed
echo  [########------------]  40%%  Dependencies ready

echo                                Downloading market data...
python -m src.download_data >"%LOG%" 2>&1
if %errorlevel% neq 0 goto failed
echo  [############--------]  60%%  Market data downloaded

echo                                Running the forecasts...
python -m src.research >"%LOG%" 2>&1
if %errorlevel% neq 0 goto failed
echo  [################----]  80%%  Forecasts complete

if not exist results\report.html goto failed
echo  [####################] 100%%  Report ready
echo.
echo  Opening your report in the browser...
start "" results\report.html
echo.
pause
exit /b 0

:failed
echo.
echo  Something went wrong, so no report was opened. Details:
echo.
type "%LOG%"
echo.
pause
exit /b 1
