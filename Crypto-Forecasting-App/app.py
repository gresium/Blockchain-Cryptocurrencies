"""One-click entry point for the standalone Windows build.

Build from this folder with:
    pyinstaller --noconfirm --onefile --console --name Crypto-Forecasting-App
        --add-data "config.json;." --add-data "events.csv;."
        --collect-all curl_cffi --collect-all yfinance --collect-data certifi app.py
"""
import argparse
import contextlib
import os
from pathlib import Path
import sys
import traceback


BUNDLE = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
WORK = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Crypto-Forecasting-App'
LOG = WORK / 'last-run.log'


def progress(percent, message):
    filled = percent // 5
    print(f" [{'#' * filled}{'-' * (20 - filled)}] {percent:3d}%  {message}", flush=True)


def working(message):
    print(' ' * 31 + message, flush=True)


def logged(function):
    """Keep the console clean; a failure shows this log to the user."""
    with LOG.open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            function()


def download():
    import download_data
    sys.argv = ['download_data', '--config', str(BUNDLE / 'config.json'),
                '--data', str(WORK / 'data')]
    download_data.main()


def forecast():
    import research
    research.run(argparse.Namespace(
        config=str(BUNDLE / 'config.json'), data=str(WORK / 'data'),
        events=str(BUNDLE / 'events.csv'), output=str(WORK / 'results'),
        exploratory_macro=False, synthetic_test_data=False))


def run():
    print()
    print(' ' + '=' * 50)
    print('   Welcome to Crypto Forecasting App')
    print(' ' + '=' * 50)
    print()
    print(' The first run can take a few minutes.')
    print(' Please keep this window open.')
    print()
    WORK.mkdir(parents=True, exist_ok=True)
    progress(20, 'Ready')
    working('Downloading market data...')
    logged(download)
    progress(60, 'Market data downloaded')
    working('Running the forecasts...')
    logged(forecast)
    progress(80, 'Forecasts complete')
    report = WORK / 'results' / 'report.html'
    if not report.exists():
        raise RuntimeError(f'The report was not created: {report}')
    progress(100, 'Report ready')
    print()
    print(' Opening your report in the browser...')
    print(f' Saved at: {report}')
    os.startfile(report)


def main():
    code = 0
    try:
        run()
    except (Exception, SystemExit) as exc:
        code = 1
        print()
        print(' Something went wrong, so no report was opened. Details:')
        print()
        if LOG.exists():
            print(LOG.read_text(encoding='utf-8', errors='replace'))
        if isinstance(exc, SystemExit):
            print(exc)
        else:
            traceback.print_exc(file=sys.stdout)
    print()
    try:
        input(' Press Enter to close this window...')
    except EOFError:
        pass
    sys.exit(code)


if __name__ == '__main__':
    main()
