"""One-click entry point for the standalone Windows and macOS builds.

The build commands live in .github/workflows/release-builds.yml.
"""
import argparse
import contextlib
import os
from pathlib import Path
import subprocess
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


def open_file(path):
    if sys.platform == 'win32':
        os.startfile(path)
    else:
        subprocess.run(['open', str(path)], check=False)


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


def check():
    """Confirm a build contains its code and data, without using the network."""
    import charts, curl_cffi, download_data, pandas, research, yfinance  # noqa: F401,E401
    for name in ('config.json', 'events.csv'):
        (BUNDLE / name).read_text(encoding='utf-8')


def run():
    print()
    print(' ' + '=' * 50)
    print('   Welcome to Crypto Forecasting App')
    print(' ' + '=' * 50)
    print()
    print(' The first run can take a few minutes.')
    print(' Please keep this window open.')
    print()
    if sys.platform == 'darwin' and sys.stdout is None:
        subprocess.run(['osascript', '-e', 'display notification "Building your report. '
                        'This can take a few minutes." with title "Crypto Forecasting App"'],
                       check=False)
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
    open_file(report)


def main():
    if '--check' in sys.argv:
        check()
        return
    code = 0
    try:
        run()
    except (Exception, SystemExit) as exc:
        code = 1
        details = str(exc) if isinstance(exc, SystemExit) else traceback.format_exc()
        if sys.stdout is None:  # The macOS app has no console, so show the log instead.
            with LOG.open('a', encoding='utf-8') as log:
                log.write('\n' + details + '\n')
            open_file(LOG)
            sys.exit(code)
        print()
        print(' Something went wrong, so no report was opened. Details:')
        print()
        if LOG.exists():
            print(LOG.read_text(encoding='utf-8', errors='replace'))
        print(details)
    print()
    if sys.stdout is not None:
        try:
            input(' Press Enter to close this window...')
        except EOFError:
            pass
    sys.exit(code)


if __name__ == '__main__':
    main()
