"""Desktop entry point for the standalone Windows and macOS builds.

The build commands live in .github/workflows/release-builds.yml. PyWebView is
installed there rather than in requirements.txt, because START.bat uses the browser.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


TITLE = 'Crypto Forecasting App'
BUNDLE = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
WORK = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Crypto-Forecasting-App'
LOG = WORK / 'last-run.log'

LOADING = r'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Crypto Forecasting App</title><style>
html{color-scheme:dark;scrollbar-color:#333 #000}html,body{height:100%;margin:0;background:#000;color:#d1d4dc;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
body{display:flex;align-items:center;justify-content:center;padding:24px;box-sizing:border-box}
#box{width:100%;max-width:520px}h1{color:#fff;font-size:26px;font-weight:600;margin:0 0 6px}p{color:#868993;margin:0 0 24px}
#track{height:6px;background:#1c1c1c;border-radius:3px;overflow:hidden}#bar{height:100%;width:0;background:#2962ff;transition:width .4s ease}
#status{display:flex;justify-content:space-between;margin-top:10px;font-variant-numeric:tabular-nums}
#error{display:none;width:100%;max-width:900px}#error h1{font-size:20px}pre{background:#0d0d0d;border:1px solid #242424;border-radius:4px;color:#d1d4dc;max-height:60vh;overflow:auto;padding:12px;white-space:pre-wrap}
</style><div id="box"><h1>Crypto Forecasting App</h1><p>The first run can take a few minutes.</p><div id="track"><div id="bar"></div></div>
<div id="status"><span id="message">Starting...</span><span id="percent">0%</span></div></div>
<div id="error"><h1>Something went wrong, so no report was created</h1><p>Check your internet connection, then reopen the app. Details:</p><pre id="details"></pre></div>
<script>
function setProgress(percent,message){document.getElementById('bar').style.width=percent+'%';document.getElementById('percent').textContent=percent+'%';document.getElementById('message').textContent=message}
function showError(details){document.getElementById('box').style.display='none';document.getElementById('error').style.display='block';document.getElementById('details').textContent=details}
</script></html>'''


def open_file(path):
    if sys.platform == 'win32':
        os.startfile(path)
    else:
        subprocess.run(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)], check=False)


def logged(function):
    """Library output goes to a log, which a failure shows to the user."""
    with LOG.open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            function()


def download():
    from src import download_data
    sys.argv = ['download_data', '--config', str(BUNDLE / 'config' / 'config.json'),
                '--data', str(WORK / 'data')]
    download_data.main()


def forecast():
    from src import research
    research.run(argparse.Namespace(
        config=str(BUNDLE / 'config' / 'config.json'), data=str(WORK / 'data'),
        events=str(BUNDLE / 'data' / 'events.csv'), output=str(WORK / 'results'),
        exploratory_macro=False, synthetic_test_data=False))


def build_report(progress):
    WORK.mkdir(parents=True, exist_ok=True)
    progress(20, 'Downloading market data...')
    logged(download)
    progress(60, 'Running the forecasts...')
    logged(forecast)
    progress(90, 'Preparing your report...')
    report = WORK / 'results' / 'report.html'
    if not report.exists():
        raise RuntimeError(f'The report was not created: {report}')
    progress(100, 'Report ready')
    return report


def failure_details(exc):
    log = LOG.read_text(encoding='utf-8', errors='replace') if LOG.exists() else ''
    reason = str(exc) if isinstance(exc, SystemExit) else traceback.format_exc()
    return f'{reason}\n\n{log}'.strip()


def allow_live_prices(window):
    """Qt stops a local report from calling CoinGecko unless this is switched on."""
    if sys.platform.startswith('linux'):
        with contextlib.suppress(Exception):
            from qtpy.QtWebEngineWidgets import QWebEngineSettings
            window.native.profile.settings().setAttribute(
                QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)


def load_in_window(window):
    def progress(percent, message):
        window.evaluate_js(f'setProgress({percent},{json.dumps(message)})')
    try:
        report = build_report(progress)
    except (Exception, SystemExit) as exc:
        window.evaluate_js(f'showError({json.dumps(failure_details(exc))})')
        return
    allow_live_prices(window)
    window.load_url(report.as_uri())


def run_in_window():
    import webview
    WORK.mkdir(parents=True, exist_ok=True)
    window = webview.create_window(TITLE, html=LOADING, width=1400, height=900, min_size=(900, 600),
                                   maximized=True, background_color='#000000')
    # private_mode=False keeps the portfolio positions saved between launches.
    webview.start(load_in_window, (window,), private_mode=False, storage_path=str(WORK / 'webview'))
    os._exit(0)  # Closing the window must also stop a download that is still running.


def run_in_browser():
    """Used only on computers that cannot show the native window."""
    try:
        open_file(build_report(lambda percent, message: print(f'{percent}%  {message}', flush=True)))
    except (Exception, SystemExit) as exc:
        WORK.mkdir(parents=True, exist_ok=True)
        LOG.write_text(failure_details(exc), encoding='utf-8')
        open_file(LOG)
        sys.exit(1)


def check():
    """Confirm a build contains its code and data, without using the network."""
    import curl_cffi, pandas, webview, yfinance  # noqa: F401,E401
    from src import charts, download_data, research  # noqa: F401
    if sys.platform == 'win32':
        from webview.platforms import winforms  # noqa: F401
    elif sys.platform == 'darwin':
        from webview.platforms import cocoa  # noqa: F401
    else:
        from webview.platforms import qt  # noqa: F401
    for name in ('config/config.json', 'data/events.csv'):
        (BUNDLE / name).read_text(encoding='utf-8')


def main():
    if '--check' in sys.argv:
        try:
            check()
        except BaseException:  # A windowed build must exit, not show a blocking error dialog.
            WORK.mkdir(parents=True, exist_ok=True)
            LOG.write_text(traceback.format_exc(), encoding='utf-8')
            sys.exit(1)
        return
    try:
        run_in_window()
    except Exception:
        run_in_browser()


if __name__ == '__main__':
    main()
