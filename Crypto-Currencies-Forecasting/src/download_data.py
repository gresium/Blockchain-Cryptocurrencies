"""Download genuine daily closes and current-vintage US M2; never fabricate data."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import ssl
import time
import urllib.request

import certifi

# The packaged macOS app has no system certificate path, so name the bundle.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
USER_AGENT = {'User-Agent': 'crypto-research/1.0'}


def fetch_text(url, attempts=4):
    """Fetch through the same network library as Yahoo, retrying brief failures."""
    from curl_cffi import requests
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, impersonate='chrome', timeout=30)
            response.raise_for_status()
            return response.content.decode('utf-8-sig')
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)


def binance_closes(pair, end):
    """Daily closes for coins whose Yahoo prices are rounded too coarsely."""
    import pandas as pd
    stop = int(dt.datetime.fromisoformat(end).replace(tzinfo=dt.timezone.utc).timestamp() * 1000) - 1
    start, rows = 0, []
    while True:
        url = ('https://data-api.binance.vision/api/v3/klines'
               f'?symbol={pair}&interval=1d&startTime={start}&endTime={stop}&limit=1000')
        request = urllib.request.Request(url, headers=USER_AGENT)
        with urllib.request.urlopen(request, timeout=30, context=SSL_CONTEXT) as response:
            batch = json.load(response)
        rows += batch
        if len(batch) < 1000:
            break
        start = batch[-1][0] + 1
    if not rows:
        raise ValueError(f'No Binance observations for {pair}')
    return pd.Series([float(row[4]) for row in rows],
                     index=pd.to_datetime([row[0] for row in rows], unit='ms'))


def market_cap(yf, ticker):
    # Display-only, so a missing value must not fail the download.
    try:
        return yf.Ticker(ticker).info.get('marketCap')
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.json')
    parser.add_argument('--data', default='data')
    args = parser.parse_args()
    import yfinance as yf
    cfg = json.loads(Path(args.config).read_text())
    # 'auto' stops before today (UTC), keeping only completed daily closes.
    end = dt.datetime.now(dt.timezone.utc).date().isoformat() if cfg['end'] == 'auto' else cfg['end']
    from src.research import validate_coins
    validate_coins(cfg['coins'])
    out = Path(args.data)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'retrieved_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'requested_start': cfg['start'], 'end_exclusive': end,
                'files': [], 'errors': [], 'm2_vintage': 'latest revised, not point-in-time'}
    market = {'coins': {}, 'usd_chf': None, 'usd_chf_date': None}
    for coin in cfg['coins'] + ['GOLD']:
        ticker = 'GLD' if coin == 'GOLD' else cfg.get('coin_tickers',{}).get(coin,coin+'-USD')
        try:
            # Full history finds the true all-time high; only the study window is saved.
            df = yf.download(ticker, start='2010-01-01', end=end,
                             auto_adjust=True, progress=False, threads=False,
                             multi_level_index=False, timeout=30)
            pair = cfg.get('binance_close_pairs', {}).get(coin)
            history = binance_closes(pair, end) if pair else df['Close'].dropna()
            close = history[history.index >= cfg['start']]
            if close.empty:
                raise ValueError('No daily observations returned')
            volume = df['Volume'].reindex(close.index) if 'Volume' in df else None
            path = out / (coin + '.csv')
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['date', 'close', 'volume'])
                for date, value in close.items():
                    traded = None if volume is None else float(volume[date])
                    writer.writerow([date.date().isoformat(), float(value),
                                     traded if traded and traded == traded else ''])
            manifest['files'].append({'file': path.name, 'ticker': ticker,
                'source': f'Binance {pair} close; Yahoo Finance volume' if pair else 'Yahoo Finance through yfinance',
                'adjusted': True,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'rows': len(close)})
            if coin != 'GOLD':
                earlier = history[history.index < cfg['start']]
                market['coins'][coin] = {'ath_close': float(history.max()),
                    'ath_date': history.idxmax().date().isoformat(),
                    'peak_before_start': float(earlier.max()) if not earlier.empty else 0.0,
                    'market_cap': market_cap(yf, ticker)}
        except Exception as exc:
            manifest['errors'].append({'asset': coin, 'error': str(exc)})
    try:
        url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=M2SL'
        rows = list(csv.DictReader(io.StringIO(fetch_text(url))))
        if not rows or 'M2SL' not in rows[0]:
            raise ValueError('Unexpected FRED response')
        path = out / 'M2.csv'
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['date', 'value'])
            for row in rows:
                value = row['M2SL']
                if value not in ('', '.'):
                    writer.writerow([row.get('observation_date', row.get('DATE')), value])
        manifest['files'].append({'file': 'M2.csv', 'source': url,
            'units': 'billions USD, monthly, seasonally adjusted',
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    except Exception as exc:
        manifest['errors'].append({'asset': 'M2', 'error': str(exc)})
    try:
        rate = yf.download('USDCHF=X', period='5d', auto_adjust=True, progress=False,
                           threads=False, multi_level_index=False, timeout=30)['Close'].dropna()
        market['usd_chf'] = float(rate.iloc[-1])
        market['usd_chf_date'] = rate.index[-1].date().isoformat()
    except Exception as exc:
        print(f'USD/CHF rate unavailable: {exc}')
    (out / 'market.json').write_text(json.dumps(market, indent=2), encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if manifest['errors']:
        print(json.dumps(manifest['errors'], indent=2))
        raise SystemExit('Incomplete download. Resolve errors before running the full study.')
    print('Downloaded genuine observations. See data/manifest.json for provenance.')


if __name__ == '__main__':
    main()
