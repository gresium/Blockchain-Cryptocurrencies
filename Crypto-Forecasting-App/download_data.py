"""Download genuine daily candles and current-vintage US M2; never fabricate data."""
import argparse
import csv
import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ElementTree

KUCOIN = 'https://api.kucoin.com/api/v1/market'
CANDLE_WINDOW_DAYS = 1400  # The exchange returns at most 1500 candles per request.
MACRO_TICKERS = (('DXY', 'DX-Y.NYB'), ('US 10Y', '^TNX'), ('US 3M', '^IRX'),
                 ('S&P 500', '^GSPC'), ('Gold (GLD)', 'GLD'))
NEWS_FEEDS = (('CoinDesk', 'https://www.coindesk.com/arc/outboundfeeds/rss/'),
              ('Cointelegraph', 'https://cointelegraph.com/rss'),
              ('Decrypt', 'https://decrypt.co/feed'),
              (None, 'https://news.google.com/rss/search?q=BlackRock+(bitcoin+OR+crypto+OR+ETF)&hl=en-US&gl=US&ceid=US:en'))
CALENDAR_URL = 'https://nfs.faireconomy.media/ff_calendar_thisweek.json'
# These coin names are ordinary English words, so headlines match on the ticker only.
AMBIGUOUS_NAMES = {'near', 'stellar', 'cosmos'}
NEWS_MAX_AGE_DAYS = 30
GENERAL_NEWS_ITEMS = 40
BLACKROCK_NEWS_ITEMS = 20
BULLISH = re.compile(r'\b(surges?|soars?|rall(?:y|ies)|jumps?|gains?|climbs?|rebounds?|recovers?|reclaims?|inflows?|record high|all-time high|breaks? above|buys?|adopts?|approves?|approved|bullish)\b', re.I)
BEARISH = re.compile(r'\b(crash(?:es)?|plunges?|tumbles?|slumps?|sinks?|falls?|drops?|dips?|slides?|bleeds?|outflows?|liquidations?|sell-?offs?|selling|sheds?|loses?|lost|erases?|hacks?|hacked|exploits?|lawsuits?|bans?|bearish|lows?)\b', re.I)
CONTEXT_CLAUSE = re.compile(r'\b(despite|after)\b.*', re.I)
IMPORTANT = re.compile(r'\b(SEC|Fed|FOMC|CPI|regulations?|regulators?|Congress|Senate|Treasury|court|sanctions?|tariffs?)\b')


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


def kucoin_symbol(cfg, coin):
    return cfg.get('kucoin_symbols', {}).get(coin, f'{coin}-USDT')


def kucoin_candles(symbol, end):
    """All completed daily candles before end. Rows arrive as time, open, close, high, low, base, quote."""
    import pandas as pd
    stop = int(dt.datetime.fromisoformat(end).replace(tzinfo=dt.timezone.utc).timestamp())
    upper, rows = stop, {}
    while upper > 0:
        # A dated window returns every day in it; an open-ended request returns only about 100.
        lower = max(0, upper - CANDLE_WINDOW_DAYS * 86400)
        body = json.loads(fetch_text(f'{KUCOIN}/candles?symbol={symbol}&type=1day&startAt={lower}&endAt={upper}'))
        if body.get('code') != '200000':
            raise ValueError(f'{symbol}: {body.get("msg")}')
        if not body['data']:
            break
        rows.update({int(row[0]): row for row in body['data'] if int(row[0]) < stop})
        upper = lower
    if not rows:
        raise ValueError(f'No candles for {symbol}')
    ordered = [rows[key] for key in sorted(rows)]
    return pd.DataFrame({'open': [float(r[1]) for r in ordered], 'high': [float(r[3]) for r in ordered],
                         'low': [float(r[4]) for r in ordered], 'close': [float(r[2]) for r in ordered],
                         'volume': [float(r[6]) for r in ordered]},
                        index=pd.to_datetime([int(r[0]) for r in ordered], unit='s'))


def yahoo_candles(yf, ticker, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False,
                     multi_level_index=False, timeout=30).dropna(subset=['Open', 'High', 'Low', 'Close'])
    if df.empty:
        raise ValueError(f'No observations for {ticker}')
    frame = df[['Open', 'High', 'Low', 'Close']].rename(columns=str.lower)
    frame['volume'] = df['Volume'].fillna(0) * df['Close']
    return frame


def write_candles(path, frame):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'open', 'high', 'low', 'close', 'volume'])
        for date, row in frame.iterrows():
            writer.writerow([date.date().isoformat(), float(row['open']), float(row['high']), float(row['low']),
                             float(row['close']), float(row['volume']) if row['volume'] > 0 else ''])


def market_cap(yf, ticker):
    # Display-only, so a missing value must not fail the download.
    try:
        return yf.Ticker(ticker).info.get('marketCap')
    except Exception:
        return None


def fear_greed():
    latest = json.loads(fetch_text('https://api.alternative.me/fng/?limit=1', attempts=2))['data'][0]
    return {'value': int(latest['value']), 'label': latest['value_classification']}


def coin_stats(cfg, closes):
    tickers = {t['symbol']: t for t in json.loads(fetch_text(f'{KUCOIN}/allTickers', attempts=2))['data']['ticker']}
    stats = {}
    for coin, close in closes.items():
        ticker = tickers.get(kucoin_symbol(cfg, coin))
        if not ticker or not ticker.get('last'):
            continue
        last = float(ticker['last'])
        change = lambda days: (last / float(close.iloc[-days]) - 1) * 100 if len(close) >= days else None
        stats[coin] = {'high_24h': float(ticker['high']), 'low_24h': float(ticker['low']),
                       'volume_24h': float(ticker['volValue']), 'change_7d': change(7), 'change_30d': change(30)}
    return stats


def macro_context(yf):
    result = {}
    for name, ticker in MACRO_TICKERS:
        try:
            close = yf.download(ticker, period='3mo', auto_adjust=True, progress=False,
                                threads=False, multi_level_index=False, timeout=30)['Close'].dropna()
            result[name] = {'value': float(close.iloc[-1]), 'previous': float(close.iloc[-2]),
                            'average_20': float(close.tail(20).mean())}
        except Exception as exc:
            print(f'{name} unavailable: {exc}')
    return result


def global_market():
    world = json.loads(fetch_text('https://api.coinpaprika.com/v1/global', attempts=2))
    return {'total_market_cap': world['market_cap_usd'], 'btc_dominance': world['bitcoin_dominance_percentage'],
            'change_24h': world.get('market_cap_change_24h')}


def economic_calendar():
    events = []
    for event in json.loads(fetch_text(CALENDAR_URL, attempts=2)):
        if event.get('impact') not in ('High', 'Medium', 'Low'):
            continue
        if event.get('country') != 'USD' and event['impact'] == 'Low':
            continue
        moment = dt.datetime.fromisoformat(event['date']).astimezone(dt.timezone.utc)
        events.append({'when': moment.strftime('%Y-%m-%d %H:%M'), 'title': event['title'], 'country': event['country'],
                       'impact': event['impact'], 'forecast': event.get('forecast'), 'previous': event.get('previous')})
    return sorted(events, key=lambda event: event['when'])


def headline_coins(title, cfg, coins):
    found = []
    for coin in coins:
        name = cfg.get('coin_names', {}).get(coin, '')
        if re.search(rf'\b{coin}\b', title) or (name and name not in AMBIGUOUS_NAMES
                                                and re.search(rf'\b{re.escape(name)}\b', title, re.I)):
            found.append(coin)
    return found


def headline_sentiment(title):
    """A wording estimate only: conflicting signals give no direction."""
    if IMPORTANT.search(title):
        return 'important'
    # "Up despite outflows" is about the move, so the clause after it does not count.
    main_clause = CONTEXT_CLAUSE.sub('', title)
    up, down = len(BULLISH.findall(main_clause)), len(BEARISH.findall(main_clause))
    return None if up == down else 'bullish' if up > down else 'bearish'


def crypto_news(cfg):
    coins = [*cfg['coins'], *[c for c in cfg.get('chart_coins', []) if c not in cfg['coins']]]
    oldest = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=NEWS_MAX_AGE_DAYS)
    items, seen = [], set()
    for source, url in NEWS_FEEDS:
        try:
            feed = ElementTree.fromstring(fetch_text(url, attempts=2))
        except Exception as exc:
            print(f'{source or "BlackRock"} news unavailable: {exc}')
            continue
        for entry in feed.iter('item'):
            title = ' '.join((entry.findtext('title') or '').split())
            link = (entry.findtext('link') or '').strip()
            publisher = source or (entry.findtext('source') or 'News').strip()
            if source is None and title.endswith(f' - {publisher}'):
                title = title[:-len(publisher) - 3].strip()
            try:
                published = parsedate_to_datetime(entry.findtext('pubDate') or '')
            except (TypeError, ValueError):
                continue
            tagged = headline_coins(title, cfg, coins)
            topics = ['BlackRock'] if re.search(r'\b(BlackRock|IBIT)\b', title, re.I) else []
            # Feeds are untrusted, and only web links may reach the report.
            if not (tagged or topics) or not link.startswith(('https://', 'http://')) or title.lower() in seen or published < oldest:
                continue
            seen.add(title.lower())
            items.append({'title': title, 'url': link, 'source': publisher, 'coins': tagged[:3], 'topics': topics,
                          'sentiment': headline_sentiment(title),
                          'published': published.astimezone(dt.timezone.utc).isoformat()})
    newest = sorted(items, key=lambda item: item['published'], reverse=True)
    blackrock = [item for item in newest if item['topics']][:BLACKROCK_NEWS_ITEMS]
    general = [item for item in newest if not item['topics']][:GENERAL_NEWS_ITEMS]
    return sorted(blackrock + general, key=lambda item: item['published'], reverse=True)


def add_market_extras(market, cfg, yf, closes):
    """Display-only enrichment: any source that is down is left out without failing the run."""
    for key, load in (('fear_greed', fear_greed), ('stats', lambda: coin_stats(cfg, closes)),
                      ('macro', lambda: macro_context(yf)), ('global', global_market),
                      ('calendar', economic_calendar), ('news', lambda: crypto_news(cfg))):
        try:
            market[key] = load()
        except Exception as exc:
            print(f'{key} unavailable: {exc}')


def save_chart_extras(cfg, yf, out, end):
    """Chart-only assets are optional, so one that fails is simply absent from the selector."""
    for coin in [c for c in cfg.get('chart_coins', []) if c not in cfg['coins']]:
        try:
            frame = kucoin_candles(kucoin_symbol(cfg, coin), end)
            write_candles(out / f'{coin}.csv', frame[frame.index >= cfg['start']])
        except Exception as exc:
            print(f'{coin} chart data unavailable: {exc}')
    for key, spec in cfg.get('traditional_assets', {}).items():
        try:
            write_candles(out / f'{key}.csv', yahoo_candles(yf, spec['ticker'], cfg['start'], end))
        except Exception as exc:
            print(f'{spec["name"]} chart data unavailable: {exc}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--data', default='data')
    args = parser.parse_args()
    import yfinance as yf
    cfg = json.loads(Path(args.config).read_text())
    # 'auto' stops before today (UTC), keeping only completed daily closes.
    end = dt.datetime.now(dt.timezone.utc).date().isoformat() if cfg['end'] == 'auto' else cfg['end']
    from research import validate_coins
    validate_coins(cfg['coins'])
    out = Path(args.data)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'retrieved_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'requested_start': cfg['start'], 'end_exclusive': end,
                'files': [], 'errors': [], 'm2_vintage': 'latest revised, not point-in-time'}
    market = {'coins': {}, 'fx': {}, 'fx_date': None}
    closes = {}
    for coin in cfg['coins'] + ['GOLD']:
        try:
            frame = (yahoo_candles(yf, 'GLD', cfg['start'], end) if coin == 'GOLD'
                     else kucoin_candles(kucoin_symbol(cfg, coin), end))
            window = frame[frame.index >= cfg['start']]
            if window.empty:
                raise ValueError('No daily observations returned')
            path = out / (coin + '.csv')
            write_candles(path, window)
            manifest['files'].append({'file': path.name, 'symbol': 'GLD' if coin == 'GOLD' else kucoin_symbol(cfg, coin),
                'source': 'Yahoo Finance through yfinance' if coin == 'GOLD' else 'KuCoin daily candles quoted in USDT',
                'adjusted': coin == 'GOLD',
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'rows': len(window)})
            if coin != 'GOLD':
                history = frame['close']
                closes[coin] = history
                earlier = history[history.index < cfg['start']]
                ticker = cfg.get('coin_tickers', {}).get(coin, coin + '-USD')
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
    for currency in cfg.get('fiat_currencies', []):
        # Display-only: a missing rate removes that currency, it must not fail the run.
        try:
            rate = yf.download(f'USD{currency}=X', period='5d', auto_adjust=True, progress=False,
                               threads=False, multi_level_index=False, timeout=30)['Close'].dropna()
            market['fx'][currency] = float(rate.iloc[-1])
            market['fx_date'] = rate.index[-1].date().isoformat()
        except Exception as exc:
            print(f'USD/{currency} rate unavailable: {exc}')
    save_chart_extras(cfg, yf, out, end)
    add_market_extras(market, cfg, yf, closes)
    (out / 'market.json').write_text(json.dumps(market, indent=2), encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if manifest['errors']:
        print(json.dumps(manifest['errors'], indent=2))
        raise SystemExit('Incomplete download. Resolve errors before running the full study.')
    print('Downloaded genuine observations. See data/manifest.json for provenance.')


if __name__ == '__main__':
    main()
