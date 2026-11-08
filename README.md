# Blockchain-Cryptocurrencies

Notes, guides, and projects on blockchain and cryptocurrencies. This repository covers blockchain fundamentals, crypto markets, wallets, tokens, and practical experiments within the Web3 ecosystem.

---

## Repository Structure

```
Blockchain-Cryptocurrencies/
├── Blockchain-Analysis/          — on-chain analysis tools and links
├── Crypto-Currency-Development/  — how cryptocurrencies work and how to build one
├── Crypto-Forecasting-App/       — crypto research and portfolio forecasting toolkit
├── Crypto-Guide/
│   ├── crypto-intro-for-beginners.md
│   └── crypto-self-custody-and-privacy.md
├── .gitignore
└── README.md
```

---

## Blockchain Analysis

Tools and resources for analysing blockchain data, tracking on-chain activity, and understanding transactions across different networks. Useful for research, tracing funds, and understanding how data is stored and verified on-chain.

---

## Crypto Guide

Two guides aimed at beginners:

- `crypto-intro-for-beginners.md` — an introduction to cryptocurrencies, how they work, and how to get started safely.
- `crypto-self-custody-and-privacy.md` — how to take control of your own funds, avoid custodial risks, and protect your privacy when using crypto.

---

## Crypto Currency Development

Notes and explanations on how cryptocurrencies are built. Covers how different networks function, what the core components of a coin or token are, how consensus mechanisms work, and how smart contracts and transactions are structured depending on the network. Useful for anyone wanting to understand what happens under the hood.

---

## Crypto Forecasting App

A local crypto research and portfolio forecasting tool built entirely in Python. It pulls live prices from public APIs, generates interactive charts with professional technical indicators, and forecasts your portfolio forward to 2030 — all running directly on your own machine with no cloud, no account, and no data collection.

---

## Features

- Live crypto prices via the free public CoinGecko API — no API key needed
- Historical price data via Yahoo Finance
- Interactive charts with MA7, MA30, MA200 moving averages
- Technical overlays: RSI, volume, support and resistance levels
- Long-term portfolio forecasting to 2030 based on historical data
- Enter your own holdings and see profit and loss calculations
- Time range selectors: 1W, 1M, 1Y, 2Y, 3Y, 2030
- Layout style pure black dark theme
- All major coins sorted by market cap: BTC, ETH, BNB, SOL, XRP, ADA, DOGE, AVAX, DOT, LINK, SHIB, LTC, XLM, TRX, XMR, ZEC, USDT, USDC and more
- Fully local — no server, no cloud, no login required, no api keys 

---

## Download

**Latest release:** [Crypto Forecasting App v1.0.2](https://github.com/gresium/Blockchain-Cryptocurrencies/releases/latest)

| Platform | File |
|----------|------|
| Windows | `Crypto-Forecasting-App.exe` |
| Mac (Apple Silicon) | `Crypto-Forecasting-App-Mac.zip` — unzip and open the app |
| Linux (all distros) | `Crypto-Forecasting-App-Linux.tar.gz` — extract and run `Crypto-Forecasting-App` |
| Any OS / Architecture | `Source code (zip)` — run with Python 3.11+ |

No installation needed for the pre-built versions. On Windows, if you see "Windows protected your PC", click **More info** then **Run anyway**.

---

## Run from Source

Works on Windows, Mac, and every Linux distribution — Ubuntu, Arch, BlackArch, Kali, Fedora, Debian, Raspberry Pi OS and more. Also runs on any CPU architecture including ARM and x86. If the pre-built app does not work on your system, just run it from source.

**Step 1** — Download `Source code (zip)` from the [latest release](https://github.com/gresium/Blockchain-Cryptocurrencies/releases/latest) and unzip it.

**Step 2** — Install Python 3.11 or newer from [python.org](https://python.org).

**Step 3** — Open a terminal inside the `Crypto-Forecasting-App` folder and run:

```bash
pip install -r requirements.txt
python download_data.py
python research.py
```

**Step 4** — Open `results/report.html` in your browser.

You can edit `config.json` to change which coins are tracked, the date range, or any settings. All source files are plain Python and can be edited to fit your hardware or requirements.

---

## No API Key Required

No account, no API key, no registration, and no setup needed. Live prices are fetched directly from the free public CoinGecko API. Historical data comes from Yahoo Finance — also free and fully public.

---

## Privacy & Anonymity

No user data is collected. No logs are stored. No analytics. No telemetry. No background processes. Everything runs locally on your own machine. The only network calls made are downloading public price data from CoinGecko and Yahoo Finance. Nothing is ever sent anywhere. The app does not phone home. Privacy and anonymity were a high priority in building this tool.

---

## Transparency

All source code is fully visible in the `Crypto-Forecasting-App/` folder on GitHub. Every file can be read, audited, and modified freely. There are no hidden scripts, no obfuscated code, no compiled binaries in the repository, and no external dependencies beyond what is listed in `requirements.txt`. Transparency is important — that is why everything is shown openly in the folder.

---

## Requirements (source only)

- Python 3.11 or newer
- All dependencies listed in `requirements.txt` — install with `pip install -r requirements.txt`
- Internet connection for the initial data download — runs offline after that using cached data

---

*For research and educational purposes only. Not financial advice.*
