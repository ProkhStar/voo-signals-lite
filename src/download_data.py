#!/usr/bin/env python3
import argparse
from pathlib import Path
import yfinance as yf

def download(ticker="VOO", period="5y", interval="1d", out="data/raw"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise SystemExit("Nenhum dado obtido. Verifica o ticker / internet.")
    path = out / f"{ticker}.csv"
    df.to_csv(path)
    print(f"[OK] Dados guardados em {path} ({len(df)} linhas)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="VOO")
    p.add_argument("--period", default="5y")
    p.add_argument("--interval", default="1d")
    args = p.parse_args()
    download(args.ticker, args.period, args.interval)
