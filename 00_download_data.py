"""
00_download_data.py — Download all raw market data from Yahoo Finance.

Downloads daily OHLCV for the 9 series of the thesis (4 crypto majors,
2 stablecoins, 3 macro series) from START_DATE to END_DATE and saves one
CSV per series in data/raw/, plus a download report.

Run:  python 00_download_data.py
"""

import sys
import time

import pandas as pd
import yfinance as yf

import config as cfg


def download_one(ticker: str, name: str, retries: int = 3) -> pd.DataFrame:
    """Download a single ticker with retries; return a clean OHLCV frame."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                start=cfg.START_DATE,
                end="2026-04-01",          # yfinance 'end' is EXCLUSIVE -> includes 2026-03-31
                interval="1d",
                auto_adjust=True,          # adjusted prices in 'Close'
                progress=False,
            )
            if df is None or len(df) == 0:
                raise ValueError("empty response")
            # newer yfinance returns MultiIndex columns (field, ticker) -> flatten
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.index.name = "Date"
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  attempt {attempt}/{retries} failed for {ticker}: {e}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Could not download {ticker} ({name}): {last_err}")


def main() -> None:
    print("=" * 70)
    print("STEP 00 — Downloading raw data from Yahoo Finance")
    print(f"Sample: {cfg.START_DATE} -> {cfg.END_DATE}")
    print("=" * 70)

    report_rows = []
    for ticker, name in cfg.TICKERS.items():
        print(f"[{name:>5}] downloading {ticker} ...")
        df = download_one(ticker, name)
        out = cfg.DATA_RAW / f"{name}.csv"
        df.to_csv(out)
        report_rows.append(
            {
                "name": name,
                "ticker": ticker,
                "rows": len(df),
                "first_date": df.index.min().date(),
                "last_date": df.index.max().date(),
                "n_missing_close": int(df["Close"].isna().sum()),
            }
        )
        print(
            f"        {len(df)} rows | {df.index.min().date()} -> "
            f"{df.index.max().date()} | saved to {out.name}"
        )

    report = pd.DataFrame(report_rows)
    report.to_csv(cfg.DATA_RAW / "_download_report.csv", index=False)
    print("\nDownload report:")
    print(report.to_string(index=False))

    # ---- sanity checks -----------------------------------------------------
    problems = []
    for r in report_rows:
        if r["rows"] < 1000:
            problems.append(f"{r['name']}: only {r['rows']} rows (expected > 1000)")
        if pd.Timestamp(r["first_date"]) > pd.Timestamp(cfg.START_DATE) + pd.Timedelta(days=7):
            problems.append(f"{r['name']}: starts late ({r['first_date']})")
        if pd.Timestamp(r["last_date"]) < pd.Timestamp(cfg.END_DATE) - pd.Timedelta(days=7):
            problems.append(f"{r['name']}: ends early ({r['last_date']})")
    if problems:
        print("\nWARNING — possible data problems:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll series downloaded correctly. ✓")


if __name__ == "__main__":
    main()
