"""
config.py — Single source of truth for the whole thesis pipeline.

Every script imports dates, tickers, paths and parameters from here,
so the entire analysis can be changed (and reproduced) from one file.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths ----
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- dates ----
START_DATE = "2020-07-01"          # first day of the sample
END_DATE = "2026-03-31"            # last day of the sample (inclusive)

# Splits are defined on the TARGET date (the day being predicted, t+1)
TRAIN_END = "2026-01-31"           # training: target dates <= TRAIN_END
VAL_START, VAL_END = "2026-02-01", "2026-02-28"   # validation month
TEST_START, TEST_END = "2026-03-01", "2026-03-31" # final test month

# -------------------------------------------------------------- tickers ----
# yfinance ticker -> short name used everywhere in the project
TICKERS = {
    "BTC-USD": "BTC",
    "ETH-USD": "ETH",
    "SOL-USD": "SOL",
    "XRP-USD": "XRP",
    "USDT-USD": "USDT",
    "USDC-USD": "USDC",
    "GLD": "GLD",
    "DX-Y.NYB": "DXY",
    "^VIX": "VIX",
}

CRYPTO = ["BTC", "ETH", "SOL", "XRP"]
STABLE = ["USDT", "USDC"]
MACRO = ["GLD", "DXY", "VIX"]
TARGET_ASSET = "BTC"               # main asset of the thesis

# ------------------------------------------------------------ parameters ----
SEED = 42                          # global random seed (reproducibility)

DEPEG_THRESHOLD_BP = 50            # |price - 1| above this (in basis points) = depeg day
VOL_WINDOWS = (7, 30)              # rolling windows for volatility / momentum
DEV_VOL_WINDOW = 7                 # rolling std window for peg deviation
VOLUME_Z_WINDOW = 30               # rolling window for volume z-scores
SSI_MIN_PERIODS = 60               # burn-in for expanding z-scores of the SSI
TAIL_WINDOW = 250                  # rolling window for the crash threshold
TAIL_QUANTILE = 0.10               # MAIN target: return below the rolling 10th percentile
TAIL_QUANTILE_ROBUST = 0.05        # robustness target: the more extreme 5th percentile
RETURN_LAGS = (1, 2, 3, 5, 7)      # autoregressive lags of BTC returns used as features
VIF_THRESHOLD = 10.0               # collinearity screening cut-off
VIF_PROTECTED = ["ssi"]            # variables of interest never dropped by VIF screening

# Historical stablecoin stress episodes (for plots and event analysis)
EVENTS = {
    "Terra/UST collapse": ("2022-05-08", "2022-05-16"),
    "FTX collapse": ("2022-11-06", "2022-11-14"),
    "USDC-SVB depeg": ("2023-03-10", "2023-03-15"),
}

# ------------------------------------------------------------- plotting ----
FIG_DPI = 300
FIG_SIZE = (11, 5.5)
