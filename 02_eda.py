"""
02_eda.py — Exploratory data analysis: descriptive tables and figures.

Thesis role (Ch. 3): descriptive statistics of returns and stablecoin peg
deviations, the SSI over time with the historical stress episodes, the
correlation structure, stationarity tests, and the key motivating plot
(stablecoin stress today vs BTC absolute return tomorrow).

All outputs go to outputs/tables/ (CSV) and outputs/figures/ (PNG, 300 dpi).

Run:  python 02_eda.py   (requires steps 00 and 01)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

import config as cfg

try:
    from statsmodels.tsa.stattools import adfuller
    HAVE_STATSMODELS = True
except ImportError:          # allows running EDA even without statsmodels
    HAVE_STATSMODELS = False

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def savefig(fig, name: str) -> None:
    path = cfg.FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=cfg.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure saved: {path.name}")


def shade_events(ax) -> None:
    for label, (start, end) in cfg.EVENTS.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="red", alpha=0.15)


def jarque_bera(x: pd.Series):
    x = x.dropna()
    n = len(x)
    s, k = x.skew(), x.kurt()               # pandas kurt = EXCESS kurtosis
    jb = n / 6.0 * (s**2 + (k**2) / 4.0)
    p = sps.chi2.sf(jb, df=2) if HAVE_SCIPY else np.nan
    return jb, p


def main() -> None:
    print("=" * 70)
    print("STEP 02 — Exploratory data analysis")
    print("=" * 70)

    data = pd.read_csv(cfg.DATA_PROCESSED / "dataset.csv",
                       index_col="Date", parse_dates=["Date", "target_date"])
    close = pd.DataFrame({
        name: pd.read_csv(cfg.DATA_RAW / f"{name}.csv", index_col="Date",
                          parse_dates=True)["Close"]
        for name in cfg.TICKERS.values()
    }).sort_index()
    ret = np.log(close[cfg.CRYPTO]).diff()

    # ================= TABLES ==============================================
    # ---- descriptive statistics of daily log returns ----------------------
    rows = []
    series = {**{a: ret[a] for a in cfg.CRYPTO},
              "GLD": np.log(close["GLD"]).diff().dropna(),
              "DXY": np.log(close["DXY"]).diff().dropna(),
              "VIX (chg, pts)": close["VIX"].diff().dropna()}
    for name, s in series.items():
        s = s.dropna()
        jb, jb_p = jarque_bera(s)
        ann = np.sqrt(365 if name in cfg.CRYPTO else 252)
        scale = 1.0 if name.startswith("VIX") else 100.0  # VIX change in points
        rows.append({
            "series": name, "N": len(s),
            "mean_%": round(scale * s.mean(), 4), "std_%": round(scale * s.std(), 3),
            "ann_vol_%": round(scale * s.std() * ann, 2),
            "skew": round(s.skew(), 2), "exc_kurtosis": round(s.kurt(), 2),
            "min_%": round(scale * s.min(), 2), "max_%": round(scale * s.max(), 2),
            "JB_stat": round(jb, 0), "JB_pvalue": round(jb_p, 4) if jb_p == jb_p else np.nan,
        })
    desc = pd.DataFrame(rows)
    desc.to_csv(cfg.TABLES / "t02_descriptive_returns.csv", index=False)
    print("\nDescriptive statistics (daily log returns):")
    print(desc.to_string(index=False))

    # ---- stablecoin peg statistics ----------------------------------------
    rows = []
    for s in cfg.STABLE:
        dev = (close[s] - 1.0) * 10_000
        adev = dev.abs().dropna()
        rows.append({
            "stablecoin": s,
            "mean_absdev_bp": round(adev.mean(), 2),
            "median_absdev_bp": round(adev.median(), 2),
            "p95_bp": round(adev.quantile(0.95), 2),
            "p99_bp": round(adev.quantile(0.99), 2),
            "max_bp": round(adev.max(), 2),
            "pct_days_gt25bp": round(100 * (adev > 25).mean(), 2),
            "pct_days_gt50bp": round(100 * (adev > 50).mean(), 2),
            "pct_days_gt100bp": round(100 * (adev > 100).mean(), 2),
            "min_price": round(close[s].min(), 4),
            "max_price": round(close[s].max(), 4),
        })
    peg = pd.DataFrame(rows)
    peg.to_csv(cfg.TABLES / "t02_stablecoin_peg_stats.csv", index=False)
    print("\nStablecoin peg statistics:")
    print(peg.to_string(index=False))

    # ---- correlation matrix of kept continuous features + target ----------
    import json
    with open(cfg.DATA_PROCESSED / "feature_meta.json") as fh:
        meta = json.load(fh)
    corr_cols = meta["features_continuous"] + ["y_ret"]
    corr = data[corr_cols].corr()
    corr.round(3).to_csv(cfg.TABLES / "t02_correlation_matrix.csv")

    # ---- stationarity (ADF) ------------------------------------------------
    if HAVE_STATSMODELS:
        adf_rows = []
        adf_series = {
            "BTC log return": ret["BTC"].dropna(),
            "BTC log price": np.log(close["BTC"]).dropna(),
            "USDT dev (bp)": ((close["USDT"] - 1) * 1e4).dropna(),
            "USDC dev (bp)": ((close["USDC"] - 1) * 1e4).dropna(),
            "SSI": data["ssi"].dropna(),
            "VIX level": close["VIX"].dropna(),
        }
        for name, s in adf_series.items():
            stat, p, *_ = adfuller(s, autolag="AIC")
            adf_rows.append({"series": name, "ADF_stat": round(stat, 3),
                             "pvalue": round(p, 4),
                             "stationary_5pct": "yes" if p < 0.05 else "no"})
        adf = pd.DataFrame(adf_rows)
        adf.to_csv(cfg.TABLES / "t02_adf_tests.csv", index=False)
        print("\nADF stationarity tests:")
        print(adf.to_string(index=False))
    else:
        print("\n[!] statsmodels not installed — ADF tests skipped")

    # ---- top stress days ----------------------------------------------------
    top = data.nlargest(15, "ssi")[["ssi", "usdt_dev_abs", "usdc_dev_abs"]].copy()
    top["btc_ret_same_day_%"] = (100 * ret["BTC"].reindex(top.index)).round(2)
    top["btc_ret_next_day_%"] = (100 * data.loc[top.index, "y_ret"]).round(2)
    top.round(2).to_csv(cfg.TABLES / "t02_top_stress_days.csv")
    print("\nTop-15 stablecoin stress days (by SSI):")
    print(top.round(2).to_string())

    # ================= FIGURES ==============================================
    # 1. crypto prices normalized to 100
    fig, ax = plt.subplots(figsize=cfg.FIG_SIZE)
    for a in cfg.CRYPTO:
        norm = 100 * close[a] / close[a].dropna().iloc[0]
        ax.plot(norm.index, norm, label=a, lw=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("Price (log scale, 1 Jul 2020 = 100)")
    ax.set_title("Cryptocurrency prices, July 2020 – March 2026")
    ax.legend()
    shade_events(ax)
    savefig(fig, "f02_price_evolution.png")

    # 2. stablecoin pegs with stress episodes
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, s in zip(axes, cfg.STABLE):
        ax.plot(close.index, close[s], lw=0.9, color="tab:blue")
        ax.axhline(1.0, color="black", lw=0.8, ls="--")
        ax.set_ylim(0.95, 1.02)
        ax.set_ylabel(f"{s} price (USD)")
        shade_events(ax)
    axes[0].set_title("Stablecoin prices and stress episodes (shaded)")
    savefig(fig, "f02_stablecoin_pegs.png")

    # 3. SSI over time vs BTC price
    fig, ax = plt.subplots(figsize=cfg.FIG_SIZE)
    ax.plot(data.index, data["ssi"], color="tab:red", lw=1.0, label="SSI (left)")
    ax.set_ylabel("Stablecoin Stress Index (z-score)")
    shade_events(ax)
    ax2 = ax.twinx()
    ax2.plot(close.index, close["BTC"], color="grey", lw=1.0, alpha=0.6,
             label="BTC price (right)")
    ax2.set_yscale("log")
    ax2.set_ylabel("BTC price (USD, log)")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
    ax.set_title("Stablecoin Stress Index and BTC price")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    savefig(fig, "f02_ssi_timeseries.png")

    # 4. BTC rolling volatility vs SSI
    fig, ax = plt.subplots(figsize=cfg.FIG_SIZE)
    roll_vol = 100 * ret["BTC"].rolling(30).std() * np.sqrt(365)
    ax.plot(roll_vol.index, roll_vol, color="tab:blue", lw=1.1,
            label="BTC 30d annualized vol % (left)")
    ax.set_ylabel("BTC 30-day annualized volatility (%)")
    ax2 = ax.twinx()
    ax2.plot(data.index, data["ssi"], color="tab:red", lw=0.9, alpha=0.7,
             label="SSI (right)")
    ax2.set_ylabel("SSI")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
    ax.set_title("BTC volatility and stablecoin stress move together")
    shade_events(ax)
    savefig(fig, "f02_vol_vs_ssi.png")

    # 5. correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False,
                cbar_kws={"label": "correlation"}, ax=ax)
    ax.set_title("Correlation matrix — model features and next-day BTC return")
    savefig(fig, "f02_correlation_heatmap.png")

    # 6. BTC return distribution vs normal
    fig, ax = plt.subplots(figsize=(9, 5))
    r = 100 * ret["BTC"].dropna()
    ax.hist(r, bins=100, density=True, alpha=0.6, color="tab:blue", label="BTC daily returns")
    x = np.linspace(r.min(), r.max(), 400)
    pdf = np.exp(-0.5 * ((x - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi))
    ax.plot(x, pdf, "k--", lw=1.2, label="Normal with same mean/sd")
    ax.set_xlabel("Daily log return (%)")
    ax.set_title("Fat tails: BTC daily returns vs the normal distribution")
    ax.legend()
    savefig(fig, "f02_return_distribution.png")

    # 7. the motivating plot: SSI today vs |BTC return| tomorrow
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x, y = data["ssi"], 100 * data["y_ret"].abs()
    ax.scatter(x, y, s=8, alpha=0.35, color="tab:blue")
    bins = pd.qcut(x, 10, duplicates="drop")
    bm = y.groupby(bins, observed=True).mean()
    centers = [iv.mid for iv in bm.index]
    ax.plot(centers, bm.values, "ro-", lw=2, label="Decile mean")
    ax.set_xlabel("Stablecoin Stress Index at t")
    ax.set_ylabel("|BTC log return| at t+1 (%)")
    ax.set_title("Stablecoin stress today predicts BTC turbulence tomorrow")
    ax.legend()
    savefig(fig, "f02_ssi_vs_future_absret.png")

    print("\nEDA complete. ✓")


if __name__ == "__main__":
    main()
