"""
01_preprocessing.py — Cleaning, alignment, feature engineering, SSI, splits.

Thesis role (Ch. 3): turns the 9 raw Yahoo Finance series into one modelling
dataset. Steps:
  1. align crypto (7/7 trading) with TradFi series (5/7) by forward-filling
     macro variables — the last observed value is the information actually
     available each day (no look-ahead);
  2. build the feature blocks: stablecoin stress (incl. the Stablecoin
     Stress Index, SSI), crypto market, macro, calendar;
  3. build the three targets: next-day BTC log return (Task A), next-day
     squared return / realized-variance proxy (Task B), large-drawdown
     indicator (Task C);
  4. collinearity screening via Variance Inflation Factors (VIF);
  5. train / validation / test split on the TARGET date.

Everything measured at row-date t refers to information known at t;
targets refer to t+1. Strictly no look-ahead anywhere.

Run:  python 01_preprocessing.py   (requires data/raw/ from step 00)
"""

import json

import numpy as np
import pandas as pd

import config as cfg

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def load_raw(name: str) -> pd.DataFrame:
    df = pd.read_csv(cfg.DATA_RAW / f"{name}.csv", index_col="Date", parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def expanding_z(x: pd.Series, min_periods: int) -> pd.Series:
    """Expanding-window z-score: uses only information up to t (no look-ahead)."""
    mu = x.expanding(min_periods=min_periods).mean()
    sd = x.expanding(min_periods=min_periods).std()
    return (x - mu) / sd.replace(0.0, np.nan)


def rolling_volume_z(volume: pd.Series, window: int) -> pd.Series:
    mu = volume.rolling(window, min_periods=window).mean()
    sd = volume.rolling(window, min_periods=window).std()
    z = (volume - mu) / sd.replace(0.0, np.nan)
    return z.replace([np.inf, -np.inf], np.nan)


def compute_vif(X: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 - R2_j) from regressing feature j on all the others.
    Pure-numpy implementation (no statsmodels needed)."""
    Xs = (X - X.mean()) / X.std()
    Xs = Xs.dropna()
    vifs = {}
    cols = list(Xs.columns)
    for j, col in enumerate(cols):
        y = Xs[col].to_numpy()
        others = Xs.drop(columns=[col]).to_numpy()
        A = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        r2 = 1.0 - resid.var() / y.var()
        vifs[col] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(vifs, name="VIF").sort_values(ascending=False)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    print("=" * 70)
    print("STEP 01 — Preprocessing, feature engineering, SSI, splits")
    print("=" * 70)

    calendar = pd.date_range(cfg.START_DATE, cfg.END_DATE, freq="D")
    raw = {name: load_raw(name) for name in cfg.TICKERS.values()}

    # ---- 1. closes and volumes on the full daily calendar ------------------
    close = pd.DataFrame(index=calendar)
    volume = pd.DataFrame(index=calendar)
    gap_report = []
    for name, df in raw.items():
        c = df["Close"].reindex(calendar)
        n_gaps = int(c.isna().sum())
        is_macro = name in cfg.MACRO
        c = c.ffill()  # macro: weekends/holidays; crypto: rare missing days
        gap_report.append(
            {"series": name, "type": "macro (5/7)" if is_macro else "crypto (7/7)",
             "days_filled": n_gaps, "pct_filled": round(100 * n_gaps / len(calendar), 2)}
        )
        close[name] = c
        volume[name] = df["Volume"].reindex(calendar)

    pd.DataFrame(gap_report).to_csv(cfg.TABLES / "t01_missing_data_report.csv", index=False)
    print("\nMissing/filled days per series:")
    print(pd.DataFrame(gap_report).to_string(index=False))

    # ---- 2. returns --------------------------------------------------------
    ret = pd.DataFrame({a: log_returns(close[a]) for a in cfg.CRYPTO})
    gld_ret = log_returns(close["GLD"])          # 0 on weekends (ffilled price)
    dxy_ret = log_returns(close["DXY"])
    vix_level = close["VIX"]
    vix_chg = close["VIX"].diff()

    # ---- 3. stablecoin stress block ----------------------------------------
    F = pd.DataFrame(index=calendar)   # all features live here
    ssi_components = []
    for s in cfg.STABLE:
        sl = s.lower()
        dev_bp = (close[s] - 1.0) * 10_000            # signed deviation in bp
        F[f"{sl}_dev_signed"] = dev_bp
        F[f"{sl}_dev_abs"] = dev_bp.abs()
        F[f"{sl}_dev_vol{cfg.DEV_VOL_WINDOW}"] = dev_bp.rolling(
            cfg.DEV_VOL_WINDOW, min_periods=cfg.DEV_VOL_WINDOW).std()
        F[f"{sl}_volume_z"] = rolling_volume_z(volume[s], cfg.VOLUME_Z_WINDOW)
        ssi_components += [f"{sl}_dev_abs", f"{sl}_dev_vol{cfg.DEV_VOL_WINDOW}",
                           f"{sl}_volume_z"]

    # Stablecoin Stress Index: average of expanding z-scores of 6 components
    z = pd.concat(
        [expanding_z(F[c], cfg.SSI_MIN_PERIODS) for c in ssi_components], axis=1)
    F["ssi"] = z.mean(axis=1)

    # depeg dummy (kept out of VIF screening; used descriptively and in trees)
    max_abs_dev = pd.concat([F["usdt_dev_abs"], F["usdc_dev_abs"]], axis=1).max(axis=1)
    F["depeg_dummy"] = (max_abs_dev > cfg.DEPEG_THRESHOLD_BP).astype(int)

    # ---- 4. crypto market block --------------------------------------------
    a = cfg.TARGET_ASSET
    btc_ret = ret[a]
    # btc_ret_lag1 is the return 1 day before the target (i.e. the return at t)
    for lag in cfg.RETURN_LAGS:
        F[f"btc_ret_lag{lag}"] = btc_ret.shift(lag - 1)
    for w in cfg.VOL_WINDOWS:
        F[f"btc_vol_{w}d"] = btc_ret.rolling(w, min_periods=w).std()
        F[f"btc_mom_{w}d"] = btc_ret.rolling(w, min_periods=w).mean()
    for other in [c for c in cfg.CRYPTO if c != a]:
        F[f"{other.lower()}_ret_lag1"] = ret[other]
    F["btc_volume_z"] = rolling_volume_z(volume[a], cfg.VOLUME_Z_WINDOW)

    # ---- 5. macro block ------------------------------------------------------
    F["gld_ret_lag1"] = gld_ret
    F["dxy_ret_lag1"] = dxy_ret
    F["vix_level"] = vix_level
    F["vix_chg_lag1"] = vix_chg

    # ---- 6. calendar block (day of week of the TARGET date) -----------------
    target_date = pd.Series(calendar + pd.Timedelta(days=1), index=calendar)
    dow = pd.Series(target_date.dt.dayofweek.to_numpy(), index=calendar)
    for d, dname in enumerate(["tue", "wed", "thu", "fri", "sat", "sun"], start=1):
        F[f"dow_{dname}"] = (dow == d).astype(int)   # Monday = reference class

    # ---- 7. targets ----------------------------------------------------------
    y_ret = btc_ret.shift(-1)                        # r(t+1): Task A
    y_rv = y_ret**2                                  # realized-variance proxy: Task B
    # Task C main target: rolling 10th-percentile threshold (known at t)
    tail_thr = btc_ret.rolling(cfg.TAIL_WINDOW, min_periods=120).quantile(cfg.TAIL_QUANTILE)
    y_tail = (y_ret < tail_thr).astype(float)
    # robustness target: the more extreme rolling 5th percentile
    tail_thr_q05 = btc_ret.rolling(cfg.TAIL_WINDOW, min_periods=120).quantile(
        cfg.TAIL_QUANTILE_ROBUST)
    y_tail_q05 = (y_ret < tail_thr_q05).astype(float)

    data = F.copy()
    data["y_ret"] = y_ret
    data["y_rv"] = y_rv
    data["y_tail"] = y_tail
    data["y_tail_q05"] = y_tail_q05
    data["tail_threshold"] = tail_thr
    data["tail_threshold_q05"] = tail_thr_q05
    data["target_date"] = target_date

    # ---- 8. drop burn-in / missing rows --------------------------------------
    n0 = len(data)
    data = data.dropna()
    data["y_tail"] = data["y_tail"].astype(int)
    data["y_tail_q05"] = data["y_tail_q05"].astype(int)
    print(f"\nRows: {n0} calendar days -> {len(data)} usable observations "
          f"({data.index.min().date()} -> {data.index.max().date()})")

    # ---- 9. collinearity screening (VIF) --------------------------------------
    dummies = [c for c in data.columns if c.startswith("dow_")] + ["depeg_dummy"]
    continuous = [c for c in F.columns if c not in dummies]

    vif_before = compute_vif(data[continuous])
    vif_before.to_csv(cfg.TABLES / "t01_vif_before.csv")

    kept = list(continuous)
    dropped = []
    while True:
        vif = compute_vif(data[kept])
        candidates = vif.drop(labels=cfg.VIF_PROTECTED, errors="ignore")
        if candidates.iloc[0] <= cfg.VIF_THRESHOLD:
            break
        worst = candidates.index[0]
        kept.remove(worst)
        dropped.append({"feature": worst, "vif_at_drop": round(float(candidates.iloc[0]), 2)})
        print(f"  VIF screening: dropped '{worst}' (VIF = {candidates.iloc[0]:.1f})")

    vif_after = compute_vif(data[kept])
    vif_after.to_csv(cfg.TABLES / "t01_vif_after.csv")
    pd.DataFrame(dropped).to_csv(cfg.TABLES / "t01_vif_dropped.csv", index=False)

    features = kept + dummies
    print(f"Features: {len(continuous) + len(dummies)} candidates -> "
          f"{len(features)} kept ({len(dropped)} dropped by VIF > {cfg.VIF_THRESHOLD})")

    # ---- 10. splits on the target date ----------------------------------------
    td = data["target_date"]
    data["split"] = np.select(
        [td <= cfg.TRAIN_END,
         (td >= cfg.VAL_START) & (td <= cfg.VAL_END),
         (td >= cfg.TEST_START) & (td <= cfg.TEST_END)],
        ["train", "val", "test"], default="drop")
    data = data[data["split"] != "drop"]

    split_summary = (
        data.groupby("split")
        .agg(n_obs=("y_ret", "size"),
             first_target=("target_date", "min"),
             last_target=("target_date", "max"),
             tail_days_q10=("y_tail", "sum"),
             tail_share_q10_pct=("y_tail", lambda s: round(100 * s.mean(), 2)),
             tail_days_q05=("y_tail_q05", "sum"),
             tail_share_q05_pct=("y_tail_q05", lambda s: round(100 * s.mean(), 2)))
        .loc[["train", "val", "test"]]
    )
    split_summary.to_csv(cfg.TABLES / "t01_split_summary.csv")
    print("\nSplit summary:")
    print(split_summary.to_string())

    # ---- 11. save ---------------------------------------------------------------
    out_cols = features + ["y_ret", "y_rv", "y_tail", "y_tail_q05",
                           "tail_threshold", "tail_threshold_q05",
                           "target_date", "split"]
    data[out_cols].to_csv(cfg.DATA_PROCESSED / "dataset.csv",
                          index=True, index_label="Date")

    meta = {
        "features_continuous": kept,
        "features_dummies": dummies,
        "features_all": features,
        "dropped_by_vif": [d["feature"] for d in dropped],
        "ssi_components": ssi_components,
        "n_obs": len(data),
        "targets": ["y_ret", "y_rv", "y_tail", "y_tail_q05"],
    }
    with open(cfg.DATA_PROCESSED / "feature_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nSaved: dataset.csv ({len(data)} rows, {len(features)} features) "
          f"and feature_meta.json ✓")


if __name__ == "__main__":
    main()
