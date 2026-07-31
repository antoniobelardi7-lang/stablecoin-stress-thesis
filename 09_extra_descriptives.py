"""
09_extra_descriptives.py — Additional descriptive analyses for the thesis.

Thesis role (Ch. 3 and Ch. 6): deeper characterization of the Stablecoin
Stress Index and of the stress episodes, using only the processed dataset:
  1. horizon analysis: how far ahead does SSI predict turbulence?
  2. calendar analysis: tail-risk and volatility by day of the week;
  3. day-by-day anatomy of the three major stress episodes;
  4. the strongest pairwise feature correlations (collinearity map).

Pure pandas/NumPy; requires steps 00-01. Run:  python 09_extra_descriptives.py
"""

import json

import numpy as np
import pandas as pd

import config as cfg


def main() -> None:
    print("=" * 70)
    print("STEP 09 — Extra descriptive analyses (SSI horizons, calendar, events)")
    print("=" * 70)

    data = pd.read_csv(cfg.DATA_PROCESSED / "dataset.csv",
                       index_col="Date", parse_dates=["Date", "target_date"])
    r = 100.0 * data["y_ret"]          # r(t+1) as seen from row t, percent
    absr = r.abs()
    ssi = data["ssi"]

    # ---- 1. SSI horizon analysis -------------------------------------------
    rows = []
    for h in range(1, 6):
        a = absr.shift(-(h - 1))       # |r(t+h)| seen from row t
        ok = ssi.notna() & a.notna()
        hi = a[ok][ssi[ok] >= ssi[ok].quantile(0.9)].mean()
        lo = a[ok][ssi[ok] <= ssi[ok].quantile(0.1)].mean()
        rows.append({"horizon_days": h,
                     "corr_SSI_absret": round(float(ssi[ok].corr(a[ok])), 3),
                     "mean_absret_top_decile_SSI_pct": round(float(hi), 2),
                     "mean_absret_bottom_decile_SSI_pct": round(float(lo), 2),
                     "ratio_top_over_bottom": round(float(hi / lo), 2)})
    horizon = pd.DataFrame(rows)
    horizon.to_csv(cfg.TABLES / "t09_ssi_horizon.csv", index=False)
    print("\nSSI horizon analysis:")
    print(horizon.to_string(index=False))

    # ---- 2. calendar analysis ----------------------------------------------
    dow = data["target_date"].dt.dayofweek
    wd = pd.DataFrame({"dow": dow, "tail": data["y_tail"], "absr": absr, "r": r})
    cal = wd.groupby("dow").agg(
        n_days=("tail", "size"),
        tail_rate_pct=("tail", lambda s: round(100 * s.mean(), 2)),
        mean_absret_pct=("absr", lambda s: round(s.mean(), 2)),
        std_ret_pct=("r", lambda s: round(s.std(), 2)))
    cal.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    cal.to_csv(cfg.TABLES / "t09_weekday_risk.csv")
    print("\nRisk by day of the week (target date):")
    print(cal.to_string())

    # ---- 3. day-by-day event anatomy ----------------------------------------
    windows = {"Terra": ("2022-05-05", "2022-05-16"),
               "FTX": ("2022-11-04", "2022-11-14"),
               "SVB": ("2023-03-08", "2023-03-15")}
    for name, (s, e) in windows.items():
        w = data.loc[s:e, ["ssi", "usdt_dev_abs", "usdc_dev_abs",
                           "usdc_volume_z", "y_ret"]].copy()
        w["btc_ret_next_pct"] = (100 * w["y_ret"]).round(2)
        w = w.drop(columns="y_ret").round(2)
        w.to_csv(cfg.TABLES / f"t09_event_{name.lower()}.csv")
        print(f"\n{name} — day by day:")
        print(w.to_string())

    # ---- 4. strongest pairwise correlations ----------------------------------
    with open(cfg.DATA_PROCESSED / "feature_meta.json") as fh:
        meta = json.load(fh)
    X = data[meta["features_continuous"]]
    c = X.corr()
    ca = c.abs().copy()
    ca.values[np.triu_indices_from(ca, 0)] = np.nan
    top = ca.unstack().dropna().sort_values(ascending=False).head(10)
    out = pd.DataFrame({"feature_1": [i[0] for i in top.index],
                        "feature_2": [i[1] for i in top.index],
                        "corr": [round(float(c.loc[i[1], i[0]]), 3) for i in top.index]})
    out.to_csv(cfg.TABLES / "t09_top_correlations.csv", index=False)
    print("\nStrongest pairwise feature correlations:")
    print(out.to_string(index=False))

    print("\nExtra descriptives complete. ✓")


if __name__ == "__main__":
    main()
