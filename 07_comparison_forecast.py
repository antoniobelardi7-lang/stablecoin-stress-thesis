"""
07_comparison_forecast.py — Final model comparison and the March 2026 forecast.

This is the only script that looks at the TEST month (March 2026).

  1. Rebuilds leaderboards for Tasks A, B, C on validation AND test from the
     stored predictions (steps 03-06).
  2. Diebold-Mariano tests: Task A vs the zero forecast (squared-error loss),
     Task B vs GARCH(1,1) (QLIKE loss).
  3. Selects the champion per task on the VALIDATION month and reports its
     test performance (honest protocol: test is never used for selection).
  4. The "March 2026" figure: actual daily BTC returns vs champion return
     forecast, volatility band from the champion variance model, and crash
     alerts from the champion classifier.

Run:  python 07_comparison_forecast.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import config as cfg
import model_utils as mu

EPS = 1e-8


# ---------------------------------------------------------------- helpers ----
def load_preds(task: str) -> dict:
    out = {}
    for f in sorted(mu.PREDICTIONS.glob(f"{task}_*.csv")):
        name = f.stem.replace(f"{task}_", "")
        if name.startswith("q05_"):
            # robustness-target predictions (5th percentile, script 06): a
            # different y — must not compete in the main-target leaderboard
            continue
        out[name] = pd.read_csv(f, parse_dates=["target_date"])
    return out


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray, nw_lags: int = 3):
    """Diebold-Mariano test with Newey-West variance and Harvey correction.
    H0: equal predictive accuracy. Negative stat = model beats benchmark."""
    d = loss_model - loss_bench
    T = len(d)
    dbar = d.mean()
    gamma0 = np.sum((d - dbar) ** 2) / T
    var = gamma0
    for k in range(1, min(nw_lags, T - 1) + 1):
        gk = np.sum((d[k:] - dbar) * (d[:-k] - dbar)) / T
        var += 2 * (1 - k / (nw_lags + 1)) * gk
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var / T)
    harvey = np.sqrt((T + 1 - 2 * 1 + 1 * 0 / T) / T)   # h=1
    dm *= harvey
    p = 2 * stats.t.sf(abs(dm), df=T - 1)
    return float(dm), float(p)


def split_frames(df: pd.DataFrame):
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    return va, te


def main() -> None:
    print("=" * 70)
    print("STEP 07 — Final comparison and the March 2026 forecast (TEST unveiled)")
    print("=" * 70)

    champions = {}

    # ================= TASK A ==============================================
    predsA = load_preds("taskA")
    train_mean = None  # recompute for R2_mean
    data, meta = mu.load_dataset()
    train_mean = float(data.loc[data["split"] == "train", "y_ret_pct"].mean())

    rowsA, dm_rows = [], []
    va0, te0 = split_frames(predsA["bench_zero"])
    for name, df in predsA.items():
        va, te = split_frames(df)
        m_va = mu.regression_metrics(va["y_true"], va["y_pred"], train_mean)
        m_te = mu.regression_metrics(te["y_true"], te["y_pred"], train_mean)
        rowsA.append({"model": name,
                      "val_MSE": m_va["MSE"], "val_R2_zero": m_va["R2_zero"],
                      "val_DirAcc": m_va["DirAcc"],
                      "test_MSE": m_te["MSE"], "test_R2_zero": m_te["R2_zero"],
                      "test_DirAcc": m_te["DirAcc"]})
        if not name.startswith("bench"):
            for split_name, mdf, bdf in [("val", va, va0), ("test", te, te0)]:
                lm = (mdf["y_true"] - mdf["y_pred"]).to_numpy() ** 2
                lb = (bdf["y_true"] - bdf["y_pred"]).to_numpy() ** 2
                dm, p = dm_test(lm, lb)
                dm_rows.append({"task": "A", "model": name, "benchmark": "zero",
                                "split": split_name, "loss": "squared error",
                                "DM_stat": round(dm, 3) if dm == dm else np.nan,
                                "p_value": round(p, 4) if p == p else np.nan})
    lbA = pd.DataFrame(rowsA).sort_values("val_MSE").round(4)
    lbA.to_csv(cfg.TABLES / "t07_final_leaderboard_taskA.csv", index=False)
    champA = lbA[~lbA["model"].str.startswith("bench")].iloc[0]["model"]
    champions["A (returns)"] = champA
    print("\nTask A final leaderboard (sorted by validation MSE):")
    print(lbA.to_string(index=False))

    # ================= TASK B ==============================================
    predsB = load_preds("taskB")
    rowsB = []
    bench_name = "GARCH11"
    vb, tb = split_frames(predsB[bench_name])
    for name, df in predsB.items():
        va, te = split_frames(df)
        def _q(f):  # qlike
            rv = np.maximum(f["y_true"].to_numpy(), EPS)
            v = np.maximum(f["y_pred"].to_numpy(), EPS)
            return rv / v - np.log(rv / v) - 1.0
        rowsB.append({"model": name,
                      "val_MSE": float(np.mean((va["y_true"] - va["y_pred"]) ** 2)),
                      "val_QLIKE": float(np.mean(_q(va))),
                      "test_MSE": float(np.mean((te["y_true"] - te["y_pred"]) ** 2)),
                      "test_QLIKE": float(np.mean(_q(te)))})
        if name != bench_name:
            for split_name, mdf, bdf in [("val", va, vb), ("test", te, tb)]:
                dm, p = dm_test(_q(mdf), _q(bdf))
                dm_rows.append({"task": "B", "model": name, "benchmark": bench_name,
                                "split": split_name, "loss": "QLIKE",
                                "DM_stat": round(dm, 3) if dm == dm else np.nan,
                                "p_value": round(p, 4) if p == p else np.nan})
    lbB = pd.DataFrame(rowsB).sort_values("val_QLIKE").round(4)
    lbB.to_csv(cfg.TABLES / "t07_final_leaderboard_taskB.csv", index=False)
    champB = lbB[~lbB["model"].str.startswith("bench")].iloc[0]["model"]
    champions["B (volatility)"] = champB
    print("\nTask B final leaderboard (sorted by validation QLIKE):")
    print(lbB.to_string(index=False))

    # ================= TASK C ==============================================
    predsC = load_preds("taskC")
    rowsC = []
    for name, df in predsC.items():
        va, te = split_frames(df)
        m_va = mu.classification_metrics(va["y_true"].astype(int), va["y_pred"])
        m_te = mu.classification_metrics(te["y_true"].astype(int), te["y_pred"])
        rowsC.append({"model": name,
                      "val_AUC": m_va["AUC"], "val_error": m_va["error_rate"],
                      "val_F1": m_va["F1"],
                      "test_AUC": m_te["AUC"], "test_error": m_te["error_rate"],
                      "test_F1": m_te["F1"]})
    lbC = pd.DataFrame(rowsC).sort_values("val_AUC", ascending=False).round(4)
    lbC.to_csv(cfg.TABLES / "t07_final_leaderboard_taskC.csv", index=False)
    champC = lbC[~lbC["model"].str.startswith("bench")].iloc[0]["model"]
    champions["C (crash risk)"] = champC
    print("\nTask C final leaderboard (sorted by validation AUC):")
    print(lbC.to_string(index=False))

    # ---- DM tests and champions -------------------------------------------
    pd.DataFrame(dm_rows).to_csv(cfg.TABLES / "t07_dm_tests.csv", index=False)
    ch = pd.Series(champions, name="champion")
    ch.to_csv(cfg.TABLES / "t07_champions.csv")
    print("\nChampions (selected on validation):")
    print(ch.to_string())

    # ============ Task A out-of-sample plots (validation + test) ============
    show_models = [m for m in [champA, "OLS", "GAM_splines"] if m in predsA]
    show_models = list(dict.fromkeys(show_models))          # unique, keep order
    base = pd.concat(split_frames(predsA["bench_zero"])).sort_values("target_date")

    # 1. actual vs predicted returns
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(base["target_date"], base["y_true"], width=0.7, color="lightsteelblue",
           label="actual BTC daily return")
    for mdl, color in zip(show_models, ["tab:red", "tab:green", "tab:purple"]):
        df = pd.concat(split_frames(predsA[mdl])).sort_values("target_date")
        ax.plot(df["target_date"], df["y_pred"], "o-", ms=2.5, lw=1.1,
                color=color, label=f"{mdl} forecast")
    ax.axvline(pd.Timestamp(cfg.TEST_START), color="black", ls="--", lw=1)
    ax.text(pd.Timestamp(cfg.TEST_START), ax.get_ylim()[1] * 0.9,
            "  test (Mar 2026)", fontsize=9)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("daily log return (%)")
    ax.set_title("Task A out of sample: actual vs predicted returns "
                 "(validation + test)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f07_taskA_actual_vs_predicted.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # 2. forecast errors over time
    fig, ax = plt.subplots(figsize=(12, 5))
    dfc = pd.concat(split_frames(predsA[champA])).sort_values("target_date")
    err_c = dfc["y_true"] - dfc["y_pred"]
    ax.bar(dfc["target_date"], err_c, width=0.7, color="indianred", alpha=0.8,
           label=f"forecast error, {champA} (champion)")
    if "OLS" in predsA:
        dfo = pd.concat(split_frames(predsA["OLS"])).sort_values("target_date")
        ax.plot(dfo["target_date"], dfo["y_true"] - dfo["y_pred"], "o-", ms=2.5,
                lw=1.0, color="tab:blue", label="forecast error, OLS")
    ax.axvline(pd.Timestamp(cfg.TEST_START), color="black", ls="--", lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("error = actual − predicted (%)")
    ax.set_title("Task A forecast errors over time (validation + test)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f07_taskA_forecast_errors.png", dpi=cfg.FIG_DPI)
    plt.close(fig)
    print("\nTask A out-of-sample plots saved.")

    # ================= the March 2026 figure ================================
    _, teA = split_frames(predsA[champA])
    _, teB = split_frames(predsB[champB])
    _, teC = split_frames(predsC[champC])
    dates = teA["target_date"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(dates, teA["y_true"], width=0.7, color="lightsteelblue",
           label="actual BTC daily return")
    ax.plot(dates, teA["y_pred"], "o-", color="tab:red", ms=4, lw=1.4,
            label=f"return forecast ({champA})")
    vol = np.sqrt(np.maximum(teB["y_pred"].to_numpy(), 0))
    ax.fill_between(dates, -2 * vol, 2 * vol, color="orange", alpha=0.18,
                    label=f"±2σ band ({champB})")
    alert = teC["y_pred"].to_numpy() >= 0.5
    if alert.any():
        ax.scatter(dates[alert], np.full(alert.sum(), float(ax.get_ylim()[0]) * 0.9),
                   marker="^", color="darkred", s=60,
                   label=f"crash alert ({champC}, p≥0.5)")
    tail_true = teC["y_true"].to_numpy().astype(bool)
    if tail_true.any():
        for dt in dates[tail_true]:
            ax.axvline(dt, color="darkred", lw=0.8, ls=":", alpha=0.7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("daily log return (%)")
    ax.set_title("The March 2026 test: actuals vs model forecasts")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f07_march2026_forecast.png", dpi=cfg.FIG_DPI)
    plt.close(fig)
    print("\nMarch-2026 figure saved. Comparison complete. ✓")


if __name__ == "__main__":
    main()
