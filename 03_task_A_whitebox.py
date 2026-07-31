"""
03_task_A_whitebox.py — Task A (next-day BTC return, %): WHITE-BOX models.

Models (thesis Ch. 4-5):
  benchmarks:  zero forecast (random walk), training mean, AR(1)
  1. OLS with Newey-West (HAC) standard errors  -> full coefficient table
  2. Ridge regression   (lambda by expanding-window CV)
  3. Lasso regression   (lambda by expanding-window CV, variable selection)
  4. ARIMAX             (order by AIC, exogenous stress + macro regressors)
  5. Splines / GAM      (natural-spline basis on key variables + ridge)

Protocol: models are fitted on the TRAIN set only; hyperparameters chosen by
expanding-window time-series CV inside train; the leaderboard here shows the
VALIDATION month (Feb 2026). Test-month (Mar 2026) predictions are generated
and stored but NOT evaluated until step 07 (the test set is touched once).

Run:  python 03_task_A_whitebox.py
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, Lasso, lasso_path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer

import config as cfg
import model_utils as mu

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEED)

TASK = "taskA"
LB_LAGS = [7, 14, 21]


def ljung_box_rows(model_name: str, resid, model_df: int = 0) -> list:
    """Ljung-Box test rows. H0: no residual autocorrelation
    (p > 0.05 -> the model has captured the time dependence)."""
    resid = pd.Series(resid).dropna()
    lb = acorr_ljungbox(resid, lags=LB_LAGS, model_df=model_df, return_df=True)
    out = []
    for lag, row in lb.iterrows():
        p = float(row["lb_pvalue"])
        out.append({"model": model_name, "lag": int(lag),
                    "LB_stat": round(float(row["lb_stat"]), 2),
                    "p_value": round(p, 4),
                    "no_autocorr_5pct": "yes" if p > 0.05 else "no"})
    return out


def main() -> None:
    print("=" * 70)
    print("STEP 03 — Task A (next-day BTC return): white-box models")
    print("=" * 70)

    data, meta = mu.load_dataset()
    parts = mu.get_xy(data, meta, target="y_ret_pct")
    X_tr, y_tr, d_tr, td_tr = parts["train"]
    X_va, y_va, d_va, td_va = parts["val"]
    X_te, y_te, d_te, td_te = parts["test"]
    train_mean = float(y_tr.mean())
    rows = []

    def evaluate(name, pred_va, pred_te, extra=""):
        m = mu.regression_metrics(y_va, pred_va, train_mean)
        rows.append({"model": name, **m, "hyperparams": extra})
        mu.save_predictions(TASK, name, {
            "val": (td_va, y_va, pred_va), "test": (td_te, y_te, pred_te)})

    # ---- benchmarks ---------------------------------------------------------
    evaluate("bench_zero", np.zeros(len(y_va)), np.zeros(len(y_te)))
    evaluate("bench_mean", np.full(len(y_va), train_mean), np.full(len(y_te), train_mean))

    ar1 = sm.OLS(y_tr, sm.add_constant(X_tr[["btc_ret_lag1"]])).fit()
    evaluate("bench_AR1",
             ar1.predict(sm.add_constant(X_va[["btc_ret_lag1"]])),
             ar1.predict(sm.add_constant(X_te[["btc_ret_lag1"]])))

    # ---- 1. OLS with HAC (Newey-West) standard errors -----------------------
    print("\n[OLS] fitting with HAC standard errors ...")
    Xc_tr = sm.add_constant(X_tr)
    ols = sm.OLS(y_tr, Xc_tr).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    coef_table = pd.DataFrame({
        "coef": ols.params, "HAC_se": ols.bse,
        "t_stat": ols.tvalues, "p_value": ols.pvalues,
    }).round(4)
    coef_table.to_csv(cfg.TABLES / "t03_ols_coefficients.csv")
    print(f"  R2 in-sample: {ols.rsquared:.4f} | significant at 5%: "
          f"{(ols.pvalues.drop('const') < 0.05).sum()} of {len(ols.params) - 1}")
    evaluate("OLS",
             ols.predict(sm.add_constant(X_va, has_constant="add")),
             ols.predict(sm.add_constant(X_te, has_constant="add")))

    # residual autocorrelation diagnostics (Ljung-Box, H0: no autocorrelation)
    lb_rows = ljung_box_rows("OLS residuals", ols.resid)
    print("  Ljung-Box on OLS residuals: " + ", ".join(
        f"lag {r['lag']}: p={r['p_value']}" for r in lb_rows))

    # ---- 2. Ridge ------------------------------------------------------------
    print("\n[Ridge] tuning lambda by expanding-window CV ...")
    pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge())])
    grid = {"m__alpha": np.logspace(-1, 4, 30)}
    best, bp, cv_mse = mu.grid_search_ts(pipe, grid, X_tr, y_tr)
    print(f"  best alpha = {bp['m__alpha']:.3g} | CV MSE = {cv_mse:.4f}")
    evaluate("Ridge", best.predict(X_va), best.predict(X_te),
             f"alpha={bp['m__alpha']:.3g}")
    ridge_alpha = bp["m__alpha"]

    # ---- 3. Lasso --------------------------------------------------------------
    print("\n[Lasso] tuning lambda by expanding-window CV ...")
    pipe = Pipeline([("sc", StandardScaler()), ("m", Lasso(max_iter=100_000))])
    grid = {"m__alpha": np.logspace(-4, 0.5, 30)}
    best, bp, cv_mse = mu.grid_search_ts(pipe, grid, X_tr, y_tr)
    lasso_coefs = pd.Series(best.named_steps["m"].coef_, index=X_tr.columns)
    n_sel = int((lasso_coefs != 0).sum())
    print(f"  best alpha = {bp['m__alpha']:.3g} | CV MSE = {cv_mse:.4f} "
          f"| selected {n_sel}/{len(lasso_coefs)} variables")
    lasso_coefs[lasso_coefs != 0].round(4).sort_values().to_csv(
        cfg.TABLES / "t03_lasso_selected.csv")
    evaluate("Lasso", best.predict(X_va), best.predict(X_te),
             f"alpha={bp['m__alpha']:.3g}, k={n_sel}")

    # lasso coefficient path figure
    sc = StandardScaler().fit(X_tr)
    alphas, coefs, _ = lasso_path(sc.transform(X_tr), y_tr,
                                  alphas=np.logspace(-4, 0.5, 60))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, col in enumerate(X_tr.columns):
        lw, alpha_ln = (2.0, 1.0) if col == "ssi" else (0.8, 0.5)
        ax.plot(np.log10(alphas), coefs[i], lw=lw, alpha=alpha_ln,
                label="SSI" if col == "ssi" else None, color="red" if col == "ssi" else None)
    ax.axvline(np.log10(bp["m__alpha"]), ls="--", color="black", lw=1,
               label=r"CV-chosen $\lambda$")
    ax.set_xlabel(r"$\log_{10}(\lambda)$")
    ax.set_ylabel("standardized coefficient")
    ax.set_title("Lasso coefficient paths — Task A (SSI highlighted)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f03_lasso_path.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # ---- 4. ARIMAX ---------------------------------------------------------------
    # order selection reported under THREE information criteria (AIC, BIC, HQC);
    # the order chosen is the one preferred by the majority of the criteria
    print("\n[ARIMAX] selecting (p,q) by AIC / BIC / HQC ...")
    exog_wanted = ["ssi", "usdt_dev_abs", "usdc_dev_abs", "vix_level",
                   "dxy_ret_lag1", "gld_ret_lag1"]
    exog_cols = [c for c in exog_wanted if c in X_tr.columns]
    y_all = pd.concat([y_tr, y_va, y_te]).reset_index(drop=True)
    X_all = pd.concat([X_tr, X_va, X_te])[exog_cols].reset_index(drop=True)
    n_tr, n_va = len(y_tr), len(y_va)

    crit_rows, fits = [], {}
    for p in range(3):
        for q in range(3):
            if p == q == 0:
                continue
            try:
                mod = sm.tsa.SARIMAX(y_all[:n_tr], exog=X_all[:n_tr],
                                     order=(p, 0, q), trend="c")
                res = mod.fit(disp=False, maxiter=500)
                fits[(p, q)] = res
                crit_rows.append({"p": p, "q": q, "AIC": round(res.aic, 1),
                                  "BIC": round(res.bic, 1),
                                  "HQC": round(res.hqic, 1)})
            except Exception as e:  # noqa: BLE001
                crit_rows.append({"p": p, "q": q, "AIC": f"failed: {e}",
                                  "BIC": "", "HQC": ""})
    crit = pd.DataFrame([r for r in crit_rows if not isinstance(r["AIC"], str)])
    best_by = {c: (int(crit.loc[crit[c].idxmin(), "p"]),
                   int(crit.loc[crit[c].idxmin(), "q"])) for c in ["AIC", "BIC", "HQC"]}
    votes = pd.Series(list(best_by.values())).value_counts()
    chosen_pq = votes.index[0]                      # majority (AIC breaks ties)
    best_order = (chosen_pq[0], 0, chosen_pq[1])
    best_fit = fits[chosen_pq]
    for r in crit_rows:
        r["chosen"] = "<-- selected" if (r["p"], r["q"]) == chosen_pq else ""
    pd.DataFrame(crit_rows).to_csv(cfg.TABLES / "t03_arimax_criteria.csv", index=False)
    print("  best by criterion: " + ", ".join(f"{c}: {o}" for c, o in best_by.items()))
    print(f"  chosen order = {best_order} "
          f"(preferred by {votes.iloc[0]} of 3 criteria)")
    with open(cfg.TABLES / "t03_arimax_summary.txt", "w") as fh:
        fh.write(best_fit.summary().as_text())

    # Ljung-Box on ARIMAX residuals (accounting for p+q estimated ARMA terms)
    lb_rows += ljung_box_rows("ARIMAX residuals", best_fit.resid,
                              model_df=best_order[0] + best_order[2])
    print("  Ljung-Box on ARIMAX residuals: " + ", ".join(
        f"lag {r['lag']}: p={r['p_value']}" for r in lb_rows[-len(LB_LAGS):]))

    # one-step-ahead out-of-sample predictions with parameters fixed at the
    # training estimates (statsmodels 'apply' pattern)
    res_all = best_fit.apply(y_all, exog=X_all)
    pred_all = res_all.get_prediction(start=n_tr, end=len(y_all) - 1).predicted_mean
    evaluate("ARIMAX", pred_all[:n_va].to_numpy(), pred_all[n_va:].to_numpy(),
             f"order={best_order}, exog={len(exog_cols)}")

    # ---- 5. GAM: natural-spline basis + ridge --------------------------------------
    print("\n[GAM/splines] fitting additive spline model ...")
    spline_wanted = ["ssi", "vix_level", "btc_vol_30d", "btc_ret_lag1",
                     "usdt_dev_abs", "usdc_dev_abs"]
    spline_vars = [c for c in spline_wanted if c in X_tr.columns]
    linear_vars = [c for c in X_tr.columns if c not in spline_vars]
    ct = ColumnTransformer([
        ("spl", Pipeline([("sc", StandardScaler()),
                          ("sp", SplineTransformer(n_knots=6, degree=3))]), spline_vars),
        ("lin", StandardScaler(), linear_vars),
    ])
    pipe = Pipeline([("ct", ct), ("m", Ridge())])
    grid = {"m__alpha": np.logspace(-1, 3, 20)}
    gam, bp, cv_mse = mu.grid_search_ts(pipe, grid, X_tr, y_tr)
    print(f"  best alpha = {bp['m__alpha']:.3g} | CV MSE = {cv_mse:.4f} "
          f"| spline terms on: {spline_vars}")
    evaluate("GAM_splines", gam.predict(X_va), gam.predict(X_te),
             f"alpha={bp['m__alpha']:.3g}")

    # partial-effect curves (other variables held at the training median)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    ref = X_tr.median()
    for ax, var in zip(axes.ravel(), spline_vars):
        lo, hi = X_tr[var].quantile(0.01), X_tr[var].quantile(0.99)
        gx = np.linspace(lo, hi, 80)
        Xg = pd.DataFrame([ref] * len(gx))
        Xg[var] = gx
        py = gam.predict(Xg[X_tr.columns])
        ax.plot(gx, py - py.mean(), lw=1.8, color="tab:red")
        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.set_title(var)
        ax.set_ylabel("partial effect on r(t+1) (%)")
    fig.suptitle("GAM partial effects — Task A", y=1.01)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f03_gam_partial_effects.png", dpi=cfg.FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)

    # ---- residual-diagnostics table ---------------------------------------------------
    lb = pd.DataFrame(lb_rows)
    lb.to_csv(cfg.TABLES / "t03_ljungbox_residuals.csv", index=False)
    print("\nLjung-Box residual diagnostics saved (H0: no autocorrelation):")
    print(lb.to_string(index=False))

    # ---- leaderboard (validation month only) ----------------------------------------
    mu.save_leaderboard(TASK, rows, "t03_whitebox_validation.csv")
    print("\nWhite-box models done. Predictions stored for step 07. ✓")

    # keep the CV-chosen ridge alpha available to step 08 (interpretation)
    pd.Series({"ridge_alpha": ridge_alpha}).to_csv(cfg.TABLES / "t03_meta.csv")


if __name__ == "__main__":
    main()
