"""
05_task_B_volatility.py — Task B: forecasting next-day BTC volatility.

Target: realized-variance proxy rv(t+1) = r(t+1)^2 with r in percent (%^2).

White box (variance models on the return series):
  1. GARCH(1,1)        (arch package, Student-t errors)
  2. GJR-GARCH(1,1,1)  (leverage/asymmetry effect)
  3. EGARCH(1,1)       (log-variance, asymmetry)
  4. GARCH-X(1,1)      (OWN implementation by MLE: lagged stablecoin stress
                        enters the variance equation; likelihood-ratio test
                        answers "does stablecoin stress drive BTC variance?")
Black box (ML on the same feature set as Task A):
  5. Random Forest
  6. XGBoost

Benchmarks: rolling 30-day variance; constant train variance.
Losses: MSE and QLIKE (robust to noisy volatility proxies).

Protocol as in steps 03-04: parameters estimated on train, one-step-ahead
out-of-sample forecasts for validation and test with fixed parameters.

Run:  python 05_task_B_volatility.py
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from scipy import optimize, stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.ensemble import RandomForestRegressor

import boosting
import config as cfg
import model_utils as mu

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEED)

TASK = "taskB"
EPS = 1e-8


LB_LAGS = [7, 14, 21]


def ljung_box_rows(model_name: str, series, label: str) -> list:
    """Ljung-Box rows on (squared) standardized residuals.
    H0: no autocorrelation left (p > 0.05 = the model captured the dynamics)."""
    s = pd.Series(series).dropna()
    lb = acorr_ljungbox(s, lags=LB_LAGS, return_df=True)
    out = []
    for lag, row in lb.iterrows():
        p = float(row["lb_pvalue"])
        out.append({"model": model_name, "series": label, "lag": int(lag),
                    "LB_stat": round(float(row["lb_stat"]), 2),
                    "p_value": round(p, 4),
                    "no_autocorr_5pct": "yes" if p > 0.05 else "no"})
    return out


def qlike(rv_true, var_pred) -> float:
    rv = np.maximum(np.asarray(rv_true, dtype=float), EPS)
    v = np.maximum(np.asarray(var_pred, dtype=float), EPS)
    return float(np.mean(rv / v - np.log(rv / v) - 1.0))


# ---------------------------------------------------------------------------
# own GARCH(1,1) and GARCH-X(1,1) by maximum likelihood (normal errors)
# variance equation: s2_t = omega + alpha*e2_{t-1} + beta*s2_{t-1} [+ pi*x_{t-1}]
# ---------------------------------------------------------------------------
def _garch_filter(params, r, x=None):
    if x is None:
        mu_, omega, alpha, beta = params
        pi = 0.0
        x = np.zeros_like(r)
    else:
        mu_, omega, alpha, beta, pi = params
    e = r - mu_
    s2 = np.empty_like(r)
    s2[0] = np.var(e)
    for t in range(1, len(r)):
        s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1] + pi * x[t - 1]
        s2[t] = max(s2[t], EPS)
    return e, s2


def _garch_negll(params, r, x=None):
    e, s2 = _garch_filter(params, r, x)
    return 0.5 * np.sum(np.log(2 * np.pi * s2) + e**2 / s2)


def fit_garch_mle(r, x=None):
    """Fit GARCH(1,1) (x=None) or GARCH-X(1,1) by MLE. r in percent."""
    v = np.var(r)
    p0 = [np.mean(r), 0.05 * v, 0.10, 0.85]
    bounds = [(-2, 2), (1e-6, 10 * v), (1e-6, 0.999), (1e-6, 0.999)]
    if x is not None:
        p0 += [0.01]
        bounds += [(0.0, 10 * v)]
    res = optimize.minimize(_garch_negll, p0, args=(r, x), bounds=bounds,
                            method="L-BFGS-B",
                            options={"maxiter": 2000, "ftol": 1e-10})
    return res


def main() -> None:
    print("=" * 70)
    print("STEP 05 — Task B (next-day BTC variance): GARCH family vs ML")
    print("=" * 70)

    data, meta = mu.load_dataset()
    parts = mu.get_xy(data, meta, target="y_rv_pct2")
    X_tr, y_tr, d_tr, td_tr = parts["train"]
    X_va, y_va, d_va, td_va = parts["val"]
    X_te, y_te, d_te, td_te = parts["test"]

    # r(t) in percent, indexed by the feature date t (btc_ret_lag1 = r(t))
    r_all = 100.0 * data["btc_ret_lag1"]
    n_tr, n_va, n_te = len(y_tr), len(y_va), len(y_te)
    rows = []

    def evaluate(name, var_va, var_te, extra=""):
        var_va = np.maximum(np.asarray(var_va, dtype=float), EPS)
        var_te = np.maximum(np.asarray(var_te, dtype=float), EPS)
        rows.append({"model": name,
                     "MSE": float(np.mean((y_va - var_va) ** 2)),
                     "MAE": float(np.mean(np.abs(y_va - var_va))),
                     "QLIKE": qlike(y_va, var_va),
                     "hyperparams": extra})
        mu.save_predictions(TASK, name, {
            "val": (td_va, y_va, var_va), "test": (td_te, y_te, var_te)})

    # ---- benchmarks ----------------------------------------------------------
    roll_var = (r_all.rolling(30).var())          # variance of past 30 returns
    evaluate("bench_roll30", roll_var.loc[d_va].to_numpy(),
             roll_var.loc[d_te].to_numpy())
    evaluate("bench_const", np.full(n_va, float(y_tr.mean())),
             np.full(n_te, float(y_tr.mean())))

    # ---- 1-3. arch-package GARCH family --------------------------------------
    garch_params_rows, lb_rows = [], []
    specs = {
        "GARCH11": {"vol": "GARCH", "p": 1, "o": 0, "q": 1},
        "GJR-GARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
        "EGARCH": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1},
    }
    for name, spec in specs.items():
        print(f"\n[{name}] estimating on train, forecasting val+test ...")
        am = arch_model(r_all, mean="Constant", dist="t", rescale=False, **spec)
        res = am.fit(last_obs=d_tr[-1], disp="off")
        fc = res.forecast(horizon=1, start=d_va[0], reindex=True)
        var_fc = fc.variance["h.1"]
        evaluate(name, var_fc.loc[d_va].to_numpy(), var_fc.loc[d_te].to_numpy(),
                 f"persistence={float(res.params.get('alpha[1]', 0) + res.params.get('beta[1]', 0)):.3f}")
        prow = {"model": name, "loglik": round(float(res.loglikelihood), 1)}
        prow.update({k: round(float(v), 4) for k, v in res.params.items()})
        garch_params_rows.append(prow)
        # Ljung-Box diagnostics on standardized and squared standardized residuals
        z = res.std_resid.dropna()
        lb_rows += ljung_box_rows(name, z, "std. residuals")
        lb_rows += ljung_box_rows(name, z**2, "squared std. residuals")
        if name == "GARCH11":
            garch11_res = res

    # ---- 4. own GARCH(1,1) and GARCH-X(1,1) with lagged SSI -------------------
    print("\n[GARCH-X] own MLE with lagged SSI in the variance equation ...")
    r_tr = r_all.loc[d_tr].to_numpy()
    ssi_pos_all = np.maximum(data["ssi"], 0.0)      # stress component (>= 0)
    x_tr = ssi_pos_all.loc[d_tr].to_numpy()

    fit0 = fit_garch_mle(r_tr)                       # plain GARCH, normal
    fitx = fit_garch_mle(r_tr, x_tr)                 # GARCH-X
    if fit0.success and fitx.success:
        ll0, llx = -fit0.fun, -fitx.fun
        lr_stat = 2.0 * (llx - ll0)
        lr_p = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))
        mu_, omega, alpha, beta, pi = fitx.x
        print(f"  GARCH-X: omega={omega:.4f} alpha={alpha:.4f} beta={beta:.4f} "
              f"pi(SSI)={pi:.4f}")
        print(f"  LR test GARCH-X vs GARCH: stat={lr_stat:.2f}, p={lr_p:.4f}")
        garch_params_rows.append({
            "model": "GARCH-X (own MLE)", "loglik": round(llx, 1),
            "mu": round(mu_, 4), "omega": round(omega, 4),
            "alpha[1]": round(alpha, 4), "beta[1]": round(beta, 4),
            "pi_SSI": round(pi, 4), "LR_stat_vs_GARCH": round(lr_stat, 2),
            "LR_pvalue": round(lr_p, 4)})

        # one-step OOS forecasts with fixed parameters (filter on full sample)
        r_full = r_all.to_numpy()
        x_full = ssi_pos_all.to_numpy()
        _, s2_full = _garch_filter(fitx.x, r_full, x_full)
        s2 = pd.Series(np.empty(len(r_full)), index=r_all.index)
        # s2_full[t] is the variance OF r(t); the forecast made at t for t+1:
        e_full = r_full - fitx.x[0]
        s2_next = fitx.x[1] + fitx.x[2] * e_full**2 + fitx.x[3] * s2_full + fitx.x[4] * x_full
        s2 = pd.Series(s2_next, index=r_all.index)
        evaluate("GARCH-X_ssi", s2.loc[d_va].to_numpy(), s2.loc[d_te].to_numpy(),
                 f"pi={pi:.4f}, LR p={lr_p:.3f}")
    else:
        print("  [!] MLE did not converge — GARCH-X skipped "
              f"(garch ok={fit0.success}, garch-x ok={fitx.success})")

    if fit0.success and fitx.success:
        # Ljung-Box on the GARCH-X standardized residuals (training window)
        e_tr, s2_tr = _garch_filter(fitx.x, r_tr, x_tr)
        z_x = e_tr / np.sqrt(s2_tr)
        lb_rows += ljung_box_rows("GARCH-X (own MLE)", z_x, "std. residuals")
        lb_rows += ljung_box_rows("GARCH-X (own MLE)", z_x**2,
                                  "squared std. residuals")

        # full inference for the GARCH-X: SEs from the numerical Hessian of
        # the negative log-likelihood (observed information matrix)
        def _num_hessian(fun, x0, eps=1e-4):
            n = len(x0)
            H = np.zeros((n, n))
            for a in range(n):
                for b in range(a, n):
                    ha = eps * max(1.0, abs(x0[a]))
                    hb = eps * max(1.0, abs(x0[b]))
                    ea = np.zeros(n); eb = np.zeros(n)
                    ea[a] = ha; eb[b] = hb
                    H[a, b] = H[b, a] = (fun(x0+ea+eb) - fun(x0+ea-eb)
                                         - fun(x0-ea+eb) + fun(x0-ea-eb)) / (4*ha*hb)
            return H

        try:
            Hx = _num_hessian(lambda th: _garch_negll(th, r_tr, x_tr), fitx.x)
            se = np.sqrt(np.diag(np.linalg.inv(Hx)))
            zst = fitx.x / se
            pv = 2 * stats.norm.sf(np.abs(zst))
            infx = pd.DataFrame({"coef": fitx.x, "std_err": se, "z": zst,
                                 "p_value": pv},
                                index=["mu", "omega", "alpha", "beta", "pi_SSI"]
                                ).round(4)
            infx.to_csv(cfg.TABLES / "t05_garchx_inference.csv")
            print("\n  GARCH-X full inference (observed-information SEs; "
                  "pi is a boundary parameter, two-sided p conservative):")
            print(infx.to_string())
        except np.linalg.LinAlgError:
            print("  [!] Hessian not invertible — GARCH-X SEs skipped")

    pd.DataFrame(garch_params_rows).to_csv(cfg.TABLES / "t05_garch_parameters.csv",
                                           index=False)
    lb = pd.DataFrame(lb_rows)
    lb.to_csv(cfg.TABLES / "t05_ljungbox_stdresid.csv", index=False)
    print("\nLjung-Box diagnostics (H0: no autocorrelation):")
    print(lb.to_string(index=False))

    # ---- 5-6. ML on the realized-variance proxy ---------------------------------
    print("\n[Random Forest] tuning on variance target ...")
    grid = {"max_features": ["sqrt", 0.33], "min_samples_leaf": [5, 20, 50]}
    rf, bp, cv_mse = mu.grid_search_ts(
        RandomForestRegressor(n_estimators=400, random_state=cfg.SEED, n_jobs=-1),
        grid, X_tr, y_tr)
    print(f"  best = {bp}")
    evaluate("RandomForest", rf.predict(X_va), rf.predict(X_te), str(bp))

    print(f"\n[{boosting.BOOST_NAME}] tuning on variance target ...")
    xgb, bp, cv_mse = mu.grid_search_ts(
        boosting.make_regressor(cfg.SEED), boosting.GRID, X_tr, y_tr)
    print(f"  best = {bp}")
    evaluate(boosting.BOOST_NAME, xgb.predict(X_va), xgb.predict(X_te), str(bp))

    # ---- figures -------------------------------------------------------------------
    # conditional volatility (GARCH11) vs |returns|, full sample
    cond_vol = garch11_res.conditional_volatility
    fig, ax = plt.subplots(figsize=cfg.FIG_SIZE)
    ax.plot(r_all.index, r_all.abs(), lw=0.5, color="grey", alpha=0.6,
            label="|BTC daily return| (%)")
    ax.plot(cond_vol.index, cond_vol, lw=1.2, color="tab:red",
            label="GARCH(1,1) conditional volatility (%)")
    for label, (s, e) in cfg.EVENTS.items():
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="red", alpha=0.15)
    ax.set_title("BTC volatility clustering and GARCH(1,1) fit")
    ax.set_ylabel("daily %")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f05_garch_conditional_vol.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # out-of-sample zoom: Feb-Mar 2026
    fig, ax = plt.subplots(figsize=cfg.FIG_SIZE)
    oos_dates = list(td_va) + list(td_te)
    ax.plot(oos_dates, np.sqrt(np.concatenate([y_va, y_te])), "o-", ms=3,
            lw=0.8, color="grey", label="realized |return| (%)")
    for mdl in ["GARCH11", "GARCH-X_ssi", boosting.BOOST_NAME]:
        f = mu.PREDICTIONS / f"{TASK}_{mdl}.csv"
        if f.exists():
            p = pd.read_csv(f, parse_dates=["target_date"])
            ax.plot(p["target_date"], np.sqrt(np.maximum(p["y_pred"], 0)),
                    lw=1.3, label=f"{mdl} forecast vol")
    ax.axvline(pd.Timestamp(cfg.TEST_START), color="black", ls="--", lw=1)
    ax.text(pd.Timestamp(cfg.TEST_START), ax.get_ylim()[1] * 0.95,
            "  test (Mar 2026)", fontsize=9)
    ax.set_title("Out-of-sample volatility forecasts — validation and test months")
    ax.set_ylabel("daily volatility (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f05_oos_vol_forecasts.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # ---- leaderboard ------------------------------------------------------------------
    mu.save_leaderboard(TASK, rows, "t05_volatility_validation.csv")
    print("\nVolatility models done. ✓")


if __name__ == "__main__":
    main()
