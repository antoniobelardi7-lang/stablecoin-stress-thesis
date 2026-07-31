"""
08_interpretation.py — Opening the black boxes and answering the thesis question.

  1. Permutation importance (validation month) for the tree ensembles on
     Task A (returns) and Task C (crash risk).
  2. Partial-dependence plots for the key stress variables.
  3. The "stress-variable scorecard": one table collecting, for every
     stablecoin-stress variable, what each model family says about it
     (OLS t-stats, Lasso selection, logit z-stats, ensemble importance).
  4. Event backtests: the classifier is re-fitted using only data available
     BEFORE each historical stress episode (Terra, FTX, SVB) and asked to
     produce real-time crash probabilities around the event.
  5. White-box vs black-box interpretability bridge figure.

Run:  python 08_interpretation.py
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

import boosting
import config as cfg
import model_utils as mu

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEED)

STRESS_VARS = ["ssi", "usdt_dev_signed", "usdt_dev_abs", "usdc_dev_signed",
               "usdc_dev_abs", "usdt_dev_vol7", "usdc_dev_vol7",
               "usdt_volume_z", "usdc_volume_z", "depeg_dummy"]


def tune_models(X_tr, y_tr, task: str):
    """Re-tune the two ensembles with the same grids/seed as steps 04/06
    (deterministic: identical hyperparameters and fits)."""
    if task == "A":
        rf, _, _ = mu.grid_search_ts(
            RandomForestRegressor(n_estimators=400, random_state=cfg.SEED, n_jobs=-1),
            {"max_features": ["sqrt", 0.33], "min_samples_leaf": [5, 20, 50]},
            X_tr, y_tr)
        xgb, _, _ = mu.grid_search_ts(
            boosting.make_regressor(cfg.SEED), boosting.GRID, X_tr, y_tr)
        scoring = "neg_mean_squared_error"
    else:
        base_rate = float(y_tr.mean())
        spw = (1 - base_rate) / base_rate
        rf, _, _ = mu.grid_search_ts(
            RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                   random_state=cfg.SEED, n_jobs=-1),
            {"max_features": ["sqrt", 0.33], "min_samples_leaf": [5, 20, 50]},
            X_tr, y_tr, scoring="roc_auc")
        xgb, _, _ = mu.grid_search_ts(
            boosting.make_classifier(cfg.SEED, spw), boosting.GRID,
            X_tr, y_tr, scoring="roc_auc")
        scoring = "roc_auc"
    return rf, xgb, scoring


def main() -> None:
    print("=" * 70)
    print("STEP 08 — Interpretation: what do the models say about stablecoin stress?")
    print("=" * 70)

    data, meta = mu.load_dataset()
    feats = meta["features_all"]

    # ---- refit ensembles for both tasks -------------------------------------
    models = {}
    for task, target in [("A", "y_ret_pct"), ("C", "y_tail")]:
        parts = mu.get_xy(data, meta, target)
        X_tr, y_tr, *_ = parts["train"]
        X_va, y_va, *_ = parts["val"]
        print(f"\nRe-tuning ensembles for Task {task} (deterministic) ...")
        rf, xgb, scoring = tune_models(X_tr, y_tr, task)
        models[task] = {"rf": rf, "xgb": xgb, "X_tr": X_tr, "X_va": X_va,
                        "y_va": y_va, "scoring": scoring}

    # ---- 1. permutation importance (validation) ------------------------------
    print("\nComputing permutation importances on the validation month ...")
    perm_all = {}
    for task, mm in models.items():
        for mdl_name in ["rf", "xgb"]:
            pi = permutation_importance(mm[mdl_name], mm["X_va"], mm["y_va"],
                                        n_repeats=50, random_state=cfg.SEED,
                                        scoring=mm["scoring"], n_jobs=-1)
            perm_all[f"{mdl_name.upper()}_task{task}"] = pd.Series(
                pi.importances_mean, index=feats)
    perm = pd.DataFrame(perm_all)
    perm.round(5).to_csv(cfg.TABLES / "t08_permutation_importance.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, task, title in zip(axes, ["A", "C"],
                               ["Task A — next-day return", "Task C — crash risk"]):
        cols = [c for c in perm.columns if c.endswith(f"task{task}")]
        top = perm[cols].mean(axis=1).sort_values(ascending=True).tail(12)
        colors = ["tab:red" if f in STRESS_VARS else "tab:blue" for f in top.index]
        ax.barh(top.index, top.values, color=colors)
        ax.set_title(f"{title}\n(mean permutation importance, RF+XGB)")
    fig.suptitle("Red = stablecoin-stress variables", y=1.02)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f08_permutation_importance.png", dpi=cfg.FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)

    # ---- 2. partial-dependence plots ------------------------------------------
    print("Computing partial-dependence plots ...")
    pdp_vars = [v for v in ["ssi", "usdt_dev_abs", "vix_level", "btc_vol_30d"]
                if v in feats]
    for task, fname, ylab in [("A", "f08_pdp_taskA.png", "predicted return (%)"),
                              ("C", "f08_pdp_taskC.png", "predicted crash probability")]:
        mm = models[task]
        fig, ax = plt.subplots(figsize=(12, 3.2))
        disp = PartialDependenceDisplay.from_estimator(
            mm["xgb"], mm["X_tr"], features=pdp_vars, kind="average",
            n_cols=len(pdp_vars), ax=ax)
        fig = disp.figure_
        fig.suptitle(f"Partial dependence ({boosting.BOOST_NAME}) — Task {task}", y=1.04)
        fig.tight_layout()
        fig.savefig(cfg.FIGURES / fname, dpi=cfg.FIG_DPI, bbox_inches="tight")
        plt.close(fig)

    # ---- 3. stress-variable scorecard --------------------------------------------
    print("Building the stress-variable scorecard ...")
    ols = pd.read_csv(cfg.TABLES / "t03_ols_coefficients.csv", index_col=0)
    logit_path = cfg.TABLES / "t06_logit_coefficients.csv"
    logit = pd.read_csv(logit_path, index_col=0) if logit_path.exists() else None
    lasso_sel = pd.read_csv(cfg.TABLES / "t03_lasso_selected.csv", index_col=0).index.tolist()
    l1log_path = cfg.TABLES / "t06_lassologit_selected.csv"
    l1log_sel = (pd.read_csv(l1log_path, index_col=0).index.tolist()
                 if l1log_path.exists() else [])
    rank_A = perm[["RF_taskA", "XGB_taskA"]].mean(axis=1).rank(ascending=False)
    rank_C = perm[["RF_taskC", "XGB_taskC"]].mean(axis=1).rank(ascending=False)

    rows = []
    for v in [s for s in STRESS_VARS if s in feats]:
        rows.append({
            "variable": v,
            "OLS_coef": round(float(ols.loc[v, "coef"]), 4) if v in ols.index else np.nan,
            "OLS_pvalue": round(float(ols.loc[v, "p_value"]), 4) if v in ols.index else np.nan,
            "in_Lasso": "yes" if v in lasso_sel else "no",
            "Logit_coef": (round(float(logit.loc[v, "coef"]), 4)
                           if logit is not None and v in logit.index else np.nan),
            "Logit_pvalue": (round(float(logit.loc[v, "p_value"]), 4)
                             if logit is not None and v in logit.index else np.nan),
            "in_LassoLogit": "yes" if v in l1log_sel else "no",
            "perm_rank_taskA": int(rank_A[v]) if v in rank_A.index else np.nan,
            "perm_rank_taskC": int(rank_C[v]) if v in rank_C.index else np.nan,
            "n_features_total": len(feats),
        })
    scorecard = pd.DataFrame(rows)
    scorecard.to_csv(cfg.TABLES / "t08_stress_scorecard.csv", index=False)
    print("\nStress-variable scorecard:")
    print(scorecard.to_string(index=False))

    # ---- 4. event backtests ----------------------------------------------------------
    print("\nEvent backtests (classifier trained only on pre-event data) ...")
    Xall = data[feats]
    fig, axes = plt.subplots(len(cfg.EVENTS), 1, figsize=(11, 3.2 * len(cfg.EVENTS)),
                             sharex=False)
    base_rate_all = float(data.loc[data["split"] == "train", "y_tail"].mean())
    for ax, (ev_name, (s, e)) in zip(np.atleast_1d(axes), cfg.EVENTS.items()):
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        pre = data["target_date"] < s
        win = (data["target_date"] >= s - pd.Timedelta(days=10)) & \
              (data["target_date"] <= e + pd.Timedelta(days=10))
        if pre.sum() < 300:
            ax.set_title(f"{ev_name}: not enough pre-event data")
            continue
        spw = float((1 - data.loc[pre, "y_tail"].mean()) / max(data.loc[pre, "y_tail"].mean(), 1e-6))
        clf = boosting.make_event_classifier(cfg.SEED, spw)
        clf.fit(Xall[pre], data.loc[pre, "y_tail"])
        prob = clf.predict_proba(Xall[win])[:, 1]
        wdates = data.loc[win, "target_date"]
        wret = 100 * data.loc[win, "y_ret"]

        ax.bar(wdates, wret, width=0.7, color="lightsteelblue", label="BTC return (%)")
        ax2 = ax.twinx()
        ax2.plot(wdates, prob, "o-", color="darkred", ms=3.5, lw=1.4,
                 label="crash probability")
        ax2.axhline(base_rate_all, color="darkred", ls=":", lw=0.9,
                    label="unconditional base rate")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("P(crash)")
        ax2.grid(False)
        ax.axvspan(s, e, color="red", alpha=0.12)
        ax.set_title(f"{ev_name} — real-time crash probabilities (model fitted pre-event)")
        ax.set_ylabel("daily return (%)")
        lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
        labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
        ax.legend(lines, labels, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f08_event_backtests.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # ---- 5. white-box vs black-box bridge ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    tt = ols.drop(index="const", errors="ignore")["t_stat"].abs().sort_values().tail(12)
    colors = ["tab:red" if f in STRESS_VARS else "tab:blue" for f in tt.index]
    axes[0].barh(tt.index, tt.values, color=colors)
    axes[0].axvline(1.96, color="black", ls="--", lw=1, label="|t| = 1.96")
    axes[0].set_title("White box: OLS |t-statistics| (Task A)")
    axes[0].legend()
    top = perm[["RF_taskA", "XGB_taskA"]].mean(axis=1).sort_values().tail(12)
    colors = ["tab:red" if f in STRESS_VARS else "tab:blue" for f in top.index]
    axes[1].barh(top.index, top.values, color=colors)
    axes[1].set_title("Black box: permutation importance (Task A)")
    fig.suptitle("Two lenses on the same question — red = stablecoin stress", y=1.02)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f08_white_vs_black.png", dpi=cfg.FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)

    print("\nInterpretation complete. ✓")


if __name__ == "__main__":
    main()
