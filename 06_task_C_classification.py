"""
06_task_C_classification.py — Task C: predicting large-drawdown days.

MAIN target: y_tail(t+1) = 1 if BTC return at t+1 falls below its rolling
10th percentile (threshold computed with information up to t). Base rate
~ 10%, which gives the validation month enough positives for confusion
matrices and F1 to be informative.

ROBUSTNESS: the same protocol is re-run at the end on the more extreme
5th-percentile target (y_tail_q05) for the key models, to check that the
ranking survives when only the worst crashes count.

Models (thesis Ch. 4-5):
  benchmarks: constant base-rate probability
  1. Logistic regression        (+ full coefficient table, statsmodels)
  2. LDA                        (linear discriminant analysis)
  3. L1-penalized logistic      (lasso-logistic, variable selection)
  4. Classification tree
  5. Random Forest
  6. XGBoost
  7. SVC (RBF)
  8. MLP classifier

Class imbalance handled with class weights (scale_pos_weight for XGBoost).
Primary metric: AUC (threshold-free); also error rate, balanced accuracy, F1.
CV scoring: ROC-AUC with expanding-window splits.

Run:  python 06_task_C_classification.py
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import boosting
import config as cfg
import model_utils as mu

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEED)

TASK = "taskC"


def tune_threshold(estimator, X_tr, y_tr) -> float:
    """Choose the alert threshold that maximizes F1 on OUT-OF-FOLD predicted
    probabilities inside the training window (expanding-window folds), so the
    threshold — like every hyperparameter — is chosen without looking at
    validation or test. Fixes the degenerate F1 = 0 of the 0.5 default under
    a low base rate."""
    oof_p, oof_y = [], []
    for tr_idx, te_idx in mu.TSCV.split(X_tr):
        m = clone(estimator)
        m.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        oof_p.append(m.predict_proba(X_tr.iloc[te_idx])[:, 1])
        oof_y.append(y_tr.iloc[te_idx].to_numpy())
    p = np.concatenate(oof_p)
    y = np.concatenate(oof_y)
    grid = np.quantile(p, np.linspace(0.50, 0.99, 50))   # candidate thresholds
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def main() -> None:
    print("=" * 70)
    print("STEP 06 — Task C (large-drawdown days): classification models")
    print("=" * 70)

    data, meta = mu.load_dataset()
    parts = mu.get_xy(data, meta, target="y_tail")
    X_tr, y_tr, d_tr, td_tr = parts["train"]
    X_va, y_va, d_va, td_va = parts["val"]
    X_te, y_te, d_te, td_te = parts["test"]
    base_rate = float(y_tr.mean())
    spw = float((1 - base_rate) / base_rate)      # scale_pos_weight for XGBoost
    print(f"Base rate (train): {100 * base_rate:.2f}% | val positives: "
          f"{int(y_va.sum())}/{len(y_va)} | test positives: {int(y_te.sum())}/{len(y_te)}")

    rows, roc_store = [], {}

    def evaluate(name, prob_va, prob_te, cv_auc=np.nan, extra="", estimator=None):
        m = mu.classification_metrics(y_va, prob_va)
        row = {"model": name, "CV_AUC": round(cv_auc, 4) if cv_auc == cv_auc else np.nan,
               **m, "hyperparams": extra}
        if estimator is not None:
            # F1-optimal threshold chosen on out-of-fold train probabilities
            thr = tune_threshold(estimator, X_tr, y_tr)
            mt = mu.classification_metrics(y_va, prob_va, threshold=thr)
            row.update({"thr_F1opt": round(thr, 3),
                        "F1_tuned": mt["F1"],
                        "error_tuned": mt["error_rate"],
                        "alerts_tuned": mt["n_positives_pred"]})
            print(f"  threshold (max-F1, out-of-fold): {thr:.3f} | "
                  f"val F1 {m['F1']:.2f} -> {mt['F1']:.2f}, alerts "
                  f"{m['n_positives_pred']} -> {mt['n_positives_pred']}")
        rows.append(row)
        roc_store[name] = (y_va.to_numpy(), np.asarray(prob_va))
        mu.save_predictions(TASK, name, {
            "val": (td_va, y_va, prob_va), "test": (td_te, y_te, prob_te)})

    # ---- benchmark: constant base-rate probability ----------------------------
    evaluate("bench_baserate", np.full(len(y_va), base_rate),
             np.full(len(y_te), base_rate))

    # ---- 1. logistic regression ------------------------------------------------
    print("\n[Logistic] fitting (balanced class weights) ...")
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", LogisticRegression(max_iter=5000, class_weight="balanced"))])
    grid = {"m__C": [0.01, 0.1, 1.0, 10.0]}
    logit, bp, cv_auc = mu.grid_search_ts(pipe, grid, X_tr, y_tr, scoring="roc_auc")
    evaluate("Logistic", logit.predict_proba(X_va)[:, 1],
             logit.predict_proba(X_te)[:, 1], cv_auc, str(bp), estimator=logit)

    # coefficient table with statsmodels (unpenalized, for inference)
    try:
        Xs = (X_tr - X_tr.mean()) / X_tr.std().replace(0, 1)
        sm_logit = sm.Logit(y_tr, sm.add_constant(Xs)).fit(disp=0, maxiter=200)
        pd.DataFrame({"coef": sm_logit.params, "se": sm_logit.bse,
                      "z": sm_logit.tvalues, "p_value": sm_logit.pvalues}
                     ).round(4).to_csv(cfg.TABLES / "t06_logit_coefficients.csv")
        print(f"  statsmodels Logit: pseudo-R2 = {sm_logit.prsquared:.4f} | "
              f"significant at 5%: {(sm_logit.pvalues.drop('const') < 0.05).sum()}")
    except Exception as e:  # noqa: BLE001
        print(f"  [!] statsmodels Logit table skipped ({e})")

    # ---- 2. LDA -------------------------------------------------------------------
    print("\n[LDA] fitting ...")
    lda = Pipeline([("sc", StandardScaler()), ("m", LinearDiscriminantAnalysis())])
    lda.fit(X_tr, y_tr)
    evaluate("LDA", lda.predict_proba(X_va)[:, 1], lda.predict_proba(X_te)[:, 1],
             estimator=lda)

    # ---- 3. lasso-logistic -----------------------------------------------------------
    print("\n[Lasso-logistic] tuning C ...")
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", LogisticRegression(penalty="l1", solver="saga",
                                              max_iter=10000, class_weight="balanced"))])
    grid = {"m__C": [0.001, 0.01, 0.1, 1.0]}
    l1log, bp, cv_auc = mu.grid_search_ts(pipe, grid, X_tr, y_tr, scoring="roc_auc")
    coefs = pd.Series(l1log.named_steps["m"].coef_[0], index=X_tr.columns)
    n_sel = int((coefs != 0).sum())
    coefs[coefs != 0].round(4).sort_values().to_csv(cfg.TABLES / "t06_lassologit_selected.csv")
    print(f"  best = {bp} | selected {n_sel}/{len(coefs)} variables")
    evaluate("LassoLogistic", l1log.predict_proba(X_va)[:, 1],
             l1log.predict_proba(X_te)[:, 1], cv_auc, f"{bp}, k={n_sel}",
             estimator=l1log)

    # ---- 4. classification tree ---------------------------------------------------------
    print("\n[Tree] tuning ...")
    grid = {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [10, 30, 100]}
    tree, bp, cv_auc = mu.grid_search_ts(
        DecisionTreeClassifier(class_weight="balanced", random_state=cfg.SEED),
        grid, X_tr, y_tr, scoring="roc_auc")
    print(f"  best = {bp}")
    evaluate("Tree", tree.predict_proba(X_va)[:, 1], tree.predict_proba(X_te)[:, 1],
             cv_auc, str(bp), estimator=tree)

    # ---- 5. random forest -----------------------------------------------------------------
    print("\n[Random Forest] tuning ...")
    grid = {"max_features": ["sqrt", 0.33], "min_samples_leaf": [5, 20, 50]}
    rf, bp, cv_auc = mu.grid_search_ts(
        RandomForestClassifier(n_estimators=400, class_weight="balanced",
                               random_state=cfg.SEED, n_jobs=-1),
        grid, X_tr, y_tr, scoring="roc_auc")
    print(f"  best = {bp}")
    evaluate("RandomForest", rf.predict_proba(X_va)[:, 1],
             rf.predict_proba(X_te)[:, 1], cv_auc, str(bp), estimator=rf)

    # ---- 6. gradient boosting (XGBoost or sklearn fallback) -----------------------------------
    print(f"\n[{boosting.BOOST_NAME}] tuning ...")
    xgb, bp, cv_auc = mu.grid_search_ts(
        boosting.make_classifier(cfg.SEED, spw), boosting.GRID,
        X_tr, y_tr, scoring="roc_auc")
    print(f"  best = {bp}")
    evaluate(boosting.BOOST_NAME, xgb.predict_proba(X_va)[:, 1],
             xgb.predict_proba(X_te)[:, 1], cv_auc, str(bp), estimator=xgb)

    # ---- 7. SVC ----------------------------------------------------------------------------------
    print("\n[SVC] tuning ...")
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", SVC(kernel="rbf", gamma="scale", probability=True,
                               class_weight="balanced", random_state=cfg.SEED))])
    grid = {"m__C": [0.1, 1.0, 10.0]}
    svc, bp, cv_auc = mu.grid_search_ts(pipe, grid, X_tr, y_tr, scoring="roc_auc")
    print(f"  best = {bp}")
    evaluate("SVC", svc.predict_proba(X_va)[:, 1], svc.predict_proba(X_te)[:, 1],
             cv_auc, str(bp), estimator=svc)

    # ---- 8. MLP -----------------------------------------------------------------------------------
    print("\n[MLP] tuning ...")
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", MLPClassifier(max_iter=1500, early_stopping=True,
                                         random_state=cfg.SEED))])
    grid = {"m__hidden_layer_sizes": [(32,), (64, 32)], "m__alpha": [1e-3, 1e-1]}
    mlp, bp, cv_auc = mu.grid_search_ts(pipe, grid, X_tr, y_tr, scoring="roc_auc")
    print(f"  best = {bp}")
    evaluate("MLP", mlp.predict_proba(X_va)[:, 1], mlp.predict_proba(X_te)[:, 1],
             cv_auc, str(bp), estimator=mlp)

    # ---- confusion matrices at 0.5 and at the F1-optimal threshold -----------------
    cm_rows = []
    for row in rows:
        name = row["model"]
        if name.startswith("bench"):
            continue
        prob = roc_store[name][1]
        for thr_label, thr in [("0.5", 0.5), ("thr_F1opt", row.get("thr_F1opt"))]:
            if thr is None or thr != thr:
                continue
            yhat = (prob >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_va, yhat, labels=[0, 1]).ravel()
            cm_rows.append({"model": name, "threshold": thr_label,
                            "thr_value": round(float(thr), 3),
                            "TN": int(tn), "FP": int(fp),
                            "FN": int(fn), "TP": int(tp),
                            "precision": round(precision_score(y_va, yhat, zero_division=0), 3),
                            "recall": round(recall_score(y_va, yhat, zero_division=0), 3),
                            "F1": round(f1_score(y_va, yhat, zero_division=0), 3)})
    cm = pd.DataFrame(cm_rows)
    cm.to_csv(cfg.TABLES / "t06_confusion_matrices.csv", index=False)
    print("\nConfusion matrices (validation), 0.5 vs F1-optimal threshold:")
    print(cm.to_string(index=False))

    # ---- confusion-matrix grid figure (tuned thresholds) ----------------------------
    plot_models = [r for r in rows if not r["model"].startswith("bench")
                   and r.get("thr_F1opt") == r.get("thr_F1opt")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for ax, row in zip(axes.ravel(), plot_models):
        name = row["model"]
        thr = row["thr_F1opt"]
        prob = roc_store[name][1]
        yhat = (prob >= thr).astype(int)
        m2 = confusion_matrix(y_va, yhat, labels=[0, 1])
        rowsum = m2.sum(axis=1, keepdims=True)
        ax.imshow(m2 / np.maximum(rowsum, 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                pct = 100 * m2[i, j] / max(rowsum[i, 0], 1)
                ax.text(j, i, f"{m2[i, j]}\n({pct:.1f}%)", ha="center",
                        va="center", fontsize=11,
                        color="white" if m2[i, j] / max(rowsum[i, 0], 1) > 0.5 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Crash"], fontsize=9)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Crash"], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        f1v = row.get("F1_tuned", 0.0)
        ax.set_title(f"{name}\nthr* = {thr:.2f} — F1: {f1v:.2f}", fontsize=11)
    fig.suptitle("Confusion matrices — validation month, F1-optimal thresholds",
                 fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f06_confusion_matrices.png", dpi=cfg.FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("confusion-matrix grid figure saved")

    # ---- ROC curves on the validation month ---------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for name, (yt, pp) in roc_store.items():
        if name.startswith("bench"):
            continue
        fpr, tpr, _ = roc_curve(yt, pp)
        ax.plot(fpr, tpr, lw=1.4, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — validation month (Feb 2026)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f06_roc_validation.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # ---- leaderboard -----------------------------------------------------------------
    mu.save_leaderboard(TASK, rows, "t06_classification_validation.csv")

    # ---- robustness: 5th-percentile target (extreme crashes only) ---------------------
    robustness_q05(data, meta)
    print("\nClassification models done. ✓")


def robustness_q05(data, meta) -> None:
    """Re-run the key classifiers on the extreme 5th-percentile target
    (y_tail_q05), with identical protocol: same grids, same expanding-window
    CV, same out-of-fold threshold tuning. Saves t06_robustness_q05.csv."""
    print("\n" + "=" * 70)
    print("ROBUSTNESS — 5th-percentile target (extreme crashes)")
    print("=" * 70)
    parts = mu.get_xy(data, meta, target="y_tail_q05")
    X_tr, y_tr, d_tr, td_tr = parts["train"]
    X_va, y_va, d_va, td_va = parts["val"]
    X_te, y_te, d_te, td_te = parts["test"]
    base_rate = float(y_tr.mean())
    spw = float((1 - base_rate) / base_rate)
    print(f"Base rate (train): {100 * base_rate:.2f}% | val positives: "
          f"{int(y_va.sum())}/{len(y_va)} | test positives: {int(y_te.sum())}/{len(y_te)}")

    candidates = {
        "Logistic": (Pipeline([("sc", StandardScaler()),
                               ("m", LogisticRegression(max_iter=5000,
                                                        class_weight="balanced"))]),
                     {"m__C": [0.01, 0.1, 1.0, 10.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=400,
                                                class_weight="balanced",
                                                random_state=cfg.SEED, n_jobs=-1),
                         {"max_features": ["sqrt", 0.33],
                          "min_samples_leaf": [5, 20, 50]}),
        boosting.BOOST_NAME: (boosting.make_classifier(cfg.SEED, spw),
                              boosting.GRID),
    }
    rob_rows = []
    for name, (est, grid) in candidates.items():
        print(f"\n[q05 | {name}] tuning ...")
        model, bp, cv_auc = mu.grid_search_ts(est, grid, X_tr, y_tr,
                                              scoring="roc_auc")
        prob_va = model.predict_proba(X_va)[:, 1]
        prob_te = model.predict_proba(X_te)[:, 1]
        m = mu.classification_metrics(y_va, prob_va)
        thr = tune_threshold(model, X_tr, y_tr)
        mt = mu.classification_metrics(y_va, prob_va, threshold=thr)
        yhat = (prob_va >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_va, yhat, labels=[0, 1]).ravel()
        rob_rows.append({"model": name, "CV_AUC": round(cv_auc, 4),
                         "AUC": m["AUC"], "thr_F1opt": round(thr, 3),
                         "F1_tuned": mt["F1"],
                         "TN": int(tn), "FP": int(fp),
                         "FN": int(fn), "TP": int(tp),
                         "hyperparams": str(bp)})
        print(f"  best = {bp} | val AUC {m['AUC']:.3f} | thr* {thr:.3f} "
              f"-> F1 {mt['F1']:.2f} (TP {tp}, FP {fp}, FN {fn})")
        mu.save_predictions("taskC_q05", name, {
            "val": (td_va, y_va, prob_va), "test": (td_te, y_te, prob_te)})
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(cfg.TABLES / "t06_robustness_q05.csv", index=False)
    print("\nRobustness (5th-percentile target) saved:")
    print(rob.to_string(index=False))


if __name__ == "__main__":
    main()
