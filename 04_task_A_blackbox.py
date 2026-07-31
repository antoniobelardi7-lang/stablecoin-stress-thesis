"""
04_task_A_blackbox.py — Task A (next-day BTC return, %): BLACK-BOX models.

Models (thesis Ch. 4-5):
  6. Regression tree (pruned via CV; plotted for interpretability contrast)
  7. Bagging          (random forest with all features at each split)
  8. Random Forest    (decorrelated trees)
  9. XGBoost          (gradient boosting)
 10. SVR              (support vector regression, RBF kernel)
 11. MLP              (feed-forward neural network, scikit-learn)

Same protocol as step 03: fit on train, tune by expanding-window CV,
leaderboard on the validation month, test predictions stored for step 07.

Run:  python 04_task_A_blackbox.py
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, plot_tree

import boosting
import config as cfg
import model_utils as mu

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEED)

TASK = "taskA"


def main() -> None:
    print("=" * 70)
    print("STEP 04 — Task A (next-day BTC return): black-box models")
    print("=" * 70)

    data, meta = mu.load_dataset()
    parts = mu.get_xy(data, meta, target="y_ret_pct")
    X_tr, y_tr, d_tr, td_tr = parts["train"]
    X_va, y_va, d_va, td_va = parts["val"]
    X_te, y_te, d_te, td_te = parts["test"]
    train_mean = float(y_tr.mean())
    rows, importances = [], {}

    def evaluate(name, model, extra=""):
        m = mu.regression_metrics(y_va, model.predict(X_va), train_mean)
        rows.append({"model": name, **m, "hyperparams": extra})
        mu.save_predictions(TASK, name, {
            "val": (td_va, y_va, model.predict(X_va)),
            "test": (td_te, y_te, model.predict(X_te))})

    # ---- 6. single regression tree ------------------------------------------
    print("\n[Tree] tuning depth/leaf size by expanding-window CV ...")
    grid = {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [10, 30, 100]}
    tree, bp, cv_mse = mu.grid_search_ts(
        DecisionTreeRegressor(random_state=cfg.SEED), grid, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate("Tree", tree, str(bp))

    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(tree, feature_names=list(X_tr.columns), filled=True,
              max_depth=3, fontsize=8, ax=ax, impurity=False, rounded=True)
    ax.set_title(f"Regression tree — Task A (shown to depth 3, fitted depth {tree.get_depth()})")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "f04_regression_tree.png", dpi=cfg.FIG_DPI)
    plt.close(fig)

    # ---- 7. bagging (RF with max_features = all) ------------------------------
    print("\n[Bagging] 400 bootstrapped trees, all features per split ...")
    grid = {"min_samples_leaf": [5, 20, 50]}
    bag, bp, cv_mse = mu.grid_search_ts(
        RandomForestRegressor(n_estimators=400, max_features=1.0,
                              random_state=cfg.SEED, n_jobs=-1),
        grid, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate("Bagging", bag, f"trees=400, {bp}")

    # ---- 8. random forest -------------------------------------------------------
    print("\n[Random Forest] tuning max_features / leaf size ...")
    grid = {"max_features": ["sqrt", 0.33], "min_samples_leaf": [5, 20, 50]}
    rf, bp, cv_mse = mu.grid_search_ts(
        RandomForestRegressor(n_estimators=400, random_state=cfg.SEED, n_jobs=-1),
        grid, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate("RandomForest", rf, f"trees=400, {bp}")
    importances["RandomForest"] = pd.Series(rf.feature_importances_, index=X_tr.columns)

    # ---- 9. gradient boosting (XGBoost or sklearn fallback) -------------------
    print(f"\n[{boosting.BOOST_NAME}] tuning depth / learning rate / n_estimators ...")
    xgb, bp, cv_mse = mu.grid_search_ts(
        boosting.make_regressor(cfg.SEED), boosting.GRID, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate(boosting.BOOST_NAME, xgb, str(bp))
    if hasattr(xgb, "feature_importances_"):
        importances[boosting.BOOST_NAME] = pd.Series(xgb.feature_importances_,
                                                     index=X_tr.columns)

    # ---- 10. SVR (RBF) ---------------------------------------------------------------
    print("\n[SVR] tuning C / epsilon ...")
    pipe = Pipeline([("sc", StandardScaler()), ("m", SVR(kernel="rbf", gamma="scale"))])
    grid = {"m__C": [0.1, 1.0, 10.0], "m__epsilon": [0.01, 0.1, 0.5]}
    svr, bp, cv_mse = mu.grid_search_ts(pipe, grid, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate("SVR", svr, str(bp))

    # ---- 11. MLP neural network -------------------------------------------------------
    print("\n[MLP] tuning architecture / weight decay ...")
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", MLPRegressor(max_iter=1500, early_stopping=True,
                                        random_state=cfg.SEED))])
    grid = {"m__hidden_layer_sizes": [(32,), (64, 32)],
            "m__alpha": [1e-3, 1e-1]}
    mlp, bp, cv_mse = mu.grid_search_ts(pipe, grid, X_tr, y_tr)
    print(f"  best = {bp} | CV MSE = {cv_mse:.4f}")
    evaluate("MLP", mlp, str(bp))

    # ---- outputs -----------------------------------------------------------------------
    imp = pd.DataFrame(importances)
    imp.sort_values("RandomForest", ascending=False).round(4).to_csv(
        cfg.TABLES / "t04_impurity_importances.csv")

    mu.save_leaderboard(TASK, rows, "t04_blackbox_validation.csv")
    print("\nBlack-box models done. Predictions stored for step 07. ✓")


if __name__ == "__main__":
    main()
