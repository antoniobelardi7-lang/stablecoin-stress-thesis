"""
model_utils.py — Shared utilities for all model scripts (03-08).

Provides: data loading, the expanding-window time-series cross-validation,
evaluation metrics, hyperparameter search, and standardized saving of
predictions (used later for Diebold-Mariano tests and model comparison).

Convention: returns are modelled in PERCENT (y_ret * 100) so that metrics
and coefficients are readable; the realized-variance proxy is in %^2.
"""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

import config as cfg

PREDICTIONS = cfg.ROOT / "outputs" / "predictions"
PREDICTIONS.mkdir(parents=True, exist_ok=True)

TSCV = TimeSeriesSplit(n_splits=5)      # expanding-window CV on the train set


# ----------------------------------------------------------------- data ----
def load_dataset():
    """Return (data, meta) with percent-scale targets added."""
    data = pd.read_csv(cfg.DATA_PROCESSED / "dataset.csv",
                       index_col="Date", parse_dates=["Date", "target_date"])
    with open(cfg.DATA_PROCESSED / "feature_meta.json") as fh:
        meta = json.load(fh)
    data["y_ret_pct"] = 100.0 * data["y_ret"]          # Task A target (%)
    data["y_rv_pct2"] = data["y_ret_pct"] ** 2         # Task B target (%^2)
    return data, meta


def get_xy(data, meta, target: str):
    """Split X and y into train / val / test using the 'split' column."""
    X = data[meta["features_all"]]
    y = data[target]
    parts = {}
    for split in ("train", "val", "test"):
        m = data["split"] == split
        parts[split] = (X[m], y[m], data.index[m], data.loc[m, "target_date"])
    return parts


# -------------------------------------------------------------- metrics ----
def regression_metrics(y_true, y_pred, train_mean: float) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    sse = float(np.sum(err**2))
    mse = sse / len(y_true)
    out = {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(err))),
        # out-of-sample R2 vs the zero forecast (random-walk / efficient market)
        "R2_zero": 1.0 - sse / float(np.sum(y_true**2)),
        # out-of-sample R2 vs the training-mean forecast (Campbell-Thompson)
        "R2_mean": 1.0 - sse / float(np.sum((y_true - train_mean) ** 2)),
        "DirAcc": float(np.mean(np.sign(y_pred) == np.sign(y_true))),
    }
    return out


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_hat = (y_prob >= threshold).astype(int)
    out = {
        "error_rate": float(np.mean(y_hat != y_true)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_hat)),
        "F1": float(f1_score(y_true, y_hat, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan,
        "n_positives_true": int(y_true.sum()),
        "n_positives_pred": int(y_hat.sum()),
    }
    return out


# ------------------------------------------------------- hyperparameters ----
def grid_search_ts(estimator, param_grid, X_train, y_train,
                   scoring="neg_mean_squared_error"):
    """Grid search with expanding-window time-series CV (no shuffling)."""
    gs = GridSearchCV(estimator, param_grid, cv=TSCV, scoring=scoring,
                      n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, -gs.best_score_ if scoring.startswith("neg") else gs.best_score_


# ----------------------------------------------------------------- saving ----
def save_predictions(task: str, model: str, frames: dict) -> None:
    """frames: {'val': (dates, y_true, y_pred), 'test': (...)} -> one CSV per model.
    These files are the single source for leaderboards and DM tests (step 07)."""
    rows = []
    for split, (dates, y_true, y_pred) in frames.items():
        rows.append(pd.DataFrame({
            "target_date": pd.to_datetime(dates), "split": split,
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }))
    pd.concat(rows).to_csv(PREDICTIONS / f"{task}_{model}.csv", index=False)


def save_leaderboard(task: str, rows: list, filename: str) -> pd.DataFrame:
    lb = pd.DataFrame(rows).round(4)
    lb.to_csv(cfg.TABLES / filename, index=False)
    print(f"\n{'-' * 60}\nLeaderboard ({task}):")
    print(lb.to_string(index=False))
    return lb
