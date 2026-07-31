"""
boosting.py — Gradient-boosting backend selector.

Uses the real XGBoost when the library loads correctly; otherwise falls back
to scikit-learn's HistGradientBoosting (the same histogram-based gradient
boosting family, self-contained — no OpenMP/libomp system dependency).

The model name saved in every table/prediction file (`BOOST_NAME`) reflects
which engine actually ran, so the thesis is always accurate.
"""

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAVE_XGB = True
    BOOST_NAME = "XGBoost"
except Exception:  # noqa: BLE001  (xgboost raises XGBoostError at import)
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)
    HAVE_XGB = False
    BOOST_NAME = "GradBoosting"
    print("[boosting] XGBoost unavailable (libomp missing?) -> using "
          "scikit-learn HistGradientBoosting instead. To use real XGBoost: "
          "brew install libomp")


def make_regressor(seed: int):
    if HAVE_XGB:
        return XGBRegressor(subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=10, reg_lambda=1.0,
                            random_state=seed, n_jobs=-1, verbosity=0)
    return HistGradientBoostingRegressor(min_samples_leaf=20,
                                         l2_regularization=1.0,
                                         random_state=seed)


def make_classifier(seed: int, scale_pos_weight: float = 1.0):
    if HAVE_XGB:
        return XGBClassifier(subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=10, reg_lambda=1.0,
                             scale_pos_weight=scale_pos_weight,
                             random_state=seed, n_jobs=-1, verbosity=0,
                             eval_metric="logloss")
    return HistGradientBoostingClassifier(min_samples_leaf=20,
                                          l2_regularization=1.0,
                                          class_weight="balanced",
                                          random_state=seed)


def make_event_classifier(seed: int, scale_pos_weight: float = 1.0):
    """Fixed mid-size configuration for the pre-event backtests (step 08)."""
    if HAVE_XGB:
        return XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=300,
                             subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=10, reg_lambda=1.0,
                             scale_pos_weight=scale_pos_weight,
                             random_state=seed, n_jobs=-1, verbosity=0,
                             eval_metric="logloss")
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                          max_iter=300, min_samples_leaf=20,
                                          l2_regularization=1.0,
                                          class_weight="balanced",
                                          random_state=seed)


# hyperparameter grids (n_estimators is called max_iter in scikit-learn)
if HAVE_XGB:
    GRID = {"max_depth": [2, 3], "learning_rate": [0.01, 0.05],
            "n_estimators": [200, 600]}
else:
    GRID = {"max_depth": [2, 3], "learning_rate": [0.01, 0.05],
            "max_iter": [200, 600]}
