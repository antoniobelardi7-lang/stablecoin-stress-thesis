# Stablecoin Stress and Cryptocurrency Markets

**Forecasting returns, volatility and tail risk with white-box and black-box models**

Replication code for the MSc Finance thesis by **Antonio Belardi** (matr. 555328), Università di Pavia — Dipartimento di Scienze Economiche e Aziendali. Supervisor: **Prof. Paolo Giudici**. Academic year 2025–2026.

---

## What this project does

The thesis asks whether *stablecoin stress* — strain in the USDT and USDC pegs, measured through peg deviations, deviation volatility and abnormal trading volumes — carries predictive information for Bitcoin beyond standard market and macro-financial variables.

The six symptoms are aggregated into a daily **Stablecoin Stress Index (SSI)**, built from expanding-window z-scores so that it is strictly backward-looking, and tested on three prediction tasks:

| Task | Target (day *t+1*) | Primary metric |
|---|---|---|
| **A — Returns** | BTC log return | MSE, out-of-sample R² vs the zero forecast |
| **B — Volatility** | Realized-variance proxy *r²* | QLIKE (Patton, 2011) |
| **C — Tail risk** | Return below its rolling 10th percentile (5th as robustness) | AUC, F1 at a tuned threshold |

Interpretable **white-box** models (OLS with Newey–West inference, ARIMAX, Ridge, Lasso, GAM, the GARCH family including a purpose-written **GARCH-X** with the SSI in the variance equation, logistic regression, LDA) are compared against flexible **black-box** models (trees, bagging, random forests, XGBoost, SVM, neural networks) under one identical protocol: estimation on training data only, hyperparameters chosen by expanding-window cross-validation, model selection on February 2026, and a single evaluation of the March 2026 test month.

## Headline results

- **Returns are unpredictable.** No model beats the zero forecast significantly (all Diebold–Mariano *p* ≥ 0.26 in validation). The cross-validated Lasso selects **zero** of the 32 predictors.
- **Volatility is where stress pays.** The GARCH-X beats the plain GARCH(1,1) under QLIKE in both out-of-sample months (DM *p* = 0.013 and 0.035), even though its stress coefficient is not significant in sample — in-sample fit and predictive value are different questions. Gradient boosting posts the lowest QLIKE in the validation month.
- **Tail risk can be ranked.** A random forest reaches AUC 0.71 on the stressed validation month under the main crash definition, rising to 0.80 on the extreme 5th-percentile tail. The most informative variable of 32 is the **7-day volatility of the USDT peg deviation** — peg *churn*, not peg level.
- **Real-time event backtests.** Classifiers re-estimated using only pre-event data raise their crash probability before Terra (May 2022), FTX (November 2022) and the USDC–SVB depeg (March 2023).

## Repository structure

```
config.py                     single source of truth: dates, tickers, seed, thresholds
model_utils.py                CV splits, metrics, prediction/leaderboard I/O
boosting.py                   XGBoost with a scikit-learn fallback backend
run_all.py                    driver: runs the ten steps in order

00_download_data.py           Yahoo Finance download and integrity checks
01_preprocessing.py           cleaning, alignment, features, SSI, VIF screening, splits
02_eda.py                     descriptive statistics, stationarity tests, figures
03_task_A_whitebox.py         benchmarks, OLS-HAC, Ridge, Lasso, ARIMAX, GAM, Ljung–Box
04_task_A_blackbox.py         tree, bagging, random forest, XGBoost, SVR, MLP
05_task_B_volatility.py       GARCH family, own GARCH-X MLE, ML on variance, diagnostics
06_task_C_classification.py   classifiers, F1-optimal thresholds, 5th-percentile robustness
07_comparison_forecast.py     leaderboards, Diebold–Mariano tests, March 2026 forecast
08_interpretation.py          permutation importance, partial dependence, event backtests
09_extra_descriptives.py      SSI horizon analysis, weekday tail risk, event anatomies

notebook_task_A_returns.ipynb         the same analyses, task by task, executed inline
notebook_task_B_volatility.ipynb
notebook_task_C_classification.ipynb

data/raw/                     the nine downloaded series (CSV)
data/processed/               the modelling dataset: 1,979 rows x 32 features + 4 targets
outputs/tables/               every table reported in the thesis (CSV)
outputs/figures/              every figure reported in the thesis (PNG, 300 dpi)
outputs/predictions/          per-model, per-split predictions used by all tests
```

## Reproducing the results

```bash
pip install -r requirements.txt
python run_all.py                 # full pipeline, from download to final forecast
python run_all.py --from 01       # skip the download and use the stored raw data
```

Or run a single step, e.g. `python 02_eda.py`. The pipeline completes in a few minutes on a laptop. Every random component is governed by a single seed (42) set in `config.py`, and library versions are pinned in `requirements.txt`, so the tables and figures regenerate to the last reported digit. The three notebooks require steps 00–01 to have been run and are best executed with the environment used for the thesis (Python 3.13).

## Diagnostics and design choices

- Ljung–Box tests on conditional-mean residuals (`t03_ljungbox_residuals.csv`) and on standardized and squared standardized residuals of the volatility models (`t05_ljungbox_stdresid.csv`). H0: no residual autocorrelation.
- ARIMAX order chosen by majority vote of AIC, BIC and HQC (`t03_arimax_criteria.csv`).
- The GARCH-X is estimated by direct maximum likelihood (Gaussian innovations, L-BFGS-B with π ≥ 0), with a nested likelihood-ratio test against the restricted GARCH(1,1); because the null sits on the boundary of the parameter space, the LR statistic follows a 50:50 mixture of χ²₀ and χ²₁.
- The Task C alert threshold is tuned like any hyperparameter, maximizing F1 on *out-of-fold* training probabilities — never on validation or test data (`thr_F1opt`, `F1_tuned` in `t06_*.csv`).

## Data

Nine daily series from Yahoo Finance, retrieved with `yfinance`, covering 1 July 2020 – 31 March 2026: BTC, ETH, SOL, XRP, USDT, USDC, GLD, DXY and the VIX. Splits are defined on the *target* date. The raw CSVs are included so that the results reproduce exactly; they are redistributed for academic replication only and remain subject to the terms of the original data provider.

## Citation

> Belardi, A. (2026). *Stablecoin stress and cryptocurrency markets: forecasting returns, volatility and tail risk with white-box and black-box models* [MSc thesis]. Università di Pavia.

## License

Code released under the MIT License (see `LICENSE`). The thesis text is © 2026 Antonio Belardi.
