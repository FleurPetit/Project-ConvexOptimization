# DFL vs. MSE for a capped mean–variance portfolio QP — REAL data (monthly stock returns)

NumPy/SciPy only (no CVXPY/PyTorch: the development sandbox had no internet).
`report.pdf` is the final report.

## Dataset (real)
* `data/Stocks.csv`: Yahoo Finance monthly prices (header line: "Data source: https://finance.yahoo.com"), a file shipped with matplotlib (`matplotlib/mpl-data/sample_data/Stocks.csv`), copied here so the project is self-contained. Columns IBM, AAPL, MSFT, XRX, AMZN, DELL, GOOGL, ADBE, ^GSPC, ^IXIC.
* Used: 7 stocks (DELL dropped: only 71 months), S&P 500 and Nasdaq as feature sources; complete regular months Sep 2004 – Jun 2022 (a partial duplicate 2022-06-28 row is dropped). Month-m return = P_m / P_(m-1) - 1; 201 usable samples after a 12-month feature look-back.
* Features for month m (known at the end of m-1): S&P 1m/3m/12m return, Nasdaq 1m/3m return, S&P 12-month volatility; standardised with each fold's training statistics.
* I did **not** verify whether prices are dividend-adjusted; the stocks are survivorship-biased large caps. To use another dataset replace `dfl/real_data.py:load_samples` (must return dates, features Z, returns Y).
* Rolling-origin chronological folds: 96 train / 24 validation / 27 test months, shifted by 27 months, 3 folds (81 test months, 2015-10 .. 2022-06). Risk matrix = Ledoit–Wolf covariance of the fold's training returns.

## Method and problem
* **Paper adapted:** Donti, Amos & Kolter (2017): train on the realised task cost of the decision, differentiating through the argmin via the KKT system. Their experiments are not reproduced; deterministic plug-in decision, different problem.
* **Problem:** `x*(c) = argmin (gamma/2) x'Sx - c'x  s.t. 1'x = 1, 0 <= x <= u` (gamma=10 base, sweep 3/10/30; u=0.4; 7 assets). Predictions enter only the linear term. Regret = cost(x*(c_hat); y) - cost(x*(y); y) with the **observed** y.
* **Same for both methods:** features, folds, linear architecture (49 parameters), init (same seed), Adam, 60 epochs, batch 16, early stopping on validation, tuning budget (per fold and method a 6-point grid lr {0.003,0.01} x L2 {0,0.01,0.1}, tuning seed 100, selection on validation by each method's own loss). Evaluation seeds 0-4.

## Files
| File | Purpose |
|---|---|
| `dfl/qp.py` | Batched exact QP solver (FISTA + exact capped-simplex projection + KKT Newton polish), KKT-violation check, implicit differentiation (`vjp_c`, `jacobian`), independent SciPy SLSQP solver |
| `dfl/train.py` | Linear predictor, Adam, `mse_loss_grad`, `dfl_loss_grad` (exact DFL gradient) |
| `dfl/real_data.py` | Real-data loader, features, rolling folds, Ledoit–Wolf Sigma |
| `run_real.py` | One gamma over all folds: tuning -> 5 seeds x 2 methods -> test evaluation -> independent SLSQP regret verification on every test month -> sample-level records |
| `checks_real.py` | Solver checks and finite-difference check of the DFL learning signal |
| `analyze_real.py`, `make_report_real.py` | Tables/figures (`results_real/`), `report.pdf` |
| `config.py` | All configuration |

## Versions
Python 3.12.3, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, reportlab 5.0.1. Solver: own NumPy solver; independent check with `scipy.optimize.minimize(method="SLSQP")`. CVXPY was **not** available where the results were produced; if your course requires a CVXPY check, add one comparing `qp.solve_qp` against a CVXPY solve of the same QP (not done here).

## Reproduce
```
pip install -r requirements.txt
./run_all.sh     # ~10 min on one CPU core
```
Outputs (real): `results_real/{base,gamma3,gamma30}/` (tuning.csv, eval_by_model.csv, regret_verification.csv, sample_records_fold*_seed0.csv, hist.json, models.npz, arrays.npz), `results_real/checks.txt|json`, `results_real/tables/*.csv`, `results_real/figures/*.png`, `report.pdf`.

## Sample-level evaluation records
`results_real/base/sample_records_fold{0,1,2}_seed0.csv`: one row per test month (81 rows in total, 49 columns: date, observed return per asset, both models' predictions, hindsight/MSE/DFL weights, costs, regrets, baseline regrets; seed-0 models, gamma=10). First 10 rows (subset of columns):

| fold | month | y_IBM | y_XRX | chat_mse_XRX | chat_dfl_XRX | cost_hindsight | regret_mse | regret_dfl | regret_mean_plugin | regret_equal_weight |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2015-10 | -0.0337 | -0.0282 | 0.0051 | -0.0443 | -0.1695 | 0.0634 | 0.1014 | 0.1131 | 0.0927 |
| 0 | 2015-11 | -0.0047 | 0.1235 | 0.0147 | -0.0007 | -0.0532 | 0.0614 | 0.0562 | 0.0608 | 0.0332 |
| 0 | 2015-12 | -0.0037 | 0.0076 | -0.0033 | -0.0797 | -0.0029 | 0.0562 | 0.0624 | 0.0461 | 0.023 |
| 0 | 2016-01 | -0.0932 | -0.0767 | -0.0072 | -0.0964 | 0.0449 | 0.0491 | 0.0702 | 0.0539 | 0.0388 |
| 0 | 2016-02 | 0.05 | -0.0144 | 0.0033 | -0.0477 | 0.0046 | 0.0433 | 0.024 | 0.0156 | 0.0438 |
| 0 | 2016-03 | 0.1676 | 0.1613 | 0.0104 | -0.0038 | -0.1392 | 0.0475 | 0.0452 | 0.0258 | 0.0441 |
| 0 | 2016-04 | -0.0364 | -0.1335 | 0.0123 | -0.0064 | -0.0121 | 0.0991 | 0.0956 | 0.0816 | 0.0825 |
| 0 | 2016-05 | 0.0534 | 0.0385 | -0.0026 | -0.0801 | -0.0517 | 0.0042 | 0.0065 | 0.0044 | 0.0088 |
| 0 | 2016-06 | -0.0032 | -0.0481 | -0.0028 | -0.0715 | 0.0303 | 0.0092 | 0.014 | 0.0057 | 0.0201 |
| 0 | 2016-07 | 0.0582 | 0.0949 | 0.0016 | -0.0664 | -0.0895 | 0.0348 | 0.0478 | 0.0314 | 0.0283 |

(Regret values of about +-1e-13 are solver tolerance; `regret_verification.csv` holds the independent SLSQP recomputation of regret for every month and model.)

## Adapted code / changes
No third-party code copied. Re-implemented from descriptions: Donti et al. (KKT implicit differentiation as a training signal), FISTA, the capped-simplex projection. Standard library components: scikit-learn `LedoitWolf`, SciPy SLSQP. Changes relative to the paper: deterministic plug-in decision instead of stochastic programming, capped-simplex QP, linear predictor, returns as the predicted parameter, rolling-origin evaluation.

## Known limitations
81 test months, one linear predictor class with market-level features only, survivorship-biased stocks, unverified price adjustment; seed sd reflects training randomness only; paired SEs treat months as independent. On this data neither learned model reliably beats equal weight / the mean plug-in, and DFL is not better than MSE (see report).
