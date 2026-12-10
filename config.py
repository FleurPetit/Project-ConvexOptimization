"""Single place for all experiment configuration (real-data study)."""
CAP = 0.4                      # per-asset upper bound u (constraint parameter, fixed)
GAMMAS = [3.0, 10.0, 30.0]     # risk aversion (cost parameter) swept; 10 is the base setting
BASE_GAMMA = 10.0
TUNE_SEED = 100                # tuning run uses a seed that is NOT among the evaluation seeds
SEEDS = [0, 1, 2, 3, 4]        # evaluation training seeds (init + minibatch order)

# ---------------- real-data study (Yahoo Finance monthly prices, data/Stocks.csv) ----------------
REAL = dict(n_train=96, n_val=24, n_test=27, n_folds=3)    # chronological rolling-origin folds (81 test months)
REAL_EPOCHS = 60
REAL_BATCH = 16
REAL_GRID = dict(lr=[0.003, 0.01], wd=[0.0, 1e-2, 1e-1])     # 6 configs, identical for both methods
