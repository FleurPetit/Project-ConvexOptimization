"""Real data: monthly Yahoo Finance prices (matplotlib's bundled sample file, copied to data/Stocks.csv).

Task: at the end of month t-1 choose long-only weights over 7 stocks; the realised outcome is the month-t
simple return vector y_t.  Features z_t use only information up to month t-1 (market-level momentum/vol).
Chronological rolling-origin folds; risk matrix = Ledoit-Wolf covariance of the fold's TRAINING returns.
"""
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf

ASSETS = ["IBM", "AAPL", "MSFT", "XRX", "AMZN", "GOOGL", "ADBE"]      # DELL dropped: only 71 months of history
FEATURES = ["SPX_1m", "SPX_3m", "SPX_12m", "IXIC_1m", "IXIC_3m", "SPX_vol12m"]


def load_samples(path="data/Stocks.csv"):
    px = pd.read_csv(path, comment="#", parse_dates=["Date"]).set_index("Date")
    px = px[ASSETS + ["^GSPC", "^IXIC"]].loc["2004-09-01":].dropna()
    px = px[~px.index.to_period("M").duplicated(keep="first")]          # drop the partial duplicate 2022-06-28 row
    ret = px.pct_change().dropna()                                       # month-m return = P_m / P_{m-1} - 1
    spx, ixic = ret["^GSPC"], ret["^IXIC"]
    comp = lambda r, k: (1 + r).rolling(k).apply(np.prod, raw=True) - 1
    F = pd.DataFrame({"SPX_1m": spx, "SPX_3m": comp(spx, 3), "SPX_12m": comp(spx, 12), "IXIC_1m": ixic,
                      "IXIC_3m": comp(ixic, 3), "SPX_vol12m": spx.rolling(12).std()})
    Z = F.shift(1)                                                       # features known at the end of month m-1
    d = pd.concat([Z, ret[ASSETS]], axis=1).dropna()
    return d.index, d[FEATURES].values, d[ASSETS].values


def make_folds(n_train=96, n_val=24, n_test=27, n_folds=3, path="data/Stocks.csv"):
    dates, Z, Y = load_samples(path)
    folds = []
    for k in range(n_folds):
        a = k * n_test
        sl = {"train": slice(a, a + n_train), "val": slice(a + n_train, a + n_train + n_val),
              "test": slice(a + n_train + n_val, a + n_train + n_val + n_test)}
        assert sl["test"].stop <= len(Y), "not enough months"
        mu, sd = Z[sl["train"]].mean(0), Z[sl["train"]].std(0)
        D = {s: dict(Z=(Z[v] - mu) / sd, Y=Y[v], dates=dates[v]) for s, v in sl.items()}
        S = LedoitWolf().fit(Y[sl["train"]]).covariance_
        folds.append((D, S))
    return folds, dates
