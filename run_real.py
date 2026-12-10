"""Real-data study: one gamma setting over all chronological folds.   python run_real.py --gamma 10 --tag base"""
import argparse, json, os, time, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import config as C
from dfl import qp
from dfl.qp import independent_regret
from dfl.real_data import make_folds, ASSETS
from dfl.train import train, predict, evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--gamma", type=float, required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--cap", type=float, default=C.CAP); a = ap.parse_args()
gamma, u = a.gamma, a.cap
out = f"results_real/{a.tag}"; os.makedirs(out, exist_ok=True)
folds, dates = make_folds(**C.REAL)
rows, tune, ver, arrays, hists, cfgs, models = [], [], [], {}, {}, {}, {}
def ic(Ch, Y): return float(np.mean([spearmanr(Ch[i], Y[i])[0] for i in range(len(Y))]))

for f, (D, S) in enumerate(folds):
    t0 = time.time()
    Yte, Zte, Dte = D["test"]["Y"], D["test"]["Z"], D["test"]["dates"]
    Xs, kk = qp.solve_qp(Yte, S, gamma, u); cs = qp.cost(Xs, Yte, S, gamma)
    arrays[f"Xstar_{f}"], arrays[f"Y_{f}"] = Xs, Yte
    best_cfg = {}
    for m in ("mse", "dfl"):                                   # identical 6-point grid, tuning seed outside eval seeds
        best = (np.inf, None)
        for lr, wd in itertools.product(C.REAL_GRID["lr"], C.REAL_GRID["wd"]):
            r = train(m, D, S, gamma, u, lr, wd, C.REAL_EPOCHS, C.REAL_BATCH, seed=C.TUNE_SEED)
            tune.append(dict(fold=f, method=m, lr=lr, wd=wd, best_epoch=r["best_epoch"], val_selection_loss=r["best_val"]))
            if r["best_val"] < best[0]: best = (r["best_val"], (lr, wd))
        best_cfg[m] = best[1]
    cfgs[f] = best_cfg
    preds = {}
    for m in ("mse", "dfl"):
        lr, wd = best_cfg[m]
        for s in C.SEEDS:
            r = train(m, D, S, gamma, u, lr, wd, C.REAL_EPOCHS, C.REAL_BATCH, seed=s)
            Ch = predict(r["W"], r["b"], Zte); preds[(m, s)] = Ch
            ev = evaluate(Ch, Yte, S, gamma, u, Xs)
            hists[f"{f}_{m}_{s}"] = dict(hist=r["hist"], best_epoch=r["best_epoch"])
            models[f"{f}_{m}_{s}_W"], models[f"{f}_{m}_{s}_b"] = r["W"], r["b"]
            arrays.update({f"C_{m}_{f}_{s}": Ch, f"X_{m}_{f}_{s}": ev["X"], f"reg_{m}_{f}_{s}": ev["regret"]})
            rows.append(dict(fold=f, method=m, seed=s, test_mse=float(np.mean((Ch - Yte) ** 2)), mean_cost=ev["cost"].mean(),
                             mean_regret=ev["regret"].mean(), mean_port_return=float((ev["X"] * Yte).sum(1).mean()),
                             ic=ic(Ch, Yte), l1_gap=np.abs(ev["X"] - Xs).sum(1).mean()))
    # baselines: train-mean plug-in (same solver) and equal weight
    cm = np.tile(D["train"]["Y"].mean(0), (len(Yte), 1)); ev = evaluate(cm, Yte, S, gamma, u, Xs)
    arrays.update({f"X_mean_plugin_{f}": ev["X"], f"reg_mean_plugin_{f}": ev["regret"]})
    rows.append(dict(fold=f, method="mean_plugin", seed=-1, test_mse=float(np.mean((cm - Yte) ** 2)), mean_cost=ev["cost"].mean(),
                     mean_regret=ev["regret"].mean(), mean_port_return=float((ev["X"] * Yte).sum(1).mean()), ic=np.nan,
                     l1_gap=np.abs(ev["X"] - Xs).sum(1).mean()))
    xe = np.full_like(Yte, 1.0 / len(ASSETS)); ce = qp.cost(xe, Yte, S, gamma)
    arrays.update({f"X_equal_weight_{f}": xe, f"reg_equal_weight_{f}": ce - cs})
    rows.append(dict(fold=f, method="equal_weight", seed=-1, test_mse=np.nan, mean_cost=ce.mean(), mean_regret=(ce - cs).mean(),
                     mean_port_return=float((xe * Yte).sum(1).mean()), ic=np.nan, l1_gap=np.abs(xe - Xs).sum(1).mean()))
    # independent regret verification (SLSQP decision + SLSQP hindsight) on EVERY test month, every model
    for (m, s), Ch in list(preds.items()) + [(("mean_plugin", -1), cm)]:
        key = f"reg_{m}_{f}_{s}" if s >= 0 else f"reg_{m}_{f}"
        ri = independent_regret(Ch, Yte, S, gamma, u); rm = arrays[key]
        ver.append(dict(fold=f, method=m, seed=s, n=len(rm), max_abs_diff=float(np.abs(ri - rm).max()),
                        min_regret_main=float(rm.min()), min_regret_indep=float(ri.min())))
    # identity check: regret >= (gamma/2)(x-x*)' S (x-x*)
    for m in ("mse", "dfl"):
        for s in C.SEEDS:
            dx = arrays[f"X_{m}_{f}_{s}"] - Xs; lb = 0.5 * gamma * np.einsum("bi,ij,bj->b", dx, S, dx)
            assert (arrays[f"reg_{m}_{f}_{s}"] >= lb - 1e-10).all()
    # sample-level records for seed 0
    rec = {"fold": f, "month": [d.strftime("%Y-%m") for d in Dte]}
    cols = {"fold": np.full(len(Yte), f), "month": rec["month"]}
    for nm, arr in [("y", Yte), ("chat_mse", preds[("mse", 0)]), ("chat_dfl", preds[("dfl", 0)]), ("x_hindsight", Xs),
                    ("x_mse", arrays[f"X_mse_{f}_0"]), ("x_dfl", arrays[f"X_dfl_{f}_0"])]:
        for j, nmj in enumerate(ASSETS): cols[f"{nm}_{nmj}"] = arr[:, j]
    cols.update(cost_hindsight=cs, regret_mse=arrays[f"reg_mse_{f}_0"], regret_dfl=arrays[f"reg_dfl_{f}_0"],
                regret_mean_plugin=arrays[f"reg_mean_plugin_{f}"], regret_equal_weight=arrays[f"reg_equal_weight_{f}"])
    pd.DataFrame(cols).to_csv(f"{out}/sample_records_fold{f}_seed0.csv", index=False)
    print(f"[{a.tag}] fold {f} done in {time.time()-t0:.0f}s; cfg {best_cfg}", flush=True)

pd.DataFrame(rows).to_csv(f"{out}/eval_by_model.csv", index=False); pd.DataFrame(tune).to_csv(f"{out}/tuning.csv", index=False)
pd.DataFrame(ver).to_csv(f"{out}/regret_verification.csv", index=False)
np.savez(f"{out}/arrays.npz", **arrays); np.savez(f"{out}/models.npz", **models)
json.dump(dict(best_cfg=cfgs, hists=hists), open(f"{out}/hist.json", "w"))
E = pd.DataFrame(rows); P = E.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
print(P.groupby("method")[["test_mse", "mean_cost", "mean_regret", "ic"]].agg(["mean", "std"]).round(5).to_string())
print("max |regret diff| vs SLSQP:", pd.DataFrame(ver).max_abs_diff.max(), " min regret:", pd.DataFrame(ver).min_regret_indep.min())
