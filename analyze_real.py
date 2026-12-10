"""Tables + figures for the real-data study.   python analyze_real.py"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import config as C
from dfl import qp
from dfl.real_data import make_folds, ASSETS
from dfl.train import predict, init_params
os.makedirs("results_real/tables", exist_ok=True); os.makedirs("results_real/figures", exist_ok=True)
folds, dates = make_folds(**C.REAL); u = C.CAP; NF = len(folds); n = len(ASSETS)
TAGS = {3.0: "gamma3", 10.0: "base", 30.0: "gamma30"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"mse": "#2b6cb0", "dfl": "#c05621", "plug": "#a0aec0", "ew": "#718096"}
cs = lambda a: np.concatenate(a)                      # concatenate folds -> 81 test months
G, A = {}, {}
for gamma, tag in TAGS.items():
    R = f"results_real/{tag}"; E = pd.read_csv(f"{R}/eval_by_model.csv"); Z = np.load(f"{R}/arrays.npz"); M = np.load(f"{R}/models.npz")
    H = json.load(open(f"{R}/hist.json")); V = pd.read_csv(f"{R}/regret_verification.csv")
    P = E.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()           # pool folds (equal 27 months each)
    summ = {m: {k: (P[P.method == m][k].mean(), P[P.method == m][k].std(ddof=1) if (P.method == m).sum() > 1 else 0.0)
                for k in ["test_mse", "mean_cost", "mean_regret", "mean_port_return", "ic", "l1_gap"]} for m in P.method.unique()}
    Y = cs([Z[f"Y_{f}"] for f in range(NF)]); Xh = cs([Z[f"Xstar_{f}"] for f in range(NF)])
    reg = {m: np.mean([cs([Z[f"reg_{m}_{f}_{s}"] for f in range(NF)]) for s in C.SEEDS], 0) for m in ("mse", "dfl")}      # seed-avg per month
    reg["mean_plugin"] = cs([Z[f"reg_mean_plugin_{f}"] for f in range(NF)]); reg["equal_weight"] = cs([Z[f"reg_equal_weight_{f}"] for f in range(NF)])
    def paired(a, b):
        d = reg[a] - reg[b]; return dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), frac_b_better=float((d > 0).mean()))
    pairs = {f"{a}-{b}": paired(a, b) for a, b in [("mse", "dfl"), ("mse", "equal_weight"), ("dfl", "equal_weight"), ("mse", "mean_plugin"), ("dfl", "mean_plugin"), ("mean_plugin", "equal_weight")]}
    # ---- decomposition of prediction error vs observed y, decision shift vs baseline, deviation IC
    dec = {}
    Xplug = cs([Z[f"X_mean_plugin_{f}"] for f in range(NF)]); ctr_mean = np.vstack([np.tile(D["train"]["Y"].mean(0), (len(D["test"]["Y"]), 1)) for D, S in folds])
    Sfold = np.concatenate([np.full(len(D["test"]["Y"]), f) for f, (D, S) in enumerate(folds)])
    cost_of = lambda X: np.concatenate([qp.cost(X[Sfold == f], Y[Sfold == f], folds[f][1], gamma) for f in range(NF)])
    c_plug = cost_of(Xplug)
    for m in ("mse", "dfl"):
        rec = []
        for s in C.SEEDS:
            Ch = cs([Z[f"C_{m}_{f}_{s}"] for f in range(NF)]); X = cs([Z[f"X_{m}_{f}_{s}"] for f in range(NF)]); e = Ch - Y
            lvl = e.mean(1); cen = e - lvl[:, None]
            dev = Ch - ctr_mean
            rec.append(dict(mse=np.mean(e ** 2), level=np.mean(lvl ** 2), centred=np.mean(cen ** 2),
                            spread=Ch.std(1).mean() / Y.std(1).mean(), spread_dev=dev.std(1).mean(),
                            dev_ic=np.mean([spearmanr(dev[i], Y[i] - ctr_mean[i])[0] for i in range(len(Y))]),
                            shift=np.abs(X - Xplug).sum(1).mean(), gain=float((c_plug - cost_of(X)).mean()),
                            nnz=(X > 1e-9).sum(1).mean(), maxw=X.max(1).mean()))
        dec[m] = {k: (float(np.mean([r[k] for r in rec])), float(np.std([r[k] for r in rec], ddof=1))) for k in rec[0]}
    e0 = ctr_mean - Y; dec["mean_plugin"] = dict(mse=(float(np.mean(e0 ** 2)), 0), level=(float(np.mean(e0.mean(1) ** 2)), 0), centred=(float(np.mean((e0 - e0.mean(1, keepdims=True)) ** 2)), 0))
    # ---- zero-gradient fraction on TRAIN months
    zg = {"init": [], "mse": [], "dfl": []}
    for f, (D, S) in enumerate(folds):
        Ztr, Ytr = D["train"]["Z"], D["train"]["Y"]
        for m in ("mse", "dfl"):
            for s in C.SEEDS:
                x, _ = qp.solve_qp(predict(M[f"{f}_{m}_{s}_W"], M[f"{f}_{m}_{s}_b"], Ztr), S, gamma, u); zg[m].append((qp.free_mask(x, u).sum(1) <= 1).mean())
        W0, b0 = init_params(Ztr, Ytr, 0); x, _ = qp.solve_qp(predict(W0, b0, Ztr), S, gamma, u); zg["init"].append((qp.free_mask(x, u).sum(1) <= 1).mean())
        xh, _ = qp.solve_qp(Ytr, S, gamma, u); zg.setdefault("hind", []).append((qp.free_mask(xh, u).sum(1) >= 2).mean())
    zg = {k: float(np.mean(v)) for k, v in zg.items()}
    G[gamma] = dict(E=E, P=P, summ=summ, pairs=pairs, dec=dec, zg=zg, reg=reg, Y=Y, Xh=Xh, V=V, H=H, Z=Z, Sfold=Sfold, ctr=ctr_mean, Xplug=Xplug)
base = G[10.0]
# ================================================================ tables
fm = lambda t, d=4: f"{t[0]:.{d}f} ± {t[1]:.{d}f}"
rows = []
for nm, k in [("Linear + MSE loss", "mse"), ("Linear + DFL loss", "dfl"), ("Baseline: train-mean plug-in", "mean_plugin"), ("Baseline: equal weight 1/n", "equal_weight")]:
    s = base["summ"][k]; rows.append({"Model": nm, "Test MSE vs y": fm(s["test_mse"]) if k != "equal_weight" else "-", "Mean realised cost": fm(s["mean_cost"]), "Mean regret": fm(s["mean_regret"]),
                                       "Mean monthly return": fm(s["mean_port_return"]), "Rank IC": fm(s["ic"], 3) if k in ("mse", "dfl") else "-", "L1 gap to hindsight": fm(s["l1_gap"], 3)})
pd.DataFrame(rows).to_csv("results_real/tables/main_table_gamma10.csv", index=False)
sw = []
for g, d in G.items():
    r = {"gamma": g}
    for k in ("mse", "dfl", "mean_plugin", "equal_weight"): r[f"regret {k}"] = fm(d["summ"][k]["mean_regret"])
    for k, v in d["pairs"].items(): r[f"paired {k}"] = f"{v['diff']:+.4f} ± {v['se']:.4f}"
    r["test MSE mse/dfl/plugin"] = f"{d['summ']['mse']['test_mse'][0]:.4f} / {d['summ']['dfl']['test_mse'][0]:.4f} / {d['summ']['mean_plugin']['test_mse'][0]:.4f}"
    r["rank IC mse/dfl"] = f"{d['summ']['mse']['ic'][0]:.3f} / {d['summ']['dfl']['ic'][0]:.3f}"
    r["zero-grad train months init/mse/dfl"] = f"{d['zg']['init']:.2f} / {d['zg']['mse']:.2f} / {d['zg']['dfl']:.2f}"; r["hindsight months with >=2 free assets"] = f"{d['zg']['hind']:.2f}"
    for m in ("mse", "dfl"): r[f"shift vs plug-in / gain ({m})"] = f"{d['dec'][m]['shift'][0]:.3f} / {d['dec'][m]['gain'][0]:+.4f}"
    sw.append(r)
pd.DataFrame(sw).to_csv("results_real/tables/sweep_gamma.csv", index=False)
pd.DataFrame([{"gamma": g, "model": m, **{k: fm(v) if k not in ("spread", "dev_ic", "shift", "nnz", "maxw") else fm(v, 3) for k, v in d["dec"][m].items()}} for g, d in G.items() for m in ("mse", "dfl")]).to_csv("results_real/tables/error_decomposition.csv", index=False)
fold_rows = []
for f in range(NF):
    e = base["E"][base["E"].fold == f]; r = {"fold": f, "test months": f"{folds[f][0]['test']['dates'][0]:%Y-%m}..{folds[f][0]['test']['dates'][-1]:%Y-%m}"}
    for m in ("mse", "dfl", "mean_plugin", "equal_weight"): r[f"regret {m}"] = f"{e[e.method == m].mean_regret.mean():.4f}"
    fold_rows.append(r)
pd.DataFrame(fold_rows).to_csv("results_real/tables/per_fold_gamma10.csv", index=False)
# ================================================================ case-study months (gamma=10, seed 0)
rec = pd.concat([pd.read_csv(f"results_real/base/sample_records_fold{f}_seed0.csv") for f in range(NF)], ignore_index=True)
d0 = (rec.regret_mse - rec.regret_dfl).values; same = np.abs(d0) < 1e-9; cand = np.where(~same)[0]
iA, iB = int(np.argmax(d0)), int(np.argmin(d0)); iC = int(cand[np.argmin(np.abs(np.abs(d0[cand]) - np.median(np.abs(d0[cand]))))])
inst = []
for lab, i in [("A: DFL much better", iA), ("B: MSE much better", iB), ("C: typical difference", iC)]:
    r = rec.iloc[i]; g = lambda p: np.array([r[f"{p}_{a}"] for a in ASSETS])
    inst.append(dict(label=lab, i=i, month=r.month, fold=int(r.fold), regret_mse=float(r.regret_mse), regret_dfl=float(r.regret_dfl), regret_plug=float(r.regret_mean_plugin),
                     y=g("y"), c_mse=g("chat_mse"), c_dfl=g("chat_dfl"), x_h=g("x_hindsight"), x_mse=g("x_mse"), x_dfl=g("x_dfl")))
rows = []
for r in inst:
    for j, a in enumerate(ASSETS):
        if max(r["x_h"][j], r["x_mse"][j], r["x_dfl"][j]) > 1e-6:
            rows.append(dict(instance=r["label"], month=r["month"], asset=a, y=r["y"][j], c_mse=r["c_mse"][j], c_dfl=r["c_dfl"][j], x_hindsight=r["x_h"][j], x_mse=r["x_mse"][j], x_dfl=r["x_dfl"][j],
                             regret_mse=r["regret_mse"], regret_dfl=r["regret_dfl"]))
pd.DataFrame(rows).to_csv("results_real/tables/instance_analysis.csv", index=False)
json.dump(dict(instances=[{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in inst], identical_frac=float(same.mean()),
               mean_train_returns=[folds[f][0]["train"]["Y"].mean(0).round(4).tolist() for f in range(NF)]), open("results_real/analysis_instances.json", "w"), indent=1)
# ================================================================ figures
H = base["H"]["hists"]; ep = np.arange(1, C.REAL_EPOCHS + 1)
get = lambda m, k: np.array([[h[k] for h in H[f"{f}_{m}_{s}"]["hist"]] for f in range(NF) for s in C.SEEDS])
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0))
def lines(a, m, k, lab=None):                       # one line per fold: mean over the 5 seeds
    for f in range(NF):
        y = np.mean([[h[k] for h in H[f"{f}_{m}_{s}"]["hist"]] for s in C.SEEDS], 0)
        a.plot(ep, y, color=COL[m], lw=1, alpha=0.9, ls=["-", "--", ":"][f], label=(lab if (lab and f == 0) else None))
lines(ax[0], "mse", "train_loss"); ax[0].set_title("MSE model: train MSE")
lines(ax[1], "dfl", "train_loss"); ax[1].set_title("DFL model: training loss\n(mean realised cost)")
for m, lab in (("mse", "MSE loss"), ("dfl", "DFL loss")): lines(ax[2], m, "val_mse", lab); lines(ax[3], m, "val_regret")
ax[2].set_yscale("log"); ax[2].set_title("Validation MSE vs y"); ax[3].set_title("Validation regret"); ax[2].legend()
for a in ax: a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("results_real/figures/fig1_training_curves.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3)); xs = np.arange(3); w = 0.2
for k, (key, lab, c) in enumerate([("equal_weight", "Equal weight", COL["ew"]), ("mean_plugin", "Mean plug-in", COL["plug"]), ("mse", "MSE loss", COL["mse"]), ("dfl", "DFL loss", COL["dfl"])]):
    ax[0].bar(xs + (k - 1.5) * w, [G[g]["summ"][key]["mean_regret"][0] for g in TAGS], w, yerr=[G[g]["summ"][key]["mean_regret"][1] for g in TAGS], color=c, label=lab, capsize=2)
ax[0].set_xticks(xs); ax[0].set_xticklabels([f"γ={g:g}" for g in TAGS]); ax[0].set_ylim(0.03, 0.061); ax[0].set_ylabel("mean test regret (81 months)"); ax[0].legend(ncol=4, fontsize=6, loc="upper center"); ax[0].set_title("Regret by risk aversion (mean ± sd over seeds)")
for key, lab in [("mse", "MSE loss"), ("dfl", "DFL loss")]:
    ax[1].errorbar(xs, [G[g]["summ"][key]["test_mse"][0] for g in TAGS], [G[g]["summ"][key]["test_mse"][1] for g in TAGS], marker="o", color=COL[key], label=lab, capsize=2)
ax[1].axhline(G[10.0]["summ"]["mean_plugin"]["test_mse"][0], color=COL["plug"], ls="--", label="mean plug-in"); ax[1].set_yscale("log")
ax[1].set_xticks(xs); ax[1].set_xticklabels([f"γ={g:g}" for g in TAGS]); ax[1].set_ylabel("test MSE vs y"); ax[1].set_title("Prediction accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("results_real/figures/fig2_gamma_sweep.png"); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.3), sharex=True); xa = np.arange(n)
for c, r in enumerate(inst):
    a = ax[0, c]; a.bar(xa - 0.27, r["x_h"], 0.27, color="#2f855a", label="hindsight x*"); a.bar(xa, r["x_mse"], 0.27, color=COL["mse"], label="MSE model"); a.bar(xa + 0.27, r["x_dfl"], 0.27, color=COL["dfl"], label="DFL model")
    a.set_title(f'{r["label"]} ({r["month"]})\nregret MSE {max(r["regret_mse"],0):.3f}, DFL {max(r["regret_dfl"],0):.3f}', fontsize=7.5)
    b = ax[1, c]; b.plot(xa, r["y"], "k.", ms=5, label="observed y"); b.plot(xa, r["c_mse"], "s", color=COL["mse"], ms=3, label="ĉ (MSE)"); b.plot(xa, r["c_dfl"], "^", color=COL["dfl"], ms=3.5, label="ĉ (DFL)")
    b.axhline(0, color="#cbd5e0", lw=0.5); b.set_xticks(xa); b.set_xticklabels(ASSETS, rotation=60, fontsize=6)
ax[1, 0].set_ylim(-0.6, 0.95); ax[0, 0].set_ylabel("portfolio weight"); ax[1, 0].set_ylabel("monthly return"); ax[0, 2].legend(fontsize=6, loc="upper right"); ax[1, 0].legend(fontsize=5.5, loc="upper left", ncol=3)
plt.tight_layout(); plt.savefig("results_real/figures/fig3_instances.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3)); mon = pd.to_datetime(rec.month)
for g, ls in [(10.0, "-"), (30.0, "--")]:
    d = (G[g]["reg"]["dfl"] - G[g]["reg"]["mse"]); ax[0].plot(mon, np.cumsum(d), color=COL["dfl"], ls=ls, label=f"γ={g:g}")
for f in range(1, NF): ax[0].axvline(mon[f * C.REAL["n_test"]], color="#cbd5e0", lw=0.8)
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("cumulative regret gap (DFL − MSE)"); ax[0].set_title("Cumulative regret gap over test months\n(above 0 = DFL worse)"); ax[0].legend()
for m in ("mse", "dfl"):
    X = cs([base["Z"][f"X_{m}_{f}_0"] for f in range(NF)]); sh = np.abs(X - base["Xplug"]).sum(1)
    cp = np.concatenate([qp.cost(base["Xplug"][base["Sfold"] == f], base["Y"][base["Sfold"] == f], folds[f][1], 10.0) for f in range(NF)])
    cm = np.concatenate([qp.cost(X[base["Sfold"] == f], base["Y"][base["Sfold"] == f], folds[f][1], 10.0) for f in range(NF)])
    ax[1].scatter(sh, cp - cm, s=7, color=COL[m], alpha=0.7, label="MSE model" if m == "mse" else "DFL model")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xlabel("decision shift ‖x̂ − x_plug-in‖₁"); ax[1].set_ylabel("gain vs plug-in (cost_plug − cost)"); ax[1].set_title("Does moving away from the baseline pay?\n(γ=10, seed 0, 81 months)"); ax[1].legend()
plt.tight_layout(); plt.savefig("results_real/figures/fig4_shift_gain.png"); plt.close()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(pd.read_csv("results_real/tables/main_table_gamma10.csv").to_string()); print(pd.read_csv("results_real/tables/sweep_gamma.csv").T.to_string())
print(pd.read_csv("results_real/tables/error_decomposition.csv").T.to_string()); print(pd.read_csv("results_real/tables/per_fold_gamma10.csv").to_string())
print(pd.read_csv("results_real/tables/instance_analysis.csv").round(3).to_string())

# ================================================================ extra statistics saved for the report
extra = {}
for g, d in G.items():
    jm = []
    for f in range(NF):
        S = folds[f][1]; X = d["Z"][f"X_mse_{f}_0"]; J = qp.jacobian(X, S, g, u); fn = np.linalg.norm(J, axis=(1, 2)); jm.append(fn[fn > 1e-6])
    jm = np.concatenate(jm)
    extra[str(g)] = dict(summ={m: {k: list(v) for k, v in s.items()} for m, s in d["summ"].items()}, pairs=d["pairs"],
                         dec={m: {k: list(v) for k, v in s.items()} for m, s in d["dec"].items()}, zg=d["zg"],
                         jac_median_nonzero=float(np.median(jm)), jac_frac_nonzero=float(len(jm) / (NF * C.REAL["n_test"])),
                         verif_max_diff=float(d["V"].max_abs_diff.max()), verif_min_regret=float(d["V"].min_regret_indep.min()),
                         best_cfg=d["H"]["best_cfg"])
# feature extremeness vs DFL disadvantage
from dfl.real_data import FEATURES
mz, outside, month = [], [], []
for f, (D, S) in enumerate(folds):
    Zte, Ztr = D["test"]["Z"], D["train"]["Z"]
    for i, dd in enumerate(D["test"]["dates"]):
        mz.append(np.abs(Zte[i]).max()); month.append(dd.strftime("%Y-%m")); outside.append(bool((Zte[i] > Ztr.max(0)).any() or (Zte[i] < Ztr.min(0)).any()))
dd_ = base["reg"]["dfl"] - base["reg"]["mse"]; rho = spearmanr(mz, dd_)
mi = month.index("2020-04"); extra["extremeness"] = dict(spearman=float(rho[0]), p=float(rho[1]), n_outside_train_range=int(sum(outside)), maxabsz_2020_04=float(mz[mi]),
                                                         outside_2020_04=bool(outside[mi]))
json.dump(extra, open("results_real/analysis.json", "w"), indent=1)
print({k: (v["jac_median_nonzero"], v["jac_frac_nonzero"]) for k, v in extra.items() if k != "extremeness"}, extra["extremeness"])
