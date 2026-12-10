"""Solver + DFL-signal checks on the REAL-data folds.   python checks_real.py -> results_real/checks.json|txt"""
import json, numpy as np
import config as C
from dfl import qp
from dfl.real_data import make_folds
from dfl.train import predict, init_params, dfl_loss_grad
folds, _ = make_folds(**C.REAL); u = C.CAP
TAG = {3.0: "gamma3", 10.0: "base", 30.0: "gamma30"}
out, log = {"solver": [], "signal": []}, []
def say(s): print(s, flush=True); log.append(s)
for gamma in C.GAMMAS:
    M = np.load(f"results_real/{TAG[gamma]}/models.npz"); worst = dict(kkt=0, dx=0, dobj=0)
    for f, (D, S) in enumerate(folds):
        Yte, Zte = D["test"]["Y"], D["test"]["Z"]
        for nm, Cm in {"hindsight": Yte, "mse": predict(M[f"{f}_mse_0_W"], M[f"{f}_mse_0_b"], Zte), "dfl": predict(M[f"{f}_dfl_0_W"], M[f"{f}_dfl_0_b"], Zte)}.items():
            x, v = qp.solve_qp(Cm, S, gamma, u); worst["kkt"] = max(worst["kkt"], v.max())
            for i in range(len(Cm)):
                xs, _ = qp.solve_scipy(Cm[i], S, gamma, u)
                worst["dx"] = max(worst["dx"], np.abs(xs - x[i]).max())
                fo = lambda z: 0.5 * gamma * z @ S @ z - Cm[i] @ z; worst["dobj"] = max(worst["dobj"], abs(fo(xs) - fo(x[i])))
    out["solver"].append(dict(gamma=gamma, max_kkt=float(worst["kkt"]), max_dx_slsqp=float(worst["dx"]), max_dobj_slsqp=float(worst["dobj"])))
    say(f"[A] gamma={gamma:>4}: 3 folds x 27 months x {{hindsight, MSE, DFL}} | max KKT viol {worst['kkt']:.1e} | max|dx| vs SLSQP {worst['dx']:.1e} | max|d obj| {worst['dobj']:.1e}")
L = lambda Ch, Y, S, g: qp.cost(qp.solve_qp(Ch, S, g, u)[0], Y, S, g)
gamma = C.BASE_GAMMA; M = np.load("results_real/base/models.npz")
for f, (D, S) in enumerate(folds):
    Ztr, Ytr = D["train"]["Z"], D["train"]["Y"]; W0, b0 = init_params(Ztr, Ytr, 0)
    for label, (W, b) in {"initial": (W0, b0), "trained DFL": (M[f"{f}_dfl_0_W"], M[f"{f}_dfl_0_b"])}.items():
        Ch = predict(W, b, Ztr); x, _ = qp.solve_qp(Ch, S, gamma, u); h = 1e-5
        gi = qp.vjp_c(x, qp.grad_x(x, Ytr, S, gamma), S, gamma, u); gf = np.zeros_like(Ch); kink = np.zeros(len(Ch), bool)
        for j in range(Ch.shape[1]):
            e = np.zeros_like(Ch); e[:, j] = h
            gf[:, j] = (L(Ch + e, Ytr, S, gamma) - L(Ch - e, Ytr, S, gamma)) / (2 * h)
            for sgn in (1, -1):
                xp, _ = qp.solve_qp(Ch + sgn * e, S, gamma, u); kink |= (qp.free_mask(xp, u) != qp.free_mask(x, u)).any(1)
        ok = ~kink; nz = ok & (np.linalg.norm(gf, axis=1) > 1e-8)
        rel = (np.linalg.norm(gi - gf, axis=1)[nz] / np.linalg.norm(gf, axis=1)[nz]).max() if nz.any() else np.nan
        z, y = Ztr[:48], Ytr[:48]; _, dW, db, _ = dfl_loss_grad(W, b, z, y, S, gamma, u)
        L0 = lambda W_, b_: float(L(predict(W_, b_, z), y, S, gamma).mean()); dWf = np.zeros_like(W); dbf = np.zeros_like(b); hp = 1e-6
        for i in range(W.shape[0]):
            for k in range(W.shape[1]):
                Wp, Wm = W.copy(), W.copy(); Wp[i, k] += hp; Wm[i, k] -= hp; dWf[i, k] = (L0(Wp, b) - L0(Wm, b)) / (2 * hp)
            bp, bm = b.copy(), b.copy(); bp[i] += hp; bm[i] -= hp; dbf[i] = (L0(W, bp) - L0(W, bm)) / (2 * hp)
        gn = np.sqrt((dWf ** 2).sum() + (dbf ** 2).sum()); pr = np.sqrt(((dW - dWf) ** 2).sum() + ((db - dbf) ** 2).sum()) / gn
        rec = dict(fold=f, model=label, n_nonzero=int(nz.sum()), n_kink_excluded=int(kink.sum()), max_abs_err=float(np.abs(gi - gf)[ok].max()),
                   max_rel_err=float(rel), param_rel_err=float(pr), zero_grad_frac=float((qp.free_mask(x, u).sum(1) <= 1).mean()))
        out["signal"].append(rec)
        say(f"[B] fold {f} {label:11s}: dL/dc_hat on 96 train months ({rec['n_nonzero']} non-zero; {rec['n_kink_excluded']} at kinks excluded): max abs err {rec['max_abs_err']:.1e}, max rel err {rec['max_rel_err']:.1e} | param-grad rel err {pr:.1e} | zero-gradient months {rec['zero_grad_frac']:.0%}")
json.dump(out, open("results_real/checks.json", "w"), indent=1); open("results_real/checks.txt", "w").write("\n".join(log))
