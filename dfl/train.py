"""Linear predictor c_hat = W z + b trained by Adam with (a) MSE loss or (b) DFL (task) loss."""
import numpy as np
from . import qp


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            q -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


def init_params(Z, Y, seed):
    rng = np.random.default_rng(10_000 + seed)           # same seed -> same init for both methods
    W = 0.01 * rng.normal(size=(Y.shape[1], Z.shape[1]))
    b = Y.mean(0).copy()
    return W, b


def predict(W, b, Z):
    return Z @ W.T + b


def evaluate(Chat, Y, S, gamma, u, Xstar=None, Ystar_cost=None):
    """Decisions from predictions, realised cost with the OBSERVED outcome, hindsight optimum, regret."""
    X, v = qp.solve_qp(Chat, S, gamma, u)
    if Xstar is None:
        Xstar, _ = qp.solve_qp(Y, S, gamma, u)
    cs = qp.cost(Xstar, Y, S, gamma)
    ch = qp.cost(X, Y, S, gamma)
    return dict(X=X, Xstar=Xstar, cost=ch, cost_star=cs, regret=ch - cs, kkt=v)


def mse_loss_grad(W, b, z, y, wd=0.0):
    """Mean squared prediction error and its gradient w.r.t. (W, b)."""
    ch = predict(W, b, z)
    dC = 2.0 * (ch - y) / (len(z) * y.shape[1])
    return float(np.mean((ch - y) ** 2)), dC.T @ z + 2 * wd * W, dC.sum(0), ch


def dfl_loss_grad(W, b, z, y, S, gamma, u, wd=0.0):
    """DFL (task) loss = mean realised cost f(x*(c_hat); y) and its exact gradient w.r.t. (W, b).

    dL/dc_hat = (dx*/dc_hat)' grad_x f(x*; y), with dx*/dc_hat obtained from the KKT system (qp.vjp_c).
    """
    ch = predict(W, b, z)
    x, _ = qp.solve_qp(ch, S, gamma, u)
    g = qp.grad_x(x, y, S, gamma)                  # dL/dx evaluated at the OBSERVED outcome
    dC = qp.vjp_c(x, g, S, gamma, u) / len(z)
    return float(qp.cost(x, y, S, gamma).mean()), dC.T @ z + 2 * wd * W, dC.sum(0), x


def train(method, D, S, gamma, u, lr, wd, epochs=40, batch=100, seed=0, track=True):
    assert method in ("mse", "dfl")
    Ztr, Ytr, Zva, Yva = D["train"]["Z"], D["train"]["Y"], D["val"]["Z"], D["val"]["Y"]
    W, b = init_params(Ztr, Ytr, seed)
    opt = Adam([W, b], lr)
    rng = np.random.default_rng(20_000 + seed)           # minibatch order
    Xs_va, _ = qp.solve_qp(Yva, S, gamma, u)
    cs_va = qp.cost(Xs_va, Yva, S, gamma)
    N = len(Ztr)
    hist = []
    best = (np.inf, None, -1)
    for ep in range(epochs):
        perm = rng.permutation(N)
        tr_loss = []
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            z, y = Ztr[idx], Ytr[idx]
            if method == "mse":
                loss, dW, db, _ = mse_loss_grad(W, b, z, y, wd)
            else:
                loss, dW, db, _ = dfl_loss_grad(W, b, z, y, S, gamma, u, wd)
            tr_loss.append(loss)
            opt.step([dW, db])
        # ---- per-epoch validation (both metrics for both methods; selection uses the method's own loss)
        cv = predict(W, b, Zva)
        mse_va = float(np.mean((cv - Yva) ** 2))
        xv, _ = qp.solve_qp(cv, S, gamma, u)
        cost_va = float(qp.cost(xv, Yva, S, gamma).mean())
        reg_va = cost_va - float(cs_va.mean())
        own = mse_va if method == "mse" else cost_va
        hist.append(dict(epoch=ep + 1, train_loss=float(np.mean(tr_loss)), val_mse=mse_va,
                         val_cost=cost_va, val_regret=reg_va))
        if own < best[0]:
            best = (own, (W.copy(), b.copy()), ep + 1)
    return dict(W=best[1][0], b=best[1][1], best_epoch=best[2], best_val=best[0], hist=hist)
