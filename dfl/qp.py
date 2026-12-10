"""Batched solver, KKT check and implicit differentiation for the allocation QP

    x*(c) = argmin_x  (gamma/2) x' S x - c' x    s.t.  1'x = 1,  0 <= x <= u

S is symmetric positive definite, so the objective is strongly convex and x*(c) is unique.
Only NumPy/SciPy are used (no CVXPY / PyTorch available offline).
"""
import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- objective
def cost(x, y, S, gamma):
    """Realised cost f(x; y) = gamma/2 x'Sx - y'x  (negative utility). x, y: (B,n)."""
    return 0.5 * gamma * np.einsum("bi,ij,bj->b", x, S, x) - np.sum(x * y, axis=1)


def grad_x(x, y, S, gamma):
    return gamma * x @ S - y          # S symmetric


# ----------------------------------------------------------------------------- projection
def proj_capped_simplex(v, u, iters=24):
    """Row-wise Euclidean projection onto {x: 1'x=1, 0<=x<=u}.

    x = clip(v - tau, 0, u); tau is bracketed by bisection and then finished exactly: once the
    bracket is tiny the free/upper sets are fixed and tau solves one linear equation.
    """
    lo = v.min(axis=1, keepdims=True) - u
    hi = v.max(axis=1, keepdims=True)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        big = np.clip(v - mid, 0.0, u).sum(axis=1, keepdims=True) > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    tau = 0.5 * (lo + hi)
    w = v - tau
    F = (w > 0) & (w < u)
    U = w >= u
    nF = F.sum(axis=1, keepdims=True)
    tau_x = ((v * F).sum(axis=1, keepdims=True) + u * U.sum(axis=1, keepdims=True) - 1.0) / np.maximum(nF, 1)
    tau = np.where(nF > 0, tau_x, tau)
    return np.clip(v - tau, 0.0, u)


# ----------------------------------------------------------------------------- KKT
def free_mask(x, u, tol=1e-10):
    return (x > tol) & (x < u - tol)


def kkt_report(x, c, S, gamma, u, tol=1e-10):
    """Max KKT violation per instance (stationarity, primal & dual feasibility, compl. slackness).

    Lagrangian: L = f(x) + nu(1'x-1) - lam'x + mu'(x-u),  lam, mu >= 0.
    With g = gamma S x - c:  g_i + nu = lam_i - mu_i.
    """
    g = grad_x(x, c, S, gamma)
    free = free_mask(x, u, tol)
    nfree = free.sum(1)
    nu = np.where(nfree > 0, -(g * free).sum(1) / np.maximum(nfree, 1), -g.mean(1))
    r = g + nu[:, None]
    low = x <= tol
    up = x >= u - tol
    v_stat = np.where(free, np.abs(r), 0.0).max(1)
    v_low = np.where(low, np.maximum(0.0, -r), 0.0).max(1)     # lam = r >= 0
    v_up = np.where(up & ~low, np.maximum(0.0, r), 0.0).max(1)  # mu = -r >= 0
    v_prim = np.maximum(np.abs(x.sum(1) - 1.0),
                        np.maximum(np.maximum(-x, x - u).max(1), 0.0))
    return np.max(np.stack([v_stat, v_low, v_up, v_prim]), axis=0), nu


# ----------------------------------------------------------------------------- solver
def _kkt_matrix(S, gamma, m):
    B, n = m.shape
    K = np.zeros((B, n + 1, n + 1))
    K[:, :n, :n] = gamma * S[None] * m[:, :, None] * m[:, None, :]
    idx = np.arange(n)
    K[:, idx, idx] += (1.0 - m)                   # fixed variables: identity rows
    K[:, :n, n] = m
    K[:, n, :n] = m
    K[:, n, n] = -1e-12                           # keeps the system nonsingular if nothing is free
    return K


def _polish(x, c, S, gamma, u, tol=1e-10):
    """Newton step on the guessed active set. Returns candidate x (feasible or not)."""
    B, n = x.shape
    m = free_mask(x, u, tol).astype(float)
    fixed_val = x * (1.0 - m)
    K = _kkt_matrix(S, gamma, m)
    rhs = np.zeros((B, n + 1))
    rhs[:, :n] = m * (c - gamma * fixed_val @ S) + fixed_val
    rhs[:, n] = 1.0 - fixed_val.sum(1)
    sol = np.linalg.solve(K, rhs[:, :, None])[:, :, 0]
    return sol[:, :n]


def solve_qp(c, S, gamma, u, max_rounds=8, kkt_tol=1e-9):
    """Batched exact solve. c: (B,n). Returns x (B,n), kkt violation (B,)."""
    c = np.atleast_2d(c)
    B, n = c.shape
    L = gamma * np.linalg.eigvalsh(S)[-1]
    x = np.full((B, n), 1.0 / n)
    z, t = x.copy(), 1.0
    bad = np.arange(B)
    viol = np.full(B, np.inf)
    iters = 40
    for rnd in range(max_rounds):
        xb, zb = x[bad], z[bad]
        tb = t
        for _ in range(iters):                      # FISTA (accelerated projected gradient)
            xn = proj_capped_simplex(zb - (gamma * zb @ S - c[bad]) / L, u)
            tn = 0.5 * (1 + np.sqrt(1 + 4 * tb * tb))
            zb = xn + (tb - 1) / tn * (xn - xb)
            xb, tb = xn, tn
        # Newton polish on the identified active set (accept only if it is feasible)
        for _ in range(3):
            cand = _polish(xb, c[bad], S, gamma, u)
            ok = (cand.min(1) >= -1e-12) & (cand.max(1) <= u + 1e-12)
            cand = np.clip(cand, 0.0, u)
            xb = np.where(ok[:, None], cand, xb)
        x[bad] = xb
        z[bad] = xb
        v, _ = kkt_report(x[bad], c[bad], S, gamma, u)
        viol[bad] = v
        bad = bad[v > kkt_tol]
        if bad.size == 0:
            break
        iters *= 2
    return x, viol


# ----------------------------------------------------------------------------- differentiation
def vjp_c(x, g_out, S, gamma, u, tol=1e-10):
    """Implicit-differentiation VJP: returns (dL/dc) given dL/dx = g_out, via the KKT system.

    On the free set F (strict complementarity assumed) x_F solves
        [gamma S_FF  1; 1'  0][x_F; nu] = [c_F - gamma S_FA x_A; 1 - 1'x_A],  x_A fixed,
    so dx_F/dc_F = [K^{-1}]_{FF} and dx_A/dc = 0.
    """
    B, n = x.shape
    m = free_mask(x, u, tol).astype(float)
    K = _kkt_matrix(S, gamma, m)
    rhs = np.zeros((B, n + 1))
    rhs[:, :n] = m * g_out
    sol = np.linalg.solve(K, rhs[:, :, None])[:, :, 0]
    return m * sol[:, :n]


def jacobian(x, S, gamma, u, tol=1e-10):
    """Full Jacobian dx*/dc, shape (B,n,n) (used only in checks / analysis)."""
    B, n = x.shape
    m = free_mask(x, u, tol).astype(float)
    K = _kkt_matrix(S, gamma, m)
    rhs = np.zeros((B, n + 1, n))
    rhs[:, :n, :] = np.einsum("bi,ij->bij", m, np.eye(n))
    sol = np.linalg.solve(K, rhs)
    return sol[:, :n, :] * m[:, :, None]


# ----------------------------------------------------------------------------- independent solver
def solve_scipy(c, S, gamma, u, method="SLSQP"):
    """Independent single-instance solve with SciPy (different algorithm, no shared code)."""
    n = len(c)
    f = lambda x: 0.5 * gamma * x @ S @ x - c @ x
    jf = lambda x: gamma * S @ x - c
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n)}]
    res = minimize(f, np.full(n, 1.0 / n), jac=jf, bounds=[(0.0, u)] * n, constraints=cons,
                   method=method, options={"ftol": 1e-15, "maxiter": 500})
    x = np.clip(res.x, 0.0, u)
    return x / x.sum(), res


def independent_regret(Chat, Y, S, gamma, u):
    """Regret recomputed with SciPy SLSQP (decision AND hindsight optimum), no shared solver code."""
    out = np.zeros(len(Y)); cs = np.zeros(len(Y)); ch = np.zeros(len(Y))
    for i in range(len(Y)):
        xh, _ = solve_scipy(Chat[i], S, gamma, u)
        xs, _ = solve_scipy(Y[i], S, gamma, u)
        ch[i] = 0.5 * gamma * xh @ S @ xh - Y[i] @ xh
        cs[i] = 0.5 * gamma * xs @ S @ xs - Y[i] @ xs
    return ch - cs
