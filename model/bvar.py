from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import multigammaln
from scipy.stats import invwishart


def lag_matrix(Y: np.ndarray, p: int, exog: np.ndarray | None = None):
    """Return (Y[p:], X) with X = [Y_{t-1}, ..., Y_{t-p}, 1, exog_t]."""
    T = Y.shape[0]
    blocks = [Y[p - j:T - j] for j in range(1, p + 1)] + [np.ones((T - p, 1))]
    if exog is not None:
        blocks.append(exog[p:])
    return Y[p:], np.hstack(blocks)


def ar1_scales(Y: np.ndarray) -> np.ndarray:
    """Residual s.d. of a univariate AR(1) with constant, per column (Minnesota scaling)."""
    out = []
    for y in Y.T:
        X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
        b, *_ = np.linalg.lstsq(X, y[1:], rcond=None)
        out.append(np.std(y[1:] - X @ b, ddof=2))
    return np.array(out)


@dataclass
class Regressor:
    """Prior meta-data for one column of X."""
    scale: float | None   # s.d. of the regressor's variable; None = deterministic term
    lag: int = 1
    own: int = -1         # equation index for which this is the own first lag (prior mean delta)


def minnesota_dummies(regs: list[Regressor], sigma_eq: np.ndarray, delta,
                      lam: float, eps: float = 1e-4):
    """Dummy observations (Yd, Xd) implementing the Minnesota prior for one block."""
    n, k = len(sigma_eq), len(regs)
    delta = np.broadcast_to(np.asarray(delta, dtype=float), (n,))
    Yd, Xd = [], []
    for c, r in enumerate(regs):
        y, x = np.zeros(n), np.zeros(k)
        if r.scale is None:              # constant / exogenous dummies: almost flat
            x[c] = eps
        else:
            x[c] = r.scale * r.lag / lam
            if r.lag == 1 and r.own >= 0:
                y[r.own] = delta[r.own] * sigma_eq[r.own] / lam
        Yd.append(y)
        Xd.append(x)
    Yd.extend(np.diag(sigma_eq))         # prior on the residual covariance
    Xd.extend(np.zeros((n, k)))
    return np.array(Yd), np.array(Xd)


def _log_density(Y: np.ndarray, X: np.ndarray) -> float:
    """log p(Y | X) under the flat NIW prior, up to constants that cancel in the ratio."""
    T, n = Y.shape
    k = X.shape[1]
    XtX = X.T @ X
    B = np.linalg.solve(XtX, X.T @ Y)
    S = (Y - X @ B).T @ (Y - X @ B)
    nu = T - k
    return (-0.5 * n * np.linalg.slogdet(XtX)[1] - 0.5 * nu * np.linalg.slogdet(S)[1]
            + multigammaln(0.5 * nu, n) - 0.5 * n * T * np.log(np.pi))


class NIWPosterior:
    """Conjugate posterior of B (k x n) and Sigma (n x n) for Y = X B + U."""

    def __init__(self, Y: np.ndarray, X: np.ndarray, Yd: np.ndarray, Xd: np.ndarray):
        Ys, Xs = np.vstack([Yd, Y]), np.vstack([Xd, X])
        XtX = Xs.T @ Xs
        self.XtX_inv = np.linalg.inv(XtX)
        self.B = self.XtX_inv @ Xs.T @ Ys
        R = Ys - Xs @ self.B
        self.S = R.T @ R
        self.nu = Ys.shape[0] - Xs.shape[1]
        self.log_ml = _log_density(Ys, Xs) - _log_density(Yd, Xd)
        self._L_xx = np.linalg.cholesky(self.XtX_inv)

    def draw(self, rng: np.random.Generator):
        Sigma = np.atleast_2d(invwishart.rvs(df=self.nu, scale=self.S, random_state=rng))
        Z = rng.standard_normal(self.B.shape)
        B = self.B + self._L_xx @ Z @ np.linalg.cholesky(Sigma).T
        return B, Sigma


@dataclass
class Draw:
    """One posterior draw of the full reduced form, in the variable order [g, d]."""
    A: list[np.ndarray]       # p matrices, each n x n
    c: np.ndarray             # n
    E: np.ndarray | None      # n x m exogenous coefficients
    Sigma_g: np.ndarray       # n_g x n_g
    Gamma0: np.ndarray        # n_d x n_g
    Sigma_e: np.ndarray       # n_d x n_d

    @property
    def Sigma(self) -> np.ndarray:
        G, Sg = self.Gamma0, self.Sigma_g
        top = np.hstack([Sg, Sg @ G.T])
        bottom = np.hstack([G @ Sg, G @ Sg @ G.T + self.Sigma_e])
        return np.vstack([top, bottom])


class BlockBVAR:
    """Global block g (n_g columns) and country block d (n_d columns), p lags."""

    def __init__(self, g: np.ndarray, d: np.ndarray, p: int, lam: float = 0.2,
                 lam_d: float | None = None, exog: np.ndarray | None = None,
                 delta=1.0, eps: float = 1e-4, soc: float | None = None, dio: float | None = None,
                 w_g: np.ndarray | None = None, w_d: np.ndarray | None = None):
        self.p, self.n_g, self.n_d = p, g.shape[1], d.shape[1]
        self.m = 0 if exog is None else exog.shape[1]
        lam_d = lam if lam_d is None else lam_d
        Y = np.hstack([g, d])
        sig = ar1_scales(Y)
        n, ng, m = self.n_g + self.n_d, self.n_g, self.m
        delta = np.broadcast_to(np.asarray(delta, dtype=float), (n,))     # one value per variable
        det = [Regressor(None)] * (1 + self.m)
        ybar = Y[:p].mean(axis=0)            # GLP (2015): persistence dummies from the first p observations

        # Global block: own lags only
        Yg, Xg = lag_matrix(g, p, exog)
        regs_g = [Regressor(sig[i], l, i) for l in range(1, p + 1) for i in range(self.n_g)] + det
        dum_g = minnesota_dummies(regs_g, sig[:self.n_g], delta[:self.n_g], lam, eps)
        dum_g = self._persistence(dum_g, ybar[:ng], ybar[:ng], range(ng), ng, delta[:ng], soc, dio,
                                  lambda yb: np.concatenate([np.tile(yb, p), [1.0], np.zeros(m)]))
        self.Yg, self.Xg = Yg, Xg
        self.post_g = NIWPosterior(*self._weigh(Yg, Xg, w_g), *dum_g)

        # Country block: lags of all variables, deterministic terms, current g_t
        Yall, Xall = lag_matrix(Y, p, exog)
        Yd, Xd = Yall[:, self.n_g:], np.hstack([Xall, g[p:]])
        regs_d = ([Regressor(sig[i], l, i - self.n_g if i >= self.n_g else -1)
                   for l in range(1, p + 1) for i in range(n)]
                  + det + [Regressor(sig[i], 1, -1) for i in range(self.n_g)])
        dum_d = minnesota_dummies(regs_d, sig[self.n_g:], delta[self.n_g:], lam_d, eps)
        dum_d = self._persistence(dum_d, ybar[ng:], ybar, range(ng, n), n, delta[ng:], soc, dio,
                                  lambda yb: np.concatenate([np.tile(yb, p), [1.0], np.zeros(m), yb[:ng]]))
        self.Yd, self.Xd = Yd, Xd
        self.post_d = NIWPosterior(*self._weigh(Yd, Xd, w_d), *dum_d)

        self.Y, self.exog = Y, exog
        self.log_ml = self.post_g.log_ml + self.post_d.log_ml

    @staticmethod
    def _weigh(Y, X, w):
        return (Y, X) if w is None else (Y * w[:, None], X * w[:, None])

    def _persistence(self, dummies, ybar_dep, ybar_x, cols, n_lagged, delta_dep, soc, dio, dio_row):
        """Append sum-of-coefficients rows (one per level variable of the block) and one
        dummy-initial-observation row to the Minnesota dummies (Yd, Xd) of a block."""
        if soc is None and dio is None:
            return dummies
        Yd, Xd = map(list, dummies)
        k = Xd[0].shape[0]
        if soc is not None:
            for i, col in enumerate(cols):
                if delta_dep[i] != 1.0:
                    continue
                y, x = np.zeros(len(ybar_dep)), np.zeros(k)
                y[i] = ybar_dep[i] / soc
                x[[l * n_lagged + col for l in range(self.p)]] = ybar_dep[i] / soc
                Yd.append(y)
                Xd.append(x)
        if dio is not None:
            Yd.append(ybar_dep / dio)
            Xd.append(dio_row(ybar_x) / dio)
        return np.array(Yd), np.array(Xd)

    def draw(self, rng: np.random.Generator) -> Draw:
        return self._assemble(*self.post_g.draw(rng), *self.post_d.draw(rng))

    def mean_draw(self) -> Draw:
        """The reduced form at the posterior means (for checks and plots)."""
        def mean(post):
            return post.B, post.S / (post.nu - post.S.shape[0] - 1)
        return self._assemble(*mean(self.post_g), *mean(self.post_d))

    def _assemble(self, Bg, Sg, Bd, Se) -> Draw:
        p, ng, nd, m = self.p, self.n_g, self.n_d, self.m
        n = ng + nd
        # Global block: rows = lags (ng each), const, exog
        Ag = [Bg[l * ng:(l + 1) * ng].T for l in range(p)]
        cg = Bg[p * ng]
        Eg = Bg[p * ng + 1:p * ng + 1 + m].T
        # Country block: rows = lags (n each), const, exog, current g
        C = [Bd[l * n:(l + 1) * n].T for l in range(p)]
        cd = Bd[p * n]
        Ed = Bd[p * n + 1:p * n + 1 + m].T
        G0 = Bd[p * n + 1 + m:].T
        A = []
        for l in range(p):
            top = np.hstack([Ag[l], np.zeros((ng, nd))])
            bottom = C[l] + G0 @ top
            A.append(np.vstack([top, bottom]))
        c = np.concatenate([cg, cd + G0 @ cg])
        E = np.vstack([Eg, Ed + G0 @ Eg]) if m else None
        return Draw(A, c, E, Sg, G0, Se)


def select_lambda(g: np.ndarray, d: np.ndarray, p: int, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0),
                  exog: np.ndarray | None = None, delta=1.0):
    """Choose the tightness of each block separately by maximising its marginal likelihood."""
    best_g = max(grid, key=lambda lam: BlockBVAR(g, d, p, lam, lam, exog, delta).post_g.log_ml)
    best_d = max(grid, key=lambda lam: BlockBVAR(g, d, p, lam, lam, exog, delta).post_d.log_ml)
    return best_g, best_d
