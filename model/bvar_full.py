from __future__ import annotations

import numpy as np

from bvar import Draw, NIWPosterior, Regressor, ar1_scales, lag_matrix, minnesota_dummies


class FullBVAR:
    """Unrestricted Minnesota BVAR on y = [g, d]; same constructor signature as bvar.BlockBVAR."""

    def __init__(self, g: np.ndarray, d: np.ndarray, p: int, lam: float = 0.2,
                 lam_d: float | None = None, exog: np.ndarray | None = None,
                 delta=1.0, eps: float = 1e-4, soc: float | None = None, dio: float | None = None,
                 w_g=None, w_d=None):
        if w_g is not None or w_d is not None:
            raise NotImplementedError("Student-t row weights are not implemented for FullBVAR")
        self.p, self.n_g, self.n_d = p, g.shape[1], d.shape[1]
        self.m = 0 if exog is None else exog.shape[1]
        Y = np.hstack([g, d])
        n, m = Y.shape[1], self.m
        sig = ar1_scales(Y)
        delta = np.broadcast_to(np.asarray(delta, dtype=float), (n,))
        Yl, X = lag_matrix(Y, p, exog)
        regs = ([Regressor(sig[i], l, i) for l in range(1, p + 1) for i in range(n)]
                + [Regressor(None)] * (1 + m))
        Yd, Xd = map(list, minnesota_dummies(regs, sig, delta, lam, eps))
        ybar = Y[:p].mean(axis=0)            # GLP (2015): persistence dummies from the first p observations
        k = X.shape[1]
        if soc is not None:
            for i in range(n):
                if delta[i] != 1.0:
                    continue
                y, x = np.zeros(n), np.zeros(k)
                y[i] = ybar[i] / soc
                x[[l * n + i for l in range(p)]] = ybar[i] / soc
                Yd.append(y)
                Xd.append(x)
        if dio is not None:
            Yd.append(ybar / dio)
            Xd.append(np.concatenate([np.tile(ybar, p), [1.0], np.zeros(m)]) / dio)
        self.Y, self.X, self.exog = Yl, X, exog
        self.post = NIWPosterior(Yl, X, np.array(Yd), np.array(Xd))
        self.log_ml = self.post.log_ml

    def draw(self, rng: np.random.Generator) -> Draw:
        return self._to_draw(*self.post.draw(rng))

    def mean_draw(self) -> Draw:
        S = self.post.S / (self.post.nu - self.post.S.shape[0] - 1)
        return self._to_draw(self.post.B, S)

    def _to_draw(self, B: np.ndarray, Sigma: np.ndarray) -> Draw:
        p, ng, m = self.p, self.n_g, self.m
        n = ng + self.n_d
        A = [B[l * n:(l + 1) * n].T for l in range(p)]
        c = B[p * n]
        E = B[p * n + 1:p * n + 1 + m].T if m else None
        Sgg, Sdg = Sigma[:ng, :ng], Sigma[ng:, :ng]
        G0 = np.linalg.solve(Sgg, Sdg.T).T                  # Sigma_dg Sigma_gg^-1
        Se = Sigma[ng:, ng:] - G0 @ Sdg.T
        return Draw(A, c, E, Sgg, G0, Se)


def select_lambda_full(g, d, p, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0), exog=None, delta=1.0):
    """One tightness for the whole system by marginal likelihood (returned twice, as (lam_g, lam_d))."""
    best = max(grid, key=lambda lam: FullBVAR(g, d, p, lam, exog=exog, delta=delta).log_ml)
    return best, best


def check(seed: int = 1) -> None:
    """Simulated 4-variable VAR(2) with feedback from d to g: under a very loose prior the posterior mean
    equals OLS, and a Draw rebuilt from (B, Sigma) gives back the same Sigma and lag matrices."""
    rng = np.random.default_rng(seed)
    n, p, T = 4, 2, 400
    A1 = np.array([[0.5, 0.0, 0.2, 0.0], [0.1, 0.4, 0.0, 0.1], [0.0, 0.2, 0.5, 0.0], [0.1, 0.0, 0.1, 0.3]])
    A2 = 0.2 * np.eye(n)
    Y = np.zeros((T, n))
    for t in range(2, T):
        Y[t] = A1 @ Y[t - 1] + A2 @ Y[t - 2] + rng.standard_normal(n)
    mdl = FullBVAR(Y[:, :2], Y[:, 2:], p, lam=1e4, delta=0.0)
    Yl, X = lag_matrix(Y, p)
    ols = np.linalg.lstsq(X, Yl, rcond=None)[0]
    assert np.allclose(mdl.post.B, ols, atol=1e-3), "posterior mean differs from OLS under a loose prior"
    B, S = mdl.post.B, np.cov((Yl - X @ ols).T)
    dr = mdl._to_draw(B, S)
    assert np.allclose(dr.Sigma, S), "Sigma round trip failed"
    assert np.allclose(dr.A[0], ols[:n].T) and np.allclose(dr.A[1], ols[n:2 * n].T), "lag matrices misplaced"
    assert np.abs(dr.A[0][:2, 2:]).max() > 0.05, "feedback from d to g missing"
    print("bvar_full.check: OK (posterior mean = OLS, Draw round trip, d -> g feedback present)")


if __name__ == "__main__":
    check()
