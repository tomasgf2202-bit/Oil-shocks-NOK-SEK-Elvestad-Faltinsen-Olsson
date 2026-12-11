from __future__ import annotations

import numpy as np


def ma_coefficients(A: list[np.ndarray], H: int) -> np.ndarray:
    """Psi_0..Psi_H of the reduced-form MA representation, shape (H+1, n, n)."""
    n, p = A[0].shape[0], len(A)
    Psi = np.zeros((H + 1, n, n))
    Psi[0] = np.eye(n)
    for h in range(1, H + 1):
        for j in range(1, min(h, p) + 1):
            Psi[h] += A[j - 1] @ Psi[h - j]
    return Psi


def impulse_responses(A: list[np.ndarray], B: np.ndarray, H: int) -> np.ndarray:
    """Responses (H+1, n, k) of all variables to the k shocks in the columns of B."""
    return ma_coefficients(A, H) @ B


def normalise(irf: np.ndarray, var: int, target: float = 10.0) -> np.ndarray:
    """Scale each shock so that variable `var` moves by `target` on impact (e.g. +10 for +10%
    in 100 x log units). Shocks with a near-zero impact on `var` become NaN rather than explode."""
    impact = irf[0, var, :]
    scale = np.where(np.abs(impact) > 1e-8, target / np.where(impact == 0, 1, impact), np.nan)
    return irf * scale


def fevd(A: list[np.ndarray], B_full: np.ndarray, H: int) -> np.ndarray:
    """Variance shares (H+1, n, n): share of variable i's h-step forecast error due to shock j.
    B_full must contain all n shocks (identified + unidentified), so shares sum to 1."""
    theta = ma_coefficients(A, H) @ B_full
    cum = np.cumsum(theta ** 2, axis=0)
    return cum / cum.sum(axis=2, keepdims=True)


def max_root(A: list[np.ndarray]) -> float:
    """Largest eigenvalue modulus of the companion matrix (> 1 = explosive)."""
    n, p = A[0].shape[0], len(A)
    C = np.zeros((n * p, n * p))
    C[:n] = np.hstack(A)
    C[n:, :-n] = np.eye(n * (p - 1))
    return float(np.abs(np.linalg.eigvals(C)).max())


def residuals(A: list[np.ndarray], c: np.ndarray, E: np.ndarray | None, Y: np.ndarray,
              exog: np.ndarray | None = None) -> np.ndarray:
    """Reduced-form residuals u_t for t = p..T-1."""
    p, T = len(A), Y.shape[0]
    U = Y[p:] - c
    for j in range(1, p + 1):
        U = U - Y[p - j:T - j] @ A[j - 1].T
    if E is not None:
        U = U - exog[p:] @ E.T
    return U


def historical_decomposition(A, c, E, B_full, Y, exog=None):
    """Split Y[p:] into a deterministic/initial-condition path and shock contributions.

    Returns (base (T-p, n), contrib (T-p, n, n_shocks)) with Y[p:] = base + contrib.sum(-1).
    """
    p, T, n = len(A), Y.shape[0], Y.shape[1]
    eps = np.linalg.solve(B_full, residuals(A, c, E, Y, exog).T).T      # (T-p, n)
    theta = ma_coefficients(A, T - p - 1) @ B_full                      # (T-p, n, n)
    Tp = T - p
    contrib = np.zeros((Tp, n, B_full.shape[1]))
    for t in range(Tp):
        # sum_{s=0}^{t} theta_s * eps_{t-s}, per shock
        contrib[t] = np.einsum("sij,sj->ij", theta[:t + 1], eps[t::-1])
    base = np.zeros((T, n))
    base[:p] = Y[:p]
    for t in range(p, T):
        base[t] = c + sum(A[j - 1] @ base[t - j] for j in range(1, p + 1))
        if E is not None:
            base[t] += E @ exog[t]
    return base[p:], contrib
