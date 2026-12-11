from __future__ import annotations

from itertools import permutations

import numpy as np

OIL_SHOCKS = ["geopolitical", "supply", "aggregate_demand", "oil_specific_demand"]

# Rows: the three oil shocks; columns: [GPR measure, oil_prod, world activity, rbrent].
# +1 / -1 = sign on impact, 0 = unrestricted. Signs follow Peersman and Van Robays (2012).
SIGNS = np.array([
    [0, -1, -1, +1],   # supply (adverse)
    [0, +1, +1, +1],   # aggregate demand
    [0, +1, -1, +1],   # oil-specific demand
])


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform (Haar) draw from the orthogonal group."""
    Q, R = np.linalg.qr(rng.standard_normal((k, k)))
    return Q * np.sign(np.diag(R))


def _satisfies(col: np.ndarray, signs: np.ndarray) -> bool:
    mask = signs != 0
    return bool(np.all(np.sign(col[mask]) == signs[mask]))


def _match(cand: np.ndarray, signs: np.ndarray):
    """Assign candidate columns to the signed shocks (any order, either sign); None if impossible.
    With fewer sign rows than candidates (VIX last), the unmatched column(s) follow, unrestricted."""
    k, m = cand.shape[1], signs.shape[0]
    for perm in permutations(range(k), m):
        cols = []
        for shock, j in enumerate(perm):
            c = cand[:, j]
            if _satisfies(c, signs[shock]):
                cols.append(c)
            elif _satisfies(-c, signs[shock]):
                cols.append(-c)
            else:
                break
        else:
            rest = [cand[:, j] for j in range(k) if j not in perm]
            return np.column_stack(cols + rest)
    return None


def identify_oil_block(Sigma_g: np.ndarray, rng: np.random.Generator,
                       signs: np.ndarray = SIGNS, max_tries: int = 5000,
                       cholesky_first: bool = True, n_chol: int = 1) -> np.ndarray | None:
    """Impact matrix B_gg (n_g x n_g). None if no rotation is accepted.

    cholesky_first=True (the model): the first n_chol columns are the Cholesky shocks of the first n_chol
    variables (1 = the GPR measure; 2 = GPR then VIX, as in the baseline), the rest are rotated and
    sign-checked. cholesky_first=False (the Peersman-style benchmark in 17_validation.py): all columns are rotated and `signs`
    has one row per shock.
    """
    P = np.linalg.cholesky(Sigma_g)
    if not cholesky_first:
        for _ in range(max_tries):
            signed = _match(P @ random_orthogonal(P.shape[1], rng), signs)
            if signed is not None:
                return signed
        return None
    k = P.shape[1] - n_chol
    for _ in range(max_tries):
        signed = _match(P[:, n_chol:] @ random_orthogonal(k, rng), signs)
        if signed is not None:
            return np.column_stack([P[:, :n_chol], signed])
    return None


def full_impact(B_gg: np.ndarray, Gamma0: np.ndarray, Sigma_e: np.ndarray) -> np.ndarray:
    """Impact matrix of all n shocks: oil shocks first, then the unidentified country shocks."""
    ng, nd = B_gg.shape[0], Sigma_e.shape[0]
    top = np.hstack([B_gg, np.zeros((ng, nd))])
    bottom = np.hstack([Gamma0 @ B_gg, np.linalg.cholesky(Sigma_e)])
    return np.vstack([top, bottom])


def structural_shocks(B: np.ndarray, U: np.ndarray) -> np.ndarray:
    """epsilon_t = B^{-1} u_t for residuals U (T x n)."""
    return np.linalg.solve(B, U.T).T
