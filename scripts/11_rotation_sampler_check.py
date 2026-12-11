from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
C = step("04_march_2026_dummy")
from identify import _match, random_orthogonal  # noqa: E402

core, F = C.core, C.F
N, M = 5000, 1000                       # accepted draws per version; rotations per draw for p(phi)
VERSIONS = {"baseline": "baseline, no March 2026 dummy", "march2026_dummy": "baseline, impulse dummy for 2026-03"}


def accept_prob(P, signs, n_chol, rng, m=M):
    """Share of m Haar rotations of the non-Cholesky columns that pass the signs, with the same rule as
    identify._match (any assignment of columns to shocks, either sign)."""
    k, nsh = P.shape[1] - n_chol, signs.shape[0]
    Q, R = np.linalg.qr(rng.standard_normal((m, k, k)))
    Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    sg = np.sign(np.einsum("ij,mjk->mik", P[:, n_chol:], Q))[:, :, :, None]        # (m, ng, k, 1)
    S, free = signs.T[None, :, None, :], (signs.T == 0)[None, :, None, :]         # (1, ng, 1, nsh)
    ok = np.all((sg == S) | free, axis=1) | np.all((-sg == S) | free, axis=1)     # (m, k, nsh)
    adm = np.zeros(m, bool)
    for perm in permutations(range(k), nsh):
        adm |= np.all(ok[:, list(perm), np.arange(nsh)], axis=1)
    return adm.mean()


def self_test(spec, rng, n=300):
    """accept_prob agrees with identify._match draw by draw on a random covariance."""
    ng = len(spec.g_vars)
    A_ = rng.standard_normal((ng, ng))
    P = np.linalg.cholesky(A_ @ A_.T + ng * np.eye(ng))
    hits = 0
    for _ in range(n):
        Q = random_orthogonal(ng - spec.n_chol, rng)
        hits += _match(P[:, spec.n_chol:] @ Q, spec.signs) is not None
    p_vec = accept_prob(P, spec.signs, spec.n_chol, np.random.default_rng(1), m=20000)
    assert abs(hits / n - p_vec) < 4 * np.sqrt(p_vec * (1 - p_vec) / n) + 0.01, (hits / n, p_vec)


def wquant(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return np.interp(q, cw, x[o])


def summarise(spec, irf, w, label):
    i_no, i_se = spec.vars.index(spec.no), spec.vars.index(spec.se)
    diff = irf[:, :, i_no, :] - irf[:, :, i_se, :]
    rows = []
    for s, name in enumerate(spec.shocks):
        for h in core.HORIZONS:
            x = diff[:, h, s]
            rows.append({"version": label, "shock": name, "h": h,
                         "median": wquant(x, w, 0.5), "p05": wquant(x, w, 0.05), "p16": wquant(x, w, 0.16),
                         "p84": wquant(x, w, 0.84), "p95": wquant(x, w, 0.95), "P(>0)": np.sum(w * (x > 0)) / w.sum()})
    return rows


def reweight(B, name, desc, rng_p):
    spec = replace(B, name=name, desc=desc, sample=(C.START, C.END), dummies=C.CHECKS[name][2])
    df, exog, info, out = core.estimate(spec, n_draws=N, keep_draws=True)
    p = np.array([accept_prob(np.linalg.cholesky(dr.Sigma_g), spec.signs, spec.n_chol, rng_p)
                  for dr, _ in out["draws"]])
    w_arw = np.maximum(p, 0.5 / M)       # a draw the loop accepted has p > 0; floor where M rotations found none
    rows = summarise(spec, out["irf"], np.ones(len(p)), f"{name}: current loop") + \
        summarise(spec, out["irf"], w_arw, f"{name}: ARW-reweighted")
    tried, expl = info["draws_tried"], info["explosive_share"] * info["draws_tried"]
    stats = {"version": name, "desc": desc, "accepted": len(p), "M_rotations": M,
             "p_mean": p.mean(), "p_median": np.median(p), "p_p05": np.percentile(p, 5), "p_p95": np.percentile(p, 95),
             "p_zero_share": np.mean(p == 0), "cv_p": p.std() / p.mean(),
             "ESS": w_arw.sum() ** 2 / (w_arw ** 2).sum(),
             "nonexplosive_draws": tried - expl,
             "plausibility_GK": len(p) / max(tried - expl, 1)}   # share of non-explosive draws with an admissible Q
    return rows, stats


def direct(B, n=N):
    """ARW sampler: one Q per non-explosive reduced-form draw; reject the whole draw if it fails."""
    spec = replace(B, name="baseline", desc=VERSIONS["baseline"], sample=(C.START, C.END), one_q=True)
    df, exog, info, out = core.estimate(spec, n_draws=n)
    # estimate() stops at 10 * n tries; report how far it got
    return summarise(spec, out["irf"], np.ones(len(out["irf"])), "baseline: ARW direct (one Q per draw)"), \
        {"version": "baseline: direct", "accepted": len(out["irf"]), "draws_tried": info["draws_tried"]}


def main(do_direct=False):
    B, _ = F.baseline_spec()
    self_test(replace(B, sample=(C.START, C.END)), np.random.default_rng(0))
    rng_p = np.random.default_rng(2026)
    rows, stats = [], []
    for name, desc in VERSIONS.items():
        r, s = reweight(B, name, desc, rng_p)
        rows += r
        stats.append(s)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    if do_direct:
        r, s = direct(B)
        rows += r
        stats.append(s)
        print(s, flush=True)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(core.TABLES / "rotation_sampler_nok_minus_sek.csv", index=False)
    pd.DataFrame(stats).round(4).to_csv(core.TABLES / "rotation_sampler_info.csv", index=False)
    show = t[t["shock"].isin(["supply", "aggregate_demand", "oil_specific_demand", "geopolitical"]) & t["h"].isin([0, 12, 24])]
    print(show.pivot_table(index=["shock", "h"], columns="version", values="median").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true", help="also run the ARW sampler directly for the baseline")
    main(ap.parse_args().direct)
