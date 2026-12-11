from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from bvar import BlockBVAR, lag_matrix, select_lambda  # noqa: E402
from identify import OIL_SHOCKS, full_impact, identify_oil_block  # noqa: E402
from irf import fevd, historical_decomposition, impulse_responses  # noqa: E402
from config import FIGS, TABLES  # noqa: E402

NG, ND, P, H = 4, 2, 2, 24
VARS = ["gpr_oil", "oil_prod", "igrea", "rbrent", "fx_no", "fx_se"]


def true_model():
    """A stable block-exogenous SVAR(2) whose oil block satisfies the model's identification."""
    A1 = np.array([
        [0.60, 0.00, 0.00, 0.00, 0, 0],
        [0.05, 0.70, 0.05, 0.10, 0, 0],
        [-0.05, 0.10, 0.75, 0.05, 0, 0],
        [0.10, -0.15, 0.20, 0.80, 0, 0],
        [0.00, 0.05, 0.05, 0.10, 0.70, 0.05],
        [0.02, 0.02, 0.05, -0.05, 0.10, 0.65],
    ])
    A2 = 0.1 * np.diag([1, 1, 1, 1, 1, 1]) - 0.05 * (np.ones((6, 6)) - np.eye(6))
    A2[:NG, NG:] = 0.0  # block exogeneity
    B_gg = np.array([   # columns: geopolitical, supply, aggregate demand, oil-specific demand
        [1.00, 0.00, 0.00, 0.00],
        [-0.30, -0.80, 0.40, 0.30],
        [-0.20, -0.30, 0.90, -0.40],
        [0.60, 0.90, 0.70, 1.10],
    ])
    B_dg = np.array([[0.30, 0.50, 0.20, -0.10],
                     [-0.20, 0.10, 0.30, 0.10]])
    B_dd = np.array([[0.70, 0.00], [0.20, 0.50]])
    B = np.block([[B_gg, np.zeros((NG, ND))], [B_dg, B_dd]])
    c = np.array([0.5, 0.2, 0.0, 0.3, 0.1, -0.1])
    return [A1, A2], c, B


def simulate(A, c, B, T, rng, burn=200):
    n = B.shape[0]
    Y = np.zeros((T + burn, n))
    for t in range(P, T + burn):
        Y[t] = c + A[0] @ Y[t - 1] + A[1] @ Y[t - 2] + B @ rng.standard_normal(n)
    return Y[burn:]


def posterior_irfs(model, rng, n_draws):
    """Accepted draws of the identified impact matrix and IRFs to the four shocks of the simulated oil block."""
    impacts, irfs, n_try = [], [], 0
    while len(irfs) < n_draws and n_try < 5 * n_draws:
        n_try += 1
        d = model.draw(rng)
        B_gg = identify_oil_block(d.Sigma_g, rng)
        if B_gg is None:
            continue
        B = full_impact(B_gg, d.Gamma0, d.Sigma_e)
        impacts.append(B[:, :NG])
        irfs.append(impulse_responses(d.A, B[:, :NG], H))
    return np.array(impacts), np.array(irfs), n_try


def v1(seed: int = 1, T: int = 300, n_draws: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    A, c, B_true = true_model()
    irf_true = impulse_responses(A, B_true[:, :NG], H)
    Y = simulate(A, c, B_true, T, rng)
    g, d = Y[:, :NG], Y[:, NG:]
    checks = []

    def record(name, value, passed, note=""):
        checks.append({"check": name, "value": value, "pass": bool(passed), "note": note})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {value}  {note}")

    # 1. Loose prior -> posterior mean = OLS (block by block)
    loose = BlockBVAR(g, d, P, lam=1e4)
    Yg, Xg = lag_matrix(g, P)
    ols_g = np.linalg.lstsq(Xg, Yg, rcond=None)[0]
    Yall, Xall = lag_matrix(Y, P)
    ols_d = np.linalg.lstsq(np.hstack([Xall, g[P:]]), Yall[:, NG:], rcond=None)[0]
    gap = max(np.abs(loose.post_g.B - ols_g).max(), np.abs(loose.post_d.B - ols_d).max())
    record("1 loose prior: max |posterior mean - OLS|", f"{gap:.2e}", gap < 1e-3)

    # 2. Baseline prior chosen by marginal likelihood; posterior covers the true A
    lam_g, lam_d = select_lambda(g, d, P)
    model = BlockBVAR(g, d, P, lam=lam_g, lam_d=lam_d)
    A_draws = np.array([np.concatenate(model.draw(rng).A, axis=1) for _ in range(n_draws)])
    lo, hi = np.percentile(A_draws, [5, 95], axis=0)
    A_true = np.concatenate(A, axis=1)
    cover = np.mean((A_true >= lo) & (A_true <= hi))
    record("2 true A inside 90% band (share of coefficients)", f"{cover:.2f}", cover >= 0.80,
           f"lambda g={lam_g}, d={lam_d}")

    # 3-4. Identified impact responses
    impacts, irfs, n_try = posterior_irfs(model, rng, n_draws)
    acc = len(irfs) / n_try
    record("3a share of reduced-form draws with an accepted rotation", f"{acc:.2f}", acc > 0.5)
    lo, hi = np.percentile(impacts, [5, 95], axis=0)
    inside = (B_true[:, :NG] >= lo) & (B_true[:, :NG] <= hi)
    record("3b geopolitical (Cholesky) impact: truth inside 90% band, all 6 variables",
           f"{inside[:, 0].mean():.2f}", inside[:, 0].mean() >= 5 / 6)
    set_lo, set_hi = impacts.min(axis=0), impacts.max(axis=0)
    in_set = (B_true[:, 1:NG] >= set_lo[:, 1:]) & (B_true[:, 1:NG] <= set_hi[:, 1:])
    record("4 sign-identified impacts: truth inside the identified set (share)",
           f"{in_set.mean():.2f}", in_set.mean() >= 0.80)
    lo_h, hi_h = np.percentile(irfs, [5, 95], axis=0)
    cov_h = np.mean((irf_true >= lo_h) & (irf_true <= hi_h), axis=(0, 1))
    record("4b IRF coverage h=0..24, by shock (90% band)",
           ", ".join(f"{s}={v:.2f}" for s, v in zip(OIL_SHOCKS, cov_h)), cov_h.min() >= 0.7)

    # 3c. Long sample: the Cholesky-first shock is recovered almost exactly
    Y_long = simulate(A, c, B_true, 20000, np.random.default_rng(seed + 1))
    big = BlockBVAR(Y_long[:, :NG], Y_long[:, NG:], P, lam=0.2)
    mean = big.mean_draw()
    B_hat = identify_oil_block(mean.Sigma_g, rng)
    err = np.abs(full_impact(B_hat, mean.Gamma0, mean.Sigma_e)[:, 0] - B_true[:, 0]).max()
    record("3c T=20000: |estimated - true| geopolitical impact, max", f"{err:.3f}", err < 0.05)

    # 5. FEVD sums to one; 6. historical decomposition adds back to the data
    dm = model.mean_draw()
    B_hat = identify_oil_block(dm.Sigma_g, rng)
    B_full = full_impact(B_hat, dm.Gamma0, dm.Sigma_e)
    shares = fevd(dm.A, B_full, H)
    record("5 FEVD shares sum to 1, max error", f"{np.abs(shares.sum(axis=2) - 1).max():.1e}",
           np.abs(shares.sum(axis=2) - 1).max() < 1e-10)
    base, contrib = historical_decomposition(dm.A, dm.c, dm.E, B_full, Y)
    hd_err = np.abs(base + contrib.sum(axis=2) - Y[P:]).max()
    record("6 historical decomposition adds back to data, max error", f"{hd_err:.1e}", hd_err < 1e-8)

    plot(irf_true, irfs)
    return pd.DataFrame(checks)


def v1_monte_carlo(n_rep: int = 30, T: int = 300, n_draws: int = 400) -> pd.DataFrame:
    """Average 90%-band coverage over many simulated samples. One sample can miss a threshold by
    chance; the average should be near 0.90 (somewhat lower for A, which the Minnesota prior shrinks
    towards a random walk)."""
    A, c, B_true = true_model()
    irf_true = impulse_responses(A, B_true[:, :NG], H)
    A_true = np.concatenate(A, axis=1)
    rows = []
    for rep in range(n_rep):
        rng = np.random.default_rng(1000 + rep)
        Y = simulate(A, c, B_true, T, rng)
        g, d = Y[:, :NG], Y[:, NG:]
        model = BlockBVAR(g, d, P, *select_lambda(g, d, P))
        A_draws = np.array([np.concatenate(model.draw(rng).A, axis=1) for _ in range(n_draws)])
        lo, hi = np.percentile(A_draws, [5, 95], axis=0)
        impacts, irfs, _ = posterior_irfs(model, rng, n_draws)
        ilo, ihi = np.percentile(impacts, [5, 95], axis=0)
        hlo, hhi = np.percentile(irfs, [5, 95], axis=0)
        rows.append({
            "A": np.mean((A_true >= lo) & (A_true <= hi)),
            "geo_impact": np.mean((B_true[:, 0] >= ilo[:, 0]) & (B_true[:, 0] <= ihi[:, 0])),
            **{f"irf_{s}": np.mean((irf_true[..., k] >= hlo[..., k]) & (irf_true[..., k] <= hhi[..., k]))
               for k, s in enumerate(OIL_SHOCKS)},
        })
    return pd.DataFrame(rows)


def load_panel() -> pd.DataFrame:
    from config import PROCESSED
    return pd.read_parquet(PROCESSED / "monthly_panel.parquet")


def v2(H2: int = 18) -> pd.DataFrame:
    """Kilian (2009) recursive VAR on real data, OLS, 24 lags, 1974-2007.

    Variables: [100 x d log world oil production, Kilian activity index, 100 x log real oil price]
    (real price = Känzig POIL / US CPI, a stand-in for Kilian's refiner acquisition cost).
    Also checks that irf.impulse_responses equals statsmodels' orthogonalised IRFs.
    """
    from statsmodels.tsa.api import VAR

    from irf import impulse_responses as our_irf

    p = load_panel()
    df = pd.DataFrame({
        "dprod": p["oil_prod"].diff(),
        "rea": p["igrea"],
        "rpo": 100 * np.log(p["kanzig_poil"] / p["us_cpi"]),
    }).loc["1974-02-01":"2007-12-01"].dropna()
    res = VAR(df).fit(24)
    irf = res.irf(H2)
    ours = our_irf(res.coefs, np.linalg.cholesky(res.sigma_u), H2)
    lo, hi = irf.errband_mc(orth=True, repl=500, signif=0.32, seed=1)   # 68% bands
    resp = irf.orth_irfs.copy()            # (H+1, var, shock); shocks: supply, AD, oil-specific
    resp[:, :, 0] *= -1                    # Kilian plots a supply *disruption*: production falls
    lo[:, :, 0], hi[:, :, 0] = -hi[:, :, 0], -lo[:, :, 0]
    cum = resp.copy()
    cum[:, 0, :] = np.cumsum(resp[:, 0, :], axis=0)  # production in levels (cumulated growth)

    price = resp[:, 2, :]
    checks = []

    def record(name, value, passed):
        checks.append({"check": name, "value": value, "pass": bool(passed)})
        print(f"[{'PASS' if passed else 'FAIL'}] Kilian (2009) {name}: {value}")

    gap = np.abs(ours - irf.orth_irfs).max()
    record("our IRF code = statsmodels orthogonalised IRFs (max gap)", f"{gap:.1e}", gap < 1e-8)
    record("supply disruption: production falls on impact", f"{cum[0, 0, 0]:.2f}", cum[0, 0, 0] < 0)
    record("supply disruption: small price rise (peak, vs other shocks' peaks)",
           f"{price[:, 0].max():.2f} vs {price[:, 1].max():.2f}, {price[:, 2].max():.2f}",
           price[:, 0].max() < 0.5 * min(price[:, 1].max(), price[:, 2].max()))
    peak_ad = int(price[:, 1].argmax())
    record("aggregate demand: price rise delayed (peak month) and persistent (h=12 > 0)",
           f"peak h={peak_ad}, h12={price[12, 1]:.2f}", peak_ad >= 3 and price[12, 1] > 0)
    record("oil-specific demand: largest impact and persistent (h=12 > 0)",
           f"impact {price[0, 2]:.2f}, h12={price[12, 2]:.2f}",
           price[0, 2] > max(price[0, 0], price[0, 1]) and price[12, 2] > 0)
    record("aggregate demand raises real activity (h=0..6 mean)", f"{resp[:7, 1, 1].mean():.2f}",
           resp[:7, 1, 1].mean() > 0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["oil production (cum.)", "real activity", "real oil price"]
    shocks = ["supply disruption", "aggregate demand", "oil-specific demand"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    for s in range(3):
        for v in range(3):
            ax = axes[s, v]
            y = cum[:, v, s]
            if v == 0:
                ax.plot(y)
            else:
                ax.fill_between(range(H2 + 1), lo[:, v, s], hi[:, v, s], alpha=0.3)
                ax.plot(y)
            ax.axhline(0, color="0.5", lw=0.5)
            if s == 0:
                ax.set_title(names[v], fontsize=10)
            if v == 0:
                ax.set_ylabel(shocks[s])
    fig.suptitle("Validation: Kilian (2009) recursive VAR re-estimated, 1974-2007, 24 lags "
                 "(one-s.d. shocks, 68% MC bands)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_validation_kilian2009.png", dpi=120)
    return pd.DataFrame(checks)


SIGNS_PEERSMAN = np.array([   # oil block [oil_prod, world_ip, oil_price]
    [-1, -1, +1],   # supply (adverse)
    [+1, +1, +1],   # activity-driven demand
    [+1, -1, +1],   # oil-specific demand
])


def v3(n_draws: int = 1000, H3: int = 24) -> pd.DataFrame:
    """Peersman and Van Robays (2012)-style BSVAR for Norway, monthly 1995-2008.

    Oil block: log world oil production, log world IP (Känzig WORLDIP), log real Brent; signs on
    impact only (Peersman: four quarters). Norway block: log manufacturing IP, log CPI, 3M rate,
    log NEER. 6 lags, seasonal dummies (CPI is not seasonally adjusted). Shocks scaled to +10% real
    oil price on impact (Peersman: +10% in the long run). Pass if Norway's NEER rises after a supply
    shock and does not rise significantly after the two demand shocks (68% bands, as in the paper).
    """
    from irf import normalise

    p = load_panel().loc["1995-01-01":"2008-03-01"]   # Eurostat Norwegian IP starts 1995-01
    g = pd.DataFrame({"prod": p["oil_prod"], "wip": 100 * np.log(p["kanzig_worldip"]),
                      "rbrent": p["rbrent"]})
    d = pd.DataFrame({"ip": 100 * np.log(p["ip_no_manuf"]), "cpi": 100 * np.log(p["cpi_no"]),
                      "r3m": p["ir3m_no"], "neer": p["neer_no"]})
    months = pd.get_dummies(p.index.month, drop_first=True).to_numpy(float)
    rng = np.random.default_rng(7)
    lam_g, lam_d = select_lambda(g.to_numpy(), d.to_numpy(), 6, exog=months)
    model = BlockBVAR(g.to_numpy(), d.to_numpy(), 6, lam_g, lam_d, exog=months)
    irfs = []
    tries = 0
    while len(irfs) < n_draws and tries < 5 * n_draws:
        tries += 1
        dr = model.draw(rng)
        B_gg = identify_oil_block(dr.Sigma_g, rng, SIGNS_PEERSMAN, cholesky_first=False)
        if B_gg is None:
            continue
        B = full_impact(B_gg, dr.Gamma0, dr.Sigma_e)[:, :3]
        irfs.append(normalise(impulse_responses(dr.A, B, H3), var=2, target=10.0))
    irfs = np.array(irfs)
    neer = irfs[:, :, 6, :]                                   # (draws, H+1, shock)
    med = np.median(neer, axis=0)
    lo, hi = np.percentile(neer, [16, 84], axis=0)
    checks = []

    def record(name, value, passed):
        checks.append({"check": name, "value": value, "pass": bool(passed)})
        print(f"[{'PASS' if passed else 'FAIL'}] Peersman-Van Robays (2012) {name}: {value}")

    record("accepted draws", f"{len(irfs)} of {tries}, lambda g={lam_g}, d={lam_d}", len(irfs) >= 0.5 * n_draws)
    record("supply: NEER rises (median, mean of h=3..24)", f"{med[3:, 0].mean():.2f}%", med[3:, 0].mean() > 0)
    record("supply: 68% band excludes zero at h=12", f"[{lo[12, 0]:.2f}, {hi[12, 0]:.2f}]", lo[12, 0] > 0)
    record("activity demand: no significant rise (68% band at h=12 includes 0 or negative)",
           f"median {med[12, 1]:.2f}, [{lo[12, 1]:.2f}, {hi[12, 1]:.2f}]", lo[12, 1] <= 0)
    record("oil-specific demand: no significant rise (68% band at h=12 includes 0 or negative)",
           f"median {med[12, 2]:.2f}, [{lo[12, 2]:.2f}, {hi[12, 2]:.2f}]", lo[12, 2] <= 0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shocks = ["oil supply", "activity-driven demand", "oil-specific demand"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for s in range(3):
        ax = axes[s]
        ax.fill_between(range(H3 + 1), lo[:, s], hi[:, s], alpha=0.3, label="68% band")
        ax.plot(med[:, s], label="median")
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_title(shocks[s], fontsize=10)
        ax.set_xlabel("months")
    axes[0].set_ylabel("Norway NEER, % (+ = stronger)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation: Peersman-Van Robays (2012)-style BSVAR, Norway 1995-2008, shocks scaled to +10% real oil price")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_validation_peersman_van_robays2012.png", dpi=120)
    return pd.DataFrame(checks)


def plot(irf_true, irfs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [3, 4, 5]  # rbrent, fx_no, fx_se
    fig, axes = plt.subplots(len(show), NG, figsize=(14, 8), sharex=True)
    med = np.median(irfs, axis=0)
    lo, hi = np.percentile(irfs, [5, 95], axis=0)
    for r, v in enumerate(show):
        for s in range(NG):
            ax = axes[r, s]
            ax.fill_between(range(H + 1), lo[:, v, s], hi[:, v, s], alpha=0.3, label="90% band")
            ax.plot(med[:, v, s], label="posterior median")
            ax.plot(irf_true[:, v, s], "k--", label="truth")
            ax.axhline(0, color="0.5", lw=0.5)
            if r == 0:
                ax.set_title(OIL_SHOCKS[s], fontsize=10)
            if s == 0:
                ax.set_ylabel(VARS[v])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Validation: simulated data, T = 300 - identified responses vs truth")
    fig.tight_layout()
    out = FIGS / "fig_validation_simulated.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)


def run_real_data() -> None:
    for name, fn in [("kilian2009", v2), ("peersman_van_robays2012", v3)]:
        t = fn()
        t.to_csv(TABLES / f"validation_{name}.csv", index=False)
        print(f"{name}: {t['pass'].sum()} of {len(t)} checks passed\n")


if __name__ == "__main__":
    if "--real" in sys.argv:
        run_real_data()
        sys.exit()
    table = v1()
    out = TABLES / "validation_simulated.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{table['pass'].sum()} of {len(table)} checks passed -> {out}")
    print("\nMonte Carlo: average 90%-band coverage over 30 simulated samples (T = 300)")
    mc = v1_monte_carlo()
    summary = mc.agg(["mean", "min"]).T.round(2)
    print(summary.to_string())
    summary.to_csv(TABLES / "validation_simulated_monte_carlo.csv")
