from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from bvar import BlockBVAR  # noqa: E402

DUMMY = "2026-03-01"


def comp_root(A_blocks):
    """Largest companion root modulus and the modulus of its eigenvector's first-lag entries."""
    n, p = A_blocks[0].shape[0], len(A_blocks)
    C = np.zeros((n * p, n * p))
    C[:n] = np.hstack(A_blocks)
    C[n:, :-n] = np.eye(n * (p - 1))
    w, v = np.linalg.eig(C)
    i = np.argmax(np.abs(w))
    return np.abs(w[i]), np.abs(v[:n, i])


def specs():
    B, _ = F.baseline_spec()
    return [B, replace(B, name="baseline_march2026_dummy", dummies=(DUMMY,)),
            replace(B, name="sample_to_2026m02", sample=(B.sample[0], "2026-02-01"))]


def roots_part(n_draws=3000):
    rows = []
    for spec in specs():
        df, exog = core.load(spec)
        g, d = df[list(spec.g_vars)].to_numpy(), df[list(spec.d_vars)].to_numpy()
        lam = core._lambda(spec, g, d, exog)
        soc, dio = core._persistence_grid(spec, g, d, exog, lam)
        m = BlockBVAR(g, d, spec.p, *lam, exog=exog, delta=spec.delta, soc=soc, dio=dio)
        rng = np.random.default_rng(core.SEED)
        ng = len(spec.g_vars)
        rg, rd, lead = [], [], []
        for _ in range(n_draws):
            dr = m.draw(rng)
            r_g, v_g = comp_root([a[:ng, :ng] for a in dr.A])
            r_d, _ = comp_root([a[ng:, ng:] for a in dr.A])
            rg.append(r_g)
            rd.append(r_d)
            lead.append(spec.g_vars[int(np.argmax(v_g))] if r_g > 1 else None)
        rg, rd = np.array(rg), np.array(rd)
        expl = np.maximum(rg, rd) > 1
        lead_s = pd.Series([x for x in lead if x]).value_counts(normalize=True).round(2).to_dict()
        rows.append(dict(spec=spec.name, T=len(df), lam=lam, phi=dio, expl=expl.mean().round(3),
                         from_global=(rg > 1).mean().round(3), from_country=(rd > 1).mean().round(3),
                         global_root_med=np.median(rg).round(4), global_root_p95=np.percentile(rg, 95).round(4),
                         global_root_max=rg.max().round(4), country_root_med=np.median(rd).round(4),
                         lead_var=lead_s))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def keep_part(n_draws=5000):
    """Re-estimate with explosive draws kept (no rejection) vs rejected."""
    rows = []
    p2 = lambda P: 2 * min(P, 1 - P)  # noqa: E731
    for spec in [s for s in specs() if s.name in ("baseline", "baseline_march2026_dummy")]:
        for keep in (False, True):
            df, exog, info, out = core.estimate(replace(spec, keep_explosive=keep), n_draws=n_draws)
            t = core.headline(spec, df, info, out)
            r = core.summary_row(spec, info, t)
            rows.append(dict(spec=spec.name, explosive_kept=keep, accepted=info["accepted"],
                             **{f"{s}_h{h}": f"{r[f'{s}_h{h}']:+.2f} ({p2(r[f'{s}_h{h}_P>0']):.3f})"
                                for s in ("geopolitical", "supply") for h in (12, 24)}))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    a = roots_part()
    print(a.to_string(index=False))
    a.to_csv(core.TABLES / "explosive_roots.csv", index=False)
    b = keep_part()
    print(b.to_string(index=False))
    b.to_csv(core.TABLES / "explosive_keep.csv", index=False)
