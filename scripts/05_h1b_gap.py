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

START, END = core.SAMPLE
# name: (description, sample, impulse-dummy months, draws)
VERSIONS = {
    "baseline": ("baseline, 2001-04 to 2026-06", (START, END), (), F.N_BASE),
    "march2026_dummy": ("impulse dummy for 2026-03", (START, END), ("2026-03-01",), F.N_ALT),
}


def summ(x):
    return {"median": np.median(x), "p05": np.percentile(x, 5), "p16": np.percentile(x, 16),
            "p84": np.percentile(x, 84), "p95": np.percentile(x, 95)}


def gaps(spec, out, base=10.0):
    irf = out["irf"]                                   # (draws, H+1, variables, shocks)
    i_no, i_se, i_b = spec.vars.index(spec.no), spec.vars.index(spec.se), spec.vars.index("rbrent")
    s_sup = spec.shocks.index("supply")
    d = irf[:, :, i_no, :] - irf[:, :, i_se, :]        # NOK - SEK, (draws, H+1, shocks)
    b0 = irf[:, 0, i_b, :]                             # impact response of real Brent, (draws, shocks)
    assert (b0[:, s_sup] > 0).all()
    rows = []
    for name in ("aggregate_demand", "oil_specific_demand"):
        s = spec.shocks.index(name)
        assert (b0[:, s] > 0).all()                    # sign restriction: the scaling cannot flip a sign
        for h in core.HORIZONS:
            dem, sup = d[:, h, s], d[:, h, s_sup]
            dem10, sup10 = dem * base / b0[:, s], sup * base / b0[:, s_sup]
            gap = dem10 - sup10
            row = {"demand_shock": name, "h": h,
                   "demand_median": np.median(dem), "supply_median": np.median(sup),
                   "P(demand>0)": np.mean(dem > 0),
                   "demand_per10_median": np.median(dem10), "supply_per10_median": np.median(sup10),
                   "P(gap<0)": np.mean(gap < 0),
                   "P(demand>0 and gap<0)": np.mean((dem > 0) & (gap < 0)),
                   "P(demand<supply), 1 s.d. shocks": np.mean(dem < sup),
                   "brent_impact_demand_median": np.median(b0[:, s]),
                   "brent_impact_demand_p05": np.percentile(b0[:, s], 5),
                   "brent_impact_supply_median": np.median(b0[:, s_sup])}
            row |= {f"gap_{k}": v for k, v in summ(gap).items()}
            row |= {f"diff_1sd_{k}": v for k, v in summ(dem - sup).items()}
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    B, _ = F.baseline_spec()
    tables = []
    for name, (desc, sample, dummies, n) in VERSIONS.items():
        spec = replace(B, name=name, desc=desc, sample=sample, dummies=dummies)
        df, exog, info, out = core.estimate(spec, n_draws=n)
        t = gaps(spec, out)
        t.insert(0, "version", name)
        t.insert(1, "T", info["T"])
        t.insert(2, "draws", info["accepted"])
        tables.append(t)
        r = t.query("demand_shock == 'aggregate_demand' and h == 12").iloc[0]
        print(f"{name:14s} T {info['T']} draws {info['accepted']}  AD12 {r['demand_median']:+.2f} "
              f"(P>0 {r['P(demand>0)']:.3f})  sup12 {r['supply_median']:+.2f}  per +10% Brent: AD "
              f"{r['demand_per10_median']:+.2f}, supply {r['supply_per10_median']:+.2f}, gap "
              f"{r['gap_median']:+.2f} [{r['gap_p05']:+.2f}, {r['gap_p95']:+.2f}], P(gap<0) {r['P(gap<0)']:.3f}, "
              f"P(AD>0 and gap<0) {r['P(demand>0 and gap<0)']:.3f}", flush=True)
    pd.concat(tables).round(4).to_csv(core.TABLES / "h1b_gap.csv", index=False)


if __name__ == "__main__":
    main()
