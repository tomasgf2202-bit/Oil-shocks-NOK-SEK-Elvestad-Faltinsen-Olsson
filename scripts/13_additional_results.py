from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
C = step("04_march_2026_dummy")
R = step("14_figures")
from bvar import BlockBVAR  # noqa: E402
from identify import full_impact  # noqa: E402
from irf import historical_decomposition, impulse_responses, ma_coefficients, max_root  # noqa: E402

TABLES, FIGS = core.TABLES, core.FIGS
SEED, H = core.SEED, core.H
STEPS = ["m0", "hd", "mech", "scales"]
# defining variable of each global shock: its impact response is positive in every accepted draw
NORM = {"geopolitical": "gpr_ai", "global_risk": "lvix", "supply": "rbrent", "aggregate_demand": "rbrent",
        "oil_specific_demand": "rbrent"}


def q(x, axis=0):
    """Median, 68% band and P(> 0) of draws along `axis`."""
    return {"median": np.median(x, axis=axis), "p16": np.percentile(x, 16, axis=axis),
            "p84": np.percentile(x, 84, axis=axis), "P(>0)": np.mean(x > 0, axis=axis)}


def max_gap(new: pd.DataFrame, stored: pd.DataFrame, keys, cols) -> float:
    """Largest absolute gap between a re-run (rounded to 4 decimals, as written) and an earlier step's table."""
    m = stored.merge(new.round(4), on=keys, suffixes=("_stored", ""))
    assert len(m) == len(stored), "rows missing in the re-run"
    return float(max((m[c] - m[f"{c}_stored"]).abs().max() for c in cols))



def m0_run():
    """The oil-only model (Brent alone in the global block, Cholesky) on the baseline prior rule."""
    B, _ = F.baseline_spec()
    spec = replace(B, name="ladder_oil_only", g_vars=("rbrent",), n_chol=1)
    df, exog = core.load(spec)
    g, d = df[["rbrent"]].to_numpy(), df[list(spec.d_vars)].to_numpy()
    lam = core._lambda(spec, g, d, exog)
    dio = core._persistence_grid(spec, g, d, exog, lam)[1] if spec.dio is not None else None
    m = BlockBVAR(g, d, spec.p, *lam, exog=exog, delta=spec.delta, dio=dio)
    rng = np.random.default_rng(SEED)
    res, tries = [], 0
    while len(res) < F.N_ALT:
        tries += 1
        dr = m.draw(rng)
        if max_root(dr.A) > 1:
            continue
        Bf = full_impact(np.linalg.cholesky(dr.Sigma_g), dr.Gamma0, dr.Sigma_e)
        r = impulse_responses(dr.A, Bf[:, :1], H)[:, :, 0]
        res.append(r * 10 / r[0, 0])                            # per +10% real Brent on impact
    res = np.array(res)
    dd = res[:, :, 1] - res[:, :, 2]                            # neer_no - neer_se
    table = pd.DataFrame([{"model": "M0 Brent innovation (per +10% Brent), baseline prior", "h": h,
                           "diff_median": np.median(dd[:, h]), "diff_p05": np.percentile(dd[:, h], 5),
                           "diff_p95": np.percentile(dd[:, h], 95), "P(diff>0)": np.mean(dd[:, h] > 0)}
                          for h in core.HORIZONS])
    info = {"prior": "baseline", "T": len(df), "lambda_g": lam[0], "lambda_d": lam[1],
            "dio_phi": "none" if dio is None else dio,
            "own_lag_prior_mean": "; ".join(f"{v} {x:g}" for v, x in zip(spec.vars, spec.delta)),
            "log_ml": m.log_ml, "draws_tried": tries, "accepted": len(res), "explosive_share": 1 - len(res) / tries}
    return table, info


def step_m0():
    t0 = time.perf_counter()
    table, info = m0_run()
    table.round(4).to_csv(TABLES / "ladder_oil_only.csv", index=False)
    pd.DataFrame([info]).round(4).to_csv(TABLES / "ladder_oil_only_info.csv", index=False)
    r = table.set_index("h")
    print(f"m0: lambda {info['lambda_g']}/{info['lambda_d']}, phi {info['dio_phi']}, log ML {info['log_ml']:.1f}, "
          f"explosive {info['explosive_share']:.3f};  h0 {r.loc[0, 'diff_median']:+.3f}  h12 {r.loc[12, 'diff_median']:+.3f} "
          f"[{r.loc[12, 'diff_p05']:+.3f}, {r.loc[12, 'diff_p95']:+.3f}] P {r.loc[12, 'P(diff>0)']:.3f}", flush=True)
    print(f"m0 done in {time.perf_counter() - t0:.0f} s", flush=True)



def hd_components(spec, df, exog, out):
    """Per-draw contributions to NOK - SEK by component, as in the hd step of 02_baseline_and_robustness.py."""
    Y = df[spec.vars].to_numpy()
    i_no, i_se = spec.vars.index("neer_no"), spec.vars.index("neer_se")
    k = len(spec.shocks)
    contribs, bases = [], []
    for j, (dr, Bf) in enumerate(out["draws"]):
        base, c = historical_decomposition(dr.A, dr.c, dr.E, Bf, Y, exog)
        if j == 0:                                              # identity: base + all contributions = data
            assert np.allclose(base + c.sum(axis=2), Y[spec.p:], atol=1e-6)
        cd = c[:, i_no, :] - c[:, i_se, :]
        contribs.append(np.column_stack([cd[:, :k], cd[:, k:].sum(axis=1)]))
        bases.append(base[:, i_no] - base[:, i_se])
    Cc, Bs = np.array(contribs), np.array(bases)                # (draws, T-p, k+1), (draws, T-p)
    comp = {"deterministic and initial conditions": Bs}
    comp.update({nm: Cc[:, :, j] for j, nm in enumerate(list(spec.shocks) + ["country shocks"])})
    comp["other global shocks"] = sum(comp[s] for s in R.OTHER_GLOBAL)
    return comp


def period_rows(idx, D, comp, periods):
    rows = []
    for pname, (t0, t1) in periods.items():
        a, b = idx.get_loc(pd.Timestamp(t0)), idx.get_loc(pd.Timestamp(t1))
        rows.append({"period": pname, "component": "actual change in NOK - SEK", "median": D[b] - D[a]})
        for nm, x in comp.items():
            rows.append({"period": pname, "component": nm, **q(x[:, b] - x[:, a])})
    return pd.DataFrame(rows)


def step_hd(n_hd=1000):
    B, _ = F.baseline_spec()
    name = "march2026_dummy"
    t0 = time.perf_counter()
    spec = C.check_spec(B, name)
    df, exog, info, out = core.estimate(spec, n_draws=n_hd, keep_draws=True)
    end = df.index[-1].strftime("%Y-%m-%d")
    periods = {"2001-10 to 2013-12": ("2001-10-01", "2013-12-01"), f"2013-12 to {end[:7]}": ("2013-12-01", end),
               "2013-12 to 2016-12": ("2013-12-01", "2016-12-01"), f"2016-12 to {end[:7]}": ("2016-12-01", end)}
    if end >= "2026-06-01":
        periods["2025-12 to 2026-06"] = ("2025-12-01", "2026-06-01")
    idx = df.index[spec.p:]
    D = (df["neer_no"] - df["neer_se"]).loc[idx].to_numpy()
    t = period_rows(idx, D, hd_components(spec, df, exog, out), periods)
    t.insert(0, "version", name)
    t.round(3).to_csv(TABLES / f"decomposition_periods_{name}.csv", index=False)
    main = t[t["period"] == f"2013-12 to {end[:7]}"].set_index("component")["median"]
    print(f"hd {name}: T {len(df)}, {info['accepted']} draws, explosive {info['explosive_share']:.3f}; "
          f"2013-12 to {end[:7]}: actual {main['actual change in NOK - SEK']:+.1f}, supply {main['supply']:+.1f}, "
          f"geopolitical {main['geopolitical']:+.1f}, country {main['country shocks']:+.1f}, "
          f"deterministic {main['deterministic and initial conditions']:+.1f}  "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)



MECH_SHOW = ("rbrent", "lvix", "worldip_level", "swap2y_diff", "cpi_diff", "act_diff_ip")


def largest_shocks(B, df, out) -> pd.DataFrame:
    """For each global shock, the month with the largest absolute posterior-median shock (s.d. units) before 2026
    and in 2026: how exceptional March 2026 is (Section 4.4 of the thesis)."""
    med = pd.DataFrame(np.median(out["shocks"], axis=0), index=df.index[B.p:], columns=B.shocks)
    rows = []
    for s in B.shocks:
        for period, x in (("before 2026", med.loc[:"2025-12-01", s]), ("2026", med.loc["2026-01-01":, s])):
            m = x.abs().idxmax()
            rows.append({"shock": s, "period": period, "month": m.strftime("%Y-%m"), "median_shock_sd": x[m]})
    return pd.DataFrame(rows)


def step_mech():
    t0 = time.perf_counter()
    B, _ = F.baseline_spec()
    df, exog, info, out = core.estimate(B, n_draws=F.N_BASE)
    assert len(df) == 303 and df.index[0] == pd.Timestamp("2001-04-01"), (len(df), df.index[0])
    stored_ml = float(pd.read_csv(TABLES / "baseline_run_info.csv", index_col=0).loc["log_ml", "value"])
    assert abs(info["log_ml"] - stored_ml) < 1e-6, f"log ML {info['log_ml']} vs stored {stored_ml}"
    gap = R.check(R.path_table(B, out))
    print(f"mech check: {info['accepted']} draws, explosive {info['explosive_share']:.4f}; largest gap of the "
          f"NOK - SEK rows to baseline_nok_minus_sek.csv {gap:.5f}", flush=True)
    assert gap <= R.MC_TOL, "re-run differs from the stored base by more than Monte Carlo noise"
    irf = out["irf"].copy()                                     # (draws, H+1, n, k)
    i_wip = B.vars.index("worldip_g")
    irf_level = np.cumsum(irf[:, :, i_wip, :], axis=1)          # world IP level from the growth response
    i_no, i_se = B.vars.index("neer_no"), B.vars.index("neer_se")
    series = {v: irf[:, :, i, :] for i, v in enumerate(B.vars)}
    series["worldip_level"] = irf_level
    series["neer_no_minus_neer_se"] = irf[:, :, i_no, :] - irf[:, :, i_se, :]
    rows = []
    for s, shock in enumerate(B.shocks):
        for v, x in series.items():
            for h in range(irf.shape[1]):
                z = x[:, h, s]
                rows.append({"shock": shock, "variable": v, "h": h, "median": np.median(z),
                             "p16": np.percentile(z, 16), "p84": np.percentile(z, 84), "p05": np.percentile(z, 5),
                             "p95": np.percentile(z, 95), "P(>0)": np.mean(z > 0)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "baseline_irf_all_variables.csv", index=False)
    largest_shocks(B, df, out).round(4).to_csv(TABLES / "largest_shocks.csv", index=False)
    for shock in ("supply", "geopolitical"):
        x = t.query("shock == @shock and h in [0, 12]").set_index(["variable", "h"])
        print(f"  {shock}: " + ", ".join(f"{v} {x.loc[(v, 0), 'median']:+.2f}/{x.loc[(v, 12), 'median']:+.2f} "
                                         f"(P12 {x.loc[(v, 12), 'P(>0)']:.2f})" for v in MECH_SHOW), flush=True)
    print(f"mech done in {time.perf_counter() - t0:.0f} s", flush=True)



def split_run(name):
    """A split-sample specification of step 02, re-estimated with its posterior draws kept, checked against its table."""
    B, _ = F.baseline_spec()
    spec = next(s for s in F.alternative_specs(B, None) if s.name == name)
    df, exog, info, out = core.estimate(spec, n_draws=F.n_for(spec), keep_draws=True)
    table = core.headline(spec, df, info, out)
    cols = ["diff_median", "diff_p16", "diff_p84", "diff_p05", "diff_p95", "P(diff>0)", "NO_median", "SE_median"]
    gap = max_gap(table, pd.read_csv(TABLES / f"{F.tag(name)}_nok_minus_sek.csv"), ["shock", "h"], cols)
    print(f"scales check: {name} re-run ({info['accepted']} draws, explosive {info['explosive_share']:.3f}), largest "
          f"gap to {F.tag(name)}_nok_minus_sek.csv {gap:.5f}", flush=True)
    return spec, out


def step_scales():
    t0 = time.perf_counter()
    spec0, out0 = split_run("pre2015")
    spec, out1 = split_run("post2015")
    assert list(spec0.vars) == list(spec.vars) and list(spec0.shocks) == list(spec.shocks)
    k = len(spec.shocks)
    i_no, i_se = spec.vars.index("neer_no"), spec.vars.index("neer_se")
    norm = [spec.vars.index(NORM[s]) for s in spec.shocks]
    n = min(len(out0["draws"]), len(out1["draws"]))
    b0, b1, r0, r1 = ([] for _ in range(4))
    for i in range(n):
        dr0, B0 = out0["draws"][i]
        dr1, B1 = out1["draws"][i]
        th0 = ma_coefficients(dr0.A, 24) @ B0[:, :k]            # pre-2015 responses, (25, n, k)
        th1 = ma_coefficients(dr1.A, 24) @ B1[:, :k]            # post-2015 responses
        d0 = th0[:, i_no, :] - th0[:, i_se, :]
        d1 = th1[:, i_no, :] - th1[:, i_se, :]
        imp0 = np.array([B0[norm[j], j] for j in range(k)])
        imp1 = np.array([B1[norm[j], j] for j in range(k)])
        assert (imp0 > 0).all() and (imp1 > 0).all(), "defining-variable impact must be positive"
        b0.append(imp0)
        b1.append(imp1)
        r0.append(d0[[0, 12, 24]] / imp0)
        r1.append(d1[[0, 12, 24]] / imp1)
    b0, b1, r0, r1 = map(np.array, (b0, b1, r0, r1))
    scales = []
    for j, s in enumerate(spec.shocks):
        row = {"shock": s, "defining_variable": NORM[s], "impact_pre_median": np.median(b0[:, j]),
               "impact_post_median": np.median(b1[:, j]), "impact_ratio_post_pre_median": np.median(b1[:, j] / b0[:, j])}
        for hh, h in enumerate((0, 12, 24)):
            row[f"per_unit_h{h}_pre_median"] = np.median(r0[:, hh, j])
            row[f"per_unit_h{h}_post_median"] = np.median(r1[:, hh, j])
            row[f"per_unit_h{h}_post_minus_pre_P>0"] = np.mean(r1[:, hh, j] - r0[:, hh, j] > 0)
        scales.append(row)
    t = pd.DataFrame(scales)
    t.round(4).to_csv(TABLES / "mix_vs_response_scales.csv", index=False)
    print(f"scales: {n} pairs; impact pre/post and NOK - SEK per unit at 12 months:", flush=True)
    for r in t.itertuples(index=False):
        print(f"  {r.shock:20s} {r.impact_pre_median:6.3f} / {r.impact_post_median:6.3f};  "
              f"{r.per_unit_h12_pre_median:+.3f} / {r.per_unit_h12_post_median:+.3f}", flush=True)
    print(f"scales done in {time.perf_counter() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    a = ap.parse_args()
    for s in STEPS:
        if s in a.steps:
            {"m0": step_m0, "hd": step_hd, "mech": step_mech, "scales": step_scales}[s]()


if __name__ == "__main__":
    main()
