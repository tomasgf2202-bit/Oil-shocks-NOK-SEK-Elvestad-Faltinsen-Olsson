from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
import core  # noqa: E402
from bvar import BlockBVAR  # noqa: E402
from irf import historical_decomposition  # noqa: E402

TABLES, FIGS = core.TABLES, core.FIGS
HORIZONS, SEED = core.HORIZONS, core.SEED
N_BASE, N_ALT, N_SMALL = 10_000, 5000, 2000
BASELINE_G = ("gpr_ai", "lvix", "oil_prod", "worldip_g", "rbrent")
OTHER_G = ("lvix", "oil_prod", "worldip_g", "rbrent")
# I(0) by ADF and KPSS tests; broad AI-GPR is borderline, so the hyper step also tries it as I(1)
STAT = ("gpr_ai", "gpr_oil", "gpr_kw", "gpr_kw_threats", "gpr_nonoil", "gpr_oil_threats", "gpr_oil_acts",
        "lvix", "lra", "swap2y_diff", "ir3m_diff")
STAT_NO_GPR = tuple(s for s in STAT if not s.startswith("gpr"))
I1_VARS = ("oil_prod", "rbrent", "neer_no", "neer_se", "cpi_diff", "act_diff_ip")
tag = lambda name: name.replace("-", "_")  # noqa: E731



def hyper():
    """Log marginal likelihood over (stationary set, own-lag prior mean, phi), lambda by ML at each."""
    rows = []
    for label, stat in (("GPR, VIX, swap as I(0)", STAT), ("VIX, swap as I(0); GPR as I(1)", STAT_NO_GPR)):
        for ds in (1.0, 0.9, 0.8, 0.5, 0.0):
            if ds == 1.0 and stat is STAT_NO_GPR:
                continue                                       # identical to ds = 1 with the full set
            spec = replace(core.BASE, name="tmp", g_vars=BASELINE_G, stationary=stat, delta_stat=ds)
            df, exog = core.load(spec)
            g, d = df[list(spec.g_vars)].to_numpy(), df[list(spec.d_vars)].to_numpy()
            lam = core._lambda(spec, g, d, exog)
            for phi in (None, 0.5, 1, 2, 5, 10, 50):
                m = BlockBVAR(g, d, spec.p, *lam, exog=exog, delta=spec.delta, dio=phi)
                rows.append({"stationary_set": label, "delta_stat": ds, "dio_phi": "none" if phi is None else phi,
                             "lambda_g": lam[0], "lambda_d": lam[1], "log_ml": m.log_ml,
                             "log_ml_global": m.post_g.log_ml, "log_ml_country": m.post_d.log_ml})
    t = pd.DataFrame(rows)
    ref = t.query("delta_stat == 1.0 and dio_phi == 'none'")["log_ml"].iloc[0]
    t["vs_random_walk_prior_no_dio"] = t["log_ml"] - ref
    t["chosen"] = t["log_ml"] == t["log_ml"].max()
    t.round(3).to_csv(TABLES / "prior_search.csv", index=False)
    best = t.loc[t["log_ml"].idxmax()]
    print("hyper: best", dict(best[["stationary_set", "delta_stat", "dio_phi", "vs_random_walk_prior_no_dio"]]))
    return t


def baseline_spec():
    f = TABLES / "prior_search.csv"
    t = pd.read_csv(f) if f.exists() else hyper()
    best = t.loc[t["log_ml"].idxmax()]
    stat = STAT if best["stationary_set"].startswith("GPR") else STAT_NO_GPR
    dio = None if str(best["dio_phi"]) == "none" else -1.0             # -1: phi re-chosen by ML in each spec
    return replace(core.BASE, name="baseline", group="0 base", g_vars=BASELINE_G, stationary=stat,
                   delta_stat=float(best["delta_stat"]), dio=dio,
                   desc=f"baseline: broad AI-GPR first, VIX second; delta_stat {best['delta_stat']}, DIO by ML"), best


def alternative_specs(B, phi_base):
    R = lambda **kw: replace(B, **kw)  # noqa: E731
    gv = lambda first: (first,) + OTHER_G  # noqa: E731
    out = [B] + [
        # model ladder: M0 is estimated in the h2 step; M3 = base
        R(name="ladder_kilian", group="1 ladder", desc="M1: Kilian three shocks only (no GPR, no VIX)",
          g_vars=("oil_prod", "worldip_g", "rbrent"), n_chol=0, chol_names=()),
        R(name="ladder_gpr", group="1 ladder", desc="M2: + broad AI-GPR first (no VIX)",
          g_vars=("gpr_ai", "oil_prod", "worldip_g", "rbrent"), n_chol=1),
        # GPR measure
        R(name="gpr_oil", group="2 GPR measure", desc="Oil-GPR with the baseline priors", g_vars=gv("gpr_oil")),
        R(name="gpr_keyword", group="2 GPR measure", desc="keyword GPR (Caldara-Iacoviello 2022, official monthly)",
          g_vars=gv("gpr_kw")),
        R(name="gpr_keyword_threats", group="2 GPR measure", desc="keyword GPR threats (GPRT)", g_vars=gv("gpr_kw_threats")),
        R(name="gpr_nonoil", group="2 GPR measure", desc="non-oil AI-GPR", g_vars=gv("gpr_nonoil")),
        R(name="gpr_oil_threats", group="2 GPR measure", desc="Oil-GPR threats", g_vars=gv("gpr_oil_threats")),
        R(name="gpr_oil_acts", group="2 GPR measure", desc="Oil-GPR acts", g_vars=gv("gpr_oil_acts")),
        R(name="gpr_both", group="2 GPR measure", desc="broad AI-GPR first, then Oil-GPR (oil news beyond general GPR)",
          g_vars=("gpr_ai", "gpr_oil") + OTHER_G, n_chol=3, chol_names=("geopolitical", "geo_oil", "global_risk")),
        R(name="gpr_both_reversed", group="2 GPR measure", desc="Oil-GPR first, then broad AI-GPR (general GPR beyond oil)",
          g_vars=("gpr_oil", "gpr_ai") + OTHER_G, n_chol=3, chol_names=("geo_oil", "geopolitical", "global_risk")),
        # risk variable
        R(name="vix_last", group="3 risk", desc="VIX last in the global block (fourth shock unrestricted)",
          g_vars=("gpr_ai", "oil_prod", "worldip_g", "rbrent", "lvix"), n_chol=1, vix_last=True),
        R(name="risk_aversion", group="3 risk", desc="Bekaert-Engstrom-Xu risk aversion instead of VIX",
          g_vars=("gpr_ai", "lra", "oil_prod", "worldip_g", "rbrent")),
        # prior and errors
        R(name="no_dio_prior", group="4 prior and errors", desc="no DIO prior", dio=None),
        R(name="random_walk_prior", group="4 prior and errors", desc="random-walk prior mean for every level variable",
          delta_stat=1.0),
        R(name="hierarchical_lambda", group="4 prior and errors", desc="lambda integrated over its posterior (GLP 2015 Gamma prior)",
          hier=True, dio=phi_base),
        R(name="student_t", group="4 prior and errors", desc="Student-t errors (Gibbs), COVID dummies kept", errors="t"),
        R(name="student_t_no_covid", group="4 prior and errors", desc="Student-t errors, no COVID dummies", errors="t", covid=False),
        R(name="no_covid_dummies", group="4 prior and errors", desc="Gaussian, no COVID dummies", covid=False),
        # lag length and form
        R(name="lags3", group="5 form", desc="3 lags", p=3),
        R(name="lags12", group="5 form", desc="12 lags", p=12),
        R(name="first_differences", group="5 form", desc="VAR in first differences of the I(1) variables", diffs=I1_VARS),
        R(name="global_growth_rates", group="5 form", desc="global block in growth rates (oil production, real Brent)",
          diffs=("oil_prod", "rbrent")),
        # variables
        R(name="eur_crosses", group="6 variables", desc="EURNOK/EURSEK instead of NEERs", no="eur_no", se="eur_se",
          d_vars=("eur_no", "eur_se", "swap2y_diff", "cpi_diff", "act_diff_ip")),
        R(name="real_rates", group="6 variables", desc="real effective rates", no="reer_no", se="reer_se",
          d_vars=("reer_no", "reer_se", "swap2y_diff", "cpi_diff", "act_diff_ip")),
        R(name="interbank_3m", group="6 variables", desc="3M interbank differential instead of 2Y swap",
          d_vars=("neer_no", "neer_se", "ir3m_diff", "cpi_diff", "act_diff_ip")),
        R(name="gdp_activity", group="6 variables", desc="GDP (Chow-Lin) activity differential instead of IP",
          d_vars=("neer_no", "neer_se", "swap2y_diff", "cpi_diff", "act_diff_gdp")),
        R(name="fx_only", group="6 variables", desc="country block = NEER NO and NEER SE only", d_vars=("neer_no", "neer_se")),
        R(name="canada", group="6 variables", desc="NEER CA in place of NEER NO (FX-only block)", d_vars=("neer_ca", "neer_se"),
          no="neer_ca"),
        R(name="australia", group="6 variables", desc="NEER AU in place of NEER NO (FX-only block)", d_vars=("neer_au", "neer_se"),
          no="neer_au"),
        # identification
        R(name="kilian_murphy_bound", group="7 identification", desc="Kilian-Murphy elasticity bound on both demand shocks", km=True),
        # split sample
        R(name="pre2015", group="8 split", desc="2001-04 to 2014-12", sample=("2001-04-01", "2014-12-01")),
        R(name="post2015", group="8 split", desc="2015-01 to sample end", sample=("2015-01-01", core.SAMPLE[1])),
    ]
    out += [R(name=f"lambda_{str(x).replace('.', '')}", group="9 lambda", desc=f"lambda fixed at {x} in both blocks",
              lam=(x, x)) for x in (0.05, 0.2, 0.5, 1.0)]       # 0.1 is the baseline itself
    return out


def n_for(spec):
    if spec.name == "baseline":
        return N_BASE
    return N_SMALL if (spec.km or spec.group == "9 lambda") else N_ALT



def run_specs(specs, only=None):
    keep = {}
    for spec in specs:
        if only and spec.name not in only:
            continue
        df, exog, info, out = core.estimate(spec, n_draws=n_for(spec))
        table = core.headline(spec, df, info, out)
        table.round(4).to_csv(TABLES / f"{tag(spec.name)}_nok_minus_sek.csv", index=False)
        info.update(desc=spec.desc, group=spec.group)
        row = core.summary_row(spec, info, table)
        pd.Series(row, name="value").to_csv(TABLES / f"{tag(spec.name)}_run_info.csv")
        if spec.name in ("pre2015", "post2015"):
            i_no, i_se = spec.vars.index(spec.no), spec.vars.index(spec.se)
            keep[spec.name] = out["irf"][:, :, i_no, :] - out["irf"][:, :, i_se, :]
        g12 = row.get("geopolitical_h12", np.nan)
        gp = row.get("geopolitical_h12_P>0", np.nan)
        print(f"{spec.name:15s} geo12 {g12:+.2f} (p {MC_p2(gp):.3f})  sup12 {row['supply_h12']:+.2f} "
              f"(p {MC_p2(row['supply_h12_P>0']):.3f})  expl {info['explosive_share']:.2f}  acc {info['accepted']}",
              flush=True)
    return keep


def MC_p2(P):
    return np.nan if pd.isna(P) else 2 * min(P, 1 - P)


def collect_summary(specs):
    rows = [pd.read_csv(TABLES / f"{tag(s.name)}_run_info.csv", index_col=0)["value"]
            for s in specs if (TABLES / f"{tag(s.name)}_run_info.csv").exists()]
    s = pd.DataFrame(rows).reset_index(drop=True)
    for c in s:
        num = pd.to_numeric(s[c], errors="coerce")
        if num.notna().sum() == s[c].notna().sum():
            s[c] = num
    s.round(4).to_csv(TABLES / "model_summary.csv", index=False)
    return s



def counterfactual_multi(theta, s, targets, offsets):
    """Response to shock s when the `offsets` shocks keep all `targets` at zero at every horizon."""
    r = theta[:, :, s].copy()
    M = theta[0][np.ix_(targets, offsets)]
    for h in range(theta.shape[0]):
        e = np.linalg.solve(M, -r[h, targets])
        r[h:] += np.einsum("hij,j->hi", theta[:theta.shape[0] - h][:, :, offsets], e)
    return r


def h2(B):
    df, exog, info, out = core.estimate(B, n_draws=N_BASE)
    sh = B.shocks
    gi, si, ad, osd, risk = (sh.index(x) for x in ("geopolitical", "supply", "aggregate_demand", "oil_specific_demand",
                                                   "global_risk"))
    i_no, i_se, i_b, i_v, i_sw = (B.vars.index(x) for x in ("neer_no", "neer_se", "rbrent", "lvix", "swap2y_diff"))
    i_p, i_ip = B.vars.index("oil_prod"), B.vars.index("worldip_g")
    rows = []
    # Which oil shock holds Brent at 0 is an assumption (Kilian-Lewis 2011): all three are reported
    cfs = (("baseline", [], []), ("Brent held at 0 (oil-specific-demand offset)", [i_b], [osd]),
           ("Brent held at 0 (supply offset)", [i_b], [si]), ("Brent held at 0 (aggregate-demand offset)", [i_b], [ad]),
           ("VIX held at 0", [i_v], [risk]), ("Brent and VIX held at 0 (aggregate-demand offset)", [i_b, i_v], [ad, risk]))
    for name, tg, off in cfs:
        resp = np.array([th[:, :, gi] if not tg else counterfactual_multi(th, gi, tg, off) for th in out["irf"]])
        dd = resp[:, :, i_no] - resp[:, :, i_se]
        ip_level = np.cumsum(resp[:, :, i_ip], axis=1)                 # world IP growth -> log level
        for h in HORIZONS:
            rows.append({"counterfactual": name, "h": h, "diff_median": np.median(dd[:, h]),
                         "diff_p05": np.percentile(dd[:, h], 5), "diff_p95": np.percentile(dd[:, h], 95),
                         "P(diff>0)": np.mean(dd[:, h] > 0), "NO_median": np.median(resp[:, h, i_no]),
                         "SE_median": np.median(resp[:, h, i_se]), "brent_median": np.median(resp[:, h, i_b]),
                         "oil_prod_median": np.median(resp[:, h, i_p]), "world_ip_level_median": np.median(ip_level[:, h]),
                         "P(world_ip_level<0)": np.mean(ip_level[:, h] < 0),
                         "vix_median": np.median(resp[:, h, i_v]), "swap_diff_median": np.median(resp[:, h, i_sw])})
    pd.DataFrame(rows).round(4).to_csv(TABLES / "geopolitical_channels.csv", index=False)
    # proxy SVARs on the baseline reduced form (the news-screened instruments are in 06 and 07)
    idx = df.index[B.p:]
    variants = {"geo_threats_sd2": ("GPR_OIL_THREATS", "sd2", False), "geo_threats_sd2_onset": ("GPR_OIL_THREATS", "sd2", True),
                "geo_all_sd2": ("GPR_OIL", "sd2", False), "geo_broad_sd2": ("GPR_AI", "sd2", False)}
    inst, evs = {}, []
    for name, (col, rule, onset) in variants.items():
        z, ev = core.geo_instrument(df.index, col=col, rule=rule, onset=onset)
        inst[name] = z.loc[idx].to_numpy()
        evs.append(ev.assign(instrument=name))
    inst["kanzig"] = df["kanzig_surprise"].loc[idx].to_numpy()
    pd.concat(evs).round(3).to_csv(TABLES / "h2b_instrument_episodes.csv", index=False)
    _, _, _, pout = core.estimate(B, n_draws=N_ALT, instruments=inst)
    import statsmodels.api as sm
    Um = np.mean(pout["U"], axis=0)
    fs = []
    for name, z in inst.items():
        ok = ~np.isnan(z)
        res = sm.OLS(Um[ok, i_b], sm.add_constant(z[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        fs.append({"instrument": name, "months_nonzero": int((z[ok] != 0).sum()), "F_HAC": float(res.tvalues[1] ** 2),
                   "p_first_stage": float(stats.chi2.sf(res.tvalues[1] ** 2, 1))})
    pd.DataFrame(fs).round(4).to_csv(TABLES / "h2b_first_stage.csv", index=False)
    prow, gaps = [], []
    for name, irf in pout["proxy"].items():
        dd = irf[:, :, i_no] - irf[:, :, i_se]
        for h in HORIZONS:
            prow.append({"instrument": name, "h": h, "diff_median": np.median(dd[:, h]),
                         "diff_p05": np.percentile(dd[:, h], 5), "diff_p95": np.percentile(dd[:, h], 95),
                         "P(diff>0)": np.mean(dd[:, h] > 0), "brent_median": np.median(irf[:, h, i_b]),
                         "vix_median": np.median(irf[:, h, i_v]), "NO_median": np.median(irf[:, h, i_no]),
                         "SE_median": np.median(irf[:, h, i_se])})
        if name != "kanzig":
            for ref, ref_irf in (("sign-identified supply", pout["irf"][:, :, :, si]), ("Kanzig proxy", pout["proxy"]["kanzig"])):
                t = core.h2_gap(B, pout, irf, ref_irf)
                t.insert(0, "geo_identification", f"proxy {name} vs {ref}")
                gaps.append(t)
    pd.DataFrame(prow).round(4).to_csv(TABLES / "h2b_proxy_irfs.csv", index=False)
    pd.concat(gaps).round(4).to_csv(TABLES / "h2b_gap.csv", index=False)
    print("h2 done", flush=True)
    return df, out



def split_test(specs, keep=None):
    """`keep` = the pre2015/post2015 draws from run_specs in the same run; without them both are re-estimated."""
    if keep is None or not {"pre2015", "post2015"} <= set(keep):
        keep = run_specs(specs, only={"pre2015", "post2015"})
    pre, post = keep["pre2015"], keep["post2015"]
    B = specs[0]
    rng = np.random.default_rng(SEED)
    n = min(len(pre), len(post))
    a, b = pre[rng.permutation(len(pre))[:n]], post[rng.permutation(len(post))[:n]]
    rows = []
    for s, name in enumerate(B.shocks):
        for h in HORIZONS:
            x = a[:, h, s] - b[:, h, s]
            rows.append({"shock": name, "h": h, "pre_median": np.median(a[:, h, s]), "post_median": np.median(b[:, h, s]),
                         "diff_median": np.median(x), "diff_p05": np.percentile(x, 5), "diff_p95": np.percentile(x, 95),
                         "P(pre-post>0)": np.mean(x > 0)})
    pd.DataFrame(rows).round(4).to_csv(TABLES / "split_2015_test.csv", index=False)
    print("split done", flush=True)



def hd(B, n_hd=1000):
    df, exog, info, out = core.estimate(B, n_draws=n_hd, keep_draws=True)
    Y = df[B.vars].to_numpy()
    i_no, i_se = B.vars.index("neer_no"), B.vars.index("neer_se")
    k = len(B.shocks)
    idx = df.index[B.p:]
    D = (df["neer_no"] - df["neer_se"]).loc[idx].to_numpy()
    contribs, bases = [], []
    for dr, Bf in out["draws"]:
        base, c = historical_decomposition(dr.A, dr.c, dr.E, Bf, Y, exog)
        cd = c[:, i_no, :] - c[:, i_se, :]
        contribs.append(np.column_stack([cd[:, :k], cd[:, k:].sum(axis=1)]))
        bases.append(base[:, i_no] - base[:, i_se])
    C, Bs = np.array(contribs), np.array(bases)                   # (draws, T-p, k+1), (draws, T-p)
    names = list(B.shocks) + ["country shocks"]
    end = core.SAMPLE[1]
    periods = {"2001-10 to 2013-12": ("2001-10-01", "2013-12-01"), f"2013-12 to {end[:7]}": ("2013-12-01", end),
               "2013-12 to 2016-12": ("2013-12-01", "2016-12-01"), f"2016-12 to {end[:7]}": ("2016-12-01", end)}
    rows = []
    for pname, (t0, t1) in periods.items():
        a, b = idx.get_loc(pd.Timestamp(t0)), idx.get_loc(pd.Timestamp(t1))
        rows.append({"period": pname, "component": "actual change in NOK - SEK", "median": D[b] - D[a], "p16": np.nan,
                     "p84": np.nan})
        x = Bs[:, b] - Bs[:, a]
        rows.append({"period": pname, "component": "deterministic and initial conditions", "median": np.median(x),
                     "p16": np.percentile(x, 16), "p84": np.percentile(x, 84)})
        for j, nm in enumerate(names):
            x = C[:, b, j] - C[:, a, j]
            rows.append({"period": pname, "component": nm, "median": np.median(x), "p16": np.percentile(x, 16),
                         "p84": np.percentile(x, 84)})
    pd.DataFrame(rows).round(3).to_csv(TABLES / "decomposition_periods.csv", index=False)
    print("hd done", flush=True)



def _nw(g, L):
    """Newey-West long-run covariance of the columns of g (T x m), Bartlett weights, L lags."""
    S = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return S


def lp_la(y, shock, ctrl, h_max=24, extra=None):
    """Lag-augmented LP (Montiel Olea-Plagborg-Moller 2021): y_{t+h} on shock_t, extra, and lagged levels
    `ctrl`; Eicker-Huber-White (HC1) s.e."""
    import statsmodels.api as sm
    X0 = pd.concat([shock.rename("shock")] + ([extra] if extra is not None else []) + [ctrl], axis=1)
    rows = []
    for h in range(h_max + 1):
        data = pd.concat([y.shift(-h).rename("dep"), X0], axis=1).dropna()
        res = sm.OLS(data["dep"], sm.add_constant(data.drop(columns="dep"))).fit(cov_type="HC1")
        row = {"h": h, "T": len(data), "shock": res.params["shock"], "shock_se": res.bse["shock"]}
        for c in (extra.columns if extra is not None else []):
            row[c], row[c + "_se"] = res.params[c], res.bse[c]
        rows.append(row)
    return pd.DataFrame(rows)


def lp_iv(y, x, z, ctrl, h_max=24, crit=stats.chi2.ppf(0.95, 1)):
    """LP-IV: y_{t+h} - y_{t-1} on x_t instrumented by z_t, controls `ctrl` (+ constant), Newey-West h+1.
    Returns 2SLS, Wald 95% interval, HAC first-stage F and the Anderson-Rubin 95% set (closed form)."""
    rows = []
    for h in range(h_max + 1):
        data = pd.concat([(y.shift(-h) - y.shift(1)).rename("y"), x.rename("x"), z.rename("z"), ctrl], axis=1).dropna()
        C = np.column_stack([np.ones(len(data)), data[ctrl.columns].to_numpy()])
        P = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]  # noqa: E731
        yt, xt, zt = P(data["y"].to_numpy()), P(data["x"].to_numpy()), P(data["z"].to_numpy())
        q = zt @ zt
        py, px = zt @ yt / q, zt @ xt / q
        ey, ex = yt - py * zt, xt - px * zt
        S = _nw(np.column_stack([zt * ey, zt * ex]), h + 1) / q ** 2       # cov of (py, px)
        F = px ** 2 / S[1, 1]
        beta = py / px
        u = yt - beta * xt
        se = np.sqrt(_nw((zt * u)[:, None], h + 1)[0, 0]) / abs(zt @ xt)
        # AR set: (py - b px)^2 <= crit (S_yy - 2 b S_yx + b^2 S_xx)  ->  a b^2 + bb b + c <= 0
        a = px ** 2 - crit * S[1, 1]
        bb = -2 * py * px + 2 * crit * S[0, 1]
        c = py ** 2 - crit * S[0, 0]
        disc = bb ** 2 - 4 * a * c
        if a > 0 and disc >= 0:
            lo, hi, kind = (-bb - np.sqrt(disc)) / (2 * a), (-bb + np.sqrt(disc)) / (2 * a), "interval"
        elif a > 0:
            lo = hi = np.nan
            kind = "empty"
        elif disc >= 0:
            r = sorted([(-bb - np.sqrt(disc)) / (2 * a), (-bb + np.sqrt(disc)) / (2 * a)])
            lo, hi, kind = r[0], r[1], "unbounded: outside (lo, hi)"
        else:
            lo = hi = np.nan
            kind = "whole line"
        rows.append({"h": h, "T": len(data), "F_HAC": F, "beta_per10": 10 * beta, "wald_lo_per10": 10 * (beta - 1.96 * se),
                     "wald_hi_per10": 10 * (beta + 1.96 * se), "p_wald": 2 * stats.norm.sf(abs(beta / se)),
                     "ar_kind": kind, "ar_lo_per10": 10 * lo, "ar_hi_per10": 10 * hi,
                     "p_ar_zero": float(stats.chi2.sf(py ** 2 / S[0, 0], 1))})
    return pd.DataFrame(rows)


def lps(B, df=None, out=None, la_lags=7):
    if out is None:
        df, exog, info, out = core.estimate(B, n_draws=N_BASE)
    # (a) Newey-West LPs, linear and with the 2015 interaction (core.lp_suite)
    core.lp_suite(df, out, B).round(4).to_csv(TABLES / "local_projections.csv", index=False)
    # (b) lag-augmented LPs on the posterior-median shocks
    idx = df.index[B.p:]
    y = (df[B.no] - df[B.se]).loc[idx]
    gname = B.g_vars[0]
    med = np.median(out["shocks"], axis=0)
    rows = []
    for sname in ("geopolitical", "supply"):
        e = pd.Series(med[:, B.shocks.index(sname)], index=idx)
        cols = {}
        for l in range(1, la_lags + 1):
            cols[f"y_l{l}"] = y.shift(l)
            for v in ("rbrent", "lvix", gname):
                cols[f"{v}_l{l}"] = df[v].loc[idx].shift(l)
            cols[f"e_l{l}"] = e.shift(l)
        rows.append(lp_la(y, e, pd.DataFrame(cols)).assign(shock_type=sname, variant="la_linear"))
    pd.concat(rows, ignore_index=True).round(4).to_csv(TABLES / "lp_lag_augmented.csv", index=False)
    # (c) LP-IV with Anderson-Rubin sets: frequentist second identification, data only
    dfa, _ = core.load(B)
    db = dfa["rbrent"].diff()
    series = {"NOK - SEK": dfa["neer_no"] - dfa["neer_se"], "NOK": dfa["neer_no"], "SEK": dfa["neer_se"]}
    iv_rows = []
    for name, (col, rule, onset) in {"geo_threats_sd2": ("GPR_OIL_THREATS", "sd2", False),
                                     "geo_threats_sd2_onset": ("GPR_OIL_THREATS", "sd2", True),
                                     "geo_broad_sd2": ("GPR_AI", "sd2", False)}.items():
        z, _ = core.geo_instrument(dfa.index, col=col, rule=rule, onset=onset)
        for yname, yy in series.items():
            ctrl = pd.DataFrame({**{f"dy_l{l}": yy.diff().shift(l) for l in range(1, 5)},
                                 **{f"db_l{l}": db.shift(l) for l in range(1, 5)}, "lvix_l1": dfa["lvix"].shift(1)})
            iv_rows.append(lp_iv(yy, db, z, ctrl).assign(instrument=name, outcome=yname))
    zk = dfa["kanzig_surprise"]
    for yname, yy in series.items():
        ctrl = pd.DataFrame({**{f"dy_l{l}": yy.diff().shift(l) for l in range(1, 5)},
                             **{f"db_l{l}": db.shift(l) for l in range(1, 5)}, "lvix_l1": dfa["lvix"].shift(1)})
        iv_rows.append(lp_iv(yy, db, zk, ctrl).assign(instrument="kanzig", outcome=yname))
    pd.concat(iv_rows, ignore_index=True).round(4).to_csv(TABLES / "lp_iv.csv", index=False)
    print("lp done", flush=True)



def narrative(B, df=None, out=None):
    """The months in which broad AI-GPR spikes, and the identified shocks in them (Appendix G, a plausibility check).
    Rule A: monthly broad AI-GPR more than 2 s.d. above its mean over the sample (levels).
    Rule B (trend-robust): 100 x log GPR more than 2 s.d. above its trailing 36-month mean.
    The months are selected from the index, not from dated news."""
    if out is None:
        df, exog, info, out = core.estimate(B, n_draws=N_BASE)
    daily = pd.read_csv(core.RAW / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")
    lvl = daily["GPR_AI"].resample("MS").mean().loc["1998-01-01":core.SAMPLE[1]]
    lg = 100 * np.log(lvl)
    samp = lvl.loc[core.SAMPLE[0]:core.SAMPLE[1]]
    ruleA = samp > samp.mean() + 2 * samp.std()
    dev = lg - lg.rolling(36).mean().shift(1)
    ruleB = (dev > 2 * dev.loc[core.SAMPLE[0]:].std()).loc[core.SAMPLE[0]:core.SAMPLE[1]]
    idx = df.index[B.p:]
    eps = out["shocks"]                                         # (draws, T-p, k)
    gi = B.shocks.index("geopolitical")
    rows = []
    for m in samp.index[(ruleA | ruleB).to_numpy()]:
        if m not in idx:
            continue
        t = idx.get_loc(m)
        e = eps[:, t, :]
        largest = np.abs(e[:, gi]) >= np.abs(np.delete(e, gi, axis=1)).max(axis=1)
        rows.append({"month": m.strftime("%Y-%m"), "rule_A_level_2sd": bool(ruleA.loc[m]), "rule_B_trend_2sd": bool(ruleB.loc[m]),
                     "gpr_ai_month_mean": float(lvl.loc[m]), "geo_shock_median_sd": float(np.median(e[:, gi])),
                     "P(geo>0)": float(np.mean(e[:, gi] > 0)), "P(geo>0 and largest)": float(np.mean((e[:, gi] > 0) & largest)),
                     **{f"{s}_median_sd": float(np.median(e[:, j])) for j, s in enumerate(B.shocks) if j != gi}})
    t = pd.DataFrame(rows)
    # onset = first month of each run of consecutive flagged months (a level rule also flags the months after a
    # spike, when the index is still high but no longer news)
    def onsets(months):
        m = pd.to_datetime(pd.Series(list(months)) + "-01")
        return list(pd.Series(list(months))[m.diff().dt.days.fillna(999).gt(31).to_numpy()])
    both = t["rule_A_level_2sd"] & t["rule_B_trend_2sd"]
    t["onset_both_rules"] = t["month"].isin(onsets(t.loc[both, "month"]))
    t["onset_either_rule"] = t["month"].isin(onsets(t["month"]))
    t.round(3).to_csv(TABLES / "gpr_spike_months.csv", index=False)

    def joint(rows_):
        r = [idx.get_loc(pd.Timestamp(m + "-01")) for m in rows_]
        return len(r), float(np.mean([all(e[x, gi] > 0 and abs(e[x, gi]) >= np.abs(np.delete(e[x], gi)).max() for x in r)
                                      for e in eps]))
    res = {}
    for label, mask in (("all months, both rules", both), ("onset months, both rules", t["onset_both_rules"]),
                        ("onset months, either rule", t["onset_either_rule"])):
        n_, s_ = joint(t.loc[mask, "month"])
        res[label] = {"months": ", ".join(t.loc[mask, "month"]), "n_months": n_, "share_draws_all_hold": s_}
    pd.DataFrame(res).T.to_csv(TABLES / "gpr_spike_joint.csv")
    print("narrative:", {k: (v["n_months"], round(v["share_draws_all_hold"], 3)) for k, v in res.items()}, flush=True)



def coint(B):
    from statsmodels.tsa.vector_ar.vecm import select_coint_rank
    df, exog = core.load(B)
    rows = []
    for label, cols in (("full baseline system", B.vars), ("I(1) subset", list(I1_VARS)),
                        ("I(1) subset without NEERs", ["oil_prod", "rbrent", "cpi_diff", "act_diff_ip"]),
                        ("real Brent, NEER NO, NEER SE", ["rbrent", "neer_no", "neer_se"])):
        r = select_coint_rank(df[cols].to_numpy(), det_order=0, k_ar_diff=B.p - 1, method="trace", signif=0.05)
        for j, (ts, cv) in enumerate(zip(r.test_stats, r.crit_vals)):
            rows.append({"system": label, "n_vars": len(cols), "rank_selected": r.rank, "r0": j, "trace_stat": ts,
                         "crit_5pct": cv})
    pd.DataFrame(rows).round(3).to_csv(TABLES / "johansen.csv", index=False)
    print("coint done", flush=True)



def pvals(specs):
    p2 = lambda P: 2 * np.minimum(P, 1 - P)  # noqa: E731
    z = lambda b, se: 2 * stats.norm.sf(np.abs(b / se))  # noqa: E731
    rows = []
    for s in specs:
        f = TABLES / f"{tag(s.name)}_nok_minus_sek.csv"
        if f.exists():
            t = pd.read_csv(f)
            rows.append(pd.DataFrame({"source": "bvar", "model": s.name, "shock": t["shock"], "h": t["h"],
                                      "estimate": t["diff_median"], "p_two_sided": p2(t["P(diff>0)"])}))
    add = [("geopolitical_channels.csv", "channel_counterfactual", "counterfactual", "geopolitical", "diff_median", "P(diff>0)"),
           ("h2b_proxy_irfs.csv", "proxy_svar", "instrument", "proxy", "diff_median", "P(diff>0)"),
           ("h2b_gap.csv", "h2_gap_per10_brent", "geo_identification", "geo minus ref", "gap_median", "P(gap<0)"),
           ("split_2015_test.csv", "pre_minus_post", None, None, "diff_median", "P(pre-post>0)")]
    for fname, src, mcol, shock, est, P in add:
        f = TABLES / fname
        if not f.exists():
            continue
        t = pd.read_csv(f)
        rows.append(pd.DataFrame({"source": src, "model": t[mcol] if mcol else src,
                                  "shock": t["shock"] if shock is None else shock, "h": t["h"],
                                  "estimate": t[est], "p_two_sided": p2(t[P])}))
    f = TABLES / "lp_lag_augmented.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows.append(pd.DataFrame({"source": "lp_la_" + t["variant"], "model": "lp_la", "shock": t["shock_type"], "h": t["h"],
                                  "estimate": t["shock"], "p_two_sided": z(t["shock"], t["shock_se"])}))
    f = TABLES / "lp_iv.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows.append(pd.DataFrame({"source": "lp_iv_ar", "model": t["instrument"] + " / " + t["outcome"], "shock": "iv",
                                  "h": t["h"], "estimate": t["beta_per10"], "p_two_sided": t["p_ar_zero"]}))
    out = pd.concat(rows, ignore_index=True)
    out.round(4).to_csv(TABLES / "posterior_tail_probabilities.csv", index=False)
    print(f"pvals: {len(out)} rows", flush=True)



STEPS = ["hyper", "specs", "h2", "split", "hd", "lp", "narr", "coint", "pvals"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--only", nargs="*", default=None, help="specs step: only these spec names")
    a = ap.parse_args()
    if "hyper" in a.steps:
        hyper()
    B, best = baseline_spec()
    phi_base = None if str(best["dio_phi"]) == "none" else float(best["dio_phi"])
    specs = alternative_specs(B, phi_base)
    keep = {}
    if "specs" in a.steps:
        keep = run_specs(specs, only=set(a.only) if a.only else None)
        collect_summary(specs)
    df = out = None
    if "h2" in a.steps:
        df, out = h2(B)
    if "split" in a.steps:
        split_test(specs, keep)
    if "hd" in a.steps:
        hd(B)
    if "lp" in a.steps:
        lps(B, df, out)
    if "narr" in a.steps:
        narrative(B, df, out)
    if "coint" in a.steps:
        coint(B)
    if "pvals" in a.steps:
        pvals(specs)
