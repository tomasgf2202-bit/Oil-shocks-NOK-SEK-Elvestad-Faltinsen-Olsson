from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bvar import BlockBVAR, select_lambda  # noqa: E402
from bvar_full import FullBVAR, select_lambda_full  # noqa: E402
from identify import SIGNS, full_impact, identify_oil_block, structural_shocks  # noqa: E402
from irf import impulse_responses, max_root, residuals  # noqa: E402
from config import FIGS, INPUTS, PROCESSED, PROCESSED_RESTRICTED, RAW, RESULTS_TABLES, TABLES  # noqa: E402,F401 (the scripts use core.<folder>)

SAMPLE = ("2001-04-01", "2026-06-01")  # from Norway's inflation targeting to the last month of EIA oil production
D_VARS = ["neer_no", "neer_se", "swap2y_diff", "cpi_diff", "act_diff_ip"]
P, H, N_DRAWS, SEED = 6, 24, 2000, 2026
HORIZONS = [0, 3, 6, 12, 24]
KM_BOUND = 0.0258                      # Kilian-Murphy (2012) impact supply-elasticity bound
BREAK = "2015-01-01"                   # split date fixed in advance, after the oil price collapse of 2014H2
# Spec defaults. They are a starting point, not the thesis baseline: baseline_spec() in 02_baseline_and_robustness.py
# builds the baseline from them (broad AI-GPR first, priors chosen by marginal likelihood), and every reported
# specification is a one-change variation of that baseline.
REF_G = ["gpr_oil", "lvix", "oil_prod", "worldip_g", "rbrent"]
REF_D = list(D_VARS)


@dataclass(frozen=True)
class Spec:
    name: str
    desc: str
    group: str
    g_vars: tuple = tuple(REF_G)
    d_vars: tuple = tuple(REF_D)
    n_chol: int = 2                    # Cholesky-ordered variables first (the GPR measure, then the risk variable)
    p: int = P
    lam: tuple | None = None           # None = by marginal likelihood per block
    soc: float | None = None
    dio: float | None = None
    errors: str = "gauss"              # "gauss" or "t" (Gibbs, block-specific scale mixtures)
    covid: bool = True
    sample: tuple = SAMPLE
    diffs: tuple = ()                  # variables entered in first differences (IRFs cumulated)
    km: bool = False                   # Kilian-Murphy bound on both demand shocks
    hier: bool = False                 # lambda integrated over its posterior on a grid
    no: str = "neer_no"                # names used for the headline difference
    se: str = "neer_se"
    growth: tuple = ("worldip_g",)     # prior mean 0 for these (white noise)
    chol_names: tuple = ("geopolitical", "global_risk")
    stationary: tuple = ()             # variables treated as I(0) by the unit-root tests ...
    delta_stat: float = 1.0            # ... get this own-lag prior mean (chosen by marginal likelihood)
    vix_last: bool = False             # risk variable last in the global block, fourth shock unrestricted
    sign_h: int = 0                    # sign table also holds at horizons 1..sign_h (growth variables in levels)
    weak: tuple = ()                   # variables whose restriction is weak at h >= 1 (not up / not down)
    one_q: bool = False                # one rotation per reduced-form draw (Arias, Rubio-Ramirez and Waggoner 2018)
    tries_factor: int = 10             # stop after tries_factor * n_draws reduced-form draws
    dummies: tuple = ()                # impulse dummies (first day of the month) in every equation
    block_exog: bool = True            # False: the country block may feed back into the global block (FullBVAR)
    keep_explosive: bool = False       # keep draws with a root above one instead of rejecting them

    @property
    def shocks(self):
        return list(self.chol_names[:self.n_chol]) + ["supply", "aggregate_demand", "oil_specific_demand"]

    @property
    def signs(self):
        """The sign table SIGNS with the n_chol Cholesky-ordered columns unrestricted; with vix_last, an
        unrestricted last column for the VIX."""
        s = np.hstack([np.zeros((3, self.n_chol)), SIGNS[:, 1:]])
        return np.hstack([s, np.zeros((3, 1))]) if self.vix_last else s

    @property
    def vars(self):
        return list(self.g_vars) + list(self.d_vars)

    @property
    def delta(self):
        return [0.0 if (x in self.growth or x in self.diffs) else self.delta_stat if x in self.stationary else 1.0
                for x in self.vars]

    tag = property(lambda self: self.name.replace("-", "_"))


BASE = Spec("reference", "reference specification (Oil-GPR first, world IP growth, VIX second)", "0 reference")


def load_sample(sample=SAMPLE):
    """The model variables on `sample` (open panel joined with the restricted swap differential), with month and
    COVID dummies."""
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    swaps = pd.read_parquet(PROCESSED_RESTRICTED / "swaps_monthly.parquet")
    df = panel.join(swaps[["swap2y_diff"]]).loc[sample[0]:sample[1]].copy()
    df["lvix"] = 100 * np.log(df["vix"])
    # world activity in the baseline: monthly growth of CPB world industrial production (from 2000-01, reaches 2026)
    df["worldip_g"] = (100 * np.log(panel["worldip_cpb"])).diff()
    used = ["gpr_oil", "lvix", "oil_prod", "igrea", "worldip_g", "rbrent"] + D_VARS
    df = df[used + ["kanzig_news"]]
    assert df[used].notna().all().all(), "missing values in the model sample"
    month = pd.get_dummies(df.index.month, drop_first=True).to_numpy(float)
    covid = np.column_stack([(df.index == pd.Timestamp(f"2020-0{m}-01")).astype(float) for m in (3, 4, 5, 6)])
    return df, np.hstack([month, covid])


def load(spec: Spec):
    """The model data plus the extra columns of the alternative specs, on the spec's sample, and the exogenous
    regressors: month dummies, COVID dummies (2020-03 to 2020-06) and the spec's impulse dummies."""
    # model columns on SAMPLE, widened if the spec's sample starts earlier or ends later
    df_full, _ = load_sample((min(spec.sample[0], SAMPLE[0]), max(spec.sample[1], SAMPLE[1])))
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    swaps = pd.read_parquet(PROCESSED_RESTRICTED / "swaps_monthly.parquet")
    daily = pd.read_csv(RAW / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")
    lg = lambda x: 100 * np.log(x)  # noqa: E731
    ex = pd.DataFrame(index=panel.index)
    ex["lra"] = lg(panel["risk_aversion"])
    ex["eur_no"], ex["eur_se"] = -panel["eurnok_log"], -panel["eursek_log"]
    ex["reer_no"], ex["reer_se"] = lg(panel["reer_no_lvl"]), lg(panel["reer_se_lvl"])
    ex["ir3m_diff"], ex["act_diff_gdp"] = panel["ir3m_diff"], panel["act_diff_gdp"]
    ex["swap_no"], ex["swap_se"] = swaps["swap2y_no_mid"], swaps["swap2y_se_mid"]
    ex["lcpi_no"], ex["lcpi_se"] = lg(panel["cpi_no"]), lg(panel["cpi_se"])
    ex["lip_no"], ex["lip_se"] = lg(panel["ip_no_manuf"]), lg(panel["ip_se"])
    ex["neer_ca"], ex["neer_au"] = lg(panel["neer_ca_lvl"]), lg(panel["neer_au_lvl"])
    ex["gpr_ai"] = lg(panel["gpr_ai_lvl"])
    ex["gpr_nonoil"] = lg(daily["GPR_NONOIL"].resample("MS").mean()).reindex(panel.index)
    ex["gpr_oil_threats"], ex["gpr_oil_acts"] = panel["gpr_oil_threats"], panel["gpr_oil_acts"]
    ex["kanzig_surprise"] = panel["kanzig_surprise"]
    # European natural gas price (IMF via FRED PNGASEUUSDM, USD/MMBtu), deflated by US CPI as real Brent; 100 log.
    # Used only in the gas check of 19_further_checks.py (added 2026-12-01).
    gas = pd.read_csv(RAW / "fred" / "PNGASEUUSDM.csv", parse_dates=["observation_date"]).set_index("observation_date")
    ex["lgas"] = lg(gas["PNGASEUUSDM"].reindex(panel.index) / panel["us_cpi"])
    # Caldara-Iacoviello (2022) keyword GPR, official monthly file (keyword counts, not language-model scores)
    kw = pd.read_excel(RAW / "other" / "gpr_monthly.xls")
    kw = kw.set_index(pd.to_datetime(kw["month"]))
    ex["gpr_kw"], ex["gpr_kw_threats"] = lg(kw["GPR"]).reindex(panel.index), lg(kw["GPRT"]).reindex(panel.index)
    for c in ("oil_prod", "rbrent", "neer_no", "neer_se", "cpi_diff", "act_diff_ip"):
        ex["d_" + c] = panel[c].diff()                         # from the full history: sample still starts 2001-04
    df = df_full.join(ex.drop(columns=[c for c in ex if c in df_full]), how="left")
    df = df.loc[spec.sample[0]:spec.sample[1]].copy()
    for c in spec.diffs:
        df[c] = df["d_" + c]
    need = spec.vars
    assert df[need].notna().all().all(), f"missing values in {spec.name}: {df[need].isna().sum()[lambda s: s > 0]}"
    month = pd.get_dummies(df.index.month, drop_first=True).to_numpy(float)
    covid = np.column_stack([(df.index == pd.Timestamp(f"2020-0{m}-01")).astype(float) for m in (3, 4, 5, 6)])
    covid = covid[:, covid.any(axis=0)] if spec.covid else np.zeros((len(df), 0))
    exog = np.hstack([month, covid])
    for m in spec.dummies:
        exog = np.column_stack([exog, (df.index == pd.Timestamp(m)).astype(float)])
    return df, exog


def geo_instrument(index, col="GPR_OIL_THREATS", rule="sd2", onset=False, exclude=(), booking="first"):
    """Monthly geopolitical oil-price instrument: the 100 x log change in spot Brent (FRED DCOILBRENTEU)
    from the last trading day before to the first trading day after each flagged day, summed to months.
    Flag rules fixed in advance: `sd2` = daily AI-GPR more than 2 s.d. above its full-history mean
    (baseline, Ferrari Minesso); `sd1` = 1 s.d. (Iacoviello-Tong); `jump200` = a daily rise of more than
    200% (Verduzco-Bustos-Zanetti). Overlapping windows of consecutive flagged days are merged, so no Brent
    day is counted twice. `onset=True` keeps only the window around the first flagged day of each episode,
    so long conflicts add no later news. `exclude` = first flag days of episodes to drop (news screening).
    `booking="first"` (the rule) books each episode's whole Brent change to the month of its first flagged day;
    `booking="calendar"` (check added 2026-11-30, after the results) books each trading-day change inside an
    episode window to its own calendar month, so a long episode is spread over the months it covers.
    Dates are calendar days (UTC dates of the index)."""
    daily = pd.read_csv(RAW / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")[col]
    brent = pd.read_csv(RAW / "fred" / "DCOILBRENTEU.csv", parse_dates=["observation_date"],
                        na_values=".").set_index("observation_date")["DCOILBRENTEU"].dropna()
    lb = 100 * np.log(brent)
    if rule == "jump200":
        prev = daily.shift(1)
        flag = (prev > 0) & (daily / prev - 1 > 2.0)
    else:
        flag = daily > daily.mean() + {"sd2": 2, "sd1": 1}[rule] * daily.std()
    flags = daily.index[flag]
    flags = flags[(flags >= index[0]) & (flags < index[-1] + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1))]
    # trading-day windows [last day before d, first day after d], merged into episodes
    tdays = lb.index
    windows = []
    for d in flags:
        i0, i1 = tdays.searchsorted(d) - 1, tdays.searchsorted(d + pd.Timedelta(days=1))
        if i0 < 0 or i1 >= len(tdays):
            continue
        if windows and (i0 <= windows[-1][1] or (onset and d - windows[-1][4] <= pd.Timedelta(days=3))):
            if not onset:
                windows[-1][1] = max(windows[-1][1], i1)
            windows[-1][2] += 1
            windows[-1][4] = d
        else:
            windows.append([i0, i1, 1, d, d])
    ev = pd.DataFrame([{"first_flag_day": w[3], "start": tdays[w[0]], "end": tdays[w[1]], "flag_days": w[2],
                        "surprise": lb.iloc[w[1]] - lb.iloc[w[0]]} for w in windows])
    ev = ev[~ev["first_flag_day"].isin(pd.to_datetime(list(exclude)))]
    if booking == "first":
        z = ev.set_index("first_flag_day")["surprise"].resample("MS").sum().reindex(index).fillna(0.0)
    elif booking == "calendar":
        dl = lb.diff()   # merged windows do not overlap, so no trading-day change is counted twice
        parts = [dl.loc[s:e].iloc[1:] for s, e in zip(ev["start"], ev["end"])]
        z = pd.concat(parts).sort_index().resample("MS").sum().reindex(index).fillna(0.0)
    else:
        raise ValueError(f"booking must be 'first' or 'calendar', not {booking!r}")
    return z, ev


def _lambda(spec, g, d, exog):
    if spec.lam is not None:
        return spec.lam
    select = select_lambda if spec.block_exog else select_lambda_full
    return select(g, d, spec.p, exog=exog, delta=spec.delta)


def _bvar(spec):
    return BlockBVAR if spec.block_exog else FullBVAR


def _persistence_grid(spec, g, d, exog, lam):
    """Choose mu (soc) and phi (dio) on a grid by marginal likelihood; -1 in the spec = choose."""
    grid = [0.5, 1, 2, 5, 10, 50]
    soc_grid = grid if spec.soc == -1 else [spec.soc]
    dio_grid = grid if spec.dio == -1 else [spec.dio]
    best = max(((mu, phi) for mu in soc_grid for phi in dio_grid),
               key=lambda x: _bvar(spec)(g, d, spec.p, *lam, exog=exog, delta=spec.delta, soc=x[0], dio=x[1]).log_ml)
    return best


def _hier_models(spec, g, d, exog, soc=None, dio=None):
    """Discrete posterior of (lam_g, lam_d) on a grid: marginal likelihood x Gamma(mode 0.2, sd 0.4) prior.
    soc/dio (fixed values) are kept in every grid model."""
    grid = np.array([0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0])
    # Gamma with mode 0.2 and s.d. 0.4 (GLP 2015): k = shape, th = scale; mode = (k-1)th, var = k th^2
    th = (-0.2 + np.sqrt(0.04 + 4 * 0.16)) / 2
    k = 0.2 / th + 1
    logprior = stats.gamma.logpdf(grid, a=k, scale=th)
    models, out = {}, {}
    for blk in ("g", "d"):
        ml = []
        for lam in grid:
            mdl = BlockBVAR(g, d, spec.p, lam, lam, exog=exog, delta=spec.delta, soc=soc, dio=dio)
            models[(blk, lam)] = mdl
            ml.append((mdl.post_g if blk == "g" else mdl.post_d).log_ml)
        lp = np.array(ml) + logprior
        out[blk] = np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum()
    return grid, out


class TGibbs:
    """Student-t errors as scale mixtures, one scale per month and block: u_g,t ~ N(0, s_t Sigma_g),
    e_t ~ N(0, r_t Sigma_e), s_t, r_t ~ IG(nu/2, nu/2); nu per block on a grid (3..40)."""
    NU = np.arange(3, 41)

    def __init__(self, g, d, p, lam, exog, delta, rng, burn=500, soc=None, dio=None):
        self.g, self.d, self.p, self.lam, self.exog, self.delta, self.rng = g, d, p, lam, exog, delta, rng
        self.soc, self.dio = soc, dio
        T = len(g) - p
        self.s, self.r = np.ones(T), np.ones(T)
        self.nu = {"g": 10, "d": 10}
        self.nu_draws = []
        for _ in range(burn):
            self._step()

    def _scales(self, U, Sigma, nu):
        q = np.einsum("ti,ij,tj->t", U, np.linalg.inv(Sigma), U)
        n = U.shape[1]
        return 1 / self.rng.gamma((nu + n) / 2, 2 / (nu + q))

    def _nu(self, lam):
        ll = np.array([np.sum(stats.invgamma.logpdf(lam, a=v / 2, scale=v / 2)) for v in self.NU])
        w = np.exp(ll - ll.max())
        return int(self.rng.choice(self.NU, p=w / w.sum()))

    def _step(self):
        m = BlockBVAR(self.g, self.d, self.p, *self.lam, exog=self.exog, delta=self.delta,
                      soc=self.soc, dio=self.dio, w_g=1 / np.sqrt(self.s), w_d=1 / np.sqrt(self.r))
        Bg, Sg = m.post_g.draw(self.rng)
        Bd, Se = m.post_d.draw(self.rng)
        self.s = self._scales(m.Yg - m.Xg @ Bg, Sg, self.nu["g"])
        self.r = self._scales(m.Yd - m.Xd @ Bd, Se, self.nu["d"])
        self.nu = {"g": self._nu(self.s), "d": self._nu(self.r)}
        dr = m._assemble(Bg, Sg, Bd, Se)
        # report shocks of an unconditional s.d.: scale Sigma by E[s_t] = nu / (nu - 2)
        cg, cd = self.nu["g"] / (self.nu["g"] - 2), self.nu["d"] / (self.nu["d"] - 2)
        dr.Sigma_g, dr.Sigma_e = dr.Sigma_g * cg, dr.Sigma_e * cd
        return dr

    def draw(self, rng=None):
        dr = self._step()
        self.nu_draws.append((self.nu["g"], self.nu["d"]))
        return dr


def cumulate(r, spec):
    """IRFs in levels: cumulate the responses of differenced variables."""
    out = r.copy()
    for i, x in enumerate(spec.vars):
        if x in spec.diffs:
            out[:, i, :] = np.cumsum(r[:, i, :], axis=0)
    return out


def estimate(spec: Spec, n_draws=N_DRAWS, keep_draws=False, instruments=None):
    """Posterior draws of the IRFs (levels) to the global-block shocks, plus run information.
    `instruments` = {name: z (T-p,)} adds proxy-identified shocks per draw (one instrument each)."""
    assert spec.block_exog or not (spec.hier or spec.errors == "t"), "block_exog=False needs Gaussian errors, no hier"
    df, exog = load(spec)
    g, d = df[list(spec.g_vars)].to_numpy(), df[list(spec.d_vars)].to_numpy()
    Y = np.hstack([g, d])
    rng = np.random.default_rng(SEED)
    info = {"spec": spec.name, "desc": spec.desc, "group": spec.group, "T": len(df), "p": spec.p}
    lam = _lambda(spec, g, d, exog) if not spec.hier else (None, None)
    soc = dio = None
    if spec.hier:                      # fixed persistence priors only (no lambda to condition a grid on)
        assert -1.0 not in (spec.soc, spec.dio), "hier needs fixed soc/dio values"
        soc, dio = spec.soc, spec.dio
    elif spec.soc is not None or spec.dio is not None:
        soc, dio = _persistence_grid(spec, g, d, exog, lam)
        info.update(soc_mu=soc, dio_phi=dio)
    if spec.hier:
        grid, post = _hier_models(spec, g, d, exog, soc, dio)
        info.update(lam_g_post_mean=float(grid @ post["g"]), lam_d_post_mean=float(grid @ post["d"]))
        cache = {}

        def sample():
            lg_, ld_ = rng.choice(grid, p=post["g"]), rng.choice(grid, p=post["d"])
            if (lg_, ld_) not in cache:
                cache[(lg_, ld_)] = BlockBVAR(g, d, spec.p, lg_, ld_, exog=exog, delta=spec.delta, soc=soc, dio=dio)
            return cache[(lg_, ld_)].draw(rng)
        model = None
    elif spec.errors == "t":
        model = TGibbs(g, d, spec.p, lam, exog, spec.delta, rng, soc=soc, dio=dio)
        sample = model.draw
    else:
        model = _bvar(spec)(g, d, spec.p, *lam, exog=exog, delta=spec.delta, soc=soc, dio=dio)
        info["log_ml"] = model.log_ml
        sample = lambda: model.draw(rng)  # noqa: E731
    if not spec.hier:
        info.update(lambda_g=lam[0], lambda_d=lam[1])
    ng, k = len(spec.g_vars), len(spec.shocks)
    i_prod, i_brent = spec.g_vars.index("oil_prod"), spec.g_vars.index("rbrent")
    i_sup = spec.shocks.index("supply")
    kz = df["kanzig_news"].to_numpy()[spec.p:]
    out = {"irf": [], "shocks": [], "kanzig_corr": [], "U": [], "draws": [], "proxy": {n: [] for n in instruments or {}}}
    tries = explosive = km_fail = sign_h_fail = 0
    while len(out["irf"]) < n_draws and tries < spec.tries_factor * n_draws:
        tries += 1
        dr = sample()
        if not spec.keep_explosive and max_root(dr.A) > 1:
            explosive += 1
            continue
        B_gg = None
        for _ in range(300 if spec.km else 1000 if spec.sign_h else 1):
            cand = identify_oil_block(dr.Sigma_g, rng, signs=spec.signs, n_chol=spec.n_chol,
                                      max_tries=1 if spec.one_q else 5000)
            if cand is not None and spec.sign_h and not signs_hold(spec, dr, cand):
                continue
            if cand is None or not spec.km:
                B_gg = cand
                break
            el = [cand[i_prod, spec.shocks.index(s)] / cand[i_brent, spec.shocks.index(s)]
                  for s in ("aggregate_demand", "oil_specific_demand")]
            if max(abs(e) for e in el) <= KM_BOUND:
                B_gg = cand
                break
        if B_gg is None:
            km_fail += spec.km
            sign_h_fail += bool(spec.sign_h)
            continue
        B = full_impact(B_gg, dr.Gamma0, dr.Sigma_e)
        r = cumulate(impulse_responses(dr.A, B[:, :ng], H), spec)
        out["irf"].append(r[:, :, :k] if ng == k else r)
        U = residuals(dr.A, dr.c, dr.E, Y, exog)
        eps = structural_shocks(B, U)[:, :k]
        out["shocks"].append(eps)
        ok = ~np.isnan(kz)
        out["kanzig_corr"].append(np.corrcoef(eps[ok, i_sup], kz[ok])[0, 1])
        if keep_draws:
            out["draws"].append((dr, B))
        if len(out["U"]) < 300:
            out["U"].append(U)
        for name, z in (instruments or {}).items():
            out["proxy"][name].append(proxy_irf(dr, U[:, :ng], z, spec, i_brent))
    info.update(draws_tried=tries, explosive_share=explosive / max(tries, 1), accepted=len(out["irf"]),
                km_rejected_reduced_form=km_fail, sign_h_rejected_reduced_form=sign_h_fail)
    if spec.errors == "t" and model is not None:
        nu = np.array(model.nu_draws)
        info.update(nu_g_median=float(np.median(nu[:, 0])), nu_d_median=float(np.median(nu[:, 1])))
    out["irf"] = np.array(out["irf"])
    out["shocks"] = np.array(out["shocks"])
    out["proxy"] = {n: np.array(v) for n, v in out["proxy"].items()}
    return df, exog, info, out


def signs_hold(spec, dr, B_gg):
    """The sign table at horizons 1..spec.sign_h (impact is checked in identify_oil_block). Growth variables
    are cumulated, so world IP is restricted in levels, as in Peersman and Van Robays (2012), who impose their
    signs for four quarters with world activity "not up"; variables in spec.weak may also be 0."""
    ng = len(spec.g_vars)
    B = full_impact(B_gg, dr.Gamma0, dr.Sigma_e)
    r = impulse_responses(dr.A, B[:, :ng], spec.sign_h)[:, :ng, spec.n_chol:spec.n_chol + 3]
    for i, v in enumerate(spec.g_vars):
        if v in spec.growth:
            r[:, i, :] = np.cumsum(r[:, i, :], axis=0)
    for j, row in enumerate(spec.signs):
        for i, s in enumerate(row):
            if s == 0:
                continue
            x = r[1:, i, j] * s
            if not (np.all(x >= 0) if spec.g_vars[i] in spec.weak else np.all(x > 0)):
                return False
    return True


def proxy_irf(dr, U_g, z, spec, i_brent):
    """IRFs (levels) to the shock identified by instrument z (Stock-Watson / Mertens-Ravn), one unit s.d.,
    signed so that real Brent rises on impact. Uses this draw's residuals and Sigma_g."""
    ok = ~np.isnan(z)
    s_uz = U_g[ok].T @ z[ok] / ok.sum()
    b = s_uz / np.sqrt(s_uz @ np.linalg.solve(dr.Sigma_g, s_uz))
    b = b * np.sign(b[i_brent])
    b_full = np.concatenate([b, dr.Gamma0 @ b])
    return cumulate(impulse_responses(dr.A, b_full[:, None], H), spec)[:, :, 0]


def headline(spec, df, info, out):
    """NOK - SEK by shock and horizon: median, 68% and 90% bands, P(> 0), the NO and SE medians and real Brent.
    Adds the Ljung-Box p-values of the two FX equations and the median Känzig correlation to `info`."""
    irf = out["irf"]
    i_no, i_se = spec.vars.index(spec.no), spec.vars.index(spec.se)
    i_brent = spec.vars.index("rbrent")
    diff = irf[:, :, i_no, :] - irf[:, :, i_se, :]
    rows = []
    for s, name in enumerate(spec.shocks):
        for h in HORIZONS:
            x = diff[:, h, s]
            rows.append({"shock": name, "h": h, "diff_median": np.median(x), "diff_p16": np.percentile(x, 16),
                         "diff_p84": np.percentile(x, 84), "diff_p05": np.percentile(x, 5),
                         "diff_p95": np.percentile(x, 95), "P(diff>0)": np.mean(x > 0),
                         "NO_median": np.median(irf[:, h, i_no, s]), "SE_median": np.median(irf[:, h, i_se, s]),
                         "brent_median": np.median(irf[:, h, i_brent, s])})
    table = pd.DataFrame(rows)
    # residual autocorrelation of the FX equations at the mean of the stable draws
    from statsmodels.stats.diagnostic import acorr_ljungbox
    Um = np.mean(out["U"], axis=0)
    info["LB12_p_NO"] = float(acorr_ljungbox(Um[:, i_no], lags=[12])["lb_pvalue"].iloc[0])
    info["LB12_p_SE"] = float(acorr_ljungbox(Um[:, i_se], lags=[12])["lb_pvalue"].iloc[0])
    info["kanzig_corr_median"] = float(np.median(out["kanzig_corr"]))
    return table


def summary_row(spec, info, table):
    """One row of the run summary: the run information plus NOK - SEK at 3, 12 and 24 months and Brent on impact."""
    row = dict(info)
    pick = lambda s, h, c: table.query("shock == @s and h == @h")[c].iloc[0]  # noqa: E731
    for s in spec.shocks:
        for h in (3, 12, 24):
            row[f"{s}_h{h}"] = pick(s, h, "diff_median")
            row[f"{s}_h{h}_P>0"] = pick(s, h, "P(diff>0)")
        row[f"{s}_brent_h0"] = pick(s, 0, "brent_median")
        row[f"{s}_brent_h12"] = pick(s, 12, "brent_median")
    return row


def h2_gap(spec, out, geo, sup, h_list=(3, 12, 24), base=10.0):
    """NOK - SEK per +10% real-Brent impact, geopolitical minus supply, draw by draw."""
    i_no, i_se, i_b = spec.vars.index(spec.no), spec.vars.index(spec.se), spec.vars.index("rbrent")
    rows = []
    for h in h_list:
        g = (geo[:, h, i_no] - geo[:, h, i_se]) * base / geo[:, 0, i_b]
        s = (sup[:, h, i_no] - sup[:, h, i_se]) * base / sup[:, 0, i_b]
        rows.append({"h": h, "geo_per10_median": np.median(g), "supply_per10_median": np.median(s),
                     "gap_median": np.median(g - s), "P(gap<0)": np.mean(g - s < 0)})
    return pd.DataFrame(rows)


def lp(y, shock, controls, h_max=24, extra=None):
    """y_{t+h} - y_{t-1} on shock_t (+ extra regressors) and controls; Newey-West (h+1 lags).
    Returns DataFrame of coefficients and s.e. per h for 'shock' and each column of `extra`."""
    import statsmodels.api as sm
    rows = []
    X0 = pd.concat([shock.rename("shock")] + ([extra] if extra is not None else []) + [controls], axis=1)
    for h in range(h_max + 1):
        dep = (y.shift(-h) - y.shift(1)).rename("dep")
        data = pd.concat([dep, X0], axis=1).dropna()
        res = sm.OLS(data["dep"], sm.add_constant(data.drop(columns="dep"))).fit(
            cov_type="HAC", cov_kwds={"maxlags": h + 1})
        cols = ["shock"] + (list(extra.columns) if extra is not None else [])
        row = {"h": h, "T": len(data)}
        for c in cols:
            row[c], row[c + "_se"] = res.params[c], res.bse[c]
        if extra is not None and "shock_x" in extra:
            row["p_interaction"] = res.pvalues["shock_x"]
        rows.append(row)
    return pd.DataFrame(rows)


def lp_suite(df, out, spec):
    """LPs of NOK - SEK on the spec's identified shocks (geopolitical and supply), posterior-median shock series:
    linear, and with an interaction with a dummy for 2015 onwards (Newey-West s.e.)."""
    idx = df.index[spec.p:]
    y = (df[spec.no] - df[spec.se]).loc[idx]
    dy = y.diff()
    db = df["rbrent"].diff().loc[idx]
    controls = pd.concat({f"dy_l{l}": dy.shift(l) for l in range(1, 5)} |
                         {f"db_l{l}": db.shift(l) for l in range(1, 5)} |
                         {"lvix_l1": df["lvix"].loc[idx].shift(1)}, axis=1)
    post = (idx >= pd.Timestamp(BREAK)).astype(float)
    med = np.median(out["shocks"], axis=0)
    tables = []
    for sname in ("geopolitical", "supply"):
        e = pd.Series(med[:, spec.shocks.index(sname)], index=idx)
        variants = {"linear": None, "post2015": pd.DataFrame({"shock_x": e * post, "state": post})}
        for vname, extra in variants.items():
            t = lp(y, e, controls, extra=extra)
            t.insert(0, "shock_type", sname)
            t.insert(1, "variant", vname)
            tables.append(t)
    return pd.concat(tables, ignore_index=True)
