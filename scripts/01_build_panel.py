from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import PROCESSED, PROCESSED_RESTRICTED, RAW, RESTRICTED, TABLES  # noqa: E402

RAW_A = RAW
SAMPLE = ("2001-04-01", "2026-06-01")  # the model sample (as core.SAMPLE), for the coverage table


def fred(series: str) -> pd.Series:
    df = pd.read_csv(RAW_A / "fred" / f"{series}.csv", parse_dates=["observation_date"])
    s = pd.to_numeric(df[series], errors="coerce")  # FRED writes "." for missing
    return pd.Series(s.values, index=df["observation_date"], name=series)


def fred_monthly(series: str) -> pd.Series:
    """Monthly average of a FRED series (no-op for series that are already monthly)."""
    return fred(series).resample("MS").mean()


def imf_cpi(code: str) -> pd.Series:
    df = pd.read_csv(RAW_A / "imf" / f"{code}.csv")
    idx = pd.to_datetime(df["TIME_PERIOD"].str.replace("-M", "-"), format="%Y-%m")
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=idx).sort_index()


def eurostat(name: str) -> pd.Series:
    df = pd.read_csv(RAW_A / "eurostat" / f"{name}.csv")
    period = df["TIME_PERIOD"].astype(str)
    if period.str.contains("Q").any():
        idx = pd.PeriodIndex(period.str.replace("-", ""), freq="Q").to_timestamp()
    else:
        idx = pd.to_datetime(period, format="%Y-%m")
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=idx).sort_index()


def ssb_gdp(table: str, mainland: bool = True) -> pd.Series:
    """SSB GDP files hold total GDP and GDP Mainland Norway; quarter '1978K1' or month '2016M01'."""
    path = next((RAW_A / "ssb").glob(f"{table}_*.csv"))
    df = pd.read_csv(path)
    label, period, value = df.columns[0], df.columns[1], df.columns[-1]
    keep = df[label].str.contains("Mainland") == mainland
    p = df.loc[keep, period].astype(str)
    if p.str.contains("K").any():
        idx = pd.PeriodIndex(p.str.replace("K", "Q"), freq="Q").to_timestamp()
    else:
        idx = pd.to_datetime(p, format="%YM%m")
    return pd.Series(df.loc[keep, value].astype(float).values, index=idx).sort_index()


def scb_gdp_indicator() -> pd.Series:
    df = pd.read_csv(next((RAW_A / "scb").glob("TAB443_*.csv")))
    row = df.iloc[0, 1:]
    idx = pd.to_datetime([c.split()[-1] for c in row.index], format="%YM%m")
    return pd.Series(row.astype(float).values, index=idx).sort_index()


def eia_world_oil_production() -> pd.Series:
    with zipfile.ZipFile(RAW_A / "other" / "eia_intl_bulk.zip") as z:
        with z.open("INTL.txt") as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                if '"series_id":"INTL.57-1-WORL-TBPD.M"' in line:
                    data = json.loads(line)["data"]
                    break
            else:
                raise ValueError("EIA series INTL.57-1-WORL-TBPD.M not found")
    idx = pd.to_datetime([d[0] for d in data], format="%Y%m")
    return pd.Series([d[1] for d in data], index=idx, dtype=float).sort_index()


def bis_eer(country: str) -> pd.Series:
    """BIS nominal broad effective rate straight from the BIS API (same values as FRED NB..BIS, ~2 months more)."""
    df = pd.read_csv(RAW_A / "bis" / f"WS_EER_M.N.B.{country}.csv")
    idx = pd.to_datetime(df["TIME_PERIOD"], format="%Y-%m")
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=idx).sort_index()


def cpb_world_ip(vintage: str = "cpb_wtm_2026m08") -> pd.Series:
    """CPB World Trade Monitor: world industrial production excl. construction, SA, 2021 = 1.
    Sheet `inpro_out`, the PRODUCTION-weighted world row (code ipz_w1_qnmi_sp; growth matches Känzig's WORLDIP,
    corr. 0.999 over 2001-04 to 2025-12). Not the import-weighted row (ipz_w1_qnmi_sm, corr. 0.92), which weights
    countries by imports (China 13% instead of 29%). Months in the header row as 2000m01."""
    d = pd.read_excel(RAW_A / "other" / f"{vintage}.xlsx", sheet_name="inpro_out", header=None)
    hdr = next(i for i in range(15) if str(d.iloc[i, 6]).startswith(("19", "20")) and "m" in str(d.iloc[i, 6]))
    row = next(i for i in range(len(d)) if str(d.iloc[i, 2]).strip() == "ipz_w1_qnmi_sp")
    cols = [j for j in range(d.shape[1]) if "m" in str(d.iloc[hdr, j]) and str(d.iloc[hdr, j])[:2] in ("19", "20")]
    idx = pd.to_datetime([str(d.iloc[hdr, j]).replace("m", "-") for j in cols], format="%Y-%m")
    return pd.Series(pd.to_numeric(d.iloc[row, cols]).values, index=idx).dropna().sort_index()


def ai_gpr_monthly() -> pd.DataFrame:
    df = pd.read_csv(RAW_A / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")
    cols = {"GPR_OIL": "gpr_oil_lvl", "GPR_OIL_THREATS": "gpr_oil_threats_lvl",
            "GPR_OIL_ACTS": "gpr_oil_acts_lvl", "GPR_AI": "gpr_ai_lvl"}
    return df[list(cols)].resample("MS").mean().rename(columns=cols)


def bex_risk_aversion() -> pd.Series:
    """Bekaert-Engstrom-Xu risk aversion, the authors' monthly sheet (close to the month-end daily value; the
    daily sheet has 1987-crash outliers, so no monthly mean of it)."""
    df = pd.read_excel(RAW_A / "other" / "bex_indices_20261005.xlsx", sheet_name="DATA_PLOT_monthly",
                       usecols=["yyyymm", "ra_bex_PAPER"]).dropna()
    idx = pd.to_datetime(df["yyyymm"].astype(int).astype(str), format="%Y%m")
    return pd.Series(df["ra_bex_PAPER"].astype(float).values, index=idx).sort_index()


def kanzig() -> pd.DataFrame:
    path = RAW_A / "other" / "kanzig_oilsupplynews_2025M12.xlsx"
    m = pd.read_excel(path, sheet_name="Monthly")
    m["Date"] = _excel_month(m["Date"])
    m = m.set_index("Date").rename(columns={"Oil supply surprise series": "kanzig_surprise",
                                            "Oil supply news shock": "kanzig_news"})
    v = pd.read_excel(RAW_A / "other" / "kanzig_VARdata.xlsx", sheet_name="Monthly")
    v["Date"] = _excel_month(v["Date"])
    v = v.set_index("Date")[["POIL", "WORLDIP", "OILSTOCKS"]].rename(columns=str.lower)
    v.columns = [f"kanzig_{c}" for c in v.columns]
    return m[["kanzig_surprise", "kanzig_news"]].join(v, how="outer")


def _excel_month(col: pd.Series) -> pd.DatetimeIndex:
    """Känzig dates come as '1975M01' strings or as datetimes."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.DatetimeIndex(col).to_period("M").to_timestamp()
    return pd.to_datetime(col.astype(str).str.strip(), format="%YM%m")


def lseg_swap_monthly(ric_stub: str, field: str) -> pd.Series:
    folder = RESTRICTED
    path = next(folder.glob(f"lseg_{ric_stub}_eq_daily_*.csv"))
    df = pd.read_csv(path, usecols=["date", field], parse_dates=["date"]).set_index("date")
    return df[field].astype(float).resample("MS").mean()


def chow_lin(y_q: pd.Series, x_m: pd.DataFrame) -> pd.Series:
    """Temporal disaggregation of a quarterly flow (sum of months) with monthly indicators.

    Chow and Lin (1971): monthly y = X b + u, u ~ AR(1) with rho chosen by maximum likelihood
    on a grid. Returns monthly values whose quarterly sums equal y_q exactly.
    """
    x_m = x_m.dropna()
    q_start = x_m.index[0].to_period("Q").to_timestamp()
    if x_m.index[0] != q_start:
        x_m = x_m.loc[(q_start + pd.offsets.QuarterBegin(1)):]
    n_q = len(x_m) // 3
    x_m = x_m.iloc[: 3 * n_q]
    quarters = x_m.index[::3]
    y = y_q.reindex(quarters)
    obs = y.notna().to_numpy()
    X = np.column_stack([np.ones(len(x_m)), x_m.to_numpy()])
    n = len(X)
    C = np.kron(np.eye(n_q), np.ones((1, 3)))[obs]  # aggregation: sum of the 3 months
    yq, Xq = y.to_numpy()[obs], C @ X
    best = None
    for rho in np.linspace(0.0, 0.99, 100):
        V = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / (1 - rho ** 2)
        Vq = C @ V @ C.T
        Vq_inv = np.linalg.inv(Vq)
        b = np.linalg.solve(Xq.T @ Vq_inv @ Xq, Xq.T @ Vq_inv @ yq)
        r = yq - Xq @ b
        s2 = r @ Vq_inv @ r / len(yq)
        loglik = -0.5 * (len(yq) * np.log(s2) + np.linalg.slogdet(Vq)[1])
        if best is None or loglik > best[0]:
            best = (loglik, rho, b, V, Vq_inv, r)
    _, rho, b, V, Vq_inv, r = best
    y_m = X @ b + V @ C.T @ Vq_inv @ r
    print(f"  Chow-Lin: rho = {rho:.2f}, {obs.sum()} quarters, {n} months")
    return pd.Series(y_m, index=x_m.index)


def build_open() -> pd.DataFrame:
    p = pd.DataFrame(index=pd.date_range("1970-01-01", "2026-12-01", freq="MS"))

    # Global oil block
    p = p.join(ai_gpr_monthly())
    p["oil_prod_lvl"] = eia_world_oil_production()
    p["igrea"] = fred_monthly("IGREA")
    # World IP to the latest month from CPB (Känzig's WORLDIP ends 2025-12)
    p["worldip_cpb"] = cpb_world_ip()
    p["brent_usd"] = fred_monthly("MCOILBRENTEU")
    p["us_cpi"] = fred_monthly("CPIAUCSL")
    # 2025-10 was never published (US government shutdown): fill log-linearly, flag it
    p["us_cpi_filled"] = p["us_cpi"].isna() & p["us_cpi"].ffill().notna() & p["us_cpi"].bfill().notna()
    p["us_cpi"] = np.exp(np.log(p["us_cpi"]).interpolate(limit=2, limit_area="inside"))

    # FX
    # BIS API direct: identical to FRED NBNOBIS/NBSEBIS in every shared month, about 2 months more
    p["neer_no_lvl"] = bis_eer("NO")
    p["neer_se_lvl"] = bis_eer("SE")
    p["reer_no_lvl"] = fred_monthly("RNNOBIS")
    p["reer_se_lvl"] = fred_monthly("RNSEBIS")
    nokusd, sekusd, usdeur = fred_monthly("EXNOUS"), fred_monthly("EXSDUS"), fred_monthly("EXUSEU")
    p["eurnok"] = nokusd * usdeur  # NOK per EUR (higher = weaker NOK)
    p["eursek"] = sekusd * usdeur
    # Canada and Australia in place of Norway: the currency-swap checks (specs ca and au)
    p["neer_ca_lvl"] = fred_monthly("NBCABIS")
    p["neer_au_lvl"] = fred_monthly("NBAUBIS")

    # Rates (3M, robustness for the swap differential)
    p["ir3m_no"] = fred_monthly("IR3TIB01NOM156N")
    p["ir3m_se"] = fred_monthly("IR3TIB01SEM156N")

    # Prices
    p["cpi_no"] = imf_cpi("NOR.CPI._T.IX.M")
    p["cpi_se"] = imf_cpi("SWE.CPI._T.IX.M")

    # Activity: industrial production (manufacturing in the baseline) and GDP versions
    p["ip_no_manuf"] = eurostat("sts_inpr_m_M.PRD.C.SCA.I21.NO")
    p["ip_se"] = eurostat("sts_inpr_m_M.PRD.C.SCA.I21.SE")     # manufacturing (C) in both countries
    p["gdp_se_m"] = scb_gdp_indicator()
    print("Chow-Lin, GDP Mainland Norway (indicator: manufacturing IP)")
    q = ssb_gdp("09190", mainland=True)
    p["gdp_no_ml_chowlin"] = chow_lin(q, p[["ip_no_manuf"]].loc["1995-01-01":])

    # Risk and other controls (VIX is in the baseline; the others are alternatives)
    p["vix"] = fred_monthly("VIXCLS")              # monthly mean of daily closes
    p["risk_aversion"] = bex_risk_aversion()       # spec ra: risk aversion in place of VIX

    # Känzig (2021): the OPEC-surprise instrument and the variables of the validation benchmarks
    p = p.join(kanzig())

    # Transformations (100 x log, or differences in 100 x log)
    lg = lambda s: 100 * np.log(s.where(s > 0))  # noqa: E731
    p["gpr_oil"] = lg(p["gpr_oil_lvl"])
    p["gpr_oil_threats"] = lg(p["gpr_oil_threats_lvl"])
    p["gpr_oil_acts"] = lg(p["gpr_oil_acts_lvl"])
    p["oil_prod"] = lg(p["oil_prod_lvl"])
    p["rbrent"] = lg(p["brent_usd"] / p["us_cpi"])
    p["neer_no"] = lg(p["neer_no_lvl"])
    p["neer_se"] = lg(p["neer_se_lvl"])
    p["cpi_diff"] = lg(p["cpi_no"]) - lg(p["cpi_se"])
    p["ir3m_diff"] = p["ir3m_no"] - p["ir3m_se"]
    p["act_diff_ip"] = lg(p["ip_no_manuf"]) - lg(p["ip_se"])
    p["act_diff_gdp"] = lg(p["gdp_no_ml_chowlin"]) - lg(p["gdp_se_m"])
    p["eurnok_log"] = lg(p["eurnok"])
    p["eursek_log"] = lg(p["eursek"])

    p.index.name = "month"
    return p.dropna(how="all")


def build_restricted() -> pd.DataFrame:
    s = pd.DataFrame({
        "swap2y_no_mid": lseg_swap_monthly("NOKAB6O2Y", "MID_PRICE"),
        "swap2y_se_mid": lseg_swap_monthly("SEKAB3S2Y", "MID_PRICE"),
    })
    # SEK 2Y has no MID_PRICE in two whole months (2005-02, 2009-01; LSEG has bid and ask there): interpolate, flag
    s["swap2y_filled"] = s[["swap2y_no_mid", "swap2y_se_mid"]].isna().any(axis=1)
    s[["swap2y_no_mid", "swap2y_se_mid"]] = s[["swap2y_no_mid", "swap2y_se_mid"]].interpolate(
        limit=1, limit_area="inside")
    s["swap2y_filled"] &= s[["swap2y_no_mid", "swap2y_se_mid"]].notna().all(axis=1)
    s["swap2y_diff"] = s["swap2y_no_mid"] - s["swap2y_se_mid"]
    s.index.name = "month"
    return s


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        in_sample = df[c].loc[SAMPLE[0]:SAMPLE[1]]
        rows.append({"column": c,
                     "first": s.index.min().strftime("%Y-%m") if len(s) else "",
                     "last": s.index.max().strftime("%Y-%m") if len(s) else "",
                     "missing_in_sample": int(in_sample.isna().sum())})
    return pd.DataFrame(rows)


def main() -> None:
    open_panel = build_open()
    have_swaps = any(RESTRICTED.glob("lseg_*_eq_daily_*.csv"))
    swaps = build_restricted() if have_swaps else None

    out_open = PROCESSED / "monthly_panel.parquet"
    out_restr = PROCESSED_RESTRICTED / "swaps_monthly.parquet"
    out_open.parent.mkdir(parents=True, exist_ok=True)
    open_panel.to_parquet(out_open)
    if have_swaps:
        out_restr.parent.mkdir(parents=True, exist_ok=True)
        swaps.to_parquet(out_restr)

    cov = pd.concat([coverage(open_panel)] + ([coverage(swaps)] if have_swaps else []), ignore_index=True)
    cov_path = TABLES / "panel_coverage.csv"
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(cov_path, index=False)

    print(f"\nOpen panel:       {out_open}  ({open_panel.shape[0]} months x {open_panel.shape[1]} columns)")
    print(f"Restricted swaps: {out_restr}" if have_swaps else
          f"Restricted swaps: not built (no LSEG files in {RESTRICTED}; see data/restricted/README.md). "
          "The later steps need them.")
    print(f"Coverage table:   {cov_path}\n")
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
