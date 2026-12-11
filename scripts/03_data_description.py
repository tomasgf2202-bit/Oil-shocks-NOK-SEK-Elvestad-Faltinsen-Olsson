from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from config import PROCESSED  # noqa: E402

TABLES, FIGS = core.TABLES, core.FIGS

# model column -> (label, display unit); display series built in display_series()
LABELS = {
    "gpr_ai": ("Geopolitical risk (AI-GPR)", "index"),
    "lvix": ("VIX", "index points"),
    "oil_prod": ("World crude oil production", "mb/d"),
    "worldip_g": ("World industrial production growth", "% per month"),
    "rbrent": ("Real Brent price", "2026-06 USD/bbl"),
    "neer_no": ("NEER Norway", "2020 = 100"),
    "neer_se": ("NEER Sweden", "2020 = 100"),
    "swap2y_diff": ("2-year swap differential NO - SE", "pp"),
    "cpi_diff": ("CPI differential NO - SE", "log points"),
    "act_diff_ip": ("Manufacturing IP differential NO - SE", "log points"),
}


def display_series(df: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """The baseline variables in natural units over the model sample (the tests use the model form instead)."""
    p = panel.loc[df.index]
    out = pd.DataFrame(index=df.index)
    out["gpr_ai"] = p["gpr_ai_lvl"]
    out["lvix"] = np.exp(df["lvix"] / 100)
    out["oil_prod"] = p["oil_prod_lvl"] / 1000
    out["worldip_g"] = df["worldip_g"]
    real = p["brent_usd"] / p["us_cpi"]
    out["rbrent"] = real * p["us_cpi"].iloc[-1]                      # in prices of the last sample month
    out["neer_no"], out["neer_se"] = p["neer_no_lvl"], p["neer_se_lvl"]
    for c in ("swap2y_diff", "cpi_diff", "act_diff_ip"):
        out[c] = df[c]
    return out


def tests(x: pd.Series) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                # KPSS p-values outside the table
        a_stat, a_p, *_ = adfuller(x, regression="c", autolag="AIC")
        k_stat, k_p, *_ = kpss(x, regression="c", nlags="auto")
    return {"adf_stat": a_stat, "adf_p": a_p, "kpss_stat": k_stat, "kpss_p": k_p}


def verdict(t: dict) -> str:
    adf_rej, kpss_rej = t["adf_p"] < 0.05, t["kpss_p"] < 0.05
    return "stationary" if adf_rej and not kpss_rej else "unit root" if kpss_rej and not adf_rej else "unclear"


def summary(df: pd.DataFrame, disp: pd.DataFrame, vars_: list[str]) -> pd.DataFrame:
    rows = []
    for v in vars_:
        d = disp[v]
        r = {"variable": v, "label": LABELS[v][0], "unit": LABELS[v][1], "n": int(d.notna().sum()),
             "mean": d.mean(), "sd": d.std(), "min": d.min(), "max": d.max(), "rho1": d.autocorr(1),
             "min_month": d.idxmin().strftime("%Y-%m"), "max_month": d.idxmax().strftime("%Y-%m")}
        lvl, dif = tests(df[v]), tests(df[v].diff().dropna())
        r.update({f"level_{k}": val for k, val in lvl.items()})
        r.update({f"diff_{k}": val for k, val in dif.items()})
        r["verdict_level"], r["verdict_diff"] = verdict(lvl), verdict(dif)
        rows.append(r)
    return pd.DataFrame(rows)


def periods(df: pd.DataFrame) -> pd.DataFrame:
    cuts = [("2001-04", "2013-12"), ("2013-12", "2025-12"), ("2025-12", "2026-06"), ("2013-12", "2026-06"),
            ("2001-04", "2026-06")]
    s = df.assign(nok_minus_sek=df["neer_no"] - df["neer_se"])
    rows = []
    for a, b in cuts:
        r = {"from": a, "to": b}
        for c in ("neer_no", "neer_se", "nok_minus_sek", "rbrent"):
            r[c] = s.loc[b, c].iloc[0] - s.loc[a, c].iloc[0] if isinstance(s.loc[b, c], pd.Series) \
                else s.loc[b, c] - s.loc[a, c]
        rows.append(r)
    lo = s["nok_minus_sek"].idxmin()
    rows.append({"from": "min NOK - SEK", "to": lo.strftime("%Y-%m"),
                 "nok_minus_sek": s.loc[lo, "nok_minus_sek"] - s.loc["2013-12-01", "nok_minus_sek"]})
    return pd.DataFrame(rows)


def figure(disp: pd.DataFrame) -> None:
    neer = disp[["neer_no", "neer_se"]] / disp[["neer_no", "neer_se"]].iloc[0] * 100
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True)
    for ax in axes:
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-01"), color="0.88", lw=0)
        ax.axvline(pd.Timestamp("2013-12-01"), color="0.5", lw=0.8, ls="--")
        ax.grid(axis="y", color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].plot(neer.index, neer["neer_no"], color="#1f4e79", lw=1.3, label="NOK (NEER Norway)")
    axes[0].plot(neer.index, neer["neer_se"], color="#c55a11", lw=1.3, label="SEK (NEER Sweden)")
    axes[0].set_ylabel("Index, 2001-04 = 100")
    axes[0].set_title("(a) Nominal effective exchange rates (higher = stronger)", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].plot(disp.index, disp["rbrent"], color="0.15", lw=1.3)
    axes[1].set_ylabel("USD per barrel, June 2026 prices")
    axes[1].set_title("(b) Real Brent price", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_nok_sek_brent.png", dpi=200)
    fig.savefig(FIGS / "fig_nok_sek_brent.pdf")


def main():
    spec, _ = F.baseline_spec()
    df, _ = core.load(spec)
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    vars_ = list(spec.vars)
    assert len(df) == 303 and df.index[0] == pd.Timestamp("2001-04-01"), (len(df), df.index[0])
    disp = display_series(df, panel)
    # display series must reproduce the model series (guards against a level/unit mix-up)
    assert np.allclose(100 * np.log(disp["lvix"]), df["lvix"])
    assert np.allclose(100 * np.log(disp["neer_no"]), df["neer_no"])
    assert np.allclose(100 * np.log(disp["rbrent"] / disp["rbrent"].iloc[-1]),
                       df["rbrent"] - df["rbrent"].iloc[-1])
    summary(df, disp, vars_).round(4).to_csv(TABLES / "data_summary.csv", index=False)
    periods(df).round(3).to_csv(TABLES / "data_periods.csv", index=False)
    figure(disp)
    print("wrote data_summary.csv, data_periods.csv, fig_nok_sek_brent.png/.pdf;",
          f"{len(df)} months, {df.index[0]:%Y-%m} - {df.index[-1]:%Y-%m}")


if __name__ == "__main__":
    main()
