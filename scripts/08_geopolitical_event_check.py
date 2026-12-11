from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from irf import residuals  # noqa: E402

KNOWN = {"2001-10": "Afghanistan invasion", "2003-03": "Iraq invasion", "2006-07": "Israel-Hezbollah war",
         "2008-08": "Russia-Georgia war", "2011-02": "Libya / Arab Spring", "2014-03": "Crimea annexation",
         "2014-06": "ISIS takes Mosul", "2015-11": "Paris attacks", "2017-09": "North Korea nuclear test",
         "2019-09": "Abqaiq attack", "2020-01": "Soleimani killed", "2022-02": "Russia invades Ukraine",
         "2023-10": "Hamas attack on Israel", "2024-04": "Iran strikes Israel", "2025-06": "Israel-Iran war"}
PLACEBO = {"2008-09": "Lehman collapse", "2008-10": "financial panic", "2011-08": "US downgrade",
           "2014-11": "OPEC no-cut", "2015-08": "China devaluation", "2016-11": "OPEC cut agreed"}
INSTRUMENT = "geo_threats_sd2"


def main():
    B, _ = F.baseline_spec()
    df, exog = core.load(B)
    idx = df.index[B.p:]
    z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2")
    zi = z.loc[idx].to_numpy()
    _, _, info, out = core.estimate(B, n_draws=F.N_BASE, keep_draws=True, instruments={INSTRUMENT: zi})
    gi = B.shocks.index("geopolitical")
    geo = out["shocks"][:, :, gi]                                       # (draws, T-p)
    Y = df[B.vars].to_numpy()
    ng, i_b = len(B.g_vars), B.g_vars.index("rbrent")
    ok = ~np.isnan(zi)
    prox = []
    for j, (dr, _Bf) in enumerate(out["draws"]):
        Ug = residuals(dr.A, dr.c, dr.E, Y, exog)[:, :ng]
        s_uz = Ug[ok].T @ zi[ok] / ok.sum()
        b = s_uz / np.sqrt(s_uz @ np.linalg.solve(dr.Sigma_g, s_uz))
        b = b * np.sign(b[i_b])                                         # as in core.proxy_irf
        if j < 50:                                                      # same impact vector as core.proxy_irf
            assert np.allclose(b, out["proxy"][INSTRUMENT][j, 0, :ng]), j
        prox.append(Ug @ np.linalg.solve(dr.Sigma_g, b))
    prox = np.array(prox)
    assert abs(np.median(prox.std(axis=1)) - 1) < 0.1                  # unit variance by construction (in sample)

    def summ(x, lab):
        return {f"{lab}_median": np.median(x, axis=0), f"{lab}_p16": np.percentile(x, 16, axis=0),
                f"{lab}_p84": np.percentile(x, 84, axis=0), f"P({lab}>0)": np.mean(x > 0, axis=0)}
    ser = pd.DataFrame({"month": idx.strftime("%Y-%m"), **summ(geo, "geo"), **summ(prox, "proxy")})
    ser["geo_rank"] = ser["geo_median"].rank(ascending=False).astype(int)
    ser["proxy_rank"] = ser["proxy_median"].rank(ascending=False).astype(int)
    ser.round(4).to_csv(core.TABLES / "geopolitical_events_series.csv", index=False)

    rows = []
    for lst, d in (("A known event", KNOWN), ("C placebo", PLACEBO)):
        for m, lab in d.items():
            r = ser.set_index("month").loc[m]
            ok_ = (r["geo_median"] > 0 and r["P(geo>0)"] >= 0.90) if lst.startswith("A") else abs(r["geo_median"]) < 1
            rows.append({"list": lst, "month": m, "event": lab, **r.to_dict(), "pass": bool(ok_)})
    for _, r in ser.nlargest(10, "geo_median").iterrows():
        rows.append({"list": "B top-10 geo", "event": "", **r.to_dict()})
    for _, r in ser.nlargest(10, "proxy_median").iterrows():
        rows.append({"list": "D top-10 proxy", "event": "", **r.to_dict()})
    lists = pd.DataFrame(rows)
    lists.round(4).to_csv(core.TABLES / "geopolitical_events_lists.csv", index=False)
    print(f"draws {info['accepted']}, log ML {info.get('log_ml', float('nan')):.3f}")
    pd.set_option("display.width", 220)
    print(lists[["list", "month", "event", "geo_median", "P(geo>0)", "geo_rank", "proxy_median", "P(proxy>0)",
                 "proxy_rank", "pass"]].round(2).to_string())


if __name__ == "__main__":
    main()
