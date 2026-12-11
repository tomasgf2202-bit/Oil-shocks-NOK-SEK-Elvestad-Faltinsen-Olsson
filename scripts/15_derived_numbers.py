from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
import core  # noqa: E402
from config import PROCESSED, TABLES  # noqa: E402

SHOCKS = ["geopolitical", "global_risk", "supply", "aggregate_demand", "oil_specific_demand"]
SHARE_SAMPLES = {"full sample": "baseline", "before 2015": "pre2015", "after 2015": "post2015"}
FORMS = {"levels (baseline)": "baseline", "first differences": "first_differences",
         "global block in growth rates": "global_growth_rates"}
HD_T0, HD_AT = "2013-12", "2025-12"


def headline(name: str) -> pd.DataFrame:
    t = pd.read_csv(TABLES / f"{name}_nok_minus_sek.csv")
    assert set(SHOCKS) <= set(t["shock"]), f"{name}: shocks missing"
    return t


def shares() -> pd.DataFrame:
    rows = []
    for label, name in SHARE_SAMPLES.items():
        t = headline(name)
        b0 = t[t["h"] == 0].set_index("shock").loc[SHOCKS, "brent_median"]
        w = b0 ** 2 / (b0 ** 2).sum()
        rows += [{"sample": label, "table": name, "shock": s, "brent_impact_median": b0[s], "share": w[s]}
                 for s in SHOCKS]
    return pd.DataFrame(rows)


def forms() -> pd.DataFrame:
    rows = []
    for label, name in FORMS.items():
        t = headline(name)
        sup = t[t["shock"] == "supply"].set_index("h")
        b0 = sup.loc[0, "brent_median"]
        assert b0 > 0                                  # sign restriction: an adverse supply shock raises Brent
        for h in core.HORIZONS:
            rows.append({"form": label, "table": name, "h": h, "brent_median": sup.loc[h, "brent_median"],
                         "nok_minus_sek_median": sup.loc[h, "diff_median"],
                         "nok_minus_sek_per10_brent_impact": 10 * sup.loc[h, "diff_median"] / b0})
    return pd.DataFrame(rows)


def hd() -> pd.DataFrame:
    path = pd.read_csv(TABLES / "decomposition_path.csv")
    at = path[path["date"] == HD_AT].drop(columns="date")
    assert len(at), f"{HD_AT} not in decomposition_path.csv"
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    d = panel["neer_no"] - panel["neer_se"]
    actual = d.loc[f"{HD_AT}-01"] - d.loc[f"{HD_T0}-01"]
    since = pd.concat([pd.DataFrame([{"component": "actual change in NOK - SEK", "median": actual}]), at])
    since.insert(0, "period", f"{HD_T0} to {HD_AT}")
    runs = pd.read_csv(TABLES / "decomposition_periods_figure_run.csv")
    end = core.SAMPLE[1][:7]
    after = runs[runs["period"] == f"{HD_AT} to {end}"]
    assert len(after), f"period {HD_AT} to {end} not in decomposition_periods_figure_run.csv"
    # the 2025-12 path value plus the 2025-12 to end change must give the path value at the end (same draws)
    end_path = path[path["date"] == end].set_index("component")["median"]
    for c, m in after.set_index("component")["median"].items():
        if c in end_path.index:
            gap = abs(at.set_index("component").loc[c, "median"] + m - end_path[c])
            assert gap < 0.5, f"{c}: path at {HD_AT} + change to {end} is {gap:.2f} off the path at {end}"
    return pd.concat([since, after], ignore_index=True)[["period", "component", "median", "p16", "p84"]]


def main() -> int:
    s, f, h = shares(), forms(), hd()
    s.round(4).to_csv(TABLES / "brent_variance_shares.csv", index=False)
    f.round(4).to_csv(TABLES / "supply_model_forms.csv", index=False)
    h.round(3).to_csv(TABLES / "decomposition_at_2025m12.csv", index=False)
    for label in SHARE_SAMPLES:
        w = s[s["sample"] == label].set_index("shock")["share"]
        print(f"shares, {label}: " + ", ".join(f"{k} {w[k]:.2f}" for k in SHOCKS), flush=True)
    for label in FORMS:
        x = f[(f["form"] == label) & (f["h"] == 12)].iloc[0]
        print(f"supply, {label}, 12 m: Brent {x['brent_median']:.2f}, NOK - SEK {x['nok_minus_sek_median']:.2f}, "
              f"per +10% Brent {x['nok_minus_sek_per10_brent_impact']:.2f}", flush=True)
    m = h[h["period"] == f"{HD_T0} to {HD_AT}"].set_index("component")["median"]
    print(f"decomposition {HD_T0} to {HD_AT}: actual {m['actual change in NOK - SEK']:+.1f}, "
          f"supply {m['supply']:+.1f}, geopolitical {m['geopolitical']:+.1f}, country {m['country shocks']:+.1f}",
          flush=True)
    print("wrote brent_variance_shares.csv, supply_model_forms.csv, decomposition_at_2025m12.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
