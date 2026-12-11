from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import INPUTS, TABLES, step  # noqa: E402
X = step("07_h2b_screened_extensions")

COLUMNS = ["check", "list", "date", "window_start", "window_end", "flag_days", "brent_change_logpts", "class_code",
           "class", "description", "source", "geo_shock_median_sd", "geo_shock_p16_sd", "geo_shock_p84_sd",
           "prob_geo_shock_positive", "passes_check", "hormuz_2026", "in_first_day_instrument",
           "in_screened_whole_run_instrument", "other_shocks_median_sd", "screened_by", "verified_by"]
EVENTS = "H2: geopolitical-risk shock against dated events"
SPIKES = "H2: geopolitical-risk shock in GPR spike months"
WINDOWS = "Appendix D: news check of the first-day windows (whole-file threshold)"
EPISODES = "Appendix D: news check of the whole runs (whole-file threshold)"
LISTS = {"A known event": "A: major geopolitical event", "C placebo": "C: placebo month (financial or OPEC news)",
         "B top-10 geo": "B: ten largest geopolitical-risk shocks"}
# the news behind the ten largest geopolitical-risk shocks (list B); a month missing here stops the script
TOP10_EVENTS = {"2023-10": "Hamas attack on Israel", "2022-02": "Russia invades Ukraine",
                "2026-03": "War with Iran and closure of the Strait of Hormuz",
                "2022-03": "War in Ukraine; US bans Russian energy imports",
                "2015-11": "Paris attacks", "2021-08": "Taliban takeover of Kabul", "2003-03": "Iraq war begins",
                "2020-01": "Soleimani killed", "2019-08": "India revokes Kashmir's special status",
                "2006-07": "Lebanon war"}
CLASSES = {"G": "geopolitical", "C": "confounded", "N": "not geopolitical", "U": "no dated report"}
OTHER = (("global_risk", "global risk"), ("supply", "supply"), ("aggregate_demand", "aggregate demand"),
         ("oil_specific_demand", "oil-specific demand"))


def fmt(x, d: int) -> str:
    """x rounded half-up to d decimals ('' if missing)."""
    if pd.isna(x):
        return ""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def event_sources() -> dict:
    """(list, month) -> the dated news report checked by hand for that row."""
    src = pd.read_csv(INPUTS / "h2a_event_sources.csv", dtype=str, keep_default_na=False)
    src = src[src["list"].isin(LISTS)]
    out = {(r["list"], r["month"]): r["source"].strip() for _, r in src.iterrows()}
    todo = sorted(k for k, v in out.items() if v.upper().startswith("TODO"))
    if todo:
        print(f"WARNING: source still marked TODO for {todo}", flush=True)
    return out


def events() -> list[dict]:
    ev = pd.read_csv(TABLES / "geopolitical_events_lists.csv", dtype={"month": str})
    sources = event_sources()
    rows = []
    for code in LISTS:                                          # list order A, C, B; D (proxy) is not reported
        part = ev[ev["list"] == code]
        if code.startswith("B"):
            part = part.sort_values("geo_rank")
            missing = set(part["month"]) - set(TOP10_EVENTS)
            assert not missing, f"no event label for the top-10 month(s) {sorted(missing)}"
        for _, r in part.iterrows():
            passed = r["pass"]
            source = sources.get((code, r["month"]), "")
            assert source, f"no checked news report for {code} {r['month']} in h2a_event_sources.csv"
            rows.append({"check": EVENTS, "list": LISTS[code], "date": r["month"],
                         "description": TOP10_EVENTS[r["month"]] if code.startswith("B") else r["event"],
                         "source": source,
                         "geo_shock_median_sd": fmt(r["geo_median"], 2), "geo_shock_p16_sd": fmt(r["geo_p16"], 2),
                         "geo_shock_p84_sd": fmt(r["geo_p84"], 2), "prob_geo_shock_positive": fmt(r["P(geo>0)"], 3),
                         "passes_check": "" if pd.isna(passed) else ("yes" if passed in (True, "True") else "no")})
    return rows


def spikes() -> list[dict]:
    sp = pd.read_csv(TABLES / "gpr_spike_months.csv", dtype={"month": str})
    rows = []
    for _, r in sp.iterrows():
        onset = ("onset under both rules" if r["onset_both_rules"] else
                 "onset under one rule" if r["onset_either_rule"] else "not an onset month")
        rows.append({"check": SPIKES, "list": f"AI-GPR above 2 s.d. ({onset})", "date": r["month"],
                     "description": f"AI-GPR monthly mean {fmt(r['gpr_ai_month_mean'], 1)}",
                     "geo_shock_median_sd": fmt(r["geo_shock_median_sd"], 2),
                     "prob_geo_shock_positive": fmt(r["P(geo>0)"], 3),
                     "other_shocks_median_sd": "; ".join(f"{lab} {fmt(r[f'{s}_median_sd'], 2)}" for s, lab in OTHER)})
    return rows


def windows() -> list[dict]:
    """The first-day windows of the main instrument: headline = not N and not in a Hormuz run (as in 07)."""
    sw = pd.read_csv(X.SWEEP, dtype=str, keep_default_na=False)
    hormuz = set(X.HORMUZ)
    rows = []
    for _, r in sw.iterrows():
        is_hormuz = r["rule_episode"] in hormuz              # the whole run that contains the first flagged day
        source = r["source"] + (f"; {r['links']}" if r["links"] else "")
        rows.append({"check": WINDOWS, "list": "first-day window", "date": r["first_flag_day"],
                     "window_start": r["start"], "window_end": r["end"], "brent_change_logpts": fmt(r["surprise"], 2),
                     "class_code": r["class"], "class": CLASSES[r["class"]], "description": r["event"],
                     "source": source, "hormuz_2026": "yes" if is_hormuz else "no",
                     "in_first_day_instrument": "no" if (r["class"] == "N" or is_hormuz) else "yes",
                     "screened_by": r["screened_by"], "verified_by": r["verified_by"]})
    assert len(rows) == 172, f"expected the 172 first-day windows, got {len(rows)}"
    return rows


def episodes() -> list[dict]:
    """The whole runs of the earlier instrument; the headline column does not apply to them."""
    sc = pd.read_csv(X.SCREEN, dtype=str, keep_default_na=False)
    hormuz = set(X.HORMUZ)
    rows = []
    for _, r in sc.iterrows():
        is_hormuz = r["first_flag_day"] in hormuz
        rows.append({"check": EPISODES, "list": "whole run", "date": r["first_flag_day"], "window_start": r["start"],
                     "window_end": r["end"], "flag_days": r["flag_days"], "brent_change_logpts": fmt(r["surprise"], 2),
                     "class_code": r["class"], "class": CLASSES[r["class"]], "description": r["event"],
                     "source": r["source"], "hormuz_2026": "yes" if is_hormuz else "no",
                     "in_screened_whole_run_instrument": "no" if (r["class"] in ("C", "N") or is_hormuz) else "yes",
                     "screened_by": r["screened_by"], "verified_by": r["verified_by"]})
    assert sum(r["hormuz_2026"] == "yes" for r in rows) == len(hormuz), "a Hormuz episode is missing from the screen"
    return rows


def main() -> int:
    t = pd.DataFrame(events() + spikes() + windows() + episodes()).reindex(columns=COLUMNS).fillna("")
    t.to_csv(TABLES / "narrative_checks.csv", index=False)
    n = t.groupby("check", sort=False).size()
    print("; ".join(f"{k}: {v} rows" for k, v in n.items()), flush=True)
    print(f"wrote narrative_checks.csv ({len(t)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
