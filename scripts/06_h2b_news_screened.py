from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402

SCREEN = core.INPUTS / "h2b_episode_news_screen.csv"
VARIANTS = {"baseline": (), "screened-all": ("C", "N"), "screened-strict": ("C", "N", "U")}
# added after the first run, so post hoc (and reported as such): screened-all without the
# Hormuz war episodes (first flag days 2026-02-27, 2026-06-09, 2026-06-26) and without every 2026 episode
HORMUZ = ("2026-02-27", "2026-06-09", "2026-06-26")
EXTRA = {"screened-all-no-hormuz": ("C", "N"), "screened-all-no-2026": ("C", "N"),
         # whole runs, keep C and drop only N (added 2026-12-01, Tomas's request)
         "screened-drop-N": ("N",), "screened-drop-N-no-hormuz": ("N",),
         # whole run before the news check, without Hormuz (added 2026-12-03, Tomas's request)
         "baseline-no-hormuz": ()}
CALENDAR = ("baseline", "screened-all", "screened-all-no-hormuz")   # also run with booking="calendar"
ONSET = {"onset": (), "onset-no-hormuz": (), "onset-screened-all": ("C", "N"), "onset-screened-all-no-hormuz": ("C", "N"),
         "onset-fd-screened": ("C", "N"), "onset-fd-screened-no-hormuz": ("C", "N"),
         "onset-fd-drop-N": ("N",), "onset-fd-drop-N-no-hormuz": ("N",),
         "onset-sw-screened": ("C", "N"), "onset-sw-screened-no-hormuz": ("C", "N"),
         "onset-sw-drop-N": ("N",), "onset-sw-drop-N-no-hormuz": ("N",)}
ONSET_SCREEN = core.INPUTS / "h2b_onset_news_screen.csv"
ONSET_SWEEP = core.INPUTS / "h2b_onset_news_sweep.csv"


def main():
    B, _ = F.baseline_spec()
    df, _ = core.load(B)
    idx = df.index[B.p:]
    _, ev = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2")
    ev = ev.assign(d=ev["first_flag_day"].dt.strftime("%Y-%m-%d"))
    ev = ev[ev["first_flag_day"] >= idx[0]]
    sc = pd.read_csv(SCREEN)
    assert set(sc["first_flag_day"]) == set(ev["d"]) and len(sc) == len(ev) == 175, "screen must cover every episode"
    m = ev.merge(sc[["first_flag_day", "class"]], left_on="d", right_on="first_flag_day")
    m["abs"] = m["surprise"].abs()
    shares = m.groupby("class").agg(episodes=("abs", "size"), abs_surprise=("abs", "sum"))
    shares["share_of_abs_surprise"] = shares["abs_surprise"] / m["abs"].sum()
    shares.round(4).to_csv(core.TABLES / "h2b_screen_shares.csv")
    inst, dropped, classes_of, booking_of = {}, {}, {}, {}
    for name, classes in (VARIANTS | EXTRA).items():
        excl = tuple(m.loc[m["class"].isin(classes), "d"])
        if name in ("screened-all-no-hormuz", "screened-drop-N-no-hormuz", "baseline-no-hormuz"):
            excl += HORMUZ
        elif name == "screened-all-no-2026":
            excl += tuple(d for d in m["d"] if d.startswith("2026") and d not in excl)
        for booking in ("first",) + (("calendar",) if name in CALENDAR else ()):
            key = name if booking == "first" else f"{name}-calendar"
            z, e = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", exclude=excl, booking=booking)
            inst[key], dropped[key], classes_of[key], booking_of[key] = z.loc[idx].to_numpy(), len(excl), classes, booking
    # first-day versions: class of the rule episode whose window contains the first flagged day
    _, evo = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", onset=True)
    evo = evo[evo["first_flag_day"] >= idx[0]].copy()
    cls = m.set_index("d")["class"]

    def rule_episode(d):
        hit = ev[(ev["start"] <= d) & (ev["end"] >= d)]
        return hit["d"].iloc[0] if len(hit) == 1 else None
    evo["rule_ep"] = evo["first_flag_day"].map(rule_episode)
    assert evo["rule_ep"].notna().all(), "every first-day episode must lie in one episode of the rule"
    evo["class"] = evo["rule_ep"].map(cls)
    fd = pd.read_csv(ONSET_SCREEN).set_index("first_flag_day")["class"]
    evo["class_fd"] = evo["first_flag_day"].dt.strftime("%Y-%m-%d").map(fd)
    assert evo["class_fd"].notna().all() and len(fd) == len(evo), "the first-day screen must cover every first-day episode"
    sw = pd.read_csv(ONSET_SWEEP).set_index("first_flag_day")["class"]
    evo["class_sw"] = evo["first_flag_day"].dt.strftime("%Y-%m-%d").map(sw)
    assert evo["class_sw"].notna().all() and len(sw) == len(evo), "the sweep must cover every first-day episode"
    print("first-day episodes", len(evo), "| classes", evo["class"].value_counts().to_dict(),
          "| first day not the start of its rule episode:", int((evo["rule_ep"] != evo["first_flag_day"].dt.strftime("%Y-%m-%d")).sum()))
    for name, classes in ONSET.items():
        col = "class_fd" if name.startswith("onset-fd") else "class_sw" if name.startswith("onset-sw") else "class"
        drop = evo[col].isin(classes)
        if name.endswith("no-hormuz"):
            drop |= evo["rule_ep"].isin(HORMUZ)
        excl = tuple(evo.loc[drop, "first_flag_day"].dt.strftime("%Y-%m-%d"))
        z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", onset=True, exclude=excl)
        inst[name], dropped[name], classes_of[name], booking_of[name] = z.loc[idx].to_numpy(), len(excl), classes, "first"
    _, _, info, out = core.estimate(B, n_draws=F.N_ALT, instruments=inst)
    i_no, i_se, i_b = (B.vars.index(x) for x in ("neer_no", "neer_se", "rbrent"))
    si = B.shocks.index("supply")
    Um = np.mean(out["U"], axis=0)
    rows = []
    for name, z in inst.items():
        ok = ~np.isnan(z)
        res = sm.OLS(Um[ok, i_b], sm.add_constant(z[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        irf = out["proxy"][name]
        dd = irf[:, 12, i_no] - irf[:, 12, i_se]
        g = core.h2_gap(B, out, irf, out["irf"][:, :, :, si])
        row = {"variant": name, "classes_dropped": "+".join(classes_of[name]) or "none", "episodes_dropped": dropped[name],
               "months_nonzero": int((z[ok] != 0).sum()), "F_HAC": float(res.tvalues[1] ** 2),
               "brent_h0": float(np.median(irf[:, 0, i_b])), "nok_sek_h12": float(np.median(dd)),
               "nok_sek_h12_p05": float(np.percentile(dd, 5)), "nok_sek_h12_p95": float(np.percentile(dd, 95))}
        for _, r in g.iterrows():
            h = int(r["h"])
            row |= {f"geo_per10_h{h}": r["geo_per10_median"], f"supply_per10_h{h}": r["supply_per10_median"],
                    f"gap_h{h}": r["gap_median"], f"P(gap<0)_h{h}": r["P(gap<0)"]}
        rows.append(row)
    t = pd.DataFrame(rows)
    cal = t["variant"].map(booking_of) == "calendar"
    ons = t["variant"].isin(list(ONSET))
    t[~cal & ~ons].round(4).to_csv(core.TABLES / "h2b_news_screened.csv", index=False)
    t[ons].round(4).to_csv(core.TABLES / "h2b_onset_screened.csv", index=False)
    # calendar-month check next to the same instruments with the rule's booking
    c = t[t["variant"].str.replace("-calendar", "").isin(CALENDAR)].copy()
    c.insert(1, "booking", c["variant"].map(booking_of))
    c["variant"] = c["variant"].str.replace("-calendar", "")
    c.round(4).to_csv(core.TABLES / "h2b_calendar_booking.csv", index=False)
    pd.set_option("display.width", 250)
    print("draws", info["accepted"])
    print(shares.round(3).to_string())
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    main()
