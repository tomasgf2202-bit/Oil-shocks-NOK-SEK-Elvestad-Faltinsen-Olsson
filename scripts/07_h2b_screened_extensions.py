from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402

SCREEN = core.INPUTS / "h2b_episode_news_screen.csv"
SWEEP = core.INPUTS / "h2b_onset_news_sweep.csv"
HORMUZ = ("2026-02-27", "2026-06-09", "2026-06-26")


def excluded():
    sc = pd.read_csv(SCREEN)
    cn = tuple(sc.loc[sc["class"].isin(["C", "N"]), "first_flag_day"])
    return {"geo_threats_sd2": (), "screened": cn, "screened-no-hormuz": cn + HORMUZ}


def onset_excluded(index, start):
    """First-day episodes to drop for onset-sw-drop-N (with and without Hormuz), as in 06_h2b_news_screened.py."""
    _, ev = core.geo_instrument(index, col="GPR_OIL_THREATS", rule="sd2")
    ev = ev[ev["first_flag_day"] >= start]
    _, evo = core.geo_instrument(index, col="GPR_OIL_THREATS", rule="sd2", onset=True)
    evo = evo[evo["first_flag_day"] >= start].copy()

    def rule_episode(d):
        hit = ev[(ev["start"] <= d) & (ev["end"] >= d)]
        return hit["first_flag_day"].iloc[0].strftime("%Y-%m-%d") if len(hit) == 1 else None
    evo["rule_ep"] = evo["first_flag_day"].map(rule_episode)
    sw = pd.read_csv(SWEEP).set_index("first_flag_day")["class"]
    evo["d"] = evo["first_flag_day"].dt.strftime("%Y-%m-%d")
    evo["class_sw"] = evo["d"].map(sw)
    assert evo["rule_ep"].notna().all() and evo["class_sw"].notna().all() and len(evo) == len(sw) == 172
    a = evo.assign(abs=evo["surprise"].abs())
    shares = a.groupby("class_sw").agg(episodes=("abs", "size"), abs_surprise=("abs", "sum")).rename_axis("class")
    shares["share"] = shares["abs_surprise"] / a["abs"].sum()
    shares.round(4).to_csv(core.TABLES / "h2b_onset_sweep_shares.csv")
    drop = evo["class_sw"].eq("N")
    cn = evo["class_sw"].isin(["C", "N"])
    hz = evo["rule_ep"].isin(HORMUZ)
    return {"onset-sw-drop-N": tuple(evo.loc[drop, "d"]),
            "onset-sw-drop-N-no-hormuz": tuple(evo.loc[drop | hz, "d"]),
            "onset-sw-screened": tuple(evo.loc[cn, "d"]),
            "onset-sw-screened-no-hormuz": tuple(evo.loc[cn | hz, "d"])}


def main():
    B, _ = F.baseline_spec()
    df, _ = core.load(B)
    idx = df.index[B.p:]
    exc = excluded()
    oexc = onset_excluded(df.index, idx[0])
    inst = {}
    for name, ex in exc.items():
        z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", exclude=ex)
        inst[name] = z.loc[idx].to_numpy()
    for name, ex in oexc.items():
        z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", onset=True, exclude=ex)
        inst[name] = z.loc[idx].to_numpy()
    inst["kanzig"] = df["kanzig_surprise"].loc[idx].to_numpy()
    _, _, info, out = core.estimate(B, n_draws=F.N_ALT, instruments=inst)
    i_no, i_se, i_b = (B.vars.index(x) for x in ("neer_no", "neer_se", "rbrent"))
    si = B.shocks.index("supply")
    gaps, irfs = [], []
    for name in list(exc) + list(oexc):
        irf = out["proxy"][name]
        for ref, ref_irf in (("sign-identified supply", out["irf"][:, :, :, si]), ("Kanzig proxy", out["proxy"]["kanzig"])):
            t = core.h2_gap(B, out, irf, ref_irf)
            t.insert(0, "geo_identification", f"proxy {name} vs {ref}")
            gaps.append(t)
        dd = irf[:, :, i_no] - irf[:, :, i_se]
        for h in (0, 3, 12, 24):
            irfs.append({"instrument": name, "h": h, "diff_median": np.median(dd[:, h]), "diff_p05": np.percentile(dd[:, h], 5),
                         "diff_p95": np.percentile(dd[:, h], 95), "P(diff>0)": np.mean(dd[:, h] > 0),
                         "brent_median": np.median(irf[:, h, i_b])})
    pd.concat(gaps).round(4).to_csv(core.TABLES / "h2b_screened_extensions_gap.csv", index=False)
    pd.DataFrame(irfs).round(4).to_csv(core.TABLES / "h2b_screened_extensions_irf.csv", index=False)
    # LP-IV exactly as in the lp step of 02_baseline_and_robustness.py (c), NOK - SEK only
    dfa, _ = core.load(B)
    db = dfa["rbrent"].diff()
    yy = dfa["neer_no"] - dfa["neer_se"]
    ctrl = pd.DataFrame({**{f"dy_l{l}": yy.diff().shift(l) for l in range(1, 5)},
                         **{f"db_l{l}": db.shift(l) for l in range(1, 5)}, "lvix_l1": dfa["lvix"].shift(1)})
    rows = []
    for name, ex in exc.items():
        z, _ = core.geo_instrument(dfa.index, col="GPR_OIL_THREATS", rule="sd2", exclude=ex)
        rows.append(F.lp_iv(yy, db, z, ctrl).assign(instrument=name, outcome="NOK - SEK"))
    for name, ex in oexc.items():
        z, _ = core.geo_instrument(dfa.index, col="GPR_OIL_THREATS", rule="sd2", onset=True, exclude=ex)
        rows.append(F.lp_iv(yy, db, z, ctrl).assign(instrument=name, outcome="NOK - SEK"))
    lp = pd.concat(rows, ignore_index=True)
    lp.round(4).to_csv(core.TABLES / "h2b_screened_extensions_lp_iv.csv", index=False)
    pd.set_option("display.width", 250)
    print("draws", info["accepted"])
    g = pd.concat(gaps)
    print(g[g["h"] == 12].round(3).to_string())
    print(pd.DataFrame(irfs).round(3).to_string())
    print(lp[lp["h"].isin([0, 3, 12])][["instrument", "h", "F_HAC", "beta_per10", "ar_kind", "ar_lo_per10", "ar_hi_per10"]].round(3).to_string())


if __name__ == "__main__":
    main()
