from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]   # submission/
sys.path.insert(0, str(ROOT / "model"))
from config import TABLES, step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402

REF = {"full": None, "w2021": ("2021-04-01", "2026-06-30"), "w2001": ("2001-04-01", "2026-06-30")}
HORMUZ = ("2026-02-27", "2026-06-09", "2026-06-26")


def geo_inst(index, col="GPR_OIL_THREATS", rule="sd2", onset=False, exclude=(), booking="first", ref=None):
    """core.geo_instrument with one change: mean and s.d. of the daily index over `ref` (None = whole file)."""
    daily = pd.read_csv(core.RAW / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")[col]
    brent = pd.read_csv(core.RAW / "fred" / "DCOILBRENTEU.csv", parse_dates=["observation_date"],
                        na_values=".").set_index("observation_date")["DCOILBRENTEU"].dropna()
    lb = 100 * np.log(brent)
    base = daily if ref is None else daily.loc[ref[0]:ref[1]]
    flag = daily > base.mean() + {"sd2": 2, "sd1": 1}[rule] * base.std()
    flags = daily.index[flag]
    flags = flags[(flags >= index[0]) & (flags < index[-1] + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1))]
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
    else:
        dl = lb.diff()
        parts = [dl.loc[s:e].iloc[1:] for s, e in zip(ev["start"], ev["end"])]
        z = pd.concat(parts).sort_index().resample("MS").sum().reindex(index).fillna(0.0)
    return z, ev


def classes(index, start, ref):
    """New whole runs (ev) and first-day windows (evo) with parent run, classes, Hormuz flag."""
    old, _ = None, None
    _, old = core.geo_instrument(index, col="GPR_OIL_THREATS", rule="sd2")
    _, oldo = core.geo_instrument(index, col="GPR_OIL_THREATS", rule="sd2", onset=True)
    old = old.assign(d=old["first_flag_day"].dt.strftime("%Y-%m-%d"))
    sc = pd.read_csv(core.INPUTS / "h2b_episode_news_screen.csv").set_index("first_flag_day")["class"]
    fd = pd.read_csv(core.INPUTS / "h2b_onset_news_screen.csv").set_index("first_flag_day")["class"]
    sw = pd.read_csv(core.INPUTS / "h2b_onset_news_sweep.csv").set_index("first_flag_day")["class"]

    def parent(d):
        hit = old[(old["start"] <= d) & (old["end"] >= d)]
        assert len(hit) == 1, f"{d}: {len(hit)} parent runs"
        return hit["d"].iloc[0]
    _, ev = geo_inst(index, ref=ref)
    _, evo = geo_inst(index, onset=True, ref=ref)
    ev, evo = ev[ev["first_flag_day"] >= start].copy(), evo[evo["first_flag_day"] >= start].copy()
    for e in (ev, evo):
        e["d"] = e["first_flag_day"].dt.strftime("%Y-%m-%d")
        e["parent"] = e["first_flag_day"].map(parent)
        e["class"] = e["parent"].map(sc)
        e["hormuz"] = e["parent"].isin(HORMUZ)
    assert ev["class"].notna().all() and evo["class"].notna().all()
    old_first = set(oldo["first_flag_day"].dt.strftime("%Y-%m-%d"))
    evo["window_checked"] = evo["d"].isin(old_first)
    evo["class_sw"] = np.where(evo["window_checked"], evo["d"].map(sw), evo["class"])
    evo["class_fd"] = np.where(evo["window_checked"], evo["d"].map(fd), evo["class"])
    return ev, evo


def instruments(df, idx, ref):
    ev, evo = classes(df.index, idx[0], ref)
    inst, meta = {}, {}

    def add(name, z, e, note=""):
        inst[name] = z.loc[idx].to_numpy()
        meta[name] = {"episodes": int((e["first_flag_day"] >= idx[0]).sum()), "note": note}
    # 02 h2: the four rule variants (other indices use their own window mean and s.d.)
    for name, (col, onset) in {"geo_threats_sd2": ("GPR_OIL_THREATS", False), "geo_threats_sd2_onset": ("GPR_OIL_THREATS", True),
                               "geo_all_sd2": ("GPR_OIL", False), "geo_broad_sd2": ("GPR_AI", False)}.items():
        z, e = geo_inst(df.index, col=col, onset=onset, ref=ref)
        add(name, z, e)
    # 06 whole runs
    whole = {"baseline": (), "screened-all": ("C", "N"), "screened-strict": ("C", "N", "U"),
             "screened-all-no-hormuz": ("C", "N"), "screened-all-no-2026": ("C", "N"), "screened-drop-N": ("N",),
             "screened-drop-N-no-hormuz": ("N",), "baseline-no-hormuz": ()}
    for name, cl in whole.items():
        drop = ev["class"].isin(cl)
        if name.endswith("no-hormuz"):
            drop |= ev["hormuz"]
        if name == "screened-all-no-2026":
            drop |= ev["d"].str.startswith("2026")
        excl = tuple(ev.loc[drop, "d"])
        for booking in ("first", "calendar") if name in ("baseline", "screened-all", "screened-all-no-hormuz") else ("first",):
            z, e = geo_inst(df.index, exclude=excl, booking=booking, ref=ref)
            add(name if booking == "first" else f"{name}-calendar", z, e)
    # 06 first-day windows
    onset = {"onset": ("class", ()), "onset-no-hormuz": ("class", ()), "onset-screened-all": ("class", ("C", "N")),
             "onset-screened-all-no-hormuz": ("class", ("C", "N")),
             "onset-fd-screened": ("class_fd", ("C", "N")), "onset-fd-screened-no-hormuz": ("class_fd", ("C", "N")),
             "onset-fd-drop-N": ("class_fd", ("N",)), "onset-fd-drop-N-no-hormuz": ("class_fd", ("N",)),
             "onset-sw-screened": ("class_sw", ("C", "N")), "onset-sw-screened-no-hormuz": ("class_sw", ("C", "N")),
             "onset-sw-drop-N": ("class_sw", ("N",)), "onset-sw-drop-N-no-hormuz": ("class_sw", ("N",))}
    for name, (col, cl) in onset.items():
        drop = evo[col].isin(cl)
        if name.endswith("no-hormuz"):
            drop |= evo["hormuz"]
        excl = tuple(evo.loc[drop, "d"])
        z, e = geo_inst(df.index, onset=True, exclude=excl, ref=ref)
        kept = evo[~drop]
        note = "" if col == "class" else f"{int((~kept['window_checked']).sum())} of {len(kept)} kept windows not window-checked"
        add(name, z, e, note)
    inst["kanzig"] = df["kanzig_surprise"].loc[idx].to_numpy()
    return inst, meta, ev, evo


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    thr = args[0] if args else "w2001"
    outdir = Path(args[1]) if len(args) > 1 else TABLES
    ref = REF[thr]
    outdir.mkdir(parents=True, exist_ok=True)
    B, _ = F.baseline_spec()
    df, _ = core.load(B)
    idx = df.index[B.p:]
    if ref is None:   # the copy must reproduce core.geo_instrument exactly
        for kw in ({}, {"onset": True}, {"col": "GPR_AI"}, {"booking": "calendar"}):
            a, ea = core.geo_instrument(df.index, **kw)
            b, eb = geo_inst(df.index, **kw)
            assert np.allclose(a.to_numpy(), b.to_numpy()) and ea.equals(eb), kw
    inst, meta, ev, evo = instruments(df, idx, ref)
    daily = pd.read_csv(core.RAW / "other" / "ai_gpr_daily.csv", parse_dates=["Date"]).set_index("Date")["GPR_OIL_THREATS"]
    base = daily if ref is None else daily.loc[ref[0]:ref[1]]
    thr_val = base.mean() + 2 * base.std()
    ev.drop(columns=["start", "end"]).assign(threshold=thr).to_csv(outdir / f"episodes_whole_{thr}.csv", index=False)
    evo.drop(columns=["start", "end"]).assign(threshold=thr).to_csv(outdir / f"episodes_onset_{thr}.csv", index=False)
    print(f"{thr}: threshold {thr_val:.1f}; whole runs {len(ev)} (classes {ev['class'].value_counts().to_dict()}, "
          f"Hormuz {int(ev['hormuz'].sum())}); first-day windows {len(evo)} (window-checked {int(evo['window_checked'].sum())}, "
          f"sw classes {evo['class_sw'].value_counts().to_dict()}, Hormuz {int(evo['hormuz'].sum())})", flush=True)
    if "--episodes-only" in sys.argv:
        return
    _, _, info, out = core.estimate(B, n_draws=F.N_ALT, instruments=inst)
    print("draws", info["accepted"], flush=True)
    i_no, i_se, i_b = (B.vars.index(x) for x in ("neer_no", "neer_se", "rbrent"))
    si = B.shocks.index("supply")
    sup = out["irf"][:, :, :, si]
    kz = out["proxy"]["kanzig"]
    Um = np.mean(out["U"], axis=0)
    rows = []
    for name, z in inst.items():
        ok = ~np.isnan(z)
        res = sm.OLS(Um[ok, i_b], sm.add_constant(z[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        irf = out["proxy"][name]
        row = {"threshold": thr, "threshold_value": thr_val, "instrument": name, **meta.get(name, {}),
               "months_nonzero": int((z[ok] != 0).sum()), "F_HAC": float(res.tvalues[1] ** 2),
               "brent_h0": float(np.median(irf[:, 0, i_b]))}
        dd = irf[:, :, i_no] - irf[:, :, i_se]
        for h in (0, 3, 12, 24):
            row |= {f"nok_sek_h{h}": np.median(dd[:, h]), f"nok_sek_h{h}_p05": np.percentile(dd[:, h], 5),
                    f"nok_sek_h{h}_p95": np.percentile(dd[:, h], 95), f"P(nok_sek>0)_h{h}": np.mean(dd[:, h] > 0)}
        if name != "kanzig":
            for refname, ref_irf in (("sup", sup), ("kz", kz)):
                for h in (3, 12, 24):
                    g = (irf[:, h, i_no] - irf[:, h, i_se]) * 10 / irf[:, 0, i_b]
                    s = (ref_irf[:, h, i_no] - ref_irf[:, h, i_se]) * 10 / ref_irf[:, 0, i_b]
                    tag = "" if refname == "sup" else "_vs_kz"
                    row |= {f"geo_per10_h{h}": np.median(g)} if refname == "sup" else {}
                    row |= {f"{refname}_per10_h{h}": np.median(s), f"gap{tag}_h{h}": np.median(g - s),
                            f"gap{tag}_h{h}_p05": np.percentile(g - s, 5), f"gap{tag}_h{h}_p95": np.percentile(g - s, 95),
                            f"P(gap{tag}<0)_h{h}": np.mean(g - s < 0)}
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(outdir / f"h2b_all_{thr}.csv", index=False)
    # LP-IV (02 lp c and 07), NOK - SEK, NOK, SEK for the rule variants; NOK - SEK for the screened ones
    dfa, _ = core.load(B)
    db = dfa["rbrent"].diff()
    series = {"NOK - SEK": dfa["neer_no"] - dfa["neer_se"], "NOK": dfa["neer_no"], "SEK": dfa["neer_se"]}
    full_idx = dfa.index
    lp_inst = {}
    for name, (col, onset) in {"geo_threats_sd2": ("GPR_OIL_THREATS", False), "geo_threats_sd2_onset": ("GPR_OIL_THREATS", True),
                               "geo_broad_sd2": ("GPR_AI", False)}.items():
        lp_inst[name] = (geo_inst(full_idx, col=col, onset=onset, ref=ref)[0], list(series))
    for name, (onset, sel) in {"screened": (False, ev["class"].isin(["C", "N"])),
                               "screened-no-hormuz": (False, ev["class"].isin(["C", "N"]) | ev["hormuz"]),
                               "onset-sw-drop-N": (True, evo["class_sw"].eq("N")),
                               "onset-sw-drop-N-no-hormuz": (True, evo["class_sw"].eq("N") | evo["hormuz"]),
                               "onset-sw-screened": (True, evo["class_sw"].isin(["C", "N"])),
                               "onset-sw-screened-no-hormuz": (True, evo["class_sw"].isin(["C", "N"]) | evo["hormuz"]),
                               "onset-no-hormuz": (True, evo["hormuz"])}.items():
        e = evo if onset else ev
        lp_inst[name] = (geo_inst(full_idx, onset=onset, exclude=tuple(e.loc[sel, "d"]), ref=ref)[0], ["NOK - SEK"])
    lp_inst["kanzig"] = (dfa["kanzig_surprise"], list(series))
    lrows = []
    for name, (z, outs) in lp_inst.items():
        for yname in outs:
            yy = series[yname]
            ctrl = pd.DataFrame({**{f"dy_l{l}": yy.diff().shift(l) for l in range(1, 5)},
                                 **{f"db_l{l}": db.shift(l) for l in range(1, 5)}, "lvix_l1": dfa["lvix"].shift(1)})
            lrows.append(F.lp_iv(yy, db, z, ctrl).assign(instrument=name, outcome=yname, threshold=thr))
    pd.concat(lrows, ignore_index=True).to_csv(outdir / f"lp_iv_{thr}.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["instrument", "episodes", "months_nonzero", "F_HAC", "geo_per10_h12", "sup_per10_h12", "gap_h12", "P(gap<0)_h12"]
    print(t[show].round(3).to_string())


if __name__ == "__main__":
    main()
