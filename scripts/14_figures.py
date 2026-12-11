from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from irf import historical_decomposition  # noqa: E402

TABLES, FIGS = core.TABLES, core.FIGS
MC_TOL = 0.02                       # largest gap to the baseline run's table accepted as Monte Carlo noise (percent)
HD_DRAWS = 1000                     # as the hd step of 02_baseline_and_robustness.py
HD_TOL = 1.0                        # same for the period changes of the decomposition (log points): 1000 draws,
                                    # 68% bands 3-13 log points wide; on a second machine the largest gap was 0.56
HD_T0 = "2013-12-01"
HD_EARLY = ("2001-10-01", "2013-12-01")   # panel (a) of the two-panel figure: first month of the decomposition to HD_T0
# figure lines: component -> (label, colour, line style); colours are slots 1-3 of the dataviz reference palette
# (all-pairs CVD-safe in light mode), the rest neutral; decomposition_periods.csv is the table view
HD_LINES = {
    "actual": ("Actual change", "#0b0b0b", "-"),
    "supply": ("Supply shocks", "#2a78d6", "-"),
    "geopolitical": ("Geopolitical-risk shocks", "#eb6834", "-"),
    "country shocks": ("Country-specific shocks", "#1baf7a", "-"),
    "other global shocks": ("Other global shocks", "#52514e", ":"),
    "deterministic and initial conditions": ("Deterministic and initial conditions", "#8a8986", "--"),
}
OTHER_GLOBAL = ("global_risk", "aggregate_demand", "oil_specific_demand")
TITLES = {
    "geopolitical": "(a) Geopolitical-risk shock",
    "global_risk": "(b) Global-risk shock",
    "supply": "(c) Oil supply shock (adverse)",
    "aggregate_demand": "(d) Aggregate-demand shock",
    "oil_specific_demand": "(e) Oil-specific demand shock",
}


# forest plot: (group, [(spec, label)]) in plotting order; the baseline is drawn on its own first row
FOREST_ROWS = [
    ("GPR measure", [("gpr_oil", "Oil-related GPR"), ("gpr_oil_threats", "Oil-related GPR, threats"),
                     ("gpr_oil_acts", "Oil-related GPR, acts"), ("gpr_keyword", "Keyword-based GPR"),
                     ("gpr_keyword_threats", "Keyword-based GPR, threats"), ("gpr_nonoil", "Non-oil AI-based GPR"),
                     ("gpr_both", "Broad GPR, then oil-related GPR"),
                     ("gpr_both_reversed", "Oil-related GPR, then broad GPR")]),
    ("Global risk", [("vix_last", "VIX last in the global block"), ("risk_aversion", "Risk aversion in place of the VIX")]),
    ("Prior and errors", [("no_dio_prior", "No dummy-initial-observation prior"), ("random_walk_prior", "Prior mean one on all own lags"),
                          ("hierarchical_lambda", "Hierarchical tightness"), ("lambda_005", "Tightness 0.05"), ("lambda_02", "Tightness 0.2"),
                          ("lambda_05", "Tightness 0.5"), ("lambda_10", "Tightness 1.0"), ("student_t", "Student-t errors"),
                          ("student_t_no_covid", "Student-t errors, no COVID dummies"), ("no_covid_dummies", "No COVID dummies")]),
    ("Lags and transformations", [("lags3", "3 lags"), ("lags12", "12 lags"), ("first_differences", "First differences"),
                                  ("global_growth_rates", "Global block in growth rates")]),
    ("Country block and currencies", [("eur_crosses", "EURNOK and EURSEK"), ("real_rates", "Real effective rates"),
                                      ("interbank_3m", "3-month rate differential"), ("gdp_activity", "GDP activity differential"),
                                      ("fx_only", "Effective rates only"),
                                      ("canada", "CAD in place of NOK, rates only"),
                                      ("australia", "AUD in place of NOK, rates only")]),
    ("Identification", [("kilian_murphy_bound", "Kilian\u2013Murphy elasticity bound")]),
]
FOREST_PANELS = {"geopolitical": "(a) Geopolitical-risk shock", "supply": "(b) Oil supply shock (adverse)"}
FOREST_H = 12


def forest_figure() -> None:
    """The forest plot from the per-specification tables: baseline plus the 32 alternatives at FOREST_H months."""
    rows = [(None, "baseline", "Baseline")]
    for group, specs in FOREST_ROWS:
        rows.append((group, None, None))
        rows += [(None, s, lab) for s, lab in specs]
    assert sum(r[1] is not None for r in rows) == 33, "expected the baseline and 32 alternatives"
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 7.4), sharey=True)
    for ax, (shock, title) in zip(axes, FOREST_PANELS.items()):
        base = None
        for y, (_, s, _) in enumerate(rows):
            if s is None:
                continue
            t = pd.read_csv(TABLES / f"{F.tag(s)}_nok_minus_sek.csv").query("shock == @shock and h == @FOREST_H")
            assert len(t) == 1, (s, shock)
            r = t.iloc[0]
            ax.plot([r["diff_p05"], r["diff_p95"]], [y, y], color="#1f4e79", lw=0.9, alpha=0.55,
                    solid_capstyle="butt")
            ax.plot([r["diff_p16"], r["diff_p84"]], [y, y], color="#1f4e79", lw=3.0, solid_capstyle="butt")
            ax.plot(r["diff_median"], y, "o", ms=4.5, color="#0b0b0b" if s == "baseline" else "white",
                    mec="#0b0b0b", mew=1.0, zorder=3)
            if s == "baseline":
                base = r["diff_median"]
        ax.axvline(0, color="0.35", lw=0.7)
        ax.axvline(base, color="0.55", ls=":", lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(f"Percent after {FOREST_H} months")
        ax.grid(axis="x", color="0.92", lw=0.6)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([g if g else lab for g, _, lab in rows], fontsize=7.5)
    for lab, (g, _, _) in zip(axes[0].get_yticklabels(), rows):
        if g:
            lab.set_fontstyle("italic")
            lab.set_color("0.35")
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.tight_layout()
    for f in (FIGS / "fig_robustness_h12.png", FIGS / "fig_robustness_h12.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)


# dot summary of the same 33 medians (V40, 2026-12-09, Tomas): one row per shock, the baseline as a large dot; the
# vertical scatter only separates the dots (fixed seed). Outlying alternatives are labelled, at fixed heights.
DOTS_SHOCKS = {"supply": ("Oil supply\nshock", "#2a78d6"), "geopolitical": ("Geopolitical-\nrisk shock", "#eb6834")}
DOTS_LABELS = {  # (shock, spec) -> (label, vertical position of the dot, text offset in points, alignment)
    ("supply", "australia"): ("AUD", 0.14, (0, 6), "center"),
    ("supply", "first_differences"): ("First\ndifferences", 0.0, (0, 7), "center"),
    ("supply", "global_growth_rates"): ("Growth\nrates", -0.14, (-3, -7), "left"),
    ("supply", "canada"): ("CAD", 0.0, (0, -7), "center"),
    ("geopolitical", "canada"): ("CAD", 0.0, (0, 7), "center"),
}
DOTS_GREY = "0.3"


def dots_figure() -> None:
    """Dot summary of the forest plot: the 12-month median of NOK - SEK in the baseline and the 32 alternatives."""
    specs = ["baseline"] + [s for _, group in FOREST_ROWS for s, _ in group]
    assert len(specs) == 33, "expected the baseline and 32 alternatives"
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    for y, (shock, (label, colour)) in zip((1, 0), DOTS_SHOCKS.items()):
        med = {}
        for s in specs:
            t = pd.read_csv(TABLES / f"{F.tag(s)}_nok_minus_sek.csv").query("shock == @shock and h == @FOREST_H")
            assert len(t) == 1, (s, shock)
            med[s] = float(t.iloc[0]["diff_median"])
        for s in specs[1:]:
            lab = DOTS_LABELS.get((shock, s))
            yy = y + (lab[1] if lab else rng.uniform(-0.16, 0.16))
            ax.plot(med[s], yy, "o", ms=7.5, mfc="white", mec=colour, mew=1.6, zorder=3)
            if lab:
                text, _, off, ha = lab
                ax.annotate(text, (med[s], yy), xytext=off, textcoords="offset points", ha=ha,
                            va="bottom" if off[1] > 0 else "top", fontsize=8.5, color=DOTS_GREY, linespacing=1.0,
                            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
        ax.plot(med["baseline"], y, "o", ms=15, color=colour, mec="white", mew=1.2, zorder=4)
    ax.axvline(0, color=DOTS_GREY, lw=0.9)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([lab for lab, _ in DOTS_SHOCKS.values()], fontsize=10.5, color=DOTS_GREY)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-1.1, 1.0)
    ax.set_xticks(np.arange(-1.0, 1.01, 0.25))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    ax.tick_params(axis="x", labelsize=9.5, colors=DOTS_GREY)
    ax.set_xlabel(f"Response of NOK relative to SEK after {FOREST_H} months (percent)", fontsize=10, color=DOTS_GREY)
    ax.grid(axis="x", color="0.9", lw=0.7)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(DOTS_GREY)
    ax.tick_params(axis="y", length=0)
    ax.plot([], [], "o", ms=15, color="0.45", mec="white", label="Baseline")
    ax.plot([], [], "o", ms=7.5, mfc="white", mec="0.45", mew=1.6, label="One of the 32 alternatives")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0), handletextpad=0.4,
              columnspacing=2.0)
    fig.tight_layout()
    for f in (FIGS / "fig_robustness_dots_h12.png", FIGS / "fig_robustness_dots_h12.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)


def path_table(spec, out) -> pd.DataFrame:
    irf = out["irf"]
    i_no, i_se = spec.vars.index(spec.no), spec.vars.index(spec.se)
    diff = irf[:, :, i_no, :] - irf[:, :, i_se, :]
    rows = []
    for s, name in enumerate(spec.shocks):
        for h in range(irf.shape[1]):
            x = diff[:, h, s]
            rows.append({"shock": name, "h": h, "diff_median": np.median(x), "diff_p16": np.percentile(x, 16),
                         "diff_p84": np.percentile(x, 84), "diff_p05": np.percentile(x, 5),
                         "diff_p95": np.percentile(x, 95), "P(diff>0)": np.mean(x > 0),
                         "NO_median": np.median(irf[:, h, i_no, s]), "SE_median": np.median(irf[:, h, i_se, s])})
    return pd.DataFrame(rows)


def check(path: pd.DataFrame) -> float:
    """Largest absolute gap to the baseline headline table (rounded to 4 decimals) at h = 0, 3, 6, 12, 24."""
    stored = pd.read_csv(TABLES / "baseline_nok_minus_sek.csv")
    cols = ["diff_median", "diff_p16", "diff_p84", "diff_p05", "diff_p95", "P(diff>0)", "NO_median", "SE_median"]
    m = stored.merge(path, on=["shock", "h"], suffixes=("_stored", ""))
    assert len(m) == len(stored), "horizons missing in the re-run"
    return float(max((m[c] - m[f"{c}_stored"]).abs().max() for c in cols))


def figure(path: pd.DataFrame, shocks) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 8.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, name in zip(axes, shocks):
        x = path.query("shock == @name")
        ax.fill_between(x["h"], x["diff_p05"], x["diff_p95"], color="#1f4e79", alpha=0.15, lw=0, label="90% band")
        ax.fill_between(x["h"], x["diff_p16"], x["diff_p84"], color="#1f4e79", alpha=0.30, lw=0, label="68% band")
        ax.plot(x["h"], x["diff_median"], color="#1f4e79", lw=1.5, label="Posterior median")
        ax.axhline(0, color="0.35", lw=0.7)
        ax.set_title(TITLES[name], loc="left", fontsize=10)
        ax.grid(axis="y", color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[len(shocks) - 2:len(shocks)]:
        ax.set_xlabel("Months after the shock")
    for ax in axes[::2]:
        ax.set_ylabel("Percent")
    axes[0].set_xticks([0, 6, 12, 18, 24])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(handles[::-1], labels[::-1], frameon=False, fontsize=9, loc="center")
    axes[3].xaxis.set_tick_params(labelbottom=True)              # (d) has the legend panel below it
    fig.tight_layout()
    for f in (FIGS / "fig_irf_nok_minus_sek.png", FIGS / "fig_irf_nok_minus_sek.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)


def hd_tables(spec, df, exog, out):
    """Per-draw historical decomposition of NOK - SEK as in F.hd; returns (path, periods). The path holds model
    output only; the actual change comes from actual_since_t0 when the figure is drawn (no data rows in the table)."""
    Y = df[spec.vars].to_numpy()
    i_no, i_se = spec.vars.index("neer_no"), spec.vars.index("neer_se")
    k = len(spec.shocks)
    idx = df.index[spec.p:]
    D = (df["neer_no"] - df["neer_se"]).loc[idx].to_numpy()
    contribs, bases = [], []
    for dr, Bf in out["draws"]:
        base, c = historical_decomposition(dr.A, dr.c, dr.E, Bf, Y, exog)
        cd = c[:, i_no, :] - c[:, i_se, :]
        contribs.append(np.column_stack([cd[:, :k], cd[:, k:].sum(axis=1)]))
        bases.append(base[:, i_no] - base[:, i_se])
    C, Bs = np.array(contribs), np.array(bases)                   # (draws, T-p, k+1), (draws, T-p)
    comp = {nm: C[:, :, j] for j, nm in enumerate(list(spec.shocks) + ["country shocks"])}
    comp["other global shocks"] = sum(comp[s] for s in OTHER_GLOBAL)
    comp["deterministic and initial conditions"] = Bs
    end = core.SAMPLE[1]
    periods = {"2001-10 to 2013-12": ("2001-10-01", "2013-12-01"), f"2013-12 to {end[:7]}": (HD_T0, end),
               "2013-12 to 2016-12": (HD_T0, "2016-12-01"), f"2016-12 to {end[:7]}": ("2016-12-01", end),
               f"2025-12 to {end[:7]}": ("2025-12-01", end),
               "2016-12 to 2025-12": ("2016-12-01", "2025-12-01")}   # V40 R2 (M2): the weak krone after 2016, before the 2026 recovery
    rows = []
    for pname, (t0, t1) in periods.items():
        a, b = idx.get_loc(pd.Timestamp(t0)), idx.get_loc(pd.Timestamp(t1))
        rows.append({"period": pname, "component": "actual change in NOK - SEK", "median": D[b] - D[a]})
        for nm, x in comp.items():
            d = x[:, b] - x[:, a]
            rows.append({"period": pname, "component": nm, "median": np.median(d), "p16": np.percentile(d, 16),
                         "p84": np.percentile(d, 84), "p05": np.percentile(d, 5), "p95": np.percentile(d, 95)})
    def path_from(t0, t1=None):
        a = idx.get_loc(pd.Timestamp(t0))
        b = idx.get_loc(pd.Timestamp(t1)) if t1 else len(idx) - 1
        out_rows = []
        for t in range(a, b + 1):
            for nm, x in comp.items():
                d = x[:, t] - x[:, a]
                out_rows.append({"date": idx[t].strftime("%Y-%m"), "component": nm, "median": np.median(d),
                                 "p16": np.percentile(d, 16), "p84": np.percentile(d, 84),
                                 "p05": np.percentile(d, 5), "p95": np.percentile(d, 95)})
        return pd.DataFrame(out_rows)
    return path_from(HD_T0), pd.DataFrame(rows), path_from(*HD_EARLY)


def actual_since_t0(df: pd.DataFrame, t0: str = HD_T0, t1: str | None = None) -> pd.Series:
    """Observed change in NOK - SEK (log points) since t0 (to t1), from the model data."""
    d = (df["neer_no"] - df["neer_se"]).loc[t0:t1]
    return d - d.iloc[0]


def hd_check(periods: pd.DataFrame) -> float:
    """Largest absolute gap (log points) of the re-run period medians to decomposition_periods.csv."""
    stored = pd.read_csv(TABLES / "decomposition_periods.csv")
    m = stored.merge(periods, on=["period", "component"], suffixes=("_stored", ""))
    assert len(m) == len(stored), "periods or components missing in the re-run"
    return float((m["median"] - m["median_stored"]).abs().max())


def hd_figure(path: pd.DataFrame, path_early: pd.DataFrame, df: pd.DataFrame) -> None:
    """Two panels side by side with a shared y-axis: (a) HD_EARLY, (b) HD_T0 to the sample end; each starts at zero."""
    panels = [(path_early, actual_since_t0(df, *HD_EARLY), "(a) October 2001 to December 2013"),
              (path, actual_since_t0(df), "(b) December 2013 to June 2026")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw={"width_ratios": [146, 151]})
    for ax, (pth, actual, title) in zip(axes, panels):
        for nm, (label, colour, ls) in HD_LINES.items():
            if nm == "actual":
                ax.plot(actual.index, actual.to_numpy(), color=colour, ls=ls, lw=1.8, label=label)
                continue
            x = pth.query("component == @nm")
            dates = pd.to_datetime(x["date"])
            if nm in ("supply", "geopolitical"):                 # 90% bands (68% before 2026-12-01)
                ax.fill_between(dates, x["p05"], x["p95"], color=colour, alpha=0.15, lw=0)
            ax.plot(dates, x["median"], color=colour, ls=ls, lw=1.3, label=label)
        ax.axhline(0, color="0.35", lw=0.7)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="y", color="0.92", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[1].axvline(pd.Timestamp("2016-12-01"), color="0.7", ls=":", lw=0.8)
    axes[0].set_ylabel("Log points since the start of the panel")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for f in (FIGS / "fig_decomposition_two_panel.png", FIGS / "fig_decomposition_two_panel.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)
    hd_figure_single(path, df)
    hd_figure_early(path_early, df)


def hd_figure_early(path_early: pd.DataFrame, df: pd.DataFrame) -> None:
    """Panel (a) on its own, for the appendix (2026-12-03: panel (b) is the main-text figure, so the appendix keeps only
    October 2001 to December 2013; drawn lower than the two-panel figure to save space)."""
    actual = actual_since_t0(df, *HD_EARLY)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for nm, (label, colour, ls) in HD_LINES.items():
        if nm == "actual":
            ax.plot(actual.index, actual.to_numpy(), color=colour, ls=ls, lw=1.8, label=label)
            continue
        x = path_early.query("component == @nm")
        dates = pd.to_datetime(x["date"])
        if nm in ("supply", "geopolitical"):
            ax.fill_between(dates, x["p05"], x["p95"], color=colour, alpha=0.15, lw=0)
        ax.plot(dates, x["median"], color=colour, ls=ls, lw=1.3, label=label)
    ax.axhline(0, color="0.35", lw=0.7)
    ax.set_ylabel("Log points since October 2001")
    ax.grid(axis="y", color="0.92", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for f in (FIGS / "fig_decomposition_2001.png", FIGS / "fig_decomposition_2001.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)


def hd_figure_single(path: pd.DataFrame, df: pd.DataFrame) -> None:
    """Panel (b) on its own, for the main text (2026-12-02: the two-panel figure moves to the appendix)."""
    actual = actual_since_t0(df)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for nm, (label, colour, ls) in HD_LINES.items():
        if nm == "actual":
            ax.plot(actual.index, actual.to_numpy(), color=colour, ls=ls, lw=1.8, label=label)
            continue
        x = path.query("component == @nm")
        dates = pd.to_datetime(x["date"])
        if nm in ("supply", "geopolitical"):
            ax.fill_between(dates, x["p05"], x["p95"], color=colour, alpha=0.15, lw=0)
        ax.plot(dates, x["median"], color=colour, ls=ls, lw=1.3, label=label)
    ax.axhline(0, color="0.35", lw=0.7)
    ax.axvline(pd.Timestamp("2016-12-01"), color="0.7", ls=":", lw=0.8)
    ax.set_ylabel("Log points since December 2013")
    ax.grid(axis="y", color="0.92", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for f in (FIGS / "fig_decomposition_since_2013.png", FIGS / "fig_decomposition_since_2013.pdf"):
        fig.savefig(f, dpi=200)
    plt.close(fig)


def main_hd(spec, a):
    if a.plot_only:
        df, _ = core.load(spec)
        hd_figure(pd.read_csv(TABLES / "decomposition_path.csv"), pd.read_csv(TABLES / "decomposition_path_2001.csv"), df)
        print("redrew fig_decomposition_two_panel.png/.pdf from decomposition_path.csv and decomposition_path_2001.csv", flush=True)
        return
    df, exog, info, out = core.estimate(spec, n_draws=HD_DRAWS, keep_draws=True)
    stored_ml = float(pd.read_csv(TABLES / "baseline_run_info.csv", index_col=0).loc["log_ml", "value"])
    assert abs(info["log_ml"] - stored_ml) < 1e-6, f"log ML {info['log_ml']} vs stored {stored_ml}: data or prior differ"
    path, periods, path_early = hd_tables(spec, df, exog, out)
    path.round(3).to_csv(TABLES / "decomposition_path.csv", index=False)
    path_early.round(3).to_csv(TABLES / "decomposition_path_2001.csv", index=False)
    periods.round(3).to_csv(TABLES / "decomposition_periods_figure_run.csv", index=False)
    # the column 2016M12 to 2025M12 of Table 6.7 on its own (V40)
    periods[periods["period"] == "2016-12 to 2025-12"].round(3).to_csv(
        TABLES / "decomposition_periods_2016m12_2025m12.csv", index=False)
    gap = hd_check(periods)
    print(f"hd re-run: {info['accepted']} draws, explosive share {info['explosive_share']:.4f}; "
          f"largest gap to the stored period table {gap:.3f} log points", flush=True)
    if gap > HD_TOL and not a.force:
        sys.exit("re-run differs from decomposition_periods.csv by more than Monte Carlo noise; no figure written")
    hd_figure(path, path_early, df)
    print("wrote decomposition_path.csv, decomposition_path_2001.csv, decomposition_periods_figure_run.csv, "
          "decomposition_periods_2016m12_2025m12.csv, fig_decomposition_two_panel.png/.pdf", flush=True)


def main():
    ap = argparse.ArgumentParser()
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--hd", action="store_true")
    kind.add_argument("--forest", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--force", action="store_true")
    g.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.forest:
        forest_figure()
        dots_figure()
        print("wrote fig_robustness_h12.png/.pdf and fig_robustness_dots_h12.png/.pdf from the stored per-spec tables",
              flush=True)
        return
    spec, _ = F.baseline_spec()
    if a.hd:
        main_hd(spec, a)
        return
    if a.plot_only:
        figure(pd.read_csv(TABLES / "baseline_irf_path.csv"), spec.shocks)
        print("redrew fig_irf_nok_minus_sek.png/.pdf from baseline_irf_path.csv", flush=True)
        return
    df, exog, info, out = core.estimate(spec, n_draws=F.N_BASE)
    assert len(df) == 303 and df.index[0] == pd.Timestamp("2001-04-01"), (len(df), df.index[0])
    stored_ml = float(pd.read_csv(TABLES / "baseline_run_info.csv", index_col=0).loc["log_ml", "value"])
    assert abs(info["log_ml"] - stored_ml) < 1e-6, f"log ML {info['log_ml']} vs stored {stored_ml}: data or prior differ"
    path = path_table(spec, out)
    path.round(4).to_csv(TABLES / "baseline_irf_path.csv", index=False)
    gap = check(path)
    print(f"re-run: {info['accepted']} draws, explosive share {info['explosive_share']:.4f}; "
          f"largest gap to the stored table {gap:.5f}", flush=True)
    if gap > MC_TOL and not a.force:
        sys.exit("re-run differs from baseline_nok_minus_sek.csv by more than Monte Carlo noise; no figure written")
    figure(path, spec.shocks)
    print("wrote baseline_irf_path.csv, fig_irf_nok_minus_sek.png/.pdf", flush=True)


if __name__ == "__main__":
    main()
