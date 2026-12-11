from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from bvar import BlockBVAR  # noqa: E402
from bvar_full import FullBVAR  # noqa: E402

TABLES = core.TABLES
DUMMY = "2026-03-01"
VERSIONS = {"no dummy": ("", F.N_BASE), "dummy 2026-03": ("_march2026_dummy", F.N_ALT)}
LAM_EQUAL = (0.05, 0.1, 0.2)
PHI_GRID = (0.5, 1, 2, 5, 10, 50)          # as core._persistence_grid
SUMMARY = ["geopolitical", "supply", "global_risk"]
LAM_CONTROL = "no block, lambda 0.1"
INFO = ["spec", "T", "lambda_g", "lambda_d", "dio_phi", "log_ml", "explosive_share", "draws_tried", "accepted",
        "LB12_p_NO", "LB12_p_SE", "kanzig_corr_median"]


def run(spec, n_draws, block: bool):
    df, _, info, out = core.estimate(replace(spec, block_exog=block), n_draws=n_draws)
    table = core.headline(spec, df, info, out)
    return info, table


def check_reference(version, spec, info, table):
    """Largest gap between the re-estimated block reference and the baseline run of that version."""
    if version == "no dummy":
        stored_ml = float(pd.read_csv(TABLES / "baseline_run_info.csv", index_col=0).loc["log_ml", "value"])
        assert abs(info["log_ml"] - stored_ml) < 1e-6, f"log ML {info['log_ml']} vs stored {stored_ml}"
        stored = pd.read_csv(TABLES / "baseline_nok_minus_sek.csv")
        cols = [c for c in stored.columns if c not in ("shock", "h")]
        m = stored.merge(table.round(4), on=["shock", "h"], suffixes=("_stored", ""))
        assert len(m) == len(stored), "rows missing in the re-run"
        return float(max((m[c] - m[f"{c}_stored"]).abs().max() for c in cols))
    stored = pd.read_csv(TABLES / "march2026_dummy.csv").set_index("spec").loc["march2026_dummy"]
    row = core.summary_row(spec, info, table)
    cols = [c for c in stored.index if c not in ("desc", "T") and c in row and pd.notna(stored[c])]
    return float(max(abs(round(float(row[c]), 4) - float(stored[c])) for c in cols))


def log_ml_rows(version, spec, info_block, info_nbx):
    """Log ML of both models at their own (lambda, phi), both by ML, and at equal lambda with phi by ML."""
    df, exog = core.load(spec)
    g, d = df[list(spec.g_vars)].to_numpy(), df[list(spec.d_vars)].to_numpy()
    rows = [{"version": version, "lambda": "own (by ML)",
             "block_lambda": f"{info_block['lambda_g']}/{info_block['lambda_d']}", "block_phi": info_block["dio_phi"],
             "block_log_ml": info_block["log_ml"], "no_block_lambda": f"{info_nbx['lambda_g']}",
             "no_block_phi": info_nbx["dio_phi"], "no_block_log_ml": info_nbx["log_ml"]}]
    for lam in LAM_EQUAL:
        blk = {phi: BlockBVAR(g, d, spec.p, lam, lam, exog=exog, delta=spec.delta, dio=phi).log_ml for phi in PHI_GRID}
        full = {phi: FullBVAR(g, d, spec.p, lam, exog=exog, delta=spec.delta, dio=phi).log_ml for phi in PHI_GRID}
        pb, pf = max(blk, key=blk.get), max(full, key=full.get)
        rows.append({"version": version, "lambda": f"equal {lam}", "block_lambda": f"{lam}/{lam}", "block_phi": pb,
                     "block_log_ml": blk[pb], "no_block_lambda": f"{lam}", "no_block_phi": pf,
                     "no_block_log_ml": full[pf]})
    t = pd.DataFrame(rows)
    t["block_minus_no_block"] = t["block_log_ml"] - t["no_block_log_ml"]
    return t


def main():
    t0 = time.time()
    B, _ = F.baseline_spec()
    runs, compare, ml = [], [], []
    for version, (suffix, n) in VERSIONS.items():
        dum = "; impulse dummy 2026-03" if suffix else ""
        models = [  # (label, spec, block exogeneity, file tag of the headline table)
            ("block", replace(B, name="baseline_reference" + suffix, desc="baseline, block exogeneity (reference)" + dum), True, None),
            ("no block", replace(B, name="no_block_exogeneity" + suffix, desc="baseline without block exogeneity on the lags" + dum),
             False, "no_block_exogeneity"),
            # control: the prior rule picks a tighter lambda without block exogeneity (0.05 vs 0.1); fixing it at
            # the block model's 0.1 (phi still by ML) separates the lag restriction from the prior tightness
            (LAM_CONTROL, replace(B, name="no_block_exogeneity_lambda_01" + suffix, lam=(0.1, 0.1),
                                  desc="baseline without block exogeneity, lambda fixed at 0.1" + dum), False, "no_block_exogeneity_lambda_01"),
        ]
        models = [(m, replace(s, dummies=(DUMMY,) if suffix else ()), b, t) for m, s, b, t in models]
        infos = {}
        for model, spec, block, tag in models:
            info, table = run(spec, n, block)
            infos[model] = info
            gap = check_reference(version, spec, info, table) if block else np.nan
            runs.append({"version": version, "model": model} | {k: info.get(k) for k in INFO}
                        | {"gap_to_stored": gap})
            compare.append(table.assign(version=version, model=model))
            if tag:
                table.round(4).to_csv(TABLES / f"{tag}{suffix.replace('-', '_')}_nok_minus_sek.csv", index=False)
            msg = f"  gap to stored {gap:.5f}" if block else ""
            print(f"[{(time.time() - t0) / 60:5.1f} min] {version:13s} {model:22s} lambda {info['lambda_g']}/"
                  f"{info['lambda_d']} phi {info.get('dio_phi')} log ML {info['log_ml']:.2f} explosive "
                  f"{info['explosive_share']:.3f} ({info['accepted']} of {info['draws_tried']}){msg}", flush=True)
        ml.append(log_ml_rows(version, models[0][1], infos["block"], infos["no block"]))

    runs = pd.DataFrame(runs)
    runs.to_csv(TABLES / "no_block_exogeneity_run_info.csv", index=False)
    comp = pd.concat(compare)
    comp = comp[["version", "model", "shock", "h"] + [c for c in comp.columns
                                                       if c not in ("version", "model", "shock", "h")]]
    comp.round(4).to_csv(TABLES / "no_block_exogeneity_compare.csv", index=False)
    ml = pd.concat(ml)
    ml.round(3).to_csv(TABLES / "no_block_exogeneity_log_ml.csv", index=False)

    print("\nlog ML (block minus no block):")
    print(ml.round(2).to_string(index=False))
    show = comp[comp.shock.isin(SUMMARY) & comp.h.isin([0, 3, 12, 24])]
    wide = show.pivot_table(index=["version", "shock", "h"], columns="model",
                            values=["diff_median", "diff_p05", "diff_p95", "P(diff>0)"])
    print("\nNOK - SEK, median [90% band] P(D > 0):")
    for (version, shock, h), r in wide.iterrows():
        cells = [f"{m}: {r[('diff_median', m)]:+.2f} [{r[('diff_p05', m)]:+.2f}, {r[('diff_p95', m)]:+.2f}] "
                 f"P {r[('P(diff>0)', m)]:.3f}" for m in ("block", "no block", LAM_CONTROL)]
        print(f"  {version:13s} {shock:13s} h {h:2d}   " + "   ".join(cells))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


def add_r():
    """Append the bsvarSIGNs rows (the R check, stable draws, no dummy) to no_block_exogeneity_compare.csv.
    Reads bsvarsigns.csv from output/tables if the R check was run, otherwise from results/tables."""
    comp = pd.read_csv(TABLES / "no_block_exogeneity_compare.csv")
    comp = comp[comp.model != "R bsvarSIGNs"]
    r = pd.read_csv(next(d / "bsvarsigns.csv" for d in (core.TABLES, core.RESULTS_TABLES) if (d / "bsvarsigns.csv").exists())).query("draws == 'stable'")
    r = r.drop(columns="draws").rename(columns={"P_diff_gt0": "P(diff>0)"})
    r = r.assign(version="no dummy", model="R bsvarSIGNs")[comp.columns]
    pd.concat([comp, r]).round(4).to_csv(TABLES / "no_block_exogeneity_compare.csv", index=False)
    show = pd.concat([comp, r]).query("version == 'no dummy' and shock in @SUMMARY and h in [0, 3, 12, 24]")
    print(show.pivot_table(index=["shock", "h"], columns="model", values="diff_median").round(2).to_string())


if __name__ == "__main__":
    add_r() if "--add-r" in sys.argv[1:] else main()
