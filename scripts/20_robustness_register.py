from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import TABLES, step  # noqa: E402
F = step("02_baseline_and_robustness")
FIG = step("14_figures")

SHOCKS = {"geopolitical": "geopolitical risk", "global_risk": "global risk", "supply": "oil supply (adverse)",
          "aggregate_demand": "aggregate demand", "oil_specific_demand": "oil-specific demand",
          "geo_oil": "oil-related geopolitical risk"}
COLUMNS = ["group", "specification", "spec_id", "shock", "horizon_months", "median", "p05", "p16", "p84", "p95",
           "prob_positive", "posterior_draws"]


def main() -> None:
    rows = [("Baseline", "baseline", "Baseline")]
    rows += [(group, s, label) for group, specs in FIG.FOREST_ROWS for s, label in specs]
    assert len(rows) == 33, f"expected the baseline and 32 alternatives, got {len(rows)}"
    summary = pd.read_csv(TABLES / "model_summary.csv").set_index("spec")
    out = []
    for group, s, label in rows:
        t = pd.read_csv(TABLES / f"{F.tag(s)}_nok_minus_sek.csv")
        # the shocks differ by specification: the two-index alternatives add an oil-related GPR shock, and with the VIX
        # last the global-risk shock is not identified; the thesis reports the geopolitical-risk and supply shocks
        assert {"geopolitical", "supply"} <= set(t["shock"]) <= set(SHOCKS), (s, sorted(set(t["shock"])))
        draws = int(summary.loc[s, "accepted"]) if s in summary.index else ""
        for shock, name in SHOCKS.items():
            for _, r in t[t["shock"] == shock].sort_values("h").iterrows():
                out.append({"group": group, "specification": label, "spec_id": s, "shock": name,
                            "horizon_months": int(r["h"]), "median": r["diff_median"], "p05": r["diff_p05"],
                            "p16": r["diff_p16"], "p84": r["diff_p84"], "p95": r["diff_p95"],
                            "prob_positive": r["P(diff>0)"], "posterior_draws": draws})
    df = pd.DataFrame(out, columns=COLUMNS)
    df.to_csv(TABLES / "robustness_register.csv", index=False)
    print(f"wrote robustness_register.csv: {df['spec_id'].nunique()} specifications, {len(df)} rows "
          f"(response of NOK relative to SEK in percent to a one-standard-deviation shock)", flush=True)


if __name__ == "__main__":
    main()
