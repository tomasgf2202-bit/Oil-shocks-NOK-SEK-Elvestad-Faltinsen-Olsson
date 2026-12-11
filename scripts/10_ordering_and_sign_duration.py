from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402

N = 5000


def variants(B):
    act = ("worldip_g",)
    return [
        replace(B, name="vix_first", desc="VIX first, then broad AI-GPR",
                g_vars=("lvix", "gpr_ai", "oil_prod", "worldip_g", "rbrent"),
                chol_names=("global_risk", "geopolitical")),
        replace(B, name="signs_12m", desc="sign table held 0-11 months (Peersman-Van Robays), activity weak",
                sign_h=11, weak=act),
    ]


def main():
    B, _ = F.baseline_spec()
    rows = []
    for spec in variants(B):
        df, exog, info, out = core.estimate(spec, n_draws=N)
        table = core.headline(spec, df, info, out)
        row = core.summary_row(spec, info, table)
        keep = ["T", "explosive_share", "draws_tried", "sign_h_rejected_reduced_form",
                "geopolitical_h12", "geopolitical_h12_P>0", "geopolitical_h24", "geopolitical_h24_P>0",
                "supply_h3", "supply_h3_P>0", "supply_h12", "supply_h12_P>0",
                "aggregate_demand_h12", "aggregate_demand_h12_P>0",
                "oil_specific_demand_h12", "oil_specific_demand_h12_P>0",
                "global_risk_h12", "global_risk_h12_P>0"]
        rows.append({"spec": spec.name, "desc": spec.desc} | {k: row.get(k) for k in keep}
                    | {"accepted": info["accepted"]})
        r = rows[-1]
        print(f"{spec.name:22s} acc {r['accepted']}/{r['draws_tried']}  "
              f"geo12 {r['geopolitical_h12']:+.2f} (P {r['geopolitical_h12_P>0']:.3f})  "
              f"geo24 {r['geopolitical_h24']:+.2f} (P {r['geopolitical_h24_P>0']:.3f})  "
              f"sup12 {r['supply_h12']:+.2f} (P {r['supply_h12_P>0']:.3f})", flush=True)
    pd.DataFrame(rows).round(4).to_csv(core.TABLES / "ordering_and_sign_duration.csv", index=False)


if __name__ == "__main__":
    main()
