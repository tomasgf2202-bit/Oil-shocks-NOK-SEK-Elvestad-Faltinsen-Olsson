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
START, END = core.SAMPLE
# name: (description, sample, impulse-dummy months)
CHECKS = {
    "baseline": ("baseline: 2001-04 to 2026-06, Swedish manufacturing IP (C)", (START, END), ()),
    "march2026_dummy": ("impulse dummy for 2026-03", (START, END), ("2026-03-01",)),
}


def check_spec(B, name):
    """The baseline B changed as check `name` of CHECKS says."""
    desc, sample, dummies = CHECKS[name]
    return replace(B, name=name, desc=desc, sample=sample, dummies=dummies)


def main():
    B, _ = F.baseline_spec()
    rows = []
    for name, (desc, _, _) in CHECKS.items():
        spec = check_spec(B, name)
        df, exog, info, out = core.estimate(spec, n_draws=N)
        table = core.headline(spec, df, info, out)
        row = core.summary_row(spec, info, table)
        rows.append({k: row.get(k) for k in ["spec", "desc", "T", "explosive_share",
                                              "geopolitical_h12", "geopolitical_h12_P>0",
                                              "geopolitical_h24", "geopolitical_h24_P>0",
                                              "supply_h0", "supply_h0_P>0", "supply_h12", "supply_h12_P>0",
                                              "supply_h24", "supply_h24_P>0"]} | {"spec": name, "desc": desc})
        r = rows[-1]
        print(f"{name:16s} T {r['T']}  geo12 {r['geopolitical_h12']:+.2f} (P {r['geopolitical_h12_P>0']:.3f})  "
              f"geo24 {r['geopolitical_h24']:+.2f} (P {r['geopolitical_h24_P>0']:.3f})  "
              f"sup12 {r['supply_h12']:+.2f} (P {r['supply_h12_P>0']:.3f})", flush=True)
    pd.DataFrame(rows).round(4).to_csv(core.TABLES / "march2026_dummy.csv", index=False)


if __name__ == "__main__":
    main()
