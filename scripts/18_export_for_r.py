from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
import core as M  # noqa: E402
from config import PROCESSED_RESTRICTED  # noqa: E402

SPEC = replace(M.BASE, name="baseline_export", g_vars=("gpr_ai", "lvix", "oil_prod", "worldip_g", "rbrent"))


def main():
    PROCESSED_RESTRICTED.mkdir(parents=True, exist_ok=True)
    df, exog = M.load(SPEC)
    x = df[SPEC.vars].copy()
    ex = pd.DataFrame(exog, index=df.index,
                      columns=[f"m{m}" for m in range(2, 13)] + [f"covid{j}" for j in range(exog.shape[1] - 11)])
    out = PROCESSED_RESTRICTED / "bsvarsigns_input.csv"
    x.join(ex).rename_axis("month").to_csv(out)
    print(f"{len(x)} months, {x.index[0]:%Y-%m} to {x.index[-1]:%Y-%m}, {len(SPEC.vars)} variables, "
          f"{ex.shape[1]} exogenous -> {out}")


if __name__ == "__main__":
    main()
