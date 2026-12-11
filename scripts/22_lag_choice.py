import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import TABLES, step  # noqa: E402
F = step("02_baseline_and_robustness")
import core  # noqa: E402
from bvar import BlockBVAR  # noqa: E402

PMAX = 12
B, _ = F.baseline_spec()
print("baseline:", B.p, B.delta_stat, B.dio, B.stationary[:3])
df, exog = core.load(B)
g_all, d_all = df[list(B.g_vars)].to_numpy(), df[list(B.d_vars)].to_numpy()
rows = []
for version in ("common", "native"):
    for p in range(1, PMAX + 1):
        cut = PMAX - p if version == "common" else 0
        g, d, ex = g_all[cut:], d_all[cut:], exog[cut:]
        S = replace(B, p=p)
        lam = core._lambda(S, g, d, ex)
        soc, phi = core._persistence_grid(S, g, d, ex, lam)
        m = BlockBVAR(g, d, p, *lam, exog=ex, delta=S.delta, soc=soc, dio=phi)
        rows.append({"version": version, "p": p, "eff_start": df.index[cut + p].strftime("%Y-%m"),
                     "T_eff": len(g) - p, "lambda_g": lam[0], "lambda_d": lam[1], "dio_phi": phi,
                     "log_ml": m.log_ml, "log_ml_global": m.post_g.log_ml, "log_ml_country": m.post_d.log_ml})
        print(rows[-1], flush=True)
t = pd.DataFrame(rows)
for v in ("common", "native"):
    s = t["version"] == v
    t.loc[s, "vs_p6"] = t.loc[s, "log_ml"] - t.loc[s & (t["p"] == 6), "log_ml"].iloc[0]
    t.loc[s, "vs_best"] = t.loc[s, "log_ml"] - t.loc[s, "log_ml"].max()
out = TABLES / "lag_ml.csv"
t.round(3).to_csv(out, index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string())
