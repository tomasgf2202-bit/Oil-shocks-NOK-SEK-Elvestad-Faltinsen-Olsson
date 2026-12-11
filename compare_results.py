"""Compare a run's tables (output/tables) with the stored results (results/tables).

    python compare_results.py                 every table that is in both folders
    python compare_results.py --tol 0.02      allow numeric gaps up to 0.02 (Monte Carlo noise on another machine)

A table matches if it has the same rows and columns, every number is equal (within --tol) and every text cell
is equal. Draws from the posterior depend on the machine's floating-point details, so on another computer the
tables built from draws may differ by Monte Carlo noise (about 0.02 in response medians, about 1 log point in
the decomposition), while the data tables and marginal likelihoods must match exactly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))
from config import RESULTS_TABLES, TABLES  # noqa: E402


def compare(new: Path, old: Path, tol: float) -> tuple[str, float]:
    a, b = pd.read_csv(new), pd.read_csv(old)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return "different shape or columns", np.nan
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    gap = 0.0
    for c in num:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return f"missing values differ in {c}", np.nan
        if (~np.isnan(x)).any():
            gap = max(gap, float(np.nanmax(np.abs(x - y))))
    text = [c for c in a.columns if c not in num]
    if any((a[c].astype(str) != b[c].astype(str)).any() for c in text):
        return "text cells differ", gap
    return ("identical" if gap == 0 else "within tolerance" if gap <= tol else "numbers differ"), gap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    if TABLES.resolve() == RESULTS_TABLES.resolve():
        sys.exit("the output folder is the results folder; nothing to compare")
    names = sorted(p.name for p in TABLES.glob("*.csv") if (RESULTS_TABLES / p.name).exists())
    missing = sorted(p.name for p in RESULTS_TABLES.glob("*.csv") if not (TABLES / p.name).exists())
    counts: dict[str, int] = {}
    for n in names:
        status, gap = compare(TABLES / n, RESULTS_TABLES / n, a.tol)
        counts[status] = counts.get(status, 0) + 1
        if status != "identical":
            print(f"{status:28s} {gap:10.5f}  {n}")
    print(f"\n{len(names)} tables compared: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if missing:
        print(f"{len(missing)} stored tables not in this run's output (steps not run?): {', '.join(missing[:8])}"
              + (" ..." if len(missing) > 8 else ""))
    return 0 if set(counts) <= {"identical", "within tolerance"} else 1


if __name__ == "__main__":
    sys.exit(main())
