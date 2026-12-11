from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _setting(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name and not line.lstrip().startswith("#"):
                return value.strip().strip('"').strip("'")
    return None


DATA = Path(_setting("DATA_DIR") or ROOT / "data")
RAW = DATA / "raw"
INPUTS = ROOT / "data" / "inputs"                  # always the package's own inputs
PROCESSED = DATA / "processed"
PROCESSED_RESTRICTED = PROCESSED / "restricted"   # model input derived from the LSEG swaps (never distributed)
RESTRICTED = Path(_setting("RESTRICTED_DIR") or DATA / "restricted")

RESULTS = ROOT / "results"
RESULTS_TABLES, RESULTS_FIGS = RESULTS / "tables", RESULTS / "figures"
OUTPUT = Path(_setting("OUTPUT_DIR") or ROOT / "output")
TABLES, FIGS = OUTPUT / "tables", OUTPUT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def step(name: str):
    """Import a numbered script from scripts/ by its file name, e.g. step("02_baseline_and_robustness"), to use
    its specifications and functions. Its main part does not run."""
    import importlib.util
    import sys
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    for label, path in [("data", DATA), ("restricted", RESTRICTED), ("results", RESULTS), ("output", OUTPUT)]:
        print(f"{label:11s} {path}  ({'found' if path.exists() else 'missing'})")
