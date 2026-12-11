"""Run the whole analysis in order: build the panel, estimate every model, write every table and figure.

    python run_all.py                    steps 01-16 and 19-22, outputs to output/ (about 50 minutes)
    python run_all.py --validation       also step 17: the validation on simulated data and two published benchmarks
    python run_all.py --list             show the steps
    python run_all.py --from 09_explosive_draws    resume at a step (it reads the earlier steps' outputs)
    python run_all.py --to-results       write to results/ instead of output/ (replaces the stored results)

Then compare the outputs with the stored results:  python compare_results.py

Each step runs as its own process. The R cross-check is not included; see README.md.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01_build_panel", []),
    ("02_baseline_and_robustness", []),
    ("03_data_description", []),
    ("04_march_2026_dummy", []),
    ("05_h1b_gap", []),
    ("06_h2b_news_screened", []),
    ("07_h2b_screened_extensions", []),
    ("08_geopolitical_event_check", []),
    ("09_explosive_draws", []),
    ("10_ordering_and_sign_duration", []),
    ("11_rotation_sampler_check", ["--direct"]),
    ("12_no_block_exogeneity", []),
    ("12_no_block_exogeneity", ["--add-r"]),     # adds the stored R results to the comparison table
    ("13_additional_results", []),
    ("14_figures", []),
    ("14_figures", ["--hd"]),
    ("14_figures", ["--forest"]),
    ("15_derived_numbers", []),                 # arithmetic on the tables above, no estimation
    ("16_narrative_checks", []),                # the thesis's supplementary file of news checks, no estimation
    ("19_further_checks", []),                  # V11 checks: gas, prior-robust bounds, split with a common prior, H2b bands, M0 per s.d.
    ("20_robustness_register", []),             # the supplementary file robustness-register.csv, no estimation
    ("21_h2b_threshold_window", []),            # Appendix D (Table D.1): the instrument with the flag threshold over 2001-2026
    ("22_lag_choice", []),                      # Section 5.1.2: log marginal likelihood at 1 to 12 lags
]
VALIDATION = [("17_validation", []), ("17_validation", ["--real"])]


def label(script, args):
    return " ".join([script, *args])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", action="store_true", help="also run scripts/17_validation.py")
    ap.add_argument("--from", dest="start", metavar="STEP", help="start at this step (script name without .py)")
    ap.add_argument("--to-results", action="store_true", help="write to results/ instead of output/")
    ap.add_argument("--list", action="store_true", help="list the steps and stop")
    a = ap.parse_args()

    steps = STEPS + (VALIDATION if a.validation else [])
    if a.start:
        names = [s for s, _ in steps]
        if a.start not in names:
            ap.error(f"--from {a.start}: no such step")
        steps = steps[names.index(a.start):]
    if a.list:
        for i, (script, args) in enumerate(steps, 1):
            print(f"{i:2d}  {label(script, args)}")
        return 0

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")          # draw to files only, no window
    if a.to_results:
        env["OUTPUT_DIR"] = str(ROOT / "results")
    print(f"{len(steps)} steps", flush=True)
    t_all, times = time.time(), []
    for i, (script, args) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {label(script, args)}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), *args], cwd=ROOT, env=env).returncode
        times.append((label(script, args), time.time() - t0))
        if rc != 0:
            print(f"\nstopped: {label(script, args)} exited with code {rc}", flush=True)
            return rc
    print(f"\nall {len(steps)} steps done in {(time.time() - t_all) / 60:.1f} min:")
    for name, sec in times:
        print(f"  {sec / 60:6.1f} min  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
