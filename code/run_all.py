"""
run_all.py
================================================================================
PURPOSE
    Run the whole project from the raw data to every table and figure in the
    paper, in the right order. This is the one command a replicator needs.

INPUTS
    data/raw/*.csv

OUTPUTS
    Everything in data/clean/, output/tables/ and output/figures/.

RUN TIME
    Roughly 30 to 45 minutes end to end. The three slow steps are the
    specification search (05), the bootstrap (06) and the rolling origin
    forecast comparison (09).

USAGE
    python code/run_all.py                 run every step
    python code/run_all.py --skip-slow     skip steps 05, 06 and 09
    python code/run_all.py --from 06       start at step 06
================================================================================
"""

import argparse
import os
import runpy
import subprocess
import sys
import time

# The pipeline, in dependency order. Step 00 is deliberately NOT included: the
# raw files are committed, so a replicator should not need network access.
STEPS = [
    ("01", "01_clean_data.py", "clean the raw data", False),
    ("02", "02_unit_root_tests.py", "unit root tests, Tables 1 and 2", False),
    ("03", "03_summary_and_figure.py", "summary statistics, Table 3, Figure 1", False),
    ("04", "04_seasonality.py", "seasonality treatments, Table 4", False),
    ("05", "05_model_selection.py", "specification search, Table 5", True),
    ("06", "06_estimate_preferred.py", "preferred models and bootstrap, Table 6", True),
    ("07", "07_robustness_psi.py", "persistence by lag order, Figure 2", False),
    ("08", "08_impulse_responses.py", "impulse responses, Figure 3 and Table 7", False),
    ("09", "09_forecast_race.py", "forecast comparison, Table 8", True),
    ("10", "10_appendix.py", "appendix figure and tables", False),
    ("11", "check_paper.py", "cross-check the paper against the output", False),
]

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole project.")
    parser.add_argument("--skip-slow", action="store_true",
                        help="skip steps 05, 06 and 09")
    parser.add_argument("--from", dest="start", default="01",
                        help="start at this step number, for example 06")
    args = parser.parse_args()

    selected = [s for s in STEPS if s[0] >= args.start]
    if args.skip_slow:
        selected = [s for s in selected if not s[3]]

    print("=" * 78)
    print("ECON 5371 project: full replication")
    print("=" * 78)
    for number, script, description, slow in selected:
        print(f"  {number}  {description}{'   [slow]' if slow else ''}")
    print()

    started = time.time()
    for number, script, description, _slow in selected:
        print("\n" + "#" * 78)
        print(f"# STEP {number}: {script}")
        print("#" * 78, flush=True)
        step_start = time.time()
        # Each step runs in a subprocess so that one failure stops the pipeline
        # with a clear message instead of leaving a half finished state behind.
        result = subprocess.run([sys.executable, os.path.join(HERE, script)])
        if result.returncode != 0:
            print(f"\n  STEP {number} FAILED with exit code {result.returncode}.")
            print("  The pipeline stopped here. Fix the error and rerun with")
            print(f"  `python code/run_all.py --from {number}`.")
            sys.exit(result.returncode)
        print(f"\n  step {number} finished in "
              f"{(time.time() - step_start) / 60:.1f} minutes")

    print("\n" + "=" * 78)
    print(f"All steps completed in {(time.time() - started) / 60:.1f} minutes.")
    print("Tables are in output/tables/ and figures are in output/figures/.")
    print("=" * 78)


if __name__ == "__main__":
    main()
