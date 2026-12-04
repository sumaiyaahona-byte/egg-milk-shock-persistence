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
import subprocess
import sys
import time

# The pipeline, in dependency order. Step 00 is deliberately NOT included: the
# raw files are committed, so a replicator should not need network access.
#
# Each entry is (number, script, description, slow, needs). "needs" lists the
# steps whose output this one reads, which is what lets --skip-slow drop a
# dependent step instead of running it and failing.
STEPS = [
    ("01", "01_clean_data.py", "clean the raw data", False, []),
    ("02", "02_unit_root_tests.py", "unit root tests, Tables 1 and 2", False, ["01"]),
    ("03", "03_summary_and_figure.py", "summary statistics, Table 3, Figure 1", False, ["01"]),
    ("04", "04_seasonality.py", "seasonality treatments, Table 4", False, ["01"]),
    ("05", "05_model_selection.py", "specification search, Table 5", True, ["01"]),
    ("06", "06_estimate_preferred.py", "preferred models and bootstrap, Table 6", True, ["01"]),
    ("07", "07_robustness_psi.py", "persistence by lag order, Figure 2", False, ["01"]),
    ("08", "08_impulse_responses.py", "impulse responses, Figure 3 and Table 7", False, ["06"]),
    ("09", "09_forecast_race.py", "forecast comparison, Table 8", True, ["01"]),
    ("10", "10_appendix.py", "appendix figure and tables", False, ["05", "09"]),
    ("11", "check_paper.py", "cross-check the paper against the output", False,
     ["02", "03", "04", "05", "06", "08", "09", "10"]),
]

HERE = os.path.dirname(os.path.abspath(__file__))


def resolve(steps, start, skip_slow):
    """Choose which steps to run, dropping any whose inputs will not exist.

    Parameters
    ----------
    steps : list of tuple
        The STEPS table.
    start : str
        Step number to start at, for example ``"06"``.
    skip_slow : bool
        Whether to drop the slow steps.

    Returns
    -------
    tuple of (list, list)
        The steps to run, and the (number, reason) pairs that were dropped
        because a step they depend on is not being run.
    """
    chosen = {n for n, _s, _d, slow, _needs in steps
              if n >= start and not (skip_slow and slow)}
    dropped = []
    # Iterate until nothing more falls out, since a dropped step can in turn
    # orphan the step that depends on it.
    changed = True
    while changed:
        changed = False
        for number, _script, _desc, _slow, needs in steps:
            if number not in chosen:
                continue
            # A dependency is satisfied if it is being run now, or if it ran
            # earlier and left its output behind. Steps before --from are
            # assumed to have run already.
            missing = [d for d in needs if d not in chosen and d >= start]
            if missing:
                chosen.discard(number)
                dropped.append((number, f"needs step {', '.join(missing)}"))
                changed = True
    return [s for s in steps if s[0] in chosen], dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole project.")
    parser.add_argument("--skip-slow", action="store_true",
                        help="skip the slow steps and anything that depends on them")
    parser.add_argument("--from", dest="start", default="01",
                        help="start at this step number, for example 06")
    args = parser.parse_args()

    selected, dropped = resolve(STEPS, args.start, args.skip_slow)

    print("=" * 78)
    print("ECON 5371 project: full replication")
    print("=" * 78)
    for number, script, description, slow, _needs in selected:
        print(f"  {number}  {description}{'   [slow]' if slow else ''}")
    for number, reason in sorted(dropped):
        print(f"  {number}  SKIPPED, {reason}")
    if dropped:
        print("\n  Run without --skip-slow to produce everything.")
    print()

    started = time.time()
    for number, script, description, _slow, _needs in selected:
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
