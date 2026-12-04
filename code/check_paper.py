"""
check_paper.py
================================================================================
PURPOSE
    Verify that every number in the paper actually comes from the pipeline.
    Reads each table in output/tables/ and asserts that the matching value,
    formatted to the same number of decimals the paper uses, appears somewhere
    in the LaTeX source. It is a guard against the most common failure in a
    replication package: the code is updated but the write up is not.

    This does not check that a number is in the RIGHT place in the paper, only
    that it is present. That is enough to catch stale values, which is what it
    is for.

INPUTS
    paper/egg_milk_shock_persistence.tex
    output/tables/table1..8 .csv

OUTPUTS
    Console report. Exit code 1 if any value is missing.

USAGE
    python code/check_paper.py        (run after code/run_all.py)
================================================================================
"""

import re, sys, pandas as pd, os
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
tex = open(os.path.join(ROOT, "paper", "egg_milk_shock_persistence.tex")).read()
# strip comments
tex = "\n".join(l for l in tex.split("\n") if not l.lstrip().startswith("%"))

def present(value, nd=3):
    """Is this number, formatted to nd decimals, anywhere in the tex?"""
    s = f"{abs(value):.{nd}f}"
    return s in tex

problems, checked = [], 0
T = os.path.join(ROOT, "output", "tables")

def check(name, series, label, nd=3):
    global checked
    for v in series:
        checked_val = float(v)
        if not present(checked_val, nd):
            problems.append(f"{label}: {checked_val:.{nd}f} not found in paper")
        globals()['checked'] = globals().get('checked', 0)
    return

# Table 1 and 2: statistics
t1 = pd.read_csv(f"{T}/table1_unit_root.csv")
for _, r in t1.iterrows():
    for col, nd in (("ADF statistic", 3), ("KPSS statistic", 3)):
        v = float(r[col])
        if not present(v, 3):
            problems.append(f"T1 {r['Series']}/{r['Transformation']}/{r['Deterministic terms']} {col}={v:.3f}")
        checked += 1

t2 = pd.read_csv(f"{T}/table2_ur_robust.csv")
for _, r in t2.iterrows():
    for col in ("Eggs statistic", "Milk statistic", "Eggs p", "Milk p"):
        v = float(r[col])
        if not present(v, 3):
            problems.append(f"T2 {r['Test']}/{r['Deterministic terms']} {col}={v:.3f}")
        checked += 1

t4 = pd.read_csv(f"{T}/table4_seasonality.csv")
for _, r in t4.iterrows():
    if not present(float(r["psi(1)"]), 3):
        problems.append(f"T4 {r['Series']}/{r['Seasonality handled by']} psi={r['psi(1)']}")
    if not present(float(r["AICc"]), 1):
        problems.append(f"T4 {r['Series']}/{r['Seasonality handled by']} AICc={r['AICc']}")
    checked += 2

t5 = pd.read_csv(f"{T}/table5_candidates.csv")
for _, r in t5.iterrows():
    for col, nd in (("AICc", 1), ("BIC", 1), ("Ljung Box p", 3), ("psi(1)", 3)):
        if not present(float(r[col]), nd):
            problems.append(f"T5 {r['Specification']} {col}={r[col]}")
        checked += 1

t7 = pd.read_csv(f"{T}/table7_irf_difference.csv")
for _, r in t7.iterrows():
    if not present(float(r["Eggs minus milk (pp)"]), 2):
        problems.append(f"T7 h={r['Months after shock']} diff={r['Eggs minus milk (pp)']}")
    checked += 1

t8 = pd.read_csv(f"{T}/table8_mase.csv")
for _, r in t8.iterrows():
    for h in (1, 3, 6, 12):
        v = float(r[f"MASE h={h}"])
        if not present(v, 3):
            problems.append(f"T8 {r['Good']}/{r['Method']} h={h} MASE={v:.3f}")
        checked += 1

print(f"checked {checked} values against the paper")
if problems:
    print(f"\n{len(problems)} MISMATCHES:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("all values found in the paper")
