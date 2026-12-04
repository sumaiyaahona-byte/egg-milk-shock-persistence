"""
01_clean_data.py
================================================================================
PURPOSE
    Turn the two raw FRED CSV files into the single analysis dataset every later
    script reads. Four things happen here and nowhere else, so that the raw
    files stay untouched and every transformation is visible in one place:

      1. the two series are merged on the observation date,
      2. the sample is restricted to January 2000 through August 2026,
      3. the one missing month (October 2025) is filled by linear interpolation
         in logs,
      4. monthly log changes are computed and saved alongside the levels.

INPUTS
    data/raw/APU0000708111.csv   Eggs, US dollars per dozen
    data/raw/APU0000709112.csv   Milk, US dollars per gallon

OUTPUTS
    data/clean/prices_monthly.csv      320 rows: date, eggs, milk, and flags
    data/clean/log_changes_monthly.csv 319 rows: date, d_log_eggs, d_log_milk

USAGE
    python code/01_clean_data.py
================================================================================
"""

import os

import numpy as np
import pandas as pd

from utils import DATA_CLEAN, DATA_RAW, banner, ensure_dirs

# The sample is fixed here rather than taken from the file so that re-running
# 00_download_data.py after BLS publishes another month does not silently change
# every number in the paper.
SAMPLE_START = "2000-01"
SAMPLE_END = "2026-08"

# Both series exist well before 2000 (eggs from 1980, milk from 1995) but are
# cut back to a common start date so the two sets of estimates are comparable.
SERIES_FILES = {
    "eggs": "APU0000708111.csv",
    "milk": "APU0000709112.csv",
}


def read_fred_csv(filename: str, column_name: str) -> pd.Series:
    """Read one FRED CSV into a monthly Series.

    FRED writes missing observations as a single full stop, which pandas reads
    as the string ``"."``. ``pd.to_numeric(errors="coerce")`` turns those into
    proper missing values; nothing else about the file is changed.

    Parameters
    ----------
    filename : str
        File name inside ``data/raw``.
    column_name : str
        Name to give the returned Series, for example ``"eggs"``.

    Returns
    -------
    pandas.Series
        Indexed by a monthly ``PeriodIndex``.
    """
    path = os.path.join(DATA_RAW, filename)
    raw = pd.read_csv(path)
    # FRED has used both "DATE" and "observation_date" as the first column name
    # over the years, so take the first column by position rather than by name.
    date_col, value_col = raw.columns[0], raw.columns[1]
    values = pd.to_numeric(raw[value_col], errors="coerce")
    index = pd.PeriodIndex(pd.to_datetime(raw[date_col]), freq="M")
    return pd.Series(values.to_numpy(), index=index, name=column_name)


def main() -> None:
    banner("01  CLEAN THE RAW DATA")
    ensure_dirs()

    # --- 1. merge the two raw series on their monthly date index ------------
    series = {name: read_fred_csv(fn, name) for name, fn in SERIES_FILES.items()}
    df = pd.concat(series.values(), axis=1)
    print(f"  merged raw files: {len(df)} months, "
          f"{df.index.min()} to {df.index.max()}")

    # --- 2. restrict the sample --------------------------------------------
    df = df.loc[SAMPLE_START:SAMPLE_END]
    print(f"  restricted to {SAMPLE_START} .. {SAMPLE_END}: {len(df)} months")

    # --- 3. record and fill the gaps ---------------------------------------
    # The flag columns are kept in the clean file so that a reader can see which
    # observations were filled rather than observed. BLS did not publish either
    # series for October 2025.
    missing = df.isna()
    for name in SERIES_FILES:
        gaps = df.index[missing[name]].astype(str).tolist()
        print(f"  {name}: {len(gaps)} missing month(s) {gaps}")

    # Interpolating in logs rather than in levels holds the growth rate constant
    # across the gap, which is the neutral choice for a price series: it assumes
    # the same proportional change in each of the two months spanned.
    filled = np.exp(np.log(df).interpolate(method="linear"))
    for name in SERIES_FILES:
        filled[f"{name}_imputed"] = missing[name].astype(int)

    assert filled[["eggs", "milk"]].notna().all().all(), "gaps remain after filling"
    assert len(filled) == 320, f"expected 320 months, got {len(filled)}"

    # --- 4. write the two clean files ---------------------------------------
    levels = filled.copy()
    levels.insert(0, "observation_date", levels.index.to_timestamp())
    levels_path = os.path.join(DATA_CLEAN, "prices_monthly.csv")
    levels.to_csv(levels_path, index=False, float_format="%.6f")
    print(f"  wrote {levels_path}  ({len(levels)} rows)")

    # Log changes are stored in percent so that the summary statistics and the
    # shock standard deviations in the paper read directly as percentages.
    changes = 100.0 * np.log(filled[["eggs", "milk"]]).diff().dropna()
    changes.columns = ["d_log_eggs", "d_log_milk"]
    changes.insert(0, "observation_date", changes.index.to_timestamp())
    changes_path = os.path.join(DATA_CLEAN, "log_changes_monthly.csv")
    changes.to_csv(changes_path, index=False, float_format="%.6f")
    print(f"  wrote {changes_path}  ({len(changes)} rows)")

    print("\n  Done. Next step: python code/02_unit_root_tests.py")


if __name__ == "__main__":
    main()
