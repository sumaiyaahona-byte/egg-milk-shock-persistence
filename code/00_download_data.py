"""
00_download_data.py
================================================================================
PURPOSE
    Download the two retail price series from FRED and save them to data/raw/
    exactly as FRED serves them, with no edits of any kind. Running this script
    is optional: the two files it writes are already committed to the repository
    so that the project replicates even if FRED is unreachable or the series are
    revised. Run it when you want to confirm that the committed raw files match
    what FRED is serving today.

INPUTS
    None (network access to fred.stlouisfed.org).

OUTPUTS
    data/raw/APU0000708111.csv   Eggs, grade A large, US dollars per dozen
    data/raw/APU0000709112.csv   Milk, fresh whole fortified, US dollars per gallon

NOTE ON REVISIONS
    BLS average price data are occasionally revised and the series is extended
    every month. If you run this after the paper was written you will get extra
    rows at the end and possibly small changes to recent months, so the numbers
    in the paper will shift slightly. 01_clean_data.py truncates the sample at
    August 2026 for exactly this reason, which keeps the estimates stable.

USAGE
    python code/00_download_data.py
================================================================================
"""

import os
import sys
import urllib.request

from utils import DATA_RAW, banner

# FRED serves any series as a two column CSV from this endpoint. The series IDs
# are the BLS average price item codes.
SERIES = {
    "APU0000708111": "Eggs, Grade A, Large, per dozen",
    "APU0000709112": "Milk, fresh whole fortified, per gallon",
}
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def download(series_id: str, description: str) -> str:
    """Fetch one series from FRED and write it to data/raw unmodified.

    Parameters
    ----------
    series_id : str
        The FRED series identifier, for example ``APU0000708111``.
    description : str
        Human readable label, printed to the console only.

    Returns
    -------
    str
        Path of the file written.
    """
    url = URL.format(sid=series_id)
    dest = os.path.join(DATA_RAW, f"{series_id}.csv")
    print(f"  {series_id}  {description}")
    print(f"    GET {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    # Written in binary so that nothing about the file, not even the line
    # endings, differs from what the server sent.
    with open(dest, "wb") as fh:
        fh.write(payload)
    n_rows = payload.decode("utf-8").strip().count("\n")  # minus the header
    print(f"    saved {dest}  ({n_rows} observations)")
    return dest


def main() -> None:
    banner("00  DOWNLOAD RAW DATA FROM FRED")
    os.makedirs(DATA_RAW, exist_ok=True)
    try:
        for series_id, description in SERIES.items():
            download(series_id, description)
    except Exception as exc:  # network failures should not look like bugs
        print(f"\n  Download failed: {exc}")
        print("  This is not fatal. The raw CSV files committed to data/raw/ are")
        print("  the ones the paper used, so you can skip straight to")
        print("  `python code/01_clean_data.py`.")
        sys.exit(0)
    print("\n  Done. Next step: python code/01_clean_data.py")


if __name__ == "__main__":
    main()
