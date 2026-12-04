# Raw data

These two files are the project's raw inputs. **Do not edit them.** Every
transformation happens in `code/01_clean_data.py` and is written to
`data/clean/`.

| File | FRED series ID | Description | Units | Frequency | Adjustment |
|---|---|---|---|---|---|
| `APU0000708111.csv` | `APU0000708111` | Eggs, Grade A, Large, cost per dozen | US dollars | Monthly | Not seasonally adjusted |
| `APU0000709112.csv` | `APU0000709112` | Milk, fresh whole fortified, cost per gallon | US dollars | Monthly | Not seasonally adjusted |

## Source

Both series are Average Price Data published by the U.S. Bureau of Labor
Statistics, collected in the same retail outlet survey that produces the
Consumer Price Index. They are redistributed unchanged by FRED, maintained by
the Federal Reserve Bank of St. Louis. The data are public domain, free, and
need no registration or API key.

- Eggs: <https://fred.stlouisfed.org/series/APU0000708111>
- Milk: <https://fred.stlouisfed.org/series/APU0000709112>

## How to download them again

Either click **Download → CSV** on the pages above, or run:

```bash
python code/00_download_data.py
```

which fetches both from
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>` and overwrites
the files in this folder.

## Format and coverage

Two columns, `observation_date` and the series ID, one row per month. The files
committed here cover **January 2000 to August 2026**, which is 320 observations
each. FRED writes a missing observation as a single full stop (`.`); there is
one, October 2025, in both series, because BLS did not publish that month.

## A note on re-downloading

BLS extends these series every month and occasionally revises recent values. If
you run `00_download_data.py` today you will get extra rows at the end, and the
estimates will move slightly. `01_clean_data.py` truncates the sample at August
2026 for exactly this reason, so the numbers in the paper stay reproducible
either way.
