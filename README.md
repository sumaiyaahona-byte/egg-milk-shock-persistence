# Shock Propagation and Forecastability in US Food Prices

**Evidence from retail egg and milk prices, 2000 to 2026**

Sumaiya Akhter Ahona · ECON 5371, Time Series Analysis and Forecasting · The University of Texas at El Paso

**Interactive dashboard: https://USERNAME.github.io/egg-milk-shock-persistence/**
Paper: [`paper/egg_milk_shock_persistence.pdf`](paper/egg_milk_shock_persistence.pdf)

The dashboard has six pages: an overview with the headline numbers, the raw and
transformed series, the estimation results and diagnostics, the impulse
responses with bootstrap bands, the out of sample forecast comparison, and the
method. It reads the files in `data/clean/` and `output/tables/` rather than
estimating anything itself, so it cannot disagree with the paper.

---

## 1. What this project asks

Between 2022 and 2025 the average US price of a dozen eggs went from about
$1.80 to $6.23 and then fell back under $2.50. Milk barely moved. The obvious
reading is that eggs are simply more volatile, but volatility and persistence
are different properties, and a market can have huge shocks that vanish or
small shocks that never go away.

**The research question: do two food markets built in opposite ways absorb
price shocks differently, and if so, is the difference in how *large* the shocks
are or in how *long* they last?**

Eggs and milk are a natural pair. A laying hen takes about five months to reach
production, shell eggs cannot be stored long, and a flock can be destroyed in
days, so egg supply is fragile and fast moving. Dairy herds adjust over years,
cooperatives smooth supply, and federal milk marketing orders set minimum
prices, so milk supply is slow and partly regulated.

Persistence is measured by ψ(1), the long run cumulative impulse response of
the price level, which is the sum of the moving average coefficients of the
differenced series. Below one, part of a shock reverses; exactly one means the
series is a random walk; above one, a shock ends up larger than it began.

### What the project finds

| | Eggs | Milk |
|---|---|---|
| Preferred model | ARIMA(0,1,2) with monthly dummies | ARIMA(2,1,3) |
| Shock size, one standard deviation | 6.8% per month | 2.0% per month |
| ψ(1), long run effect | 1.195 | 1.395 |
| 95% bootstrap interval | [0.978, 1.403] — contains 1 | [1.147, 1.683] — excludes 1 |
| Forecast difficulty vs milk | about 3× harder at every horizon | — |

**Persistence does not separate these two markets. Shock size does.** Both
estimates sit at or above one, so neither market reverts: the egg interval
contains one, which means egg shocks cannot be told apart from a random walk,
and milk shocks are genuinely amplified. What separates the two goods is that
egg shocks arrive about three and a half times larger, and that is what makes
eggs roughly three times harder to forecast.

A secondary, methodological finding: how seasonality is handled changes the
answer. An earlier version of this project used a long moving average with no
seasonal control and reported that 44 percent of an egg shock reverses within a
year. That result came from the model reading the regular December up, May down
seasonal pattern as a shock unwinding. It does not survive a proper seasonal
treatment.

---

## 2. Data

Both series are **Average Price Data** published monthly by the U.S. Bureau of
Labor Statistics, from the same retail outlet survey that produces the Consumer
Price Index, redistributed unchanged by FRED. They are public domain, free, and
need no registration or API key.

| Series | FRED ID | Units | URL |
|---|---|---|---|
| Eggs, Grade A large, per dozen | `APU0000708111` | US dollars | https://fred.stlouisfed.org/series/APU0000708111 |
| Milk, fresh whole fortified, per gallon | `APU0000709112` | US dollars | https://fred.stlouisfed.org/series/APU0000709112 |

Direct CSV endpoint, which is what `code/00_download_data.py` uses:
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=APU0000708111`

**Sample.** January 2000 to August 2026, 320 monthly observations per series,
not seasonally adjusted. The egg series begins in 1980 and milk in 1995, but
both are cut back to a common start so the two sets of estimates are comparable.

**Transformations.** Natural logs, then first differences, giving 319 monthly
log changes. One observation is missing in both series (October 2025, which BLS
did not publish) and is filled by linear interpolation in logs.

The raw files in `data/raw/` are committed exactly as FRED serves them, so the
project replicates without network access. See [`data/raw/README.md`](data/raw/README.md)
for full provenance.

---

## 3. Software requirements

Python **3.13.18**. Exact package versions, which are also in
[`requirements.txt`](requirements.txt):

| Package | Version | Used for |
|---|---|---|
| `numpy` | 2.5.3 | arrays, percentiles, bootstrap draws |
| `pandas` | 3.0.5 | the monthly data frames and all tables |
| `scipy` | 1.18.1 | summary statistics and the seasonality F tests |
| `statsmodels` | 0.15.0 | SARIMAX, ADF, KPSS, Ljung Box, Diebold Mariano |
| `matplotlib` | 3.11.2 | all three figures |
| `arch` | 9.0.0 | Phillips Perron and DF-GLS unit root tests |
| `jinja2` | 3.1.6 | pandas needs it for `DataFrame.to_latex` |
| `tabulate` | 0.10.0 | pandas needs it for `DataFrame.to_markdown` |
| `plotly`, `pyyaml`, `ipykernel`, `nbclient`, `nbformat`, `jupyter-client`, `jupyter-core` | see `requirements.txt` | rendering the Quarto dashboard only |

Rendering the dashboard additionally needs **Quarto 1.5 or later**
(<https://quarto.org/docs/download/>). Rebuilding the paper from source needs a
LaTeX distribution with `pdflatex` and `bibtex`; the compiled PDF is committed,
so this is optional.

```bash
git clone https://github.com/USERNAME/egg-milk-shock-persistence.git
cd egg-milk-shock-persistence
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With conda instead of venv, **make a new environment rather than reusing one**.
An existing environment built for something else is the most likely thing to
break this project:

```bash
conda create -n econ5371 python=3.13 -y
conda activate econ5371
pip install -r requirements.txt
```

### Something went wrong

**`ImportError: dlopen(... scipy/sparse/_sparsetools ...): Symbol not found`,
or any `Symbol not found` / `incompatible library version` on import.**
The conda environment is broken: a compiled package was built against a newer
C++ runtime than the one the environment ships. It has nothing to do with this
project's code, and reinstalling the package inside that environment usually
does not fix it. Make a clean environment with the conda block above and run
from there. Do not try to repair an environment you use for something else,
such as a TensorFlow install, because the fix tends to break the other thing.

**`ModuleNotFoundError: No module named 'statsmodels'` (or numpy, pandas, arch).**
The environment where `pip install -r requirements.txt` ran is not the one
running the script. Check with `which python` and `which pip`; inside an
activated environment both should point into it.

**`Missing optional dependency 'Jinja2'` or `'tabulate'`.**
Install from `requirements.txt` rather than installing packages by hand.
pandas needs jinja2 to write the LaTeX tables and tabulate to write the
markdown ones, and neither comes with pandas.

**The install itself fails, with `requires Python >=3.11` or no matching
distribution.** The environment is on an older Python. These versions need
Python 3.11 or later and were produced on 3.13; `python --version` will say
which one you are on.

---

## 4. How to replicate every result

One command runs the whole project from the raw CSVs to every table and figure:

```bash
python code/run_all.py
```

That takes about 20 minutes, almost all of it in steps 05, 06 and 09. To check the
pipeline quickly first, `python code/run_all.py --skip-slow` finishes in about
three minutes and produces everything except Tables 5, 6, 7 and 8 and Figure 3.

Scripts can also be run one at a time, in this order. Each writes its outputs
to `output/` and prints the name of the next step when it finishes.

| Step | Script | What it does | Produces | Time |
|---|---|---|---|---|
| 00 | `00_download_data.py` | Downloads both series from FRED. **Optional** — the raw files are already committed. | `data/raw/*.csv` | seconds |
| 01 | `01_clean_data.py` | Merges, restricts the sample, fills the one missing month, computes log changes. | `data/clean/prices_monthly.csv`, `data/clean/log_changes_monthly.csv` | seconds |
| 02 | `02_unit_root_tests.py` | ADF and KPSS under two deterministic specifications, plus Phillips Perron, DF-GLS and a sub-sample check. | **Table 1**, **Table 2** | ~10 s |
| 03 | `03_summary_and_figure.py` | Summary statistics, the seasonality F tests, and the raw series plot. | **Table 3**, **Figure 1** | ~15 s |
| 04 | `04_seasonality.py` | ψ(1) under four treatments of seasonality, plus the diagnostic that rejects the double seasonality model. | **Table 4** | ~1 min |
| 05 | `05_model_selection.py` | Grid search over 127 specifications per series, Ljung Box screen, corrected AIC ranking. | **Table 5**, `model_search_full.csv` | ~3 min |
| 06 | `06_estimate_preferred.py` | Estimates both preferred models and runs the 1,000 replication bootstrap for ψ(1). | **Table 6**, `bootstrap_irf.npz` | ~10 min |
| 07 | `07_robustness_psi.py` | Sweeps ψ(1) across moving average orders 0 to 12, with and without monthly dummies. | **Figure 2** | ~2 min |
| 08 | `08_impulse_responses.py` | Plots both impulse responses with bootstrap bands and tests their difference. Reads step 06's saved draws. | **Figure 3**, **Table 7** | ~5 s |
| 09 | `09_forecast_race.py` | Rolling origin forecast comparison over 95 origins, MASE and Diebold Mariano. | **Table 8**, per origin error files | ~5 min |
| 10 | `10_appendix.py` | Correlograms, the ten best specifications per series, and the forecast errors in dollars. | **Figure 4**, **Tables 9 and 10** (appendix) | ~20 s |
| 11 | `check_paper.py` | Reads every output table and checks that each value appears in the paper's LaTeX source. Fails loudly if the code and the write up have drifted apart. | console report | ~1 s |

Tables land in `output/tables/` as both `.csv` and `.tex`; figures land in
`output/figures/` as PNG. The numbers printed to the console and written to
those files are the numbers in the paper.

### Reproducibility notes

- **The random seed is fixed** at `SEED = 11` in `code/utils.py`, so the
  bootstrap intervals reproduce to the last digit. Changing it moves the
  interval endpoints by a few thousandths and changes no conclusion.
- **Use the pinned versions.** Checked against an older stack (Python 3.11,
  numpy 1.26, pandas 2.2, statsmodels 0.14.2), the unit root tests, the summary
  statistics and the seasonality tests come out bit for bit identical, but the
  ARMA estimates do not. statsmodels 0.14 converges slightly differently for the
  milk model and puts its Ljung Box p-value at 0.039 rather than 0.116, which is
  on the wrong side of the 0.05 screen and could change which specification is
  selected. The conclusions hold either way; the numbers in the paper are the
  pinned ones.
- **Two rows of Table 4 are unstable by nature.** The specifications that model
  seasonality twice sit on the invertibility boundary, where the likelihood is
  flat and different optimiser versions settle at different local optima. Those
  are the rows the paper rejects, and the instability is itself part of the
  argument for rejecting them.
- **Do not re-run step 00 before replicating.** It will pull months published
  after August 2026 and the estimates will shift slightly.

---

## 5. Folder structure

```
.
├── README.md                  this file
├── requirements.txt           exact package versions
│
├── data/
│   ├── raw/                   original FRED downloads, never edited
│   │   ├── APU0000708111.csv    eggs, $/dozen, monthly, 2000-01 to 2026-08
│   │   ├── APU0000709112.csv    milk, $/gallon, monthly, 2000-01 to 2026-08
│   │   └── README.md            provenance, units, how to download again
│   └── clean/                 built by 01_clean_data.py, safe to delete
│       ├── prices_monthly.csv       both series merged, gap filled
│       └── log_changes_monthly.csv  monthly log changes in percent
│
├── code/                      the analysis pipeline, run in numbered order
│   ├── utils.py                 shared helpers: psi(1), AICc, Ljung Box, paths
│   ├── 00_download_data.py      optional: refetch from FRED
│   ├── 01_clean_data.py  …  10_appendix.py
│   ├── check_paper.py           verifies the paper matches the output tables
│   └── run_all.py               runs the whole pipeline
│
├── output/
│   ├── figures/               the four figures in the paper
│   ├── tables/                every table, as .csv and .tex
│   └── bootstrap_irf.npz      saved bootstrap draws, shared by steps 06 and 08
│
├── paper/
│   ├── egg_milk_shock_persistence.pdf    the submitted paper
│   ├── egg_milk_shock_persistence.tex    LaTeX source
│   └── references.bib                    bibliography
│
└── dashboard/                 Quarto dashboard, deployed to GitHub Pages
    ├── index.qmd
    └── _quarto.yml
```

---

## 6. Method in brief

1. **Order of integration.** ADF and KPSS, in levels and first differences,
   under both a constant and a constant with trend. The first differences are
   unambiguous for both goods; the egg level is not, and Table 2 shows why.
2. **Seasonality.** Both series are kept unadjusted and the seasonality is
   modelled rather than filtered out, using either eleven monthly dummies or
   seasonal ARMA terms at lag 12, but never both at once.
3. **Specification search.** p and q from 0 to 3, seasonal P and Q of 0 or 1,
   with and without monthly dummies: 127 models per series. Any model whose
   residuals fail a Ljung Box test at 24 lags is dropped, and the survivors are
   ranked by corrected AIC.
4. **Persistence.** ψ(1) is read off the fitted model's impulse response at a
   long horizon, with a 95 percent interval from a 1,000 replication parametric
   bootstrap that resamples the residuals.
5. **Robustness.** ψ(1) is reported across every surviving specification and
   across moving average orders 0 to 12, because persistence estimates are known
   to be fragile.
6. **Forecast check.** A rolling origin comparison against a random walk, scored
   by MASE, tests whether the estimated dynamics show up out of sample.

---

## 7. Use of AI tools

I used Claude, an AI assistant, for writing refinements and for some help with
the code. All estimates reported in the paper were produced by running the code
in this repository, and I checked the printed output against every number in the
text before including it.

---

## 8. Licence

Code is released under the MIT Licence. The underlying price data are US
government work and are in the public domain.
