"""
utils.py
================================================================================
PURPOSE
    Shared helper functions used by every numbered script in this project.
    Keeping them in one place means the definition of psi(1), the corrected AIC,
    the Ljung Box screen and the monthly dummy matrix is identical everywhere,
    so two scripts can never disagree about what they are computing.

INPUTS
    data/clean/prices_monthly.csv   (read by load_prices)

OUTPUTS
    None. This module is imported, not run.

USAGE
    from utils import load_prices, monthly_dummies, fit_arima, psi1, aicc
================================================================================
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

# SARIMAX prints a convergence note on a handful of the 127 grid specifications.
# Those models are screened out later by the Ljung Box test anyway, so the
# warnings are suppressed to keep the console output readable.
warnings.filterwarnings("ignore")

# Every script resolves paths relative to the repository root rather than to the
# current working directory, so `python code/05_model_selection.py` and
# `cd code && python 05_model_selection.py` both work.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_CLEAN = os.path.join(ROOT, "data", "clean")
OUT_FIG = os.path.join(ROOT, "output", "figures")
OUT_TAB = os.path.join(ROOT, "output", "tables")

# Random seed for every bootstrap in the project. Fixing it here rather than in
# each script is what makes the reported confidence intervals reproducible to
# the last digit. Changing it will move the interval endpoints by a few
# thousandths and will not change any conclusion.
SEED = 11

# Colours used in all figures, so the two goods look the same in every plot.
EGG_COLOUR = "#b5342a"
MILK_COLOUR = "#2f6b8f"
GREY = "#6b7280"


def ensure_dirs() -> None:
    """Create the output directories if they do not already exist.

    Called at the top of any script that writes a figure or a table, so that a
    fresh clone of the repository does not need the empty folders committed.
    """
    for d in (DATA_CLEAN, OUT_FIG, OUT_TAB):
        os.makedirs(d, exist_ok=True)


def load_prices() -> pd.DataFrame:
    """Load the cleaned monthly price panel.

    Returns
    -------
    pandas.DataFrame
        Columns ``eggs`` (US dollars per dozen) and ``milk`` (US dollars per
        gallon), indexed by a monthly ``PeriodIndex`` running from 2000-01 to
        2026-08. The single missing month has already been filled by
        ``01_clean_data.py``, so the frame contains no missing values.

    Raises
    ------
    FileNotFoundError
        If the clean file does not exist, with a message telling the user to
        run the cleaning script first.
    """
    path = os.path.join(DATA_CLEAN, "prices_monthly.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python code/01_clean_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["observation_date"])
    df = df.set_index(pd.PeriodIndex(df["observation_date"], freq="M"))
    return df[["eggs", "milk"]]


def log_changes() -> pd.DataFrame:
    """Return monthly log changes of both prices, in percent.

    Columns are named ``d_log_eggs`` and ``d_log_milk`` to match
    ``data/clean/log_changes_monthly.csv``. The first observation is lost to
    differencing, so the result has 319 rows.
    """
    changes = 100.0 * np.log(load_prices()).diff().dropna()
    changes.columns = ["d_log_eggs", "d_log_milk"]
    return changes


def monthly_dummies(index: pd.PeriodIndex) -> pd.DataFrame:
    """Build the eleven monthly dummy variables used as exogenous regressors.

    January is the omitted base category, so the eleven coefficients measure how
    each other month's average log change differs from January's. Eleven rather
    than twelve dummies is what keeps the matrix from being collinear with the
    constant that SARIMAX already includes.

    Parameters
    ----------
    index : pandas.PeriodIndex
        The monthly index the dummies should line up with.

    Returns
    -------
    pandas.DataFrame
        Shape ``(len(index), 11)``, columns ``m02`` through ``m12``.
    """
    X = pd.DataFrame(index=index)
    for m in range(2, 13):
        X[f"m{m:02d}"] = (index.month == m).astype(float)
    return X


def fit_arima(y, order, seasonal_order=(0, 0, 0, 0), exog=None):
    """Fit one ARIMA or SARIMA specification to a log price series.

    A constant is always included (``trend="c"``). Because the models are
    estimated on the log *level* with ``d=1``, that constant is the average
    monthly drift of the differenced series.

    Parameters
    ----------
    y : pandas.Series
        Log price level, not differenced. The ``d`` term in ``order`` does the
        differencing inside the state space model, which is what allows
        ``impulse_responses`` to report the response of the level.
    order : tuple of int
        The ``(p, d, q)`` orders.
    seasonal_order : tuple of int, optional
        The ``(P, D, Q, s)`` seasonal orders. Default is no seasonal terms.
    exog : pandas.DataFrame or None, optional
        Exogenous regressors, in practice the monthly dummies or ``None``.

    Returns
    -------
    statsmodels results object
    """
    return SARIMAX(
        y, exog=exog, order=order, seasonal_order=seasonal_order, trend="c"
    ).fit(disp=False, maxiter=1000)


def psi1(res, steps: int = 240) -> float:
    """Compute psi(1), the long run cumulative impulse response of the level.

    psi(1) is the sum of the moving average coefficients of the differenced
    series, which equals the permanent effect on the log *level* of a one unit
    shock. For an ARMA(p, q) written in differences it equals
    ``(1 + theta_1 + ... + theta_q) / (1 - phi_1 - ... - phi_p)``.

    Rather than assembling that ratio from the coefficients by hand, this reads
    it off the fitted model's impulse response at a long horizon. Note the
    ``cumulative=False`` argument: because the model carries ``d=1`` internally,
    ``impulse_responses`` already reports the response of the *level*, so asking
    for the cumulative response as well would integrate twice and give a number
    that grows without bound. The response has flattened long before step 240,
    so the last value is the long run effect.

    Parameters
    ----------
    res : statsmodels results object
        A fitted model from :func:`fit_arima`.
    steps : int, optional
        Horizon at which to read the flattened response. Default 240 months.

    Returns
    -------
    float
        Interpretation: below one, part of the shock reverses; exactly one, the
        series is a random walk; above one, the shock is amplified.
    """
    return float(res.impulse_responses(steps=steps, cumulative=False).iloc[-1])


def irf_level(res, horizons) -> np.ndarray:
    """Return the level impulse response at the requested horizons.

    See :func:`psi1` for why ``cumulative=False`` is correct here.

    Parameters
    ----------
    res : statsmodels results object
    horizons : sequence of int
        Months after the shock, where 0 is the impact period.

    Returns
    -------
    numpy.ndarray
        One response value per requested horizon.
    """
    full = res.impulse_responses(steps=int(max(horizons)) + 1, cumulative=False)
    return np.array([float(full.iloc[h]) for h in horizons])


def aicc(res) -> float:
    """Corrected Akaike information criterion.

    AIC with the small sample correction ``2k(k+1)/(n-k-1)``. With 319
    observations and up to 18 parameters the correction is small, but it is the
    criterion quoted throughout the paper so it is computed consistently here.
    """
    k = len(res.params)
    n = max(res.nobs - k - 1, 1)
    return float(res.aic + 2 * k * (k + 1) / n)


def ljung_box_p(res, lags: int = 24, model_df: int = 0, burn: int = 13) -> float:
    """Ljung Box p-value on the model residuals.

    A small p-value means autocorrelation is still left in the residuals, so the
    specification should be rejected however good its information criterion.

    Parameters
    ----------
    res : statsmodels results object
    lags : int, optional
        Number of autocorrelations tested jointly. Default 24, which spans two
        seasonal cycles.
    model_df : int, optional
        Number of ARMA parameters, subtracted from the degrees of freedom.
    burn : int, optional
        Number of initial residuals dropped. The diffuse Kalman filter start up
        makes the first residuals of a differenced seasonal model unreliable, so
        the first 13 are discarded before testing.

    Returns
    -------
    float
    """
    resid = res.resid[burn:]
    return float(
        acorr_ljungbox(resid, lags=[lags], model_df=model_df)["lb_pvalue"].iloc[0]
    )


def write_table(name: str, df: pd.DataFrame, float_format: str = "%.3f") -> None:
    """Write a results table to ``output/tables`` as both CSV and LaTeX.

    The CSV is for checking numbers quickly; the LaTeX fragment is what the
    paper's tables were built from.

    Parameters
    ----------
    name : str
        File stem, without extension.
    df : pandas.DataFrame
        The table to write.
    float_format : str, optional
        Formatting applied to float columns in both outputs.
    """
    ensure_dirs()
    csv_path = os.path.join(OUT_TAB, f"{name}.csv")
    tex_path = os.path.join(OUT_TAB, f"{name}.tex")
    df.to_csv(csv_path, index=False, float_format=float_format)
    with open(tex_path, "w") as fh:
        fh.write(df.to_latex(index=False, float_format=float_format, escape=False))
    print(f"  wrote {os.path.relpath(csv_path, ROOT)} and "
          f"{os.path.relpath(tex_path, ROOT)}")


def banner(text: str) -> None:
    """Print a section header so console output is easy to scan."""
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)
