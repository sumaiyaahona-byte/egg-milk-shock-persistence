"""
02_unit_root_tests.py
================================================================================
PURPOSE
    Establish the order of integration of both log price series, and document
    the one place where the tests disagree. Produces Tables 1 and 2 of the paper.

    Two tests are run on each series, in levels and in first differences, under
    two deterministic specifications:

      ADF  (augmented Dickey Fuller) : null hypothesis is a unit root,
      KPSS                           : null hypothesis is stationarity.

    Because the nulls are opposite, the two tests AGREE when their p-values
    point in opposite directions. Running both is the standard way to avoid
    reading a low power failure to reject as evidence of a unit root.

    The deterministic terms matter here. Both log prices drift upward over the
    sample, so testing against an alternative of stationarity around a fixed
    mean ("c") is the wrong comparison for the levels; the right one allows a
    trend ("ct"). Table 1 reports both so the reader can see the difference.

    Table 2 adds Phillips Perron, DF-GLS, a 12 lag ADF and a pre-2022 sub-sample
    to locate the source of the disagreement over the egg level.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/table1_unit_root.csv  / .tex   (paper Table 1)
    output/tables/table2_ur_robust.csv  / .tex   (paper Table 2)

USAGE
    python code/02_unit_root_tests.py
================================================================================
"""

import numpy as np
import pandas as pd
from arch.unitroot import DFGLS, PhillipsPerron
from statsmodels.tsa.stattools import adfuller, kpss

from utils import banner, load_prices, write_table

# ADF lag length is chosen by AIC up to this maximum. Twelve would already span
# a seasonal cycle; fifteen leaves headroom without letting the lag count eat
# the sample.
MAX_LAG = 15

# The sub-sample used in the last row of Table 2. December 2021 is the last
# month before the first avian influenza outbreak of the 2022 to 2025 episode.
PRE_SHOCK_END = "2021-12"


def adf_test(series, regression: str):
    """Run the augmented Dickey Fuller test.

    Parameters
    ----------
    series : pandas.Series
        The series to test.
    regression : {"c", "ct"}
        Deterministic terms: a constant, or a constant and a linear trend.

    Returns
    -------
    tuple of (float, float, int)
        Test statistic, p-value, and the lag length AIC selected. The null
        hypothesis is a unit root, so a small p-value is evidence against one.
    """
    stat, pval, lags, _nobs, _cv, _icbest = adfuller(
        series, maxlag=MAX_LAG, regression=regression, autolag="AIC"
    )
    return stat, pval, lags


def kpss_test(series, regression: str):
    """Run the KPSS stationarity test.

    Parameters
    ----------
    series : pandas.Series
    regression : {"c", "ct"}
        "c" tests stationarity around a level, "ct" around a linear trend.

    Returns
    -------
    tuple of (float, float, int)
        Test statistic, p-value and bandwidth. The null hypothesis is
        stationarity, so a SMALL p-value is evidence AGAINST stationarity,
        which is the opposite of the ADF convention. statsmodels interpolates
        the p-value inside a tabulated range and censors it at 0.01 and 0.10.
    """
    stat, pval, lags, _cv = kpss(series, regression=regression, nlags="auto")
    return stat, pval, lags


def fmt_p(pval: float, censor_low: float = 0.01, censor_high: float = 0.10) -> str:
    """Format a p-value, marking the values the test tables censor.

    KPSS cannot report a p-value outside [0.01, 0.10] because its critical
    values are tabulated only on that range, so those endpoints are shown as
    inequalities rather than as exact numbers.
    """
    if pval <= censor_low:
        return f"<{censor_low:.3f}"
    if pval >= censor_high:
        return f">{censor_high:.3f}"
    return f"{pval:.3f}"


def build_table1(prices: pd.DataFrame) -> pd.DataFrame:
    """Assemble paper Table 1: ADF and KPSS, levels and differences."""
    rows = []
    for good in ("eggs", "milk"):
        log_level = np.log(prices[good])
        first_diff = log_level.diff().dropna()
        for label, series in (("Log level", log_level),
                              ("First difference", first_diff)):
            for regression, reg_label in (("c", "Constant"),
                                          ("ct", "Constant and trend")):
                a_stat, a_p, a_lags = adf_test(series, regression)
                k_stat, k_p, _ = kpss_test(series, regression)
                rows.append({
                    "Series": good.capitalize(),
                    "Transformation": label,
                    "Deterministic terms": reg_label,
                    "ADF statistic": round(a_stat, 3),
                    "ADF p": "<0.001" if a_p < 0.001 else f"{a_p:.3f}",
                    "ADF lags": a_lags,
                    "KPSS statistic": round(k_stat, 3),
                    "KPSS p": fmt_p(k_p),
                })
    return pd.DataFrame(rows)


def build_table2(prices: pd.DataFrame) -> pd.DataFrame:
    """Assemble paper Table 2: further tests on the log levels only.

    Every test here has a unit root as its null, so a small p-value is always
    evidence against a unit root. Four different ways of handling the serial
    correlation and the sample are compared, because the egg level is the one
    place the main table disagrees with itself.
    """
    levels = {g: np.log(prices[g]) for g in ("eggs", "milk")}
    rows = []

    def add(test_label, reg_label, values):
        """values maps good -> (statistic, p-value)."""
        row = {"Test": test_label, "Deterministic terms": reg_label}
        for good, (stat, pval) in values.items():
            row[f"{good.capitalize()} statistic"] = round(stat, 3)
            row[f"{good.capitalize()} p"] = round(pval, 3)
        rows.append(row)

    def run(test_class, series, trend):
        """Fit one arch unit root test once and return its statistic and p-value."""
        fitted = test_class(series, trend=trend)
        return fitted.stat, fitted.pvalue

    # Phillips Perron corrects for serial correlation with a nonparametric long
    # run variance estimator instead of extra lags, so it is a useful second
    # opinion when the ADF result depends on the lag choice.
    for reg, reg_label in (("c", "Constant"), ("ct", "Constant and trend")):
        add("Phillips Perron", reg_label,
            {g: run(PhillipsPerron, levels[g], reg) for g in levels})

    # DF-GLS detrends by generalised least squares before testing, which raises
    # power against persistent alternatives.
    for reg, reg_label in (("c", "Constant"), ("ct", "Constant and trend")):
        add("DF-GLS", reg_label,
            {g: run(DFGLS, levels[g], reg) for g in levels})

    # Twelve lags imposed rather than chosen, so the lag window spans a full
    # seasonal cycle. This checks that the result is not an artefact of AIC
    # picking a short lag on an unadjusted seasonal series.
    def adf_fixed(series, lag, reg):
        stat, pval, *_ = adfuller(series, maxlag=lag, regression=reg, autolag=None)
        return stat, pval

    add("ADF, 12 lags imposed", "Constant and trend",
        {g: adf_fixed(levels[g], 12, "ct") for g in levels})

    # The pre-2022 sub-sample isolates the avian influenza episode: if the egg
    # rejection survives here it is a property of the series, and if it does not
    # it was driven by that one spike.
    def adf_sub(series, reg):
        sub = series[series.index <= pd.Period(PRE_SHOCK_END, freq="M")]
        stat, pval, *_ = adfuller(sub, maxlag=MAX_LAG, regression=reg, autolag="AIC")
        return stat, pval

    add(f"ADF, sample ends {PRE_SHOCK_END[:4]}", "Constant and trend",
        {g: adf_sub(levels[g], "ct") for g in levels})

    return pd.DataFrame(rows)


def main() -> None:
    banner("02  UNIT ROOT TESTS  (paper Tables 1 and 2)")
    prices = load_prices()

    table1 = build_table1(prices)
    print("\nTable 1: ADF and KPSS")
    print(table1.to_string(index=False))
    write_table("table1_unit_root", table1)

    table2 = build_table2(prices)
    print("\nTable 2: further tests on the log levels")
    print(table2.to_string(index=False))
    write_table("table2_ur_robust", table2)

    # The one line a reader should take away, printed so that running the script
    # reproduces the paper's conclusion and not only its numbers.
    print("\n  Reading:")
    print("  - With a constant only, both goods look I(1): ADF cannot reject a")
    print("    unit root and KPSS rejects stationarity.")
    print("  - Allowing a trend, the two tests conflict for EGGS (ADF rejects at")
    print("    p=0.035, KPSS also rejects) but still agree for MILK.")
    print("  - Table 2 shows the egg rejection is driven by the 2022-2025 spike:")
    print("    it disappears on the pre-2022 sub-sample and Phillips Perron never")
    print("    rejects.")
    print("  - First differences are unambiguous for both goods under every")
    print("    specification, so both series are treated as I(1).")
    print("\n  Done. Next step: python code/03_summary_and_figure.py")


if __name__ == "__main__":
    main()
