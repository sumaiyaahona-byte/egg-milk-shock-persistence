"""
09_forecast_race.py
================================================================================
PURPOSE
    Compare out of sample forecast accuracy against a random walk benchmark.
    Produces Table 8 of the paper.

    THIS IS A CHECK ON THE PERSISTENCE RESULT, NOT A FORECASTING CONTEST.
    If psi(1) sits at one, the series is a random walk and nothing should beat a
    no change forecast by much. So a near tie with the random walk CONFIRMS the
    persistence estimate rather than contradicting it. The decisive case is the
    MA(10) model used in an earlier version of this project, which reported that
    44 percent of an egg shock reverses within a year. If that were true, MA(10)
    should forecast the reversal and beat a no change forecast at twelve months.
    It does not.

    DESIGN. Rolling origin, expanding window. The first origin uses the first
    120 months, and origins then advance in steps of two months, which gives 95
    origins between 2010 and 2025. At each origin every model is re estimated
    from scratch on the data available up to that point, so nothing from the
    future leaks into a forecast.

    WHY MASE. Mean absolute scaled error divides each absolute error by the
    average absolute twelve month change in the training sample, so it is free
    of units. Eggs are priced per dozen and milk per gallon at very different
    levels, so a dollar error could not be compared across the two. A value of
    1.00 means the forecast is as accurate as a seasonal naive forecast would
    have been in sample. Squared error is avoided because it would be dominated
    by the 2022 and 2025 egg spikes, which are exactly the months nothing
    forecasts, so it would describe two episodes rather than average accuracy.

    SIGNIFICANCE. Diebold Mariano on the absolute error differential, with a HAC
    variance and the Harvey, Leybourne and Newbold small sample correction,
    which matters because the overlapping multi step forecasts are serially
    correlated by construction.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/forecast_errors_eggs.csv    every origin and horizon
    output/tables/forecast_errors_milk.csv
    output/tables/table8_mase.csv / .tex      (paper Table 8)

RUN TIME
    About fifteen to twenty five minutes: 95 origins times 5 models times 2 goods.

USAGE
    python code/09_forecast_race.py
================================================================================
"""

import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from utils import (OUT_TAB, banner, ensure_dirs, load_prices, monthly_dummies,
                   write_table)

HORIZONS = [1, 3, 6, 12]      # forecast horizons reported
H_MAX = 12                    # longest forecast produced at each origin
FIRST_ORIGIN = 120            # months of training data at the first origin
ORIGIN_STEP = 2               # advance the origin by this many months

# The model menu for each series. Each entry is
#   (label, order, seasonal order, uses monthly dummies).
# "RW" has order None and is handled separately as a no change forecast.
MODELS = {
    "eggs": [
        ("Random walk", None, None, False),
        ("MA(10), the earlier model", (0, 1, 10), (0, 0, 0, 0), False),
        ("MA(10) with monthly dummies", (0, 1, 10), (0, 0, 0, 0), True),
        ("ARIMA(0,1,2) with monthly dummies", (0, 1, 2), (0, 0, 0, 0), True),
        ("Seasonal ARIMA", (1, 1, 0), (1, 0, 1, 12), False),
    ],
    "milk": [
        ("Random walk", None, None, False),
        ("MA(5), the earlier model", (0, 1, 5), (0, 0, 0, 0), False),
        ("ARIMA(2,1,3)", (2, 1, 3), (0, 0, 0, 0), False),
        ("ARIMA(2,1,3) with monthly dummies", (2, 1, 3), (0, 0, 0, 0), True),
        ("Seasonal ARIMA", (1, 1, 0), (0, 0, 0, 0), False),
    ],
}


def diebold_mariano(loss_model, loss_benchmark, horizon):
    """Diebold Mariano test with the Harvey, Leybourne and Newbold correction.

    Parameters
    ----------
    loss_model, loss_benchmark : numpy.ndarray
        Absolute forecast errors of the model and of the benchmark, paired by
        origin and in the same order.
    horizon : int
        Forecast horizon. Overlapping h step forecasts are serially correlated
        up to lag h-1, which is why the variance is estimated with a HAC
        covariance using that many lags.

    Returns
    -------
    tuple of (float, float)
        The corrected test statistic and its p-value. A negative statistic
        means the model has lower loss than the benchmark.
    """
    differential = loss_model - loss_benchmark
    n = len(differential)
    fit = sm.OLS(differential, np.ones((n, 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": max(horizon - 1, 1)}
    )
    # Harvey, Leybourne and Newbold (1997) small sample correction.
    correction = np.sqrt(
        (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    )
    return fit.tvalues[0] * correction, fit.pvalues[0]


def run_one_series(good, prices, dummies) -> pd.DataFrame:
    """Produce every forecast error for one series.

    Returns
    -------
    pandas.DataFrame
        Columns ``model``, ``h``, ``origin``, ``err`` and ``scale``, one row per
        model, origin and horizon.
    """
    y = np.log(prices[good])
    origins = range(FIRST_ORIGIN, len(y) - H_MAX + 1, ORIGIN_STEP)
    records = []

    for n_origin, k in enumerate(origins, start=1):
        train = y.iloc[:k]
        actual = np.exp(y.iloc[k:k + H_MAX].to_numpy())
        exog_train, exog_future = dummies.iloc[:k], dummies.iloc[k:k + H_MAX]

        # MASE scale: the mean absolute twelve month change in the TRAINING
        # sample only. Computing it from the training data at each origin is
        # what keeps the measure free of look ahead bias.
        levels = np.exp(train.to_numpy())
        scale = np.mean(np.abs(levels[12:] - levels[:-12]))

        for name, order, seasonal, use_dummies in MODELS[good]:
            if order is None:
                # Random walk: the forecast at every horizon is the last price.
                forecast = np.repeat(np.exp(train.iloc[-1]), H_MAX)
            else:
                try:
                    fitted = SARIMAX(
                        train, exog=(exog_train if use_dummies else None),
                        order=order, seasonal_order=seasonal, trend="c"
                    ).fit(disp=False, maxiter=250)
                    forecast = np.exp(fitted.get_forecast(
                        H_MAX, exog=(exog_future if use_dummies else None)
                    ).predicted_mean.to_numpy())
                except Exception:
                    # A model that will not converge at one origin falls back to
                    # the no change forecast, so the panel stays balanced and
                    # one failure cannot flatter the model by dropping a hard
                    # origin from its average.
                    forecast = np.repeat(np.exp(train.iloc[-1]), H_MAX)

            for h in HORIZONS:
                records.append({
                    "model": name, "h": h, "origin": str(y.index[k - 1]),
                    "err": actual[h - 1] - forecast[h - 1], "scale": scale,
                })

        if n_origin % 20 == 0:
            print(f"      {n_origin}/{len(origins)} origins", flush=True)

    print(f"    {len(origins)} origins, "
          f"{y.index[FIRST_ORIGIN - 1]} to {y.index[list(origins)[-1] - 1]}")
    return pd.DataFrame(records)


def summarise(good, errors) -> pd.DataFrame:
    """Turn the error panel into the MASE table for one series."""
    rows = []
    benchmark = {
        h: errors[(errors.model == "Random walk") & (errors.h == h)]
        .sort_values("origin")
        for h in HORIZONS
    }
    for name, *_ in MODELS[good]:
        row = {"Good": good.capitalize(), "Method": name}
        for h in HORIZONS:
            sub = errors[(errors.model == name) & (errors.h == h)].sort_values("origin")
            mase = float(np.mean(np.abs(sub.err.to_numpy()) / sub.scale.to_numpy()))
            mae = float(np.mean(np.abs(sub.err.to_numpy())))
            marker = ""
            if name != "Random walk":
                stat, pval = diebold_mariano(
                    np.abs(sub.err.to_numpy()),
                    np.abs(benchmark[h].err.to_numpy()), h)
                if pval < 0.05:
                    # A dagger marks a difference that is significant and in the
                    # WRONG direction, meaning worse than the random walk.
                    marker = "*" if stat < 0 else "+"
            row[f"MASE h={h}"] = round(mase, 3)
            row[f"MAE h={h} ($)"] = round(mae, 3)
            row[f"sig h={h}"] = marker
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    banner("09  FORECAST COMPARISON  (paper Table 8)")
    ensure_dirs()
    prices = load_prices()
    dummies = monthly_dummies(prices.index)

    tables = []
    for good in ("eggs", "milk"):
        print(f"\n  {good.upper()}")
        errors = run_one_series(good, prices, dummies)
        path = os.path.join(OUT_TAB, f"forecast_errors_{good}.csv")
        errors.to_csv(path, index=False)
        print(f"    wrote {path}")
        tables.append(summarise(good, errors))

    table8 = pd.concat(tables, ignore_index=True)
    print("\nTable 8: forecast accuracy")
    print(table8.to_string(index=False))
    write_table("table8_mase", table8)

    print("\n  Reading: * marks a model significantly BETTER than the random")
    print("  walk at 5 percent, + marks one significantly WORSE. Lower MASE is")
    print("  better and 1.00 equals an in sample seasonal naive forecast.")
    print("\n  Done. This was the last script.")


if __name__ == "__main__":
    main()
