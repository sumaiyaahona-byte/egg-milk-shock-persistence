"""
10_appendix.py
================================================================================
PURPOSE
    Produce the supporting material in the paper's appendix: the correlogram
    diagnostics, the full top of the specification search, and the forecast
    comparison expressed in dollars rather than in scaled units.

    FIGURE A1 is the visual version of two arguments made in the main text. The
    ACF of the differenced egg log price has clear spikes at lags 12 and 24,
    which is the seasonality that Section 5.1 is about. The milk ACF has a
    single spike at lag 1, which is the short run momentum its autoregressive
    terms pick up. The residual panels show that neither preferred model leaves
    autocorrelation behind, which is the same thing the Ljung Box p-values say
    numerically.

    These plots are a CHECK, not the identification method. The models were
    chosen by a grid search with a Ljung Box screen, not by reading lag orders
    off a correlogram by eye.

    TABLE A1 lists the ten best specifications per series rather than the five
    in Table 5, so a reader can see how little separates them.

    TABLE A2 repeats the forecast comparison in dollars. MASE is used in the
    main text because the two goods are priced in different units and only a
    scale free measure makes the three to one gap between them meaningful, but
    a reader who wants to know what the errors are worth in money should be able
    to find out.

INPUTS
    data/clean/prices_monthly.csv
    output/tables/model_search_full.csv        (from 05)
    output/tables/forecast_errors_*.csv        (from 09)

OUTPUTS
    output/figures/figA1_correlograms.png
    output/tables/tableA1_top_specifications.csv / .tex
    output/tables/tableA2_mae.csv / .tex

USAGE
    python code/10_appendix.py
================================================================================
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from utils import (EGG_COLOUR, MILK_COLOUR, OUT_FIG, OUT_TAB, banner,
                   ensure_dirs, fit_arima, load_prices, log_changes,
                   monthly_dummies, write_table)

# Same preferred specifications as script 06, repeated here so the residual
# panels of Figure A1 come from the models the paper actually uses.
PREFERRED = {"eggs": ((0, 1, 2), True), "milk": ((2, 1, 3), False)}
N_LAGS = 30


def make_correlogram_figure(prices, changes) -> str:
    """Draw Figure A1: ACF and PACF of the log changes, plus residual ACFs.

    A two by three grid. The top row is eggs and the bottom row is milk. The
    columns are the ACF of the differenced log price, its PACF, and the ACF of
    the preferred model's residuals.
    """
    ensure_dirs()
    dummies = monthly_dummies(prices.index)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4))

    for row, (good, colour) in enumerate((("eggs", EGG_COLOUR),
                                          ("milk", MILK_COLOUR))):
        series = changes[f"d_log_{good}"]
        order, use_dummies = PREFERRED[good]
        res = fit_arima(np.log(prices[good]), order,
                        exog=dummies if use_dummies else None)
        # The first 13 residuals are dropped for the same reason as in the
        # Ljung Box test: the diffuse filter start up makes them unreliable.
        resid = pd.Series(np.asarray(res.resid[13:], dtype=float))

        plot_acf(series, lags=N_LAGS, ax=axes[row, 0], color=colour,
                 vlines_kwargs={"colors": colour}, title="")
        plot_pacf(series, lags=N_LAGS, ax=axes[row, 1], color=colour,
                  method="ywm", vlines_kwargs={"colors": colour}, title="")
        plot_acf(resid, lags=N_LAGS, ax=axes[row, 2], color=colour,
                 vlines_kwargs={"colors": colour}, title="")

        label = good.capitalize()
        axes[row, 0].set_title(f"{label}: ACF of monthly log change",
                               fontsize=9.5, loc="left", fontweight="bold")
        axes[row, 1].set_title(f"{label}: PACF of monthly log change",
                               fontsize=9.5, loc="left", fontweight="bold")
        axes[row, 2].set_title(f"{label}: ACF of model residuals",
                               fontsize=9.5, loc="left", fontweight="bold")

        # Mark the seasonal lags, which is the point of the egg panel.
        for lag in (12, 24):
            axes[row, 0].axvline(lag, color="#999999", lw=0.8, ls=":")

        for ax in axes[row]:
            ax.set_xlabel("Lag (months)", fontsize=8.5)
            ax.tick_params(labelsize=8)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

    fig.tight_layout()
    path = os.path.join(OUT_FIG, "figA1_correlograms.png")
    fig.savefig(path, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def top_specifications() -> pd.DataFrame:
    """Build Table A1: the ten best surviving specifications per series."""
    path = os.path.join(OUT_TAB, "model_search_full.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python code/05_model_selection.py` first."
        )
    full = pd.read_csv(path)
    rows = []
    for good in ("eggs", "milk"):
        sub = full[(full.series == good) & (full.LB24 > 0.05)]
        # Same exclusion as Table 5: never both seasonal devices at once.
        sub = sub[~((sub.dummies == 1) & ((sub.P > 0) | (sub.Q > 0)))]
        for _, r in sub.sort_values("AICc").head(10).iterrows():
            name = f"ARIMA({int(r.p)},1,{int(r.q)})"
            if r.P or r.Q:
                name += f"({int(r.P)},0,{int(r.Q)})[12]"
            rows.append({
                "Series": good.capitalize(),
                "Specification": name,
                "Monthly dummies": "yes" if r.dummies else "no",
                "Parameters": int(r.n_params),
                "AICc": round(r.AICc, 1),
                "BIC": round(r.BIC, 1),
                "Ljung Box p": round(r.LB24, 3),
                "psi(1)": round(r.psi1, 3),
            })
    return pd.DataFrame(rows)


def mae_table() -> pd.DataFrame:
    """Build Table A2: the forecast comparison in dollars.

    Mean absolute error, in the units each good is priced in: dollars per dozen
    for eggs and dollars per gallon for milk. These cannot be compared ACROSS
    the two goods, which is exactly why the main text uses MASE.
    """
    rows = []
    for good in ("eggs", "milk"):
        path = os.path.join(OUT_TAB, f"forecast_errors_{good}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run `python code/09_forecast_race.py` first."
            )
        errors = pd.read_csv(path)
        unit = "per dozen" if good == "eggs" else "per gallon"
        for method in errors.model.unique():
            row = {"Good": good.capitalize(), "Method": method, "Units": unit}
            for h in (1, 3, 6, 12):
                sub = errors[(errors.model == method) & (errors.h == h)]
                row[f"MAE h={h}"] = round(float(np.mean(np.abs(sub.err))), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    banner("10  APPENDIX MATERIAL  (Figure A1, Tables A1 and A2)")
    prices = load_prices()
    changes = log_changes()

    path = make_correlogram_figure(prices, changes)
    print(f"  wrote {path}")

    tableA1 = top_specifications()
    print("\nTable A1: ten best specifications per series")
    print(tableA1.to_string(index=False))
    write_table("tableA1_top_specifications", tableA1)

    tableA2 = mae_table()
    print("\nTable A2: forecast accuracy in dollars")
    print(tableA2.to_string(index=False))
    write_table("tableA2_mae", tableA2, float_format="%.4f")

    print("\n  Done. This is the last script.")


if __name__ == "__main__":
    main()
