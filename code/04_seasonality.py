"""
04_seasonality.py
================================================================================
PURPOSE
    Decide how each series' seasonality should be handled, and show that the
    decision changes the headline result. Produces Table 4 of the paper.

    Both series are published without seasonal adjustment and are kept that way,
    so the model has to account for the seasonality itself. There are two
    standard devices:

      monthly dummies   : eleven indicator variables in the differenced
                          equation, which let the average growth rate differ by
                          calendar month. This is DETERMINISTIC seasonality.
      seasonal ARMA     : autoregressive or moving average terms at lag 12,
                          which let the seasonal pattern drift over time. This
                          is STOCHASTIC seasonality.

    This script estimates each series' preferred non seasonal order under all
    four combinations (neither device, dummies only, seasonal ARMA only, both)
    and reports psi(1), the corrected AIC and a Ljung Box p-value for each.

    The "both at once" row matters. It has the best corrected AIC for eggs and
    is nonetheless discarded, because the seasonal moving average coefficient is
    driven to the invertibility boundary and mechanically collapses psi(1). The
    diagnostic printed at the end of this script is the evidence for that claim.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/table4_seasonality.csv / .tex   (paper Table 4)

USAGE
    python code/04_seasonality.py
================================================================================
"""

import numpy as np
import pandas as pd

from utils import (aicc, banner, fit_arima,ljung_box_p, load_prices,
                   monthly_dummies, psi1, write_table)

# The non seasonal order each series ends up using. Held fixed here so that the
# four rows differ only in their seasonal treatment, which is the comparison the
# table is meant to make. Section 05 justifies these orders.
BASE_ORDER = {"eggs": (0, 1, 2), "milk": (2, 1, 3)}

# The four treatments, as (label, seasonal_order, uses monthly dummies).
TREATMENTS = [
    ("Nothing", (0, 0, 0, 0), False),
    ("Monthly dummies", (0, 0, 0, 0), True),
    ("Seasonal ARMA at lag 12", (1, 0, 1, 12), False),
    ("Both at the same time", (1, 0, 1, 12), True),
]


def main() -> None:
    banner("04  HOW SEASONALITY IS HANDLED  (paper Table 4)")
    prices = load_prices()
    dummies = monthly_dummies(prices.index)

    rows = []
    for good, order in BASE_ORDER.items():
        y = np.log(prices[good])
        for label, seasonal, use_dummies in TREATMENTS:
            exog = dummies if use_dummies else None
            res = fit_arima(y, order, seasonal_order=seasonal, exog=exog)
            # Degrees of freedom for Ljung Box count the ARMA terms only, not
            # the dummies, because the dummies are exogenous regressors rather
            # than part of the serial correlation structure.
            model_df = order[0] + order[2] + seasonal[0] + seasonal[2]
            rows.append({
                "Series": good.capitalize(),
                "Base order": f"ARIMA{order}",
                "Seasonality handled by": label,
                "psi(1)": round(psi1(res), 3),
                "AICc": round(aicc(res), 1),
                "Ljung Box p": round(ljung_box_p(res, lags=24, model_df=model_df), 3),
            })

    table4 = pd.DataFrame(rows)
    print("\nTable 4: persistence under four treatments of seasonality")
    print(table4.to_string(index=False))
    write_table("table4_seasonality", table4)

    # ---------------------------------------------------------------------
    # Why the "both at the same time" row is rejected for eggs despite having
    # the best AICc. Modelling seasonality twice pushes the seasonal moving
    # average coefficient onto the invertibility boundary at -0.991. Because
    # psi(1) carries the seasonal moving average polynomial in its NUMERATOR,
    # (1 + Theta) is then almost exactly zero, which drags psi(1) toward zero
    # as arithmetic rather than as a statement about egg markets.
    # ---------------------------------------------------------------------
    banner("    DIAGNOSTIC: why the double seasonality row is discarded")
    res = fit_arima(np.log(prices["eggs"]), (0, 1, 2),
                    seasonal_order=(1, 0, 1, 12), exog=dummies)
    for name in ("ma.L1", "ma.L2", "ar.S.L12", "ma.S.L12"):
        print(f"  {name:10s} {res.params[name]:+.4f}   "
              f"se {res.bse[name]:.4f}   p = {res.pvalues[name]:.3f}")
    theta_s = 1 + res.params["ma.S.L12"]
    phi_s = 1 - res.params["ar.S.L12"]
    print(f"\n  seasonal MA polynomial at L=1:  1 + Theta = {theta_s:+.4f}")
    print(f"  seasonal AR polynomial at L=1:  1 - Phi   = {phi_s:+.4f}")
    print(f"  ratio                                     = {theta_s / phi_s:+.4f}")
    print(f"  psi(1)                                    = {psi1(res):+.4f}")
    print("\n  The seasonal MA coefficient sits on the invertibility boundary and")
    print("  is not significant, so this specification is excluded from Table 5.")

    print("\n  Done. Next step: python code/05_model_selection.py")


if __name__ == "__main__":
    main()
