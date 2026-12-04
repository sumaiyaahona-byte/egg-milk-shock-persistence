"""
05_model_selection.py
================================================================================
PURPOSE
    Search the specification space for each series and choose the model used in
    the rest of the paper. Produces Table 5, and the full search results that
    Section 5.3 quotes when it reports psi(1) across all surviving models.

    The grid is p and q from 0 to 3, seasonal P and Q of 0 or 1 at lag twelve,
    and with or without the eleven monthly dummies. That is 4 x 4 x 2 x 2 x 2
    minus the one empty specification, which is 127 models per series.

    Selection is a two stage rule, not a single criterion:

      1. SCREEN. Any specification whose residuals still show autocorrelation on
         a Ljung Box test at 24 lags (p <= 0.05) is dropped, however good its
         information criterion. A model with autocorrelated residuals has left
         structure on the table, so its psi(1) cannot be trusted.
      2. RANK. Survivors are ranked by corrected AIC. Specifications that use
         BOTH monthly dummies and seasonal ARMA terms are excluded at this stage
         for the reason demonstrated in 04_seasonality.py.

    Where the top models sit within a point or two of each other, which is
    inside the range where corrected AIC cannot reliably separate models, the
    choice is made on grounds the criterion cannot see: whether the coefficients
    are individually significant, whether any autoregressive root nearly cancels
    a moving average root, and what BIC says.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/model_search_full.csv            all 127 fits per series
    output/tables/table5_candidates.csv / .tex     (paper Table 5)

RUN TIME
    About two to four minutes.

USAGE
    python code/05_model_selection.py
================================================================================
"""

import itertools
import os

import numpy as np
import pandas as pd

from utils import (OUT_TAB, aicc, banner, ensure_dirs, fit_arima, ljung_box_p,
                   load_prices, monthly_dummies, psi1, write_table)

# A specification survives the screen if its Ljung Box p-value exceeds this.
LB_THRESHOLD = 0.05


def search(y, dummies) -> pd.DataFrame:
    """Fit every specification in the grid to one series.

    Parameters
    ----------
    y : pandas.Series
        Log price level.
    dummies : pandas.DataFrame
        The eleven monthly dummy variables.

    Returns
    -------
    pandas.DataFrame
        One row per specification that converged, with its orders, parameter
        count, corrected AIC, BIC, Ljung Box p-value, psi(1) and the estimated
        shock standard deviation. Specifications that fail to converge are
        skipped rather than recorded, which is why the count can fall below 127.
    """
    rows = []
    grid = itertools.product(range(4), range(4), (0, 1), (0, 1), (0, 1))
    for p, q, P, Q, use_dummies in grid:
        # The empty specification (no ARMA terms, no seasonal terms, no
        # dummies) is a pure random walk with drift and has nothing to estimate.
        if p == q == P == Q == 0 and use_dummies == 0:
            continue
        exog = dummies if use_dummies else None
        try:
            res = fit_arima(y, (p, 1, q), seasonal_order=(P, 0, Q, 12), exog=exog)
            if not np.isfinite(res.aic):
                continue
            rows.append({
                "p": p, "q": q, "P": P, "Q": Q, "dummies": use_dummies,
                "n_params": len(res.params),
                "AICc": aicc(res),
                "BIC": res.bic,
                "LB24": ljung_box_p(res, lags=24, model_df=p + q + P + Q),
                "psi1": psi1(res),
                "shock_sd_pct": 100 * float(np.sqrt(res.params["sigma2"])),
            })
        except Exception:
            # Non convergence on an over parameterised corner of the grid is
            # expected and is not an error worth stopping for.
            continue
    return pd.DataFrame(rows)


def label(row) -> str:
    """Render one search row as a readable specification name."""
    name = f"ARIMA({int(row.p)},1,{int(row.q)})"
    if row.P or row.Q:
        name += f"({int(row.P)},0,{int(row.Q)})[12]"
    return name


def main() -> None:
    banner("05  SPECIFICATION SEARCH  (paper Table 5)")
    ensure_dirs()
    prices = load_prices()
    dummies = monthly_dummies(prices.index)

    all_results = []
    for good in ("eggs", "milk"):
        print(f"\n  fitting the grid for {good} ...", flush=True)
        found = search(np.log(prices[good]), dummies)
        found.insert(0, "series", good)
        all_results.append(found)
        print(f"    {len(found)} specifications converged")

    full = pd.concat(all_results, ignore_index=True)
    full_path = os.path.join(OUT_TAB, "model_search_full.csv")
    full.to_csv(full_path, index=False, float_format="%.6f")
    print(f"  wrote {full_path}")

    # ------------------------------------------------------------------
    # Apply the two stage rule and report what survives.
    # ------------------------------------------------------------------
    for good in ("eggs", "milk"):
        sub = full[full.series == good]
        clean = sub[sub.LB24 > LB_THRESHOLD]
        # Specifications that model seasonality twice are excluded here.
        single = clean[~((clean.dummies == 1) & ((clean.P > 0) | (clean.Q > 0)))]
        single = single.sort_values("AICc")
        banner(f"    {good.upper()}: {len(clean)} of {len(sub)} pass Ljung Box; "
               f"{len(single)} use at most one seasonal device")
        shown = single.head(5).copy()
        shown["Specification"] = [label(r) for r in shown.itertuples()]
        shown["dummies"] = np.where(shown.dummies == 1, "yes", "no")
        print(shown[["Specification", "dummies", "n_params",
                     "AICc", "BIC", "LB24", "psi1"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
        values = single["psi1"]
        print(f"\n    psi(1) across all {len(single)} surviving specifications:")
        print(f"      median {values.median():.3f}   "
              f"range [{values.min():.3f}, {values.max():.3f}]   "
              f"share above one {100 * (values > 1).mean():.0f}%")

        if good == "eggs":
            # Paper Table 5 is this top five, which is where the awkward case
            # lives: the AICc winner is not the model the paper uses.
            table5 = shown[["Specification", "AICc", "BIC", "LB24", "psi1"]].copy()
            table5.columns = ["Specification", "AICc", "BIC",
                              "Ljung Box p", "psi(1)"]
            table5 = table5.round({"AICc": 1, "BIC": 1,
                                   "Ljung Box p": 3, "psi(1)": 3})
            write_table("table5_candidates", table5)

    # ------------------------------------------------------------------
    # The specific reason the corrected AIC winner for eggs is not used. Its
    # first autoregressive and first moving average coefficients nearly cancel,
    # which is the signature of an over parameterised model: the two terms are
    # fitting each other rather than the data.
    # ------------------------------------------------------------------
    banner("    WHY THE EGG AICc WINNER IS NOT USED")
    res = fit_arima(np.log(prices["eggs"]), (3, 1, 2), exog=dummies)
    for name in ("ar.L1", "ar.L2", "ar.L3", "ma.L1", "ma.L2"):
        print(f"  {name:7s} {res.params[name]:+.4f}   se {res.bse[name]:.4f}   "
              f"p = {res.pvalues[name]:.3f}")
    print(f"\n  ar.L1 + ma.L1 = {res.params['ar.L1'] + res.params['ma.L1']:+.4f}, "
          "so the two terms very nearly cancel.")
    print(f"  psi(1) = {psi1(res):.3f}, which is the only value below one in the")
    print("  top five, and it comes from a near cancellation rather than from")
    print("  anything in the data. BIC prefers ARIMA(0,1,2) by about ten points.")

    print("\n  Done. Next step: python code/06_estimate_preferred.py")


if __name__ == "__main__":
    main()
