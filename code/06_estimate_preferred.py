"""
06_estimate_preferred.py
================================================================================
PURPOSE
    Estimate the preferred model for each series, bootstrap a confidence
    interval for psi(1), and save the bootstrap draws for the next script to
    reuse. Produces Table 6 of the paper.

    The preferred specifications, justified in 04_seasonality.py and
    05_model_selection.py, are:

      eggs : ARIMA(0,1,2) with eleven monthly dummies
      milk : ARIMA(2,1,3) with no seasonal treatment

    WHY A BOOTSTRAP. psi(1) is a nonlinear function of several estimated
    coefficients, so there is no standard error to read off the regression
    output. The procedure used here is a parametric bootstrap with residual
    resampling:

      1. fit the model and keep its residuals,
      2. draw 319 residuals with replacement and simulate a new series from the
         fitted model driven by those draws,
      3. re estimate the same specification on the simulated series and
         recompute psi(1),
      4. repeat 1,000 times and take the 2.5th and 97.5th percentiles.

    Resampling the residuals rather than drawing from a normal distribution
    matters here, because both series have fat tailed residuals: milk's excess
    kurtosis is above nine.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/table6_preferred.csv / .tex     (paper Table 6)
    output/bootstrap_irf.npz                      draws reused by script 08

RUN TIME
    About eight to twelve minutes for 1,000 replications on both series.

USAGE
    python code/06_estimate_preferred.py
================================================================================
"""

import os

import numpy as np
import pandas as pd

from utils import (ROOT, SEED, banner, ensure_dirs, fit_arima, ljung_box_p,
                   load_prices, monthly_dummies, psi1, write_table)

# (order, uses monthly dummies) for each series.
PREFERRED = {
    "eggs": ((0, 1, 2), True),
    "milk": ((2, 1, 3), False),
}

N_BOOT = 1000       # replications
H_MAX = 24          # impulse response horizon stored, in months


def bootstrap_irf(res, y, exog, order, n_boot=N_BOOT, h_max=H_MAX):
    """Bootstrap the impulse response and psi(1) of one fitted model.

    Parameters
    ----------
    res : statsmodels results object
        The fitted preferred model.
    y : pandas.Series
        The log price level the model was fitted to.
    exog : pandas.DataFrame or None
        Monthly dummies, or None.
    order : tuple
        The (p, d, q) order, refitted identically on each replication.
    n_boot : int, optional
    h_max : int, optional

    Returns
    -------
    tuple
        ``(point, draws, shock_sd)`` where ``point`` is the impulse response of
        the estimated model in percent, ``draws`` has shape
        ``(n_successful, h_max + 1)``, and ``shock_sd`` is the estimated shock
        standard deviation as a fraction.

    Notes
    -----
    Each replication is started from the original estimates
    (``start_params``), which keeps the optimiser in the same region of the
    likelihood and stops a handful of draws from wandering to a different local
    optimum. Replications that fail to converge are dropped, so the number of
    usable draws can be slightly under ``n_boot``.
    """
    rng = np.random.default_rng(SEED)
    shock_sd = float(np.sqrt(res.params["sigma2"]))

    # Responses are scaled by the shock standard deviation and by 100 so they
    # read as the percentage effect of a one standard deviation shock.
    point = res.impulse_responses(steps=h_max, cumulative=False).values * shock_sd * 100

    # The first thirteen residuals are discarded because the diffuse Kalman
    # filter start up makes them unreliable; the rest are demeaned so the
    # resampled shocks have mean zero by construction.
    resid = np.asarray(res.resid[13:], dtype=float)
    resid = resid - resid.mean()
    start = res.params.values

    # The simulation must start from a FIXED initial state. If initial_state is
    # left at its default, statsmodels draws the starting state at random from
    # the global numpy generator, which is not the seeded generator used here,
    # so the whole bootstrap would be irreproducible even with SEED fixed.
    # Starting from zeros shifts each simulated series by a constant in logs,
    # which the differencing and the refitted constant absorb, so it changes
    # nothing about the estimated ARMA dynamics.
    initial_state = np.zeros(res.model.k_states)

    draws = []
    for i in range(n_boot):
        shocks = rng.choice(resid, size=len(y), replace=True).reshape(-1, 1)
        simulated = res.simulate(nsimulations=len(y), exog=exog,
                                 state_shocks=shocks,
                                 initial_state=initial_state)
        try:
            refit = fit_arima_warm(pd.Series(simulated, index=y.index),
                                   order, exog, start)
            sd_b = float(np.sqrt(refit.params["sigma2"]))
            draws.append(
                refit.impulse_responses(steps=h_max, cumulative=False).values
                * sd_b * 100
            )
        except Exception:
            continue
        if (i + 1) % 250 == 0:
            print(f"      {i + 1}/{n_boot} replications", flush=True)

    return point, np.array(draws), shock_sd


def fit_arima_warm(y, order, exog, start_params):
    """Refit a specification from given starting values.

    A thin wrapper used only by the bootstrap. ``maxiter`` is lower than in
    :func:`utils.fit_arima` because the warm start means few iterations are
    needed, and 1,000 refits at full iteration count would be slow for no gain.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y, exog=exog, order=order, trend="c").fit(
        disp=False, maxiter=120, start_params=start_params
    )


def main() -> None:
    banner("06  PREFERRED MODELS AND BOOTSTRAP  (paper Table 6)")
    ensure_dirs()
    prices = load_prices()
    dummies = monthly_dummies(prices.index)

    store = {}
    coefficients = {}
    for good, (order, use_dummies) in PREFERRED.items():
        y = np.log(prices[good])
        exog = dummies if use_dummies else None
        res = fit_arima(y, order, exog=exog)

        name = f"ARIMA{order}" + (" + monthly dummies" if use_dummies else "")
        print(f"\n  {good.upper()}  {name}")
        arma_names = [f"ar.L{i}" for i in range(1, order[0] + 1)] + \
                     [f"ma.L{i}" for i in range(1, order[2] + 1)]
        coefficients[good] = {
            n: (res.params[n], res.bse[n], res.pvalues[n]) for n in arma_names
        }
        for n in arma_names:
            value, se, pval = coefficients[good][n]
            print(f"    {n:7s} {value:+.4f}   se {se:.4f}   p = {pval:.3f}")

        model_df = order[0] + order[2]
        lb12 = ljung_box_p(res, lags=12, model_df=model_df)
        lb24 = ljung_box_p(res, lags=24, model_df=model_df)
        print(f"    Ljung Box p: 12 lags {lb12:.3f}, 24 lags {lb24:.3f}")

        print(f"    bootstrapping {N_BOOT} replications ...", flush=True)
        point, draws, shock_sd = bootstrap_irf(res, y, exog, order)
        psi_point = psi1(res)
        psi_draws = draws[:, -1] / (shock_sd * 100)
        lo, hi = np.percentile(psi_draws, [2.5, 97.5])
        print(f"    {len(draws)} replications usable")
        print(f"    shock sd = {100 * shock_sd:.2f}%  "
              f"psi(1) = {psi_point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

        store[good] = {
            "point": point, "draws": draws, "shock_sd": shock_sd,
            "psi1": psi_point, "psi_lo": lo, "psi_hi": hi,
            "lb12": lb12, "lb24": lb24, "name": name,
        }

    # ------------------------------------------------------------------
    # Table 6: the two preferred models side by side.
    # ------------------------------------------------------------------
    rows = []
    param_order = ["ar.L1", "ar.L2", "ma.L1", "ma.L2", "ma.L3"]
    greek = {"ar.L1": "phi_1", "ar.L2": "phi_2",
             "ma.L1": "theta_1", "ma.L2": "theta_2", "ma.L3": "theta_3"}
    for name in param_order:
        row = {"Parameter": greek[name]}
        for good in ("eggs", "milk"):
            if name in coefficients[good]:
                value, se, pval = coefficients[good][name]
                stars = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
                row[good.capitalize()] = f"{value:+.3f}{stars} ({se:.3f})"
            else:
                row[good.capitalize()] = ""
        rows.append(row)

    def add(label, fmt):
        rows.append({"Parameter": label,
                     "Eggs": fmt("eggs"), "Milk": fmt("milk")})

    add("Specification", lambda g: store[g]["name"])
    add("Shock standard deviation (%)",
        lambda g: f"{100 * store[g]['shock_sd']:.2f}")
    add("psi(1)", lambda g: f"{store[g]['psi1']:.3f}")
    add("95% bootstrap interval",
        lambda g: f"[{store[g]['psi_lo']:.3f}, {store[g]['psi_hi']:.3f}]")
    add("Ljung Box p, 12 lags", lambda g: f"{store[g]['lb12']:.3f}")
    add("Ljung Box p, 24 lags", lambda g: f"{store[g]['lb24']:.3f}")
    add("Observations", lambda g: "319")

    table6 = pd.DataFrame(rows)
    print("\nTable 6: preferred models")
    print(table6.to_string(index=False))
    write_table("table6_preferred", table6)

    # Save the draws so 08_impulse_responses.py does not repeat the bootstrap.
    out = os.path.join(ROOT, "output", "bootstrap_irf.npz")
    np.savez(out,
             eggs_point=store["eggs"]["point"], eggs_draws=store["eggs"]["draws"],
             milk_point=store["milk"]["point"], milk_draws=store["milk"]["draws"],
             eggs_sd=store["eggs"]["shock_sd"], milk_sd=store["milk"]["shock_sd"])
    print(f"  wrote {out}")
    print("\n  Done. Next step: python code/07_robustness_psi.py")


if __name__ == "__main__":
    main()
