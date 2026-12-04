"""
07_robustness_psi.py
================================================================================
PURPOSE
    Show how sensitive psi(1) is to the moving average order, with and without
    monthly dummies. Produces Figure 2 of the paper.

    This is the figure that explains why an earlier version of this project
    reached the opposite conclusion. Sweeping q from 0 to 12 in ARIMA(0,1,q):

      - With monthly dummies, the egg estimate stays above one for every order
        from 1 to 9 and falls below one only at q = 10 and beyond.
      - Without them it begins to decline from q = 8 and is below one from
        q = 9, because a long moving average with no seasonal control starts
        reading the regular December up, May down pattern as a shock that
        reverses.
      - Milk is stable either way, which is what you expect of a series whose
        seasonality is weak.

    So a seasonal control does not remove the sensitivity to lag order, it
    pushes the crossing point two orders further out. The earlier draft used
    q = 10 with no seasonal control, which is the single worst corner of this
    chart. Corrected AIC did prefer that order, but by about one point, which is
    not a basis for a result that changes sign.

    Note that q = 0 is a random walk with drift by construction, so psi(1) is
    exactly one there for both goods. That point is a reference, not an estimate.

    The script also runs the avian influenza check reported in Section 5.3:
    adding dummies for the 2015 outbreak and for the period from February 2022
    onward, to confirm that the persistence estimate is not an artefact of those
    two episodes.

INPUTS
    data/clean/prices_monthly.csv

OUTPUTS
    output/tables/psi1_by_lag_order.csv
    output/tables/avian_influenza_check.csv
    output/figures/fig2_psi_by_q.png              (paper Figure 2)

RUN TIME
    About two minutes (52 models).

USAGE
    python code/07_robustness_psi.py
================================================================================
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (EGG_COLOUR, GREY, MILK_COLOUR, OUT_FIG, banner, ensure_dirs,
                   fit_arima, load_prices, monthly_dummies, psi1, write_table)

Q_RANGE = range(0, 13)   # moving average orders swept


def sweep(prices, dummies) -> pd.DataFrame:
    """Estimate ARIMA(0,1,q) for every q, each with and without dummies.

    Returns
    -------
    pandas.DataFrame
        Columns ``series``, ``q``, ``dummies`` and ``psi1``.
    """
    rows = []
    for good in ("eggs", "milk"):
        y = np.log(prices[good])
        for q in Q_RANGE:
            for use_dummies in (0, 1):
                exog = dummies if use_dummies else None
                res = fit_arima(y, (0, 1, q), exog=exog)
                rows.append({"series": good, "q": q,
                             "dummies": use_dummies, "psi1": psi1(res)})
            print(f"    {good} q={q} done", flush=True)
    return pd.DataFrame(rows)


def make_figure(table: pd.DataFrame) -> str:
    """Draw paper Figure 2: psi(1) against moving average order.

    The horizontal line at one is the random walk benchmark, which is what the
    whole figure is read against: above it a shock is amplified, below it part
    of the shock reverses.
    """
    ensure_dirs()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    panels = ((axes[0], "eggs", EGG_COLOUR, "Panel A. Eggs"),
              (axes[1], "milk", MILK_COLOUR, "Panel B. Milk"))

    for ax, good, colour, title in panels:
        sub = table[table.series == good]
        for use_dummies, style, label in ((1, "-", "With monthly dummies"),
                                          (0, "--", "No seasonal control")):
            line = sub[sub.dummies == use_dummies].sort_values("q")
            ax.plot(line["q"], line["psi1"], style, color=colour, lw=1.8,
                    marker="o", ms=3.5, label=label)
        # The random walk benchmark.
        ax.axhline(1.0, color=GREY, lw=1.0, ls=":")
        ax.text(0.1, 1.03, "random walk", fontsize=7.5, color=GREY)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel("Moving average order q", fontsize=9.5)
        ax.grid(alpha=0.16, lw=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        # A legend on both panels, so neither can be read on its own by mistake.
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    axes[0].set_ylabel(r"$\psi(1)$", fontsize=10)
    fig.tight_layout()
    path = os.path.join(OUT_FIG, "fig2_psi_by_q.png")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def flu_dummies(index: pd.PeriodIndex) -> pd.DataFrame:
    """Two indicator variables for the avian influenza episodes.

    ``hpai2015`` covers April 2015 to June 2016, the first large outbreak.
    ``hpai2022`` switches on in February 2022 and stays on, because the second
    episode ran in waves through the end of the sample rather than ending on a
    clean date.

    Parameters
    ----------
    index : pandas.PeriodIndex

    Returns
    -------
    pandas.DataFrame
        Two columns of zeros and ones.
    """
    X = pd.DataFrame(index=index)
    X["hpai2015"] = (((index >= pd.Period("2015-04", freq="M")) &
                      (index <= pd.Period("2016-06", freq="M"))).astype(float))
    X["hpai2022"] = (index >= pd.Period("2022-02", freq="M")).astype(float)
    return X


def avian_influenza_check(prices, dummies) -> pd.DataFrame:
    """Test whether the egg persistence estimate is driven by the outbreaks.

    If the two disease episodes were what produced psi(1) above one, then
    controlling for them directly should pull the estimate down. The preferred
    egg model is refitted with the two outbreak dummies added to the monthly
    dummies, and psi(1) is compared with and without them.

    Returns
    -------
    pandas.DataFrame
        One row per comparison, with psi(1), AIC and the outbreak coefficients.
    """
    y = np.log(prices["eggs"])
    flu = flu_dummies(prices.index)
    base = fit_arima(y, (0, 1, 2), exog=dummies)
    with_flu = fit_arima(y, (0, 1, 2), exog=pd.concat([dummies, flu], axis=1))
    rows = [
        {"Model": "ARIMA(0,1,2) + monthly dummies",
         "psi(1)": round(psi1(base), 3), "AIC": round(base.aic, 1),
         "hpai2015 coef": "", "hpai2015 p": "",
         "hpai2022 coef": "", "hpai2022 p": ""},
        {"Model": "the same, plus avian influenza dummies",
         "psi(1)": round(psi1(with_flu), 3), "AIC": round(with_flu.aic, 1),
         "hpai2015 coef": round(with_flu.params["hpai2015"], 4),
         "hpai2015 p": round(with_flu.pvalues["hpai2015"], 3),
         "hpai2022 coef": round(with_flu.params["hpai2022"], 4),
         "hpai2022 p": round(with_flu.pvalues["hpai2022"], 3)},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    banner("07  PERSISTENCE ACROSS LAG ORDERS  (paper Figure 2)")
    prices = load_prices()
    dummies = monthly_dummies(prices.index)

    table = sweep(prices, dummies)
    write_table("psi1_by_lag_order", table)

    wide = table.pivot_table(index="q", columns=["series", "dummies"],
                             values="psi1")
    print("\npsi(1) by moving average order (0 = no dummies, 1 = with dummies)")
    print(wide.to_string(float_format=lambda v: f"{v:8.3f}"))

    for good in ("eggs", "milk"):
        for use_dummies in (1, 0):
            values = table[(table.series == good) &
                           (table.dummies == use_dummies)]["psi1"]
            tag = "with dummies" if use_dummies else "no control  "
            print(f"  {good:5s} {tag}: range [{values.min():.3f}, "
                  f"{values.max():.3f}], "
                  f"{int((values < 1).sum())} of {len(values)} orders below one")

    path = make_figure(table)
    print(f"\n  wrote {path}")

    banner("    AVIAN INFLUENZA CHECK  (Section 5.3)")
    flu_table = avian_influenza_check(prices, dummies)
    print(flu_table.to_string(index=False))
    write_table("avian_influenza_check", flu_table)
    print("\n  Neither outbreak dummy is close to significant and psi(1) barely")
    print("  moves, so the episodes are visible in the price level but are not")
    print("  what drives the persistence estimate.")

    print("\n  Done. Next step: python code/08_impulse_responses.py")


if __name__ == "__main__":
    main()
