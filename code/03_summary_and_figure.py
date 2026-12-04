"""
03_summary_and_figure.py
================================================================================
PURPOSE
    Describe the two series before any model is fitted. Produces Table 3 and
    Figure 1 of the paper, plus the F tests for seasonality quoted in Section 3.2.

    The point of the table is the contrast it sets up: eggs are far more spread
    out than milk in both the level and the monthly change, the egg level is
    strongly right skewed because it sits low and spikes, and the correlation
    between the two series' monthly changes is near zero, which is what lets the
    two sets of estimates later be compared as if they were independent.

INPUTS
    data/clean/prices_monthly.csv
    data/clean/log_changes_monthly.csv

OUTPUTS
    output/tables/table3_summary.csv / .tex      (paper Table 3)
    output/tables/seasonality_f_tests.csv        (the F tests quoted in text)
    output/figures/fig1_raw_series.png           (paper Figure 1)

USAGE
    python code/03_summary_and_figure.py
================================================================================
"""

import os

import matplotlib
matplotlib.use("Agg")  # no display in a headless environment
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import stats

from utils import (EGG_COLOUR, GREY, MILK_COLOUR, OUT_FIG, banner, ensure_dirs,
                   load_prices, log_changes, write_table)


def describe(levels: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Build paper Table 3 from the levels and the monthly log changes.

    Statistics that do not mean anything for a differenced series, such as the
    coefficient of variation of a variable that averages near zero, are left out
    rather than reported as misleading numbers.
    """
    rows = []

    def add(label, egg_lvl, milk_lvl, egg_chg, milk_chg):
        rows.append({"Statistic": label,
                     "Eggs, level ($/dozen)": egg_lvl,
                     "Milk, level ($/gallon)": milk_lvl,
                     "Eggs, log change (%)": egg_chg,
                     "Milk, log change (%)": milk_chg})

    el, ml = levels["eggs"], levels["milk"]
    ec, mc = changes["d_log_eggs"], changes["d_log_milk"]

    add("Observations", len(el), len(ml), len(ec), len(mc))
    add("Mean", el.mean(), ml.mean(), ec.mean(), mc.mean())
    add("Median", el.median(), ml.median(), np.nan, np.nan)
    add("Standard deviation", el.std(), ml.std(), ec.std(), mc.std())
    # Coefficient of variation is reported only for the levels: for the changes
    # the mean is close to zero, so the ratio would be unstable and meaningless.
    add("Coefficient of variation (%)",
        100 * el.std() / el.mean(), 100 * ml.std() / ml.mean(), np.nan, np.nan)
    add("Minimum", el.min(), ml.min(), ec.min(), mc.min())
    add("Maximum", el.max(), ml.max(), ec.max(), mc.max())
    add("Skewness", stats.skew(el), stats.skew(ml), stats.skew(ec), stats.skew(mc))
    # Fisher's definition: 0 for a normal distribution.
    add("Excess kurtosis", stats.kurtosis(el), stats.kurtosis(ml),
        stats.kurtosis(ec), stats.kurtosis(mc))
    add("Autocorrelation, lag 1", np.nan, np.nan, ec.autocorr(1), mc.autocorr(1))
    add("Autocorrelation, lag 2", np.nan, np.nan, ec.autocorr(2), mc.autocorr(2))

    return pd.DataFrame(rows)


def seasonality_f_tests(changes: pd.DataFrame) -> pd.DataFrame:
    """One way ANOVA of monthly log changes on calendar month.

    This is the formal version of "egg prices have a seasonal pattern". The null
    is that all twelve calendar month means are equal; rejecting it says the
    average monthly change depends on which month it is. The result decides,
    in Section 5.1, whether a series needs a seasonal treatment at all.

    Returns
    -------
    pandas.DataFrame
        One row per good: F statistic, p-value, and the highest and lowest
        calendar month means.
    """
    rows = []
    months = changes.index.month
    for good, col in (("Eggs", "d_log_eggs"), ("Milk", "d_log_milk")):
        groups = [changes[col][months == m].to_numpy() for m in range(1, 13)]
        f_stat, p_val = stats.f_oneway(*groups)
        means = pd.Series([g.mean() for g in groups], index=range(1, 13))
        rows.append({
            "Series": good,
            "F statistic": round(f_stat, 3),
            "p value": round(p_val, 5),
            "Highest month": int(means.idxmax()),
            "Highest month mean (%)": round(means.max(), 3),
            "Lowest month": int(means.idxmin()),
            "Lowest month mean (%)": round(means.min(), 3),
        })
    return pd.DataFrame(rows)


def make_figure(levels: pd.DataFrame) -> str:
    """Draw paper Figure 1: both price series on a shared dollar axis.

    The two goods are plotted in separate panels but on an IDENTICAL y axis.
    That is deliberate. Eggs and milk are sold in different units, so plotting
    them on one axis or on two independent axes would both distort the thing the
    figure exists to show, which is that egg prices swing far more widely than
    milk prices. A shared axis makes the comparison honest.

    Returns
    -------
    str
        Path of the saved figure.
    """
    ensure_dirs()
    t = levels.index.to_timestamp()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)

    panels = (
        (axes[0], "eggs", EGG_COLOUR, "Panel A. Eggs, US dollars per dozen"),
        (axes[1], "milk", MILK_COLOUR, "Panel B. Milk, US dollars per gallon"),
    )
    for ax, good, colour, title in panels:
        y = levels[good]
        ax.plot(t, y.to_numpy(), color=colour, lw=1.6)
        # Sample mean, as a reference line the eye can use in both panels.
        ax.axhline(y.mean(), color=GREY, lw=0.9, ls="--")
        ax.text(t[3], y.mean(), f" mean \\${y.mean():,.2f}", fontsize=8,
                color=GREY, va="bottom")
        # Mark and label the sample maximum, which is the event each panel is
        # really about: the 2025 egg spike and milk's slow climb.
        peak = y.idxmax()
        ax.plot(peak.to_timestamp(), y.max(), "o", color=colour, ms=5)
        ax.annotate(f"\\${y.max():,.2f}\n{peak}",
                    xy=(peak.to_timestamp(), y.max()),
                    xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=8.5, color=colour)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel("Month", fontsize=9.5)
        ax.grid(alpha=0.16, lw=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # A single shared scale from zero to just above the egg peak.
    axes[0].set_ylim(0, 7.2)
    axes[0].yaxis.set_major_locator(MultipleLocator(1))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v:,.0f}"))
    axes[0].set_ylabel("US dollars", fontsize=9.5)

    fig.tight_layout()
    path = os.path.join(OUT_FIG, "fig1_raw_series.png")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    banner("03  SUMMARY STATISTICS AND FIGURE 1  (paper Table 3, Figure 1)")
    levels = load_prices()
    changes = log_changes()

    table3 = describe(levels, changes)
    print("\nTable 3: summary statistics")
    print(table3.to_string(index=False, na_rep="n.a."))
    write_table("table3_summary", table3)

    corr = changes["d_log_eggs"].corr(changes["d_log_milk"])
    print(f"\n  Correlation between the two monthly log changes: {corr:.3f}")
    print("  Near zero, so the two series are driven by different forces and the")
    print("  two sets of estimates can be compared as independent.")

    ftests = seasonality_f_tests(changes)
    print("\nSeasonality F tests (quoted in Section 3.2):")
    print(ftests.to_string(index=False))
    write_table("seasonality_f_tests", ftests)

    path = make_figure(levels)
    print(f"\n  wrote {path}")
    print("\n  Done. Next step: python code/04_seasonality.py")


if __name__ == "__main__":
    main()
