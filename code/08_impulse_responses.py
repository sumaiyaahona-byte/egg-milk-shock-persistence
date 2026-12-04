"""
08_impulse_responses.py
================================================================================
PURPOSE
    Plot the two impulse responses with bootstrap bands and test whether they
    differ at each horizon. Produces Figure 3 and Table 7 of the paper.

    WHAT THE RESPONSE IS. The models are fitted to the log price level with one
    difference taken inside the state space form, so the impulse response that
    statsmodels reports is already the response of the LEVEL and not of the
    monthly change. Each line answers: after a one standard deviation shock in
    month zero, by what percentage is the price above its previous path h
    months later. The line flattens at psi(1) times the shock size, which is
    the permanent effect.

    WHAT THE DIFFERENCE TABLE DOES. The two series are estimated separately, so
    their bootstrap draws are independent. Their monthly changes correlate at
    only 0.024, which is what justifies treating them that way. The difference
    at each horizon is formed draw by draw, and the reported p-value is the
    two sided bootstrap probability that the difference has the opposite sign.

INPUTS
    output/bootstrap_irf.npz   written by 06_estimate_preferred.py

OUTPUTS
    output/figures/fig3_irf.png                  (paper Figure 3)
    output/tables/table7_irf_difference.csv/.tex (paper Table 7)

USAGE
    python code/08_impulse_responses.py
================================================================================
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (EGG_COLOUR, GREY, MILK_COLOUR, OUT_FIG, ROOT, banner,
                   ensure_dirs, write_table)

# Horizons reported in Table 7, in months after the shock.
REPORT_HORIZONS = (0, 1, 3, 6, 12, 24)


def load_bootstrap():
    """Load the bootstrap draws saved by 06_estimate_preferred.py.

    Raises
    ------
    FileNotFoundError
        With a message naming the script that produces the file.
    """
    path = os.path.join(ROOT, "output", "bootstrap_irf.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python code/06_estimate_preferred.py` first."
        )
    return np.load(path)


def make_figure(store) -> str:
    """Draw paper Figure 3: both impulse responses with 95 percent bands.

    The two panels share a y axis for the same reason Figure 1 does: the gap
    between the two responses is the result, so it must not be hidden by
    independent scaling.
    """
    ensure_dirs()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    panels = (
        (axes[0], "eggs", EGG_COLOUR, "Panel A. Eggs"),
        (axes[1], "milk", MILK_COLOUR, "Panel B. Milk"),
    )
    for ax, good, colour, title in panels:
        point = store[f"{good}_point"]
        draws = store[f"{good}_draws"]
        lower = np.percentile(draws, 2.5, axis=0)
        upper = np.percentile(draws, 97.5, axis=0)
        h = np.arange(len(point))

        ax.fill_between(h, lower, upper, color=colour, alpha=0.18, lw=0)
        ax.plot(h, point, color=colour, lw=2.0)
        ax.axhline(0, color=GREY, lw=0.8)
        # Label the impact effect and the long run level, which are the two
        # numbers the text quotes.
        ax.annotate(f"impact {point[0]:.1f}%", xy=(0, point[0]),
                    xytext=(1.2, point[0] * 0.55), fontsize=8, color=colour)
        ax.annotate(f"long run {point[-1]:.1f}%", xy=(len(point) - 1, point[-1]),
                    xytext=(len(point) - 11, point[-1] * 1.12),
                    fontsize=8, color=colour)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel("Months after the shock", fontsize=9.5)
        ax.grid(alpha=0.16, lw=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel("Percent change in the price level", fontsize=9.5)
    fig.tight_layout()
    path = os.path.join(OUT_FIG, "fig3_irf.png")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def difference_table(store) -> pd.DataFrame:
    """Build paper Table 7: eggs minus milk at each reported horizon.

    The p-value is a two sided bootstrap tail probability: the share of draws
    on the wrong side of zero, doubled. It is not a t test, because the
    difference of two nonlinear functions of estimated coefficients has no
    convenient sampling distribution.
    """
    egg_draws, milk_draws = store["eggs_draws"], store["milk_draws"]
    egg_point, milk_point = store["eggs_point"], store["milk_point"]
    # Replications that failed are dropped inside the bootstrap, so the two
    # arrays can differ in length by a few draws; pair only as many as both have.
    n = min(len(egg_draws), len(milk_draws))

    rows = []
    for h in REPORT_HORIZONS:
        diff = egg_draws[:n, h] - milk_draws[:n, h]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        rows.append({
            "Months after shock": h,
            "Eggs minus milk (pp)": round(egg_point[h] - milk_point[h], 2),
            "95% interval": f"[{lo:+.2f}, {hi:+.2f}]",
            "p value": "<0.001" if p < 0.001 else f"{p:.3f}",
        })
    return pd.DataFrame(rows)


def band_table(store) -> pd.DataFrame:
    """Tabulate the impulse response and its bootstrap band at every horizon.

    Written to output/tables/irf_bands.csv so that anything downstream, in
    particular the Quarto dashboard, can redraw Figure 3 without needing the
    bootstrap draws themselves.

    Returns
    -------
    pandas.DataFrame
        Columns: good, horizon (months), response (percent), lower, upper.
    """
    rows = []
    for good in ("eggs", "milk"):
        point, draws = store[f"{good}_point"], store[f"{good}_draws"]
        for h in range(len(point)):
            rows.append({
                "good": good,
                "horizon": h,
                "response_pct": point[h],
                "lower_pct": np.percentile(draws[:, h], 2.5),
                "upper_pct": np.percentile(draws[:, h], 97.5),
            })
    return pd.DataFrame(rows)


def main() -> None:
    banner("08  IMPULSE RESPONSES  (paper Figure 3, Table 7)")
    store = load_bootstrap()

    for good in ("eggs", "milk"):
        point = store[f"{good}_point"]
        draws = store[f"{good}_draws"]
        sd = float(store[f"{good}_sd"])
        print(f"\n  {good.upper()}   shock sd = {100 * sd:.2f}%   "
              f"{len(draws)} bootstrap replications")
        print(f"    {'h':>3}{'response %':>13}{'95% interval':>24}")
        for h in (0, 1, 2, 3, 6, 12, 24):
            lo = np.percentile(draws[:, h], 2.5)
            hi = np.percentile(draws[:, h], 97.5)
            print(f"    {h:>3}{point[h]:>12.2f}%   [{lo:6.2f}, {hi:6.2f}]")

    table7 = difference_table(store)
    print("\nTable 7: difference between the two responses")
    print(table7.to_string(index=False))
    write_table("table7_irf_difference", table7)

    # The bands at every horizon, written out as a plain table. The figure
    # above is a static PNG, but the dashboard needs the underlying numbers,
    # and bootstrap_irf.npz is a generated file that is not committed.
    write_table("irf_bands", band_table(store), float_format="%.4f")

    path = make_figure(store)
    print(f"\n  wrote {path}")
    print("\n  Done. Next step: python code/09_forecast_race.py")


if __name__ == "__main__":
    main()
