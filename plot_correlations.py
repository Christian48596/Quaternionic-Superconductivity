"""Regenerate the finite-chain correlation figure from the deposited central-reference data."""
import argparse
from pathlib import Path

from figure_export import save_figure

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from DMRG.slopes import RESULTS, local_slope, read_central, weighted_tail


def make_figure(results, output):
    pair_color, quartet_color = "#235e91", "#a04b1c"
    plt.rcParams.update({
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.labelcolor": "black", "ytick.labelcolor": "black",
        "font.family": "serif", "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8.7, "pdf.fonttype": 42,
        "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in",
    })
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.38, 4.02), gridspec_kw={"height_ratios": [1.05, 1]}
    )
    fig.subplots_adjust(left=.165, right=.965, top=.972, bottom=.1, hspace=.43)

    series = {chi: read_central(80, chi, results) for chi in (800, 1200)}
    centres = np.arange(5, 11)
    for chi, linestyle, marker in [(800, "-", "o"), (1200, "--", "s")]:
        r, pair, quartet = series[chi]
        for values, color in [(pair, pair_color), (quartet, quartet_color)]:
            top.plot(centres, [local_slope(r, values, k) for k in centres],
                     linestyle=linestyle, color=color, marker=marker, markersize=3.7,
                     markerfacecolor="white" if chi == 1200 else color,
                     markeredgewidth=.75, linewidth=.9)
    top.set(xlabel="Window centre $r$ (rungs)", ylabel=r"Local slope $\eta_i$",
            xticks=centres, xlim=(4.72, 10.28), ylim=(8.8, 25.8))
    top.text(.025, .94, "(a)", va="top", transform=top.transAxes)
    handles = [
        Line2D([0], [0], color=pair_color, label=r"$2e$"),
        Line2D([0], [0], color=quartet_color, label=r"$4e$"),
        Line2D([0], [0], color=".22", lw=.9, ls="-", marker="o", ms=3, label=r"$\chi=800$"),
        Line2D([0], [0], color=".22", lw=.9, ls="--", marker="s", mfc="white", ms=3,
               label=r"$\chi=1200$"),
    ]
    top.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(.09,.988),
               frameon=False, handlelength=1.5, handletextpad=.35, columnspacing=.7,
               fontsize=7.2, borderpad=.1, labelspacing=.2)

    length = 80
    r, pair, quartet = series[800]
    pair_tail = weighted_tail(r, pair, length)
    ratio = weighted_tail(r, quartet, length) / pair_tail
    display = pair_tail >= 1.e-18
    both_pass = (np.abs(pair) >= 1.e-16) & (np.abs(quartet) >= 1.e-16)
    within = display & both_pass
    outside = display & ~both_pass
    bottom.axhline(1, color=".55", ls=":", lw=.7)
    bottom.plot(r[display], ratio[display], color=".55", lw=.8, zorder=0)
    bottom.plot(r[within], ratio[within], "o", color=pair_color, ms=3.2, label=r"$r_0\leq15$")
    bottom.plot(r[outside], ratio[outside], "o", color=pair_color, ms=4.4, mfc="white",
                label=r"$r_0=16,17$")
    bottom.text(.025, .94, "(b)", va="top", transform=bottom.transAxes)
    bottom.set(xlabel=r"First separation $r_0$ (rungs)", ylabel=r"Full-tail ratio $R_{\rm tail}$",
               xticks=[1,4,7,10,13,16,17], xlim=(.6,17.6), ylim=(0,5.8))
    bottom.legend(loc="upper left", bbox_to_anchor=(.10,.986), frameon=False, fontsize=7.5,
                  handletextpad=.25, borderpad=.15, labelspacing=.25)
    for ax in (top, bottom):
        ax.tick_params(top=True, right=True, length=3, width=.65)
    output.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output / "fig_dmrg.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Directory with deposited central-rung CSVs")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "Figures")
    args = parser.parse_args()
    make_figure(args.results, args.output)
