"""Generate candidate Shapiro voltages for pure first and second current harmonics."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def generate(out_dir, results_dir):
    # V/(hf/2e) = n/m when the mth harmonic is locked to the drive.
    ticks = [(harmonic, n, n / harmonic, low, high)
             for harmonic, low, high in ((2, 0.55, 0.95), (1, 0.05, 0.45))
             for n in range(8 * harmonic)]
    with (results_dir / "fig5_Shapiro_steps_nt.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["harmonic", "n", "V_over_hf_over_2e", "y0", "y1"])
        writer.writerows(ticks)

    with plt.rc_context({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 18,
        "axes.labelsize": 22, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 16, "axes.linewidth": 1.1, "xtick.major.width": 1.,
        "ytick.major.width": 1., "xtick.major.size": 6, "ytick.major.size": 6,
    }):
        fig, ax = plt.subplots(figsize=(13.65, 7.7))
        # Use the axes dimensions of the original publication PDF. This removes
        # the dependence of tight_layout's automatic padding on system fonts.
        ax.set_position([0.14, 0.12, 811.82794 / (72 * 13.65), 460.20374 / (72 * 7.7)])
        for _, _, x, low, high in ticks:
            ax.plot([x, x], [low, high], color=(0.894, 0.486, 0.0),
                    lw=9.0, solid_capstyle="butt")
        ax.hlines(0.5, -0.5, 7.8, color="#d9d9d9", linestyles=(0, (2, 6)), lw=1.5, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", ls="--", lw=1.0, alpha=0.45, color="#d9d9d9")
        ax.set(xlim=(-0.5, 7.8), ylim=(0, 1), xticks=np.arange(8))
        ax.set_xlabel(r"Voltage $V/(hf/2e)$", fontsize=28)
        ax.set_yticks([0.75, 0.25], [r"$V_n=n\,hf/4e$", r"$V_n=n\,hf/2e$"], fontsize=28)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(1.25)
        layout = {"bbox_inches": "tight", "pad_inches": 0.02}
        fig.savefig(out_dir / "fig5_Shapiro_steps_nt.pdf", **layout)
        fig.savefig(out_dir / "fig5_Shapiro_steps_nt.png", dpi=600, facecolor="white", **layout)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "Figures")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "josephson")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    generate(args.out_dir, args.results_dir)
