"""Generate the two-harmonic Josephson CPR and normalized ac current traces."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pymupdf

from figure_export import export_png


ROOT = Path(__file__).resolve().parent
# The raster and vector ac panel use the same canvas as the manuscript's CPR panel.
AC_WIDTH_PX, AC_HEIGHT_PX = 4163, 2871
DPI = 600
SAMPLES = 1600


def plot_ac(out_dir, results_dir):
    tau = np.linspace(0, 4 * np.pi, SAMPLES)
    first, second = np.sin(tau), np.sin(2 * tau)
    np.savetxt(results_dir / "josephson_ac.csv", np.column_stack((tau, first, second)),
               delimiter=",", header="omegaJ_t,first_harmonic,second_harmonic", comments="")

    with plt.rc_context({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13,
        "axes.labelsize": 16, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "legend.fontsize": 13, "axes.linewidth": 0.9, "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(5.0, 3.55))
        ax.plot(tau, first, label="First harmonic", lw=2.2)
        ax.plot(tau, second, label="Second harmonic", lw=2.2, ls="--")
        ax.set(xlim=(0, 4 * np.pi), ylim=(-1.08, 1.55),
               xlabel=r"$\omega_J t$", ylabel="Normalized current")
        ax.set_xticks(np.arange(5) * np.pi, ["0", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$"])
        ax.set_yticks([-1, 0, 1])
        ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=12,
                  columnspacing=0.9, handlelength=1.55, handletextpad=0.35)
        ax.grid(True, ls=(0, (3, 3)), alpha=0.3)
        buffer = BytesIO()
        fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    # Fit the full vector artwork into the common physical page without stretching.
    target = out_dir / "josephson_ac.pdf"
    with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as plot, pymupdf.open() as document:
        page = document.new_page(width=72 * AC_WIDTH_PX / DPI, height=72 * AC_HEIGHT_PX / DPI)
        page.show_pdf_page(page.rect, plot, 0, keep_proportion=True)
        document.save(target, deflate=True)
    export_png(target, pixel_size=(AC_WIDTH_PX, AC_HEIGHT_PX))


def plot_cpr(out_dir, results_dir):
    phi = np.linspace(0, 2 * np.pi, SAMPLES)
    first, second = 0.12 * np.sin(phi), np.sin(2 * phi)
    total = first + second
    np.savetxt(results_dir / "fig3_CPR_nt2.csv", np.column_stack((phi, total, second, first)),
               delimiter=",", header="phi,I_total,I_2phi,I_1phi", comments="")

    with plt.rc_context({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 18,
        "axes.labelsize": 22, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 16, "axes.linewidth": 1.1, "xtick.major.width": 1.,
        "ytick.major.width": 1., "xtick.major.size": 6, "ytick.major.size": 6,
    }):
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        ax.plot(phi, total, label=r"$I(\varphi)=I_1\sin\varphi + I_2\sin 2\varphi$", lw=2.6)
        ax.plot(phi, second, label=r"$I_2\sin 2\varphi$", ls="--", lw=2.6)
        ax.plot(phi, first, label=r"$I_1\sin \varphi$", ls=":", lw=2.6)
        ax.set(xlabel=r"$\varphi$", ylabel=r"Current (arb.~units)")
        ax.grid(True, ls=(0, (3, 3)), alpha=0.35)
        ax.tick_params(direction="out")
        ax.legend(framealpha=0.95, loc="upper right", bbox_to_anchor=(1.02, 1.02),
                  borderaxespad=0.)
        layout = {"bbox_inches": "tight", "pad_inches": 0.02}
        fig.savefig(out_dir / "fig3_CPR_nt2_hd.pdf", **layout)
        # Use the reference panel's raster grid for the two neighboring panels.
        fig.set_dpi(DPI)
        bounds = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.02)
        crop = Bbox.from_bounds(bounds.x0, bounds.y0, AC_WIDTH_PX / DPI, AC_HEIGHT_PX / DPI)
        fig.savefig(out_dir / "fig3_CPR_nt2_hd.png", dpi=DPI, facecolor="white", bbox_inches=crop)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "Figures")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "josephson")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    plot_cpr(args.out_dir, args.results_dir)
    plot_ac(args.out_dir, args.results_dir)
