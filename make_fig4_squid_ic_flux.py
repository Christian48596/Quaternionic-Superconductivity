"""Plot the critical current of a symmetric SQUID with two imposed CPR harmonics."""

import argparse
from pathlib import Path
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pymupdf

from figure_export import export_png


ROOT = Path(__file__).resolve().parent


def squid_current(flux, first, second):
    """Return max_phi |a sin(phi) + b sin(2 phi)| for flux in h/(2e) units."""
    a = np.abs(2 * first * np.cos(np.pi * flux))
    b = np.abs(2 * second * np.cos(2 * np.pi * flux))
    # The maximum depends only on |a|, |b|. For nonnegative a,b the maximizing
    # cos(phi) is the positive root of 4 b x² + a x - 2 b = 0.
    denominator = a + np.hypot(a, np.sqrt(32) * b)
    x = np.divide(4 * b, denominator, out=np.zeros_like(a), where=denominator > 0)
    return np.sqrt(1 - x**2) * (a + 2 * b * x)


def Ic_total(flux, I1, I2, n_phi=20001):
    """Original scalar interface. The analytic maximum is independent of n_phi."""
    return squid_current(flux, I1, I2)


def generate(out_dir, results_dir):
    flux = np.linspace(0., 1., 1001)
    curves = [(squid_current(flux, 1, 0), r"$I_1$ only", "-"),
              (squid_current(flux, 0, 1), r"$I_2$ only", "--"),
              (squid_current(flux, 1, 0.5), r"Mixed ($I_1,I_2$)", "-.")]
    np.savetxt(results_dir / "squid_harmonics.csv",
               np.column_stack([flux] + [current for current, _, _ in curves]),
               delimiter=",", header="flux_Phi_over_Phi0,Ic_I1_only,Ic_I2_only,Ic_mixed", comments="")

    with plt.rc_context({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13,
        "axes.labelsize": 16, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "legend.fontsize": 13, "axes.linewidth": 0.9, "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(5.6, 3.7))
        for current, label, style in curves:
            ax.plot(flux, current, label=label, lw=1.9, ls=style)
        ax.set(xlim=(0, 1), ylim=(0, 2.68), xlabel=r"Flux $\Phi/\Phi_0$",
               ylabel=r"$I_c(\Phi)$ (arb. units)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                  frameon=False, handlelength=1.7, columnspacing=0.95)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, ls=(0, (3, 3)), alpha=0.3)
        buffer = BytesIO()
        fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    # Serialize the vector page with the same page-box precision as the clean manuscript.
    target = out_dir / "squid_harmonics.pdf"
    with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as document:
        document.save(target, deflate=True)
    export_png(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "Figures")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "josephson")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    generate(args.out_dir, args.results_dir)
