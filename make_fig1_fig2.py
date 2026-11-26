# High-definition generator for:
#   • Fig. 1: BdG quasiparticle gap map Egap(kx,ky)
#   • Prescribed quartet vortex maps |Q(r)| and arg Q(r)
#
# This script is intended for paper-quality figure regeneration:
#   - Consistent typography across the manuscript figures (STIX fonts, LaTeX-like math)
#   - High-definition PNG output (600 dpi) + vector PDF output
#   - CSV dumps of the underlying data for reproducibility
#
# Units / conventions:
#   - Fig. 1: the plotted excitation energy is E_gap/t; the CSV stores E_gap.
#   - Vortex coordinates are in lattice units x/a, y/a with a=1 in the plots
#            (the internal grid is an N×N lattice of points)
#
# PNG and PDF figures are written to Figures/. The corresponding CSVs are
# written to results/bulk/ (kx, ky, Egap) and results/vortex/ (x, y, Q_mag
# or Q_phase). Use --out-dir and --results-dir to set other destinations.

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from pathlib import Path

from rashba_model import bulk_bdg

# ------------------------- Global plot style (PRB-friendly) -------------------------
# Keep all figures visually consistent (fonts, tick sizes, etc.).
# NOTE: Heatmaps typically look cleaner without a background grid, so we disable axes.grid.
plt.rcParams.update({
    # Output resolution for raster figures. (PDF output is vector.)
    "savefig.dpi": 600,

    # Fonts: LaTeX-like math without requiring a full LaTeX install.
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",

    # Global typography scale tuned for PRB two-column layouts.
    "font.size": 18,
    "axes.labelsize": 22,
    "axes.titlesize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,

    # Axis styling (clean, journal-like)
    "axes.linewidth": 1.1,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 6,
    "ytick.major.size": 6,

    # Heatmap-style figures: grid usually distracts, so default off.
    "axes.grid": False,
})

REPO_ROOT = Path(__file__).resolve().parent

# =============================================================================
# Figure 1: BdG gap map Egap(kx,ky)
# =============================================================================
def make_fig1_bdg_gap_hd(
    Nk: int = 501,
    t: float = 1.0,
    mu: float = -2.0,
    alpha: float = 0.6,
    Delta_s: float = 0.25,
    Delta_t: float = 0.35,
    *,
    figure_dir: Path = REPO_ROOT / "Figures",
    results_dir: Path = REPO_ROOT / "results",
):
    """
    Generate Fig. 1 from the eigenvalues of the full spinful BdG matrix.

    Egap(k) = min_n |E_n(k)| includes SOC and mixed-pairing branch splitting.

    Notes:
    - The colorbar shows Egap/t; t must be positive.
    - The CSV stores the full mesh (kx, ky, Egap) flattened row-wise.
    - The image extent is [-pi, pi] × [-pi, pi] with equal aspect ratio.

    Parameters
    ----------
    Nk : int
        Resolution along each momentum axis (Nk×Nk points). Higher Nk ⇒ smoother map, larger CSV.
    t, mu, alpha, Delta_s, Delta_t : float
        Real model parameters controlling the dispersion, SOC, and pairing.

    Outputs
    -------
    fig1_bdg_gapmap_nt_hd.png, fig1_bdg_gapmap_nt_hd.pdf, fig1_bdg_gapmap_nt_hd.csv
    """
    if t <= 0:
        raise ValueError("t must be positive for the E_gap/t color scale")
    figure_dir = Path(figure_dir)
    data_dir = Path(results_dir) / "bulk"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Build the k-grid
    kx = np.linspace(-np.pi, np.pi, Nk)
    ky = np.linspace(-np.pi, np.pi, Nk)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")

    energies = np.linalg.eigvalsh(bulk_bdg(KX, KY, t, mu, alpha, Delta_s, Delta_t))
    Egap = np.min(np.abs(energies), axis=-1)

    # ------------------------- Save raw data to CSV -------------------------
    # This makes the figure fully reproducible and allows downstream re-plotting.
    pd.DataFrame({
        "kx": KX.ravel(),
        "ky": KY.ravel(),
        "Egap": Egap.ravel()
    }).to_csv(data_dir / "fig1_bdg_gapmap_nt_hd.csv", index=False)

    # ------------------------- Plot -------------------------
    fig = plt.figure(figsize=(7.6, 6.6))  # scales well in PRB after LaTeX inclusion
    ax = fig.add_subplot(111)

    im = ax.imshow(
        Egap / t,
        extent=[-np.pi, np.pi, -np.pi, np.pi],
        origin="lower",
        interpolation="none",
    )

    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_aspect("equal")

    # Colorbar: keep readable and consistent with other figures
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$E_{\rm gap}/t$")
    cbar.ax.tick_params(labelsize=16)

    # Save as PNG (raster) and PDF (vector)
    fig.savefig(figure_dir / "fig1_bdg_gapmap_nt_hd.png", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(figure_dir / "fig1_bdg_gapmap_nt_hd.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Fig. 1: minimum E_gap/t on the {Nk}×{Nk} mesh = {Egap.min() / t:.8f}")


# =============================================================================
# Helper: vortex magnitude and phase fields on a square grid
# =============================================================================
def _vortex_fields(
    N: int = 256,
    center=(0.50, 0.56),
    Q0: float = 0.42,
    xi: float = 8.0,
    a: float = 1.0,
):
    """
    Construct a simple vortex texture for a complex quartet order parameter Q(r):

        Q(r) = |Q(r)| exp[i arg Q(r)]

    with:
        |Q(r)| = Q0 * tanh( r / (sqrt(2) * xi) )
        arg Q(r) = atan2(dy, dx)

    Coordinates:
    - The computation is done on an integer grid (xx,yy) = 0..N-1
    - Physical/lattice coordinates are:
          x = (xx - x0) * a
          y = (yy - y0) * a
      so plotting x/a and y/a is natural; when a=1, x/a == x in grid units.

    Parameters
    ----------
    N : int
        Grid size (N×N).
    center : (float, float)
        Vortex center given as fractions of the grid (0..1).
        Example center=(0.50,0.56) means slightly above the center.
    Q0 : float
        Bulk amplitude far from the core (sets the amplitude scale; "arb. units").
    xi : float
        Core size parameter (in the same length units as a; with a=1, xi is in lattice spacings).
    a : float
        Lattice spacing. Axis labels use x/a, y/a; setting a=1 is standard.

    Returns
    -------
    Q_mag : (N,N) array
        Amplitude |Q(r)| (arb. units).
    Q_phase : (N,N) array
        Phase arg Q(r) in radians, in [-pi, pi].
    """
    # Grid indices
    yy, xx = np.mgrid[0:N, 0:N]

    # Convert fractional center to index coordinates (0..N-1)
    x0 = center[0] * (N - 1)
    y0 = center[1] * (N - 1)

    # Displacements in physical units
    dx = (xx - x0) * a
    dy = (yy - y0) * a
    r = np.hypot(dx, dy)

    # Vortex profile: tanh recovery of amplitude + polar-angle phase winding
    Q_mag = Q0 * np.tanh(r / (np.sqrt(2.0) * xi))
    Q_phase = np.arctan2(dy, dx)  # radians

    return Q_mag, Q_phase


# =============================================================================
# Vortex amplitude and phase maps
# =============================================================================
def make_fig2_vortex_maps_hd(
    N: int = 256,
    center=(0.50, 0.56),
    Q0: float = 0.42,
    xi: float = 8.0,
    a: float = 1.0,
    cmap_mag=None,
    cmap_phase=None,
    *,
    figure_dir: Path = REPO_ROOT / "Figures",
    results_dir: Path = REPO_ROOT / "results",
):
    """
    Generate the two vortex maps:
      (a) amplitude map |Q(r)|
      (b) phase map arg Q(r)

    Plot/units:
    - Axes are labeled as x/a and y/a. With a=1, these equal the grid coordinate indices.
    - Amplitude |Q| is in arbitrary/model units set by Q0.
    - Phase is in radians with a colorbar spanning [-pi, pi].

    Data export:
    - CSV stores x,y as integer grid indices (0..N-1), plus Q_mag or Q_phase.
      If you need physical coordinates, interpret x_phys = x*a, y_phys = y*a.

    Outputs
    -------
    fig2_Q_mag_nt_cb_hd.png/.pdf + fig2_Q_mag_nt_cb_hd.csv
    fig2_Q_phase_nt_cb_hd.png/.pdf + fig2_Q_phase_nt_cb_hd.csv
    """
    figure_dir = Path(figure_dir)
    data_dir = Path(results_dir) / "vortex"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Generate vortex fields
    Q_mag, Q_phase = _vortex_fields(N=N, center=tuple(center), Q0=Q0, xi=xi, a=a)

    # ------------------------- Save raw data -------------------------
    yy, xx = np.mgrid[0:N, 0:N]
    pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "Q_mag": Q_mag.ravel()}).to_csv(
        data_dir / "fig2_Q_mag_nt_cb_hd.csv", index=False
    )
    pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "Q_phase": Q_phase.ravel()}).to_csv(
        data_dir / "fig2_Q_phase_nt_cb_hd.csv", index=False
    )

    # Image extent in physical units (0..(N-1)*a). Since axes are x/a, y/a, this is natural.
    L = (N - 1) * a
    extent = (0.0, L, 0.0, L)

    # ---------- Panel A: |Q(r)| ----------
    figA = plt.figure(figsize=(7.4, 6.4))
    axA = figA.add_subplot(111)

    imA = axA.imshow(
        Q_mag,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        cmap=cmap_mag,
    )

    axA.set_xlabel(r"$x/a$")
    axA.set_ylabel(r"$y/a$")
    axA.set_aspect("equal")

    # “Nice” tick locations (good for N=256 and a=1); adjust if you change N or a
    axA.set_xticks([0, L/4, L/2, 3*L/4, L])
    axA.set_yticks([0, L/4, L/2, 3*L/4, L])

    cbarA = figA.colorbar(imA, ax=axA, fraction=0.046, pad=0.04)
    cbarA.set_label(r"$|Q(\mathbf{r})|$ (arb.~units)")
    cbarA.ax.tick_params(labelsize=16)

    figA.savefig(figure_dir / "fig2_Q_mag_nt_cb_hd.png", bbox_inches="tight", pad_inches=0.02)
    figA.savefig(figure_dir / "fig2_Q_mag_nt_cb_hd.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(figA)

    # ---------- Panel B: arg Q(r) ----------
    figB = plt.figure(figsize=(7.4, 6.4))
    axB = figB.add_subplot(111)

    imB = axB.imshow(
        Q_phase,
        vmin=-np.pi,
        vmax=np.pi,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        cmap=cmap_phase,
    )

    axB.set_xlabel(r"$x/a$")
    axB.set_ylabel(r"$y/a$")
    axB.set_aspect("equal")
    axB.set_xticks([0, L/4, L/2, 3*L/4, L])
    axB.set_yticks([0, L/4, L/2, 3*L/4, L])

    cbarB = figB.colorbar(
        imB,
        ax=axB,
        fraction=0.046,
        pad=0.04,
        ticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi],
    )
    cbarB.ax.set_yticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    cbarB.set_label(r"$\arg Q(\mathbf{r})$ (rad)")
    cbarB.ax.tick_params(labelsize=16)

    figB.savefig(figure_dir / "fig2_Q_phase_nt_cb_hd.png", bbox_inches="tight", pad_inches=0.02)
    figB.savefig(figure_dir / "fig2_Q_phase_nt_cb_hd.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(figB)


# =============================================================================
# Main entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the BdG gap and prescribed vortex maps.")
    parser.add_argument("--figure", choices=("gap", "vortex", "both", "1", "2"), default="both",
                        help="Select the gap, vortex, or both (1 and 2 are also accepted).")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "Figures",
                        help="Directory for PNG and PDF figures.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results",
                        help="Parent directory for the bulk and vortex CSV subdirectories.")
    args = parser.parse_args()
    if args.figure in ("gap", "1", "both"):
        make_fig1_bdg_gap_hd(figure_dir=args.out_dir, results_dir=args.results_dir)
    if args.figure in ("vortex", "2", "both"):
        make_fig2_vortex_maps_hd(figure_dir=args.out_dir, results_dir=args.results_dir)
