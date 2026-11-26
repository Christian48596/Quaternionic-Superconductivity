"""Occupied Wilson loops of the two square-lattice BdG Hamiltonians.

Run: python rashba_wilson.py [--results-dir PATH] [--figures-dir PATH]
The default outputs are the bulk gaps, Wilson eigenphases and convergence
checks in results/rashba, and the two-panel PDF and PNG in Figures.
Coordinates and phases use the periodic one-site Bloch basis of the manuscript.
"""
import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import minimize

from figure_export import save_figure
from rashba_model import I2, SY, TRIPLETS, bulk_bdg


T_UNITARY = np.kron(I2, 1j * SY)
C_UNITARY = np.kron(SY, SY)
REFERENCE = 0.25  # Wilson phase in cycles, i.e. pi/2.


def polar_wilson(occupied):
    """Polar factors of all links, including the last-to-first link in kx."""
    neighbors = np.roll(occupied, -1, axis=1)
    overlaps = occupied.conj().swapaxes(-1, -2) @ neighbors
    left, singular, right_h = np.linalg.svd(overlaps)
    links = left @ right_h
    wilson = np.broadcast_to(I2, (links.shape[0], 2, 2)).copy()
    for step in range(links.shape[1]):
        wilson = wilson @ links[:, step]
    return wilson, float(singular.min())


def circular_delta(a, b):
    """Shortest signed displacement b-a on the unit circle."""
    return (b - a + 0.5) % 1.0 - 0.5


def track_phases(wilson):
    """Connect the two eigenphases across neighboring ky by shortest distance."""
    raw = np.angle(np.linalg.eigvals(wilson)) / (2 * np.pi)
    tracked = np.empty_like(raw)
    # Start in the first interior slice because ky=0 has a Kramers degeneracy.
    tracked[1] = np.sort(raw[1])
    tracked[0] = tracked[1] + circular_delta(tracked[1], raw[0])
    for j in range(2, len(raw)):
        previous = tracked[j - 1]
        direct = circular_delta(previous, raw[j])
        swapped = circular_delta(previous, raw[j, ::-1])
        best = direct if np.dot(direct, direct) <= np.dot(swapped, swapped) else swapped
        tracked[j] = previous + best
    return tracked


def count_crossings(tracked, reference):
    """Count level crossings with reference modulo one on both branches."""
    winding_cells = np.floor(tracked - reference)
    return int(np.abs(np.diff(winding_cells, axis=0)).sum())


def sampled_flows(delta_t, nx, ny, rng):
    kx = 2 * np.pi * np.arange(nx) / nx
    ky = np.linspace(0, np.pi, ny)
    eig, vec = np.linalg.eigh(bulk_bdg(kx[None, :], ky[:, None], Delta_t=delta_t))
    occupied = vec[..., :2]
    wilson, min_overlap = polar_wilson(occupied)
    phases = track_phases(wilson)
    crossings = count_crossings(phases, REFERENCE)
    if min_overlap < 1.e-8:
        raise RuntimeError("Singular occupied-subspace link; refine the Wilson mesh")
    if np.abs(np.diff(phases, axis=0)).max() > 0.25:
        raise RuntimeError("Ambiguous phase tracking; increase ky resolution")

    # Arbitrary independent U(2) transformations must leave the spectra invariant.
    shape = occupied.shape[:2] + (2, 2)
    random_matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    rotations = np.linalg.qr(random_matrix)[0]
    rotated, _ = polar_wilson(occupied @ rotations)
    eig1, eig2 = np.linalg.eigvals(wilson), np.linalg.eigvals(rotated)
    gauge_error = np.minimum(np.max(abs(eig1-eig2), axis=-1),
                             np.max(abs(eig1-eig2[:, ::-1]), axis=-1)).max()
    endpoint_splitting = max(abs(eig1[i, 0] - eig1[i, 1]) for i in (0, -1))
    if gauge_error > 1.e-10 or endpoint_splitting > 1.e-10:
        raise RuntimeError("Wilson validation failed")
    return ky, phases, (nx, ny, crossings, crossings % 2, min_overlap,
                        np.min(np.abs(eig)), endpoint_splitting, gauge_error)


def gap_checks(delta_t):
    """Match the paper's inclusive 501 x 501 mesh; refine its lowest point."""
    k = np.linspace(-np.pi, np.pi, 501)
    # Chunk over rows to keep the four-band diagonalization memory bounded.
    energies = np.vstack([
        np.min(abs(np.linalg.eigvalsh(bulk_bdg(k[None, :], ky[:, None], Delta_t=delta_t))), axis=-1)
        for ky in np.array_split(k, 12)])
    iy, ix = np.unravel_index(np.argmin(energies), energies.shape)

    def energy(xy):
        return np.min(np.abs(np.linalg.eigvalsh(bulk_bdg(*xy, Delta_t=delta_t))))

    result = minimize(energy, [k[ix], k[iy]], method="Nelder-Mead",
                      options={"xatol": 1.e-12, "fatol": 1.e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return energies[iy, ix], result.fun, result.x[0], result.x[1]


def symmetry_checks(delta_t):
    kx = np.array([0, 0.37, 1.28, 2.73])
    ky = np.array([np.pi, -1.8, 0.57, -0.11])
    hk, hm = (bulk_bdg(sign * kx, sign * ky, Delta_t=delta_t) for sign in (1, -1))
    trs = np.max(abs(T_UNITARY @ hk.conj() @ T_UNITARY.conj().T - hm))
    phs = np.max(abs(C_UNITARY @ hk.conj() @ C_UNITARY.conj().T + hm))
    if max(trs, phs) > 1.e-12:
        raise RuntimeError("BdG discrete symmetries failed")
    return trs, phs


def plot_flows(output, data):
    with plt.rc_context({"font.family":"serif", "font.serif":["STIXGeneral"],
                         "mathtext.fontset":"stix", "font.size":8.6,
                         "axes.linewidth":0.7, "pdf.fonttype":42,
                         "text.color":"#000000", "axes.labelcolor":"#000000",
                         "xtick.labelcolor":"#000000", "ytick.labelcolor":"#000000"}):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(3.39, 1.97))
        for i, (ax, delta_t) in enumerate(zip(axes, TRIPLETS)):
            ky, phases = data[delta_t]
            ax.axhline(REFERENCE, color="#6c727b", lw=0.85, ls=(0,(3,2)), zorder=0)
            ax.plot(ky / np.pi, phases[:, 0], color="#704290", lw=1.45)
            ax.plot(ky / np.pi, phases[:, 1], color="#16738a", lw=1.45)
            ax.text(0.81, .94, f"({chr(97+i)})", transform=ax.transAxes, va="top",
                    bbox={"facecolor":"white", "edgecolor":"none", "alpha":0.88, "pad":0.5})
            ax.set(xlabel=r"$k_y/\pi$", xlim=(0, 1), ylim=(-0.56, 0.56),
                   xticks=[0, .5, 1], yticks=[-.5, -.25, 0, .25, .5])
            ax.tick_params(direction="in", top=True, right=True, length=3)
            ax.set_xticklabels(["0", "0.5", "1"])
        axes[0].set_ylabel(r"Wilson phase $\theta/(2\pi)$")
        fig.subplots_adjust(left=.190,right=.970,bottom=.215,top=.974,wspace=.16)
        save_figure(fig, output / "rashba_wilson.pdf")
        plt.close(fig)


def generate(results_dir, figures_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1208)
    data = {}
    with (results_dir / "wilson_convergence.csv").open("w", newline="") as cf, \
         (results_dir / "wilson_phases.csv").open("w", newline="") as pf, \
         (results_dir / "rashba_gaps.csv").open("w", newline="") as gf:
        convergence, phases_csv, gaps = (csv.writer(f) for f in (cf, pf, gf))
        convergence.writerow(["delta_t","Nx","Ny_half","crossings","Z2","min_link_sv",
                              "mesh_gap_over_t","endpoint_eigenvalue_split","gauge_error"])
        phases_csv.writerow(["delta_t","Nx","Ny_half","ky_over_pi","phase1_cycles","phase2_cycles"])
        gaps.writerow(["delta_t","gap_501_over_t","gap_refined_over_t","kx_refined","ky_refined",
                       "TRS_residual","PHS_residual"])
        for delta_t in TRIPLETS:
            gaps.writerow([delta_t,*gap_checks(delta_t),*symmetry_checks(delta_t)])
            for nx in (80, 160, 320):
                ny = nx // 2 + 1
                ky, phases, checks = sampled_flows(delta_t, nx, ny, rng)
                convergence.writerow([delta_t, *checks])
                for y, (a, b) in zip(ky / np.pi, phases):
                    phases_csv.writerow([delta_t, nx, ny, y, a, b])
            data[delta_t] = ky, phases
    plot_flows(figures_dir, data)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "results" / "rashba")
    parser.add_argument("--figures-dir", type=Path, default=root / "Figures")
    args = parser.parse_args()
    generate(args.results_dir, args.figures_dir)
