"""Open-y spectra of the Rashba model in the Kramers-rotated Nambu basis.

Run: python rashba_strip.py [--results-dir PATH] [--figures-dir PATH]

The results/rashba tables contain the plotted near-gap levels (|E/t| < 0.45),
their edge weights, the projected bulk gap, and finite-width diagnostics.
Figures contains the resulting PDF and PNG. Momenta are in inverse lattice
units (a=1). The local basis on each row is Nambu times spin.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


from figure_export import save_figure
from rashba_model import ALPHA, DS, I2, MU, SX, SY, SZ, T, TRIPLETS, bulk_bdg

ZI, ZX, ZY = [np.kron(SZ, spin) for spin in (I2, SX, SY)]
XI, XX, XY = [np.kron(SX, spin) for spin in (I2, SX, SY)]
WIDTH = 80
EDGE_ROWS = 6
MAX_E = 0.45


def row_blocks(kx, dt, *, t=T, mu=MU, alpha=ALPHA, delta_s=DS):
    """On-site and forward-neighbour blocks in the open y direction."""
    on = (-2 * t * np.cos(kx) - mu) * ZI - alpha * np.sin(kx) * ZY
    on = on + delta_s * XI + dt * np.sin(kx) * XX
    hop = -t * ZI + (alpha * ZX + dt * XY) / (2j)
    return on, hop


def strip(kx, dt, ny, periodic=False, *, t=T, mu=MU, alpha=ALPHA, delta_s=DS):
    """Return the row-resolved Hamiltonian with open or periodic y boundaries."""
    if ny < 1:
        raise ValueError("ny must be positive")
    on, hop = row_blocks(kx, dt, t=t, mu=mu, alpha=alpha, delta_s=delta_s)
    move = np.diag(np.ones(ny - 1), k=1)
    if periodic:
        move[-1, 0] = 1
    return np.kron(np.eye(ny), on) + np.kron(move, hop) + np.kron(move.T, hop.conj().T)


def spectral_checks():
    errors = {"Fourier block": 0., "finite periodic spectrum": 0.,
              "Hermiticity": 0., "time reversal": 0., "chiral": 0.}
    ny = 9
    ut = np.kron(np.eye(ny), np.kron(I2, 1j * SY))
    chiral = np.kron(np.eye(ny), np.kron(SY, I2))
    for dt in TRIPLETS:
        for kx in (0., 0.23, -1.07, np.pi):
            on, hop = row_blocks(kx, dt)
            ky = 2 * np.pi * np.arange(ny) / ny
            z = np.exp(1j * ky)[:, None, None]
            continuum = bulk_bdg(kx, ky, Delta_t=dt)
            fourier = on + z * hop + z.conj() * hop.conj().T
            errors["Fourier block"] = max(errors["Fourier block"], np.max(np.abs(fourier - continuum)))
            wrapped = np.linalg.eigvalsh(strip(kx, dt, ny, periodic=True))
            spec = np.sort(np.linalg.eigvalsh(continuum).ravel())
            errors["finite periodic spectrum"] = max(errors["finite periodic spectrum"], np.max(abs(wrapped - spec)))
            h = strip(kx, dt, ny)
            for name, delta in [
                ("Hermiticity", h - h.conj().T),
                ("time reversal", ut @ h.conj() @ ut.conj().T - strip(-kx, dt, ny)),
                ("chiral", chiral @ h @ chiral + h),
            ]:
                errors[name] = max(errors[name], np.max(np.abs(delta)))
    for key, val in errors.items():
        print(f"{key:25s}  max. residual = {val:.3e}")
        if val >= 1e-11:
            raise RuntimeError(f"{key} residual {val:.3e} exceeds tolerance")


def boundary_weight(vec, ny):
    weights = np.abs(vec.reshape(ny, 4, -1))**2
    right_start = max(EDGE_ROWS, ny - EDGE_ROWS)
    return weights[:EDGE_ROWS].sum(axis=(0, 1)) + weights[right_start:].sum(axis=(0, 1))


def generate(results_dir, figures_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    spectral_checks()
    widths = (24, 40, 60, 80, 120)
    with (results_dir / 'strip_widths.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Delta_t_over_t','Ny','min_abs_E_at_kx0_over_t','mean_edge6_weight_nearest_four','Emax_abs_nearest_four_over_t'])
        for dt in TRIPLETS:
            for ny in widths:
                ev, vec = eigh(strip(0., dt, ny), subset_by_index=(2*ny-2, 2*ny+1))
                row = [dt, ny, min(abs(ev)), boundary_weight(vec, ny).mean(), max(abs(ev))]
                writer.writerow(row)
                print('width', *row)
    # Project the transverse position onto the four low-energy states at
    # kx=0 to resolve the opposite boundaries, then project dH/dkx onto
    # each resulting two-dimensional edge subspace.
    with (results_dir / 'strip_edge_velocities.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Delta_t_over_t','Ny','edge','mean_depth_in_rows','slope_minus_over_t','slope_plus_over_t'])
        dt = TRIPLETS[1]
        for ny in widths:
            _, states = eigh(strip(0., dt, ny), subset_by_index=(2*ny-2, 2*ny+1))
            positions = np.repeat(np.arange(ny), 4)
            y, edges = eigh(states.conj().T @ (positions[:, None] * states))
            derivative = np.kron(np.eye(ny), -ALPHA * ZY + dt * XX)
            for side, indices in [('left',slice(0,2)), ('right',slice(-2,None))]:
                edge_states = states @ edges[:,indices]
                slopes = np.linalg.eigvalsh(edge_states.conj().T @ derivative @ edge_states)
                depth = np.mean(y[indices]) if side=='left' else (ny - 1 - np.mean(y[indices]))
                writer.writerow([dt, ny, side, depth, *slopes])
    spectrum = []
    envelopes = []
    for dt in TRIPLETS:
        for kx in np.linspace(-np.pi, np.pi, 241):
            ev, vec = eigh(strip(kx, dt, WIDTH), subset_by_value=(-MAX_E, MAX_E),
                           check_finite=False, overwrite_a=True)
            spectrum.extend((dt, kx, e, w) for e, w in zip(ev, boundary_weight(vec, WIDTH)))
            # For each kx the lower positive bulk energy marks the projected gap.
            ky = np.linspace(-np.pi, np.pi, 1501)
            emin = np.min(np.abs(np.linalg.eigvalsh(bulk_bdg(kx, ky, Delta_t=dt))))
            envelopes.append((dt,kx,emin))
    for name, header, rows in [
        ('strip_spectrum', ['Delta_t_over_t','kx','E_over_t','edge6_weight'], spectrum),
        ('strip_projected_gap', ['Delta_t_over_t','kx','projected_gap_over_t'], envelopes)]:
        np.savetxt(results_dir / (name + '.csv'), rows, delimiter=',', header=','.join(header), comments='', fmt='%.12g')
    # Use the exported precision for both the edge-weight colour scale and the
    # drawing order of degenerate states, so the CSVs reproduce the plot.
    plotted_states = np.loadtxt(results_dir / "strip_spectrum.csv", delimiter=",", skiprows=1)
    projected_gap = np.loadtxt(results_dir / "strip_projected_gap.csv", delimiter=",", skiprows=1)
    draw(plotted_states, projected_gap, figures_dir)


def draw(spectra, envelopes, out):
    with mpl.rc_context({'font.family':'STIXGeneral', 'mathtext.fontset':'stix',
                         'font.size':11,'pdf.fonttype':42,'axes.linewidth':.7,
                         'text.color':'#000000', 'axes.labelcolor':'#000000',
                         'xtick.labelcolor':'#000000', 'ytick.labelcolor':'#000000'}):
        fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.7), sharex=True, sharey=True,
                                layout='constrained')
        cmap = mpl.colors.LinearSegmentedColormap.from_list('edge', ['#e5e7ea','#bdc2ca','#24699c','#164c87','#0c305b'])
        for p, (dt, ax) in enumerate(zip(TRIPLETS, axs)):
            data = spectra[spectra[:,0] == dt]
            bulk_cut = envelopes[envelopes[:,0] == dt]
            k, g = bulk_cut[:,1] / np.pi, bulk_cut[:,2]
            for sign in (-1, 1):
                ax.fill_between(k, sign * np.minimum(g, MAX_E), sign * MAX_E, color='#f0f1f3')
            # For coincident markers, render the edge-localized states last.
            data = data[np.argsort(data[:,3])]
            sc = ax.scatter(data[:,1]/np.pi, data[:,2], c=data[:,3], s=2.15,
                            cmap=cmap, vmin=0, vmax=1, linewidths=0)
            for sign in (-1, 1):
                ax.plot(k, sign*g, color='#676a70', lw=.65, ls='-', zorder=2.3)
            ax.set(xlim=(-.55,.55),ylim=(-MAX_E, MAX_E), xlabel=r'$k_x/\pi$')
            ax.set_xticks([-.5,-.25,0,.25,.5], ['−0.5','−0.25','0','0.25','0.5'])
            ax.set_yticks([-.4,-.2,0,.2,.4])
            ax.axhline(0, lw=.45, color='#9197a0', ls=':', zorder=.5)
            ax.text(.025,.97, '(%s)' % ('ab'[p]), va='top', transform=ax.transAxes,
                    bbox={'facecolor':'white','edgecolor':'none','pad':1})
        axs[0].set_ylabel(r'$E/t$')
        cb = fig.colorbar(sc, ax=axs, shrink=.9, pad=.02, ticks=(0,.5,1), aspect=22)
        cb.set_label(r'$w_{\mathrm{edge}}$')
        save_figure(fig, out/'rashba_strip.pdf', bbox_inches='tight', pad_inches=.02)
        plt.close(fig)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "results" / "rashba")
    parser.add_argument("--figures-dir", type=Path, default=root / "Figures")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        generate(args.results_dir, args.figures_dir)
