"""Measure signed, all-origin correlations of the half-filled open chain."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PUBLISHED_RUNS = ((16, 192), (24, 128), (24, 256), (24, 480), (32, 256), (32, 384))


def measure(length, chi):
    from tenpy.algorithms import dmrg
    from tenpy.networks.mps import MPS

    if __package__:
        from .quartet_model_tenpy import TwoOrbitalQuartetChain
    else:
        from quartet_model_tenpy import TwoOrbitalQuartetChain

    model = TwoOrbitalQuartetChain(dict(L=length, t=1., t_perp=.6, U=4., mu=-1.2,
                                        conserve="N", bc="open", bc_MPS="finite"))
    initial = (["full"] * 4 + ["empty"] * 4) * (length // 2)
    psi = MPS.from_product_state(model.lat.mps_sites(), initial, bc="finite",
                                 unit_cell_width=model.lat.mps_unit_cell_width)
    info = dmrg.run(psi, model, dict(mixer=True, max_E_err=1.e-9, max_S_err=1.e-6,
                                    max_sweeps=30, combine=True,
                                    trunc_params=dict(chi_max=chi, svd_min=1.e-12)))
    psi.canonical_form()
    psi.group_sites(4)
    site = psi.sites[0]
    # Grouping includes all Jordan-Wigner strings internal to a rung.
    pair = site.get_op("C0 C3") - site.get_op("C1 C2")
    pair_dagger = site.get_op("Cd3 Cd0") - site.get_op("Cd2 Cd1")
    quartet = site.get_op("C0 C1 C2 C3")
    quartet_dagger = site.get_op("Cd3 Cd2 Cd1 Cd0")
    pair_matrix = psi.correlation_function(pair_dagger, pair, hermitian=True, autoJW=False)
    quartet_matrix = psi.correlation_function(quartet_dagger, quartet, hermitian=True, autoJW=False)
    for r in range(1, length):
        yield (length, chi, r, length - r, np.diag(pair_matrix, r).real.mean(),
               np.diag(quartet_matrix, r).real.mean(), float(info["E"]))


def write_runs(output, runs):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        temporary = Path(workspace) / "averages.csv"
        with temporary.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("L", "chi", "r", "n_origins", "pair", "quartet", "E0"))
            for length, chi in runs:
                print(f"Measuring L={length}, chi={chi}", flush=True)
                writer.writerows(measure(length, chi))
        temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     usage="%(prog)s LENGTH CHI OUTPUT | %(prog)s --all OUTPUT")
    parser.add_argument("--all", type=Path, dest="all_output", metavar="OUTPUT",
                        help="Calculate all six published (L, chi) cases and write a single CSV")
    parser.add_argument("length", type=int, nargs="?", help="Even number of rungs")
    parser.add_argument("chi", type=int, nargs="?", help="Maximum MPS bond dimension")
    parser.add_argument("output", type=Path, nargs="?", help="CSV for one run")
    args = parser.parse_args()
    if args.all_output is not None:
        if any(value is not None for value in (args.length, args.chi, args.output)):
            parser.error("--all takes a single output path")
        write_runs(args.all_output, PUBLISHED_RUNS)
        return
    if None in (args.length, args.chi, args.output):
        parser.error("Provide LENGTH CHI OUTPUT or --all OUTPUT")
    if args.length < 2 or args.length % 2 or args.chi < 1:
        parser.error("LENGTH must be even and at least two, and CHI must be positive")
    write_runs(args.output, [(args.length, args.chi)])


if __name__ == "__main__":
    main()
