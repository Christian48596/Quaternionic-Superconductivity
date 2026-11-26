"""Finite-distance comparison of the open-chain data and the published iDMRG benchmark."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BENCHMARK = ROOT / "benchmarks" / "soldini_bare_correlations.csv"


def read_central(length, chi, results=RESULTS):
    """Read the deposited half-filled run at t=1, t_perp=0.6, U=4, mu=-1.2."""
    filename = (f"correlators_dmrg_quartet_L{length}_t1.0_tp0.6_U4.0_"
                f"mu-1.2_Jp0.0_N{2 * length}_chi{chi}.csv")
    with (results / filename).open(newline="") as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith("#"))
        data = [(int(row["r"]), float(row["C2e"]), float(row["C4e"])) for row in rows]
    return np.asarray(data).T


def read_comparison(path):
    """Group an origin-averaged measurement or external benchmark by length/phase and chi."""
    series = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = int(row["L"]) if "L" in row else row["phase"]
            pair = row["pair"] if "pair" in row else row["interorbital_pair"]
            series[label, int(row["chi"])].append((int(row["r"]), float(pair), float(row["quartet"])))
    return {key: np.asarray(data).T for key, data in series.items()}


def local_slope(r, values, centre):
    """Fit seven consecutive points at r>=2, all with |C|>=1e-14."""
    mask = (r >= max(2, centre - 3)) & (r <= centre + 3)
    window = r[mask]
    if not np.array_equal(window, np.arange(centre - 3, centre + 4)):
        return np.nan
    magnitude = np.abs(values[mask])
    if not np.all(np.isfinite(magnitude) & (magnitude >= 1e-14)):
        return np.nan
    return -np.polyfit(np.log(window), np.log(magnitude), 1)[0]


def weighted_tail(r, values, length):
    terms = np.abs(values) * (length - r) / length
    return terms[::-1].cumsum()[::-1]


def compare_decay_fits(r, values):
    """Fit exponential and power-law decays with equal weights in ln|C| on r=2,...,13."""
    mask = (r >= 2) & (r <= 13)
    x = r[mask]
    if not np.array_equal(x, np.arange(2, 14)):
        raise ValueError("The fixed-distance fit requires all separations from 2 through 13.")
    log_c = np.log(np.abs(values[mask]))
    linear = np.polyfit(x, log_c, 1)
    power = np.polyfit(np.log(x), log_c, 1)
    rms_exp = np.sqrt(np.mean((log_c - np.polyval(linear, x)) ** 2))
    rms_power = np.sqrt(np.mean((log_c - np.polyval(power, np.log(x))) ** 2))
    return -1.0 / linear[0], rms_exp, rms_power


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Central and origin-averaged CSV directory")
    args = parser.parse_args()
    central = {(length, 800): read_central(length, 800, args.results) for length in (16, 24, 32, 40, 60, 80)}
    for chi in (1000, 1200):
        central[80, chi] = read_central(80, chi, args.results)
    for name, series in (("central", central),
                         ("rung averages", read_comparison(args.results / "origin_averages.csv")),
                         ("published iDMRG", read_comparison(BENCHMARK))):
        print(name, "  L/phase  chi  centre  eta_2e  eta_4e")
        for (label, chi), (r, pair, quartet) in series.items():
            for centre in range(5, 11):
                print(label, chi, centre, *(f"{local_slope(r, y, centre):.6f}" for y in (pair, quartet)))
    for chi in (800, 1000, 1200):
        r, pair, quartet = central[80, chi]
        select = (r >= 10) & (r <= 15)
        sums = [weighted_tail(r[select], y[select], 80)[0] for y in (pair, quartet)]
        print("L=80, restricted tail ratio [10,15]", chi, sums[1] / sums[0])
    r, pair, quartet = central[80, 1200]
    print("L=80, chi=1200, r=2..13: exponential length, RMS exponential, RMS power")
    for name, correlator in (("2e", pair), ("4e", quartet)):
        print(name, *compare_decay_fits(r, correlator))


if __name__ == "__main__":
    main()
