"""Numerical checks for the finite-window comparisons reported in the paper."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from DMRG.average_rungs import write_runs
from DMRG.slopes import BENCHMARK, RESULTS, compare_decay_fits, local_slope, read_central, read_comparison, weighted_tail


class CorrelationTests(unittest.TestCase):
    def test_common_window_and_decay_fits(self):
        for chi in (800, 1200):
            r, pair, quartet = read_central(80, chi)
            shared = [k for k in r if all(np.isfinite(local_slope(r, y, k)) for y in (pair, quartet))]
            self.assertEqual(shared, list(range(5, 11)))
            self.assertTrue(all(local_slope(r, quartet, k) < local_slope(r, pair, k) for k in shared))
        assert_allclose(compare_decay_fits(r, pair), (0.42884683, 0.08204110, 1.97447777))
        assert_allclose(compare_decay_fits(r, quartet), (0.46280929, 0.16373128, 1.74342972))

    def test_tail_thresholds(self):
        r, pair, quartet = read_central(80, 800)
        plotted = weighted_tail(r, pair, 80) >= 1e-18
        both_pass = (np.abs(pair) >= 1e-16) & (np.abs(quartet) >= 1e-16)
        assert_array_equal(r[plotted & ~both_pass], [16, 17])
        for chi, ratio in ((800, 1.156824), (1000, 1.211365), (1200, 1.220215)):
            r, pair, quartet = read_central(80, chi)
            mask = (r >= 10) & (r <= 15)
            tails = [weighted_tail(r[mask], y[mask], 80)[0] for y in (pair, quartet)]
            self.assertAlmostEqual(tails[1] / tails[0], ratio, places=6)

    def test_origin_averaged_and_infinite_chain_comparisons(self):
        averaged = read_comparison(RESULTS / "origin_averages.csv")
        for key, centre, expected in (((24, 128), 5, (10.645, 10.722)),
                                      ((32, 384), 10, (22.970, 21.169))):
            r, pair, quartet = averaged[key]
            assert_allclose([local_slope(r, y, centre) for y in (pair, quartet)], expected, atol=5e-4)
        published = read_comparison(BENCHMARK)
        for phase, expected in (("4e", (7.900, 1.540)), ("CDW", (3.003, 3.962))):
            r, pair, quartet = published[phase, 700]
            assert_allclose([local_slope(r, y, 10) for y in (pair, quartet)], expected, atol=5e-4)

    def test_combined_origin_output_is_atomic(self):
        rows1 = [(2, 8, 1, 1, 0.12, -0.13, -12.0)]
        rows2 = [(2, 16, 1, 1, 0.12, -0.13, -12.0)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "averages.csv"
            runs = [(2, 8), (2, 16)]
            with patch("DMRG.average_rungs.measure", side_effect=[rows1, rows2]):
                write_runs(path, runs)
            saved = path.read_bytes()
            with path.open() as handle:
                self.assertEqual([int(row["chi"]) for row in csv.DictReader(handle)], [8, 16])
            with patch("DMRG.average_rungs.measure", side_effect=[rows1, RuntimeError("DMRG interrupted")]):
                with self.assertRaises(RuntimeError):
                    write_runs(path, runs)
            self.assertEqual(path.read_bytes(), saved)
