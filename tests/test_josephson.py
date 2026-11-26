"""Regression checks for the Josephson tables and publication panels."""

from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image
import pymupdf

from make_fig4_squid_ic_flux import squid_current


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "josephson"


class JosephsonTests(unittest.TestCase):
    def test_pure_squid_harmonics_and_periods(self):
        table = np.loadtxt(TABLES / "squid_harmonics.csv", delimiter=",", skiprows=1).T
        flux, first, second, mixed = table
        assert_allclose(first, 2 * np.abs(np.cos(np.pi * flux)), atol=1e-14)
        assert_allclose(second, 2 * np.abs(np.cos(2 * np.pi * flux)), atol=1e-14)
        assert_allclose(second[:501], second[500:], atol=1e-14)
        self.assertAlmostEqual(first[500], 0.0, places=13)
        self.assertGreater(mixed[0] - mixed[500], 1.0)
        assert_allclose(squid_current(flux, 0., 0.), np.zeros_like(flux))

    def test_mixed_squid_against_direct_phase_maximization(self):
        phase = np.linspace(0, 2 * np.pi, 65536, endpoint=False)
        for flux in (0., 0.12, 0.25, 0.375, 0.5, 0.75, 1.):
            for first, second in ((1., 0.5), (-0.7, 0.9), (0.2, -1.)):
                current = (2 * first * np.cos(np.pi * flux) * np.sin(phase)
                           + 2 * second * np.cos(2 * np.pi * flux) * np.sin(2 * phase))
                self.assertAlmostEqual(squid_current(flux, first, second),
                                       np.max(np.abs(current)), places=7)

    def test_cpr_ac_and_shapiro_tables(self):
        phi, total, second, first = np.loadtxt(
            TABLES / "fig3_CPR_nt2.csv", delimiter=",", skiprows=1).T
        assert_allclose(total, 0.12 * np.sin(phi) + np.sin(2 * phi), atol=1e-14)
        assert_allclose(total, first + second, atol=1e-14)
        tau, first, second = np.loadtxt(TABLES / "josephson_ac.csv", delimiter=",", skiprows=1).T
        assert_allclose(first, np.sin(tau), atol=1e-14)
        assert_allclose(second, np.sin(2 * tau), atol=1e-14)
        ladders = np.loadtxt(TABLES / "fig5_Shapiro_steps_nt.csv", delimiter=",", skiprows=1)
        for harmonic in (1, 2):
            _, n, voltage, _, _ = ladders[ladders[:, 0] == harmonic].T
            assert_allclose(n, np.arange(8 * harmonic))
            assert_allclose(voltage, n / harmonic)

    def test_matched_panel_size_and_harmonic_labels(self):
        figures = ROOT / "Figures"
        for stem in ("josephson_ac", "fig3_CPR_nt2_hd"):
            with Image.open(figures / f"{stem}.png") as png:
                self.assertEqual(png.size, (4163, 2871))
                assert_allclose(png.info["dpi"], [600., 600.], atol=0.02)
        for stem in ("josephson_ac", "squid_harmonics"):
            with pymupdf.open(figures / f"{stem}.pdf") as document:
                page = document[0]
                self.assertFalse(page.get_images())
                self.assertTrue(page.get_drawings())
                spans = [span for block in page.get_text("dict")["blocks"] if "lines" in block
                         for line in block["lines"] for span in line["spans"]]
                self.assertTrue(spans)
                self.assertEqual({span["color"] for span in spans}, {0})
                text = " ".join(span["text"] for span in spans)
                if stem == "josephson_ac":
                    self.assertIn("First harmonic", text)
                    self.assertIn("Second harmonic", text)
                else:
                    self.assertEqual(text.count("only"), 2)


if __name__ == "__main__":
    unittest.main()
