"""Physical symmetry and analytic-limit checks for the figure Hamiltonians."""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
from numpy.testing import assert_allclose

from rashba_model import bulk_bdg
from rashba_strip import boundary_weight, strip
from rashba_wilson import sampled_flows


SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)


class BulkTests(unittest.TestCase):
    def test_hermiticity_particle_hole_and_time_reversal(self):
        C = np.kron(SY, SY)
        T = np.kron(np.eye(2), 1j * SY)
        for kx, ky in ((0.71, -0.43), (-1.2, 0.81), (0.0, np.pi)):
            with self.subTest(kx=kx, ky=ky):
                H, Hminus = bulk_bdg(kx, ky), bulk_bdg(-kx, -ky)
                assert_allclose(H, H.conj().T, atol=1e-13)
                assert_allclose(C @ H.conj() @ C.conj().T, -Hminus, atol=1e-13)
                assert_allclose(T @ H.conj() @ T.conj().T, Hminus, atol=1e-13)

    def test_conventional_nambu_basis_and_fermi_antisymmetry(self):
        kx, ky = 0.71, -0.43
        H, Hminus = bulk_bdg(kx, ky), bulk_bdg(-kx, -ky)
        Delta = H[:2, 2:] @ (1j * SY)
        Delta_minus = Hminus[:2, 2:] @ (1j * SY)
        assert_allclose(Delta, -Delta_minus.T, atol=1e-13)
        Hconventional = np.block([[H[:2, :2], Delta],
                                  [Delta.conj().T, -Hminus[:2, :2].T]])
        W = np.zeros((4, 4), dtype=complex)
        W[:2, :2], W[2:, 2:] = np.eye(2), 1j * SY
        assert_allclose(H, W @ Hconventional @ W.conj().T, atol=1e-13)

    def test_zero_soc_mixed_pairing_branches(self):
        kx = np.array([0.71, -1.2, 0.0])
        ky = np.array([-0.43, 0.81, np.pi])
        xi = -2 * (np.cos(kx) + np.cos(ky)) + 2
        d = 0.35 * np.hypot(np.sin(kx), np.sin(ky))
        Eplus = np.sqrt(xi**2 + (0.25 + d)**2)
        Eminus = np.sqrt(xi**2 + (0.25 - d)**2)
        expected = np.sort(np.stack((-Eplus, -Eminus, Eminus, Eplus), axis=-1))
        assert_allclose(np.linalg.eigvalsh(bulk_bdg(kx, ky, alpha=0)), expected, atol=1e-13)

    def test_pure_singlet_rashba_branches(self):
        kx, ky = 0.71, -0.43
        xi = -2 * (np.cos(kx) + np.cos(ky)) + 2
        for alpha in (0.0, 0.6, 1.0):
            with self.subTest(alpha=alpha):
                g = alpha * np.hypot(np.sin(kx), np.sin(ky))
                Eplus = np.sqrt((xi + g)**2 + 0.25**2)
                Eminus = np.sqrt((xi - g)**2 + 0.25**2)
                expected = np.sort([-Eplus, -Eminus, Eminus, Eplus])
                assert_allclose(np.linalg.eigvalsh(bulk_bdg(kx, ky, alpha=alpha, Delta_t=0)),
                                expected, atol=1e-13)


class StripTests(unittest.TestCase):
    def test_strip_symmetries_and_periodic_reconstruction(self):
        ny = 7
        identity = np.eye(ny)
        particle_hole = np.kron(identity, np.kron(SY, SY))
        time_reversal = np.kron(identity, np.kron(np.eye(2), 1j * SY))
        ky = 2 * np.pi * np.arange(ny) / ny
        for delta_t in (0.35, 0.80):
            for kx in (0.0, 0.71, -1.2):
                with self.subTest(delta_t=delta_t, kx=kx):
                    h = strip(kx, delta_t, ny)
                    hminus = strip(-kx, delta_t, ny)
                    assert_allclose(h, h.conj().T, atol=1e-13)
                    assert_allclose(particle_hole @ h.conj() @ particle_hole.conj().T, -hminus,
                                    atol=1e-13)
                    assert_allclose(time_reversal @ h.conj() @ time_reversal.conj().T, hminus,
                                    atol=1e-13)
                    wrapped = strip(kx, delta_t, ny, periodic=True)
                    expected = np.linalg.eigvalsh(bulk_bdg(kx, ky, Delta_t=delta_t))
                    assert_allclose(np.linalg.eigvalsh(wrapped), np.sort(expected.ravel()), atol=1e-13)

    def test_open_chain_singlet_standing_waves(self):
        ny, kx = 5, 0.71
        ky = np.pi * np.arange(1, ny + 1) / (ny + 1)
        xi = -2 * (np.cos(kx) + np.cos(ky)) + 2
        energies = np.sqrt(xi**2 + 0.25**2)
        expected = np.sort(np.concatenate((-energies, -energies, energies, energies)))
        measured = np.linalg.eigvalsh(strip(kx, 0, ny, alpha=0))
        assert_allclose(measured, expected, atol=1e-13)

    def test_edge_weight_does_not_double_count_short_strips(self):
        ny = 8
        assert_allclose(boundary_weight(np.eye(4 * ny), ny), np.ones(4 * ny))


class TopologyTests(unittest.TestCase):
    def test_wilson_parities_with_random_occupied_gauges(self):
        for delta_t, expected in ((0.35, 0), (0.80, 1)):
            with self.subTest(delta_t=delta_t):
                _, _, checks = sampled_flows(delta_t, 80, 41, np.random.default_rng(19))
                _, _, crossings, parity, min_overlap, _, endpoint_split, gauge_error = checks
                self.assertEqual(crossings, expected)
                self.assertEqual(parity, expected)
                self.assertGreater(min_overlap, 0.9)
                self.assertLess(endpoint_split, 1e-10)
                self.assertLess(gauge_error, 1e-10)

    def test_strong_triplet_gap_and_nodal_interval_endpoints(self):
        for kx, ky, delta_t, expected in (
            (np.pi / 2, 0, 0.80, 0.15),
            (np.pi / 3, np.pi / 3, np.sqrt(241 / 600), 0.0),
            (np.pi / 2, 0, 0.65, 0.0),
        ):
            spectrum = np.linalg.eigvalsh(bulk_bdg(kx, ky, Delta_t=delta_t))
            self.assertAlmostEqual(np.min(np.abs(spectrum)), expected, places=12)


if __name__ == "__main__":
    unittest.main()
