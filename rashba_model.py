"""Square-lattice Rashba model in the Kramers-rotated Nambu basis.

Energies are in units of the nearest-neighbour hopping in the published
parameter sets, and the lattice constant is set to one.
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.diag([1, -1])
T = 1.0
MU = -2.0
ALPHA = 0.6
DS = 0.25
TRIPLETS = (0.35, 0.80)


def bulk_bdg(kx, ky, t=T, mu=MU, alpha=ALPHA, Delta_s=DS, Delta_t=TRIPLETS[0]):
    """Return the full 4×4 BdG matrix in the Kramers-hole basis.

    Momentum arrays broadcast; the last two output axes are Nambu × spin.
    For the real, time-reversal-invariant parameters used here,
    H' = [[h(k), M(k)], [M(k), -h(k)]], with
    h = xi I + alpha (sin(ky) sigma_x - sin(kx) sigma_y),
    M = Delta_s I + Delta_t (sin(kx) sigma_x + sin(ky) sigma_y).
    The conventional pairing matrix is Delta = M i sigma_y.
    """
    kx, ky = np.broadcast_arrays(kx, ky)
    xi = -2.0 * t * (np.cos(kx) + np.cos(ky)) - mu
    h = (xi[..., None, None] * I2
         + alpha * (np.sin(ky)[..., None, None] * SX
                    - np.sin(kx)[..., None, None] * SY))
    pairing = (Delta_s * I2
               + Delta_t * (np.sin(kx)[..., None, None] * SX
                            + np.sin(ky)[..., None, None] * SY))
    H = np.empty(kx.shape + (4, 4), dtype=complex)
    H[..., :2, :2] = h
    H[..., :2, 2:] = pairing
    H[..., 2:, :2] = pairing
    H[..., 2:, 2:] = -h
    return H
