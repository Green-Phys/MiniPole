"""Optional cross-checks against other pole/rational-approximation codes.

* pydlr: DLR coefficients as input to MiniPoleDLR (the MPM-DLR workflow).
* adapol: AAA poles from real-frequency data, compressed by MiniPoleRfDPR.

Each test is skipped when the package is not installed.
"""

import numpy as np
import pytest

from mini_pole import MiniPoleDLR, MiniPoleRfDPR

from ._helpers import fermionic_matsubara, pole_sum, two_gauss_G

BETA = 50.0


def two_gauss_G_both_half_planes(z):
    """G(z) for Im z of either sign, using G(z^*) = G(z)^*."""
    z = np.asarray(z)
    upper = z.imag >= 0
    G = two_gauss_G(np.where(upper, z, z.conj()))
    return np.where(upper, G, G.conj())


def test_pydlr_coefficients_to_minimal_poles():
    pydlr = pytest.importorskip("pydlr")
    d = pydlr.dlr(lamb=6 * BETA, eps=1e-12)
    iw_q = d.get_matsubara_frequencies(BETA)
    G_x = d.dlr_from_matsubara(two_gauss_G_both_half_planes(iw_q).reshape(-1, 1, 1), BETA)

    # pydlr convention: G(iw) = sum_x -G_x / (iw - w_x / beta). For a real spectral function
    # the coefficients are real; the imaginary part returned by the fit lies in the numerical
    # null space of the DLR basis and is dropped. Real input gives real h_k in ESPRIT and
    # hence exactly conjugation symmetric poles.
    Al_dlr, xl_dlr = -G_x[:, 0, 0].real, d.get_dlr_frequencies() / BETA
    w = fermionic_matsubara(BETA, 200)
    np.testing.assert_allclose(pole_sum(1j * w, Al_dlr, xl_dlr), two_gauss_G(1j * w), atol=1e-11)

    n0, err = 2, 1e-10
    p = MiniPoleDLR(Al_dlr, xl_dlr, BETA, n0=n0, err=err, symmetry=True)
    assert p.pole_location.size < xl_dlr.size
    np.testing.assert_allclose(p.pole_location.imag, 0, atol=1e-12)
    G_fit = pole_sum(1j * w, p.pole_weight, p.pole_location)
    assert np.abs(G_fit - two_gauss_G(1j * w))[n0:].max() < 10 * err
    np.testing.assert_allclose(pole_sum(-1j * w, p.pole_weight, p.pole_location), G_fit.conj(), atol=1e-12)


def test_adapol_aaa_poles_compressed_by_dpr():
    pytest.importorskip("adapol")
    from adapol.aaa import aaa

    x = np.linspace(-10, 10, 1001)
    G_R = two_gauss_G(x + 0j)  # retarded function on the real axis
    bra = aaa(x + 0j, G_R, tol=1e-10, verbose=False)
    poles, _ = bra.poles_and_residues()
    poles = poles[poles.imag < 0]  # causal part only
    C = 1.0 / (x[:, None] - poles[None, :])
    residues = np.linalg.lstsq(C, G_R, rcond=None)[0]
    assert np.abs(C @ residues - G_R).max() < 1e-9

    x_test = np.linspace(-10, 10, 2001)
    for err in (1e-6, 1e-8):
        p = MiniPoleRfDPR(residues, poles, err=err, interval_type="infinite", wp_max=1.0)
        assert p.pole_location.size < poles.size
        assert np.all(p.pole_location.imag < 0)
        G_fit = pole_sum(x_test, p.pole_weight, p.pole_location)
        assert np.abs(G_fit - two_gauss_G(x_test + 0j)).max() < 10 * err
