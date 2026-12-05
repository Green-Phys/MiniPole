"""Regression tests for confirmed defects, marked as strict expected failures.

Each test states the correct behaviour. While the defect exists it fails and is
reported as XFAIL. Once the defect is fixed the test passes, and strict=True
turns that into a failure so that the marker gets removed.
"""

import numpy as np
import pytest

from mini_pole import ESPRIT, MiniPole, MiniPoleDLR, MiniPoleRf
from mini_pole.spectrum_example import semi_circle

from ._helpers import bosonic_matsubara, fermionic_matsubara, pole_sum, two_gauss_G, two_gauss_spectrum

XL = np.array([-1.3, -0.2, 0.7, 2.1])
AL = np.array([0.2, 0.3, 0.35, 0.15])


@pytest.mark.xfail(strict=True, reason="MiniPoleDLR truncates the moment series at (r + 1) / Lfactor (<= k_max) "
                                       "terms although |w(x_l)| -> 1 at low temperature")
def test_dlr_symmetric_low_temperature():
    beta, n0, err = 1000.0, 2, 1e-10
    x, wq = np.polynomial.legendre.leggauss(60)
    x, wq = 5 * x, 5 * wq * two_gauss_spectrum(5 * x)
    p = MiniPoleDLR(wq, x, beta, n0=n0, err=err, symmetry=True)
    w = fermionic_matsubara(beta, 2000)
    G_err = np.abs(pole_sum(1j * w, p.pole_weight, p.pole_location) - pole_sum(1j * w, wq, x))[n0:].max()
    # as shipped: ~1e6 x err; with ~6000 moments instead of 152 the same algorithm gives ~2 x err
    assert G_err < 10 * err


@pytest.mark.xfail(raises=AssertionError, strict=True,
                   reason="default nmax = beta is below n0 at high temperature, so dw_h < 0 in ConMapGeneric")
def test_dlr_generic_high_temperature_default_nmax():
    beta, n0, err = 1.0, 3, 1e-10
    p = MiniPoleDLR(AL, XL, beta=beta, n0=n0, err=err)
    w = fermionic_matsubara(beta, 200)
    G_err = np.abs(pole_sum(1j * w, p.pole_weight, p.pole_location) - pole_sum(1j * w, AL, XL))[n0:].max()
    assert G_err < 10 * err


def _semicircle(w0):
    return lambda x: np.vectorize(lambda t: semi_circle(t, w0, 0.5))(x)


@pytest.mark.xfail(strict=True, reason="sing_vals at negative frequency map to angles in (-pi, 0), outside the "
                                       "integration range [0, 2 pi], so the theta integral is not split there")
def test_rf_sing_vals_at_negative_frequency():
    """Mirror images f(x) and f(-x) must give h_k related by complex conjugation."""
    opts = dict(func_type="real", interval_type="infinite", wp_max=1.0, err=1e-10, M=4, k_max=20)
    p_pos = MiniPoleRf([_semicircle(+0.7)], sing_vals=[0.2, 1.2], **opts)  # band edges at x > 0
    p_neg = MiniPoleRf([_semicircle(-0.7)], sing_vals=[-1.2, -0.2], **opts)  # mirrored, edges at x < 0
    np.testing.assert_allclose(p_neg.h_k, p_pos.h_k.conj(), rtol=0, atol=1e-10)


@pytest.mark.xfail(raises=ValueError, strict=True,
                   reason="ESPRIT.find_M_with_exp_decay takes max() of an empty array when the knee is at 0")
def test_default_err_with_noise_only_element():
    """err=None (the default) must not crash on a matrix whose off-diagonal element is pure noise."""
    w = fermionic_matsubara(50.0, 200)
    G = np.zeros((w.size, 2, 2), complex)
    G[:, 0, 0] = pole_sum(1j * w, AL, XL)
    G[:, 1, 1] = two_gauss_G(1j * w)
    rng = np.random.default_rng(0)
    off = 1e-8 * (rng.standard_normal(w.size) + 1j * rng.standard_normal(w.size))
    G[:, 0, 1], G[:, 1, 0] = off, off.conj()
    MiniPole(G, w)


@pytest.mark.xfail(raises=AssertionError, strict=True,
                   reason="symmetric mode builds ConMapGapless(w[n0]) and w[0] = 0 on a bosonic grid")
def test_bosonic_symmetric_mode_with_n0_zero():
    wb = bosonic_matsubara(10.0, 100)
    xb, Ab = np.array([-5.0, -3.0, 3.0, 5.0]), np.array([-0.3, -0.5, 0.5, 0.3])
    G = pole_sum(1j * wb, Ab, xb)
    p = MiniPole(G, wb, err=1e-10, symmetry=True, n0=0)
    assert np.abs(pole_sum(1j * wb, p.pole_weight[:, 0, 0], p.pole_location) - G)[p.n0:].max() < 1e-9


@pytest.mark.xfail(strict=True, reason="ESPRIT classifies data as real/imaginary with an absolute tolerance 1e-15")
def test_esprit_type_detection_is_scale_invariant():
    x = np.linspace(0, 1, 101)
    h = 1e-17 * (np.exp((-3 + 5j) * x) + 0.5j * np.exp(-2 * x))  # complex data on a tiny scale
    p = ESPRIT(h, 0, 1, M=2)
    assert p.type == "cplx"
    np.testing.assert_allclose(p.get_value(x)[:, 0], h, rtol=0, atol=1e-12 * np.abs(h).max())


@pytest.mark.xfail(strict=True, reason="quad is called with epsrel = 0.01 err_max, an absolute error used as a "
                                       "relative tolerance, so the contour integrals lose accuracy for large data")
def test_mini_pole_amplitude_scale_invariance():
    """MiniPole(c G, err=c err) must give the same poles for any amplitude c."""
    w = fermionic_matsubara(50.0, 200)
    c = 1e6
    p = MiniPole(c * pole_sum(1j * w, AL, XL), w, err=c * 1e-10)
    np.testing.assert_allclose(p.pole_location, XL, atol=1e-5)  # complex: an imaginary shift must fail too
