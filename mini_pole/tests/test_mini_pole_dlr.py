"""Tests of MiniPoleDLR, the MPM applied to a discrete (DLR-type) pole representation.

The input is G(iw) = sum_l Al_dlr[l] / (iw - xl_dlr[l]) on real nodes xl_dlr.
The contour integrals are then exact finite sums, and the MPM compresses the
representation to a minimal set of poles.
"""

import numpy as np
import pytest

from mini_pole import MiniPoleDLR

from ._helpers import fermionic_matsubara, match_poles, pole_sum, two_gauss_spectrum

BETA = 50.0
W = fermionic_matsubara(BETA, 200)
XL = np.array([-1.3, -0.2, 0.7, 2.1])
AL = np.array([0.2, 0.3, 0.35, 0.15])


@pytest.mark.parametrize("symmetry", [False, True], ids=["generic", "symmetric"])
@pytest.mark.parametrize("n0", [0, 3])
def test_exact_poles_are_recovered(n0, symmetry):
    p = MiniPoleDLR(AL, XL, BETA, n0=n0, err=1e-12, symmetry=symmetry)
    assert p.pole_weight.shape == (4,)  # scalar input gives (M,) weights
    np.testing.assert_allclose(p.pole_location, XL, atol=1e-9)
    np.testing.assert_allclose(p.pole_weight, AL, atol=1e-9)


def test_matrix_valued_exact_poles():
    rng = np.random.default_rng(1)
    V = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    Al = 0.3 * np.einsum("li,lj->lij", V, V.conj())
    p = MiniPoleDLR(Al, XL, BETA, n0=2, err=1e-12)
    assert p.pole_weight.shape == (4, 2, 2)
    np.testing.assert_allclose(p.pole_location, XL, atol=1e-10)
    np.testing.assert_allclose(p.pole_weight, Al, atol=1e-10)


def test_fixed_M_truncates():
    p = MiniPoleDLR(AL, XL, BETA, n0=2, M=2)
    assert 0 < p.pole_location.size <= 2


@pytest.fixture(scope="module")
def dense_discretisation():
    """60-node Gauss-Legendre discretisation of a smooth two-peak spectrum."""
    x, wq = np.polynomial.legendre.leggauss(60)
    x, wq = 5 * x, 5 * wq * two_gauss_spectrum(5 * x)
    return wq, x


@pytest.mark.parametrize("err", [1e-6, 1e-10])
def test_compression_symmetric(dense_discretisation, err):
    Al_in, xl_in = dense_discretisation
    n0 = 2
    p = MiniPoleDLR(Al_in, xl_in, BETA, n0=n0, err=err, symmetry=True)
    assert p.pole_location.size <= 20 < xl_in.size
    np.testing.assert_allclose(p.pole_location.imag, 0, atol=1e-12)
    np.testing.assert_allclose(p.pole_weight.imag, 0, atol=1e-12)
    G_in = pole_sum(1j * W, Al_in, xl_in)
    G_fit = pole_sum(1j * W, p.pole_weight, p.pole_location)
    assert np.abs(G_fit - G_in)[n0:].max() < 10 * err


@pytest.mark.parametrize("err", [1e-6, 1e-10])
def test_compression_generic(dense_discretisation, err):
    """Generic mode: the segment [iw_n0, iw_nmax] must cover the tail.

    The default nmax = beta (w_nmax ~ 2 pi) is too short at beta = 50. The
    accuracy is best for an intermediate nmax, here w_nmax ~ 40x the bandwidth.
    """
    Al_in, xl_in = dense_discretisation
    n0, nmax = 2, 1000
    p = MiniPoleDLR(Al_in, xl_in, BETA, n0=n0, nmax=nmax, err=err)
    assert p.pole_location.size <= 10 < xl_in.size
    G_in = pole_sum(1j * W, Al_in, xl_in)
    G_fit = pole_sum(1j * W, p.pole_weight, p.pole_location)
    assert np.abs(G_fit - G_in)[n0:].max() < 50 * err


def test_invalid_input():
    with pytest.raises(AssertionError):
        MiniPoleDLR(AL[:-1], XL, BETA, n0=2)
    with pytest.raises(AssertionError):
        MiniPoleDLR(np.zeros((4, 2, 3)), XL, BETA, n0=2)
