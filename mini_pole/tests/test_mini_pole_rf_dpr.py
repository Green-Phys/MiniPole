"""Tests of MiniPoleRfDPR, the MPM applied to a discrete pole representation on the real axis.

Typical input is an over-complete set of complex poles from AAA or a
broadened discretisation. MiniPoleRfDPR compresses it to a minimal set while
keeping G(x) = sum_l A_l / (x - xi_l) on the real axis within the tolerance.
"""

import numpy as np
import pytest

from mini_pole import MiniPoleRfDPR

from ._helpers import pole_sum, two_gauss_spectrum

XI = np.array([-1.0 - 0.3j, 0.2 - 0.1j, 1.5 - 0.5j])
A = np.array([0.3, 0.5, 0.2], dtype=complex)

INTERVALS = {
    "infinite": dict(interval_type="infinite", wp_max=1.0),
    "finite": dict(interval_type="finite", w_min=-8, w_max=8),
}


@pytest.mark.parametrize("interval", INTERVALS)
@pytest.mark.parametrize(
    "opts", [dict(), dict(alpha=0.9), dict(minimal_k=True)], ids=["default", "alpha", "minimal_k"]
)
def test_exact_poles_are_recovered(interval, opts):
    p = MiniPoleRfDPR(A, XI, err=1e-12, **INTERVALS[interval], **opts)
    assert p.pole_weight.shape == (3,)
    np.testing.assert_allclose(p.pole_location, XI, atol=1e-9)
    np.testing.assert_allclose(p.pole_weight, A, atol=1e-9)


@pytest.mark.parametrize(
    "opts", [dict(cutoff_err=1e-13), dict(cutoff_err=1e-12, cutoff_err_type="rel")], ids=["abs", "rel"]
)
def test_cutoff_err_truncates_h_k(opts):
    p = MiniPoleRfDPR(A, XI, err=1e-12, **INTERVALS["infinite"], **opts)
    assert p.h_k.shape[0] < 999
    np.testing.assert_allclose(p.pole_location, XI, atol=1e-9)
    np.testing.assert_allclose(p.pole_weight, A, atol=1e-9)


@pytest.mark.xfail(raises=IndexError, strict=True,
                   reason="cutoff_err never reached within k_max: np.where(...)[0][0] on an empty array")
def test_cutoff_err_not_reached_within_k_max():
    # On [-8, 8] the pole at 0.2 - 0.1i maps to |w| ~ 0.99, so |h_k| > 1e-13 for all k < k_max.
    p = MiniPoleRfDPR(A, XI, err=1e-12, cutoff_err=1e-13, **INTERVALS["finite"])
    np.testing.assert_allclose(p.pole_location, XI, atol=1e-9)


def test_h_k_length_options():
    p = MiniPoleRfDPR(A, XI, err=1e-12, k_max=500)
    assert p.h_k.shape == (500, 1)
    p = MiniPoleRfDPR(A, XI, err=1e-12, minimal_k=True, Lfactor=0.4)
    assert p.h_k.shape == (int((XI.size + 1) / 0.4), 1)
    p = MiniPoleRfDPR(A, XI, err=1e-12, cutoff_err=1e-13)
    assert np.abs(p.h_k).min() >= 1e-13  # truncated just before the first |h_k| < cutoff


def test_matrix_valued_exact_poles():
    rng = np.random.default_rng(2)
    V = rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))
    Al = np.einsum("li,lj->lij", V, V.conj())
    p = MiniPoleRfDPR(Al, XI, err=1e-12)
    assert p.pole_weight.shape == (3, 2, 2)
    np.testing.assert_allclose(p.pole_location, XI, atol=1e-9)
    np.testing.assert_allclose(p.pole_weight, Al, atol=1e-9)


def test_change_M():
    p = MiniPoleRfDPR(A, XI, err=1e-12)
    p.change_M(2)
    assert 0 < p.pole_location.size <= 2
    p.change_M(3)
    np.testing.assert_allclose(p.pole_location, XI, atol=1e-9)


@pytest.fixture(scope="module")
def broadened_discretisation():
    """80 poles x_j - i eta with Gauss-Legendre weights of a smooth spectrum."""
    x, wq = np.polynomial.legendre.leggauss(80)
    x, wq = 6 * x, 6 * wq * two_gauss_spectrum(6 * x)
    return wq.astype(complex), x - 0.3j


@pytest.mark.parametrize("interval", INTERVALS)
@pytest.mark.parametrize("err", [1e-6, 1e-10])
def test_compression_of_broadened_discretisation(broadened_discretisation, interval, err):
    Al_in, xi_in = broadened_discretisation
    p = MiniPoleRfDPR(Al_in, xi_in, err=err, **INTERVALS[interval])
    assert p.pole_location.size <= 40 < xi_in.size
    assert np.all(p.pole_location.imag < 0)  # still a retarded (causal) function
    x = np.linspace(-8, 8, 2001)
    assert np.abs(pole_sum(x, p.pole_weight, p.pole_location) - pole_sum(x, Al_in, xi_in)).max() < 10 * err


@pytest.mark.parametrize(
    "kwargs",
    [dict(interval_type="half"), dict(alpha=1.5), dict(interval_type="finite", w_min=1, w_max=-1), dict(wp_max=-1.0)],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(AssertionError):
        MiniPoleRfDPR(A, XI, err=1e-10, **kwargs)
    with pytest.raises(AssertionError):
        MiniPoleRfDPR(A[:-1], XI, err=1e-10)
