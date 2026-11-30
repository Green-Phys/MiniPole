"""Tests of MiniPoleRf, the MPM for functions given on the real-frequency axis.

Conventions (see MiniPoleRf.cal_const):
* func_type="complex":                G(x) = sum_l A_l / (x - xi_l)
* func_type="real", interval "finite":   f(x) = Re sum_l A_l / (x - xi_l) + const
* func_type="real", interval "infinite": f(x) = 2 Re sum_l A_l / (x - xi_l) + const
"""

import numpy as np
import pytest

from mini_pole import MiniPoleRf
from mini_pole.spectrum_example import lorentzian

from ._helpers import match_poles, pole_sum, two_gauss_spectrum

XI_R = np.array([-1.0 - 0.3j, 0.2 - 0.1j, 1.5 - 0.5j])  # retarded: lower half plane
A_R = np.array([0.3, 0.5, 0.2], dtype=complex)


def retarded(x):
    """Works for scalars (as used by scipy.quad) and arrays."""
    return np.sum(A_R / (np.asarray(x)[..., None] - XI_R), axis=-1)


def lorentz_pair(x):
    return 0.6 * lorentzian(x, -1.0, 0.3) + 0.4 * lorentzian(x, 1.0, 0.5)


@pytest.fixture(scope="module")
def retarded_fit():
    return MiniPoleRf([retarded], func_type="complex", interval_type="infinite", wp_max=1.0, err=1e-10)


def test_complex_retarded_function_recovers_poles(retarded_fit):
    p = retarded_fit
    assert p.pole_weight.shape == (3, 1, 1)
    np.testing.assert_allclose(p.pole_location, XI_R, atol=1e-10)
    np.testing.assert_allclose(p.pole_weight[:, 0, 0], A_R, atol=1e-10)


def test_change_M_reuses_contour_integrals(retarded_fit):
    p = retarded_fit
    h_k = p.h_k
    p.change_M(2)
    assert p.h_k is h_k
    assert 0 < p.pole_location.size <= 2
    p.change_M(3)
    np.testing.assert_allclose(p.pole_location, XI_R, atol=1e-10)


def test_real_lorentzians_give_analytic_poles():
    """f = sum_j c_j L(x; x_j, g_j) = 2 Re sum_j (i c_j / 2 pi) / (x - x_j + i g_j)."""
    p = MiniPoleRf([lorentz_pair], func_type="real", interval_type="infinite", wp_max=1.0, err=1e-10)
    np.testing.assert_allclose(p.pole_location, [-1.0 - 0.3j, 1.0 - 0.5j], atol=1e-10)
    np.testing.assert_allclose(p.pole_weight[:, 0, 0], np.array([0.6j, 0.4j]) / (2 * np.pi), atol=1e-10)


@pytest.mark.parametrize("err", [1e-6, 1e-10])
def test_real_smooth_function_infinite_interval(err):
    p = MiniPoleRf([two_gauss_spectrum], func_type="real", interval_type="infinite", wp_max=1.0, err=err)
    assert np.all(p.pole_location.imag < 0)
    x = np.linspace(-6, 6, 1201)
    f_fit = 2 * pole_sum(x, p.pole_weight[:, 0, 0], p.pole_location).real
    assert np.abs(f_fit - two_gauss_spectrum(x)).max() < 10 * err


def test_real_smooth_function_finite_interval_with_const():
    err = 1e-10
    p = MiniPoleRf([two_gauss_spectrum], func_type="real", interval_type="finite", w_min=-6, w_max=6,
                   err=err, compute_const=True)
    x = np.linspace(-6, 6, 1201)
    f_fit = pole_sum(x, p.pole_weight[:, 0, 0], p.pole_location).real + p.const.ravel()[0]
    assert np.abs(f_fit - two_gauss_spectrum(x)).max() < 100 * err


def test_real_rational_function_finite_interval():
    """1 / (1 + x^2) = Re[-i/2 / (x - i) + i/2 / (x + i)]: poles in both half planes."""
    f = lambda x: 1.0 / (1.0 + x ** 2)
    p = MiniPoleRf([f], func_type="real", interval_type="finite", w_min=-3, w_max=3, err=1e-10)
    idx = match_poles(p.pole_location, [1j, -1j])
    np.testing.assert_allclose(p.pole_location[idx], [1j, -1j], atol=1e-10)
    np.testing.assert_allclose(p.pole_weight[idx, 0, 0], [-0.5j, 0.5j], atol=1e-10)


def test_compute_const_infinite_interval():
    c = 0.25
    p = MiniPoleRf([lambda x: lorentz_pair(x) + c], func_type="real", interval_type="infinite", wp_max=1.0,
                   err=1e-10, compute_const=True)
    np.testing.assert_allclose(p.const.ravel(), [c], atol=1e-6)
    np.testing.assert_allclose(p.pole_location, [-1.0 - 0.3j, 1.0 - 0.5j], atol=1e-8)


def test_matrix_valued_real_function_shares_poles():
    fd = lambda x: 0.5 * lorentzian(x, -1.0, 0.3) + 0.5 * lorentzian(x, 1.0, 0.3)
    fo = lambda x: 0.2 * lorentzian(x, -1.0, 0.3) - 0.2 * lorentzian(x, 1.0, 0.3)
    p = MiniPoleRf([fd, fo, fo, fd], func_type="real", interval_type="infinite", wp_max=1.0, err=1e-10)
    assert p.n_orb == 2 and p.pole_weight.shape == (2, 2, 2)
    np.testing.assert_allclose(p.pole_location, [-1.0 - 0.3j, 1.0 - 0.3j], atol=1e-10)
    expected = 1j / (2 * np.pi) * np.array([[[0.5, 0.2], [0.2, 0.5]], [[0.5, -0.2], [-0.2, 0.5]]])
    np.testing.assert_allclose(p.pole_weight, expected, atol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(err=None),
        dict(func_type="imag"),
        dict(interval_type="half"),
        dict(interval_type="finite", w_min=1.0, w_max=-1.0),
        dict(interval_type="infinite", wp_max=0.0),
    ],
)
def test_invalid_arguments(kwargs):
    args = dict(func_type="real", interval_type="infinite", err=1e-8)
    args.update(kwargs)
    with pytest.raises(AssertionError):
        MiniPoleRf([lorentz_pair], **args)


def test_number_of_functions_must_be_square():
    with pytest.raises(AssertionError):
        MiniPoleRf([lorentz_pair, lorentz_pair], func_type="real", err=1e-8)
