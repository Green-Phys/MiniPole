"""Tests of the matrix ESPRIT sum-of-exponentials approximation."""

import warnings

import numpy as np
import pytest

from mini_pole import ESPRIT

from ._helpers import match_poles

N = 201
X = np.linspace(0, 1, N)
# h(x) = sum_i c_i exp(s_i x): one damped real mode and two oscillating modes
S_EXP = np.array([-3.0 + 20j, -1.0, -5.0 - 40j])
C_EXP = np.array([1.0, -0.5 + 0.2j, 0.3j])


def exp_sum(x, s=S_EXP, c=C_EXP):
    return np.exp(np.outer(x, s)) @ c


def exponents(p, n=N):
    """Map ESPRIT nodes gamma = exp(s / (N - 1)) back to the exponents s."""
    return (n - 1) * np.log(p.gamma)


@pytest.mark.parametrize(
    "kwargs",
    [dict(M=3), dict(err=1e-10), dict(err=1e-10, err_type="rel"), dict()],
    ids=["fixed_M", "abs_err", "rel_err", "auto_knee"],
)
def test_recovers_exponents_and_amplitudes(kwargs):
    p = ESPRIT(exp_sum(X), 0, 1, **kwargs)
    assert p.M == 3
    assert p.type == "cplx"
    idx = match_poles(exponents(p), S_EXP)
    np.testing.assert_allclose(exponents(p)[idx], S_EXP, atol=1e-9)
    np.testing.assert_allclose(p.omega[idx, 0], C_EXP, atol=1e-11)
    assert p.err_max < 1e-12


def test_abs_err_sets_rank_from_singular_values():
    err = 1e-6
    h = exp_sum(X) + 1e-3 * np.exp(-30 * X)  # a fourth, small mode
    p = ESPRIT(h, 0, 1, err=err)
    assert np.all(np.diff(p.S) <= 0)
    assert p.S[p.M] < err <= p.S[p.M - 1]
    assert p.sigma == p.S[p.M]


def test_off_grid_evaluation_on_shifted_interval():
    x_min, x_max = 2.0, 5.0
    x = np.linspace(x_min, x_max, N)
    s = S_EXP / (x_max - x_min)
    p = ESPRIT(exp_sum(x, s=s), x_min, x_max, M=3)
    xt = np.random.default_rng(0).uniform(x_min, x_max, 50)
    np.testing.assert_allclose(p.get_value(xt)[:, 0], exp_sum(xt, s=s), atol=1e-12)
    assert np.isclose(p.get_value(3.3)[0], exp_sum([3.3], s=s)[0], atol=1e-12)


def test_matrix_valued_input_shares_nodes():
    E = np.exp(np.outer(X, S_EXP))
    amps = np.array([[1.0, 0.0, 0.5j], [0.0, 2.0, 0.0], [0.3, -1.0, 1.0], [0.0, 0.0, 1.0]]).T
    H = E @ amps  # (N, 4): every column uses a subset of the same three exponents
    p = ESPRIT(H, 0, 1, err=1e-10)
    assert p.M == 3 and p.dim == 4
    idx = match_poles(exponents(p), S_EXP)
    np.testing.assert_allclose(exponents(p)[idx], S_EXP, atol=1e-9)
    np.testing.assert_allclose(p.omega[idx], amps, atol=1e-10)
    xt = np.linspace(0, 1, 37)
    for col in range(4):
        np.testing.assert_allclose(p.get_value_indiv(xt, col), p.get_value(xt)[:, col], atol=1e-14)


def test_real_and_imaginary_input_types():
    hr = np.exp(-2 * X) + 0.5 * np.exp(-7 * X)
    pr = ESPRIT(hr, 0, 1, err=1e-12)
    assert pr.type == "real" and pr.M == 2
    vr = pr.get_value(X)
    assert np.isrealobj(vr)
    np.testing.assert_allclose(vr[:, 0], hr, atol=1e-13)
    np.testing.assert_allclose(np.sort(pr.gamma.real), np.exp(np.array([-7, -2]) / (N - 1)), atol=1e-13)

    pi = ESPRIT(1j * hr, 0, 1, err=1e-12)
    assert pi.type == "imag"
    vi = pi.get_value(X)
    np.testing.assert_array_equal(vi.real, 0)
    np.testing.assert_allclose(vi.imag[:, 0], hr, atol=1e-13)


def test_zero_input_gives_empty_representation():
    p = ESPRIT(np.zeros((N, 3)), 0, 1)
    assert p.gamma.size == 0
    assert p.omega.shape == (0, 3)
    assert p.err_max == 0


@pytest.mark.parametrize("noise", [1e-10, 1e-8, 1e-6])
def test_noisy_input_automatic_rank(noise):
    rng = np.random.default_rng(1)
    h = exp_sum(X)
    hn = h + noise * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    p = ESPRIT(hn, 0, 1)
    assert p.M == 3
    # the fit filters the noise: closer to the clean signal than the noisy data is
    assert np.abs(p.get_value(X)[:, 0] - h).max() < 2 * noise
    assert p.err_max < 10 * noise
    idx = match_poles(exponents(p), S_EXP)
    np.testing.assert_allclose(exponents(p)[idx], S_EXP, atol=1e4 * noise)


def test_warns_outside_interval_and_for_unusual_Lfactor():
    p = ESPRIT(exp_sum(X), 0, 1, M=3)
    with pytest.warns(UserWarning, match="error control"):
        p.get_value(np.array([1.2]))
    with pytest.warns(UserWarning, match="Lfactor"):
        ESPRIT(exp_sum(X), 0, 1, M=3, Lfactor=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p.get_value(np.array([0.0, 0.5, 1.0]))


@pytest.mark.parametrize(
    "kwargs",
    [dict(x_min=1, x_max=0), dict(err_type="relative"), dict(Lfactor=0.7)],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(AssertionError), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ESPRIT(exp_sum(X), **kwargs)
