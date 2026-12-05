"""Tests of GreenFunc (synthetic Matsubara data) and the model spectra in spectrum_example."""

import numpy as np
import pytest
from scipy.integrate import quad

from mini_pole import GreenFunc
from mini_pole import spectrum_example as se

from ._helpers import gaussian_G, pole_sum

BETA = 10.0


@pytest.mark.parametrize(
    "stat, lower, expected",
    [
        ("F", False, (2 * np.arange(5) + 1) * np.pi / BETA),
        ("F", True, (2 * np.arange(-5, 5) + 1) * np.pi / BETA),
        ("B", False, 2 * np.arange(5) * np.pi / BETA),
        ("B", True, 2 * np.arange(-4, 5) * np.pi / BETA),
    ],
)
def test_matsubara_grids(stat, lower, expected):
    gf = GreenFunc(stat, BETA, "discrete", A_i=np.array([1.0]), x_i=np.array([0.5]))
    gf.get_matsubara(5, lower=lower)
    np.testing.assert_allclose(gf.w, expected, rtol=1e-15)
    assert gf.N_tot == expected.size
    assert gf.w_min == expected[0] and gf.w_max == expected[-1]


def test_discrete_matches_pole_sum():
    A = np.array([0.2, 0.5, 0.3])
    x = np.array([-1.0, 0.1, 2.0])
    gf = GreenFunc("f", BETA, "Discrete", A_i=A, x_i=x)
    gf.get_matsubara(50, lower=True)
    np.testing.assert_allclose(gf.G_w, pole_sum(1j * gf.w, A, x), rtol=1e-14)
    # physical symmetry G(-iw) = G(iw)^*
    np.testing.assert_allclose(gf.G_w[::-1], gf.G_w.conj(), rtol=1e-14)


def test_continuous_gaussian_matches_faddeeva():
    mu, sigma = 0.5, 0.7
    gf = GreenFunc("F", BETA, "continuous", A_x=lambda x: se.gaussian(x, mu, sigma), x_min=-np.inf, x_max=np.inf)
    gf.get_matsubara(15)
    np.testing.assert_allclose(gf.G_w, gaussian_G(1j * gf.w, mu, sigma), atol=1e-12)


def test_continuous_semicircle_matches_bethe_lattice():
    gf = GreenFunc("F", BETA, "continuous", A_x=se.bethe_lattice_dos, x_min=-2, x_max=2)
    gf.get_matsubara(15)
    np.testing.assert_allclose(gf.G_w, se.bethe_lattice_G(gf.w), atol=1e-12)


def test_high_frequency_tail_is_total_weight():
    A = np.array([0.2, 0.5, 0.3])
    gf = GreenFunc("F", BETA, "discrete", A_i=A, x_i=np.array([-1.0, 0.1, 2.0]))
    z = 1j * 1e6
    assert np.isclose(z * gf.cal_G(z), A.sum(), rtol=1e-5)


def test_spectral_function():
    A = np.array([0.4, 0.6])
    x = np.array([-1.0, 1.5])
    gf = GreenFunc("F", BETA, "discrete", A_i=A, x_i=x)
    eps = 0.05
    # Lorentzian broadened delta peaks keep their weights
    assert np.isclose(quad(lambda w: gf.get_spectral(w, epsilon=eps), -np.inf, np.inf, limit=500)[0], A.sum(), rtol=1e-8)
    expected = sum(a * se.lorentzian(1.5, xi, eps) for a, xi in zip(A, x))
    assert np.isclose(gf.get_spectral(1.5, epsilon=eps), expected, rtol=1e-12)
    # poles off the real axis give -Im G / pi
    gfc = GreenFunc("F", BETA, "discrete", A_i=np.array([1.0]), x_i=np.array([0.3 - 0.4j]))
    np.testing.assert_allclose(gfc.get_spectral(np.array([0.0, 1.0])), se.lorentzian(np.array([0.0, 1.0]), 0.3, 0.4), rtol=1e-12)
    # continuous: returns A_x itself
    gfx = GreenFunc("F", BETA, "continuous", A_x=se.bethe_lattice_dos, x_min=-2, x_max=2)
    np.testing.assert_allclose(gfx.get_spectral(np.array([-1.0, 0.0, 3.0])), se.bethe_lattice_dos(np.array([-1.0, 0.0, 3.0])))


@pytest.mark.parametrize(
    "dos, lim, points",
    [
        (lambda x: se.semi_circle(x, 0.3, 1.2), (-0.9, 1.5), None),
        (lambda x: se.rectangle(x, -0.2, 0.7), (-0.9, 0.5), None),
        (lambda x: se.triangle(x, 0.1, 1.3), (-1.2, 1.4), [0.1]),
        (lambda x: se.gaussian(x, 0.5, 0.3), (-np.inf, np.inf), None),
        (lambda x: se.bethe_lattice_dos(x, 1.5), (-3, 3), None),
        (lambda x: se.square_lattice_dos(x, 1.0), (-4, 4), [0.0]),
    ],
    ids=["semi_circle", "rectangle", "triangle", "gaussian", "bethe", "square"],
)
def test_model_spectra_are_normalised(dos, lim, points):
    kw = dict(limit=500) if points is None else dict(limit=500, points=points)
    assert np.isclose(quad(dos, *lim, **kw)[0], 1.0, rtol=1e-7)


def test_invalid_arguments():
    with pytest.raises(AssertionError):
        GreenFunc("X", BETA, "discrete", A_i=np.array([1.0]), x_i=np.array([0.0]))
    with pytest.raises(AssertionError):
        GreenFunc("F", BETA, "discrete")
    with pytest.raises(AssertionError):
        GreenFunc("F", BETA, "continuous")
    with pytest.raises(AssertionError):
        GreenFunc("F", BETA, "discrete", A_i=np.array([1.0, 2.0]), x_i=np.array([0.0]))
