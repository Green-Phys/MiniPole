"""Tests of the Matsubara-data minimal pole method (MiniPole).

Two regimes are covered:

* Discrete spectra (a few real poles): the MPM recovers the poles themselves.
* Continuous spectra: the generic mode gives complex poles in the lower half
  plane that continue G(iw) to the real axis. The up-down symmetric mode gives
  real poles with non-negative weights, i.e. a bath discretisation, which is
  the form a pole-based hybridisation (strong-coupling / XCA type) solver needs.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from mini_pole import MiniPole

from ._helpers import (
    bosonic_matsubara,
    fermionic_matsubara,
    fermionic_tau_kernel,
    gaussian_G,
    match_poles,
    pole_sum,
    two_gauss_G,
    two_gauss_spectrum,
)

BETA = 50.0
N_W = 200
W = fermionic_matsubara(BETA, N_W)
ERR = 1e-10

XL = np.array([-1.3, -0.2, 0.7, 2.1])
AL = np.array([0.2, 0.3, 0.35, 0.15])


def matrix_weights(seed=1, n_orb=2):
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((XL.size, n_orb)) + 1j * rng.standard_normal((XL.size, n_orb))
    return 0.3 * np.einsum("li,lj->lij", V, V.conj())  # Hermitian, positive semi-definite


def assert_valid_output(p, n_orb):
    M = p.pole_location.size
    assert p.pole_weight.shape == (M, n_orb, n_orb)
    assert np.all(np.diff(p.pole_location.real) >= 0)  # sorted by real part


# --- discrete spectra -----------------------------------------------------------------

@pytest.fixture(scope="module", params=[False, True], ids=["generic", "symmetric"])
def discrete_scalar(request):
    G = pole_sum(1j * W, AL, XL)
    return MiniPole(G, W, err=ERR, symmetry=request.param), G


def test_discrete_scalar_recovers_poles(discrete_scalar):
    p, G = discrete_scalar
    assert_valid_output(p, 1)
    idx = match_poles(p.pole_location, XL)
    np.testing.assert_allclose(p.pole_location[idx], XL, atol=1e-5)
    np.testing.assert_allclose(p.pole_weight[idx, 0, 0], AL, atol=1e-5)


def test_discrete_scalar_reproduces_data(discrete_scalar):
    p, G = discrete_scalar
    G_fit = pole_sum(1j * W, p.pole_weight[:, 0, 0], p.pole_location) + p.const
    assert np.abs(G_fit - G)[p.n0:].max() < 10 * ERR


def test_symmetric_mode_gives_real_poles_to_machine_precision():
    G = pole_sum(1j * W, AL, XL)
    p = MiniPole(G, W, err=ERR, symmetry=True)
    np.testing.assert_allclose(p.pole_location, XL, atol=1e-8)
    np.testing.assert_allclose(p.pole_weight[:, 0, 0], AL, atol=1e-8)
    assert np.abs(p.pole_location.imag).max() < 1e-12


@pytest.fixture(scope="module", params=[False, True], ids=["generic", "symmetric"])
def discrete_matrix(request):
    Al = matrix_weights()
    G = pole_sum(1j * W, Al, XL)
    return MiniPole(G, W, err=ERR, symmetry=request.param), G, Al


def test_discrete_matrix_recovers_shared_poles(discrete_matrix):
    p, G, Al = discrete_matrix
    assert_valid_output(p, 2)
    idx = match_poles(p.pole_location, XL)
    np.testing.assert_allclose(p.pole_location[idx], XL, atol=1e-6)
    np.testing.assert_allclose(p.pole_weight[idx], Al, atol=1e-6)
    G_fit = pole_sum(1j * W, p.pole_weight, p.pole_location)
    assert np.abs(G_fit - G)[p.n0:].max() < 10 * ERR


def test_compute_const_recovers_constant_offset():
    c = 0.3
    G = pole_sum(1j * W, AL, XL) + c
    p = MiniPole(G, W, err=ERR, compute_const=True)
    assert np.allclose(p.const, c, atol=1e-8)
    np.testing.assert_allclose(np.sort(p.pole_location.real), XL, atol=1e-5)


def test_fixed_n0_and_M():
    G = pole_sum(1j * W, AL, XL)
    p = MiniPole(G, W, n0=5, err=ERR)
    assert p.n0 == 5
    np.testing.assert_allclose(np.sort(p.pole_location.real), XL, atol=1e-5)
    p2 = MiniPole(G, W, err=ERR, M=2)
    assert 0 < p2.pole_location.size <= 2


def test_G_symmetric_symmetrises_input():
    Al = matrix_weights(seed=4).real  # real symmetric weights
    G = pole_sum(1j * W, Al, XL)
    G_noisy = G.copy()
    G_noisy[:, 0, 1] += 1e-3 / (1j * W - 0.5)  # break G_01 = G_10
    p = MiniPole(G_noisy, W, err=ERR, G_symmetric=True)
    np.testing.assert_allclose(p.G_w, p.G_w.transpose(0, 2, 1), rtol=0, atol=1e-15)
    np.testing.assert_allclose(p.pole_weight, p.pole_weight.transpose(0, 2, 1), atol=1e-8)


def test_bosonic_grid_including_zero_frequency():
    wb = bosonic_matsubara(BETA, N_W)
    xb = np.array([-2.5, -1.0, 1.0, 2.5])
    Ab = np.array([-0.3, -0.5, 0.5, 0.3])  # odd spectral function of a bosonic correlator
    G = pole_sum(1j * wb, Ab, xb)
    p = MiniPole(G, wb, err=ERR)
    idx = match_poles(p.pole_location, xb)
    np.testing.assert_allclose(p.pole_location[idx], xb, atol=1e-6)
    np.testing.assert_allclose(p.pole_weight[idx, 0, 0], Ab, atol=1e-6)
    # symmetric mode reproduces the data (up to negligible spurious poles)
    ps = MiniPole(G, wb, err=ERR, symmetry=True)
    G_fit = pole_sum(1j * wb, ps.pole_weight[:, 0, 0], ps.pole_location)
    assert np.abs(G_fit - G)[ps.n0:].max() < 10 * ERR


# --- continuous spectra -----------------------------------------------------------------

@pytest.fixture(scope="module")
def continuous_generic():
    G = two_gauss_G(1j * W)
    return MiniPole(G, W, err=ERR), G


def test_continuous_generic_poles_in_lower_half_plane(continuous_generic):
    p, _ = continuous_generic
    assert p.pole_location.size < 20  # a compact representation
    assert np.all(p.pole_location.imag < 0)


def test_continuous_generic_sum_rule_and_data(continuous_generic):
    p, G = continuous_generic
    al = p.pole_weight[:, 0, 0]
    assert abs(al.sum() - 1.0) < 1e-6  # G(z) ~ 1/z: total spectral weight
    G_fit = pole_sum(1j * W, al, p.pole_location)
    assert np.abs(G_fit - G)[p.n0:].max() < 10 * ERR


def test_continuous_generic_continues_to_real_axis(continuous_generic):
    p, _ = continuous_generic
    x = np.linspace(-4, 4, 401)
    G_R = pole_sum(x, p.pole_weight[:, 0, 0], p.pole_location)
    np.testing.assert_allclose(-G_R.imag / np.pi, two_gauss_spectrum(x), atol=1e-3)
    np.testing.assert_allclose(G_R, two_gauss_G(x + 0j), atol=1e-2)


@pytest.fixture(scope="module")
def continuous_symmetric():
    G = two_gauss_G(1j * W)
    return MiniPole(G, W, err=ERR, symmetry=True), G


def test_symmetric_mode_is_a_bath_discretisation(continuous_symmetric):
    p, G = continuous_symmetric
    al = p.pole_weight[:, 0, 0]
    assert np.abs(p.pole_location.imag).max() < 1e-10
    assert np.abs(al.imag).max() < 1e-10
    assert np.clip(-al.real, 0, None).sum() < 1e-6  # non-negative weights
    assert abs(al.sum() - 1.0) < 1e-6
    G_fit = pole_sum(1j * W, al, p.pole_location)
    assert np.abs(G_fit - G)[p.n0:].max() < 10 * ERR


def test_symmetric_mode_reproduces_imaginary_time_function():
    """Real poles fitted to all Matsubara points reproduce G(tau) = -int A(x) e^{-x tau}/(1 + e^{-beta x})."""
    G = two_gauss_G(1j * W)
    p = MiniPole(G, W, err=ERR, symmetry=True, plane="z", include_n0=True)
    al, xl = p.pole_weight[:, 0, 0], p.pole_location
    assert np.abs(pole_sum(1j * W, al, xl) - G).max() < 1e-7  # including the first n0 points

    tau = np.linspace(0, BETA, 11)
    G_tau_exact = np.array([
        quad(lambda x: two_gauss_spectrum(x) * fermionic_tau_kernel(t, x, BETA)[0, 0], -8, 8,
             epsabs=1e-13, epsrel=1e-13, limit=500, points=[-1.0, 1.2])[0]
        for t in tau
    ])
    G_tau = fermionic_tau_kernel(tau, xl, BETA) @ al
    np.testing.assert_allclose(G_tau.imag, 0, atol=1e-10)
    np.testing.assert_allclose(G_tau.real, G_tau_exact, atol=1e-6)
    assert np.isclose(G_tau[0].real + G_tau[-1].real, -1.0, atol=1e-6)  # G(0) + G(beta) = -1


def test_symmetric_mode_matrix_weights_are_positive_semidefinite():
    rng = np.random.default_rng(3)
    U = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    G_diag = np.stack([gaussian_G(1j * W, -1.0, 0.4), gaussian_G(1j * W, 1.2, 0.6)], axis=1)
    G = np.einsum("ia,na,ja->nij", U, G_diag, U)
    p = MiniPole(G, W, err=1e-8, symmetry=True)
    Al = p.pole_weight
    np.testing.assert_allclose(Al, Al.conj().transpose(0, 2, 1), atol=1e-10)
    assert np.linalg.eigvalsh(Al).min() > -1e-6
    np.testing.assert_allclose(Al.sum(axis=0), np.eye(2), atol=1e-6)
    assert np.abs(pole_sum(1j * W, Al, p.pole_location) - G)[p.n0:].max() < 1e-7


# --- argument checks ---------------------------------------------------------------------

def test_symmetry_and_compute_const_are_exclusive():
    G = pole_sum(1j * W, AL, XL)
    with pytest.raises(Exception, match="symmetry"):
        MiniPole(G, W, err=ERR, symmetry=True, compute_const=True)


@pytest.mark.parametrize(
    "G, w",
    [
        (pole_sum(1j * W, AL, XL), W ** 1.5),  # non-uniform grid
        (pole_sum(-1j * W, AL, XL), -W),  # negative frequencies
        (pole_sum(1j * W, AL, XL)[:-1], W),  # size mismatch
        (np.zeros((N_W, 2, 3), dtype=complex), W),  # non-square orbital block
    ],
    ids=["non_uniform", "negative", "size_mismatch", "non_square"],
)
def test_invalid_input(G, w):
    with pytest.raises(AssertionError):
        MiniPole(G, w, err=ERR)
