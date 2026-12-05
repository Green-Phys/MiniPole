"""Shared reference functions for the mini_pole test suite.

Everything here is closed form (or a plain quadrature), so the tests compare
the pole fits against exact data and not against another fit.
"""

import numpy as np
from scipy.special import wofz


def fermionic_matsubara(beta, n_w):
    """Non-negative fermionic Matsubara frequencies w_n = (2n + 1) pi / beta."""
    return (2 * np.arange(n_w) + 1) * np.pi / beta


def bosonic_matsubara(beta, n_w):
    """Non-negative bosonic Matsubara frequencies w_n = 2 n pi / beta."""
    return 2 * np.arange(n_w) * np.pi / beta


def pole_sum(z, A, x):
    """G(z) = sum_l A_l / (z - x_l).

    A has shape (M,) or (M, n, n) and the result has shape (len(z),) or
    (len(z), n, n).
    """
    z = np.atleast_1d(np.asarray(z, dtype=np.complex128))
    return np.tensordot(1.0 / (z[:, None] - np.asarray(x)[None, :]), np.asarray(A), axes=(1, 0))


def gaussian_G(z, mu, sigma):
    """Exact G(z) = int dx N(x; mu, sigma) / (z - x) for Im z >= 0.

    Uses the Faddeeva function. On the real axis it is the retarded
    function G(w + i0).
    """
    return -1j * np.sqrt(np.pi / 2) / sigma * wofz((np.asarray(z) - mu) / (np.sqrt(2) * sigma))


def fermionic_tau_kernel(tau, x, beta):
    """K(tau, x) = -exp(-x tau) / (1 + exp(-beta x)) for 0 <= tau <= beta.

    Written in an overflow free form for both signs of Re x. Returns an
    array of shape (len(tau), len(x)).
    """
    x = np.atleast_1d(np.asarray(x))
    tau = np.atleast_1d(np.asarray(tau))[:, None]
    pos = x.real >= 0
    with np.errstate(over="ignore", invalid="ignore"):
        k_pos = -np.exp(-x * tau) / (1.0 + np.exp(-beta * x))
        k_neg = -np.exp(x * (beta - tau)) / (np.exp(beta * x) + 1.0)
    return np.where(pos, k_pos, k_neg)


def match_poles(x_est, x_ref):
    """Indices that reorder x_est to the closest entries of x_ref (assumes same size)."""
    x_est = np.asarray(x_est)
    x_ref = np.asarray(x_ref)
    assert x_est.size == x_ref.size, f"expected {x_ref.size} poles, got {x_est.size}"
    return np.array([np.argmin(np.abs(x_est - x)) for x in x_ref])


# Two Gaussian peaks, a smooth normalised spectral function used by several tests.
TWO_GAUSS = ((0.5, -1.0, 0.4), (0.5, 1.2, 0.6))


def two_gauss_spectrum(x):
    return sum(a * np.exp(-0.5 * ((x - mu) / s) ** 2) / (np.sqrt(2 * np.pi) * s) for a, mu, s in TWO_GAUSS)


def two_gauss_G(z):
    return sum(a * gaussian_G(z, mu, s) for a, mu, s in TWO_GAUSS)
