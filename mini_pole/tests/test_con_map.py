"""Tests of the holomorphic maps in mini_pole.con_map.

Each map takes the unit circle in the w plane onto the contour carrying the
data (a Matsubara segment, the imaginary axis, a real interval or the full
real axis) and the pole region into the unit disk.
"""

import numpy as np
import pytest

from mini_pole import ConMapGapless, ConMapGeneric, ConMapRet, ConMapRfFnt, ConMapRfInf

W_M, DW_H, W_MIN, WP_MAX = 3.0, 2.0, 0.7, 1.5

MAPS = {
    "generic": lambda: ConMapGeneric(W_M, DW_H),
    "gapless": lambda: ConMapGapless(W_MIN),
    "ret": lambda: ConMapRet(0.3, DW_H),
    "rf_fnt": lambda: ConMapRfFnt(0.3, DW_H),
    "rf_inf": lambda: ConMapRfInf(WP_MAX),
}


def disk_points(n=40, r_min=0.15, r_max=0.9, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.uniform(r_min, r_max, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    return r * np.exp(1j * theta)


@pytest.mark.parametrize("name", MAPS)
def test_roundtrip_inside_disk(name):
    m = MAPS[name]()
    w = disk_points()
    np.testing.assert_allclose(m.w(m.z(w)), w, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", MAPS)
def test_dz_is_derivative_of_z(name):
    m = MAPS[name]()
    w = disk_points(seed=1)
    h = 1e-5
    dz_fd = (m.z(w + h) - m.z(w - h)) / (2 * h)
    dz_fd_imag = (m.z(w + 1j * h) - m.z(w - 1j * h)) / (2j * h)
    np.testing.assert_allclose(m.dz(w), dz_fd, rtol=1e-7)
    np.testing.assert_allclose(m.dz(w), dz_fd_imag, rtol=1e-7)


@pytest.mark.parametrize("name", MAPS)
def test_singular_points_map_to_infinity(name):
    m = MAPS[name]()
    for w_inf in m.w_inf:
        assert np.isinf(m.z(w_inf))
        assert np.isinf(m.dz(w_inf))


def test_generic_unit_circle_is_matsubara_segment():
    m = ConMapGeneric(W_M, DW_H)
    theta = np.linspace(0, 2 * np.pi, 101)
    z = m.z(np.exp(1j * theta))
    np.testing.assert_allclose(z.real, 0, atol=1e-14)
    np.testing.assert_allclose(z.imag, W_M + DW_H * np.sin(theta), atol=1e-13)
    # and back: the segment [i(w_m - dw_h), i(w_m + dw_h)] lands on |w| = 1
    y = np.linspace(W_M - DW_H, W_M + DW_H, 51)
    np.testing.assert_allclose(np.abs(m.w(1j * y)), 1, atol=1e-12)


def test_generic_poles_map_inside_and_branches():
    m_in = ConMapGeneric(W_M, DW_H, branch_in=True)
    m_out = ConMapGeneric(W_M, DW_H, branch_in=False)
    rng = np.random.default_rng(2)
    z = np.concatenate([np.linspace(-5, 5, 21), rng.uniform(-3, 3, 20) + 1j * rng.uniform(-3, 3, 20)])
    w_in, w_out = m_in.w(z), m_out.w(z)
    assert np.all(np.abs(w_in) < 1)
    assert np.all(np.abs(w_out) > 1)
    # both are preimages of z and related by w -> -1/w
    np.testing.assert_allclose(w_out, -1 / w_in, rtol=1e-12)
    np.testing.assert_allclose(m_out.z(w_out), z, atol=1e-12)


def test_gapless_unit_circle_is_imaginary_axis():
    m = ConMapGapless(W_MIN)
    theta = np.concatenate([np.linspace(0.05, np.pi - 0.05, 50), np.linspace(np.pi + 0.05, 2 * np.pi - 0.05, 50)])
    z = m.z(np.exp(1j * theta))
    np.testing.assert_allclose(z.real, 0, atol=1e-12)
    np.testing.assert_allclose(z.imag, W_MIN / np.sin(theta), rtol=1e-12)
    # real-axis poles map to the real segment (-1, 1)
    w = m.w(np.linspace(-10, 10, 41) + 0j)
    np.testing.assert_allclose(w.imag, 0, atol=1e-14)
    assert np.all(np.abs(w) < 1)


@pytest.mark.parametrize("cls", [ConMapRet, ConMapRfFnt])
def test_joukowski_unit_circle_is_real_interval(cls):
    w_m = 0.3
    m = cls(w_m, DW_H)
    theta = np.linspace(0, 2 * np.pi, 101)
    z = m.z(np.exp(1j * theta))
    np.testing.assert_allclose(z.imag, 0, atol=1e-14)
    np.testing.assert_allclose(z.real, w_m + DW_H * np.cos(theta), atol=1e-13)
    # points off the interval, in either half plane, map inside the disk
    rng = np.random.default_rng(3)
    zc = rng.uniform(-4, 4, 30) + 1j * rng.choice([-1, 1], 30) * rng.uniform(0.05, 3, 30)
    assert np.all(np.abs(m.w(zc)) < 1)


def test_rf_fnt_broadening_shifts_interval():
    eta = 0.25
    m = ConMapRfFnt(0.3, DW_H, eta=eta)
    z = m.z(np.exp(1j * np.linspace(0, 2 * np.pi, 31)))
    np.testing.assert_allclose(z.imag, eta, atol=1e-14)


def test_rf_inf_maps_half_planes():
    m = ConMapRfInf(WP_MAX)
    theta = np.linspace(0.05, 2 * np.pi - 0.05, 101)
    z = m.z(np.exp(1j * theta))
    np.testing.assert_allclose(z.imag, 0, atol=1e-12)
    np.testing.assert_allclose(z.real, WP_MAX / np.tan(0.5 * theta), rtol=1e-12)
    x = np.linspace(-20, 20, 41)
    np.testing.assert_allclose(np.abs(m.w(x + 0j)), 1, atol=1e-14)
    assert np.all(np.abs(m.w(x - 0.5j)) < 1)  # retarded poles (lower half plane) inside
    assert np.all(np.abs(m.w(x + 0.5j)) > 1)


@pytest.mark.parametrize(
    "make",
    [
        lambda: ConMapGeneric(1.0, -1.0),
        lambda: ConMapGapless(0.0),
        lambda: ConMapRet(0.0, 0.0),
        lambda: ConMapRfFnt(0.0, -2.0),
        lambda: ConMapRfFnt(0.0, 2.0, eta=-0.1),
        lambda: ConMapRfInf(0.0),
    ],
)
def test_invalid_parameters(make):
    with pytest.raises(AssertionError):
        make()
