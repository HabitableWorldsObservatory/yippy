"""Finite-diameter Images retain the backend's diameter dependence and JAX support."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from footprint_truth import assert_stellar_read
from optixstuff import MultiBandCoronagraph
from optixstuff.apertures import DEFAULT_APERTURE_RULE
from optixstuff.spectral import Band
from synthetic_yip import DIAMS_LOD, FLUSH_BELOW, _gaussian_psf, write_synthetic_yip

from yippy import open_yip


def test_yippy_diameter_forwarding(cached_diameter_coro):
    """Fails if a gridded stellar map drops the diameter of its native samples.

    Truth: the SciPy footprint read of the native samples at each diameter
    (``footprint_truth``), compared to rounding on every pixel; the truth
    implements the documented edge (the spline restricted to the table
    footprint, zero beyond it for the linear floor).
    """
    c = cached_diameter_coro
    for d in (0.0, 0.1, 0.2):
        assert_stellar_read(
            c.stellar_map(500.0, d, grid=c.grid).data,
            c.stellar_map(None, d).integrated().data,
            c.stellar_grid,
            c.grid,
        )
    assert float(c.stellar_map(500.0, 0.2, grid=c.grid).data.sum()) > float(
        c.stellar_map(500.0, 0.0, grid=c.grid).data.sum()
    )


def _of_band(coronagraph, band):
    """The same tables, said to be of another band, which is no value of the tree."""
    other = copy.copy(coronagraph)
    object.__setattr__(other, "bandpass", band)
    return other


def test_multiband_forwards_diameter(cached_diameter_coro):
    """Exact image dispatch; monochromatic records ignore wavelength."""
    c = cached_diameter_coro
    mb = MultiBandCoronagraph(
        [_of_band(c, band) for band in (Band(450, 550), Band(800, 900))]
    )
    for wl in (500.0, 850.0):
        np.testing.assert_array_equal(
            mb.coronagraph_at(wl).stellar_map(wl, 0.1, grid=c.grid).data,
            c.stellar_map(wl, 0.1, grid=c.grid).data,
        )
        np.testing.assert_array_equal(
            mb.coronagraph_at(wl).curves().evaluate("throughput", 2.0),
            c.curves().evaluate("throughput", 2.0),
        )


def test_yippy_diameter_jit_and_vmap(cached_diameter_coro):
    """16 float64 eps for the log spline evaluated eagerly, JIT and vmap."""
    c = cached_diameter_coro

    def f(d):
        return c.stellar_map(500.0, d, grid=c.grid).data

    np.testing.assert_array_equal(
        jax.jit(lambda s: c.curves().evaluate("leakage_fraction", s, 0.0))(
            jnp.array(1.0)
        ),
        c.curves().evaluate("leakage_fraction", jnp.array(1.0), 0.0),
    )
    diameters = jnp.array([0.0, 0.1, 0.2])
    expected = jnp.stack([f(d) for d in diameters])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(f))(diameters),
        expected,
        rtol=16 * np.finfo(np.float64).eps,
        atol=0.0,
    )


def _disk_mean(fix, diameter, n_radial=12, n_azimuth=48):
    """Disk mean of the closed-form off-axis PSF by a rule unlike the writer's.

    Gauss-Legendre in the radius with the area weight ``r`` and an azimuthal
    trapezoid offset by half a step; the writer uses Gauss-Legendre in the
    squared radius and an unshifted trapezoid.
    """
    if diameter == 0.0:
        radius, weight = np.zeros(1), np.ones(1)
        n_azimuth = 1
    else:
        nodes, w = np.polynomial.legendre.leggauss(n_radial)
        big_r = 0.5 * diameter
        radius = 0.5 * big_r * (nodes + 1.0)
        weight = w * radius / np.sum(w * radius)
    theta = 2.0 * np.pi * (np.arange(n_azimuth) + 0.5) / n_azimuth
    total = 0.0
    for r, wr in zip(radius, weight, strict=True):
        for t in theta:
            x, y = r * np.cos(t), r * np.sin(t)
            psf = _gaussian_psf(
                fix.npix,
                fix.pixscale,
                fix.center,
                x,
                y,
                fix.psf_sigma_lod,
                fix.psf_flux * fix.occulter(np.hypot(x, y)),
            )
            psf = np.where(psf < FLUSH_BELOW, 0.0, psf)
            total = total + wr * psf / n_azimuth
    return total


@pytest.mark.parametrize(
    "disk_diameter_scale", [1.0, 0.5], ids=["consistent", "half-diameter"]
)
def test_stellar_map_is_disk_average_of_offaxis_psf(tmp_path, disk_diameter_scale):
    """The stellar leakage at diameter d is the mean off-axis PSF over a disk of d.

    Truth: the closed-form off-axis PSF averaged over the disk by a rule
    unlike the writer's (``_disk_mean``). The two rules differ by their
    truncation errors and their summation rounding. Truncation: a source at
    radius r from the disk centre scales the Gaussian of width sigma at a pixel
    P away by exp(P r cos(t) / sigma^2) exp(-r^2 / (2 sigma^2)); with
    x = P^2 / (2 sigma^2) and rho = R^2 / (2 sigma^2) = 0.02 (R = 0.1, sigma =
    0.5) the azimuthal mean is the series e^-x (x rho v)^j / (j!)^2 in
    v = r^2 / R^2, and since sup_x e^-x x^j = (j / e)^j each term is below
    (rho e / j)^j. The writer's 8 Gauss-Legendre nodes in v are exact for j <= 15,
    so the tail is below (rho e / 16)^16 = 3e-40; the test rule (12 Gauss-Legendre
    nodes in r, exact through j = 11) is below 7e-29. Aliasing of the azimuthal
    harmonic m (32 and 48 nodes) is below ((m / 2) rho / e)^(m / 2) / m!, under
    1e-50. Rounding: the two means add 8 x 32 and 12 x 48 terms, each at most
    one eps of the peak. The allowance per stored value is the sum of the three,
    carried through the read by the absolute footprint matrices; the read's own
    rounding is the one of the footprint truth. PSF cells below 1e-30 (the
    flush that keeps float32 reads out of the subnormal range) are zeroed in
    both file and truth, far inside the allowance. The half-diameter package
    (the cube averaged over half the labelled diameter) must exceed it.
    """
    fix = write_synthetic_yip(
        tmp_path,
        kind="2dq",
        disk_stellar=True,
        disk_diameter_scale=disk_diameter_scale,
    )
    c = open_yip(fix.path).prepare(rules=(DEFAULT_APERTURE_RULE,))
    peak = max(float(np.max(_disk_mean(fix, d))) for d in DIAMS_LOD)
    consistent = disk_diameter_scale == 1.0

    def check(d):
        assert_stellar_read(
            c.stellar_map(500.0, d, grid=c.grid).data,
            _disk_mean(fix, d),
            c.stellar_grid,
            c.grid,
            table_error=(8 * 32 + 12 * 48) * np.finfo(np.float64).eps * peak,
        )

    if consistent:
        for d in DIAMS_LOD:
            check(d)
    else:
        with pytest.raises(AssertionError, match="floored spline read"):
            check(DIAMS_LOD[-1])
