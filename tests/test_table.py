"""Absolute units, admission and linearity of a delivered focal density."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid, SkyOrientation
from optixstuff.light import PIXEL_UNKNOWN, BandRule, Pose
from optixstuff.spectral import Band
from optixstuff.testing_optics import check_optics
from synthetic_yip import STELLAR_LEVEL, write_synthetic_yip

from yippy import BlendSceneOperator, SceneCoronagraph, open_yip
from yippy.table import TableOptics

try:
    import ineedvalidation as vv
except ModuleNotFoundError:
    vv = None


LOD = lambda_d_to_arcsec(1.0, 500.0, 6.0)


@pytest.mark.medium(reason="compiled optical contract including forward and reverse AD")
def test_table_optics(syn_coro_2d):
    """Fails if a pose moves the source on the mask or the scene loses units.

    The Gaussian passes nearly one at this offset. Allow 10 percent for
    attenuation and cropping. The finite stamp and the linear blend's
    clipping leave 1.06e-4 of peak beyond the optical cutoff. The supplied
    constant stellar maps end at 0.2 lambda/D, so 0.21 uses disk quadrature.
    """
    table = syn_coro_2d
    cells = PixelGrid.regular(
        (4, 4), table.grid.step, "lod", center=(-13.5, -4.5), frame=table.grid.frame
    )
    operator = BlendSceneOperator.from_backend(table._offaxis_backend, cells)
    optic = TableOptics(SceneCoronagraph(table, (operator,), cells))
    grid = PixelGrid.regular((24, 30), 0.4 * LOD, "arcsec")
    rule = BandRule([500.0], [1.0], Band(499.5, 500.5))
    check_optics(
        optic,
        grid,
        rule,
        offset_arcsec=LOD * np.array([3.72, 1.53]),
        edge_arcsec=LOD * np.array([6.0, 1.0]),
        beyond_arcsec=LOD * np.array([6.1, 1.0]),
        refused_nm=501.0,
        throughput=1.0,
        diameter_arcsec=0.21 * LOD,
        pose=Pose(LOD * np.array([0.12, -0.08])),
        band_rtol=2e-4,
    )


def test_mask_coordinates_and_calibrated_star(syn_coro_2d, synthetic_2d):
    """Fails if a reflected PSF, a calibrated star or its area factor is lost.

    A source at a stored node and a pose of one pixel have an analytic
    Gaussian density at all pixel centers. Allow 128 roundings at peak
    for the FFT shift and reconstruction. Roll is already in the offset.
    """
    optic = TableOptics(syn_coro_2d)
    grid = replace(syn_coro_2d.grid.to_arcsec(500.0), orientation=SkyOrientation(37))
    step = synthetic_2d.pixscale
    shift = Pose([grid.step, 0.0])
    source = LOD * jnp.array([-3.0, 1.0])
    image = optic.columns(source, None, [500.0], grid, pose=shift)
    x, y = grid.coordinates()
    r2 = (x / LOD + 3 - step) ** 2 + (y / LOD - 1) ** 2
    variance = synthetic_2d.psf_sigma_lod**2
    peak = synthetic_2d.occulter(np.sqrt(10)) / (2 * np.pi * variance * LOD**2)
    expected = peak * np.exp(-r2 / (2 * variance))
    np.testing.assert_allclose(image.data, expected, rtol=0, atol=ulps(128, peak))
    assert image.status[32, 0] & PIXEL_UNKNOWN
    assert image.status[32, 32] == 0
    assert image.cutoff == 1 / LOD
    turned = replace(grid, basis=((0, -grid.step), (grid.step, 0)))
    rotated = optic.columns(source, None, [500.0], turned, pose=shift)
    np.testing.assert_allclose(
        rotated.data, np.rot90(expected), rtol=0, atol=ulps(128, peak)
    )

    star = optic.columns([0.0, 0.0], 0.1 * LOD, [500.0], grid)
    level = STELLAR_LEVEL / (step * LOD) ** 2
    np.testing.assert_allclose(star.data, level, rtol=0, atol=ulps(32, level))
    assert not np.any(star.status[3:-3, 3:-3])


if vv is not None:
    test_mask_coordinates_and_calibrated_star = vv.seam("yippy", "optixstuff")(
        vv.case("coronagraph-table-contract", "code-verification")(
            test_mask_coordinates_and_calibrated_star
        )
    )


def test_fixed_wavelengths_and_scaling(tmp_path, syn_coro_1d):
    """Fails if a missing map is silently substituted or a scale is frozen.

    Two stellar levels differ by a factor of three before the squared
    angular conversion. A single scaled product keeps its own level.
    """
    cards = dict.fromkeys(("LAMBDA", "MINLAM", "MAXLAM"), 600.0)
    package = write_synthetic_yip(
        tmp_path / "red",
        stellar_level=3 * STELLAR_LEVEL,
        header_overrides=dict.fromkeys(("offaxis_psfs", "stellar_intensity"), cards),
    )
    red = open_yip(package.path).prepare()
    fixed = TableOptics((syn_coro_1d, red))
    band = Band(500.0, 600.0)
    rule = BandRule([500.0, 600.0], [45.0, 55.0], band)
    np.testing.assert_array_equal(fixed.coarse(rule, 1).nodes_nm, [600.0])
    grid = PixelGrid.regular((4, 4), LOD / 4, "arcsec")

    @eqx.filter_jit
    def levels(optic, nodes):
        return optic.columns(jnp.zeros(2), 0.1 * LOD, nodes, grid).data[:, 1, 1]

    expected = STELLAR_LEVEL / (LOD / 4 * np.array([1.0, 1.2])) ** 2
    np.testing.assert_allclose(
        levels(fixed, rule.nodes_nm),
        expected * [1, 3],
        rtol=0,
        atol=ulps(128, expected.max()),
    )
    scaled = TableOptics(syn_coro_1d, band=band)
    np.testing.assert_allclose(
        levels(scaled, rule.nodes_nm), expected, rtol=0, atol=ulps(128, expected.max())
    )
    with pytest.raises(RuntimeError, match="no table"):
        jax.block_until_ready(levels(fixed, jnp.array([500.0, 550.0])))


def test_missing_dark_cells(syn_coro_1d):
    """Fails if a zero flux erases the status of an unplaceable cell.

    Compare a prepared scene with two point reads, one beyond the hull.
    The analytic solid angle is the square of the angular pitch in radians.
    The point reader clips ringing that a linear render retains. Measured
    peak error for this lone source was 1.24e-6.
    """
    t = syn_coro_1d
    cells = PixelGrid.regular(
        (1, 2), 0.25, "lod", center=(-23.5, 0.0), frame=t.grid.frame
    )
    op = BlendSceneOperator.from_backend(t._offaxis_backend, cells)
    optic = TableOptics(SceneCoronagraph(t, (op,), cells))
    grid = PixelGrid.regular((5, 25), LOD / 4, "arcsec", center=(0, 2))
    nodes = jnp.array([500.0])
    good, lost = [
        optic.columns([x * LOD, 0.0], None, nodes, grid) for x in (5.875, 6.125)
    ]
    dark = optic.apply(jnp.zeros((1, 1, 2)), nodes, grid)
    np.testing.assert_array_equal(dark.status, good.status | lost.status)
    sky = optic.uniform(jnp.ones(1), nodes, grid)
    expected = good.data * (LOD / 4 * arcsec2rad) ** 2
    np.testing.assert_allclose(sky.data, expected, rtol=0, atol=3e-6 * expected.max())


@pytest.mark.parametrize("kind", ["integral", "mean", "undersampled"])
def test_refuse_pixel_response(tmp_path, kind):
    """Fails if a pixel is integrated twice or an aliased density admitted."""
    undersampled = kind == "undersampled"
    package = write_synthetic_yip(
        tmp_path / kind,
        npix=24,
        pixscale=0.6 if undersampled else 0.4,
        header_overrides={} if undersampled else {"offaxis_psfs": {"SAMPKIND": kind}},
    )
    if undersampled:
        with pytest.warns(UserWarning, match="Nyquist"):
            table = open_yip(package.path).prepare()
    else:
        table = open_yip(package.path).prepare()
    with pytest.raises(
        ValueError, match="undersamples" if undersampled else "SAMPKIND"
    ):
        TableOptics(table)
