"""A delivered table as an optic: units, marks, and which image serves which light."""

import os
import subprocess
import sys
from dataclasses import replace

import closed_form as cf
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.files import difference, load, save
from hwoutils.testing import ulps
from optixstuff.grids import Image, Measure, PixelGrid, SkyOrientation
from optixstuff.light import (
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    BandRule,
    Lattice,
    Pose,
    Wavefront,
    is_unknown,
)
from optixstuff.spectral import Band
from optixstuff.testing_optics import check_optics
from synthetic_yip import STELLAR_LEVEL

from yippy._sky_trans import average_sky
from yippy.export import _images
from yippy.table import TableOptics
from yippy.testing import _disk_average

try:
    import ineedvalidation as vv
except ModuleNotFoundError:
    vv = None


LOD = cf.FRAME.lod_to_arcsec(500.0)
NODE = jnp.array([500.0])


@pytest.fixture(scope="module")
def radial(tmp_path_factory):
    """The closed form along one axis."""
    return cf.write_closed_form(tmp_path_factory.mktemp("yip") / "radial")


@pytest.fixture(scope="module")
def optic(radial):
    """The closed form along one axis as an optic."""
    return TableOptics(radial)


_IMAGE_OF_A_FILE = """
import sys
from hwoutils.files import load, save
optic, offset, diameter, nodes, grid = load(sys.argv[1])
save(sys.argv[2], (optic, optic.columns(offset, diameter, nodes, grid)))
"""


@pytest.mark.medium(reason="starts a second interpreter")
def test_a_file_holds_the_optic(table_2d, tmp_path):
    """Fails if a delivered coronagraph cannot be written, or another process differs.

    The other process has to read the same optic and make the same image from it.
    """
    optic = TableOptics(table_2d)
    grid = table_2d.grid.to_arcsec(500.0)
    call = (optic, LOD * jnp.array([-2.7, 1.2]), 0.1 * LOD, NODE, grid)
    save(tmp_path / "optic.fit", call)
    x64 = str(int(jax.config.jax_enable_x64))
    subprocess.run(
        [sys.executable, "-c", _IMAGE_OF_A_FILE, "optic.fit", "image.fit"],
        cwd=tmp_path,
        env=os.environ | {"JAX_ENABLE_X64": x64},
        check=True,
        timeout=300,
    )
    other, image = load(tmp_path / "image.fit")
    assert difference(optic, other) is None
    assert difference(image, optic.columns(*call[1:])) is None


def test_every_leaf_of_a_table_is_an_array(tmp_path):
    """Fails if the band of a table is a leaf: its exposures could not be stacked."""
    optic = TableOptics(cf.write_closed_form(tmp_path / "band", band_nm=(475.0, 525.0)))
    assert optic.table.band == Band(475.0, 525.0)
    assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(optic))


@pytest.mark.medium(reason="compiled optical contract including forward and reverse AD")
def test_shared_contract(tmp_path):
    """Fails if a pose moves the source on the mask or a star is not made of points.

    The leak grows as the fourth power of the offset, so seven points, here at delivered
    offsets, average the disk of a star but for the higher powers. The points end 5.6
    lambda/D from the axis. Sky beyond them and the reading beside the mask make up to
    21 percent of the even sky. A point is clipped at zero and a map of light is not,
    which is worth 1e-6 of the peak. The end of the stamp leaves waves above the cutoff.
    """
    ring = np.sqrt(2 / 3) * 0.25
    radii = (0.1, ring, 0.5, 0.8, 1.1, 1.4, 1.8, 2.2, 3.0, 5.0, 8.0)
    table = cf.write_closed_form(
        tmp_path / "quadrant", cf.rings(radii), removed=3, npix=78, step=0.28
    )
    source = np.array([3.3, 1.45])
    check_optics(
        TableOptics(table),
        PixelGrid.regular((24, 27), 0.37 * LOD, "arcsec"),
        BandRule([500.0], [1.0], Band(499.5, 500.5)),
        offset_arcsec=LOD * source,
        edge_arcsec=LOD * np.array([8.0, 0.0]),
        beyond_arcsec=LOD * np.array([8.1, 0.0]),
        refused_nm=501.0,
        throughput=1.02 * cf.transmission(np.hypot(*source), removed=3),
        diameter_arcsec=0.5 * LOD,
        pose=Pose(LOD * np.array([0.12, -0.08])),
        rtol=3e-6,
        spilled=0.15,
        sky_rtol=0.21,
        band_rtol=1e-3,
        average_rtol=0.1,
    )


def test_mask_coordinates_and_delivered_star(table_2d, synthetic_2d):
    """Fails if a mirrored image, a delivered star or an area factor is lost.

    A source at a delivered offset and a pose of one pixel have a Gaussian density at
    all pixel centers. Allow 128 roundings at peak for the Fourier shift and
    reconstruction. A star of diameter zero is a star and not a point.
    """
    optic = TableOptics(table_2d)
    grid = replace(table_2d.grid.to_arcsec(500.0), orientation=SkyOrientation(37))
    step = synthetic_2d.pixscale
    shift = Pose([grid.step, 0.0])
    source = LOD * jnp.array([-3.0, 1.0])
    image = optic.columns(source, None, NODE, grid, pose=shift)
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
    rotated = optic.columns(source, None, NODE, turned, pose=shift)
    np.testing.assert_allclose(
        rotated.data, np.rot90(expected), rtol=0, atol=ulps(128, peak)
    )

    level = STELLAR_LEVEL / (step * LOD) ** 2
    for diameter in (0.0, 0.1):
        star = optic.columns([0.0, 0.0], diameter * LOD, NODE, grid)
        np.testing.assert_allclose(star.data, level, rtol=0, atol=ulps(32, level))
        assert not np.any(star.status[3:-3, 3:-3])


if vv is not None:
    test_mask_coordinates_and_delivered_star = vv.seam("yippy", "optixstuff")(
        vv.case("coronagraph-table-contract", "code-verification")(
            test_mask_coordinates_and_delivered_star
        )
    )


def test_star_beside_the_axis(optic):
    """Fails if a pointing error turns the leak of a star into blended points.

    The leak grows as the sixth power of the offset, and blends of the first images are
    a thousand times too bright. The equal star has the right mean square distance and
    not the right mean sixth power, which costs up to a factor of 2.1 in the mean leak.
    """
    grid = PixelGrid.regular((40, 40), LOD / 4, "arcsec")
    x, y = (np.asarray(axis) / LOD for axis in grid.coordinates())
    dark = (np.hypot(x, y) > 2.5) & (np.hypot(x, y) < 4.8)
    image = cf.images(x[dark], y[dark])

    @eqx.filter_jit
    def leak(at, diameter):
        star = optic.columns(jnp.stack([at, 0.0]), diameter, NODE, grid)
        return jnp.mean(star.data[dark]), star.status

    def read(at, diameter):
        return leak(jnp.asarray(at) * LOD, jnp.asarray(diameter) * LOD)

    for diameter, at in (
        (0.03, 0.0),
        (0.03, 0.02),
        (0.03, 0.1),
        (0.0, 0.1),
        (0.1, 0.1),
    ):
        truth = _disk_average(lambda u, v: image(at + u, v), diameter, 8, 32)  # noqa: B023
        found, status = read(at, diameter)
        assert 1 / 2.1 < found * LOD**2 / np.mean(truth) < 2.1, (diameter, at)
        assert not np.any(status)

    for argnum in (0, 1):
        slope = jax.jacfwd(leak, argnums=argnum, has_aux=True)
        assert np.isfinite(slope(jnp.asarray(0.0), jnp.asarray(0.0))[0])


def test_star_without_a_delivered_image(optic):
    """Fails if a star beyond the diameters is read from the images beside the axis.

    Far from the axis it is seven points. When its disk reaches the first offset, 0.156
    from the axis, nothing is known of the image, however far from the star, also where
    the seven points themselves are beyond it. A disk across the edge of the table has
    the marks of a source without a place. A diameter below zero is refused.
    """
    grid = PixelGrid.regular((8, 8), 0.5 * LOD, "arcsec")
    for at, diameter in ((0.0, 1.5), (0.5, 1.1), (0.2, 1.5), (0.8, 1.5)):
        unknown = optic.columns([at * LOD, 0.0], diameter * LOD, NODE, grid)
        assert np.all(is_unknown(unknown.status)) and not np.any(unknown.data)
    with pytest.raises(RuntimeError, match="nonnegative diameter"):
        jax.block_until_ready(optic.columns([0.0, 0.0], -0.1, NODE, grid).data)
    edge = np.array([7.1 * LOD, 0.0]), 2.0 * LOD
    beyond = optic.columns(*edge, NODE, grid)
    np.testing.assert_array_equal(beyond.status, optic.mark_source(False, *edge, grid))
    assert not np.any(beyond.data)

    at, diameter = np.array([4.0, 0.0]), 1.5
    star = optic.columns(LOD * at, diameter * LOD, NODE, grid)
    turn = np.pi / 3 * np.arange(6)
    ring = np.sqrt(2 / 3) * diameter / 2 * np.stack([np.cos(turn), np.sin(turn)])
    points = [optic.columns(LOD * (at + p), None, NODE, grid).data for p in ring.T]
    middle = optic.columns(LOD * at, None, NODE, grid).data
    expected = middle / 4 + sum(points) / 8
    # The seven positions differ in their last bit, which the slope of an image scales.
    np.testing.assert_allclose(
        star.data, expected, rtol=0, atol=ulps(128, middle.max())
    )
    assert not np.any(star.status)


def test_marks_where_an_image_ends(tmp_path, optic):
    """Fails if a sample that the moved image does not reach passes for a dark one.

    A table along +x is moved by 8 lambda/D for a source at (0, 8), and its stamp ends
    at 10, so nothing is known from 2 below the axis on, nor from 2 right of it, and
    from 2 above it for a source at (0, -8). The detector is displaced by (1, 0.5), and
    the ends move with the image. On the stamp of a delivered offset nothing ends.
    Without an image on the axis, a point nearer than the first offset is unknown.
    """
    grid = PixelGrid.regular((30, 30), 0.5 * LOD, "arcsec")
    x, y = (np.asarray(axis) / LOD for axis in grid.coordinates())
    pose = Pose(LOD * np.array([1.0, 0.5]))
    u, v = x - 1.0, y - 0.5
    for side in (1, -1):
        image = optic.columns([0.0, 8 * side * LOD], None, NODE, grid, pose=pose)
        cut = np.asarray(image.status) & SOURCE_LEFT_OUT != 0
        np.testing.assert_array_equal(cut, (v * side < -1.5) | (u > 1.5))
        truth = cf.images(u, v)(0.0, 8.0 * side) / LOD**2
        peak = cf.images(0.0, 8.0)(0.0, 8.0) / LOD**2
        assert np.max(np.abs(image.data - truth)[~cut]) < 0.01 * peak
        near = np.hypot(u, v - 8 * side) <= 4
        np.testing.assert_array_equal(is_unknown(image.status), cut & near)
    assert not np.any(optic.columns([8 * LOD, 0.0], None, NODE, grid).status)

    table = cf.write_closed_form(tmp_path / "yip", (0.8, 1.6, 3.0, 5.0))
    dark = TableOptics(table)
    assert not np.any(dark.columns([0.8 * LOD, 0.0], None, NODE, grid).status)
    inside = [0.2 * LOD, 0.0], None
    lost = dark.columns(*inside, NODE, grid)
    np.testing.assert_array_equal(lost.status, dark.mark_source(False, *inside, grid))
    assert not np.any(lost.data)


@pytest.mark.parametrize("kind", ["radial", "quadrant"])
def test_even_sky_is_the_delivered_map(tmp_path, kind):
    """Fails if the noise of a map, its unit or the sky beyond the lattice is wrong.

    A part that changes sign through the center is noise for either symmetry. The cubic
    spline of the samples is right to 2e-3 where the transmission bends most, and moved
    by a quarter of a pixel here.
    """
    offsets = cf.OFFSETS_LOD if kind == "radial" else cf.rings((0.5, 1.5, 4.0, 8.0))
    axis = np.asarray(PixelGrid.focal(80, 0.25, cf.FRAME).regular_axes()[0])
    x, y = np.meshgrid(axis, axis)
    sky = cf.transmission(np.hypot(x, y)) + 0.1 * np.tanh(x) * np.cos(y)
    optic = TableOptics(cf.write_closed_form(tmp_path / "yip", offsets, sky=sky))
    grid = PixelGrid.regular((30, 30), 0.3 * LOD, "arcsec")
    pose = Pose([LOD / 16, 0.0])
    image = optic.uniform(jnp.array([3.0]), NODE, grid, pose=pose)
    u, v = (np.asarray(axis) / LOD for axis in grid.coordinates())
    expected = 3 * arcsec2rad**2 * cf.transmission(np.hypot(u - 1 / 16, v))
    np.testing.assert_allclose(image.data, expected, rtol=0, atol=3e-3 * expected.max())
    assert not np.any(image.status) and image.axes == ()


def test_even_sky_on_a_map_that_is_not_square():
    """Fails if the corners of a map, which no whole circle reaches, stop the reader.

    A noise of one percent must not grow there.
    """
    grid = PixelGrid.focal(80, 0.25, cf.FRAME)
    grid = replace(grid, shape=(64, 80), center_x=40.5, center_y=31.5)
    level = cf.transmission(np.asarray(grid.radius()))
    sky = Image(level, grid, (), Measure.intensive(), "transmission")
    np.testing.assert_allclose(average_sky(sky, "1d").data, level, rtol=0, atol=2e-3)
    noise = 0.01 * np.random.default_rng(0).normal(size=level.shape)
    noisy = average_sky(replace(sky, data=level + noise), "1d").data
    np.testing.assert_allclose(noisy, level, rtol=0, atol=0.02)


def test_one_wavelength_and_scaling(table_1d, tmp_path):
    """Fails if a missing wavelength is silently served or a scale is frozen.

    The level of a star keeps its fraction per lambda/D, so its density per square
    arcsec falls as the square of the wavelength. A band of width zero is one shifted
    wavelength, with one image.
    """
    grid = PixelGrid.regular((4, 4), LOD / 4, "arcsec")

    @eqx.filter_jit
    def levels(optic, nodes):
        return optic.columns(jnp.zeros(2), 0.1 * LOD, nodes, grid).data[..., 1, 1]

    nodes = jnp.array([500.0, 600.0])
    expected = STELLAR_LEVEL / (LOD / 4 * np.array([1.0, 1.2])) ** 2
    scaled = TableOptics(table_1d, band=Band(500.0, 600.0))
    np.testing.assert_allclose(
        levels(scaled, nodes), expected, rtol=0, atol=ulps(128, expected.max())
    )
    alone = TableOptics(table_1d)
    np.testing.assert_allclose(
        levels(alone, NODE), expected[0], rtol=0, atol=ulps(128, expected[0])
    )
    with pytest.raises(RuntimeError, match="no table"):
        jax.block_until_ready(levels(alone, nodes))
    shifted = TableOptics(table_1d, band=Band(600.0, 600.0))
    np.testing.assert_allclose(
        levels(shifted, nodes[1:]), expected[1], rtol=0, atol=ulps(128, expected[1])
    )
    rule = BandRule([500.0, 600.0], [45.0, 55.0], Band(500.0, 600.0))
    assert np.all(np.isin(alone.coarse(rule, 1).nodes_nm, rule.nodes_nm))
    # The wavelength of a single plane can differ from its coordinate unit.
    table = cf.write_closed_form(
        tmp_path,
        (0.0, 1.0, 2.0),
        npix=32,
        band_nm=(450.0, 450.0),
        diameters_lod=(0, 0.05),
    )
    mono = TableOptics(table)
    assert mono.band == Band(450.0, 450.0)
    native = table.grid.to_arcsec(500.0)
    grid, _, offsets = _images(mono, 450.0, None)
    np.testing.assert_array_max_ulp(offsets, np.arange(3) * 500 / 450, maxulp=2)
    assert grid.step == pytest.approx(native.step)
    given = table.points.images[1] / native.pixel_area
    for nm in (450.0, 600.0):
        optic = mono if nm == 450.0 else TableOptics(table, band=Band(450.0, 600.0))
        ratio = nm / 450.0
        screen = table.grid.to_arcsec(500.0 * ratio)
        image = optic.columns([LOD * ratio, 0.0], None, [nm], screen)
        np.testing.assert_allclose(
            image.data.reshape(native.shape) * ratio**2,
            given,
            rtol=0,
            atol=ulps(512, given.max()),
        )
    # A rule needs nodes for a table whose image moves with the wavelength only.
    assert scaled.varies_with_wavelength and not alone.varies_with_wavelength
    assert scaled.lod_arcsec(600.0) == pytest.approx(1.2 * scaled.lod_arcsec(500.0))
    with pytest.raises(ValueError, match="telescope that holds still"):
        alone.columns(jnp.zeros(2), 0.1 * LOD, NODE, grid, Wavefront((), []))


def test_a_line_at_negative_x_is_exported_from_its_mirror_images(tmp_path):
    """Fails if a table that is read at x > 0 is exported at the places of its file."""
    table = cf.write_closed_form(
        tmp_path, (-2.0, -1.0), npix=32, diameters_lod=(0, 0.05)
    )
    _, _, offsets = _images(TableOptics(table), 500.0, None)
    np.testing.assert_array_equal(offsets, [1.0, 2.0])


def test_average_in_another_band(tmp_path, optic):
    """Fails if a band average is refused outside its own band or placed off center.

    The table averages 460 to 570 nm, and its lambda/D is that of LAMBDA, 500 nm, and
    not of the center at 515 nm. In a band centered on 660 nm the source and the samples
    scale by 660 / 515, and the cutoff with the blue edge of the average. The images are
    right to 1 percent between the samples. A band 1.3 times as wide is refused.
    Optics that are moved to a band hold the arrays that they came from, and give the
    same images as optics that are made for it, marks included.
    """
    table = cf.write_closed_form(tmp_path / "yip", band_nm=(460.0, 570.0))
    own, moved = TableOptics(table), TableOptics(table, band=Band(600.0, 720.0))
    grid = PixelGrid.regular((12, 12), LOD / 2, "arcsec")
    scale = 660 / 515
    wide = PixelGrid.regular((12, 12), scale * LOD / 2, "arcsec")
    at = np.array([2.038, 0.0])
    here = own.columns(LOD * at, None, [470.0, 530.0], grid)
    there = moved.columns(scale * LOD * at, None, [610.0, 700.0], wide)
    assert here.axes == there.axes == ()
    truth = cf.images(*(np.asarray(axis) / LOD for axis in grid.coordinates()))(*at)
    np.testing.assert_allclose(
        here.data * LOD**2, truth, rtol=0, atol=0.01 * truth.max()
    )
    np.testing.assert_allclose(
        there.data * scale**2, here.data, rtol=0, atol=ulps(256, here.data.max())
    )
    assert here.cutoff == own.lattice(grid).cutoff == pytest.approx(1 / (0.92 * LOD))
    assert there.cutoff == pytest.approx(1 / (scale * 0.92 * LOD))
    # An export at 515 nm finds sources and samples where they are for 500 nm.
    pixels, _, offsets = _images(own, 515.0, None)
    due = np.array(cf.OFFSETS_LOD) * 500 / 515
    np.testing.assert_array_max_ulp(offsets, due, maxulp=2)
    assert pixels.step == pytest.approx(table.grid.step * LOD)
    said = "430 to 570 nm is a band 28 percent wide.*over 21.4 percent.*up to 26.7:"
    with pytest.raises(ValueError, match=said):
        TableOptics(table, band=Band(430.0, 570.0))
    shared = own.with_band(Band(600.0, 720.0))
    assert shared._own is own._own and shared.band == moved.band
    wide = PixelGrid.regular((12, 12), 1.32 * 1.9 * LOD, "arcsec")
    light = jnp.ones((1, *moved.lattice(wide).grid.shape))
    one, other = (o.apply(light, [650.0], wide) for o in (shared, moved))
    assert 0 < np.count_nonzero(one.status) < one.status.size
    np.testing.assert_array_equal(one.data, other.data)
    np.testing.assert_array_equal(one.status, other.status)
    # One wavelength that scales over a band has no single image to share.
    assert optic.with_band(Band(450.0, 550.0))._own is None


def test_own_lattice(optic):
    """Fails if ordinary light marks an image, or a point that is cut off does not.

    The square ends within a point of the last source, 8 lambda/D out, and light may
    come from 1.75 lambda/D inside it. Its images are moved by up to that much on a
    stamp of 10, so they cover 1.5 lambda/D about the axis.
    """
    grid = PixelGrid.regular((5, 5), LOD / 2, "arcsec")
    lattice = optic.lattice(grid)
    half = float(np.max(lattice.grid.coordinates()[0])) / LOD
    assert 8 / np.sqrt(2) - 0.25 < half <= 8 / np.sqrt(2)
    assert lattice.room_arcsec / LOD == pytest.approx(half - 1.75)
    assert lattice.cutoff == pytest.approx(1 / LOD)
    assert 1e-3 < lattice.error < 1.1e-3
    light = jnp.ones((1, *lattice.grid.shape))
    assert not np.any(optic.apply(light, NODE, grid).status)


@pytest.mark.parametrize("kind", ["line", "quadrant", "full"])
def test_own_lattice_adds_up_its_points(tmp_path, monkeypatch, kind):
    """Fails if light on all points at once is not the sum of its points.

    A point without a budget for the operator is read by itself. Images are mirrored
    into all quadrants or, for a full table, taken from their own side. On a wider grid
    the marks must be those of the sum, also without an image on the axis, where the
    points inside the first offset have no place. The render keeps the ringing below
    zero that a single point clips, up to 4e-5 of the peak with all points lit. The
    stamps are 12 lambda/D wide, and the light of a point counts within a quarter of it.
    """
    radii, mask = (0.9, 1.4, 2.0, 3.0, 5.0), 6
    offsets = radii if kind == "line" else cf.rings(radii)
    if kind == "full":
        offsets, mask = cf.rings(radii, range(0, 360, 45)), cf.ONE_SIDED
    table = cf.write_closed_form(
        tmp_path / "yip", offsets, npix=48, removed=mask, diameters_lod=(0.0, 0.1)
    )
    at_once = TableOptics(table)
    monkeypatch.setattr("yippy.table.DEFAULT_MAX_BYTES", 1)
    one_by_one = TableOptics(table)
    assert one_by_one._own is None
    assert at_once.support.radius_arcsec == pytest.approx(3 * LOD)
    grid = PixelGrid.regular((11, 13), 0.9 * LOD, "arcsec", center=(3.0, 2.0))
    points, pose = at_once.lattice(grid).grid, Pose([0.3 * LOD, 0.0])
    light = jnp.asarray(np.random.default_rng(0).random((1, *points.shape)))
    fast, slow = (o.apply(light, NODE, grid, pose=pose) for o in (at_once, one_by_one))
    np.testing.assert_array_equal(fast.status, slow.status)
    assert np.any(is_unknown(fast.status)) and not np.all(is_unknown(fast.status))
    known = ~np.asarray(is_unknown(fast.status))
    peak = float(slow.data.max())
    np.testing.assert_allclose(
        fast.data[known], slow.data[known], rtol=0, atol=1e-4 * peak
    )


def test_light_on_another_lattice(optic):
    """Fails if light on points of the caller is rendered on the optic's own points."""
    grid = PixelGrid.regular((6, 9), LOD / 2, "arcsec")
    points = PixelGrid.regular((1, 2), 0.45 * LOD, "arcsec", center=(-5.0, 0.0))
    lattice = Lattice(points, 1 / LOD, points=None)
    light = jnp.array([[[1.0, 3.0]]])
    image = optic.apply(light, NODE, grid, lattice=lattice)
    at = (2.25, 2.7)
    single = [optic.columns([x * LOD, 0.0], None, NODE, grid).data for x in at]
    expected = single[0] + 3 * single[1]
    np.testing.assert_allclose(
        image.data, expected, rtol=0, atol=ulps(128, expected.max())
    )
    own = optic.lattice(grid)
    light = jnp.ones((1, *own.grid.shape))
    same = optic.apply(light, NODE, grid, lattice=own)
    np.testing.assert_array_equal(same.data, optic.apply(light, NODE, grid).data)


def test_refuse_points_too_far_apart(tmp_path):
    """Fails if a table that cannot fill a lattice gives one."""
    table = cf.write_closed_form(tmp_path / "yip", npix=44, step=0.45)
    grid = PixelGrid.regular((4, 4), LOD, "arcsec")
    with pytest.raises(ValueError, match=r"0.375 or less"):
        TableOptics(table).lattice(grid)


def test_refuse_a_long_sum(table_1d):
    """Fails if one image scaled over a band streams its own points for hours."""
    optic = TableOptics(table_1d, band=Band(500.0, 600.0))
    grid = PixelGrid.regular((4, 4), LOD, "arcsec")
    light = jnp.ones((8, *optic.lattice(grid).grid.shape))
    with pytest.raises(ValueError, match="single points"):
        optic.apply(light, jnp.linspace(500.0, 600.0, 8), grid)


def test_support_is_four_resolution_elements(optic):
    """Fails if the reach of a source that cannot be placed moves."""
    np.testing.assert_allclose(optic.support.radius_arcsec, 4 * LOD, rtol=1e-12)
