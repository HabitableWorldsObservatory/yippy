"""What a source between two delivered offsets looks like, against a closed form."""

import closed_form as cf
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff.grids import Image, Measure, PixelGrid

from yippy._blend import OffsetBlend
from yippy._layout import LayoutKind
from yippy._points import PointImages

# The offsets of a public quadrant package beside its mask, on a stamp that ends at 10.
SPARSE_LOD = (0.0, 0.695, 1.017, 1.602, 2.863, 5.303, 8.0)


@pytest.fixture(scope="module")
def sparse(tmp_path_factory):
    """The closed form at few offsets along one axis."""
    path = tmp_path_factory.mktemp("yip") / "sparse"
    return cf.write_closed_form(path, SPARSE_LOD)


@eqx.filter_jit
def _read(table, at):
    return table.read_point(*at)[0].data


def _in_proportion(table):
    """Return a table whose images are mixed in proportion to the distance."""
    blend = OffsetBlend(table.points.offsets, table.points.layout)
    return eqx.tree_at(lambda t: t.points.blend, table, blend)


def test_light_between_offsets(sparse):
    """Fails if the light of a source is a straight line from one offset to the next.

    That line is 12 percent too faint at 2.2 lambda/D, and its core 16 percent. The sky
    map of this mask is the light of a source, so with it the light is right to 1
    percent and the core to 4, which is what the changing shape leaves.
    """
    x, y = (np.asarray(axis) for axis in sparse.grid.coordinates())
    image = cf.images(x, y)
    straight = _in_proportion(sparse)
    worst = 0.0
    for at in (1.3, 1.9, 2.2, 2.6, 3.5, 4.5, 6.5):
        truth = image(at, 0.0)
        core = np.hypot(x - at, y) < 0.7
        read = _read(sparse, (at, 0.0))
        np.testing.assert_allclose(read.sum(), truth.sum(), rtol=0.01, err_msg=f"{at}")
        np.testing.assert_allclose(
            read[core].sum(), truth[core].sum(), rtol=0.04, err_msg=f"{at}"
        )
        line = _read(straight, (at, 0.0))
        worst = max(worst, abs(float(line[core].sum() / truth[core].sum()) - 1))
    assert worst > 0.1


@pytest.mark.parametrize(
    ("mask", "angles", "places", "error"),
    [
        (cf.WIDE, range(0, 91, 30), ((4.1, 0), (4.1, 90), (2.2, 90), (2.2, 45)), 0.2),
        (
            cf.ONE_SIDED,
            range(0, 360, 30),
            ((2.2, 0), (6.5, 180), (4.1, -90), (0.9, 45), (2.2, -45)),
            1.5,
        ),
    ],
    ids=["wide", "one-sided"],
)
def test_mask_that_differs_between_directions(tmp_path, mask, angles, places, error):
    """Fails if one direction takes its light from another.

    One mask cuts in farther along x than along y, the other is open toward +x alone.
    The light is right to 4 percent on each axis and at 45 degrees, halfway between two
    offsets and two angles. In proportion to the distance it is off by 23 percent, and
    by a factor of 3 beside the closed half.
    """
    offsets = cf.rings(SPARSE_LOD[1:], angles)
    table = cf.write_closed_form(
        tmp_path / "yip", offsets, removed=mask, diameters_lod=(0.0, 0.1)
    )
    straight = _in_proportion(table)
    x, y = (np.asarray(axis) for axis in table.grid.coordinates())
    image = cf.images(x, y, mask)
    worst = 0.0
    for radius, angle in places:
        at = radius * np.cos(np.radians(angle)), radius * np.sin(np.radians(angle))
        truth = image(*at).sum()
        np.testing.assert_allclose(
            _read(table, at).sum(), truth, rtol=0.04, err_msg=f"{radius}, {angle}"
        )
        worst = max(worst, abs(float(_read(straight, at).sum() / truth) - 1))
    assert worst > error


@pytest.mark.parametrize("kind", ["axis", "rings", "full"])
def test_delivered_offset_is_exact(tmp_path, sparse, kind):
    """Fails if a delivered offset does not give its image, or has no slope there.

    The image is equal to the last bit, mirrored in x and in y where the source is
    unless the table is full, which has its own images there. A fit passes through every
    ring and every angle, so the weights and the image must have a slope on them, the
    one beside them on one side, and up to them. The axes of a quadrant are angles too.
    An image grows with the delivered ones, and once.
    """
    table, at = sparse, (1.602, 0.0)
    if kind != "axis":
        turn = (0, 30, 60, 90) if kind == "rings" else range(0, 360, 30)
        mask = 6 if kind == "rings" else cf.ONE_SIDED
        offsets = cf.rings((0.9, 1.6, 3.0), turn)
        table = cf.write_closed_form(
            tmp_path / kind, offsets, removed=mask, diameters_lod=(0.0, 0.1)
        )
        at = tuple(cf.rings((1.6,))[2])
    points, offsets = table.points, table.points.offsets

    def stored(x, y):
        index = int(np.argmin(np.hypot(*(np.asarray(offsets) - (x, y)).T)))
        return np.asarray(offsets)[index], points.images[index] / table.grid.pixel_area

    _, image = stored(*at)
    np.testing.assert_array_equal(_read(table, at), image)
    for u, v in ((-1, 1), (1, -1)):
        there, turned = (u * at[0], v * at[1]), image[::v, ::u]
        if kind == "full":
            there, turned = stored(*there)
        if kind != "axis" or v > 0:  # a source on the axis is on neither side of it
            np.testing.assert_array_equal(_read(table, there), turned)

    def brighter(size):
        larger = eqx.tree_at(lambda one: one.images, points, size * points.images)
        return larger.image(*at).data

    np.testing.assert_allclose(jax.jacfwd(brighter)(1.0), image, rtol=1e-12)

    @eqx.filter_jit
    def slope(radius, angle, argnum):
        return jax.jacfwd(lambda *at: points.blend(*at)[1], argnum)(radius, angle)

    ring, tiny = float(np.hypot(*at)), 1e-7
    before, near, here, after = (
        slope(jnp.asarray(radius), jnp.asarray(0.3), 0)
        for radius in (ring - 1e-3, ring - tiny, ring, ring + tiny)
    )
    np.testing.assert_allclose(near, before, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(here, after, rtol=1e-5, atol=1e-5)
    if kind == "rings":
        inner = slope(jnp.asarray(2.0), jnp.asarray(0.3), 1)
        for angle in np.radians([0, 30, 60, 90]):
            there = slope(jnp.asarray(2.0), jnp.asarray(angle), 1)
            np.testing.assert_allclose(jnp.abs(there), jnp.abs(inner), rtol=0.05)
    weigh = np.random.default_rng(0).normal(size=table.grid.shape)
    total = eqx.filter_jit(
        jax.grad(lambda x, y: jnp.sum(weigh * _read(table, (x, y))), argnums=(0, 1))
    )
    assert np.all(np.isfinite(total(0.0, 0.0)))
    # A corner of four ways of mixing: along the ring and across it, on both sides.
    angle = np.arctan2(at[1], at[0])
    on, *beside = (
        np.array(total((ring + d) * np.cos(angle + e), (ring + d) * np.sin(angle + e)))
        for d, e in ((0, 0), *((d, e) for d in (tiny, -tiny) for e in (tiny, -tiny)))
    )
    assert min(np.max(np.abs(on - near)) for near in beside) < 1e-4 * np.max(np.abs(on))


def test_a_dark_pixel_at_its_own_offset():
    """Fails if clipping halves the slope of a delivered zero in its own light.

    The read is the identity on nonnegative samples, so the right slope and the
    curvature of half its square are both one, even next to a bright pixel.
    """
    grid = PixelGrid.focal(7, 0.25, cf.FRAME)
    images = np.zeros((3, 7, 7))
    images[:, 3, 4] = 0.5
    offsets = np.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.0]])
    points = PointImages(images, offsets, grid)

    def pixel(value):
        changed = points.images.at[1, 3, 2].set(value)
        moved = eqx.tree_at(lambda p: p.images, points, changed)
        return moved.image(0.25, 0.0).integrated().data[3, 2]

    values = jnp.array([0.0, 1e-18, 0.01])
    curvature = jax.jacfwd(jax.grad(lambda x: pixel(x) ** 2 / 2))
    for fn in (jax.grad(pixel), curvature):
        np.testing.assert_array_equal(jax.jit(jax.vmap(fn))(values), 1.0)


GRID = PixelGrid.focal(144, 1 / 12, cf.FRAME)


def _light(levels, offsets=(0.0, 1.0, 2.0, 4.0, 5.5), sky=None):
    """Return the total light, by place, of images with these totals.

    Each image is flat, on a stamp that ends at 6 lambda/D.
    """
    images = np.asarray(levels, float)[:, None, None] * np.ones(GRID.shape) / 144**2
    offsets = np.asarray(offsets)
    layout = LayoutKind.QUARTER
    if offsets.ndim == 1:
        offsets = np.stack([offsets, 0 * offsets], axis=1)
        layout = LayoutKind.RADIAL
    if sky is not None:
        level = sky(np.asarray(GRID.radius()))
        sky = Image(level, GRID, (), Measure.intensive(), "transmission")
    blend = OffsetBlend(offsets, layout, images, GRID, sky)

    def light(radius, angle=0.0):
        index, weights = blend(jnp.asarray(radius), jnp.asarray(angle))
        return float(weights @ np.asarray(levels)[np.asarray(index)])

    return light


def _same(light):
    """Return a light of order one with the rounding of a read."""
    return pytest.approx(light, abs=float(ulps(16, 1.0)))


def test_curve_without_a_sky_map():
    """Fails if the totals of the images are not met, or are overshot between them.

    Without a map the light follows a monotone cubic through the totals. A gap whose
    outer source is within 2 lambda/D of the end of the stamp has its light cut, so its
    images are mixed in proportion to the distance. In a square lattice the light is
    linear in the angle along each ring, here at 45 degrees from 0.1 to 0.3. Offsets a
    thousandth of a lambda/D apart are two.
    """
    levels = np.array([0.0, 0.1, 0.5, 0.7, 0.1])
    light = _light(levels)
    for radius, level in zip((0.0, 1.0, 2.0, 4.0, 5.5), levels, strict=True):
        assert light(radius) == _same(level)
    rise = [light(radius) for radius in np.linspace(1, 4, 25)]
    assert np.all(np.diff(rise) > 0) and light(3.0) > 0.6
    assert light(4.75) == _same(0.4)
    close = _light(levels[:3], (0.0, 1.0, 1.001))
    assert close(1.0) == _same(0.1) and close(1.001) == _same(0.5)
    corners = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    lattice = _light([0.0, 0.3, 0.1, 0.4], corners)
    assert lattice(1.0, np.pi / 4) == _same(0.2)
    assert 0.2 < lattice(1.2, np.pi / 4) < 0.4


def test_where_the_sky_map_guides():
    """Fails if a map that does not show the light decides on it, or one spike of it.

    The light rises from 0.1 to 0.5 between 1 and 4 lambda/D, or falls. A map with a
    step at 1.6 moves the change there, whatever its floor. One that changes the other
    way, by much less, or ends before, says nothing. A spike of three samples pulls the
    samples beside it up and leaves the far half alone.
    """
    offsets, up = (0.0, 1.0, 4.0), np.array([0.0, 0.1, 0.5])
    curve = _light(up, offsets)(2.5)

    def step(first, last):
        return lambda r: np.where(r < 1.6, first, last)

    assert _light(up, offsets, step(0.1, 0.5))(2.5) == pytest.approx(0.5, rel=0.03)
    assert _light(up, offsets, step(3.1, 3.5))(2.5) == pytest.approx(0.5, rel=0.03)
    down = np.array([0.0, 0.5, 0.1])
    assert _light(down, offsets, step(0.5, 0.1))(2.5) == pytest.approx(0.1, rel=0.1)
    for sky in (step(0.5, 0.1), step(0.1, 0.25)):
        assert _light(up, offsets, sky)(2.5) == _same(curve)

    def spike(r):
        ramp = 0.1 + 0.4 * np.clip((r - 1) / 3, 0, 1)
        return ramp + 0.4 * np.exp(-(((r - 1.2) / 0.1) ** 2))

    noisy = _light(up, offsets, spike)
    assert noisy(3.5) == pytest.approx(0.1 + 0.4 * 2.5 / 3, rel=0.01)
    assert noisy(1.2) < 0.3
