"""The blend read of a source between the offsets of a package.

The shipped two-dimensional deliveries tabulate nodes on rings of constant
radius. A source between two rings must read a throughput between the two ring
values, rising with radius, rather than the value of whichever ring sits
closest in an inverse-distance sense. Beside a mask, where the throughput
bends between two offsets, it must follow the bend.
"""

from unittest.mock import patch

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import roundoff
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from scipy.special import jv
from synthetic_yip import write_synthetic_yip

from yippy import open_yip
from yippy._blend import OffsetBlend
from yippy._offjax import OffJAX

FRACTIONS = np.array([0.25, 0.5, 0.75])
RING_LO, RING_HI = 1.6, 2.9
# The spike measured the radial-linear miss at 2.6 percent on this ramp at the
# quarter point, against 11.6 percent for the previous four-nearest read.
RAMP_TOL = 0.03


@pytest.mark.parametrize("azimuth_deg", [0.0, 15.0, 45.0])
def test_a_source_between_rings_reads_the_analytic_throughput_ramp(
    azimuth_deg, synthetic_rings
):
    """A source between rings reads T(r) = r^2 / (r^2 + a^2) and rises with r.

    The package has rings at 1.0, 1.6 and 2.9 lambda/D with four azimuths and
    Gaussian cores, so the stored throughput is the analytic ramp and the core
    shape is shift invariant: the summed read of a source is its throughput
    times the same constant as a stored node. Sources at a quarter, a half and
    three quarters of the gap between the 1.6 and 2.9 rings, on and between
    azimuth nodes, must read within 3 percent of the analytic value (basis:
    spike, radial-linear miss 2.6 percent) and must increase strictly with
    radius. The previous four-nearest inverse-distance read took its nodes from
    the 1.0 ring at the quarter point and missed by 11.6 percent; a 1.05
    weight mutant also fails the tolerance.

    Fails if the read saturates at a nearer ring (a stair) or leaves the ramp.
    """
    backend = open_yip(synthetic_rings.path).prepare()._offaxis_backend
    radius = RING_LO + FRACTIONS * (RING_HI - RING_LO)
    phi = np.radians(azimuth_deg)
    sums = np.asarray(
        backend.create_psfs(
            jnp.asarray(radius * np.cos(phi)), jnp.asarray(radius * np.sin(phi))
        ).data.sum(axis=(-1, -2))
    )
    node = float(
        backend.create_psfs(jnp.asarray([RING_LO]), jnp.asarray([0.0]))
        .data.sum(axis=(-1, -2))
        .item()
    )
    expected = synthetic_rings.occulter(radius) / synthetic_rings.occulter(RING_LO)
    np.testing.assert_allclose(sums / node, expected, rtol=RAMP_TOL, atol=0.0)
    assert np.all(np.diff(sums) > 0)


def test_whole_pixel_shift_beyond_padding(tmp_path):
    """Match a large-pad read when an integer shift wraps bright edge pixels.

    A seven-pixel shift crosses both two-pixel margins. Three columns wrap
    onto the detector outside the translated window. The reference has 48
    pixels per side. Integer translation is exact up to FFT roundoff.

    A 96-operation budget covers FFT shifting and blend arithmetic at peak scale.
    """
    fixture = write_synthetic_yip(
        tmp_path / "wide",
        npix=32,
        min_offset_lod=4.0,
        max_offset_lod=8.0,
        offset_step_lod=4.0,
        psf_sigma_lod=4.0,
        occulter_floor=1.0,
    )
    package = open_yip(fixture.path)
    x = 4.0 - 7 * fixture.pixscale
    with patch("yippy._offjax.blend_pad", return_value=2):
        actual = package.prepare().source_psfs(None, x, 0.0)
    with patch("yippy._offjax.blend_pad", return_value=48):
        expected = package.prepare().source_psfs(None, x, 0.0)
    assert bool(actual.valid[0]) and bool(expected.valid[0])
    peak = float(expected.image.data.max())
    assert peak > 0
    np.testing.assert_allclose(
        actual.image.data,
        expected.image.data,
        rtol=0,
        atol=float(roundoff(peak, n_ops=96, dtype=actual.image.data.dtype)),
    )


GRID = PixelGrid.focal(64, 0.25, Frame(500.0, 6.0, "circumscribed"))


def _masked_optic(removed):
    """Return the images and the sky map of an ideal mask behind a clear pupil.

    The mask removes the first ``removed`` of piston, tilt along x and tilt along y
    from the field, whose focal-plane fields ``m_i`` are Bessel functions. A source at
    ``s`` then has the image ``pi / 4 (m_0(x - s) - sum_i m_i(s) m_i(x))^2``, and the
    light of a source and the sky map are both ``1 - sum_i m_i^2``. Three are a round
    mask. Two are a mask that cuts in farther along x than along y.
    """

    def modes(x, y):
        r, turn = np.hypot(x, y), np.arctan2(y, x)
        z = np.pi * np.maximum(r, 1e-9)
        piston, tilt = 2 * jv(1, z) / z, 4 * jv(2, z) / z
        return np.stack([piston, tilt * np.cos(turn), tilt * np.sin(turn)][:removed])

    x, y = (np.asarray(axis, float) for axis in GRID.coordinates())
    seen = modes(x, y)

    def image(at_x, at_y):
        field = modes(x - at_x, y - at_y)[0]
        field = field - np.tensordot(modes(at_x, at_y), seen, axes=1)
        return np.pi / 4 * GRID.pixel_area * field**2

    return image, 1 - np.sum(seen**2, axis=0)


@pytest.mark.parametrize(
    ("removed", "angles"), [(3, (0,)), (2, (0, 30, 60, 90))], ids=["round", "uneven"]
)
def test_light_between_offsets_follows_the_mask(removed, angles):
    """Halfway between offsets the light is that of a closed form.

    Weights in proportion to the distance lose up to 12 percent of the light and 13
    percent of the core within 0.7 lambda/D, where the throughput bends. The sky map
    shows the bend, so the light is right to 3 percent and the core to 5, which is
    what the changing shape of the image leaves. The places on the uneven mask lie on
    both axes and halfway between two angles.

    Fails if the light is a straight line between offsets, or if one direction of an
    uneven mask takes its light from another.
    """
    image, sky = _masked_optic(removed)
    turn = np.radians(angles)
    ring = np.stack([np.cos(turn), np.sin(turn)], axis=1).round(15)
    offsets = np.concatenate([r * ring for r in (0.7, 1.0, 1.6, 2.9, 5.3)])
    offsets = np.concatenate([np.zeros((1, 2)), offsets])
    images = np.stack([image(*at) for at in offsets])
    sky = Image(sky, GRID, (), Measure.intensive(), "transmission")
    backend = OffJAX(images, offsets, GRID, True, True, sky=sky)
    straight = eqx.tree_at(lambda b: b.blend, backend, None)

    x, y = GRID.coordinates()
    worst = 0.0
    for radius in (0.85, 1.3, 4.1):
        for angle in np.radians((0, 45, 90) if len(angles) > 1 else (0,)):
            at = radius * np.cos(angle), radius * np.sin(angle)
            core = np.hypot(x - at[0], y - at[1]) < 0.7
            truth = image(*at)
            read = np.asarray(backend.create_psf(*at).integrated().data)
            np.testing.assert_allclose(read.sum(), truth.sum(), rtol=0.03)
            np.testing.assert_allclose(read[core].sum(), truth[core].sum(), rtol=0.05)
            line = np.asarray(straight.create_psf(*at).integrated().data)
            worst = max(worst, abs(line.sum() / truth.sum() - 1))
    assert worst > 0.1


def test_a_sky_map_that_does_not_show_the_light_is_ignored():
    """The map moves the light between offsets only where it changes as the light does.

    Flat images hold 0.1 of the light at 1 lambda/D and 0.5 at 4. A map that steps up
    at 1.6 puts the whole rise there. A map that falls, or rises by less than half as
    much, says nothing about the light, and leaves the monotone curve through the
    images that a package without a map gets.

    Fails if any map is followed, or if a good one is not.
    """
    offsets = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
    levels = np.array([0.0, 0.1, 0.5])
    images = levels[:, None, None] * np.ones(GRID.shape) / np.prod(GRID.shape)
    radius = np.asarray(GRID.radius())

    def light(first=None, last=None):
        sky = None
        if first is not None:
            level = np.where(radius < 1.6, first, last)
            sky = Image(level, GRID, (), Measure.intensive(), "transmission")
        index, weights = OffsetBlend(offsets, "1d", images, GRID, sky)(jnp.asarray(2.5))
        return float(weights @ levels[np.asarray(index)])

    curve = light()
    assert 0.1 < curve < 0.5
    assert light(0.1, 0.5) == pytest.approx(0.5, rel=0.05)
    assert light(0.5, 0.1) == light(0.1, 0.25) == curve


def test_a_delivered_offset_gives_its_image(synthetic_rings):
    """At an offset of the package the read is the delivered image, in every quadrant.

    No other image may leak in, however bright. The budget covers the padded transforms
    and the weights at the scale of the brightest image.
    """
    backend = open_yip(synthetic_rings.path).prepare()._offaxis_backend
    stored = np.asarray(backend.flat_psfs)
    x, y = np.asarray(backend.flat_x_offsets), np.asarray(backend.flat_y_offsets)
    budget = float(roundoff(stored.max(), n_ops=96, dtype=stored.dtype))
    for flip_x, flip_y in ((1, 1), (-1, 1), (1, -1)):
        read = backend.create_psfs(flip_x * x, flip_y * y).integrated().data
        # A source on an axis has no other side.
        there = (flip_x * x != x) | (flip_y * y != y) | (flip_x * flip_y == 1)
        np.testing.assert_allclose(
            np.asarray(read)[there],
            stored[there][:, ::flip_y, ::flip_x],
            rtol=0,
            atol=budget,
        )
