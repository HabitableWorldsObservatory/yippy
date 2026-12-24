"""How the image of a source changes between the offsets that a package holds."""

from itertools import pairwise

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf
from hwoutils.numerics import same
from hwoutils.precision import like
from jaxtyping import Array
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression

from ._layout import LayoutKind
from ._sky_trans import SkySpline

# Offsets whose distances from the axis differ by less than this fraction of (1 + r)
# share a ring. It is wide enough for the single-precision rounding of the distances
# (about 4e-6 lambda/D at 60) and far below any gap between rings.
_RING_TOL = 1e-5  # tol: algorithm, 1e-5 dimensionless fraction of 1 + radius in LOD

# Above this relative change from one image to the next the sky map guides the light.
# The maps of the public packages scatter by 3 percent at one place and 0.5 over a ring.
_STEEP = 0.1  # tol: physical, relative change of light

# Most by which the changes of the map and of the light may differ, as a factor. In the
# public packages they agree within 1.2 wherever a source keeps a thousandth of its
# light. A map of noise differs more.
_AGREE = 2.0  # tol: physical, ratio of two changes of light

# Nearer than this to the end of the stamp, an image loses light that the mask passed.
EDGE_LOD = 2.0  # tol: physical, lambda/D

_STEPS = 16
"""Steps of the curve from one image to the next."""

_TURN = 72
"""Directions in a full turn along which the way from ring to ring is tabulated."""


class OffsetBlend(eqx.Module):
    """The images around a source, and their weights.

    Offsets at one distance from the axis form a ring. A source lies between two rings,
    and on each of them between two angles, so four images are mixed, or two for offsets
    along one axis. Beside a mask the light of a source rises steeply, and packages hold
    few offsets where it does. Weights in proportion to the distance then give up to 30
    percent too little light. Two things in a package say more:

    - **The sky map.** Its value at a place is the light there from sources in all
      places. For an optic that treats source and image alike it is also the light of a
      source at that place. So from one image to the next the light covers the same
      share of its change as the map does on that way: first along each ring, from
      angle to angle, and then along the direction of the source, from ring to ring.
      Where all images of two rings have the same light within a tenth, the map is
      averaged over the circle, which removes most of its noise.
    - **The shapes.** Each image is divided by its own light, the shapes are mixed with
      those shares, and the result is multiplied by the light of the place. So an image
      beside the mask counts by its shape and not by the little light it has, and the
      mean over a ring of a mask that differs between directions never enters.

    The map is used where the light changes by more than a tenth, the map changes in the
    same sense and by the same amount within a factor of two, and the way lies inside
    it. A monotone curve is fitted to it by least squares, so a noisy value does not
    drag the others. Elsewhere the light follows a monotone cubic through the light of
    the rings, and is linear in the angle.

    **As before,** in proportion to the distance and without a division, images are
    mixed up to the first ring around an image on the axis, which is what the
    coronagraph leaks and not the shape of a source, and where the stamp ends within 2
    lambda/D of a source, because the image has lost light there.

    **What it cannot do.** A stop in the last focal plane cuts the image and not the
    source. The map is then a step and the light is not. Within half a lambda/D of that
    edge the light is read 30 percent too large inside and 80 percent too small outside.
    In a square lattice of offsets a ring can have no image near the direction of the
    source. For a mask that is not round, the light beside it is then taken from another
    direction.

    Attributes:
        radius: Distance of each ring from the axis in lambda/D, shape (R,).
        start: Angle in rad at which each way from one image of a ring to the next
            starts, shape (R, A), infinite where a ring has fewer.
        width: Angle in rad that each of them spans, shape (R, A).
        node: Indices of the images at both ends of each, shape (R, A, 2).
        light: Total light of each image, or zero to mix it in proportion, shape (N,).
        arc: Share of each way along a ring at equal steps, and its slope per step,
            shape (R, A, steps + 1, 2).
        rise: The same from each ring to the next, along each direction, shape
            (R - 1, directions, steps + 1, 2).
    """

    radius: Array
    start: Array
    width: Array
    node: Array
    light: Array
    arc: Array
    rise: Array

    def __init__(self, offsets, layout, images=None, grid=None, sky=None):
        """Fit the curves on the host.

        Args:
            offsets: Position (x, y) of each source in lambda/D, shape (N, 2).
            layout: Layout of the offsets.
            images: Delivered images, one per offset, shape (N, ny, nx), or None to mix
                in proportion to the distance everywhere.
            grid: Pixel grid of the images.
            sky: Sky transmission in the same frame, or None to use the images alone.
        """
        offsets = np.asarray(offsets, float)
        folded = layout == LayoutKind.QUARTER
        light = np.zeros(len(offsets))
        if images is not None:
            reach = np.min(np.abs(grid.extent())) - EDGE_LOD
            whole = np.max(np.abs(offsets), axis=1) <= reach
            light = np.where(whole, np.sum(images, axis=(1, 2), dtype=float), 0)
        if sky is not None:
            sky = SkySpline(sky, folded=folded)

        rings, radius = _find_rings(offsets, layout)
        most = max(map(len, rings))
        turn = np.zeros(1)
        if most > 1:
            whole_turn = two_pi / 4 if folded else two_pi
            count = _TURN // 4 if folded else _TURN
            turn = np.linspace(0, whole_turn, count + 1)
        step = np.linspace(0, 1, _STEPS + 1)
        start, width = np.full((2, len(rings), most), np.inf)
        node = np.zeros((len(rings), most, 2), np.int32)
        arc = np.tile(step, (len(rings), most, 1))
        levels = np.zeros((len(rings), len(turn)))
        for i, ring in enumerate(rings):
            at, ends = _close_ring(ring, offsets, folded)
            ways = slice(len(at) - 1)
            start[i, ways], width[i, ways] = at[:-1], np.diff(at)
            node[i, ways] = np.stack([ends[:-1], ends[1:]], axis=1)
            low, high = light[node[i, ways]].T
            for j, (a, b) in enumerate(pairwise(at)):
                # A longer way has a gap in it, or is outside the quadrant.
                if sky is None or b - a > 1.01 * two_pi / 4:
                    continue
                if radius[i] <= sky.radius:
                    level = sky.along(radius[i], a + step * (b - a))
                    arc[i, j] = _follow(level, low[j], high[j], step)
            q = turn + two_pi * (turn < at[0])
            j = np.minimum(np.searchsorted(at, q, side="right") - 1, len(low) - 1)
            share = PchipInterpolator(step, arc[i, ways], axis=1)
            share = share((q - at[j]) / width[i, j])[j, np.arange(len(turn))]
            levels[i] = (1 - share) * low[j] + share * high[j]

        rise = np.tile(step, (max(len(rings) - 1, 1), len(turn), 1))
        axis = radius == 0
        lit = axis | np.array([np.all(light[ring] > 0) for ring in rings])
        even = [np.ptp(light[ring]) <= _STEEP * np.max(light[ring]) for ring in rings]
        between = np.flatnonzero(lit[1:] & lit[:-1])
        if between.size:
            curves = PchipInterpolator(radius[lit], levels[lit])
        for i in between:
            at = radius[i] + step[:, None] * (radius[i + 1] - radius[i])
            low, high = levels[i], levels[i + 1]
            curve = curves(at[:, 0])
            level = np.broadcast_to(low, curve.shape)
            if sky is not None and radius[i + 1] <= sky.radius:
                if even[i] and even[i + 1]:
                    level = np.broadcast_to(sky.around(at[:, 0])[:, None], curve.shape)
                else:
                    level = sky.along(at, turn)
            for d in range(len(turn)):
                share = step
                if not same(low[d], high[d]):
                    share = (curve[:, d] - low[d]) / (high[d] - low[d])
                rise[i, d] = _follow(level[:, d], low[d], high[d], share)

        self.radius, self.start, self.width = map(as_float_leaf, (radius, start, width))
        self.node = jnp.asarray(node)
        self.light = as_float_leaf(np.where(np.any(offsets, axis=1), light, 0))
        self.arc, self.rise = map(_with_slope, (arc, rise))

    def __call__(self, radius, angle=0.0):
        """Return the images to mix for a source, and their weights.

        Args:
            radius: Distance of the source from the axis in lambda/D.
            angle: Its direction in rad. Offsets along one axis ignore it.

        Returns:
            Indices of the images and their weights, shape (4,), or (2,) for offsets
            along one axis.
        """
        radii, light, rise = (
            like(leaf, radius) for leaf in (self.radius, self.light, self.rise)
        )
        last = radii.size - 1
        ring = jnp.searchsorted(radii, radius, side="right") - 1
        ring = jnp.clip(ring, 0, max(last - 1, 0))
        after = jnp.minimum(ring + 1, last)
        gap = radii[after] - radii[ring]
        way = (radius - radii[ring]) / jnp.where(gap > 0, gap, 1)
        if self.node.shape[1] == 1:
            node = self.node[jnp.stack([ring, after]), 0, 0]
            weights, _ = _mix(_read(rise[ring, 0], way), *light[node])
            return node, weights

        angle = angle % like(two_pi, angle)
        part = angle / two_pi * _TURN
        turn = jnp.clip(jnp.floor(part).astype(jnp.int32), 0, rise.shape[1] - 2)
        shares = [_read(rise[ring, d], way) for d in (turn, turn + 1)]
        share = shares[0] + (part - turn) * (shares[1] - shares[0])

        def along(ring):
            start, width = (like(v, radius)[ring] for v in (self.start, self.width))
            at = jnp.where(angle < start[0], angle + two_pi, angle)
            j = jnp.sum(start <= at) - 1
            node = self.node[ring, j]
            share = _read(like(self.arc, radius)[ring, j], (at - start[j]) / width[j])
            return node, *_mix(share, *light[node])

        (inner, a, low), (outer, b, high) = along(ring), along(after)
        weights, _ = _mix(share, low, high)
        node = jnp.concatenate([inner, outer])
        return node, jnp.concatenate([weights[0] * a, weights[1] * b])


def _find_rings(offsets, layout):
    """Return the offsets of each ring as indices, and the radii of the rings."""
    radii = np.hypot(*offsets.T)
    order = np.argsort(radii, kind="stable")
    if layout == LayoutKind.RADIAL and np.any(offsets[:, 0] >= 0):
        # A source in any direction is read from +x.
        order = order[offsets[order, 0] >= 0]
    jump = np.diff(radii[order]) > _RING_TOL * (1 + radii[order][1:])
    rings = np.split(order, np.flatnonzero(jump) + 1)
    if layout == LayoutKind.RADIAL:
        rings = [ring[:1] for ring in rings]
    return rings, np.array([np.max(radii[ring]) for ring in rings])


def _close_ring(ring, offsets, folded):
    """Return the angles around one ring, and the image at each, back to the first."""
    angle = np.arctan2(*offsets[ring].T[::-1]) % two_pi
    angle, first = np.unique(angle, return_index=True)
    ring = ring[first]
    quarter = two_pi / 4
    if folded and len(ring) > 1 and np.ptp(angle) > quarter - _RING_TOL:
        if angle[-1] < quarter + _RING_TOL:
            # From axis to axis, and no way leaves the quadrant.
            return np.concatenate([[0], angle[1:-1], [quarter]]), ring
    return np.append(angle, angle[0] + two_pi), np.append(ring, ring[0])


def _follow(level, low, high, otherwise):
    """Return the share of its change that the light has covered along a way.

    Args:
        level: Sky map at equal steps of the way.
        low: Light of the source at the start of the way.
        high: Light of the source at its end.
        otherwise: Share to return where the map does not show the change.
    """
    change, rise = high - low, level[-1] - level[0]
    if not abs(change) > _STEEP * max(low, high):
        return otherwise
    if not 1 / _AGREE < rise / change < _AGREE:
        return otherwise
    level = isotonic_regression(level, increasing=bool(rise > 0)).x
    return (level - level[0]) / (level[-1] - level[0])


def _with_slope(share):
    """Return a share at equal steps with its slope, for a monotone cubic."""
    step = np.arange(share.shape[-1])
    slope = PchipInterpolator(step, share, axis=-1)(step, 1)
    return as_float_leaf(np.stack([share, slope], axis=-1))


def _read(table, way):
    """Read a tabulated share at a part of its way, held at the ends."""
    # Not clip, whose slope at the ends themselves is half of that beside them.
    way = jnp.where(way < 0, 0, jnp.where(way > 1, 1, way)) * _STEPS
    step = jnp.clip(jnp.floor(way).astype(jnp.int32), 0, _STEPS - 1)
    way = way - step
    (start, leave), (stop, arrive) = table[step], table[step + 1]
    rise = stop - start
    bend = 3 * rise - 2 * leave - arrive + way * (leave + arrive - 2 * rise)
    return start + way * (leave + way * bend)


def _mix(share, low, high):
    """Return the weights of two images with a share of the second, and their light.

    Each counts by its shape, unless one of them has no light to divide by.
    """
    light = (1 - share) * low + share * high
    lit = (low > 0) & (high > 0)
    gain = [light / jnp.where(lit, end, 1) for end in (low, high)]
    first, second = (jnp.where(lit, value, 1) for value in gain)
    return jnp.stack([(1 - share) * first, share * second]), light
