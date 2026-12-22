"""How the image of a source changes between the offsets that a package holds."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from hwoutils.numerics import same
from hwoutils.precision import like
from jaxtyping import Array
from scipy.interpolate import PchipInterpolator

from ._sky_trans import average_over_angle

# Offsets whose distances from the axis differ by less than this fraction of (1 + r)
# share a ring. It is wide enough for the single-precision rounding of the distances
# (about 4e-6 lambda/D at 60) and far below any gap between rings.
RING_TOL = 1e-5  # tol: algorithm, 1e-5 dimensionless fraction of 1 + radius in LOD

# Above this relative change from one ring to the next the sky map guides the light.
# The maps of the public packages scatter by 3 percent at one place and 0.5 over a ring.
_STEEP = 0.1  # tol: physical, relative change of light

# Nearer than this to the end of the stamp, an image loses light that the mask passed.
_EDGE_LOD = 2.0  # tol: physical, lambda/D

_SAME_ANGLE = 1e-3  # tol: physical, radians

_STEPS = 16


class OffsetBlend(eqx.Module):
    """Weights of the two rings of offsets on either side of a source.

    Offsets at one distance from the axis form a ring. Beside a mask the light of a
    source rises steeply, and packages hold few offsets where it does. A straight line
    from one image to the next is then far off: 30 percent too faint at one offset
    left out of a public package. Two things in a package say more:

    - **The sky map.** Its value at a place is the light there from sources in all
      places. For an optic that treats source and image alike it is also the light of a
      source at that place. So between two rings the light covers the same share of
      its rise as the map does. Where the light or the map changes by less than a
      tenth, the noise of the map counts for more, and a monotone cubic through the
      totals of the images is used.
    - **The shapes.** Each image is divided by its total light. The two shapes are mixed
      with the same share, and multiplied by the light. An image beside the mask thus
      counts by its shape and not by the little light it has.

    An image on the axis is what the coronagraph leaks and not the shape of a source,
    so up to the first ring the images are mixed as delivered. Images are mixed as
    delivered and in proportion to the distance where the stamp ends beside the source,
    and between rings that do not span the same angles, as in a square lattice of
    offsets, because their mean light then depends on the angles too.

    Attributes:
        radius: Distance of each ring from the axis in lambda/D, shape (R,).
        share: Share of the way from one ring to the next at equal steps between them,
            and its slope per step, shape (R - 1, steps + 1, 2).
        light: Total light of the images on the rings at both ends of each gap, or ones
            to mix them as delivered, shape (R - 1, 2).
    """

    radius: Array
    share: Array
    light: Array

    def __init__(self, images, offsets, grid, sky=None):
        """Fit the curves on the host.

        Args:
            images: Delivered images, one per offset, shape (N, ny, nx).
            offsets: Position (x, y) of each source in lambda/D, shape (N, 2).
            grid: Pixel grid of the images.
            sky: Sky transmission in the same frame, or None to use the images alone.
        """
        offsets = np.asarray(offsets, float)
        radii = np.hypot(*offsets.T)
        order = np.argsort(radii)
        radii, angle = radii[order], np.arctan2(*offsets[order].T[::-1])
        first = np.flatnonzero(np.diff(radii, prepend=-1.0) > RING_TOL * (1 + radii))
        count = np.diff(first, append=len(radii))
        total = np.sum(images, axis=(1, 2), dtype=float)[order]
        radius = np.maximum.reduceat(radii, first)
        light = np.add.reduceat(total, first) / count
        span = [ends.reduceat(angle, first) for ends in (np.minimum, np.maximum)]
        alike = np.all(np.abs(np.diff(span)) < _SAME_ANGLE, axis=0) | (radius[:-1] == 0)

        inside = radius <= np.min(np.abs(grid.extent())) - _EDGE_LOD
        curve = None
        if np.sum(inside) > 1:
            curve = PchipInterpolator(radius[inside], light[inside])
        step = np.linspace(0, 1, _STEPS + 1)
        share = np.tile(step, (len(radius) - 1, 1))
        ends = np.ones((len(radius) - 1, 2))
        for i in np.flatnonzero(inside[1:] & alike):
            at = radius[i] + step * (radius[i + 1] - radius[i])
            low, high = light[i : i + 2]
            if not same(low, high):
                share[i] = (curve(at) - low) / (high - low)
            if sky is not None and _is_steep(low, high):
                level = average_over_angle(sky, at)
                if _is_steep(level[0], level[-1]):
                    rise = np.clip((level - level[0]) / (level[-1] - level[0]), 0, 1)
                    up = np.maximum.accumulate(rise)
                    share[i] = (up + np.minimum.accumulate(rise[::-1])[::-1]) / 2
            if radius[i] > 0 and min(low, high) > 0:
                ends[i] = low, high
        slope = PchipInterpolator(step, share, axis=1)(step, 1) / _STEPS
        self.radius = as_float_leaf(radius)
        self.share = as_float_leaf(np.stack([share, slope], axis=-1))
        self.light = as_float_leaf(ends)

    def __call__(self, radius):
        """Return the ring inside a source, and the weights of it and the next one.

        Args:
            radius: Distance of the source from the axis in lambda/D.

        Returns:
            The index of the ring and the two weights of its images and the next.
        """
        rings, table, light = (
            like(leaf, radius) for leaf in (self.radius, self.share, self.light)
        )
        ring = jnp.searchsorted(rings, radius + RING_TOL * (1 + radius), side="right")
        ring = jnp.clip(ring - 1, 0, rings.size - 2)
        way = (radius - rings[ring]) / (rings[ring + 1] - rings[ring])
        way = jnp.clip(way, 0, 1) * _STEPS
        step = jnp.clip(jnp.floor(way).astype(jnp.int32), 0, _STEPS - 1)
        way = way - step
        (start, leave), (stop, arrive) = table[ring, step], table[ring, step + 1]
        rise = stop - start
        share = start + way * (
            leave
            + way * (3 * rise - 2 * leave - arrive + way * (leave + arrive - 2 * rise))
        )
        low, high = light[ring]
        total = (1 - share) * low + share * high
        return ring, jnp.stack([(1 - share) * total / low, share * total / high])


def _is_steep(first, last):
    """Whether two levels differ by more than a tenth of the larger."""
    return abs(last - first) > _STEEP * max(abs(first), abs(last))
