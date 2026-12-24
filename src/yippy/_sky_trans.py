"""This module handles the sky transmission map."""

from dataclasses import replace

import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf
from optixstuff.grids import Image, Measure
from scipy.interpolate import CubicSpline, RectBivariateSpline

from ._layout import LayoutKind
from .sampling import STELLAR_RECONSTRUCTION


def sky_transmission_image(package) -> Image:
    """Linearly reconstructed dimensionless extended-source transmission.

    Args:
        package: Coronagraph package whose ``sky_transmission`` array and header
            grid are wrapped.

    Returns:
        Dimensionless transmission image on the sky transmission pixel grid,
        reconstructed linearly between pixels.
    """
    return Image(
        np.asarray(package.sky_transmission, dtype=float),
        package.header.sky_transmission.pixel_grid(),
        (),
        Measure.intensive(),
        "transmission",
        reconstruction="linear",
    )


class SkySpline:
    """The cubic spline of a sky map, read on circles and lines about the axis.

    Means over rings of whole pixels are off by 2 percent where a mask cuts in.

    Attributes:
        radius: Radius of the largest circle inside the map, in the unit of its grid.
    """

    def __init__(self, sky, *, folded=False):
        """Fit the spline.

        Args:
            sky: Sky transmission image.
            folded: Whether to average the map over its four mirror images.
        """
        x, y = (np.asarray(axis) for axis in sky.grid.regular_axes())
        self.radius = min(-x[0], x[-1], -y[0], y[-1])
        self._ends = x[0], x[-1], y[0], y[-1]
        self._spline = RectBivariateSpline(y, x, np.asarray(sky.data))
        self._flips = [(u, v) for u in (1, -1) for v in (1, -1)] if folded else [(1, 1)]

    def along(self, radius, angle):
        """Return the map at distances from the axis in directions, broadcast."""
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        return np.mean([self._spline.ev(v * y, u * x) for u, v in self._flips], axis=0)

    def around(self, radius):
        """Return the mean over the part of each circle that is inside, or NaN."""
        turn = two_pi * np.arange(64) / 64
        x = np.multiply.outer(radius, np.cos(turn))
        y = np.multiply.outer(radius, np.sin(turn))
        left, right, low, high = self._ends
        inside = (x >= left) & (x <= right) & (y >= low) & (y <= high)
        total = np.sum(np.where(inside, self._spline.ev(y, x), 0), axis=1)
        count = np.sum(inside, axis=1)
        return np.where(count, total / np.maximum(count, 1), np.nan)


def average_sky(sky, layout) -> Image:
    """Average a sky map over the symmetry of the offsets of a table.

    Args:
        sky: Sky transmission image.
        layout: Layout of the offsets: over angle for one axis, over the four mirror
            images for a quadrant.

    Returns:
        The averaged map, reconstructed with a cubic spline.
    """
    data = np.asarray(sky.data)
    if layout == LayoutKind.RADIAL:
        distance = np.asarray(sky.grid.radius())
        steps = 2 + int(2 * distance.max() / sky.grid.step)
        radius = np.linspace(0, distance.max(), steps)
        level = SkySpline(sky).around(radius)
        # No circle of 64 points may touch the corners of a map that is not square.
        known = np.isfinite(level)
        radius, level = radius[known], level[known]
        data = CubicSpline(radius, level)(np.minimum(distance, radius[-1]))
    elif layout == LayoutKind.QUARTER and sky.grid.is_geometric:
        data = (data + data[:, ::-1] + data[::-1] + data[::-1, ::-1]) / 4
    data = as_float_leaf(data)
    return replace(sky, data=data, reconstruction=STELLAR_RECONSTRUCTION)
