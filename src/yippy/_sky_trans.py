"""This module handles the sky transmission map."""

import numpy as np
from optixstuff.grids import Image, Measure
from scipy.interpolate import RectBivariateSpline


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
    """The cubic spline of a sky map, read along circles and lines about the axis.

    Attributes:
        radius: Radius of the largest circle inside the map, in the unit of its grid.
    """

    radius: float

    def __init__(self, sky, *, folded=False):
        """Fit the spline.

        Args:
            sky: Sky transmission image.
            folded: Whether to average the map over its four mirror images.
        """
        grid = sky.grid
        x = (np.arange(grid.shape[1]) - grid.center_x) * grid.step
        y = (np.arange(grid.shape[0]) - grid.center_y) * grid.step
        self.radius = min(-x[0], x[-1], -y[0], y[-1])
        self._spline = RectBivariateSpline(y, x, np.asarray(sky.data))
        self._flips = [(u, v) for u in (1, -1) for v in (1, -1)] if folded else [(1, 1)]

    def along(self, radius, angle):
        """Read the map at distances from the axis along directions.

        Args:
            radius: Distance from the axis in the unit of the grid.
            angle: Direction in rad, broadcastable with ``radius``.

        Returns:
            The map at each place, with the broadcast shape of the arguments.
        """
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        return np.mean([self._spline.ev(v * y, u * x) for u, v in self._flips], axis=0)
