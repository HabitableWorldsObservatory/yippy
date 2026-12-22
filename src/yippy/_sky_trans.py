"""This module handles the sky transmission map."""

import numpy as np
from hwoutils.constants import two_pi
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


def average_over_angle(sky, radius):
    """Average a sky map over angle about the axis, through its cubic spline.

    Means over rings of whole pixels are off by 2 percent where a mask cuts in.

    Args:
        sky: Sky transmission image.
        radius: Distances from the axis in the unit of its grid, shape (n,).

    Returns:
        The mean over the part of each circle that lies inside the map, shape (n,).
    """
    x, y = (np.asarray(axis) for axis in sky.grid.regular_axes())
    turn = two_pi * np.arange(64) / 64
    u, v = (
        np.multiply.outer(radius, np.cos(turn)),
        np.multiply.outer(radius, np.sin(turn)),
    )
    inside = (u >= x[0]) & (u <= x[-1]) & (v >= y[0]) & (v <= y[-1])
    values = RectBivariateSpline(y, x, np.asarray(sky.data)).ev(v, u)
    return np.sum(np.where(inside, values, 0), axis=1) / np.sum(inside, axis=1)
