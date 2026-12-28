"""Where the delivered images of points lie, and how a quadrant is completed."""

import warnings
from enum import StrEnum

import numpy as np

from .logger import logger


class LayoutKind(StrEnum):
    """Layout of the delivered sources.

    Attributes:
        RADIAL: Sources along the x axis; the images are mirrored and moved.
        QUARTER: Sources in one quadrant; the images are mirrored in both axes.
        FULL: Sources on both sides of each axis; no image is mirrored.
    """

    RADIAL = "1d"
    QUARTER = "2dq"
    FULL = "2df"


def _mirror_axis(offsets, images, axis):
    """Add the mirror image across an axis line of the sources nearest to it.

    Args:
        offsets: Places (x, y) of the sources, shape (N, 2).
        images: Their images, shape (N, ny, nx).
        axis: 0 to mirror the sources of smallest x to negative x, 1 for y.

    Returns:
        The places and images with the mirrored ones inserted first.
    """
    nearest = np.min(offsets[:, axis])
    selected = offsets[:, axis] == nearest
    mirrored = offsets[selected].copy()
    mirrored[:, axis] = -nearest
    flipped = np.flip(images[selected], axis=2 - axis)
    return np.insert(offsets, 0, mirrored, 0), np.insert(images, 0, flipped, 0)


def complete_layout(images, offsets, grid):
    """Find the layout of a table and complete a quadrant that does not hold its axes.

    Reading between sources needs sources on both sides of each axis line.

    Args:
        images: Delivered images, one for each source, shape (N, ny, nx).
        offsets: Places (x, y) of the sources in lambda/D, shape (N, 2).
        grid: Pixel grid of the images.

    Returns:
        The layout, the images and the places, with mirror images first.

    Raises:
        NotImplementedError: If the sources lie along y only.
        ValueError: If images must be mirrored about a center that is not the middle of
            their stamp.
    """
    images = images.astype(images.dtype.newbyteorder("="), copy=False)
    x, y = (np.unique(axis) for axis in offsets.T)
    if len(x) == 1:
        raise NotImplementedError(
            "Off-axis tables that vary along y only are not supported: their PSFs"
            " probably need a 90 degree rotation, and no product exists to verify it."
        )
    if len(y) == 1:
        if y[0] != 0:
            raise ValueError("A radial table must lie on the x axis")
        if x[-1] <= 0:
            offsets = -offsets
            images = images[:, :, ::-1]
        elif x[0] < 0:
            warnings.warn(
                "the sources lie along x on both sides of the axis: only those at x >= "
                "0 are read, mirrored for x < 0, and the other images are left out",
                UserWarning,
                stacklevel=4,
            )
            read = offsets[:, 0] >= 0
            offsets, images = offsets[read], images[read]
        layout = LayoutKind.RADIAL
    elif np.min(offsets) >= 0:
        layout = LayoutKind.QUARTER
    else:
        layout = LayoutKind.FULL
    logger.info(f"Layout of the delivered sources: {layout.name.lower()}")
    if layout != LayoutKind.FULL and not grid.is_geometric:
        raise ValueError(
            "mirrored PSFs require a geometric grid center; recenter the "
            "stamps or supply a signed table without reflections"
        )
    if layout == LayoutKind.QUARTER:
        for axis, at in enumerate((x, y)):
            if 0 not in at:
                offsets, images = _mirror_axis(offsets, images, axis)
    return layout, images, offsets
