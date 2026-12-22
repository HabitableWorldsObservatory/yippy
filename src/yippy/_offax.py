"""Package loading and coordinate handling for off-axis PSFs."""

import warnings
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import astropy.units as u
import numpy as np
from astropy.units import Quantity
from hwoutils.precision import host_build
from lod_unit import lod
from optixstuff.grids import (
    Frame,
    Image,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)

from .logger import logger
from .sampling import fraction_image, sample_units


class LayoutKind(StrEnum):
    """Layout of the tabulated source offsets.

    A member equals its string value, so ``backend.type == "1d"`` keeps working.

    Attributes:
        RADIAL: Offsets along one axis; the response is radially symmetric.
        QUARTER: Non-negative offsets on a grid; the response is mirror symmetric.
        FULL: Offsets on both sides of each axis.
    """

    RADIAL = "1d"
    QUARTER = "2dq"
    FULL = "2df"


@dataclass(frozen=True)
class OffaxisRecord:
    """Host arrays of a prepared off-axis table.

    Attributes:
        layout: Layout of the source offsets.
        grid: Pixel-center geometry of the stored PSFs, after any downsampling.
        measure: Measure of the stored samples.
        flat_psfs: Stored PSFs, one image per source node, mirror images included.
        flat_offsets: Source offsets (x, y) of the stored PSFs in lambda/D.
        x_offsets: Sorted unique x offsets.
        y_offsets: Sorted unique y offsets.
        x_inds: Index into ``x_offsets`` of each stored PSF.
        y_inds: Index into ``y_offsets`` of each stored PSF.
        offset_to_flat_idx: Stored PSF index at each (x, y) index pair, or -1.
        x_range: Minimum and maximum x offsets.
        y_range: Minimum and maximum y offsets.
        n_psfs: Number of stored PSFs.
        psf_shape: Shape of one stored PSF.
    """

    layout: LayoutKind
    grid: PixelGrid
    measure: Any
    flat_psfs: np.ndarray
    flat_offsets: np.ndarray
    x_offsets: np.ndarray
    y_offsets: np.ndarray
    x_inds: np.ndarray
    y_inds: np.ndarray
    offset_to_flat_idx: np.ndarray
    x_range: np.ndarray
    y_range: np.ndarray
    n_psfs: int
    psf_shape: tuple[int, ...]


def _mirror_axis(offsets, psfs, axis):
    """Add the mirror image across the axis line of the nodes nearest to it.

    Args:
        offsets: Source offsets (x, y), shape (N, 2).
        psfs: Stored PSFs, shape (N, ny, nx).
        axis: 0 to mirror the nodes of smallest x to negative x, 1 for y.

    Returns:
        The offsets and PSFs with the mirrored nodes inserted first.
    """
    nearest = np.min(offsets[:, axis])
    along = np.unique(offsets[:, 1 - axis])
    mirrored = np.empty((len(along), 2), offsets.dtype)
    mirrored[:, axis] = -nearest
    mirrored[:, 1 - axis] = along
    images = np.flip(psfs[offsets[:, axis] == nearest], axis=2 - axis)
    return np.insert(offsets, 0, mirrored, axis=0), np.insert(psfs, 0, images, axis=0)


def prepare_offaxis(
    psfs,
    offsets,
    grid: PixelGrid,
    downsample_shape: tuple[int, int] | None = None,
    *,
    sample_kind="point",
) -> OffaxisRecord:
    """Prepare the interpolation geometry of shipped off-axis samples on the host.

    A quarter table that does not hold the axes is completed with the mirror
    images of its first nodes, and the PSFs are rebinned when ``downsample_shape``
    is given.

    Args:
        psfs: Shipped off-axis PSF samples, one native image per source offset.
        offsets: Source offsets (x, y) in lambda/D, one row per PSF.
        grid: Pixel-center geometry of the native images in the package
            reference frame.
        downsample_shape: Optional (ny, nx) target shape for the stored PSFs.
        sample_kind: How stored pixel values sample the image: ``"point"``,
            ``"integral"`` or ``"mean"``.

    Returns:
        The host record of the table.

    Raises:
        NotImplementedError: If the offsets vary along y only.
        ValueError: If ``downsample_shape`` does not reduce both axes alike.
    """
    psfs = psfs.astype(psfs.dtype.newbyteorder("="), copy=False)
    measure, factor = sample_units(sample_kind, grid)
    if sample_kind == "mean":
        psfs = psfs * factor
    offsets_x = np.unique(offsets[:, 0])
    offsets_y = np.unique(offsets[:, 1])

    if len(offsets_x) == 1:
        raise NotImplementedError(
            "Off-axis tables that vary along y only are not supported: their PSFs"
            " probably need a 90 degree rotation, and no product exists to verify it."
        )
    elif len(offsets_y) == 1:
        logger.info("Off-axis response is radially symmetric")
        layout = LayoutKind.RADIAL
    elif np.min(offsets) >= 0:
        logger.info("Off-axis response is quarterly symmetric")
        layout = LayoutKind.QUARTER
        # The interpolation needs nodes on both sides of each axis line.
        if not grid.is_geometric and (0 not in offsets_x or 0 not in offsets_y):
            raise ValueError(
                "mirroring missing quadrant nodes requires a geometric grid "
                "center; recenter the stamps or supply a full table"
            )
        if 0 not in offsets_x:
            offsets, psfs = _mirror_axis(offsets, psfs, 0)
        if 0 not in offsets_y:
            offsets, psfs = _mirror_axis(offsets, psfs, 1)
        offsets_x = np.unique(offsets[:, 0])
        offsets_y = np.unique(offsets[:, 1])
    else:
        logger.info("Off-axis response is full 2D")
        layout = LayoutKind.FULL

    # Downsample PSFs if requested
    out_grid = grid
    if downsample_shape is not None:
        ny, nx = grid.shape
        ty, tx = downsample_shape
        if min(tx, ty) <= 0 or ty > ny or tx > nx or ny * tx != nx * ty:
            raise ValueError("downsample_shape must reduce both axes in the same ratio")
        scale = nx / tx
        out_grid = replace(
            grid,
            shape=downsample_shape,
            # Multiply first, so an exact midpoint stays exact.
            center_x=(grid.center_x + 0.5) * tx / nx - 0.5,
            center_y=(grid.center_y + 0.5) * ty / ny - 0.5,
            basis=((grid.step * scale, 0.0), (0.0, grid.step * scale)),
        )
        source = fraction_image(psfs, grid, ("source",), measure)
        rebinned = integrate_footprints(source, footprint_overlap(grid, out_grid))
        psfs, measure = np.asarray(rebinned.data), rebinned.measure

    # Index map (x_idx, y_idx) -> flat_psfs index, -1 where no PSF is stored. It
    # avoids a sparse 4D array.
    x_inds = np.searchsorted(offsets_x, offsets[:, 0])
    y_inds = np.searchsorted(offsets_y, offsets[:, 1])
    offset_to_flat_idx = np.full((len(offsets_x), len(offsets_y)), -1, dtype=np.int32)
    offset_to_flat_idx[x_inds, y_inds] = np.arange(len(offsets), dtype=np.int32)

    return OffaxisRecord(
        layout=layout,
        grid=out_grid,
        measure=measure,
        flat_psfs=psfs,
        flat_offsets=offsets,
        x_offsets=offsets_x,
        y_offsets=offsets_y,
        x_inds=x_inds,
        y_inds=y_inds,
        offset_to_flat_idx=offset_to_flat_idx,
        x_range=np.array([offsets_x[0], offsets_x[-1]]),
        y_range=np.array([offsets_y[0], offsets_y[-1]]),
        n_psfs=len(offsets),
        psf_shape=psfs.shape[1:],
    )


class OffAx:
    """Symmetry-extended off-axis samples used by the blend interpolator."""

    def __init__(
        self,
        psfs,
        offsets,
        grid: PixelGrid,
        x_symmetric: bool,
        y_symmetric: bool,
        downsample_shape: tuple[int, int] | None = None,
        *,
        sample_kind="point",
    ) -> None:
        """Prepare interpolation geometry from shipped samples and their grid.

        Args:
            psfs: Shipped off-axis PSF samples, one native image per source
                offset.
            offsets: Source offsets (x, y) in lambda/D, one row per PSF.
            grid: Pixel-center geometry of the native images in the package
                reference frame.
            x_symmetric: Whether the response is mirror symmetric about the x axis.
            y_symmetric: Whether the response is mirror symmetric about the y axis.
            downsample_shape: Optional (ny, nx) target shape for the stored PSFs.
            sample_kind: How stored pixel values sample the image: ``"point"``,
                ``"integral"`` or ``"mean"``.
        """
        record = prepare_offaxis(
            psfs, offsets, grid, downsample_shape, sample_kind=sample_kind
        )
        # Signed tables already select a node in the requested quadrant.
        if record.layout == LayoutKind.FULL:
            x_symmetric = y_symmetric = False
        self.x_symmetric = x_symmetric
        self.y_symmetric = y_symmetric
        self.type = record.layout
        self.grid = record.grid
        self.measure = record.measure
        self.flat_psfs = record.flat_psfs
        self.flat_offsets = record.flat_offsets
        self.n_psfs = record.n_psfs
        self.x_inds = record.x_inds
        self.y_inds = record.y_inds
        self.offset_to_flat_idx = record.offset_to_flat_idx
        self.x_offsets = record.x_offsets
        self.y_offsets = record.y_offsets
        self.x_range = record.x_range
        self.y_range = record.y_range
        self.psf_shape = record.psf_shape

    @property
    def pixel_scale_lod(self):
        """Return the detector pixel pitch.

        Returns:
            The pitch in lambda/D per pixel.
        """
        return self.grid.step * lod / u.pix

    @property
    def pixel_scale_arcsec(self):
        """Deprecated alias for pixel_scale_lod, in lambda/D per pixel."""
        warnings.warn(
            "pixel_scale_arcsec is deprecated. Use pixel_scale_lod (lambda/D/pixel).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.pixel_scale_lod

    @property
    def max_offset_in_image(self):
        """Return the positive source extent of the detector stamp.

        Returns:
            The offset in lambda/D.
        """
        return self.psf_shape[0] / 2 * u.pix * self.pixel_scale_lod

    def get_psf_by_offset_idx(self, x_idx: int, y_idx: int) -> Image | None:
        """Get PSF at the given offset indices.

        Args:
            x_idx:
                Index into x_offsets array.
            y_idx:
                Index into y_offsets array.

        Returns:
            Native unocculted source flux fraction, or None when absent.
        """
        flat_idx = self.offset_to_flat_idx[x_idx, y_idx]
        if flat_idx >= 0:
            return fraction_image(
                self.flat_psfs[flat_idx],
                self.grid,
                (),
                self.measure,
            )
        return None

    def __call__(self, x: Quantity, y: Quantity, lam=None, D=None, dist=None) -> Image:
        """Return the PSF at the given x/y position.

        This function has the following assumptions
        on the x/y values provided:

        - Pixel coordinates label centers: (0, 0) is the first pixel center.
        - If the x/y values are in lambda/D, angular, or length units, (0, 0)
          is the center of the image, where the star is located.

        Args:
            x:
                x position. Can be either units of pixel, lod, an angular
                unit (e.g. arcsec), or a length unit (e.g. AU)
            y:
                y position. Can be either units of pixel, lod, an angular
                unit (e.g. arcsec), or a length unit (e.g. AU)
            lam:
                Wavelength of the observation
            D:
                Diameter of the telescope
            dist:
                Distance to the system

        Returns:
            Native unocculted source flux fractions at the given position.
        """
        if (
            isinstance(x, Quantity)
            and isinstance(y, Quantity)
            and x.unit == y.unit == u.pix
        ):
            x, y = host_build(
                lambda a, b: tuple(
                    np.asarray(v) for v in self.grid.pixel_to_unit(a, b)
                ),
                x.to_value(u.pix),
                y.to_value(u.pix),
                what="pixel_to_unit",
            )
        else:
            values = []
            for value, axis in ((x, "x"), (y, "y")):
                if isinstance(value, Quantity):
                    if value.unit == u.pix:
                        value = host_build(
                            lambda a, b, name: np.asarray(
                                getattr(self.grid.pixel_to_unit(a, b), name)
                            ),
                            value.to_value(u.pix)
                            if axis == "x"
                            else self.grid.center_x,
                            value.to_value(u.pix)
                            if axis == "y"
                            else self.grid.center_y,
                            axis,
                            what="pixel_to_unit",
                        )
                    elif value.unit == lod:
                        value = value.to_value(lod)
                    else:
                        if value.unit.physical_type == "length":
                            value = (
                                np.arctan(value.to_value(u.m) / dist.to_value(u.m))
                                * u.rad
                            )
                        frame = (
                            self.grid.frame
                            if lam is None and D is None
                            else Frame(
                                lam.to_value(u.nm), D.to_value(u.m), "circumscribed"
                            )
                        )
                        wavelength = (
                            frame.reference_wavelength_nm
                            if lam is None
                            else lam.to_value(u.nm)
                        )
                        value = value.to_value(u.arcsec) / frame.lod_to_arcsec(
                            wavelength
                        )
                values.append(value)
            x, y = values

        if np.ndim(x) == np.ndim(y) == 0:
            return self.create_psf(x, y)
        else:
            return self.create_psfs(x, y)
