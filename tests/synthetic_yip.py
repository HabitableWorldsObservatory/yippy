"""Build a yield input package whose every quantity has a closed form.

The shipped packages are propagation products: correct answers for them are not
known independently of the code that reads them, so a test against one can only
pin what the code already does. This module writes a small package whose PSFs,
stellar maps and sky transmission are elementary functions, which makes the
throughput, core mean intensity, contrast and working angles computable by hand
inside a test.

The conventions encoded here are the ones the reader is expected to follow, so a
test that compares against them is checking the reader and not restating it:

* A package is a directory of five FITS files. ``offax_psf.fits`` holds one
  image per source position, and image ``i`` is what the instrument records for
  a source at ``offsets[i]``, so the blob sits away from the array center by
  the offset, not at it.
* Pixel and sky coordinates are related by ``column = center_x + x / pixscale``
  and ``row = center_y + y / pixscale``, with the center taken from the
  ``XCENTER`` and ``YCENTER`` corner counts minus 0.5. x measures columns and y
  measures rows.
* An off-axis PSF is a circular Gaussian of standard deviation ``psf_sigma_lod``
  whose total flux is ``psf_flux`` times an occulter transmission
  ``floor + (1 - floor) * (1 - exp(-(s / occulter_s0)^2))`` at source
  separation ``s``, so the flux inside a radius ``a`` centered on the blob is
  ``psf_flux * occulter(s) * (1 - exp(-a^2 / (2 sigma^2)))``. The occulter is
  what gives the package an inner working angle; without one the throughput
  curve is flat and the half-maximum crossing that defines the angle does not
  exist. The floor is small and non-negative; zero gives an exactly zero
  image on the optical axis.
* A stellar intensity map is constant at ``stellar_level`` per pixel, so any
  mean over any aperture is that constant.
* Sky transmission is ``1 - exp(-(r / sky_trans_r0)^2)`` in lambda/D.

Both a radially symmetric package (offsets along +x only) and a quarterly
symmetric one (offsets on an x-y grid) are available, because the reader takes
a different path through each and only a two-package test can catch an axis
swap between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from optixstuff.apertures import DEFAULT_APERTURE_RULE
from optixstuff.grids import Frame, PixelGrid

from yippy import open_yip
from yippy.schema import PRODUCT_FILES
from yippy.testing import write_synthetic_yip as write_fixture_arrays
from yippy.writer import yip_header

# A package small enough to write and load inside a test, and coarse enough
# that a pixel-membership aperture is a visible error source rather than a
# rounding detail.
NPIX = 64
PIXSCALE = 0.25
CENTER = (NPIX - 1) / 2
PSF_SIGMA_LOD = 0.5
PSF_FLUX = 1.0
STELLAR_LEVEL = 1e-10
SKY_TRANS_R0 = 2.0
OCCULTER_S0_LOD = 2.0
# A small residual transmission on axis, so the default package has a finite
# raw contrast at zero separation. A zero floor (an ideal occulter whose
# on-axis image is exactly zero) is also accepted; the reader gives that
# offset the large finite contrast sentinel.
OCCULTER_FLOOR = 1e-6
DIAMS_LOD = (0.0, 0.1, 0.2)
# Disk-averaged tails are flushed below this, so that no weighted sum lands in
# the float32 subnormal range, which the reader rejects.
FLUSH_BELOW = 1e-30


@dataclass(frozen=True)
class SyntheticYIP:
    """A written package plus the constants a test needs to predict its answers."""

    path: Path
    npix: int
    pixscale: float
    center: float
    psf_sigma_lod: float
    psf_flux: float
    stellar_level: float
    sky_trans_r0: float
    occulter_s0_lod: float
    occulter_floor: float
    offsets: np.ndarray
    kind: str
    occulter_shape: str = "exp"

    @property
    def max_offset_in_image(self) -> float:
        """Largest offset whose PSF center still lands inside the array."""
        return self.npix / 2 * self.pixscale

    def pixel_of(self, x_lod: float, y_lod: float) -> tuple[float, float]:
        """The (column, row) a source at ``(x_lod, y_lod)`` lands on."""
        return (
            self.center + x_lod / self.pixscale,
            self.center + y_lod / self.pixscale,
        )

    def occulter(self, separation_lod):
        """Closed-form occulter transmission at a source separation."""
        s = np.asarray(separation_lod, dtype=float)
        if self.occulter_shape == "rational":
            rise = s**2 / (s**2 + self.occulter_s0_lod**2)
        else:
            rise = 1.0 - np.exp(-((s / self.occulter_s0_lod) ** 2))
        return self.occulter_floor + (1.0 - self.occulter_floor) * rise

    def encircled_flux(self, radius_lod: float) -> float:
        """Closed-form flux fraction inside a radius centered on a PSF blob."""
        return self.psf_flux * (
            1.0 - np.exp(-(radius_lod**2) / (2.0 * self.psf_sigma_lod**2))
        )

    def expected_throughput(self, separation_lod, aperture_radius_lod=0.7):
        """Closed-form throughput: occulter transmission times encircled flux."""
        return self.occulter(separation_lod) * self.encircled_flux(aperture_radius_lod)

    def expected_iwa(self, max_offset_lod=None):
        """Closed-form inner working angle: the half-maximum throughput crossing.

        The reader defines the angle as the first separation at which the
        throughput curve reaches half its maximum over the tabulated offsets.
        The encircled-flux factor is common to both sides, so the crossing
        depends on the occulter alone.
        """
        s_max = self.offsets[:, 0].max() if max_offset_lod is None else max_offset_lod
        target = float(self.occulter(s_max)) / 2.0
        rise = (target - self.occulter_floor) / (1.0 - self.occulter_floor)
        return self.occulter_s0_lod * np.sqrt(-np.log(1.0 - rise))

    def sky_trans_at(self, radius_lod: float) -> float:
        """Closed-form sky transmission at a radius."""
        return 1.0 - np.exp(-((radius_lod / self.sky_trans_r0) ** 2))


def _grids(npix: int, pixscale: float, center: float):
    """Sky coordinates in lambda/D of every pixel center, as (x, y) arrays."""
    idx = np.arange(npix, dtype=float)
    x = (idx - center) * pixscale
    y = (idx - center) * pixscale
    return np.meshgrid(x, y, indexing="xy")


def _gaussian_psf(npix, pixscale, center, x0_lod, y0_lod, sigma_lod, flux):
    """A circular Gaussian of known total flux centered on a sky position.

    Normalized by the analytic integral rather than by its own sum, so that the
    array sum differs from ``flux`` only by the light that falls outside the
    array. A test can therefore use ``flux`` as truth for an aperture well
    inside the field, and can also measure the truncation.
    """
    xx, yy = _grids(npix, pixscale, center)
    r2 = (xx - x0_lod) ** 2 + (yy - y0_lod) ** 2
    amplitude = flux * pixscale**2 / (2.0 * np.pi * sigma_lod**2)
    return amplitude * np.exp(-r2 / (2.0 * sigma_lod**2))


def write_synthetic_yip(
    directory: Path,
    kind: str = "1d",
    npix: int = NPIX,
    pixscale: float = PIXSCALE,
    psf_sigma_lod: float = PSF_SIGMA_LOD,
    psf_flux: float = PSF_FLUX,
    stellar_level: float = STELLAR_LEVEL,
    sky_trans_r0: float = SKY_TRANS_R0,
    occulter_s0_lod: float = OCCULTER_S0_LOD,
    occulter_floor: float = OCCULTER_FLOOR,
    min_offset_lod: float = 0.0,
    max_offset_lod: float = 6.0,
    offset_step_lod: float = 0.5,
    occulter_shape: str = "exp",
    ring_radii_lod: tuple[float, ...] = (0.0, 1.0, 1.6, 2.9),
    ring_azimuths_deg: tuple[float, ...] = (0.0, 30.0, 60.0, 90.0),
    *,
    header_overrides=None,
    disk_stellar: bool = False,
    disk_diameter_scale: float = 1.0,
) -> SyntheticYIP:
    """Write a five-file package and return the constants that describe it.

    Args:
        directory: where to write; created if absent.
        kind: ``"1d"`` for offsets along +x only (radially symmetric), or
            ``"2dq"`` for an x-y grid of non-negative offsets (quarterly
            symmetric), or ``"2dq_rings"`` for the same symmetry with offsets on
            rings of constant radius, as the shipped two-dimensional deliveries
            tabulate them. The reader takes a different path through each.
        npix: image side in pixels.
        pixscale: lambda/D per pixel.
        psf_sigma_lod: off-axis PSF standard deviation in lambda/D.
        psf_flux: total flux of every off-axis PSF.
        stellar_level: the constant value of every stellar intensity map.
        sky_trans_r0: scale of the sky transmission function in lambda/D.
        occulter_s0_lod: scale of the occulter transmission in lambda/D, which
            is what gives the package an inner working angle.
        occulter_floor: residual on-axis transmission; zero writes an
            exactly zero image at zero separation.
        min_offset_lod: smallest source offset to tabulate.
        max_offset_lod: largest source offset to tabulate.
        offset_step_lod: spacing of the offset grid.
        occulter_shape: ``"exp"`` for the Gaussian rise above, or ``"rational"``
            for ``s^2 / (s^2 + s0^2)``, a throughput ramp with a long shoulder.
        ring_radii_lod: ring radii of the ``"2dq_rings"`` kind.
        ring_azimuths_deg: node azimuths on every ring of the ``"2dq_rings"``
            kind, within the first quadrant.
        header_overrides: Mapping from product names to FITS cards. Values may be
            (value, comment) pairs or None to remove a card. Applied to the written
            files so omitted cards stay absent even when the writer requires them.
        disk_stellar: write each stellar map as the average of the off-axis PSF
            over a uniform disk of its diameter, instead of the constant map.
        disk_diameter_scale: factor on the diameter actually averaged over
            (the diameters labelled in the file are unchanged); 1 is the
            consistent package.

    Returns:
        A :class:`SyntheticYIP` describing what was written.

    Raises:
        ValueError: if ``kind`` is unknown, ``min_offset_lod`` is not
            positive, or ``occulter_floor`` is negative.
    """
    directory = Path(directory)
    center = (npix - 1) / 2
    if occulter_floor < 0:
        raise ValueError("occulter_floor must be non-negative")

    stop = max_offset_lod + 0.5 * offset_step_lod
    steps = np.arange(min_offset_lod, stop, offset_step_lod)
    if kind == "1d":
        offsets = np.column_stack([steps, np.zeros_like(steps)])
        offset_payload = steps.astype(np.float64)
    elif kind == "2dq":
        # The grid includes both axes, so a source anywhere on either axis
        # lands on a knot. A grid that started away from an axis would make
        # every on-axis query an interpolation across the reader's mirrored
        # knots, which looks like a reader error and is not one.
        xx, yy = np.meshgrid(steps, steps, indexing="ij")
        offsets = np.column_stack([xx.ravel(), yy.ravel()])
        offset_payload = offsets.astype(np.float64)
    elif kind == "2dq_rings":
        radius, azimuth = np.meshgrid(
            ring_radii_lod, np.radians(ring_azimuths_deg), indexing="ij"
        )
        offsets = np.column_stack(
            [(radius * np.cos(azimuth)).ravel(), (radius * np.sin(azimuth)).ravel()]
        )
        # A ring of zero radius is the single on-axis node.
        _, first = np.unique(offsets.round(12), axis=0, return_index=True)
        offsets = offsets[np.sort(first)]
        offset_payload = offsets.astype(np.float64)
    else:
        raise ValueError(f"kind must be '1d', '2dq' or '2dq_rings', got {kind!r}")
    if occulter_shape not in ("exp", "rational"):
        raise ValueError("occulter_shape must be 'exp' or 'rational'")

    def _occulter(separation):
        if occulter_shape == "rational":
            rise = separation**2 / (separation**2 + occulter_s0_lod**2)
        else:
            rise = 1.0 - np.exp(-((separation / occulter_s0_lod) ** 2))
        return occulter_floor + (1.0 - occulter_floor) * rise

    occulter = _occulter(np.hypot(offsets[:, 0], offsets[:, 1]))
    psfs = np.stack(
        [
            _gaussian_psf(npix, pixscale, center, x, y, psf_sigma_lod, psf_flux * t_occ)
            for (x, y), t_occ in zip(offsets, occulter, strict=True)
        ]
    ).astype(np.float64)
    # One constant map per stellar diameter: the mean over any aperture is the
    # constant, so core mean intensity has an exact expected value.
    diams = np.array(DIAMS_LOD, dtype=np.float64)
    stellar = np.full((len(diams), npix, npix), stellar_level, dtype=np.float64)
    if disk_stellar:
        # The callable form: the writer averages it over each disk.
        def stellar(x, y):
            x, y = disk_diameter_scale * x, disk_diameter_scale * y
            t_occ = _occulter(np.hypot(x, y))
            psf = _gaussian_psf(
                npix, pixscale, center, x, y, psf_sigma_lod, psf_flux * t_occ
            )
            # Match the tail cutoff used by the disk integration reference.
            return np.where(psf < FLUSH_BELOW, 0.0, psf)

    xx, yy = _grids(npix, pixscale, center)
    radius = np.sqrt(xx**2 + yy**2)
    sky = 1.0 - np.exp(-((radius / sky_trans_r0) ** 2))
    grid = PixelGrid.focal(npix, pixscale, Frame(500.0, 6.0, "circumscribed"))
    headers = {
        product: yip_header(
            grid,
            design=design,
            inscribed_diameter_m=5.0,
            low_nm=500.0,
            high_nm=500.0,
            obscured=0.0,
            jitter_mas=0.0,
            n_wavelengths=1,
            n_pointings=n_plane,
            zernike="none",
            wfe_nm=0.0,
        )
        for product, design, n_plane in (
            ("offaxis_psfs", "synthetic-offax", len(psfs)),
            ("stellar_intensity", "synthetic-stellar", len(diams)),
            ("sky_transmission", "synthetic-sky", 1),
        )
    }
    write_fixture_arrays(
        directory,
        grid=grid,
        offsets_xy_lod=offset_payload,
        psfs=psfs,
        stellar=(diams, stellar),
        sky=sky,
        headers=headers,
    )
    for product, cards in (header_overrides or {}).items():
        with fits.open(directory / PRODUCT_FILES[product], mode="update") as hdus:
            header = hdus[0].header
            for key, value in cards.items():
                if value is None:
                    header.pop(key, None)
                else:
                    header[key] = value

    return SyntheticYIP(
        path=directory,
        npix=npix,
        pixscale=pixscale,
        center=center,
        psf_sigma_lod=psf_sigma_lod,
        psf_flux=psf_flux,
        stellar_level=stellar_level,
        sky_trans_r0=sky_trans_r0,
        occulter_s0_lod=occulter_s0_lod,
        occulter_floor=occulter_floor,
        offsets=offsets,
        kind=kind,
        occulter_shape=occulter_shape,
    )


def synthetic_coronagraph(path, n=24, *, rules=()):
    """Write an analytic quadrant YIP and return its immutable table model."""
    scale, center, sigma = 0.5, (n - 1) / 2, 0.7
    yy, xx = np.indices((n, n))
    xx, yy = (xx - center) * scale, (yy - center) * scale
    offsets = np.array(
        [(x, y) for x in (0.0, 1.0, 2.0, 3.0) for y in (0.0, 1.0, 2.0, 3.0)]
    )
    psfs = np.array(
        [
            0.6
            * (1 - 0.9 * np.exp(-(x * x + y * y) / 4))
            * scale**2
            / (2 * np.pi * sigma**2)
            * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
            for x, y in offsets
        ]
    )
    grid = PixelGrid.focal(n, scale, Frame(500.0, 6.0, "circumscribed"))
    diams = np.array([0.0, 0.1, 0.2])
    write_fixture_arrays(
        path,
        grid=grid,
        offsets_xy_lod=offsets,
        psfs=psfs,
        stellar=(diams, np.stack([np.full((n, n), 1e-8 * (1 + d * d)) for d in diams])),
        sky=1 - np.exp(-(xx * xx + yy * yy) / 4),
        headers=yip_header(
            grid,
            inscribed_diameter_m=4.7,
            obscured=0.2,
            low_nm=500.0,
            high_nm=500.0,
            n_wavelengths=1,
            n_pointings=3,
        ),
    )
    return open_yip(path).prepare(rules=rules or (DEFAULT_APERTURE_RULE,))
