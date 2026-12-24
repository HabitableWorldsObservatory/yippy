"""Build a yield input package whose every quantity has a closed form.

The conventions encoded here are the ones the reader is expected to follow, so a
test that compares against them is checking the reader and not restating it:

* Image ``i`` of ``offax_psf.fits`` is what the instrument records for a source at
  ``offsets[i]``, so the blob sits away from the array center by the offset.
* ``column = center_x + x / pixscale`` and ``row = center_y + y / pixscale``, with the
  center taken from the ``XCENTER`` and ``YCENTER`` corner counts minus 0.5.
* An off-axis PSF is a circular Gaussian of standard deviation ``psf_sigma_lod`` whose
  total flux is the occulter transmission at the source separation ``s``,
  ``floor + (1 - floor) * (1 - exp(-(s / occulter_s0)^2))``. The occulter is what gives
  the package an inner working angle.
* A stellar intensity map is constant at ``STELLAR_LEVEL`` per pixel, so any mean over
  any aperture is that constant.
* Sky transmission is ``1 - exp(-(r / sky_trans_r0)^2)`` in lambda/D.

A package with offsets along +x only and one with offsets on an x-y grid are both
available, because the reader takes a different path through each.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from optixstuff.grids import Frame, PixelGrid

from yippy.schema import PRODUCT_FILES
from yippy.testing import write_synthetic_yip as write_fixture_arrays
from yippy.writer import yip_header

STELLAR_LEVEL = 1e-10
SKY_TRANS_R0 = 2.0
OCCULTER_S0_LOD = 2.0
DIAMS_LOD = (0.0, 0.1, 0.2)


@dataclass(frozen=True)
class SyntheticYIP:
    """A written package plus the constants a test needs to predict its answers."""

    path: Path
    pixscale: float
    psf_sigma_lod: float
    occulter_floor: float
    offsets: np.ndarray
    stellar_level: float = STELLAR_LEVEL

    def occulter(self, separation_lod):
        """Closed-form occulter transmission at a source separation."""
        s = np.asarray(separation_lod, dtype=float)
        rise = 1.0 - np.exp(-((s / OCCULTER_S0_LOD) ** 2))
        return self.occulter_floor + (1.0 - self.occulter_floor) * rise

    def expected_throughput(self, separation_lod, aperture_radius_lod=0.7):
        """Closed-form throughput: occulter transmission times encircled flux."""
        inside = 1.0 - np.exp(-((aperture_radius_lod / self.psf_sigma_lod) ** 2) / 2)
        return self.occulter(separation_lod) * inside

    def expected_iwa(self):
        """Closed-form separation at which the throughput is half of its largest."""
        target = float(self.occulter(self.offsets[:, 0].max())) / 2.0
        rise = (target - self.occulter_floor) / (1.0 - self.occulter_floor)
        return OCCULTER_S0_LOD * np.sqrt(-np.log(1.0 - rise))

    def sky_trans_at(self, radius_lod):
        """Closed-form sky transmission at a radius."""
        return 1.0 - np.exp(-((np.asarray(radius_lod) / SKY_TRANS_R0) ** 2))


def write_synthetic_yip(
    directory: Path,
    kind: str = "1d",
    npix: int = 64,
    pixscale: float = 0.25,
    psf_sigma_lod: float = 0.5,
    occulter_floor: float = 1e-6,
    max_offset_lod: float = 6.0,
    offset_step_lod: float = 0.5,
    *,
    header_overrides=None,
) -> SyntheticYIP:
    """Write a five-file package and return the constants that describe it.

    Args:
        directory: where to write; created if absent.
        kind: ``"1d"`` for offsets along +x only or ``"2dq"`` for an x-y grid of
            non-negative offsets.
        npix: image side in pixels.
        pixscale: lambda/D per pixel.
        psf_sigma_lod: off-axis PSF standard deviation in lambda/D.
        occulter_floor: residual on-axis transmission.
        max_offset_lod: largest source offset to tabulate.
        offset_step_lod: spacing of the offset grid.
        header_overrides: Mapping from product names to FITS cards. Values may be
            (value, comment) pairs or None to remove a card. Applied to the written
            files so omitted cards stay absent even when the writer requires them.

    Returns:
        A :class:`SyntheticYIP` describing what was written.
    """
    directory = Path(directory)
    steps = np.arange(0.0, max_offset_lod + 0.5 * offset_step_lod, offset_step_lod)
    if kind == "1d":
        offsets = np.column_stack([steps, np.zeros_like(steps)])
    else:
        offsets = np.stack(np.meshgrid(steps, steps, indexing="ij"), -1).reshape(-1, 2)

    grid = PixelGrid.focal(npix, pixscale, Frame(500.0, 6.0, "circumscribed"))
    x, y = (np.asarray(axis) for axis in grid.coordinates())
    package = SyntheticYIP(directory, pixscale, psf_sigma_lod, occulter_floor, offsets)
    peak = pixscale**2 / (2.0 * np.pi * psf_sigma_lod**2)
    psfs = np.stack(
        [
            package.occulter(np.hypot(u, v))
            * peak
            * np.exp(-((x - u) ** 2 + (y - v) ** 2) / (2.0 * psf_sigma_lod**2))
            for u, v in offsets
        ]
    )
    header = yip_header(
        grid,
        design="synthetic",
        inscribed_diameter_m=5.0,
        low_nm=500.0,
        high_nm=500.0,
        obscured=0.0,
        jitter_mas=0.0,
        n_wavelengths=1,
        n_pointings=1,
        zernike="none",
        wfe_nm=0.0,
    )
    write_fixture_arrays(
        directory,
        grid=grid,
        offsets_xy_lod=steps if kind == "1d" else offsets,
        psfs=psfs,
        stellar=(
            np.array(DIAMS_LOD),
            np.full((len(DIAMS_LOD), npix, npix), STELLAR_LEVEL),
        ),
        sky=package.sky_trans_at(np.hypot(x, y)),
        headers=header,
    )
    for product, cards in (header_overrides or {}).items():
        with fits.open(directory / PRODUCT_FILES[product], mode="update") as hdus:
            for key, value in cards.items():
                if value is None:
                    hdus[0].header.pop(key, None)
                else:
                    hdus[0].header[key] = value
    return package
