"""Serialize caller-supplied synthetic coronagraph data for tests."""

import numpy as np
from hwoutils.quadrature import gauss_legendre_rule

from .writer import write_yip

# Disk-average quadrature: Gauss-Legendre nodes in the squared radius times an
# equally spaced angular mean. Both converge geometrically for a PSF that is an
# entire function of the source offset.
DISK_QUADRATURE = (8, 32)


def _disk_average(psf_at, diameter_lod, n_radial, n_azimuth):
    """Mean of ``psf_at(x, y)`` over a uniform disk of the given diameter.

    With ``v = r^2 / R^2`` the disk mean is the integral of the azimuthal mean
    over ``v`` in [0, 1]; the radial rule is Gauss-Legendre in ``v`` and the
    azimuthal rule is the periodic trapezoid. A zero diameter is the point read.
    """
    if diameter_lod == 0.0:
        return np.asarray(psf_at(0.0, 0.0), dtype=np.float64)
    v, w = gauss_legendre_rule(0, 1, n_radial)
    theta = 2.0 * np.pi * np.arange(n_azimuth) / n_azimuth
    radius = 0.5 * diameter_lod * np.sqrt(v)
    total = 0.0
    for r, wr in zip(radius, w, strict=True):
        ring = sum(psf_at(r * np.cos(t), r * np.sin(t)) for t in theta)
        total = total + wr * np.asarray(ring, dtype=np.float64) / n_azimuth
    return total


def write_synthetic_yip(
    path,
    *,
    grid,
    offsets_xy_lod,
    psfs,
    stellar,
    sky,
    headers,
    disk_quadrature=DISK_QUADRATURE,
):
    """Write fixture arrays; stellar is a pair of (diameters_lod, intensity_maps).

    The grid describes the native image coordinates. Headers can supply a
    common FITS Header or per-product cards, including distinct product grids.
    The caller supplies all radiometry, source coordinates and diameters.

    Args:
        path: Output file path for the YIP FITS file.
        grid: Native image pixel grid shared by the PSF products.
        offsets_xy_lod: Off-axis source positions (x, y) in lambda/D, one row
            per PSF in ``psfs``.
        psfs: Off-axis PSF cube, one native image per source offset.
        stellar: Pair of (stellar diameters in lambda/D, stellar intensity maps).
            The second element may instead be a callable ``psf_at(x_lod, y_lod)``
            returning the off-axis PSF image of a source at that offset, in the
            units of ``psfs``. The cube is then written self-consistent: the map
            of each diameter is the average of ``psf_at`` over a uniform disk of
            that diameter, so the delivery obeys the finite-disk law (a star is
            the mean of its point sources) up to the quadrature error.
        sky: Sky transmission image on the native grid.
        headers: A common FITS Header or per-product header cards.
        disk_quadrature: ``(n_radial, n_azimuth)`` of the disk rule used when
            ``stellar`` carries a callable.

    Returns:
        Whatever ``write_yip`` returns for the written file.
    """
    diameters, intensity = stellar
    if callable(intensity):
        n_radial, n_azimuth = disk_quadrature
        intensity = np.stack(
            [
                _disk_average(intensity, float(d), n_radial, n_azimuth)
                for d in np.asarray(diameters).ravel()
            ]
        )
    return write_yip(
        path,
        {
            "grid": grid,
            "sample_kind": "point",
            "headers": headers,
            "offsets_xy_lod": offsets_xy_lod,
            "offaxis_psfs": psfs,
            "stellar_diameters_lod": diameters,
            "stellar_intensity": intensity,
            "sky_transmission": sky,
        },
    )
