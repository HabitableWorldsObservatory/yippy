"""A coronagraph with a closed form, to tell a right reading of a table from a wrong.

The pupil is a clear circle of unit diameter, and an ideal mask removes from the
field the ``removed`` lowest polynomials: 3 for degree one or less, whose leak grows as
the fourth power of the offset, and 6 for degree two. A source at ``s`` has the image
``area * (jinc(|x - s|) - sum_i m_i(s) m_i(x))^2`` at ``x``, with these polynomials
in the focal plane as ``m_i`` (Zernike: Bessel functions). Light that is not in the
image was removed, so the total light and the transmission of an even sky are both
``1 - sum_i m_i^2``, at the source and at the sample. All lengths are in lambda/D.

Like a real coronagraph near its mask it changes the shape and the place of an image,
not only its brightness, which no table of moved Gaussians does.

``removed`` may also be a list of places. The mask then removes what sources at these
places send, which is a mask of any shape, ``WIDE`` or ``ONE_SIDED`` say. The fields of
these sources are made orthogonal, and everything above holds as it stands.
"""

import numpy as np
from optixstuff.grids import Frame, PixelGrid
from scipy.special import j1, jv

from yippy import open_yip
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

AREA = np.pi / 4
FRAME = Frame(500.0, 6.0, "circumscribed")
OFFSETS_LOD = (0.0, 0.156, 0.391, 0.593, 0.822, 1.175, 1.485, 2.038, 3.222, 5.576, 8.0)
DIAMETERS_LOD = (0.0, *10.0 ** np.arange(-3.0, 0.1, 0.3))

# Half of the light passes at 2.9 lambda/D along x and at 1.5 along y.
WIDE = tuple(
    (x, y)
    for x in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
    for y in (-0.5, 0.0, 0.5)
    if (x / 1.6) ** 2 + (y / 0.6) ** 2 <= 1
)

# Half of the light passes at 0.7 lambda/D along +x and at 5.1 along -x.
ONE_SIDED = tuple(
    (x, y)
    for x in np.arange(-4.0, 0.0, 0.7)
    for y in np.arange(-3.5, 3.6, 0.7)
    if np.hypot(x, y) < 4.2
)


def _jinc(radius):
    """Return ``2 J_1(pi r) / (pi r)``, the field of the clear pupil."""
    z = np.pi * np.asarray(radius, float)
    small = z < 1e-6
    return np.where(small, 1.0, 2 * j1(z) / np.where(small, 1, z))


def _modes(x, y, removed):
    """Return the removed fields in the focal plane, each of unit light."""
    if np.ndim(removed):
        at = np.asarray(removed)
        fields = np.stack([_jinc(np.hypot(x - u, y - v)) for u, v in at])
        apart = at[:, None] - at[None]
        same = np.linalg.cholesky(_jinc(np.hypot(apart[..., 0], apart[..., 1])))
        return np.tensordot(np.linalg.inv(same), fields, axes=1)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    z = np.pi * np.maximum(r, 1e-9)
    tilt, bend = 4 * jv(2, z) / z, 2 * jv(3, z) / z
    return np.stack(
        [
            _jinc(r),
            tilt * np.cos(t),
            tilt * np.sin(t),
            np.sqrt(3) * bend,
            np.sqrt(6) * bend * np.cos(2 * t),
            np.sqrt(6) * bend * np.sin(2 * t),
        ][:removed]
    )


def images(x, y, removed=6):
    """Return a function that gives the image at (x, y) of a unit source.

    Args:
        x: Positions of the samples.
        y: Positions of the samples, of the same shape.
        removed: Number of polynomials that the mask removes, or places.

    Returns:
        A function of the position of the source, with the light per square lambda/D.
    """
    modes = _modes(x, y, removed)

    def image(at_x, at_y):
        masked = np.tensordot(_modes(at_x, at_y, removed), modes, axes=1)
        return AREA * (_jinc(np.hypot(x - at_x, y - at_y)) - masked) ** 2

    return image


def transmission(x, y=0.0, removed=6):
    """Return the total light of a source, or an even sky, at a place."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return 1 - np.sum(_modes(x, y, removed) ** 2, axis=0)


def rings(radii_lod, angles_deg=(0, 30, 60, 90)):
    """Return the positions of a quadrant table: rings around one source at the axis."""
    turn = np.radians(angles_deg)
    ring = np.stack([np.cos(turn), np.sin(turn)], axis=1).round(15)
    return np.concatenate([np.zeros((1, 2)), *(radius * ring for radius in radii_lod)])


def write_closed_form(
    path,
    offsets_lod=OFFSETS_LOD,
    *,
    npix=80,
    step=0.25,
    removed=6,
    sky=None,
    band_nm=(500.0, 500.0),
    diameters_lod=DIAMETERS_LOD,
):
    """Write the coronagraph as a package and return it prepared.

    Args:
        path: Folder of the package.
        offsets_lod: Source distances along +x, or positions of shape (N, 2).
        npix: Samples along each side.
        step: Distance between them in lambda/D.
        removed: Number of polynomials that the mask removes, or places.
        sky: Sky map to deliver in place of the right one.
        band_nm: Band that the header declares. The images do not change with it.
        diameters_lod: Diameters of the stars. Each costs 256 images.

    Returns:
        The prepared table.
    """
    grid = PixelGrid.focal(npix, step, FRAME)
    x, y = (np.asarray(axis) for axis in grid.coordinates())
    offsets = np.asarray(offsets_lod, float)
    if offsets.ndim == 1:
        offsets = np.stack([offsets, 0 * offsets], axis=1)

    image = images(x, y, removed)

    def stored(at_x, at_y):
        # Zeros on the axis would leave the stellar maps no logarithm.
        return np.maximum(image(at_x, at_y) * grid.pixel_area, 1e-30)

    write_synthetic_yip(
        path,
        grid=grid,
        offsets_xy_lod=offsets,
        psfs=np.stack([stored(*at) for at in offsets]),
        stellar=(np.array(diameters_lod), stored),
        sky=transmission(x, y, removed) if sky is None else sky,
        headers=yip_header(
            grid,
            inscribed_diameter_m=6.0,
            low_nm=band_nm[0],
            high_nm=band_nm[1],
            obscured=0.0,
            jitter_mas=0.0,
            n_wavelengths=1 if band_nm[0] == band_nm[1] else 5,
            n_pointings=1,
            zernike="none",
            wfe_nm=0.0,
        ),
    )
    return open_yip(path).prepare()
