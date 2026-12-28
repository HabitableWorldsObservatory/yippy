"""What an optic needs of a package: its images, ready to be read between them."""

import warnings
from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostTable
from hwoutils.precision import like
from optixstuff.grids import Image, PixelGrid, can_reconstruct
from optixstuff.spectral import Band, same_wavelength

from ._layout import LayoutKind
from ._points import PointImages, blend_window
from ._sky_trans import sky_transmission_image
from ._stars import StarImages
from .delivery.backend import DeliveryBackend
from .delivery.routing import route_interpolation
from .header import HeaderData
from .interpolation import InterpolationInfo
from .sampling import density_image


def _declared_band(points, stars):
    """Return the band of a flat average, or None, from headers that must agree."""
    edges = points.minlam_nm, points.maxlam_nm
    stellar = stars.minlam_nm, stars.maxlam_nm
    if edges == stellar == (None, None):
        return None
    if (
        None in (*edges, *stellar)
        or not same_wavelength(edges[0], stellar[0])
        or not same_wavelength(edges[1], stellar[1])
    ):
        raise ValueError(
            "Both intensity headers must declare matching (MINLAM, MAXLAM) in nm: "
            f"offax_psf.fits has {edges}, stellar_intens.fits has {stellar}"
        )
    if same_wavelength(*edges):
        return None
    if points.n_lam == 1:
        warnings.warn(
            "N_LAM = 1 contradicts the declared band in offax_psf.fits. "
            "The band declaration is used.",
            UserWarning,
            stacklevel=4,
        )
    return Band(*edges)


class ImageTable(eqx.Module):
    """The images of a package, read between the places and diameters that it holds.

    ``open_yip(path).prepare()`` makes one. Lengths are in lambda/D of its frame, and
    images are densities on its own pixels. ``TableOptics`` turns it into an optic.

    MINLAM below MAXLAM in offax_psf.fits means a flat average over that interval on a
    lambda/D grid at LAMBDA, and equal or missing limits mean one wavelength. The limits
    in stellar_intens.fits must agree, while sky_trans.fits may differ.

    A source at a delivered offset has the delivered image to the last bit. Between
    offsets the images around it are moved to the source and mixed, with the light that
    the sky transmission implies where it rises steeply (see ``OffsetBlend``). The dark
    center that a mask leaves in an image moves with the image, so light within 1
    lambda/D of the axis is not to be trusted.

    Attributes:
        points: The images of points, by place.
        stars: The images of centered stars, by diameter.
        sky: Transmission of an even sky on its own grid.
        band: Wavelengths of a flat average, or None for images of one wavelength.
        offsets_xy_lod: Places of the images of points that are read, shape (N, 2). A
            table along x has them at x >= 0, with its images mirrored where needed.
        header: What offax_psf.fits says: the frame, the pupil, the design.
        name: Name of the folder of the package.
        interpolation_info: Which reader the points have, and why.
    """

    points: PointImages | DeliveryBackend
    stars: StarImages
    sky: Image
    band: Band | None = eqx.field(static=True)
    offsets_xy_lod: HostTable = eqx.field(static=True)
    header: HeaderData = eqx.field(static=True)
    name: str = eqx.field(static=True)
    interpolation_info: InterpolationInfo = eqx.field(static=True)

    def __init__(self, package, *, interpolation="blend", sinc_options=None):
        """Read a package on the host.

        Args:
            package: Open package.
            interpolation: Reader of the points: ``"blend"``, or ``"sinc"`` or
                ``"auto"`` for a versioned delivery.
            sinc_options: Controls of the sinc reader; None uses defaults.

        Raises:
            ValueError: If the files contradict each other, or hold no samples that an
                image can be read from.
        """
        headers = package.header
        self.name = package.source.path.name
        self.header = headers.offaxis_psfs
        self.band = _declared_band(self.header, headers.stellar_intensity)
        delivery, reader, self.interpolation_info = route_interpolation(
            package.source.path, interpolation, sinc_options, package=package
        )
        grid = self.header.pixel_grid()
        stellar_grid = headers.stellar_intensity.pixel_grid()
        self.sky = sky_transmission_image(package)
        self._check_files(headers, (grid, stellar_grid, self.sky.grid), delivery)
        self.points = reader or PointImages(
            package.offaxis_psfs, package.offsets_xy_lod, grid, self.sky
        )
        radial = getattr(self.points, "layout", None) == LayoutKind.RADIAL
        places = self.points.offsets if radial else package.offsets_xy_lod
        self.offsets_xy_lod = HostTable(places, dtype=np.float64)
        try:
            self.stars = StarImages(
                package.stellar_intensity, package.stellar_diameters_lod, stellar_grid
            )
        except ValueError as error:
            raise ValueError(f"stellar_intens.fits: {error}") from error
        package._check_source()

    def _check_files(self, headers, grids, delivery):
        """Refuse files that do not belong together or cannot be read as densities."""
        parts = (
            headers.offaxis_psfs,
            headers.stellar_intensity,
            headers.sky_transmission,
        )
        frame = grids[0].frame
        if any(part.sample_kind != "point" for part in parts[:2]):
            raise ValueError("need SAMPKIND=point, without a pixel integral")
        pupils = {part.pupil_id for part in parts} - {None}
        if len(pupils) > 1:
            raise ValueError(f"the files declare different PUPIL_ID: {sorted(pupils)}")
        if any(grid.frame != frame for grid in grids):
            raise ValueError("point, stellar and sky images must share a frame")
        if delivery is None and grids[0] != grids[1]:
            raise ValueError(
                "the off-axis PSF grid differs from the stellar intensity grid; a "
                "package stores both on one native grid"
            )
        if grids[0].shape[0] != grids[0].shape[1]:
            raise ValueError(f"PSF must be square, got shape {grids[0].shape}")
        for grid, part in zip(grids, parts, strict=True):
            low = part.minlam_nm
            ratio = 1.0 if low is None else frame.reference_wavelength_nm / low
            if not can_reconstruct(np.hypot(*np.asarray(grid.basis)) * ratio):
                raise ValueError("table pitch undersamples the pupil cutoff")

    @property
    def grid(self) -> PixelGrid:
        """Pixel grid of the images of points."""
        return self.points.grid

    def read_point(self, x_lod, y_lod):
        """Read the image of a point.

        Args:
            x_lod: Place of the source along x.
            y_lod: Place of the source along y.

        Returns:
            The image, zero without a place; whether the source has a place in the
            table; and the ends (left, right, low, high) of the samples that every
            image moved to the source covers, infinite where none ends.
        """
        points = self.points
        if isinstance(points, DeliveryBackend):
            # The sinc reader decides itself, and does not say where its images end.
            read = points.create_psf_with_info(x_lod, y_lod)
            data = jnp.where(read.accepted, read.intensity, like(0, read.intensity))
            window = jnp.array([-jnp.inf, jnp.inf, -jnp.inf, jnp.inf])
            if points.blend is not None:
                bounds = blend_window(
                    self.grid,
                    points.blend_offsets,
                    LayoutKind.FULL,
                    points.blend,
                    x_lod,
                    y_lod,
                )
                window = jnp.where(read.selected_backend == 0, bounds, window)
            return density_image(data, self.grid), read.accepted, window
        inside = points.in_source_domain(x_lod, y_lod)
        at = jnp.where(inside, x_lod, 0.0), jnp.where(inside, y_lod, 0.0)
        image, window = points.image(*at), points.window(*at)
        placed = inside & jnp.all(jnp.isfinite(image.data))
        data = jnp.where(placed, image.data, 0.0)
        return replace(image, data=data), placed, window
