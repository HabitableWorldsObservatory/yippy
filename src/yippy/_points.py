"""The delivered images of points, read at any place between them."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, is_traced
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff.grids import Image, PixelGrid
from scipy.spatial import ConvexHull, QhullError

from ._blend import OffsetBlend
from ._jax_funcs import _whole_pixel_shift, clamp_to_radius, read_plan, synthesize_psf
from ._layout import LayoutKind, complete_layout
from .sampling import density_image

# A source this close beyond the hull (relative to its radius) is on it: the
# radii of a single-precision table carry rounding of about 1e-7.
_DOMAIN_TOL = 1e-6

_NO_SHARE = 1e-12  # tol: algorithm, weight that rounding gives an image beside its own


def _hull_halfplanes(offsets, layout):
    """Half-planes ``normal . p <= distance`` of the hull of the sources.

    A quadrant is completed by its mirror images first. Returns None for sources along
    one axis, where the domain is the disk of the farthest source instead.
    """
    if layout == LayoutKind.RADIAL:
        return None
    points = np.asarray(offsets, float)
    if layout == LayoutKind.QUARTER:
        points = np.vstack([points, points * [-1.0, 1.0]])
        points = np.vstack([points, points * [1.0, -1.0]])
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("The sources must span a two-dimensional hull") from exc
    # Each row of equations is (normal_x, normal_y, offset) with n . p + c <= 0.
    return tuple(map(HostGrid, (*hull.equations[:, :2].T, -hull.equations[:, 2])))


def _host_source_domain(x, y, margin, radius, hull):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    slack = _DOMAIN_TOL * radius - np.asarray(margin, np.float64)
    limit = radius + slack
    # Discard nonfinite and far-out coordinates before taking projections.
    candidates = (np.abs(x) <= limit) & (np.abs(y) <= limit)
    x, y = np.where(candidates, x, 0), np.where(candidates, y, 0)
    inside = candidates & (np.hypot(x, y) <= limit)
    if hull is None:
        return inside
    normal_x, normal_y, distance = (axis.values for axis in hull)
    reach = normal_x * x[..., None] + normal_y * y[..., None]
    return inside & np.all(reach <= distance + slack[..., None], axis=-1)


class PointImages(eqx.Module):
    """The images of points, mixed from the delivered ones around a place.

    Attributes:
        grid: Pixel grid of the images, in lambda/D.
        images: Delivered images and the mirror images that complete a quadrant, as
            light per pixel, shape (N, ny, nx).
        offsets: Places (x, y) of their sources in lambda/D, shape (N, 2).
        blend: The images around a source and their weights.
        layout: Layout of the sources, which says whether images are mirrored.
        radius_lod: Distance of the farthest source from the axis, in lambda/D.
    """

    grid: PixelGrid
    images: Array
    offsets: Array
    blend: OffsetBlend
    layout: LayoutKind = eqx.field(static=True)
    radius_lod: float = eqx.field(static=True)
    _hull: tuple[HostGrid, HostGrid, HostGrid] | None = eqx.field(static=True)

    def __init__(self, images, offsets, grid: PixelGrid, sky: Image | None = None):
        """Prepare the images on the host.

        Args:
            images: Delivered images, one for each source, as samples of the intensity
                times the area of a pixel.
            offsets: Places (x, y) of the sources in lambda/D, one row for each.
            grid: Pixel grid of the images.
            sky: Sky transmission in the frame of ``grid``. It guides the light of a
                source between the delivered ones.
        """
        self.layout, images, offsets = complete_layout(images, offsets, grid)
        nodes = np.asarray(offsets, np.float64)
        self.grid = grid
        self.images, self.offsets = as_float_leaf(images), as_float_leaf(nodes)
        self.radius_lod = float(np.max(np.hypot(*nodes.T)))
        self.blend = OffsetBlend(nodes, self.layout, images, grid, sky)
        self._hull = _hull_halfplanes(nodes, self.layout)

    def image(self, x, y) -> Image:
        """Return the image of a point, as a density.

        Beyond the farthest source it is the image of the nearest place that has one:
        ask ``in_source_domain`` first.

        Args:
            x: Place of the source along x in lambda/D.
            y: Place of the source along y in lambda/D.
        """
        x, y = (jnp.asarray(v, self.offsets.dtype) for v in (x, y))
        return density_image(self._read(x, y), self.grid)

    @eqx.filter_jit
    def _read(self, x, y):
        read = synthesize_psf(
            *clamp_to_radius(x, y, self.radius_lod),
            self.grid.step,
            self.images,
            self.offsets,
            self.layout,
            self.blend,
        )
        # A delivered offset gives its image to the last bit, and the slopes of the
        # read, with that in the image itself.
        flip = self.layout != LayoutKind.FULL
        node = jnp.stack([x, y])
        node = jnp.abs(node) if flip else node
        here = jnp.all(self.offsets == node, axis=1)
        image = like(self.images[jnp.argmax(here)], read)
        image = jnp.where(flip & (x < 0), image[:, ::-1], image)
        image = jnp.where(flip & (y < 0), image[::-1], image)
        held = jax.lax.stop_gradient
        exact = held(image) + (read - held(read))
        return jnp.where(jnp.any(here), exact, read)

    def in_source_domain(self, x, y, margin=0.0):
        """Whether positions lie inside the hull of the delivered sources.

        The hull is the polygon of the sources (completed by their mirror images) for a
        two-dimensional table and the disk of the farthest source for one along an axis.
        A position within a rounding tolerance of the edge is inside. The host decides
        in float64, also for traced positions, and there is no derivative.

        Args:
            x: x positions in lambda/D; any array shape.
            y: y positions in lambda/D, broadcastable with ``x``.
            margin: Distance in lambda/D that must be left to the edge of the hull, such
                as the radius of a disk, broadcastable with ``x``.

        Returns:
            Boolean array with the broadcast shape of the arguments; True
            where the position is inside the hull.
        """
        domain, given = (self.radius_lod, self._hull), (x, y, margin)
        if not any(map(is_traced, given)):
            return jnp.asarray(_host_source_domain(*given, *domain))

        traced, concrete = eqx.partition(given, is_traced)

        def admit(*coordinates):
            given = eqx.combine(coordinates, concrete)
            return _host_source_domain(*given, *domain)

        shape = np.broadcast_shapes(*map(np.shape, given))
        return jax.pure_callback(
            admit,
            jax.ShapeDtypeStruct(shape, np.bool_),
            *jax.tree.map(jax.lax.stop_gradient, traced),
            vmap_method="sequential",
        )

    def window(self, x, y):
        """Return the part of the grid that every image of one read covers.

        An image that is moved to a source leaves an empty strip where its stamp ends.

        Args:
            x: Place of the source along x in lambda/D.
            y: Place of the source along y in lambda/D.

        Returns:
            Ends (left, right, low, high) in lambda/D, shape (4,), two pixels inside the
            moved stamps for the kernel that samples them. An end that no image leaves
            is infinite.
        """
        return blend_window(self.grid, self.offsets, self.layout, self.blend, x, y)


def blend_window(grid, offsets, layout, blend, x, y):
    """Return the common bounds of the shifted stamps that hold a share of the light."""
    step = grid.step
    x, y = (jnp.asarray(v, offsets.dtype) for v in (x, y))
    _, weights, *shifts = read_plan(x, y, step, offsets, layout, blend)
    ends = np.reshape(grid.extent(), (2, 2))
    window = []
    for (low, high), at, shift in zip(ends, (x, y), shifts, strict=True):
        moved = jnp.where(weights > _NO_SHARE, _whole_pixel_shift(shift), 0)
        if layout != LayoutKind.FULL:
            moved = jnp.where(at < 0, -moved, moved)
        up, down = jnp.max(moved), jnp.min(moved)
        low = jnp.where(up > 0, low + (up + 2) * step, -jnp.inf)
        high = jnp.where(down < 0, high + (down - 2) * step, jnp.inf)
        window += [low, high]
    return jnp.stack(window)
