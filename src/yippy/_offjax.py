"""Module for handling off-axis PSFs using JAX."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, is_traced
from hwoutils.precision import float_dtype, like
from jax import device_put
from optixstuff.grids import Image, Measure, PixelGrid
from scipy.spatial import ConvexHull, QhullError

from ._blend import OffsetBlend
from ._jax_funcs import (
    _whole_pixel_shift,
    blend_pad,
    clamp_to_radius,
    read_plan,
    synthesize_psf,
)
from ._offax import LayoutKind, OffAx, prepare_offaxis
from .sampling import fraction_image

# A source this close beyond the hull (relative to its radius) is on it: the
# radii of a single-precision table carry rounding of about 1e-7.
_DOMAIN_TOL = 1e-6

# Sources read per step of the off-axis PSF map; bounds the compiled temporaries.
_SOURCE_CHUNK = 8


def _hull_halfplanes(offsets, x_symmetric, y_symmetric):
    """Half-planes ``normal . p <= distance`` of the hull of the node positions.

    A table stored for one quadrant is completed by its mirror images first.
    Returns ``None`` when the nodes do not span an area (a radially symmetric
    table tabulates one axis), where the domain is the disk of the outermost
    node instead.
    """
    points = np.asarray(offsets, float)
    if x_symmetric:
        points = np.vstack([points, points * [-1.0, 1.0]])
    if y_symmetric:
        points = np.vstack([points, points * [1.0, -1.0]])
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    # Each row of equations is (normal_x, normal_y, offset) with n . p + c <= 0.
    return hull.equations[:, :2], -hull.equations[:, 2]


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


class OffJAX(OffAx, eqx.Module):
    """Class for handling off-axis PSFs using JAX.

    This class inherits from OffAx and uses JAX for optimized computation.
    Memory-efficient: stores PSFs in flat array with index mapping.

    Attributes:
        grid: Native pixel-center geometry in the package frame.
        flat_psfs: Stored PSF images indexed by source node.
        flat_offsets: Source coordinates of the stored PSFs, in lambda/D.
        flat_x_offsets: JAX array of x coordinates of the stored PSFs.
        flat_y_offsets: JAX array of y coordinates of the stored PSFs.
        x_offsets: Sorted unique x coordinates of the stored PSFs.
        y_offsets: Sorted unique y coordinates of the stored PSFs.
        x_inds: X grid index for each stored PSF.
        y_inds: Y grid index for each stored PSF.
        x_range: Minimum and maximum x coordinates.
        y_range: Minimum and maximum y coordinates.
        offset_to_flat_idx: Map from grid indices (x, y) to stored PSF index.
        x_symmetric: Whether reads reflect across x = 0.
        y_symmetric: Whether reads reflect across y = 0.
        n_psfs: Number of stored PSFs.
        psf_shape: Native detector shape.
        type: Layout of the source offsets.
        measure: Measure of the native samples.
        source_radius_lod: Radius of the outermost source node in lambda/D.
        source_extent_lod: Maximum absolute source offset on each axis in lambda/D.
        kx: Padded real FFT frequencies along x.
        ky: Padded FFT frequencies along y.
        blend: The images around a source and their weights.
    """

    grid: PixelGrid
    flat_psfs: jax.Array
    flat_offsets: jax.Array
    flat_x_offsets: jax.Array
    flat_y_offsets: jax.Array
    x_offsets: jax.Array
    y_offsets: jax.Array
    x_inds: jax.Array
    y_inds: jax.Array
    x_range: jax.Array
    y_range: jax.Array
    offset_to_flat_idx: jax.Array
    x_symmetric: bool = eqx.field(static=True)
    y_symmetric: bool = eqx.field(static=True)
    n_psfs: int = eqx.field(static=True)
    psf_shape: tuple[int, int] = eqx.field(static=True)
    type: LayoutKind = eqx.field(static=True)
    measure: Measure = eqx.field(static=True)
    source_radius_lod: float = eqx.field(static=True)
    source_extent_lod: tuple[float, float] = eqx.field(static=True)
    kx: jax.Array
    ky: jax.Array
    blend: OffsetBlend
    _hull: tuple[HostGrid, HostGrid, HostGrid] | None = eqx.field(static=True)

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
        sky: Image | None = None,
    ) -> None:
        """Prepare JAX interpolation arrays from the native samples.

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
            sky: Sky transmission in the frame of ``grid``. It guides the light of a
                source between offsets.
        """
        record = prepare_offaxis(
            psfs, offsets, grid, downsample_shape, sample_kind=sample_kind
        )
        # Signed tables already select a node in the requested quadrant.
        if record.layout == LayoutKind.FULL:
            x_symmetric = y_symmetric = False
        if (x_symmetric or y_symmetric) and not grid.is_geometric:
            raise ValueError(
                "mirrored PSFs require a geometric grid center; recenter the "
                "stamps or supply a signed table without reflections"
            )
        self.x_symmetric = x_symmetric
        self.y_symmetric = y_symmetric
        self.type = record.layout
        self.grid = record.grid
        self.measure = record.measure
        self.n_psfs = record.n_psfs
        self.psf_shape = record.psf_shape

        dtype = float_dtype()
        flat_offsets = record.flat_offsets
        self.flat_psfs = device_put(jnp.asarray(record.flat_psfs, dtype))
        self.flat_x_offsets = device_put(jnp.asarray(flat_offsets[:, 0], dtype))
        self.flat_y_offsets = device_put(jnp.asarray(flat_offsets[:, 1], dtype))
        self.x_offsets = device_put(jnp.asarray(record.x_offsets, dtype))
        self.y_offsets = device_put(jnp.asarray(record.y_offsets, dtype))
        self.offset_to_flat_idx = device_put(jnp.asarray(record.offset_to_flat_idx))

        n_pixels = self.flat_psfs.shape[-1]
        n_fft = n_pixels + 2 * blend_pad(n_pixels)
        self.kx = device_put(jnp.fft.rfftfreq(n_fft, dtype=dtype))
        self.ky = device_put(jnp.fft.fftfreq(n_fft, dtype=dtype))

        # The source domain is the hull of the tabulated source positions: a
        # source beyond the outermost node has no data. The stamp is a smaller
        # square, and a node between the two holds its measured wing.
        nodes = np.asarray(flat_offsets, np.float64)
        self.source_radius_lod = float(np.max(np.hypot(nodes[:, 0], nodes[:, 1])))
        # Host floats, so the scene grid is sized without reading a device array.
        self.source_extent_lod = (
            float(np.max(np.abs(flat_offsets[:, 0]))),
            float(np.max(np.abs(flat_offsets[:, 1]))),
        )
        hull = (
            None
            if self.type == LayoutKind.RADIAL
            else _hull_halfplanes(nodes, self.x_symmetric, self.y_symmetric)
        )
        self._hull = (
            None
            if hull is None
            else tuple(HostGrid(axis) for axis in (*hull[0].T, hull[1]))
        )
        self.blend = OffsetBlend(
            nodes, record.layout, record.flat_psfs, record.grid, sky
        )
        self.flat_offsets = device_put(jnp.asarray(flat_offsets, dtype))
        self.x_inds = device_put(jnp.asarray(record.x_inds, jnp.int32))
        self.y_inds = device_put(jnp.asarray(record.y_inds, jnp.int32))
        self.x_range = device_put(jnp.asarray(record.x_range, dtype))
        self.y_range = device_put(jnp.asarray(record.y_range, dtype))

    def _coordinate_dtype(self, x, y):
        return jnp.result_type(self.flat_psfs, *jax.tree.leaves((x, y)))

    @eqx.filter_jit
    def _create_psf(self, x, y):
        read = self._blend_psf(x, y)
        # A delivered offset gives its image to the last bit, and the slope of the read.
        node_x = jnp.abs(x) if self.x_symmetric else x
        node_y = jnp.abs(y) if self.y_symmetric else y
        here = (self.flat_x_offsets == node_x) & (self.flat_y_offsets == node_y)
        image = like(self.flat_psfs[jnp.argmax(here)], read)
        image = jnp.where(self.x_symmetric & (x < 0), image[:, ::-1], image)
        image = jnp.where(self.y_symmetric & (y < 0), image[::-1], image)
        exact = image + (read - jax.lax.stop_gradient(read))
        return jnp.where(jnp.any(here), exact, read)

    def _blend_psf(self, x, y):
        return synthesize_psf(
            *clamp_to_radius(x, y, self.source_radius_lod),
            like(self.grid.step, x),
            self.flat_psfs,
            like(self.flat_offsets, x),
            self.kx,
            self.ky,
            blend_pad(self.flat_psfs.shape[-1]),
            self.x_symmetric,
            self.y_symmetric,
            self.type,
            self.blend,
        )

    @eqx.filter_jit
    def _create_psfs(self, x, y):
        # One source needs about 100 MiB of FFT temporaries at 256 pixels, so a
        # full vmap holds them for every source at once. Chunks bound them.
        return jax.lax.map(
            lambda xy: self._create_psf(*xy), (x, y), batch_size=_SOURCE_CHUNK
        )

    def in_source_domain(self, x, y, margin=0.0):
        """Whether positions lie inside the hull of the tabulated source nodes.

        The hull is the polygon of the nodes (completed by their mirror images)
        for a two-dimensional table and the disk of the outermost node for a
        radially symmetric one. A position within a rounding tolerance of the
        edge is inside. Admission uses host float64 geometry, including for
        traced positions, and has no coordinate derivative.

        Args:
            x: x positions in lambda/D; any array shape.
            y: y positions in lambda/D, broadcastable with ``x``.
            margin: Distance in lambda/D that must be left to the edge of the hull, such
                as the radius of a disk, broadcastable with ``x``.

        Returns:
            Boolean array with the broadcast shape of the arguments; True
            where the position is inside the hull.
        """
        domain, given = (self.source_radius_lod, self._hull), (x, y, margin)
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
            x: Source x position in lambda/D.
            y: Source y position in lambda/D.

        Returns:
            Ends (left, right, low, high) in lambda/D, shape (4,), two pixels inside the
            moved stamps for the kernel that samples them. An end that no image leaves
            is infinite.
        """
        dtype = self._coordinate_dtype(x, y)
        x, y = jnp.asarray(x, dtype=dtype), jnp.asarray(y, dtype=dtype)
        _, weights, *shifts = read_plan(
            x,
            y,
            like(self.grid.step, x),
            like(self.flat_offsets, x),
            self.x_symmetric,
            self.y_symmetric,
            self.type,
            self.blend,
        )
        ends = jnp.asarray(self.grid.extent(), dtype).reshape(2, 2)
        mirrored = self.x_symmetric & (x < 0), self.y_symmetric & (y < 0)
        window = []
        for (low, high), flip, shift in zip(ends, mirrored, shifts, strict=True):
            moved = jnp.where(weights > 0, _whole_pixel_shift(shift), 0)
            moved = jnp.where(flip, -moved, moved)
            up, down = jnp.max(moved), jnp.min(moved)
            low = jnp.where(up > 0, low + (up + 2) * self.grid.step, -jnp.inf)
            high = jnp.where(down < 0, high + (down - 2) * self.grid.step, jnp.inf)
            window += [low, high]
        return jnp.stack(window)

    def create_psf(self, x, y) -> Image:
        """Return one native source flux fraction image.

        Args:
            x: Source x position in lambda/D.
            y: Source y position in lambda/D.

        Returns:
            Native unocculted source flux fraction image at the position.
        """
        dtype = self._coordinate_dtype(x, y)
        x, y = jnp.asarray(x, dtype=dtype), jnp.asarray(y, dtype=dtype)
        return fraction_image(
            self._create_psf(x, y),
            self.grid,
            (),
            self.measure,
        )

    def create_psfs(self, x, y) -> Image:
        """Return native source flux fractions with leading axis source.

        Args:
            x: Source x positions in lambda/D, shape (N,).
            y: Source y positions in lambda/D, shape (N,).

        Returns:
            Native source flux fraction images with leading axis ``source``
            of length N.
        """
        dtype = self._coordinate_dtype(x, y)
        x, y = jnp.asarray(x, dtype=dtype), jnp.asarray(y, dtype=dtype)
        return fraction_image(
            self._create_psfs(x, y),
            self.grid,
            ("source",),
            self.measure,
        )
