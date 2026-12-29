"""A delivered coronagraph table as an optic: images of points, stars and the sky."""

from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, two_pi
from hwoutils.leaves import as_float_leaf
from hwoutils.memory import DEFAULT_MAX_BYTES, MemoryLimit
from hwoutils.numerics import safe_hypot, within
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import Image as NativeImage
from optixstuff.grids import PixelGrid, coverage, resample
from optixstuff.light import (
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    BandRule,
    Image,
    Lattice,
    Pose,
    Wavefront,
)
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, within_band

from ._blend import EDGE_LOD
from ._points import PointImages
from ._sky_trans import average_sky
from .image_table import ImageTable
from .sampling import density_image
from .scene import BlendSceneOperator

_MAX_READS = 4096
"""Most images of single points that ``apply`` adds up: about a minute on one core."""

_WIDEST_PITCH = 0.375
"""Widest step of the native points, in shortest waves, that makes a lattice."""

_BLEND_ERROR = 1e-3  # tol: accuracy, blend of delivered images between sources
"""Largest error of the light of a source between delivered ones, as the lattice states
it: up to 9e-4 at 1 to 3 lambda/D and 6e-6 at 14 on a public table."""

_ROUND = 1e-6  # tol: algorithm, relative rounding of a distance in single precision

_WIDER = 1.25
"""Widest band for a band average, in its own relative width: an image of 10 percent
used over 12.5 lacks about a fifth of the blur that it lacks over 20."""

_TURN = two_pi * np.arange(6) / 6
_RING = np.sqrt(2 / 3) / 2 * np.stack([np.cos(_TURN), np.sin(_TURN)], axis=1)
_DISK = np.concatenate([np.zeros((1, 2)), _RING])
"""Seven points on a disk of unit diameter that average degree five exactly, ..."""
_DISK_WEIGHTS = np.array([2, 1, 1, 1, 1, 1, 1]) / 8
"""... with these weights."""


class _Own(eqx.Module):
    """The points of the optic's own lattice, rendered at once.

    All of it is in lambda/D, so it is the same in every band.

    Attributes:
        operator: Reads of all points, gathered by stored image.
        window: The part of the native grid that the images of all points cover, as
            (left, right, low, high) in lambda/D.
        ends: The same for each point whose image ends near it, shape (K, 4). A point
            without a place covers nothing.
        at: Positions of these points in lambda/D, shape (K, 2).
    """

    operator: BlendSceneOperator
    window: Array
    ends: Array
    at: Array


class TableOptics(AbstractOptics):
    """A table of images as an optic: a yield input package behind the shared contract.

    ``TableOptics(open_yip(path).prepare())`` is all it takes. Each kind of light is
    read from its own delivered images: ``offax_psf`` for a point, ``stellar_intens``
    for a star near the axis, ``sky_trans`` for an even sky. The README of yippy says
    what each reading is worth in numbers.

    **Wavelength.** A package holds one image in lambda/D. A band average
    (MINLAM below MAXLAM) is placed once, at its own LAMBDA or, with ``band``, at the
    center of another band that is relatively not much wider. An image of one
    wavelength serves that wavelength, or, with ``band``, every node of the band at the
    node's wavelength scaled from the delivered one. This assumes that the
    mask size follows lambda/D.

    **A star** is a source with a diameter, zero included. The table has centered stars
    only. One of diameter d at a distance p from the axis is read as the centered star
    of diameter ``s = sqrt(d^2 + 8 p^2)``, which has the same mean square distance. The
    mean of a leak that grows as the second power of the distance is then exact. It is
    5/6 to 4/3 of the truth for the fourth power, 0.65 to 2 for the sixth and 0.48 to
    3.2 for the eighth, the most for a star of diameter zero. The lopsided shape of the
    leak is lost. Where s is beyond the largest delivered diameter, a star is the
    average of seven points, and the mean leak jumps by up to those factors. Its disk
    must then lie beyond the first offset of the table, because the leak changes by
    orders of magnitude before it. Any other star, also one with s below the smallest
    delivered diameter, makes the whole image unknown. A disk that reaches over the last
    offset has no place.

    **An even sky** uses the delivered sky transmission. Native tables along one
    axis average it over angle. Native quadrant tables average the four reflections
    if the sky grid has a geometric center. Other reads use the map as supplied.

    **Positions.** A quadrant is mirrored. A table along one axis is mirrored and moved
    and not turned, so below 2 lambda/D use a quadrant table for the shape of an image
    off that axis. Turn the sky into the detector frame before calling. A pose moves
    the samples and not the source. A wavefront is refused.

    **Marks.** An image that is moved to its source has an end, and beyond it the light
    of that source is missing. These samples carry the words of ``mark_source``: light
    left out, and unknown as well within the support. The sinc reader of a delivery does
    not say where its images end. A point nearer to the axis than the first offset has
    no place if no image on the axis was delivered.

    Samples are densities: SAMPKIND must be ``point``, and the detector integrates over
    its pixels. A rotated sampling basis is read with a cubic kernel.

    **Cost.** Most of the building time is for scenes: for ``eac1_aavc_2d`` about 1.2 of
    1.4 s, and 70 of 167 MiB. An optic that never sees one pays for it too. A module
    cannot keep what its first ``apply`` builds, and a compiled one sees the images
    traced. One package in several bands takes all of it once, with :meth:`with_band`.

    Attributes:
        table: The prepared package.
        band: The wavelengths that it serves.
        support: Estimate of the light far from a source beyond the table, from the
            images of the outermost sources.
    """

    table: ImageTable
    band: Band = eqx.field(static=True)
    support: Support
    _scale: float = eqx.field(static=True)
    _placed_nm: float | None = eqx.field(static=True)
    _shortest_nm: float = eqx.field(static=True)
    _first_offsets: tuple[float, float] = eqx.field(static=True)
    _sky: NativeImage
    _grid: PixelGrid = eqx.field(static=True)
    _own: _Own | None

    def __init__(
        self, table: ImageTable, *, band: Band | None = None, _own: _Own | None = None
    ):
        """Bind a prepared package, on the host.

        Args:
            table: The package, as ``open_yip(path).prepare()`` returns it.
            band: The band to use it in, instead of its own wavelength or band, or one
                shifted wavelength as a band of width zero. See the class for what that
                assumes.
        """
        if not isinstance(table, ImageTable):
            raise TypeError(
                "expected a prepared package, TableOptics(open_yip(path).prepare()), "
                f"got {type(table).__name__}"
            )
        require_float64("TableOptics", table)
        own = table.band
        reference = table.grid.frame.reference_wavelength_nm
        self.table = table
        # A monochromatic plane is sampled in LAMBDA/D even when its light
        # has another wavelength (MINLAM = MAXLAM).
        plane = table.header.minlam_nm if own is None else None
        plane = reference if plane is None else plane
        self._scale = reference / plane
        self.band = band or own or Band(plane, plane)
        center, self._shortest_nm = self.band.center_nm, self.band.low_nm
        self._placed_nm = None if self.band.width_nm else center * self._scale
        if own is not None:
            width, most = (b.width_nm / b.center_nm for b in (self.band, own))
            if width > _WIDER * most * (1 + 4 * np.finfo(float).eps):
                raise ValueError(
                    f"{self.band.low_nm:g} to {self.band.high_nm:g} nm is a band "
                    f"{100 * width:.3g} percent wide. The images of this package are "
                    f"averages over {100 * most:.3g} percent, and serve up to "
                    f"{100 * _WIDER * most:.3g}: split the band, and make a table and "
                    "an instrument for each part"
                )
            # LAMBDA need not be the center of the table's own band.
            self._placed_nm = reference * center / own.center_nm
            self._shortest_nm = own.low_nm * center / own.center_nm
        radii = np.hypot(*table.offsets_xy_lod.values.T)
        # A star must stay clear of the axis even where an image is delivered on it.
        clear = np.min(radii), np.min(radii[radii > 0])
        self._first_offsets = tuple(float(r) * (1 - _ROUND) for r in clear)
        self.support = self._reach()
        self._sky = average_sky(table.sky, getattr(table.points, "layout", None))
        native = self._place_cells()
        self._grid = native.to_arcsec(self._plane_nm(self.band.low_nm))
        # One image for all wavelengths is what the points can be gathered from.
        if self._placed_nm is None:
            self._own = None
        else:
            self._own = self._gather_own(native) if _own is None else _own

    def with_band(self, band: Band) -> "TableOptics":
        """Return the optics of the same package in another band.

        A package is one drawing in lambda/D, so both share all of their arrays, and
        the second one takes neither the time nor the memory of the first::

            blue = TableOptics(package.prepare(), band=Band(500.0, 550.0))
            red = blue.with_band(Band(700.0, 770.0))
        """
        return TableOptics(self.table, band=band, _own=self._own)

    def _plane_nm(self, wavelength_nm: float) -> float:
        """Return the wavelength in whose lambda/D the images are, for light of one."""
        return self._placed_nm or wavelength_nm * self._scale

    def _reach(self) -> Support:
        """Four lambda/D, or half a delivered image's half-width if that is less."""
        grid = self.table.grid
        radius = min(4.0, min(grid.shape) * grid.step / 4)
        return Support(
            radius * grid.frame.lod_to_arcsec(self._plane_nm(self.band.high_nm)),
            f"{radius:g} lambda/D. The delivered images may end far from the source.",
        )

    def _place_cells(self) -> PixelGrid:
        """Return the largest square of native points that the table can place.

        The images that a point is read from must hold the source and its core.
        """
        points, grid = self.table.points, self.table.grid
        if not isinstance(points, PointImages):
            return grid
        nodes = np.asarray(points.offsets)
        radii = np.hypot(*nodes.T)
        end = np.min(np.abs(grid.extent())) - EDGE_LOD
        cut = radii[np.max(np.abs(nodes), axis=1) > end]
        reach = np.max(radii[radii < np.min(cut, initial=np.inf)], initial=0)
        for rim in range((grid.shape[0] + 1) // 2):
            size = grid.shape[0] - 2 * rim
            square = replace(
                grid,
                shape=(size, size),
                center_x=grid.center_x - rim,
                center_y=grid.center_y - rim,
            )
            # The domain is convex: it holds a square when it holds the corners.
            x, y = (np.asarray(axis)[[0, -1]] for axis in square.regular_axes())
            if np.max(np.hypot(x, y[:, None])) <= reach and np.all(
                points.in_source_domain(x, y[:, None])
            ):
                return square
        raise ValueError("the table has no place for a point at the axis")

    def _gather_own(self, native) -> _Own | None:
        """Gather the reads of all points, if they fit into the memory."""
        points = self.table.points
        if not isinstance(points, PointImages):
            return None
        x, y = (np.asarray(axis) for axis in native.coordinates())
        placed = np.hypot(x, y) >= self._first_offsets[0]
        try:
            operator = BlendSceneOperator(
                points, native, placed, max_bytes=DEFAULT_MAX_BYTES
            )
        except MemoryLimit:
            return None
        at = np.stack([x.ravel(), y.ravel()], axis=1)
        ends = np.array(_windows(points, *at.T))
        ends[~placed.ravel()] = np.inf, -np.inf, np.inf, -np.inf
        left, right, low, high = ends.T
        room = np.min([at.T - [left, low], [right, high] - at.T], axis=(0, 1))
        radius = float(self.support.radius_arcsec) * (1 + _ROUND)
        near = room * native.frame.lod_to_arcsec(self._placed_nm) <= radius
        return _Own(
            operator,
            as_float_leaf([left.max(), right.min(), low.max(), high.min()]),
            as_float_leaf(ends[near]),
            as_float_leaf(at[near]),
        )

    @property
    def diameter_m(self) -> float:
        """Diameter in m that the package is drawn for, that of its frame."""
        return self.table.grid.frame.diameter_m

    @property
    def open_share(self) -> float | None:
        """Share of the disk that the header calls open, or None if it does not say."""
        obscured = self.table.header.obscured
        return None if obscured is None else 1.0 - float(obscured)

    def lod_arcsec(self, wavelength_nm: float) -> float:
        """Return one lambda/D of the package's diameter, in arcsec."""
        return float(self.table.grid.frame.lod_to_arcsec(wavelength_nm))

    @property
    def varies_with_wavelength(self) -> bool:
        """Whether a band is read at more than one scale.

        A package with one picture for its band shows it at every wavelength.
        """
        return self._placed_nm is None

    def lattice(self, grid: PixelGrid) -> Lattice:
        """Return the points for extended light, on the axes of ``grid``.

        They are the largest square of native points that the table can place, the same
        for every grid. Light may come from its room, which ends a few points inside
        it. Light from beyond is for the caller to add, with
        :class:`~optixstuff.far_sky.FarSky`. A table is no exact optic: the lattice
        states an error of 1e-3.

        Raises:
            ValueError: If the native points are more than 0.375 of the shortest wave
                apart, or too few to leave room.
        """
        points = replace(self._grid, orientation=grid.orientation)
        cutoff = 1 / self.table.grid.frame.lod_to_arcsec(self._shortest_nm)
        apart = float(np.hypot(*np.asarray(points.basis)).max() * cutoff)
        if apart > _WIDEST_PITCH * (1 + _ROUND):
            raise ValueError(
                f"the points of this table are {apart:.3g} of its shortest wave apart, "
                f"and extended light needs {_WIDEST_PITCH} or less"
            )
        return Lattice(points, cutoff, values_error=_BLEND_ERROR)

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Return a rule with fewer nodes, a subset of ``rule`` for one wavelength."""
        return rule.coarse(n) if self.band.width_nm else rule.subset(n)

    def columns(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of one source of unit light, as the contract says.

        A point (diameter None) is read from the point images, whatever its position. A
        star of diameter zero is a star: near the axis it is read from the images of
        stars. See the class for how. The image has the axis ``"node"`` if it is scaled
        over a band.
        """
        nodes = self._check_nodes(nodes_nm, grid, wavefront)
        offset = as_float_leaf(offset_arcsec)
        if offset.shape != (2,):
            raise ValueError("expected one (x, y) offset in arcsec")
        diameter = None
        if diameter_arcsec is not None:
            diameter = as_float_leaf(diameter_arcsec)
            if diameter.ndim:
                raise ValueError("expected one diameter")
            bad = ~jnp.isfinite(diameter) | (diameter < 0)
            diameter = eqx.error_if(
                diameter, bad, "expected a finite nonnegative diameter"
            )
        require_float64("source", offset, diameter)
        return _columns(self, offset, diameter, nodes, grid, pose)

    def _columns(self, offset, diameter, nodes, grid, pose):
        finite = jnp.all(jnp.isfinite(offset))
        table = self.table
        delivered = table.stars.diameters_lod

        def read(nm):
            scale = table.grid.frame.lod_to_arcsec(nm)
            at = jnp.where(finite, offset, 0.0) / scale
            distance = safe_hypot(*at)
            missing = self.mark_source(False, offset, diameter, grid, pose)

            def read_points(points, weights):
                native, placed, window = self._average_points(points, weights)
                data, status = self._sample(native, nm, grid, pose)
                cut = self._is_cut(window, scale, grid, pose)
                return data, status | jnp.where(cut, missing, 0), placed

            if diameter is None:
                data, status, placed = read_points(at[None], np.ones(1))
                placed = placed & (distance >= self._first_offsets[0])
            else:
                size = diameter / scale
                spread = safe_hypot(size, np.sqrt(8) * distance)
                centered = within(spread, delivered[0], delivered[-1])
                clear = (spread > delivered[-1]) & (
                    distance - size / 2 >= self._first_offsets[1]
                )

                def read_star():
                    nearest = jnp.clip(spread, delivered[0], delivered[-1])
                    native = table.stars.image(nearest)
                    return *self._sample(native, nm, grid, pose), jnp.asarray(True)

                def read_disk():
                    data, status, placed = read_points(at + size * _DISK, _DISK_WEIGHTS)
                    if isinstance(table.points, PointImages):
                        placed &= table.points.in_source_domain(*at, size / 2)
                    return data, status, placed

                data, status, placed = jax.lax.cond(centered, read_star, read_disk)
                unknown = SOURCE_LEFT_OUT | SOURCE_UNKNOWN
                missing = jnp.where(clear, missing, unknown)
                placed = placed & (centered | clear)
            good = placed & finite
            data = jnp.where(good, data / scale**2, 0.0)
            return data, jnp.where(good, status, missing)

        return self._collect(read, nodes, grid)

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> Image:
        """Return the image of a map of light, summed over the wavelengths.

        On the optic's own lattice, one image for all nodes is rendered at once, with
        the light of the nodes added first. It keeps the small negative ringing that
        ``columns`` clips at zero. Light on any other points, or an image that is scaled
        at each node, is added up point by point, at about 0.01 s for each point and
        node, and more than 4096 of them are refused.
        """
        nodes = self._check_nodes(nodes_nm, grid, wavefront)
        light = as_float_leaf(light)
        own = replace(self._grid, orientation=grid.orientation)
        given = ()
        if lattice is not None:
            lattice = self.accept_lattice(grid, lattice)
            if lattice.grid != own:
                given = (lattice,)
        shape = given[0].grid.shape if given else own.shape
        if light.shape != (nodes.size, *shape):
            raise ValueError("expected one value per node and point of the lattice")
        if given or self._own is None:
            count = light.size if self._placed_nm is None else light[0].size
            if count > _MAX_READS:
                raise ValueError(
                    f"apply would add up {count} images of single points, more than "
                    f"{_MAX_READS}: give a lattice with fewer points"
                )
            return super().apply(light, nodes, grid, wavefront, pose, *given)
        return _apply(self, light, nodes, grid, pose)

    def _apply(self, light, nodes, grid, pose):
        scene, table = self._own, self.table
        native = scene.operator.render(jnp.sum(light, axis=0))
        native = density_image(native, table.grid)

        def read(nm):
            data, status = self._sample(native, nm, grid, pose)
            scale = table.grid.frame.lod_to_arcsec(nm)

            def add_marks(words, point):
                ends, at = point
                cut = self._is_cut(ends, scale, grid, pose)
                mark = self.mark_source(False, at * scale, None, grid, pose)
                return words | jnp.where(cut, mark, 0), None

            cut = self._is_cut(scene.window, scale, grid, pose)
            status = status | jnp.where(cut, SOURCE_LEFT_OUT, 0)
            status, _ = jax.lax.scan(add_marks, status, (scene.ends, scene.at))
            return data / scale**2, status

        return self._collect(read, nodes, grid)

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of a sky that is equally bright everywhere.

        It is the delivered sky transmission, averaged over the symmetry of the table,
        times the light per steradian. It includes the sky beyond the lattice, so it is
        not ``apply`` of the same light on every point.
        """
        nodes = self._check_nodes(nodes_nm, grid, wavefront)
        light = as_float_leaf(light)
        if light.shape != nodes.shape:
            raise ValueError("expected one light value per node")

        image = self._collect(
            lambda nm: self._sample(self._sky, nm, grid, pose), nodes, grid
        )
        return image.weigh("node", light * arcsec2rad**2)

    def _check_nodes(self, nodes_nm, grid, wavefront):
        """Return the nodes, from which an image must be made for the check to run."""
        if wavefront is not None:
            raise ValueError(
                "a table cannot apply a wavefront. A mirror command or the drift of a "
                "telescope needs optics that take one (physicaloptix.live.LiveOptics)"
                "; a telescope that holds still is one without a drift"
            )
        if grid.unit != "arcsec":
            raise ValueError("expected an arcsec grid")
        nodes = as_float_leaf(nodes_nm)
        require_float64("nodes_nm", nodes)
        if nodes.ndim != 1 or not nodes.size:
            raise ValueError("expected a nonempty vector of wavelengths")
        known = within_band(nodes, self.band.low_nm, self.band.high_nm, xp=jnp)
        return eqx.error_if(nodes, ~jnp.all(known), "no table for wavelength node")

    def _collect(self, read, nodes, grid) -> Image:
        """Form the image at each node, or once where the table has one for all."""
        axes = ()
        if self._placed_nm is None:
            data, status = jax.lax.map(read, nodes * self._scale)
            axes = ("node",)
        else:
            data, status = read(self._placed_nm)
            # The values must depend on the nodes, or their check is compiled away.
            data = jnp.where(jnp.all(jnp.isfinite(nodes)), data, jnp.nan)
        cutoff = 1 / self.table.grid.frame.lod_to_arcsec(self._shortest_nm)
        return Image(data, status, grid, axes, "density", cutoff)

    def _average_points(self, points, weights):
        """Average native images of points.

        Returns the average, whether all points have a place, and the window that all
        their images cover.
        """
        images, placed, ends = jax.lax.map(
            lambda point: self.table.read_point(*point), points
        )
        left, right, low, high = ends.T
        window = jnp.stack([left.max(), right.min(), low.max(), high.min()])
        data = jnp.tensordot(weights, images.data, axes=1)
        return replace(images, data=data), jnp.all(placed), window

    @staticmethod
    def _is_cut(window, scale, grid, pose):
        """Whether samples lie outside a window that is given in lambda/D."""
        x, y = grid.coordinates()
        if pose is not None:
            x, y = x - pose.shift_arcsec[0], y - pose.shift_arcsec[1]
        left, right, low, high = window * scale
        return (x < left) | (x > right) | (y < low) | (y > high)

    @staticmethod
    def _sample(image, nm, grid, pose):
        """Return a native image at the points of ``grid``, and the words there."""
        frame = image.grid.frame
        target = replace(grid, orientation=image.grid.orientation).to_lod(nm, frame)
        shift = None
        if pose is not None:
            displacement = eqx.error_if(
                pose.shift_arcsec,
                ~jnp.all(jnp.isfinite(pose.shift_arcsec)),
                "expected a finite detector pose",
            )
            shift = grid.shift_to_pixels(displacement)
        # The separable Fourier and spline reads require diagonal bases.
        method = image.reconstruction
        if grid.basis[0][1] or grid.basis[1][0]:
            method = "cubic"
        read = resample(image, target, reconstruction=method, shift_xy_px=shift)
        inside = coverage(
            image.grid,
            target,
            reconstruction=method,
            measure=image.measure,
            shift_xy_px=shift,
        )
        return read.data, jnp.where(inside, 0, PIXEL_UNKNOWN).astype(jnp.int32)


# A loop with a function made inside of the call is a new program at each call by hand.
# Inside of another program nothing changes.
_compiled = partial(eqx.filter_jit, inline=jax.Inline.JAX_EARLY)
_columns = _compiled(TableOptics._columns)
_apply = _compiled(TableOptics._apply)


@eqx.filter_jit
def _windows(points, x, y):
    """Return the window of the images that each point is read from, shape (N, 4)."""
    return jax.vmap(points.window)(x, y)
