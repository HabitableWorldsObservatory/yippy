"""A delivered coronagraph table as an optic: images of points, stars and the sky."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, two_pi
from hwoutils.leaves import as_float_leaf
from hwoutils.memory import DEFAULT_MAX_BYTES
from hwoutils.numerics import within
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import Image as NativeImage
from optixstuff.grids import Measure, PixelGrid, can_reconstruct, coverage, resample
from optixstuff.light import (
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    BandRule,
    Image,
    Pose,
    Wavefront,
)
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, within_band
from scipy.interpolate import CubicSpline, RectBivariateSpline

from ._jax_funcs import _safe_hypot
from ._offax import LayoutKind
from ._offjax import OffJAX
from .coronagraph import Coronagraph
from .sampling import STELLAR_RECONSTRUCTION, fraction_image
from .scene import BlendSceneOperator

_MAX_READS = 4096
"""Most images of single cells that ``apply`` adds up: about 5 minutes on one core."""

_TURN = two_pi * np.arange(6) / 6
_DISK = np.sqrt(2 / 3) / 2 * np.stack([np.cos(_TURN), np.sin(_TURN)], axis=1)
_DISK = np.concatenate([np.zeros((1, 2)), _DISK])
"""Seven points on a disk of unit diameter that average degree five exactly, ..."""
_DISK_WEIGHTS = np.array([2, 1, 1, 1, 1, 1, 1]) / 8
"""... with these weights."""


class _Gaps(eqx.Module):
    """The cells without a place, as the nearest ones along each row of cells.

    Attributes:
        x: Position of each column of cells, shape (nx,).
        y: Position of each row that has such a cell, shape (rows,).
        before: Position of the last such cell among the first k columns, shape
            (rows, nx + 1), or minus infinity.
        after: Position of the first such cell from column k on, or infinity.
    """

    x: Array
    y: Array
    before: Array
    after: Array

    def __init__(self, cells: PixelGrid, placed):
        """Find the neighbors on the host.

        Args:
            cells: Grid of the cells, in arcsec.
            placed: Boolean of ``cells.shape``, True for a cell with a place.
        """
        x, y = (np.asarray(axis) for axis in cells.coordinates())
        rows = ~np.all(placed, axis=1)
        x, y, gap = x[0], y[rows, 0], ~placed[rows]
        end = np.full((len(gap), 1), np.inf)
        before = np.maximum.accumulate(np.where(gap, x, -np.inf), axis=1)
        after = np.minimum.accumulate(np.where(gap, x, np.inf)[:, ::-1], axis=1)
        self.x, self.y = as_float_leaf(x), as_float_leaf(y)
        self.before = as_float_leaf(np.hstack([-end, before]))
        self.after = as_float_leaf(np.hstack([after[:, ::-1], end]))

    def distance(self, x, y, shift) -> Array:
        """Return the distance from points to the nearest cell, moved by a shift."""
        column = jnp.searchsorted(self.x + shift[0], x)

        def add_row(nearest, row):
            at, before, after = row
            for edge in (before[column], after[column]):
                gap = jnp.hypot(x - (edge + shift[0]), y - (at + shift[1]))
                nearest = jnp.minimum(nearest, gap)
            return nearest, None

        far = jnp.full(x.shape, jnp.inf)
        return jax.lax.scan(add_row, far, (self.y, self.before, self.after))[0]


def _average_points(table, nm, points, weights):
    """Average native images of points, and say whether all of them have a place."""

    def read(point):
        source = table.source_psfs(nm, *point)
        return source.image, source.valid[0]

    images, placed = jax.lax.map(read, points)
    data = jnp.tensordot(weights, images.data[:, 0], axes=1)
    return replace(images, data=data, leading_axes=()), jnp.all(placed)


def _average_angle(data, grid):
    """Average a map over angle about the axis, through its cubic spline.

    Means over rings of whole pixels are off by 2 percent where a mask cuts in.
    """
    x, y = (np.asarray(axis) for axis in grid.regular_axes())
    spline = RectBivariateSpline(y, x, data)
    corners = np.hypot(*np.meshgrid(x[[0, -1]], y[[0, -1]]))
    radius = np.arange(0, corners.max() + grid.step, grid.step / 2)[:, None]
    turn = two_pi * np.arange(64) / 64
    u, v = radius * np.cos(turn), radius * np.sin(turn)
    inside = (u >= x[0]) & (u <= x[-1]) & (v >= y[0]) & (v <= y[-1])
    count = np.sum(inside, axis=1)
    mean = np.sum(np.where(inside, spline.ev(v, u), 0), axis=1) / np.maximum(count, 1)
    return CubicSpline(radius[count > 0, 0], mean[count > 0])(grid.radius())


class TableOptics(AbstractOptics):
    """A table of images as an optic: a yield input package behind the shared contract.

    ``TableOptics(open_yip(path).prepare())`` is all it takes. Each kind of light has
    its own delivered images, and they are used for it: ``offax_psf`` for a point,
    ``stellar_intens`` for a star near the axis, ``sky_trans`` for an even sky.

    **Wavelength.** A package holds one image in lambda/D. A band average
    (MINLAM below MAXLAM) is placed once, at its own LAMBDA or, with ``band``, at the
    center of another band that is relatively not much wider. It then is the same
    image at every node: a planet whose flux changes by a factor of two over a 20
    percent band is counted wrong by 1 percent at 3.2 lambda/D and 3 percent at 1.75,
    and a spectrograph sees a false slope. The true light in the core at the blue and
    red edges is 1.09 and 0.90 of the average at 3.2 lambda/D, and 1.24 and 0.73 at
    1.75. An image of one wavelength serves that wavelength, or, with ``band``, every
    node of the band at the node's own lambda/D. That is right for a mask whose size
    follows lambda/D. For a hard spot of fixed angular radius 2.5 lambda/D, 10 percent
    from the central wavelength, the light in the core is then 2.1 (blue) and 0.38
    (red) of the truth at 2.5 lambda/D, 1.16 and 0.69 at 3, right from 4 outward, and
    the starlight 1.65 and 0.70.

    **A star** is a source with a diameter, zero included. The table has centered stars
    only. One of diameter d at a distance p from the axis is read as the centered star
    of diameter ``sqrt(d^2 + 8 p^2)``, which has the same mean square distance. For a
    sixth-order coronagraph with a closed form its mean leak is 0.6 to 2.1 times the
    truth for p up to 0.17 lambda/D, and in two public packages it is 1.5 to 3.3 times
    that of the images at the first offsets. The leak of a displaced star is lopsided,
    and that is lost. Beyond the largest delivered diameter a star is the average of
    seven points, and only when all of them lie beyond the first offset of the table,
    because the leak changes by orders of magnitude before it. Going from one to the
    other is a jump of up to a factor of 2. Any other star makes the image unknown.

    **An even sky** is the delivered sky transmission, which holds the light of the
    whole sky. It is averaged over the symmetry of the table: over angle for a table
    along one axis, over the four mirror images for a quadrant. The part of the map
    that changes sign through the center scatters by 3 percent in the public packages,
    in patches of one lambda/D, as an average over about 1000 random skies would. That
    is an inference, and no header says how a map was made.

    **Positions.** A quadrant is mirrored. A table along one axis is mirrored and moved
    and not turned, so below 2 lambda/D use a quadrant table for the shape of an image
    off that axis. Turn the sky into the detector frame before calling. A pose moves
    the samples and not the source. A wavefront is refused.

    Samples are densities: SAMPKIND must be ``point``, and the detector integrates over
    its pixels. A rotated sampling basis is read with a cubic kernel.

    Attributes:
        table: The prepared package.
        band: The wavelengths that it serves.
        support: Estimate of the light far from a source beyond the table, from the
            images of the outermost sources.
    """

    table: Coronagraph
    band: Band = eqx.field(static=True)
    support: Support
    _placed_nm: float | None = eqx.field(static=True)
    _shortest_nm: float = eqx.field(static=True)
    _first_offset: float = eqx.field(static=True)
    _sky: NativeImage
    _cells: PixelGrid = eqx.field(static=True)
    _operator: BlendSceneOperator | None
    _gaps: _Gaps | None

    def __init__(
        self,
        table: Coronagraph,
        *,
        band: Band | None = None,
        cells_arcsec: PixelGrid | None = None,
    ):
        """Bind a prepared package, on the host.

        Args:
            table: The package, as ``open_yip(path).prepare()`` returns it.
            band: The band to use it in, instead of its own wavelength or band. See
                the class for what that assumes.
            cells_arcsec: Cells for extended light. The default is the largest square
                of native cells that the table can place. Cells that it cannot place
                mark the image. Where the reads of all cells cannot be gathered (one
                image scaled over a band, or a pitch that needs over 2 GB) ``apply``
                adds up single cells, and more than 4096 are refused.
        """
        require_float64("TableOptics", table)
        frame, own = table.grid.frame, table.bandpass
        reference = frame.reference_wavelength_nm
        if band is not None and not band.width_nm:
            raise ValueError("band must have a positive width")
        self.table = table
        self.band = band or own or Band(reference, reference)
        if own is None:
            self._placed_nm = reference if band is None else None
            self._shortest_nm = self.band.low_nm
            self._check_samples(1.0)
        else:
            table.check_bands((self.band,))
            # LAMBDA need not be the center of the table's own band.
            self._placed_nm = reference * self.band.center_nm / own.center_nm
            self._shortest_nm = own.low_nm * self.band.center_nm / own.center_nm
            self._check_samples(reference / own.low_nm)
        nodes = np.asarray(table.package.offsets_xy_lod, dtype=float)
        radii = np.hypot(*nodes.T)
        self._first_offset = float(np.min(radii[radii > 0]))
        self.support = self._estimate_support(nodes)
        self._sky = self._average_sky()

        placed_nm = self._placed_nm or self.band.low_nm
        native = self._place_cells()
        self._cells = native.to_arcsec(placed_nm)
        if cells_arcsec is not None:
            self._cells = cells_arcsec
            native = replace(cells_arcsec, orientation=None).to_lod(placed_nm, frame)
        self._operator, self._gaps = self._prepare_cells(native)
        if self._operator is None and cells_arcsec is not None:
            self._check_reads(np.prod(cells_arcsec.shape))

    def _prepare_cells(self, native):
        """Gather the reads of all cells, if one image serves every wavelength.

        Args:
            native: The cells in lambda/D.

        Returns:
            The operator, or None, and the cells that it leaves out, or None.
        """
        backend = self.table._offaxis_backend
        if self._placed_nm is None or not isinstance(backend, OffJAX):
            return None, None
        plan = BlendSceneOperator._build_plan(backend, native)
        size = BlendSceneOperator._size_from_plan(plan, backend)
        if size["total"] > DEFAULT_MAX_BYTES:
            return None, None
        operator = BlendSceneOperator.from_backend(backend, native, _plan=plan)
        if np.all(plan.admitted):
            return operator, None
        return operator, _Gaps(self._cells, plan.admitted)

    @staticmethod
    def _check_reads(count):
        """Refuse to add up more images of single cells than a stated number."""
        if count > _MAX_READS:
            raise ValueError(
                f"apply would add up {count} images of single cells, more than "
                f"{_MAX_READS}: give fewer cells_arcsec"
            )

    def _check_samples(self, ratio):
        """Refuse a table that cannot be read as densities.

        Args:
            ratio: The reference wavelength over the shortest one in an image.
        """
        table = self.table
        headers = table.package.header
        kinds = headers.offaxis_psfs.sample_kind, headers.stellar_intensity.sample_kind
        if table._offaxis_backend.measure != Measure.density("grid") or kinds != (
            "point",
            "point",
        ):
            raise ValueError("need SAMPKIND=point, without a pixel integral")
        for grid in (table.grid, table.stellar_grid, table.sky_trans.grid):
            if grid.frame != table.grid.frame:
                raise ValueError("point, stellar and sky images must share a frame")
            if not can_reconstruct(np.hypot(*np.asarray(grid.basis)) * ratio):
                raise ValueError("table pitch undersamples the pupil cutoff")

    def _estimate_support(self, nodes) -> Support:
        """Measure the light far from the outermost sources of the table."""
        backend, package = self.table._offaxis_backend, self.table.package
        outer = np.ones(len(nodes), bool)
        if isinstance(backend, OffJAX):
            # A node on the edge of the domain leaves it when it moves outward.
            outer = ~np.asarray(backend.in_source_domain(*(1.001 * nodes.T)))
        grid = package.header.offaxis_psfs.pixel_grid()
        x, y = (np.asarray(axis) for axis in grid.coordinates())
        radius = min(4.0, min(grid.shape) * grid.step / 4)
        peak = max(
            np.max(np.abs(image), where=np.hypot(x - u, y - v) > radius, initial=0.0)
            for (u, v), image in zip(
                nodes[outer], package.offaxis_psfs[outer], strict=True
            )
        )
        red = self._placed_nm or self.band.high_nm
        blue = self._placed_nm or self.band.low_nm
        return Support(
            radius * grid.frame.lod_to_arcsec(red),
            peak / grid.to_arcsec(blue).pixel_area,
            f"Largest density beyond {radius:g} lambda/D from the source in the "
            "delivered images of the outermost sources, for a source beyond them. "
            "Their stamps may end far from the source.",
        )

    def _average_sky(self) -> NativeImage:
        """Average the delivered sky map over the symmetry of the table."""
        sky, backend = self.table.sky_trans, self.table._offaxis_backend
        data = np.asarray(sky.data)
        if backend.type == LayoutKind.RADIAL:
            data = _average_angle(data, sky.grid)
        elif backend.type == LayoutKind.QUARTER and sky.grid.is_geometric:
            data = (data + data[:, ::-1] + data[::-1] + data[::-1, ::-1]) / 4
        data = as_float_leaf(data)
        return replace(sky, data=data, reconstruction=STELLAR_RECONSTRUCTION)

    def _place_cells(self) -> PixelGrid:
        """Return the largest square of native cells that the table can place."""
        backend, grid = self.table._offaxis_backend, self.table.scene_grid
        if not isinstance(backend, OffJAX):
            return grid
        side = min(grid.shape)
        for size in range(side, 0, -2):
            ny, nx = grid.shape
            square = replace(
                grid,
                shape=(size, size),
                center_x=grid.center_x - (nx - size) // 2,
                center_y=grid.center_y - (ny - size) // 2,
            )
            # The domain is convex: it holds a square when it holds the corners.
            x, y = (np.asarray(axis)[[0, -1]] for axis in square.regular_axes())
            if np.all(backend.in_source_domain(x, y[:, None])):
                return square
        raise ValueError("the table has no place for a cell at the axis")

    def cells(self, grid: PixelGrid) -> PixelGrid:
        """Return the cells for extended light, the same for every grid.

        Args:
            grid: Points on which the image will be sampled, in arcsec.

        Returns:
            The cells, on the axes of ``grid``.
        """
        if grid.unit != "arcsec":
            raise ValueError("expected an arcsec grid")
        return replace(self._cells, orientation=grid.orientation)

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Return a rule with fewer nodes, among those of ``rule`` for one wavelength.

        Args:
            rule: The full rule of the band.
            n: Number of nodes.

        Returns:
            The coarse rule.
        """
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
        """Return the image of one source of unit light.

        A point (diameter None) is read from the point images, whatever its position.
        A star of diameter zero is a star: near the axis it is read from the images of
        stars. See the class for how.

        Args:
            offset_arcsec: Position (x, y) of the source, shape (2,).
            diameter_arcsec: Diameter of a uniform disk, or None for a point.
            nodes_nm: Wavelengths in nm, shape (Q,), all inside ``band``.
            grid: Points on which to sample the image, in arcsec.
            wavefront: Refused.
            pose: Displacement of the detector, or None.

        Returns:
            A density per square arcsec, with the axis ``"node"`` for one image that is
            scaled over a band and without it otherwise.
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
        finite = jnp.all(jnp.isfinite(offset))
        table = self.table
        delivered = table._stellar_ln_interp.x

        def read(nm):
            scale = table.grid.frame.lod_to_arcsec(nm)
            at = jnp.where(finite, offset, 0.0) / scale

            def read_points(points, weights):
                native, placed = _average_points(table, nm, points, weights)
                return *self._sample(native, nm, grid, pose), placed

            if diameter is None:
                data, status, placed = read_points(at[None], np.ones(1))
                known = True
            else:
                size = diameter / scale
                spread = _safe_hypot(size, np.sqrt(8) * _safe_hypot(*at))
                centered = within(spread, delivered[0], delivered[-1])
                points = at + size * _DISK
                known = centered | jnp.all(jnp.hypot(*points.T) >= self._first_offset)

                def read_star():
                    nearest = jnp.clip(spread, delivered[0], delivered[-1])
                    native = table.stellar_map(nm, nearest)
                    return *self._sample(native, nm, grid, pose), jnp.asarray(True)

                data, status, placed = jax.lax.cond(
                    centered, read_star, lambda: read_points(points, _DISK_WEIGHTS)
                )
            missing = self.mark_source(False, offset, diameter, grid, pose)
            missing = jnp.where(
                known | ~placed, missing, SOURCE_LEFT_OUT | SOURCE_UNKNOWN
            )
            good = placed & finite & known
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
    ) -> Image:
        """Return the image of a map of light, summed over the wavelengths.

        One image for all nodes is rendered at once, with the light of the nodes added
        first. It keeps the small negative ringing that ``columns`` clips at zero.
        Otherwise single cells are added up, at about 0.08 s for each cell and node.

        Args:
            light: Light in each cell, shape (Q, *cells(grid).shape).
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the image, in arcsec.
            wavefront: Refused.
            pose: Displacement of the detector, or None.

        Returns:
            A density per square arcsec without named axes.

        Raises:
            ValueError: If more than 4096 images of single cells would be added up.
        """
        nodes = self._check_nodes(nodes_nm, grid, wavefront)
        light = as_float_leaf(light)
        if light.shape != (nodes.size, *self._cells.shape):
            raise ValueError("expected one light value per node and cell")
        if self._operator is None:
            self._check_reads(light.size if self._placed_nm is None else light[0].size)
            return super().apply(light, nodes, grid, wavefront, pose)
        native, _ = self._operator.render(jnp.sum(light, axis=0), self._cells)
        table = self.table
        native = fraction_image(native, table.grid, (), Measure.density("grid"))

        def read(nm):
            data, status = self._sample(native, nm, grid, pose)
            scale = table.grid.frame.lod_to_arcsec(nm)
            return data / scale**2, status | self._mark_gaps(grid, pose)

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
        times the light. It includes the sky beyond the cells, so it is not ``apply``
        of the same light in every cell.

        Args:
            light: Light per steradian, shape (Q,).
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the image, in arcsec.
            wavefront: Refused.
            pose: Displacement of the detector, or None.

        Returns:
            A density per square arcsec without named axes.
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
            raise ValueError("a table cannot apply a wavefront")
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
            data, status = jax.lax.map(read, nodes)
            axes = ("node",)
        else:
            data, status = read(self._placed_nm)
            # The values must depend on the nodes, or their check is compiled away.
            data = jnp.where(jnp.all(jnp.isfinite(nodes)), data, jnp.nan)
        cutoff = 1 / self.table.grid.frame.lod_to_arcsec(self._shortest_nm)
        return Image(data, status, grid, axes, "density", cutoff)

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

    def _mark_gaps(self, grid, pose):
        """Return the words that the cells without a place give each sample.

        They are the words of all these cells together. The nearest one decides,
        because each leaves light out everywhere and is unknown within the support.
        """
        if self._gaps is None:
            return 0
        x, y = grid.coordinates()
        shift = np.zeros(2) if pose is None else pose.shift_arcsec
        far = self._gaps.distance(x, y, shift) > self.support.radius_arcsec
        return jnp.where(far, SOURCE_LEFT_OUT, SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
