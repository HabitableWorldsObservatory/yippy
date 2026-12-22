"""Delivered point and stellar images as focal-plane densities."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf
from hwoutils.numerics import within
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import Measure, PixelGrid, can_reconstruct, coverage, resample
from optixstuff.light import PIXEL_UNKNOWN, BandRule, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, same_wavelength, within_band

from .coronagraph import Coronagraph, SceneCoronagraph
from .sampling import fraction_image
from .scene import BlendSceneOperator


class TableOptics(AbstractOptics):
    """An immutable calibration in the detector frame.

    A flat band average stays at its reference wavelength at every node in
    its declared band. A monochromatic product applies at its wavelength
    alone unless given an explicit band over which the response is assumed
    invariant in lambda/D. In that case both the source and the samples
    scale at each node. A sequence of monochromatic products is discrete.
    No interpolation in wavelength is assumed between deliveries.

    SAMPKIND=point (the legacy default) stores intensity times cell area.
    Pixel integrals and means already include a detector response and are
    refused. The pupil sets the optical cutoff. Truncation of a finite
    stamp can still cause ringing, particularly near its edges.

    The source reader owns all mask symmetries. A quadrant is reflected,
    a radial table translates the +x patterns without spinning them.
    Roll the sky into detector coordinates once before calling. A pose
    displaces only the samples. A rotated or sheared pixel basis uses
    cubic reconstruction in place of the separable Fourier or stellar
    spline read. A disk away from the axis or outside the
    stellar calibration uses seven point reads, exact through degree five
    for a polynomial response. Near a null these may differ substantially from
    the independently delivered on-axis calibration. Do not differentiate
    through a change of calibration.
    """

    tables: tuple[Coronagraph, ...]
    band: Band = eqx.field(static=True)
    support: Support
    _cells: PixelGrid = eqx.field(static=True)
    _omitted: Array | None

    def __init__(
        self,
        table: Coronagraph | tuple[Coronagraph, ...],
        *,
        band: Band | None = None,
        cells_arcsec: PixelGrid | None = None,
        support_radius_arcsec: float | None = None,
    ):
        """Bind prepared products on the host.

        Args:
            table: One product or increasing monochromatic products.
            band: Explicit range of lambda/D scaling for a single monochromatic
                product. Other deliveries already specify their wavelengths.
            cells_arcsec: Optional sky raster, otherwise the first scene grid
                at its reference wavelength. Light outside it is omitted.
            support_radius_arcsec: Radius beyond which to estimate the wings.
                Defaults to four resolution elements at the red edge,
                reduced to a quarter of the stamp width on small arrays.
        """
        self.tables = table if isinstance(table, tuple) else (table,)
        if not self.tables:
            raise ValueError("expected at least one table")
        require_float64("TableOptics", self.tables)
        first = self.tables[0]
        frame = first.grid.frame
        knots = [t.grid.frame.reference_wavelength_nm for t in self.tables]
        if len(knots) > 1 and (
            any(t.band_averaged for t in self.tables)
            or np.any(np.diff(knots) <= 0)
            or np.any(same_wavelength(knots[1:], knots[:-1]))
        ):
            raise ValueError("expected increasing monochromatic tables")
        if band is not None and (
            first.band_averaged or len(knots) > 1 or not band.width_nm
        ):
            raise ValueError(
                "only a single monochromatic table takes a positive-width band"
            )
        self.band = band or first.bandpass or Band(knots[0], knots[-1])
        native = first.scene_grid.to_arcsec(knots[0])
        self._cells = native if cells_arcsec is None else cells_arcsec
        if self._cells.unit != "arcsec":
            raise ValueError("expected source cells in arcsec")

        radius = support_radius_arcsec
        if radius is None:
            width = min(first.grid.shape) * first.grid.step
            radius = min(4, width / 4) * frame.lod_to_arcsec(self.band.high_nm)
        peak = 0.0
        sampled = False
        for product, nm in zip(self.tables, knots, strict=True):
            backend = product._offaxis_backend
            headers = product.package.header
            if (
                backend.measure != Measure.density("grid")
                or headers.offaxis_psfs.sample_kind != "point"
                or headers.stellar_intensity.sample_kind != "point"
            ):
                raise ValueError("need SAMPKIND=point, without a pixel integral")
            if product.grid.frame != replace(frame, reference_wavelength_nm=nm):
                raise ValueError("all products must describe the same aperture")
            if product.stellar_grid.frame != product.grid.frame:
                raise ValueError("stellar and point frames must agree")
            blue = self.band.low_nm if len(knots) == 1 else nm
            ratio = nm / blue if product.band_averaged else 1.0
            for grid in (product.grid, product.stellar_grid):
                if not can_reconstruct(np.hypot(*np.asarray(grid.basis)) * ratio):
                    raise ValueError("table pitch undersamples the pupil cutoff")

            # Calibrate the wing estimate once from the original point stamps.
            # Use the largest angular extent and the largest density separately.
            red = self.band.high_nm if len(knots) == 1 else nm
            grid = headers.offaxis_psfs.pixel_grid()
            x, y = grid.regular_axes()
            area = grid.to_arcsec(blue).pixel_area
            for (u, v), plane in zip(
                product.package.offsets_xy_lod,
                product.package.offaxis_psfs,
                strict=True,
            ):
                far = (x - u) ** 2 + (y[:, None] - v) ** 2 > (
                    radius / frame.lod_to_arcsec(red)
                ) ** 2
                if far.any():
                    sampled = True
                    peak = np.maximum(peak, np.max(np.abs(plane[far])) / area)
        if not sampled:
            raise ValueError("support radius leaves no wing samples")
        self.support = Support(
            radius,
            peak,
            "Largest absolute density outside the radius in the delivered "
            "point stamps, using red distances and blue densities for a single "
            "table. No allowance for interpolation or missing directions.",
        )
        self._omitted = None
        if (
            len(knots) == 1
            and (first.band_averaged or self.band == Band(knots[0], knots[0]))
            and self._cells.same_registration(native)
            and isinstance(first, SceneCoronagraph)
            and len(first.operators) == 1
            and isinstance(first.operators[0], BlendSceneOperator)
        ):
            # A restricted operator may omit *placeable* cells. Only reuse
            # it when its mask matches the entire point reader domain.
            x, y = map(np.asarray, first.scene_grid.coordinates())
            covered = np.asarray(first.operators[0].covered)
            if covered.any() and np.array_equal(
                covered, first._offaxis_backend.in_source_domain(x, y)
            ):
                missing = np.stack((x[~covered], y[~covered]), axis=-1)
                self._omitted = as_float_leaf(missing * frame.lod_to_arcsec(knots[0]))

    @property
    def _cutoff(self):
        return 1 / self.tables[0].grid.frame.lod_to_arcsec(self.band.low_nm)

    @property
    def _knots(self):
        return jnp.asarray([t.grid.frame.reference_wavelength_nm for t in self.tables])

    def cells(self, grid: PixelGrid) -> PixelGrid:
        """Return the fixed sky raster in the detector's angular coordinates."""
        if grid.unit != "arcsec":
            raise ValueError("expected an arcsec grid")
        return replace(self._cells, orientation=grid.orientation)

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Keep actual nodes for a discrete set of tables."""
        if len(self.tables) > 1 or not self.band.width_nm:
            return rule.subset(n)
        return rule.coarse(n)

    def _nodes(self, nodes_nm, grid, wavefront):
        if wavefront is not None:
            raise ValueError("a table cannot apply a wavefront")
        if grid.unit != "arcsec":
            raise ValueError("expected an arcsec grid")
        nodes = as_float_leaf(nodes_nm)
        require_float64("TableOptics", nodes)
        if nodes.ndim != 1 or not nodes.size:
            raise ValueError("expected a nonempty vector of wavelengths")
        known = within_band(nodes, self.band.low_nm, self.band.high_nm, xp=jnp)
        if len(self.tables) > 1:
            matches = same_wavelength(nodes[:, None], self._knots, xp=jnp)
            known &= jnp.sum(matches, axis=1) == 1
        return eqx.error_if(nodes, ~jnp.all(known), "no table for wavelength node")

    @staticmethod
    def _sample(image, nm, grid, pose):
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
        # The separable Fourier and stellar spline reads require diagonal bases.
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
        return read.data / frame.lod_to_arcsec(nm) ** 2, jnp.where(
            inside, 0, PIXEL_UNKNOWN
        ).astype(jnp.int32)

    def columns(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Sample one source per square arcsec, with no pixel integration."""
        nodes = self._nodes(nodes_nm, grid, wavefront)
        offset = as_float_leaf(offset_arcsec)
        require_float64("offset", offset)
        if offset.shape != (2,):
            raise ValueError("expected one (x, y) offset in arcsec")
        diameter = None
        if diameter_arcsec is not None:
            diameter = as_float_leaf(diameter_arcsec)
            require_float64("diameter", diameter)
            if diameter.ndim:
                raise ValueError("expected one diameter")
            diameter = eqx.error_if(
                diameter,
                ~jnp.isfinite(diameter) | (diameter < 0),
                "expected a finite nonnegative diameter",
            )
        finite = jnp.all(jnp.isfinite(offset))

        def read(table, nm):
            scale = table.grid.frame.lod_to_arcsec(nm)
            at = jnp.where(finite, offset, 0.0) / scale

            def point(xy):
                result = table.source_psfs(nm, *xy)
                return result.image, result.valid[0]

            def points():
                center, placed = point(at)
                data = center.data[0]
                if diameter is not None:
                    angle = two_pi * np.arange(6) / 6
                    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
                    radius = diameter / (np.sqrt(6) * scale)
                    images, accepted = jax.lax.map(point, at + radius * ring)
                    data = (2 * data + images.data[:, 0].sum(axis=0)) / 8
                    placed &= jnp.all(accepted)
                image = replace(center, data=data, leading_axes=())
                return (*self._sample(image, nm, grid, pose), placed & finite)

            if diameter is None:
                data, status, placed = points()
            else:
                axis = table._stellar_ln_interp.x
                size = diameter / scale
                calibrated = jnp.all(offset == 0) & within(size, axis[0], axis[-1])

                def star():
                    image = table.stellar_map(nm, jnp.clip(size, axis[0], axis[-1]))
                    return (*self._sample(image, nm, grid, pose), jnp.asarray(True))

                data, status, placed = jax.lax.cond(calibrated, star, points)
            missing = self.mark_source(placed, offset, diameter, grid, pose)
            return jnp.where(placed, data, 0.0), jnp.where(placed, status, missing)

        first = self.tables[0]
        axes = ("node",)
        if first.band_averaged or not self.band.width_nm:
            nm = first.grid.frame.reference_wavelength_nm
            data, status = read(first, nm)
            # Keep the runtime node check even for a values-only read.
            data = jnp.where(jnp.all(jnp.isfinite(nodes)), data, jnp.nan)
            axes = ()
        elif len(self.tables) == 1:
            data, status = jax.lax.map(lambda nm: read(first, nm), nodes)
        else:
            branches = tuple(
                lambda t=t: read(t, t.grid.frame.reference_wavelength_nm)
                for t in self.tables
            )

            def select(nm):
                return jax.lax.switch(jnp.argmin(jnp.abs(self._knots - nm)), branches)

            data, status = jax.lax.map(select, nodes)
        return Image(data, status, grid, axes, "density", self._cutoff)

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Render covered, fixed-scale blend rasters once for all nodes.

        A prepared blend operator groups shifts and retains signed ringing
        that the point reader clips. On the synthetic radial table a lone
        outer source differed by 1.24e-6 of peak. Check the error for each
        delivery or pass a plain Coronagraph to stream exact columns.
        Other samplings and incomplete operators also stream columns.
        """
        if self._omitted is None:
            return super().apply(light, nodes_nm, grid, wavefront, pose)
        nodes = self._nodes(nodes_nm, grid, wavefront)
        flux = as_float_leaf(light)
        table = self.tables[0]
        if flux.shape != (nodes.size, *self._cells.shape):
            raise ValueError("expected one light value per node and cell")
        total = jnp.sum(flux, axis=0)
        data, _ = table.operators[0].render(total, table.scene_grid)
        native = fraction_image(data, table.grid, (), Measure.density("grid"))
        nm = table.grid.frame.reference_wavelength_nm
        data, status = self._sample(native, nm, grid, pose)
        if self._omitted.size:

            def mark(words, xy):
                return words | self.mark_source(False, xy, None, grid, pose), None

            status, _ = jax.lax.scan(mark, status, self._omitted)
        valid = jnp.all(jnp.isfinite(nodes)) & jnp.all(jnp.isfinite(total))
        return Image(
            jnp.where(valid, data, jnp.nan), status, grid, (), "density", self._cutoff
        )
