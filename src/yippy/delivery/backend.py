"""Dynamic fixed-product backend for versioned intensity deliveries."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_bulk_leaf, as_float_leaf, is_traced
from hwoutils.precision import float_dtype, like
from optixstuff.grids import Image, Measure, PixelGrid
from sinchole.evidence import Reason
from sinchole.geometry import array_namespace
from sinchole.reader import require_read

from .._blend import OffsetBlend
from .._jax_funcs import synthesize_psf
from .._layout import LayoutKind
from ..interpolation import InterpolationRead, blend_read

# Construction/query fallbacks allowed for declared complete full rectangles.
_FALLBACK_MASK = int(
    Reason.LAYOUT_UNSUPPORTED
    | Reason.METADATA_MISSING
    | Reason.NORMALIZATION_UNSUPPORTED
    | Reason.FRAME_UNSUPPORTED
    | Reason.UNKNOWN_BANDWIDTH
    | Reason.NYQUIST_FAIL
    | Reason.KERNEL_MARGIN_FAIL
    | Reason.INCOMPLETE_STENCIL
    | Reason.OUTSIDE_DOMAIN
    | Reason.SYMMETRY_UNSUPPORTED
    | Reason.MEMORY_LIMIT
)


class DeliveryBackend(eqx.Module):
    """Own the optional sinc reader and signed full-grid blend arrays dynamically.

    Quadrant products never create a blend representation. For these products,
    auto refusal returns statuses/NaNs because midpoint-aware blend is unavailable.

    Attributes:
        reader: The sinc reader, or None when only blend reads are used.
        blend_nodes: Signed full-grid stored PSFs [node, y, x] for blend reads, or None.
        blend_offsets: Source offsets of ``blend_nodes`` [node, 2] in lambda0/D, or
            None.
        blend: The images around a source and their weights, for blend reads, or None.
        conversion: Factor that turns stored intensity into photon fractions per pixel.
        measure: Measure of the stored samples.
        grid: Native detector pixel grid.
        psf_shape: Detector array shape (ny, nx) of one stored PSF.
        requested: Interpolation mode that was requested, such as ``"sinc"`` or
            ``"auto"``.
        fallback_reasons: Bit mask of the reasons that sent the product to the blend
            route.
    """

    reader: Any
    blend_nodes: jax.Array | None = eqx.field(converter=as_bulk_leaf)
    blend_offsets: jax.Array | None
    blend: OffsetBlend | None
    conversion: float = eqx.field(static=True)
    measure: Measure = eqx.field(static=True)
    grid: PixelGrid
    psf_shape: tuple[int, int] = eqx.field(static=True)
    requested: str = eqx.field(static=True)
    fallback_reasons: int = eqx.field(static=True)

    def __init__(self, delivery, reader, requested, fallback_reasons=0):
        """Bind one selected native plane and its photon-unit conversion.

        Args:
            delivery: Validated delivery whose selected plane is bound.
            reader: Sinc reader built from the delivery, or None for blend-only reads.
            requested: Interpolation mode that was requested, such as ``"sinc"``,
                ``"blend"`` or ``"auto"``.
            fallback_reasons: Bit mask of the reasons that sent the product to the blend
                route; 0 when none.
        """
        self.reader = reader
        full = delivery.manifest["layout"] == "full_rectangle" and (
            reader is None or requested == "auto"
        )
        self.blend_nodes = as_bulk_leaf(delivery.nodes) if full else None
        self.blend_offsets = as_float_leaf(delivery.offsets) if full else None
        # In proportion to the distance: the shares of these images are not measured.
        self.blend = OffsetBlend(self.blend_offsets, LayoutKind.FULL) if full else None
        self.conversion = delivery.conversion
        self.measure = delivery.measure
        self.grid = delivery.grid
        self.psf_shape = tuple(delivery.manifest["detector_shape_yx"])
        self.requested = requested
        self.fallback_reasons = fallback_reasons

    def _blend_image(self, query):
        return synthesize_psf(
            *query,
            self.grid.step,
            self.blend_nodes,
            like(self.blend_offsets, query),
            LayoutKind.FULL,
            self.blend,
        ) * like(self.conversion, query)

    def create_psf_with_info(self, x_lod, y_lod):
        """Read a fixed product and return photon-unit image and diagnostics.

        Args:
            x_lod: Source x position in lambda0/D.
            y_lod: Source y position in lambda0/D.

        Returns:
            The interpolation read: the photon-unit image with its acceptance, status
            and reasons.
        """
        xp = array_namespace(x_lod, y_lod)
        query = xp.stack((x_lod, y_lod), axis=-1)
        if query.shape != (2,):
            raise ValueError("Coordinates must be scalars")
        prepared = None
        if self.reader is not None:
            self.reader.memory.check(self.reader.memory_estimate(1))
            prepared = self.reader.prepare(query)
        return self._read_query(jnp.asarray(query, dtype=float_dtype()), prepared)

    @eqx.filter_jit
    def _read_query(self, query, prepared):
        finite = jnp.all(jnp.isfinite(query)) if prepared is None else prepared.finite
        if self.reader is None:
            safe = jnp.where(finite, query, jnp.zeros_like(query))
            return blend_read(
                self._blend_image(safe),
                finite,
                self.fallback_reasons,
                fallback=self.requested == "auto",
            )
        result = self.reader.read_prepared(prepared, jnp.int32(0))
        factor = like(self.conversion, result.intensity)
        converted = InterpolationRead(
            result.intensity * factor,
            result.accepted,
            result.accepted,
            result.status,
            result.reason_bits,
            result.empirical_max_abs * factor,
            jnp.int32(1),
        )
        if self.requested == "auto" and self.blend_nodes is not None:
            bits = converted.reason_bits
            eligible = (
                finite
                & ~converted.accepted
                & (
                    (
                        bits
                        & jnp.uint32(
                            ~(
                                _FALLBACK_MASK
                                | int(Reason.BOUND_UNKNOWN | Reason.EMPIRICAL_ONLY)
                            )
                            & 0xFFFFFFFF
                        )
                    )
                    == 0
                )
            )

            def fallback():
                fallback_result = blend_read(
                    self._blend_image(jnp.where(finite, query, jnp.zeros_like(query))),
                    finite,
                    fallback=True,
                )
                # Keep the original refusal reasons.
                return eqx.tree_at(
                    lambda r: (
                        r.intensity,
                        r.accepted,
                        r.status,
                        r.reason_bits,
                        r.selected_backend,
                        r.empirical_max_abs,
                    ),
                    converted,
                    (
                        fallback_result.intensity,
                        fallback_result.accepted,
                        fallback_result.status,
                        bits | jnp.uint32(Reason.FALLBACK_USED),
                        jnp.int32(0),
                        like(jnp.nan, result.intensity),
                    ),
                )

            return jax.lax.cond(eligible, fallback, lambda: converted)
        return converted

    def create_psfs_with_info(self, x_lod, y_lod):
        """Read equal-length coordinate vectors with serial bounded scratch.

        Args:
            x_lod: Source x positions in lambda0/D, a vector of length N.
            y_lod: Source y positions in lambda0/D, a vector of the same length.

        Returns:
            The interpolation reads of the N sources, stacked on a leading axis of
            length N.
        """
        xp = array_namespace(x_lod, y_lod)
        x, y = xp.asarray(x_lod), xp.asarray(y_lod)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError("Coordinates must be equal-length vectors")
        if self.reader is not None:
            estimates = self.reader.memory_estimate(x.size)
            estimates["output"] += x.size * 4
            estimates["total"] += x.size * 4
            self.reader.memory.check(estimates)
        if not x.size:
            shape = eqx.filter_eval_shape(self.create_psf_with_info, 0.0, 0.0)
            return jax.tree.map(lambda a: jnp.empty((0, *a.shape), a.dtype), shape)
        queries = xp.stack((x, y), axis=-1)
        prepared = None if self.reader is None else self.reader.prepare(queries)
        return jax.lax.map(
            lambda pair: self._read_query(*pair),
            (jnp.asarray(queries, dtype=float_dtype()), prepared),
        )

    def create_psf(self, x_lod, y_lod) -> Image:
        """Return photon fractions, raising eagerly on a refused query.

        Args:
            x_lod: Source x position in lambda0/D.
            y_lod: Source y position in lambda0/D.

        Returns:
            The PSF image of the source in photon fractions on the native detector grid.
        """
        result = self.create_psf_with_info(x_lod, y_lod)
        if self.reader is not None and not is_traced(result.accepted):
            require_read(result)
        cells = self.measure == Measure.integral()
        image = Image(
            result.intensity,
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="nearest" if cells else "band_limited",
        )
        return image if cells else image.density("grid")
