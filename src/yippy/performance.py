"""YIP offset selection and stellar-product radial diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from hwoutils.precision import host_build, like
from optixstuff.grids import Image
from optixstuff.performance import (
    LEAKAGE_RULES,
    RING_RULE,
    SampledProfile,
    azimuthal_mean_profile,
    profile_radii,
)

from .logger import logger

if TYPE_CHECKING:
    from ._yip import _YIPData


def resolve_leakage_rule(leakage_rule, product_type):
    """Return the leakage rule to use, applying the default for the product.

    The rules are defined in ``optixstuff.performance.PerformanceCurves``.

    ``product_type`` is the off-axis backend type: ``"1d"`` for a rotationally
    symmetric product, anything else for a 2D product. ``None`` selects
    ``aperture_ring_mean`` for a 2D product and ``aperture_mean`` for a 1D one.
    ``azimuthal_ring_mean`` still works but is deprecated: the ring rule is its
    finite-aperture generalization (the two agree as the aperture shrinks to a
    point), so it is subsumed. It warns with ``DeprecationWarning``.

    Args:
        leakage_rule: Requested rule name, or None for the product default.
        product_type: Off-axis backend type, ``"1d"`` or another value for 2D.

    Returns:
        The rule name to use.
    """
    if leakage_rule is None:
        return "aperture_mean" if product_type == "1d" else RING_RULE
    if leakage_rule not in LEAKAGE_RULES:
        raise ValueError(
            f"unknown leakage_rule {leakage_rule!r}; expected one of {LEAKAGE_RULES}"
        )
    if leakage_rule == "azimuthal_ring_mean":
        warnings.warn(
            "leakage_rule 'azimuthal_ring_mean' is deprecated: it multiplies a "
            "point-sample ring mean by the aperture area and ignores the aperture "
            "extent; use 'aperture_ring_mean'",
            DeprecationWarning,
            stacklevel=3,
        )
    return leakage_rule


@dataclass
class _OffAxisPosition:
    """Data for a single off-axis PSF position along the performance axis.

    Attributes:
        separation: Absolute x offset in lambda/D.
        image: The native off-axis PSF.
        px: Nominal x position in the image, in pixels, including subpixel phase.
        py: Nominal y position in the image, in pixels, including subpixel phase.
    """

    separation: float  # |x| in lam/D
    image: Image  # the native off-axis PSF
    px: float  # nominal x position in the image, including subpixel phase
    py: float  # nominal y position in the image, including subpixel phase


def _iter_xaxis_positions(coro: _YIPData):
    """Yield :class:`_OffAxisPosition` for each valid x-offset (y ~= 0).

    Iterates over each valid x-offset position along the performance-curve
    axis. All native YIP offsets are included, even those where the nominal
    point-source location lies outside the image, because the truncation-ratio
    throughput remains meaningful as long as the translated PSF retains
    significant in-image power.
    """
    y_offsets = np.array(coro.offax.y_offsets)
    y_idx = int(np.argmin(np.abs(y_offsets)))
    y_lod_val = y_offsets[y_idx]

    if y_lod_val != 0:
        logger.warning(f"No PSF at y=0, using closest y offset: {y_lod_val:.3f} lam/D")

    for i, x_lod_val in enumerate(np.array(coro.offax.x_offsets)):
        if x_lod_val < 0:
            continue
        r = abs(x_lod_val)
        planet_image = coro.offax.get_psf_by_offset_idx(i, y_idx)
        if planet_image is None:
            continue
        px, py = host_build(
            lambda a, b: tuple(float(v) for v in coro.offax.grid.unit_to_pixel(a, b)),
            x_lod_val,
            y_lod_val,
            what="unit_to_pixel",
        )
        yield _OffAxisPosition(separation=r, image=planet_image, px=px, py=py)


def stellar_intensity_curves(
    backend, stellar_diameter_lod=0.0, *, interpolation="keys"
):
    """Measure a radial stellar ring mean in flux fraction per stellar pixel.

    This measurement is the ring mean of the stellar map, independent of an
    aperture rule's local leakage density. A traced diameter recomputes the
    profile from the interpolated map. A single supplied profile has no
    diameter dependence; otherwise out-of-range diameters yield NaN.
    The profile interpolates in linear intensity between sampled radii.
    The spatial reader is static under JIT; use ``eqx.filter_jit``.

    Args:
        backend: Backend that supplies the stellar map and its grid.
        stellar_diameter_lod: Stellar diameter in lambda/D; may be traced.
        interpolation: Radial profile interpolation, ``"keys"`` or ``"quintic"``.

    Returns:
        Ring-mean profile versus radius, in stellar flux fraction per pixel.
    """
    if interpolation not in ("keys", "quintic"):
        raise ValueError("interpolation must be 'keys' or 'quintic'")
    grid = backend.stellar_grid
    radii = profile_radii(grid.shape, (grid.center_y, grid.center_x))
    knots = backend._stellar_ln_interp.x
    # The profile's radii are a static host axis, in float64 at any precision.
    nodes = np.asarray(radii, dtype=np.float64) * grid.step
    diameter = like(stellar_diameter_lod, knots)
    valid = (diameter >= knots[0]) & (diameter <= knots[-1])
    # The profile returns NaN for invalid queries. Only ask the map for
    # supported diameters, including when the query itself is NaN.
    image = (
        backend.stellar_map(None, jnp.where(valid, diameter, knots[0]), grid=None)
        .integrated()
        .data
    )
    profile = azimuthal_mean_profile(
        image,
        (grid.center_y, grid.center_x),
        like(radii, image),
        interpolation=interpolation,
    )
    return SampledProfile(
        nodes,
        jnp.where(valid, profile, like(jnp.nan, profile)),
        quantity="stellar_ring_mean_per_pixel",
        frame=grid.frame,
        interpolation="linear",
    )
