"""Optional interpolation configuration and photon-unit read diagnostics."""

from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.precision import like
from sinchole import Domain, MemoryBudget
from sinchole.evidence import Reason, Status


@dataclass(frozen=True)
class SincOptions:
    """Select a fixed product and optional sinc construction controls.

    Attributes:
        product_id: Manifest plane ID. For multiple planes select one with
            ``open_yip(path, product_id=...)``. For an open package this field
            may only repeat the selected ID. For direct routing it selects the plane.
        domain: Optional permission restriction in reference lambda/D.
        memory: Explicit MemoryBudget. None uses array-size estimates
            for admission, one query chunk, 256-pixel tiles and 1024 outputs.
            Compiler workspace and caller-owned arrays are outside this budget.
        taps: Optional prefilter tap count (5..10); None lets the sinc package select.
    """

    product_id: str | None = None
    domain: Domain | None = None
    memory: MemoryBudget | None = None
    taps: int | None = None


@dataclass(frozen=True)
class InterpolationInfo:
    """Immutable construction routing and provenance, without image storage.

    Attributes:
        requested: Interpolation mode the caller asked for.
        effective: Interpolation mode actually used.
        reasons: Reasons the effective mode differs from the requested one.
        manifest_sha256: SHA-256 of the sinc manifest, empty when none applies.
        product_id: Manifest plane ID in use, empty when none applies.
        yippy_version: yippy version that built the routing.
        kernel_profile: Name of the sinc kernel profile.
        receipt_id: Identifier of the sinc construction receipt.
        receipt: The construction receipt object, or None.
        manifest_json: Serialized sinc manifest.
        options_json: Serialized interpolation options.
    """

    requested: str
    effective: str
    reasons: tuple[str, ...] = ()
    manifest_sha256: str = ""
    product_id: str = ""
    yippy_version: str = ""
    kernel_profile: str = ""
    receipt_id: str = ""
    receipt: Any = None
    manifest_json: str = ""
    options_json: str = ""


class InterpolationRead(eqx.Module):
    """Scalar or batch image read in incident photon fractions per pixel.

    Status and reason bits follow the version-one sinc enums. selected_backend
    is 0 for blend and 1 for sinc. No read has an error bound.

    Attributes:
        intensity: Image read in incident photon fractions per pixel.
        accepted: Whether the read was accepted.
        sampling_ok: Whether the sampling condition held.
        status: Status code from the sinc ``Status`` enum.
        reason_bits: Bit set of ``Reason`` flags.
        empirical_max_abs: Empirical maximum absolute error, NaN when not measured.
        selected_backend: 0 for blend, 1 for sinc.
    """

    intensity: jax.Array
    accepted: jax.Array
    sampling_ok: jax.Array
    status: jax.Array
    reason_bits: jax.Array
    empirical_max_abs: jax.Array
    selected_backend: jax.Array


def blend_read(image, finite, reasons=0, *, fallback=False):
    """Attach read diagnostics to a blended image.

    Args:
        image: Image read in incident photon fractions per pixel.
        finite: Whether the query position was finite.
        reasons: Initial reason bits.
        fallback: Whether a fallback path produced the image.

    Returns:
        Read with the image set to NaN where invalid.
    """
    valid = finite & jnp.all(jnp.isfinite(image))
    # Version-one sinc reason bits: NONFINITE_QUERY and FALLBACK_USED.
    bits = jnp.asarray(reasons, jnp.uint32)
    bits = bits | jnp.where(
        valid & fallback, jnp.uint32(Reason.FALLBACK_USED), jnp.uint32(0)
    )
    bits = bits | jnp.where(finite, jnp.uint32(0), jnp.uint32(Reason.NONFINITE_QUERY))
    return InterpolationRead(
        jnp.where(valid, image, like(jnp.nan, image)),
        valid,
        jnp.asarray(False),
        jnp.where(valid, jnp.int32(Status.FALLBACK), jnp.int32(Status.REFUSED)),
        bits,
        like(jnp.nan, image),
        jnp.int32(0),
    )
