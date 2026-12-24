"""Construction-time selection of the optional sampled-intensity backend."""

import json
from dataclasses import replace

from sinchole.evidence import (
    Admission,
    AdmissionRefused,
    MemoryLimit,
    Reason,
    Receipt,
    reason_names,
)
from sinchole.reader import make_reader

from yippy._version import __version__

from ..interpolation import InterpolationInfo, SincOptions
from .backend import _FALLBACK_MASK, DeliveryBackend
from .format import (
    admit_delivery,
    campaign_sampling_failed,
    delivery_memory,
    delivery_profile,
    detect_delivery,
    load_delivery,
)


def route_interpolation(path, requested, options=None, *, package=None):
    """Select and validate the off-axis route before the images are read.

    Args:
        path: Package directory.
        requested: Requested mode: ``"blend"``, ``"auto"`` or ``"sinc"``.
        options: SincOptions of the request; None uses the defaults.
        package: Open package supplying the manifest and arrays; None reads them from
            ``path``.

    Returns:
        Tuple of the validated delivery (None for a legacy package), the delivery
        backend (None for a legacy package) and the routing information.
    """
    if requested not in ("blend", "auto", "sinc"):
        raise ValueError("interpolation must be 'blend', 'auto', or 'sinc'")
    is_blend = requested == "blend"
    if options is None:
        options = SincOptions()
    if not isinstance(options, SincOptions):
        raise TypeError("sinc_options must be SincOptions")
    manifest = package._manifest if package else detect_delivery(path)
    if package and package.product_id is not None:
        if options.product_id not in (None, package.product_id):
            raise ValueError("sinc_options.product_id differs from the open package")
        if len(manifest["planes"]) > 1:
            options = replace(options, product_id=package.product_id)
    if manifest is not None and is_blend and manifest["layout"] == "quadrant_rectangle":
        raise ValueError(
            "blend is unavailable for a quadrant delivery: "
            "no midpoint-aware blend representation exists"
        )
    if manifest is None and is_blend:
        return None, None, InterpolationInfo(requested, "blend")
    canonical_options = _options_identity(options)
    # Complete all file, declaration and integrity checks before any route gate.
    delivery = None
    if manifest is not None:
        delivery = load_delivery(path, manifest, options, package=package)
        if campaign_sampling_failed(delivery):
            raise ValueError(
                "Failed campaign sampling claim must be removed by a revised manifest"
            )
    if manifest is None:
        if requested == "sinc":
            raise ValueError(
                "sinc requires a versioned sinc-delivery.json; "
                "unmarked legacy packages are unsupported"
            )
        return (
            None,
            None,
            InterpolationInfo(
                requested,
                "blend",
                ("LAYOUT_UNSUPPORTED",),
                options_json=canonical_options,
            ),
        )
    base = dict(
        manifest_sha256=delivery.manifest_sha256,
        product_id=delivery.plane["id"],
        manifest_json=json.dumps(manifest, sort_keys=True),
        options_json=canonical_options,
    )
    if not is_blend:
        base.update(
            yippy_version=__version__,
            kernel_profile=delivery_profile(delivery, options).identity,
        )

    def blend_result(reasons=(), bits=0):
        if manifest["layout"] == "quadrant_rectangle":
            raise ValueError("Quadrant deliveries cannot fall back to blend")
        return (
            delivery,
            DeliveryBackend(delivery, None, requested, bits),
            InterpolationInfo(requested, "blend", reasons, **base),
        )

    if is_blend:
        return blend_result()
    if delivery.missing_metadata:
        if requested != "auto" or manifest["layout"] == "quadrant_rectangle":
            raise AdmissionRefused(
                Admission(None, Receipt(), int(Reason.METADATA_MISSING))
            )
        return blend_result(("METADATA_MISSING",), int(Reason.METADATA_MISSING))
    try:
        delivery_memory(
            delivery,
            options.memory,
            profile=delivery_profile(delivery, options),
        )
    except MemoryLimit:
        if requested != "auto" or manifest["layout"] == "quadrant_rectangle":
            raise
        return blend_result(("MEMORY_LIMIT",), int(Reason.MEMORY_LIMIT))
    admission, domain, memory = admit_delivery(delivery, options)
    base.update(receipt_id=admission.receipt.identity, receipt=admission.receipt)
    if not admission.admitted:
        if (
            requested != "auto"
            or manifest["layout"] == "quadrant_rectangle"
            or admission.reason_bits & ~_FALLBACK_MASK
        ):
            admission.require()
        return blend_result(reason_names(admission.reason_bits), admission.reason_bits)
    reader = make_reader(
        admission.require(),
        domain,
        profile=delivery_profile(delivery, options),
        memory=memory,
    )
    return (
        delivery,
        DeliveryBackend(delivery, reader, requested),
        InterpolationInfo(requested, "sinc", **base),
    )


def _options_identity(options):
    """Canonicalize every requested option even when admission cannot run."""
    domain = options.domain
    identity = {
        "product_id": options.product_id,
        "taps": options.taps,
        "domain": None
        if domain is None
        else (
            domain.kind,
            domain.boundary,
            domain.limits_xy_lod.tolist(),
            domain.radii_lod.tolist(),
        ),
        "memory": None
        if options.memory is None
        else tuple(
            int(getattr(options.memory, "max_" + key + "_bytes"))
            for key in ("resident", "output", "scratch", "total")
        ),
    }
    return json.dumps(identity, sort_keys=True)
