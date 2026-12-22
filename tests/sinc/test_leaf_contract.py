"""Admitted deliveries hold strong leaves; declarations stay float64 host tables."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import HostTable, check_tree
from hwoutils.precision import PrecisionError
from optixstuff.grids import Frame, PixelGrid
from sinc_fixture import write_delivery

import yippy.sinc as sc
from yippy.delivery.routing import route_interpolation
from yippy.sinc.evidence import Reason
from yippy.sinc.grid import CheckSet, MirrorCheckSet, Normalization, Reflection, _digest

from .helpers import delivery, make_reader


def test_admitted_delivery_holds_strong_leaves(tmp_path):
    """Fails if an admitted delivery keeps a NumPy, Python or mixed leaf.

    Truth source: the leaf rule of ``hwoutils.leaves.check_tree``, applied to
    every record of an admitted quadrant delivery with independent checks
    (products, reflection, grid, reader, backend, check sets) and to a full
    delivery read through the blend route. Exact: empty violation tuples.
    """
    write_delivery(tmp_path / "quadrant")
    _, backend, _ = route_interpolation(tmp_path / "quadrant", "sinc", None, None)
    write_delivery(tmp_path / "full", full=True)
    _, blended, _ = route_interpolation(tmp_path / "full", "auto", None, None)
    grid = backend.reader.grid
    data = delivery(quadrant=True)
    checks = CheckSet(
        np.array([[0.1, 0.2]]),
        np.ones((1, 8, 6), dtype=np.float32),
        jnp.zeros(1, dtype=jnp.int32),
        np.array([np.nan]),
        "provenance",
        "method",
        "target",
    )
    trees = (
        grid.products,
        grid.reflection,
        grid,
        backend.reader,
        backend,
        blended,
        data["mirror_checks"],
        checks,
    )
    for tree in trees:
        assert check_tree(tree) == (), type(tree).__name__
    assert blended.blend_nodes is not None and backend.training_nodes is None


def test_host_declarations_stay_float64():
    """Fails if a host declaration loses precision or a float32 table is admitted.

    Truth source: the contract that admission declarations are binary64 host
    values; a table built at float32 is refused by the same
    check that guards the declaration. Exact dtype identities.
    """
    norm = Normalization("incident_photon", [1.0], [np.nan], (), "units")
    assert isinstance(norm.photon_conversion, HostTable)
    assert norm.photon_conversion.dtype == np.float64
    assert jax.tree.leaves(norm) == []
    narrow = HostTable(np.array([500.0], dtype=np.float32))
    products = delivery()["products"]
    with pytest.raises(
        PrecisionError, match=r"Products\.sampling_min_nm must be float64, got float32"
    ):
        replace(products, sampling_min_nm=narrow)
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda v: Normalization("incident_photon", v, v, (), "u"))(jnp.ones(1))


def _fixed_records():
    """A synthetic delivery fixed in host values."""
    frame = Frame(500.0, 6.0, "circumscribed")
    pixels = PixelGrid((4, 4), 1.5, 1.5, np.eye(2) * 0.25, "lod", frame)
    products = sc.Products(
        pixels,
        Normalization("incident_photon", np.array([1.0]), np.array([np.nan]), (), "u"),
        "monochromatic",
        np.array([500.00001]),
        np.array([[500.00001, 500.00001]]),
        np.array([500.0]),
        np.array(np.nan),
        np.ones((1, 2)),
        jnp.ones(1, dtype=jnp.int32),
        ("support",),
        sc.Premises(
            jnp.ones(6, dtype=bool), jnp.ones(6, dtype=jnp.int32), ("truth",) * 6
        ),
        "optics",
        "mono",
        "synthetic",
    )
    reflection = Reflection(
        "two_axis_pixel_flip_v1",
        jnp.ones(2, dtype=bool),
        "declaration",
        "argument",
        jnp.array(1, dtype=jnp.int32),
        "checks",
        jnp.array([False]),
    )
    images = np.linspace(1.0, 2.0, 48, dtype=np.float32).reshape(3, 4, 4)
    signed = np.array([[-1, 1], [1, -1], [-1, -1]], dtype=np.int32)
    mirror = MirrorCheckSet(
        signed * 0.25, jnp.asarray(signed), images, jnp.zeros(3, jnp.int32), "mirror"
    )
    checks = CheckSet(
        np.array([[0.1, 0.2]]),
        images[:1],
        jnp.zeros(1, dtype=jnp.int32),
        np.array([np.nan]),
        "provenance",
        "method",
        "target",
    )
    return products, reflection, checks, mirror


def test_admission_identity_and_reasons_match_host_declarations():
    """Fails if the identity of the declarations or a refusal changes.

    Truth source: one SHA-256 hex digest of a delivery fixed in host values,
    pinned in this test, and the reason bits of a
    monochromatic product whose wavelength 500.00001 nm differs from the
    lower limit 500.0 nm only below float32 resolution (it would pass if the
    limits were narrowed). Exact comparisons.
    """
    products, reflection, checks, mirror = _fixed_records()
    assert _digest(products, reflection, checks, mirror) == (
        "3758129a40589e7d717e8fb9313d6dc142e61e240caa4a9cb789891584faf6cd"
    )
    data = delivery()
    conflict = replace(
        data["products"],
        wavelength_nm=np.array([500.00001]),
        limits_nm=np.array([[500.0, 500.00001]]),
        sampling_min_nm=np.array([500.0]),
    )
    admitted = sc.admit_grid(**data)
    refused = sc.admit_grid(**dict(data, products=conflict))
    assert int(admitted.reason_bits) == 0
    assert int(refused.reason_bits) == int(Reason.METADATA_CONFLICT)


def test_reader_traces_only_device_arrays_once():
    """Fails if a jitted read takes a NumPy input or retraces.

    Two readers built from equal deliveries share one compiled read. Exact.
    """
    first, second = (make_reader(delivery()) for _ in range(2))
    leaves = jax.tree.leaves(eqx.filter(first, eqx.is_array))
    assert leaves and all(isinstance(leaf, jax.Array) for leaf in leaves)
    query, product = jnp.zeros(2), jnp.int32(0)
    traces = []

    @eqx.filter_jit
    def read(reader, q, p):
        traces.append(None)
        return reader.read(q, p).intensity

    np.testing.assert_array_equal(
        read(first, query, product), read(second, query, product)
    )
    assert len(traces) == 1
