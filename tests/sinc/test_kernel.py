"""Independent exact-real stencil arithmetic and raw kernel checks."""

import math
import random
import sys
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from hwoutils.testing import precision_pair
from hypothesis import assume, given
from hypothesis import strategies as st
from jax.test_util import check_grads

from yippy.sinc.kernel import (
    KernelProfile,
    bump,
    exact_quotient_floor_v1,
    flush_subnormal,
    read_stencil,
    stencil,
    weights,
)


def truth(q, origin, h):
    if abs(q) < sys.float_info.min:
        q = math.copysign(0.0, q)
    return math.floor(Fraction(q - origin) / Fraction(h))


compiled_floor = eqx.filter_jit(exact_quotient_floor_v1)


@pytest.mark.float64_only(reason="Float64 floor boundaries and subnormal bit patterns")
def test_floor_edge_list():
    """Fails if reciprocal rounding changes cell ownership; integer truth is exact."""
    queries = []
    for k in range(-40, 41):
        x = k * 0.38
        queries.append(x)
        for direction in (-math.inf, math.inf):
            adjacent = x
            for _ in range(4):
                adjacent = math.nextafter(adjacent, direction)
                queries.append(adjacent)
    queries += [0.0, -0.0, 5e-324, -5e-324, 1e-310, -1e-310, 5.699999999999999]
    rng = random.Random(0)
    queries += [rng.uniform(-15, 15) for _ in range(20000)]
    values = jnp.asarray(queries)
    expected = [truth(q, 0.0, 0.38) for q in queries]
    for fn in (
        exact_quotient_floor_v1,
        compiled_floor,
        eqx.filter_jit(jax.vmap(exact_quotient_floor_v1, in_axes=(0, None, None))),
    ):
        np.testing.assert_array_equal(
            fn(values, jnp.array(0.0), jnp.array(0.38)), expected
        )


def test_flush_signed_zero(precision):
    """Only nonzero subnormals lose their tangent. Sign bits survive."""
    integer = np.int32 if precision == np.float32 else np.int64
    sign = np.iinfo(integer).min
    bits = jnp.array([1, sign + 1, 0, sign], dtype=integer)
    tiny = jax.lax.bitcast_convert_type(bits, precision)
    zeros, slope = jax.jvp(flush_subnormal, (tiny,), (jnp.ones_like(tiny),))
    np.testing.assert_array_equal(slope, [0, 0, 1, 1])
    np.testing.assert_array_equal(
        jax.lax.bitcast_convert_type(zeros, integer), [0, sign, 0, sign]
    )


def test_bump_edge_curvature(precision):
    """Check the last float32 interior point and a near-cut float64 point.

    Reference: differentiate sum(s**k / k!**2) / I0(12) twice in 72-digit
    arithmetic at s = 36 * (1 - (a/4)**2). Allow 32 ulps for normalization.
    """
    if precision == np.float32:
        offset, expected = 4 - 2**-22, 0.008311827709054447
    else:
        offset, expected = 4 - 1e-12, 0.00831181700796027
    curvature = jax.vmap(jax.grad(jax.grad(bump)), in_axes=(0, None, None))
    actual = curvature(jnp.array([offset, 4.0, 4.5]), 8, 12)
    np.testing.assert_array_max_ulp(actual[0], precision.type(expected), maxulp=32)
    np.testing.assert_array_equal(actual[1:], 0.0)


@pytest.mark.medium(reason="second-order forward and reverse stencil checks")
def test_stencil_at_signed_zero(precision):
    """Shift the origins to keep both axes on the same taps across zero."""
    origin = jnp.array([-0.25, -0.375])

    @eqx.filter_jit
    def central_weight(query):
        _, w = stencil(query, origin, jnp.ones(2))
        return w[0, 15] * w[1, 15]

    step, tol = (0.002, 0.001) if precision == np.float32 else (1e-4, 1e-6)
    check_grads(
        central_weight,
        (jnp.array([0.0, -0.0]),),
        order=2,
        modes=("fwd", "rev"),
        eps=step,
        rtol=tol,
        atol=tol,
    )


@given(
    q=st.floats(-100.0, 100.0, allow_subnormal=False),
    origin=st.floats(-10.0, 10.0, allow_subnormal=False),
    h=st.floats(0.05, 0.5, allow_subnormal=False),
)
def test_floor_fraction_property(q, origin, h, precision):
    """Compare exact-real floors of rounded data in the admitted origin range."""
    q, origin, h = map(precision.type, (q, origin, h))
    assume(origin == 0 or abs(origin) >= 1e-6)
    if abs(q) < np.finfo(precision).tiny:
        q = precision.type(math.copysign(0.0, q))
    expected = math.floor(Fraction(float(q - origin)) / Fraction(float(h)))
    args = tuple(jnp.asarray(v) for v in (q, origin, h))
    assert float(compiled_floor(*args)) == expected
    assert float(exact_quotient_floor_v1(*args)) == expected


@pytest.mark.float64_only(reason="Finite differences at a 1e-5 step")
def test_raw_kernel_and_gradient():
    """Fails on DC normalization, endpoint inclusion or inactive sqrt singularities.

    Floating-point tolerance 2e-7 checks an independent central derivative.
    """
    u = jnp.array([-17.0, -16.0, -3.2, 0.0, 0.35, 15.9, 16.0, 17.0])
    actual = weights(u)
    np.testing.assert_allclose(actual[3], 1.0, atol=0, rtol=4 * np.finfo(float).eps)
    np.testing.assert_array_equal(actual[jnp.array([0, 1, 6, 7])], jnp.zeros(4))
    derivative = jax.vmap(jax.grad(weights))(u)
    delta = 1e-5
    finite_difference = (weights(u + delta) - weights(u - delta)) / (2 * delta)
    # The hard cutoff has unequal one-sided derivatives at exactly +/-16.
    smooth = jnp.array([0, 2, 3, 4, 5, 7])
    np.testing.assert_allclose(
        derivative[smooth], finite_difference[smooth], atol=2e-7, rtol=2e-7
    )
    np.testing.assert_array_equal(derivative[jnp.array([0, 1, 6, 7])], jnp.zeros(4))
    taps = jnp.arange(-15, 17)
    assert abs(float(jnp.sum(weights(0.37 - taps))) - 1) > 1e-8


def test_host_origin_retains_the_local_phase(precision):
    """A shift below a large coordinate's float32 spacing still sets the taps.

    The host reference differences q and origin before division. Fourteen
    epsilon units cover phase arithmetic and the window and sinc factors
    against the independently evaluated float64 kernel.
    """
    query = np.array([1e6, 1e6])
    pitch = np.array([0.025, 0.025])
    origin = query - np.array([0.5125, 0.4875])
    phase = (query - origin) / pitch
    expected = np.floor(phase).astype(int)[:, None] + np.arange(-15, 17)
    arg = phase[:, None] - expected
    window = np.i0(12 * np.sqrt(np.maximum(0, 1 - (arg / 16) ** 2))) / np.i0(12)
    weights_ref = np.where(np.abs(arg) < 16, np.sinc(arg) * window, 0)
    stencil = eqx.filter_jit(
        lambda q: read_stencil(KernelProfile(), q, origin, pitch, (48, 48))
    )
    position = jnp.asarray(query)
    found = stencil(position)
    if precision == np.dtype("float64"):
        precision_pair(
            lambda q: stencil(q).weights, (position,), bound=14 * eps(np.float32)
        )
    np.testing.assert_array_equal(found.nodes, expected)
    np.testing.assert_allclose(
        found.weights, weights_ref, rtol=0, atol=14 * eps(precision)
    )


def test_stencil_matches_host_subtraction_at_a_zero_crossing():
    """Both lanes use the binary64 rounding boundary for the same queries."""
    origin = np.array([-5.0, -5.0])
    spacing = np.array([0.25, 0.25])
    queries = np.array([[-(2.0**-55), -(2.0**-48)], [0.0, 2.0**-55]])
    expected = np.floor((queries - origin) / spacing).astype(np.int32) - 15
    start = jax.jit(
        jax.vmap(
            lambda q: read_stencil(KernelProfile(), q, origin, spacing, (41, 41)).nodes[
                :, 0
            ]
        )
    )
    np.testing.assert_array_equal(start(jnp.asarray(queries)), expected)


def test_runtime_switch_uses_shared_coordinate_grid(precision):
    """Both traces select the boundary tap while the host resolves its neighbor."""
    origin, pitch = np.zeros(2), np.full(2, 0.25)
    query = np.array([np.nextafter(5.0, -np.inf), 5.0])

    def select(q):
        return read_stencil(KernelProfile(), q, origin, pitch, (48, 48)).nodes[:, 0]

    np.testing.assert_array_equal(select(query), [4, 5])
    for runtime in (select, jax.jit(select)):
        np.testing.assert_array_equal(
            runtime(jnp.asarray(query, dtype=precision)), [5, 5]
        )


@pytest.mark.medium(reason="both AD modes across a tap switch")
def test_reader_at_cell_edge(quadrant_reader, precision):
    """Follow a common tap across a raw switch, excluding the moving cutoff."""

    @eqx.filter_jit
    def adjacent_weight(query):
        result = quadrant_reader.stencil(query)
        return jnp.sum(jnp.where(result.nodes == 1, result.weights, 0.0))

    step, tol = (0.0005, 0.002) if precision == np.float32 else (1e-5, 1e-6)
    check_grads(
        adjacent_weight,
        (jnp.array([-0.0, 0.0]),),
        order=2,
        modes=("fwd", "rev"),
        eps=step,
        rtol=tol,
        atol=tol,
    )


@pytest.mark.medium(reason="joint bump offset and shape curvature")
def test_bump_gradients(precision):
    """A smooth interior point exercises beta as well as the offset."""
    step, tol = (0.003, 0.001) if precision == np.float32 else (1e-4, 1e-6)
    check_grads(
        lambda x, beta: bump(x, 8, beta),
        (jnp.array(0.75), jnp.array(12.0)),
        order=2,
        modes=("fwd", "rev"),
        eps=step,
        rtol=tol,
        atol=tol,
    )
