"""Shared fixtures for yippy tests."""

import importlib.util
import os
from functools import cache

import pytest
from hypothesis import settings
from optixstuff.apertures import HalfMaximum
from synthetic_yip import synthetic_coronagraph, write_synthetic_yip

from yippy import fetch_yip, open_yip
from yippy.datasets import yip_info

_EAC1 = "eac1_aavc_2d"

pytest_plugins = []
# Released hwoutils versions may not include the optional budget plugin yet.
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

# Drawn shapes are programs, so the quick tier draws the same examples every run: the
# unique-program count the CI gate compares must not move with the hypothesis seed.
settings.register_profile("quick", max_examples=25, deadline=None, derandomize=True)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))


requires_available_yip = pytest.mark.skipif(
    yip_info(_EAC1).release.endswith("PLACEHOLDER"),
    reason="YIP not yet fetchable: release tag is placeholder.",
)


@pytest.fixture(scope="session")
def coro():
    """Session-scoped real coronagraph loaded from yippy's pooch registry."""
    return _build_shipped_coro(_EAC1)


@pytest.fixture(scope="session")
def eqx_coro(coro):
    """Session-scoped Coronagraph built from the real coronagraph."""
    return coro


# ---------------------------------------------------------------------------
# Synthetic analytic packages
#
# These need no network and no cache: every quantity they contain has a closed
# form, so a test can compute the right answer from the package constants
# rather than from the reader it is testing. See ``tests/synthetic_yip.py``.
# ---------------------------------------------------------------------------


@cache
def _build_synthetic_1d(basetemp):
    return write_synthetic_yip(basetemp / "shared-yips" / "synthetic_1d")


@pytest.fixture(scope="session")
def synthetic_1d(tmp_path_factory):
    """A radially symmetric analytic package, written once per session."""
    return _build_synthetic_1d(tmp_path_factory.getbasetemp())


@cache
def _build_synthetic_2d(basetemp):
    return write_synthetic_yip(basetemp / "shared-yips" / "synthetic_2d", kind="2dq")


@pytest.fixture(scope="session")
def synthetic_2d(tmp_path_factory):
    """A quarterly symmetric analytic package, written once per session."""
    return _build_synthetic_2d(tmp_path_factory.getbasetemp())


@pytest.fixture(scope="session")
def synthetic_rings(tmp_path_factory):
    """A quarterly symmetric package on rings, with a rational throughput ramp."""
    from synthetic_yip import write_synthetic_yip

    return write_synthetic_yip(
        tmp_path_factory.mktemp("yip_rings") / "synthetic_rings",
        kind="2dq_rings",
        occulter_shape="rational",
        occulter_s0_lod=0.8,
    )


@pytest.fixture(scope="session")
def syn_coro_1d(tmp_path_factory):
    """Coronagraph over the radially symmetric analytic package."""
    return _build_syn_coro_1d(tmp_path_factory.getbasetemp())


@cache
def _build_syn_coro_1d(basetemp):
    return open_yip(_build_synthetic_1d(basetemp).path).prepare()


@pytest.fixture(scope="session")
def syn_coro_2d(tmp_path_factory):
    """Coronagraph over the quarterly symmetric analytic package."""
    return _build_syn_coro_2d(tmp_path_factory.getbasetemp())


@cache
def _build_syn_coro_2d(basetemp):
    return open_yip(_build_synthetic_2d(basetemp).path).prepare()


@cache
def _build_wide_coro(basetemp):
    package = write_synthetic_yip(
        basetemp / "shared-yips" / "wide",
        kind="2dq",
        npix=64,
        pixscale=0.25,
        max_offset_lod=24.0,
        offset_step_lod=1.0,
        psf_sigma_lod=2.0,
        occulter_floor=1.0,
    )
    return open_yip(package.path).prepare().with_scene_operator()


@pytest.fixture(scope="session")
def wide_coro(tmp_path_factory):
    """A package whose nodes reach three times the stamp half-width."""
    return _build_wide_coro(tmp_path_factory.getbasetemp())


@pytest.fixture(scope="session")
def syn_eqx_1d(syn_coro_1d):
    """The JAX-facing view of the radially symmetric analytic package.

    ``Coronagraph`` builds the host records. ``Coronagraph`` holds their
    JAX leaves for record evaluation and PSF synthesis inside ``jit``,
    ``vmap`` or ``grad``.
    """
    return syn_coro_1d


# A cold cache with no network is a missing referent, not a passing test. The
# default is to skip with a reason that names the cause, so that a contributor
# without the data can still run the physics suite; setting this flag turns
# every such skip into a failure, which is what the nightly and any run that
# claims the evidence should use. A cache that is present and disagrees with
# the contract fails either way.
REFERENCE_DATA_REQUIRED = os.environ.get("YIPPY_REQUIRE_REFERENCE_DATA") == "1"
SHIPPED_RATIO = 0.3


@cache
def _fetch_reference(name):
    return fetch_yip(name)


def _require_reference(name):
    try:
        _fetch_reference(name)
    except Exception as exc:
        message = f"data-absent: {name} is not cached and could not be fetched ({exc})"
        if REFERENCE_DATA_REQUIRED:
            pytest.fail(message)
        pytest.skip(message)


@cache
def _shipped_package(name):
    return open_yip(_fetch_reference(name))


@cache
def _build_shipped_coro(name):
    return _shipped_package(name).prepare()


@cache
def _build_shipped_trunc_coro():
    return _shipped_package(_EAC1).prepare(rules=(HalfMaximum(SHIPPED_RATIO),))


@cache
def _build_shipped_halfmax_coro():
    return _build_shipped_coro(_EAC1).with_rules((HalfMaximum(),))


@cache
def _build_eac1_x64():
    return _build_shipped_coro(_EAC1).with_scene_operator()


@pytest.fixture(scope="session")
def eac1_x64():
    """The shipped 2D package with its scene operator."""
    return _build_eac1_x64()


@pytest.fixture(scope="session")
def scene_coro(request):
    """The scene model selected by an indirect test parameter."""
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def shipped_coro():
    """The shipped AAVC package, or a skip that says why it is absent."""
    _require_reference(_EAC1)
    return _build_shipped_coro(_EAC1)


@pytest.fixture(scope="session")
def shipped_trunc_coro():
    """The shipped AAVC package at the shared truncation ratio."""
    _require_reference(_EAC1)
    return _build_shipped_trunc_coro()


@pytest.fixture(scope="session")
def shipped_halfmax_coro():
    """The shipped AAVC prepared at the default half-maximum threshold."""
    return _build_shipped_halfmax_coro()


@pytest.fixture(scope="session", params=["usort_offaxis_ovc", _EAC1])
def shipped(request):
    """A shipped package, or a skip that says why it is absent."""
    _require_reference(request.param)
    return _build_shipped_coro(request.param)


_failed_warmups = pytest.StashKey[set]()
_synthetic_builders = {
    "syn_coro_1d": _build_syn_coro_1d,
    "syn_coro_2d": _build_syn_coro_2d,
    "wide_coro": _build_wide_coro,
}


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    """Warm shared models needed by the next test."""
    # The budget charges fixture setup to its first user. Build shared models
    # before pytest or the budget plugin starts measuring the next test.
    fixture_names = getattr(item, "fixturenames", ())
    if "scene_coro" in fixture_names:
        fixture_names = (*fixture_names, item.callspec.params["scene_coro"])
    builders = {
        **{name: (build, ()) for name, build in _synthetic_builders.items()},
        "shipped_coro": (_build_shipped_coro, (_EAC1,)),
        "shipped_trunc_coro": (_build_shipped_trunc_coro, ()),
        "shipped_halfmax_coro": (_build_shipped_halfmax_coro, ()),
        "eac1_x64": (_build_eac1_x64, ()),
    }
    if "shipped" in fixture_names:
        builders["shipped"] = (_build_shipped_coro, (item.callspec.params["shipped"],))

    failed = item.config.stash.setdefault(_failed_warmups, set())
    for name in fixture_names:
        if name in builders and builders[name] not in failed:
            builder, args = builders[name]
            try:
                if name in _synthetic_builders:
                    args = (item.config._tmp_path_factory.getbasetemp(),)
                builder(*args)
            except Exception:
                # The fixture retries and owns the usual skip or error report.
                failed.add(builders[name])
    yield


@pytest.fixture(scope="session")
def cached_diameter_coro(tmp_path_factory):
    """One diameter-dependent analytic table, shared by the contract tests."""
    return synthetic_coronagraph(tmp_path_factory.mktemp("stellar_diameter_yip"))
