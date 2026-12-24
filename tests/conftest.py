"""Shared fixtures for yippy tests."""

import importlib.util
import os

import pytest
from hypothesis import settings
from synthetic_yip import write_synthetic_yip

from yippy import fetch_yip, open_yip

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


@pytest.fixture(scope="session")
def synthetic_1d(tmp_path_factory):
    """A package with sources along one axis whose every number has a closed form."""
    return write_synthetic_yip(tmp_path_factory.mktemp("yips") / "synthetic_1d")


@pytest.fixture(scope="session")
def synthetic_2d(tmp_path_factory):
    """The same with sources over a quadrant."""
    folder = tmp_path_factory.mktemp("yips") / "synthetic_2d"
    return write_synthetic_yip(folder, kind="2dq")


@pytest.fixture(scope="session")
def table_1d(synthetic_1d):
    """The images of the package with sources along one axis."""
    return open_yip(synthetic_1d.path).prepare()


@pytest.fixture(scope="session")
def table_2d(synthetic_2d):
    """The images of the package with sources over a quadrant."""
    return open_yip(synthetic_2d.path).prepare()


@pytest.fixture(scope="session")
def shipped_table():
    """The images of the public AAVC package, or a skip that says why it is absent.

    A cold cache with no network is a missing referent, not a passing test. The default
    is a skip, so that a contributor without the data can run the rest; setting
    ``YIPPY_REQUIRE_REFERENCE_DATA=1`` turns it into a failure.
    """
    try:
        path = fetch_yip("eac1_aavc_2d")
    except Exception as exc:
        message = f"data-absent: eac1_aavc_2d is neither cached nor fetchable ({exc})"
        if os.environ.get("YIPPY_REQUIRE_REFERENCE_DATA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return open_yip(path).prepare()
