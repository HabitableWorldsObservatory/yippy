"""Fixtures for the sinc tests."""

import gc

import jax
import pytest


@pytest.fixture(scope="module", autouse=True)
def clear_jax_caches():
    """Release compiled programs after each sinc test module."""
    yield
    jax.clear_caches()
    gc.collect()
