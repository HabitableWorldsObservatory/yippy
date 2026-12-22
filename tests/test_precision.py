"""Check stored and evaluated dtypes and cache keys in float64."""

import jax.numpy as jnp
import numpy as np

from yippy._yip import _YIPData
from yippy.performance import stellar_intensity_curves


def test_datacube_cache_path_is_dtype_keyed(coro):
    """The datacube cache name records the float64 dtype, shape and source digest."""
    host = _YIPData(coro.package)
    p = host._datacube_cache_path
    assert p.name.startswith(f"psf_datacube_quarter_f64_{coro.grid.shape[0]}px_")
    assert p.suffix == ".npy"
    assert p.parent == host._cache_dir


def test_eqx_arrays_match_float64(eqx_coro, precision):
    """Stored arrays and forward evaluations use the float64 dtype."""
    assert np.dtype(eqx_coro.sky_trans.data.dtype) == precision, "sky_trans"
    assert (
        np.dtype(eqx_coro.stellar_map(None, 0.0, grid=None).data.dtype) == precision
    ), "stellar_intens"
    assert (
        np.dtype(eqx_coro.curves().evaluate("throughput", jnp.asarray(5.0)).dtype)
        == precision
    ), "throughput"
    if len(eqx_coro._stellar_ln_interp.x) > 1:
        out_2d = stellar_intensity_curves(
            eqx_coro, 1e-3, interpolation="keys"
        ).evaluate(jnp.asarray(5.0))
        assert np.dtype(out_2d.dtype) == precision, "core_mean_intensity_2d"
