"""A traced post-mask image shift on the table coronagraph reads.

Truth sources: the unshifted read of the same coronagraph (identity and
integer-pixel roll), a central finite difference (gradient), a Python loop
(vmap) and a trace counter (compile count). The source offset (``x_lod``) and
the shift are independent: the shift moves the finished image.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.grids import PixelGrid
from synthetic_yip import synthetic_coronagraph

WAVELENGTH_NM = 500.0
N = 24
MARGIN = 6


@pytest.fixture(scope="module")
def coro(tmp_path_factory):
    """A small analytic table coronagraph."""
    return synthetic_coronagraph(tmp_path_factory.mktemp("shift_yip"), n=N)


@pytest.fixture(scope="module")
def detector(coro):
    """A detector at the native pitch, one pixel = 0.5 lambda/D."""
    lod_arcsec = coro.frame.lod_to_arcsec(WAVELENGTH_NM)
    arcsec = PixelGrid.regular((N, N), 0.5 * lod_arcsec, "arcsec")
    return arcsec, arcsec.to_lod(WAVELENGTH_NM, coro.frame)


def _psf(coro, grid, shift, x_lod=1.0):
    result = coro.source_psfs(
        WAVELENGTH_NM, jnp.array([x_lod]), jnp.array([0.0]), grid=grid, **shift
    )
    return result.image.data[0]


def test_none_and_zero_shift_are_the_unshifted_read(coro, detector):
    """Fails if the keyword alters the read when None or zero.

    Truth: the call without the keyword; None is the same path (bitwise), a
    zero array reorders one addition, 8 ulp of the peak.
    """
    grid = detector[1]
    base = _psf(coro, grid, {})
    np.testing.assert_array_equal(_psf(coro, grid, {"shift_pix": None}), base)
    zero = _psf(coro, grid, {"shift_pix": jnp.zeros(2)})
    atol = 8 * np.finfo(base.dtype).eps * float(base.max())
    np.testing.assert_allclose(zero, base, rtol=0, atol=atol)
    star = coro.stellar_map(WAVELENGTH_NM, 0.0, grid=grid)
    np.testing.assert_array_equal(
        coro.stellar_map(WAVELENGTH_NM, 0.0, grid=grid, shift_pix=None).data,
        star.data,
    )


def test_shift_gradient_matches_central_difference(coro, detector):
    """Fails if the derivative with respect to the shift is wrong.

    Truth: central difference of the same scalar, step 1e-6 pixel;
    truncation error ~h^2 f''' is under 1e-8 relative for
    a 1.4 lambda/D wide PSF; tolerance 1e-5 relative.
    """
    _, grid = detector
    weights = jnp.asarray(np.random.default_rng(4).normal(size=(N, N)))

    def scalar(shift):
        return jnp.sum(weights * _psf(coro, grid, {"shift_pix": shift}))

    shift = jnp.array([0.4, -0.3])
    gradient = jax.grad(scalar)(shift)
    h = 1e-6
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(h)
        fd = (scalar(shift + step) - scalar(shift - step)) / (2 * h)
        np.testing.assert_allclose(gradient[axis], fd, rtol=1e-5)


def test_one_compile_and_vmap_equals_loop(coro, detector):
    """Fails if a new shift retraces, or a batch differs from the loop.

    Truth: a trace counter (three shifts, one trace) and the loop, 64 ulp of
    the peak for batched-matmul reordering.
    """
    grid = detector[1]
    traces = []

    @eqx.filter_jit
    def render(coro, shift):
        traces.append(1)
        return _psf(coro, grid, {"shift_pix": shift})

    shifts = jnp.array([[0.0, 0.0], [0.3, -0.2], [-1.5, 2.2]])
    loop = jnp.stack([render(coro, s) for s in shifts])
    assert len(traces) == 1
    batched = jax.vmap(lambda s: _psf(coro, grid, {"shift_pix": s}))(shifts)
    atol = 64 * np.finfo(loop.dtype).eps * float(loop.max())
    np.testing.assert_allclose(batched, loop, rtol=0, atol=atol)


def test_whole_pixel_shift_rolls_the_offset_source_toward_plus_x(coro, detector):
    """Fails on a wrong sign, wrong unit, or a shift that does not compose.

    The source sits at x_lod = 1 (two native pixels off axis), then the image
    is shifted by two columns and minus one row. Truth: np.roll of the
    unshifted read on the interior, tolerance 2e-12 of the peak in float64.
    The flux changes by under 1e-6 of itself (the table
    footprint clips the wings a whole pixel in). Sign anchor: the peak column
    rises by two.
    """
    _, grid = detector
    base = np.asarray(_psf(coro, grid, {}))
    shifted = np.asarray(_psf(coro, grid, {"shift_pix": jnp.array([2.0, -1.0])}))
    tol = 2e-12 * base.max()
    rolled = np.roll(base, (-1, 2), axis=(0, 1))
    inner = (slice(MARGIN, -MARGIN),) * 2
    np.testing.assert_allclose(shifted[inner], rolled[inner], rtol=0, atol=tol)
    assert abs(shifted.sum() - base.sum()) < 1e-6 * base.sum()
    peak_col = np.unravel_index(shifted.argmax(), shifted.shape)[1]
    assert peak_col == np.unravel_index(base.argmax(), base.shape)[1] + 2
    # The star is read on the same grid with the same shift.
    star = coro.stellar_map(WAVELENGTH_NM, 0.0, grid=grid)
    star_shifted = coro.stellar_map(
        WAVELENGTH_NM, 0.0, grid=grid, shift_pix=jnp.array([2.0, 0.0])
    )
    sky = coro.uniform_sky_map(WAVELENGTH_NM, grid=grid)
    sky_shifted = coro.uniform_sky_map(
        WAVELENGTH_NM, grid=grid, shift_pix=jnp.array([2.0, 0.0])
    )
    for plain, moved in ((star, star_shifted), (sky, sky_shifted)):
        reference = np.roll(np.asarray(plain.data), 2, axis=1)
        tol = 2e-12 * reference.max()
        np.testing.assert_allclose(
            np.asarray(moved.data)[inner], reference[inner], rtol=0, atol=tol
        )


def test_shift_needs_a_grid_and_a_pair(coro, detector):
    """Fails if a shift is accepted without a grid or with the wrong shape."""
    with pytest.raises(ValueError, match="needs a grid"):
        coro.stellar_map(WAVELENGTH_NM, 0.0, shift_pix=jnp.zeros(2))
    with pytest.raises(ValueError, match="needs a grid"):
        coro.source_psfs(
            WAVELENGTH_NM, jnp.array([1.0]), jnp.array([0.0]), shift_pix=jnp.zeros(2)
        )
    with pytest.raises(ValueError, match="shape"):
        coro.stellar_map(WAVELENGTH_NM, 0.0, grid=detector[1], shift_pix=jnp.zeros(3))
