"""JAX functions for image processing operations."""

import jax.numpy as jnp
from hwoutils.precision import like
from jax import lax


def _safe_hypot(x, y):
    """Return ``sqrt(x**2 + y**2)`` with a finite derivative at the origin.

    The value is unchanged; at the origin the radius has a cusp and the
    derivative is taken as zero instead of NaN.
    """
    r2 = x**2 + y**2
    positive = r2 > 0
    safe_radius = jnp.sqrt(jnp.where(positive, r2, like(1, r2)))
    return jnp.where(positive, safe_radius, like(0, r2))


def clamp_to_radius(x, y, radius):
    """Scale ``(x, y)`` toward the origin so it lies within ``radius``.

    The direction is kept and a point already inside is returned unchanged. A
    read beyond its tabulated positions then lands on the outermost ring,
    where the read and its derivative are finite, instead of extrapolating.
    The caller zeroes the result for a source outside; the gradient of the
    clamped read is finite, so the zero is an exact zero gradient.

    Args:
        x: X coordinate, in the unit of ``radius``.
        y: Y coordinate, in the unit of ``radius``.
        radius: Largest allowed distance from the origin.

    Returns:
        A tuple ``(x, y)`` of the scaled coordinates, each with the shape of
        the input.
    """
    r = _safe_hypot(x, y)
    outside = r > radius
    one = like(1, r)
    scale = jnp.where(outside, radius / jnp.where(outside, r, one), one)
    return x * scale, y * scale


def convert_xy_1D(x, y):
    """Converts x and y to 1D coordinates.

    Args:
        x: X coordinate.
        y: Y coordinate, in the unit of ``x``.

    Returns:
        A tuple ``(radius, 0)``: the radial separation of (x, y) with a finite
        derivative at the origin, and a zero y coordinate.
    """
    return _safe_hypot(x, y), 0


def convert_xy_2DQ(x, y):
    """Converts x and y to 2D quarter symmetric coordinates.

    Args:
        x: X coordinate.
        y: Y coordinate.

    Returns:
        A tuple ``(abs(x), abs(y))``, the coordinates folded into the first
        quadrant.
    """
    # Not abs, which has no slope on an axis.
    return jnp.where(x < 0, -x, x), jnp.where(y < 0, -y, y)


def blend_pad(n_pixels):
    """Zero padding per side to limit periodic ringing in fractional shifts.

    The translated window mask excludes every periodic copy of an integer
    shift. For a fractional shift, the Fourier interpolation tails of those
    copies reach inside the window. In 256-pixel EAC1 reads with a bright
    truncated wing, reducing the pad from 384 to 372 changed a pixel by
    3.78e-5 of the read peak. Every smaller even FFT size with prime factors
    2, 3 and 5 also exceeded 1e-6 of the peak relative to the 384-pixel pad.

    Args:
        n_pixels: Number of pixels along one axis of the PSF.

    Returns:
        Pixels per side, rounded up. Symmetric padding preserves the parity
        of the stored length.
    """
    return (3 * n_pixels + 1) // 2


# Shifts within this many pixels of a half-pixel boundary round up to the next
# whole pixel, so a read and the scene operator split a shift the same way.
_FRACTION_TOL = 1e-5


def _whole_pixel_shift(shift):
    """Whole-pixel part of a translation in pixels, leaving at most half a pixel.

    Floor division keeps this valid for NumPy arrays on the host and traced
    JAX arrays alike, so the point reader and the scene operator place a
    stored PSF window at the same whole-pixel offset.
    """
    return (shift + 0.5 + _FRACTION_TOL) // 1


def _blend_windows(spec, weights, shift_x, shift_y, n_pad, shape):
    """Weighted sum of shifted neighbors, each zero outside its stored window.

    A stored PSF carries no data beyond its array, so each translated neighbor
    contributes only inside its stored window moved by the whole-pixel part of
    its shift. Each neighbor is inverse transformed on its own: summing the
    spectra first would leave the Fourier ringing of every truncated PSF in
    pixels its window does not reach.

    Args:
        spec: Shifted neighbor spectra [K, H_pad, W_pad // 2 + 1], FFT along y
            and real FFT along x.
        weights: Blend weight of each neighbor [K].
        shift_x: Shift of each neighbor along x, in pixels [K].
        shift_y: Shift of each neighbor along y, in pixels [K].
        n_pad: Zero padding added to each side of both axes, in pixels.
        shape: Detector shape (H, W) of one stored PSF.

    Returns:
        The blended image on the stored PSF grid, shape (H, W).
    """
    h, w = shape
    w_pad = w + 2 * n_pad
    # Rows are cut before the x transform: each row's inverse is independent.
    planes = jnp.fft.ifft(spec, axis=1)[:, n_pad : n_pad + h, :]
    planes = jnp.fft.irfft(planes, n=w_pad, axis=2)[:, :, n_pad : n_pad + w]
    rows = (
        jnp.arange(h, dtype=shift_y.dtype)[None, :, None]
        - _whole_pixel_shift(shift_y)[:, None, None]
    )
    cols = (
        jnp.arange(w, dtype=shift_x.dtype)[None, None, :]
        - _whole_pixel_shift(shift_x)[:, None, None]
    )
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    return jnp.sum(
        jnp.where(inside, planes, like(0, planes)) * weights[:, None, None], axis=0
    )


def read_plan(
    x, y, pixel_scale_lod, offsets, x_symmetric, y_symmetric, input_type, blend
):
    """Return the nodes, weights and pixel shifts of one read.

    A PSF read is the weighted sum of the nodes, each translated by its shift in the
    canonical quadrant, then reflected for negative coordinates when the response is
    symmetric. It is continuous in position and reproduces a node at the node. Beyond
    the first or last ring the nearest ring is used alone.

    Args:
        x: X position of the source, in the same unit as ``offsets``.
        y: Y position of the source, in the same unit as ``offsets``.
        pixel_scale_lod: Pixel scale in lambda/D per pixel.
        offsets: Positions (x, y) of the nodes, shape (N, 2).
        x_symmetric: Whether the response is symmetric about x=0.
        y_symmetric: Whether the response is symmetric about y=0.
        input_type: Layout of the tabulated offsets: "2dq" folds the query
            into the first quadrant, "1d" uses its radial separation, and any
            other value uses (x, y) unchanged.
        blend: ``OffsetBlend`` of the table, which picks the nodes and weighs them.

    Returns:
        A tuple ``(indices, weights, shift_x, shift_y)``, each with one entry per node:
        two for "1d" and four otherwise.
    """
    if input_type == "2dq":
        _x, _y = convert_xy_2DQ(x, y)
    elif input_type == "1d":
        _x, _y = convert_xy_1D(x, y)
    else:
        _x, _y = x, y
    # The radius is a square root that vanishes at the origin, so it goes
    # through _safe_hypot to keep the gradient finite there.
    r_q = _safe_hypot(_x, _y)
    theta_q = jnp.arctan2(_y, jnp.where(r_q == 0, like(1, _x), _x))
    inds, weights = blend(r_q, theta_q)

    # Interpolate in the canonical quadrant, then reflect the finished image.
    # Reflecting before a fractional FFT shift can disagree at the Nyquist
    # boundary; post-interpolation reflection makes quarter storage exact.
    query_x = jnp.where(x < 0, -x, x) if x_symmetric else x
    query_y = jnp.where(y < 0, -y, y) if y_symmetric else y
    shift_x = (query_x - offsets[inds, 0]) / pixel_scale_lod
    shift_y = (query_y - offsets[inds, 1]) / pixel_scale_lod
    return inds, weights, shift_x, shift_y


def synthesize_psf(
    x,
    y,
    pixel_scale_lod,
    flat_psfs,
    offsets,
    kx,
    ky,
    n_pad,
    x_symmetric,
    y_symmetric,
    input_type,
    blend,
):
    """Synthesize a PSF from the stored ones around a position.

    See ``read_plan`` for the nodes and weights. Each contributes only
    inside its stored window translated by the whole-pixel part of its shift;
    beyond it the table has no data. The result is a PSF, not a
    flux-normalized image.

    For 1D input the nodes are the tabulated PSFs along +x at the radial
    separation of (x, y). They are mirrored for x < 0 or y < 0 and translated,
    but not rotated to the position angle: rotation would also rotate the
    pupil's diffraction structure, which is fixed on the detector.

    Args:
        x: X position of the source, in the same unit as ``offsets``.
        y: Y position of the source, in the same unit as ``offsets``.
        pixel_scale_lod: Pixel scale in lambda/D per pixel.
        flat_psfs: Tabulated PSFs, shape (N_psfs, H, W).
        offsets: Positions (x, y) of the sources of the PSFs, shape (N_psfs, 2).
        kx: FFT frequencies along x for the padded real FFT.
        ky: FFT frequencies along y for the padded FFT.
        n_pad: Zero padding added to each side of both axes, in pixels.
        x_symmetric: Whether the response is symmetric about x=0.
        y_symmetric: Whether the response is symmetric about y=0.
        input_type: Layout of the tabulated offsets ("1d", "2dq" or other),
            as in ``read_plan``.
        blend: ``OffsetBlend`` of the table.

    Returns:
        The synthesized PSF at (x, y), shape (H, W), clipped to be
        non-negative.
    """
    inds, weights, shift_x, shift_y = read_plan(
        x, y, pixel_scale_lod, offsets, x_symmetric, y_symmetric, input_type, blend
    )
    # Gather before widening so only the shifted windows enter the FFT.
    neighbors = like(flat_psfs[inds], weights)

    # Pad and FFT (Standard Shift Logic)
    pad_width = ((0, 0), (n_pad, n_pad), (n_pad, n_pad))
    neighbors = jnp.pad(neighbors, pad_width)

    # FFT X
    spec = jnp.fft.rfft(neighbors, axis=2)
    phase_x = -2 * jnp.pi * shift_x[:, None, None] * kx[None, None, :]
    spec = spec * jnp.exp(1j * phase_x)

    # FFT Y
    spec = jnp.fft.fft(spec, axis=1)
    phase_y = -2 * jnp.pi * shift_y[:, None, None] * ky[None, :, None]
    spec = spec * jnp.exp(1j * phase_y)

    psf = _blend_windows(spec, weights, shift_x, shift_y, n_pad, flat_psfs.shape[-2:])

    if x_symmetric:
        psf = lax.cond(x < 0, lambda p: jnp.flip(p, axis=1), lambda p: p, psf)
    if y_symmetric:
        psf = lax.cond(y < 0, lambda p: jnp.flip(p, axis=0), lambda p: p, psf)
    return jnp.maximum(psf, 0.0)
