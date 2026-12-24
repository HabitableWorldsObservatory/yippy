"""JAX functions for image processing operations."""

import jax.numpy as jnp
from hwoutils.precision import like
from jax import lax

from ._layout import LayoutKind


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


def read_plan(x, y, step, offsets, layout, blend):
    """Return the images, weights and pixel shifts of one read.

    A read is the weighted sum of delivered images, each moved by its shift in the
    first quadrant, then reflected for negative coordinates unless the table is full. It
    is continuous in position and reproduces an image at its own place. Beyond the first
    or last ring the nearest ring is used alone.

    Args:
        x: X position of the source, in the same unit as ``offsets``.
        y: Y position of the source, in the same unit as ``offsets``.
        step: Pixel scale in lambda/D per pixel.
        offsets: Places (x, y) of the sources of the images, shape (N, 2).
        layout: Layout of these sources. A quadrant folds the query into the first
            quadrant, sources along an axis use its radial separation, and a full table
            uses (x, y) unchanged.
        blend: ``OffsetBlend`` of the table, which picks the images and weighs them.

    Returns:
        A tuple ``(indices, weights, shift_x, shift_y)``, each with one entry per image:
        two for sources along an axis and four otherwise.
    """
    if layout != LayoutKind.FULL:
        # Not abs, which has no slope on an axis.
        x, y = jnp.where(x < 0, -x, x), jnp.where(y < 0, -y, y)
    at_x, at_y = (_safe_hypot(x, y), 0) if layout == LayoutKind.RADIAL else (x, y)
    # The radius is a square root that vanishes at the origin, so it goes
    # through _safe_hypot to keep the gradient finite there.
    radius = _safe_hypot(at_x, at_y)
    angle = jnp.arctan2(at_y, jnp.where(radius == 0, like(1, at_x), at_x))
    inds, weights = blend(radius, angle)

    # Mix in the first quadrant, then reflect the finished image. Reflecting before a
    # fractional FFT shift can disagree at the Nyquist boundary.
    shift_x = (x - offsets[inds, 0]) / step
    shift_y = (y - offsets[inds, 1]) / step
    return inds, weights, shift_x, shift_y


def shift_frequencies(n_pixels, dtype=None):
    """Frequencies along x and y of a padded image of ``n_pixels`` on each side."""
    n_fft = n_pixels + 2 * blend_pad(n_pixels)
    return jnp.fft.rfftfreq(n_fft, dtype=dtype), jnp.fft.fftfreq(n_fft, dtype=dtype)


def synthesize_psf(x, y, step, images, offsets, layout, blend):
    """Mix the image of a point from the delivered ones around its place.

    See ``read_plan`` for the images and weights. Each contributes only
    inside its stored window translated by the whole-pixel part of its shift;
    beyond it the table has no data. The result is not normalized to its flux.

    Images of sources along +x are mirrored for x < 0 or y < 0 and translated,
    but not rotated to the position angle: rotation would also rotate the
    pupil's diffraction structure, which is fixed on the detector.

    Args:
        x: X position of the source, in the same unit as ``offsets``.
        y: Y position of the source, in the same unit as ``offsets``.
        step: Pixel scale in lambda/D per pixel.
        images: Delivered images, square, shape (N, n, n).
        offsets: Places (x, y) of their sources, shape (N, 2).
        layout: Layout of the sources, as in ``read_plan``.
        blend: ``OffsetBlend`` of the table.

    Returns:
        The image of a source at (x, y), shape (n, n), clipped to be
        non-negative.
    """
    inds, weights, shift_x, shift_y = read_plan(x, y, step, offsets, layout, blend)
    # Gather before widening so only the shifted windows enter the FFT.
    neighbors = like(images[inds], weights)
    n_pad = blend_pad(images.shape[-1])
    neighbors = jnp.pad(neighbors, ((0, 0), (n_pad, n_pad), (n_pad, n_pad)))
    kx, ky = shift_frequencies(images.shape[-1], weights.dtype)
    spec = jnp.fft.rfft(neighbors, axis=2)
    spec = spec * jnp.exp(-2j * jnp.pi * shift_x[:, None, None] * kx[None, None, :])
    spec = jnp.fft.fft(spec, axis=1)
    spec = spec * jnp.exp(-2j * jnp.pi * shift_y[:, None, None] * ky[None, :, None])

    psf = _blend_windows(spec, weights, shift_x, shift_y, n_pad, images.shape[-2:])
    if layout != LayoutKind.FULL:
        psf = lax.cond(x < 0, lambda p: jnp.flip(p, axis=1), lambda p: p, psf)
        psf = lax.cond(y < 0, lambda p: jnp.flip(p, axis=0), lambda p: p, psf)
    return jnp.maximum(psf, 0.0)
