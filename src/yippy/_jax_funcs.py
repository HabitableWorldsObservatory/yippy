"""JAX functions for image processing operations."""

import jax.numpy as jnp
from hwoutils.numerics import safe_hypot
from hwoutils.precision import like
from jax import lax

from ._layout import LayoutKind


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
    r = safe_hypot(x, y)
    outside = r > radius
    one = like(1, r)
    scale = jnp.where(outside, radius / jnp.where(outside, r, one), one)
    return x * scale, y * scale


def shift_images(images, shift_x, shift_y):
    """Move images by any number of pixels, on the grid that they are on.

    An image is band-limited and zero beyond its samples, so its value at any place is
    the sum of its samples times a sinc for each axis: two products of matrices. A
    Fourier transform does the same only in the limit of endless padding, because light
    that is cut at the edge comes back around it.

    Args:
        images: Images, shape (K, H, W).
        shift_x: Shift of each along x, in pixels, shape (K,).
        shift_y: The same along y.

    Returns:
        The moved images, shape (K, H, W).
    """

    def along(size, shift):
        at = jnp.arange(size, dtype=shift.dtype)
        return jnp.sinc(at[:, None] - at - shift[:, None, None])

    height, width = images.shape[1:]
    across = along(width, shift_x).swapaxes(1, 2)
    return along(height, shift_y) @ images @ across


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


def _blend_windows(planes, weights, shift_x, shift_y):
    """Weighted sum of shifted neighbors, each zero outside its stored window.

    A stored PSF carries no data beyond its array, so each translated neighbor
    contributes only inside its stored window moved by the whole-pixel part of
    its shift. Beyond it a shifted neighbor holds only the ringing of its cut edge.

    Args:
        planes: Shifted neighbors [K, H, W].
        weights: Blend weight of each neighbor [K].
        shift_x: Shift of each neighbor along x, in pixels [K].
        shift_y: Shift of each neighbor along y, in pixels [K].

    Returns:
        The blended image on the stored PSF grid, shape (H, W).
    """
    h, w = planes.shape[1:]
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
    at_x, at_y = (safe_hypot(x, y), 0) if layout == LayoutKind.RADIAL else (x, y)
    # The radius is a square root that vanishes at the origin, so it goes
    # through safe_hypot to keep the gradient finite there.
    radius = safe_hypot(at_x, at_y)
    angle = jnp.arctan2(at_y, jnp.where(radius == 0, like(1, at_x), at_x))
    inds, weights = blend(radius, angle)

    # Mix in the first quadrant: the finished image is reflected.
    shift_x = (x - offsets[inds, 0]) / step
    shift_y = (y - offsets[inds, 1]) / step
    return inds, weights, shift_x, shift_y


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
    planes = shift_images(like(images[inds], weights), shift_x, shift_y)
    psf = _blend_windows(planes, weights, shift_x, shift_y)
    if layout != LayoutKind.FULL:
        psf = lax.cond(x < 0, lambda p: jnp.flip(p, axis=1), lambda p: p, psf)
        psf = lax.cond(y < 0, lambda p: jnp.flip(p, axis=0), lambda p: p, psf)
    # A delivered zero keeps the slope in its own sample.
    return jnp.where(psf < 0, 0, psf)
