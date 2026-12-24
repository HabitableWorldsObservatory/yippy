"""Light on many points at once, rendered through the delivered images."""

from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.memory import admit
from hwoutils.precision import float_dtype, host_build, like
from jaxtyping import Array
from scipy.fft import next_fast_len

from ._jax_funcs import (
    _FRACTION_TOL,
    _whole_pixel_shift,
    blend_pad,
    read_plan,
    shift_frequencies,
)
from ._layout import LayoutKind
from .logger import logger

# Delivered images moved per build step: bounds the transient spectra.
_PRESHIFT_CHUNK = 8
# Sources per host-side neighbor search.
_PLAN_CHUNK = 8192


@dataclass(frozen=True)
class _BlendPlan:
    """Host-side regrouping of the reads of every source by delivered image.

    Attributes:
        node: Delivered image of each term [term].
        frac_yx: Sub-pixel (y, x) shift of the image of each term [term, 2].
        source: Flat source index of each read [term, S]; 0 on padding.
        weight: Blend weight of each read [term, S]; 0 on padding.
        reflection: Reflection class of the source of each read [term, S].
        shift_yx: Integer (y, x) displacement of each read modulo ``n_fft``, in pixels
            [term, S, 2].
        flips: Tuple of (flip_x, flip_y) pairs, one per reflection class.
        n_fft: Side of the square FFT plane, in pixels.
    """

    node: np.ndarray
    frac_yx: np.ndarray
    source: np.ndarray
    weight: np.ndarray
    reflection: np.ndarray
    shift_yx: np.ndarray
    flips: tuple
    n_fft: int

    def nbytes(self, npix, itemsize):
        """Bytes of the operator and of the transient peak of its build or render."""
        terms, per_term = self.source.shape
        table = terms * self.n_fft * (self.n_fft // 2 + 1) * 2 * itemsize
        entries = terms * per_term * (4 + itemsize + 4 + 8)
        padded = npix + 2 * blend_pad(npix)
        build = _PRESHIFT_CHUNK * padded * padded * itemsize * 4
        render = 4 * len(self.flips) * self.n_fft * self.n_fft * itemsize
        return table + entries + max(build + table, render)


@partial(jax.jit, static_argnames=("step", "layout"))
def _read_plan_chunk(x, y, offsets, blend, step, layout):
    """Read the plan of a chunk of positions, one compile per shape and layout.

    The offsets are arguments, not closed-over constants, so that a second table
    of the same shape reuses the compiled reader.
    """
    offsets = like(offsets, x)
    return jax.vmap(lambda x, y: read_plan(x, y, step, offsets, layout, blend))(x, y)


def _blend_plan(points, grid, lit):
    """Images, weights and shifts of every source read, grouped by table row.

    Runs on the host from the places of the images alone; no pixel is touched.
    """
    npix = points.images.shape[-1]

    def read_all(points, grid):
        xs, ys = (np.asarray(a, np.float64).ravel() for a in grid.coordinates())
        # Every chunk is padded to _PLAN_CHUNK so the reader compiles once.
        parts = []
        for i in range(0, xs.size, _PLAN_CHUNK):
            cx, cy = xs[i : i + _PLAN_CHUNK], ys[i : i + _PLAN_CHUNK]
            pad = _PLAN_CHUNK - cx.size
            at = (jnp.asarray(np.pad(c, (0, pad), mode="edge")) for c in (cx, cy))
            out = _read_plan_chunk(
                *at, points.offsets, points.blend, points.grid.step, points.layout
            )
            parts.append([np.asarray(a)[: _PLAN_CHUNK - pad] for a in out])
        return xs, ys, parts

    # The plan is a host float64 table; the operator narrows it once on upload.
    xs, ys, parts = host_build(read_all, points, grid, what="the blend plan")
    node, weight, shift_x, shift_y = (
        np.concatenate(c) for c in zip(*parts, strict=True)
    )
    weight = np.where(np.asarray(lit, bool).ravel()[:, None], weight, 0.0)
    flips = ((0, 0),)
    reflection = np.zeros(xs.size, int)
    if points.layout != LayoutKind.FULL:
        flips = ((0, 0), (1, 0), (0, 1), (1, 1))
        reflection = (xs < 0) + 2 * (ys < 0)
    source = np.broadcast_to(np.arange(xs.size)[:, None], node.shape)
    reflection = np.broadcast_to(reflection[:, None], node.shape)
    live = weight > 0
    node, weight, source = node[live], weight[live], source[live]
    reflection = reflection[live]
    shift_x, shift_y = shift_x[live], shift_y[live]
    if not node.size:
        node, source, reflection = (np.zeros(1, int) for _ in range(3))
        weight, shift_x, shift_y = (np.zeros(1) for _ in range(3))
    # Integer part of each shift; the remainder is shared by the reads of an image.
    whole_x, whole_y = _whole_pixel_shift(shift_x), _whole_pixel_shift(shift_y)
    frac = np.stack((shift_y - whole_y, shift_x - whole_x), axis=1)
    # Fractional shifts that agree within _FRACTION_TOL pixels share one table row.
    keys = np.column_stack((node, np.round(frac / (4 * _FRACTION_TOL)).astype(int)))
    rows, term = np.unique(keys, axis=0, return_inverse=True)
    term = term.reshape(-1)
    count = np.bincount(term, minlength=rows.shape[0])
    mean_frac = np.stack(
        [np.bincount(term, frac[:, a]) / count for a in range(2)], axis=1
    )
    disp = np.stack((whole_y, whole_x), axis=1).astype(int)
    # Zero is included so a lone live shift still leaves room: the unwrapped
    # image extends npix + |shift| along an axis, and a smaller FFT wraps the
    # light that leaves the stamp back into it.
    span = int(
        (np.maximum(disp.max(axis=0), 0) - np.minimum(disp.min(axis=0), 0)).max()
    )
    n_fft = int(next_fast_len(npix + span, real=True))
    order = np.argsort(term, kind="stable")
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    slot = np.arange(order.size) - start[term[order]]
    width = int(count.max())

    def pack(values, dtype):
        out = np.zeros((rows.shape[0], width, *values.shape[1:]), dtype)
        out[term[order], slot] = values[order]
        return out

    return _BlendPlan(
        node=rows[:, 0],
        frac_yx=mean_frac,
        source=pack(source, np.int32),
        weight=pack(weight, np.float64),
        reflection=pack(reflection, np.int32),
        shift_yx=pack(disp % n_fft, np.int32),
        flips=flips,
        n_fft=n_fft,
    )


@eqx.filter_jit
def _preshift(images, frac_yx, n_fft):
    """Translate images by their sub-pixel remainder; return their rfft2."""
    n = images.shape[-1]
    n_pad = blend_pad(n)
    kx, ky = shift_frequencies(n, images.dtype)
    spec = jnp.fft.rfft2(jnp.pad(images, ((0, 0), (n_pad, n_pad), (n_pad, n_pad))))
    phase = frac_yx[:, 1, None, None] * kx[None, None, :]
    phase = phase + frac_yx[:, 0, None, None] * ky[None, :, None]
    spec = spec * jnp.exp(-2j * jnp.pi * phase)
    shifted = jnp.fft.irfft2(spec, s=(n + 2 * n_pad, n + 2 * n_pad))
    window = shifted[:, n_pad : n_pad + n, n_pad : n_pad + n]
    return jnp.fft.rfft2(window, s=(n_fft, n_fft))


class BlendSceneOperator(eqx.Module):
    """The image of a map of light, regrouped by delivered image.

    The image of a point is a weighted sum of the delivered images around it, each
    translated to it. On the pixel grid of the images a translation is a whole
    number of pixels plus a remainder that depends on the delivered image alone, so
    the image of the map is one FFT product per delivered image: that image shifted
    once by its remainder, times the map of light weighted at each whole-pixel
    displacement. The table holds one spectrum per delivered image (not one per
    source), and the render is exactly linear in the light.

    Attributes:
        table: Complex rfft2 of each shifted image [term, n_fft, n_fft // 2 + 1].
        source: Flat index into the map of each read [term, S], int32.
        weight: Blend weight of each read [term, S]; zero on padding.
        reflection: Reflection class of the source of each read [term, S], int32.
        shift_yx: Whole-pixel (y, x) displacement of each read modulo ``n_fft`` [term,
            S, 2], int32.
        n_fft: Side of the square FFT plane, in pixels.
        flips: Tuple of (flip_x, flip_y) pairs, one per reflection class.
        npix: Side of the image, in pixels.
    """

    table: Array
    source: Array
    weight: Array
    reflection: Array
    shift_yx: Array
    n_fft: int = eqx.field(static=True)
    flips: tuple = eqx.field(static=True)
    npix: int = eqx.field(static=True)

    def __init__(self, points, grid, lit, *, max_bytes=None):
        """Regroup the reads of the points of a grid by delivered image.

        Args:
            points: The ``PointImages`` to read.
            grid: Points of the map of light, in the frame of the images. The image is
                on the grid of the images.
            lit: Boolean [ny, nx] mask of the points that send light. They must have a
                place in the table; any other point renders nothing.
            max_bytes: Most bytes of the operator and its transients, or None.

        Raises:
            hwoutils.memory.MemoryLimit: If it would take more than ``max_bytes``,
                before anything is allocated.
        """
        if points.layout == LayoutKind.RADIAL:
            logger.warning(
                "Building a scene operator from a 1D YIP: off-axis PSFs are "
                "translated to each source position, not rotated to its "
                "position angle, so azimuthal PSF structure keeps its +x "
                "orientation. Use a 2D YIP for spatially resolved scenes."
            )
        plan = _blend_plan(points, grid, lit)
        dtype = float_dtype()
        self.npix = points.images.shape[-1]
        size = plan.nbytes(self.npix, jnp.dtype(dtype).itemsize)
        admit(size, max_bytes, "scene operator")
        rows = []
        for i in range(0, plan.node.size, _PRESHIFT_CHUNK):
            block = slice(i, i + _PRESHIFT_CHUNK)
            frac = jnp.asarray(plan.frac_yx[block], dtype)
            rows.append(_preshift(points.images[plan.node[block]], frac, plan.n_fft))
        self.table = jnp.concatenate(rows)
        self.source = jnp.asarray(plan.source)
        self.weight = jnp.asarray(plan.weight, dtype)
        self.reflection = jnp.asarray(plan.reflection)
        self.shift_yx = jnp.asarray(plan.shift_yx)
        self.n_fft, self.flips = plan.n_fft, plan.flips

    def render(self, light):
        """Return the image of a map of light, as light per pixel.

        Args:
            light: Light of each point [ny, nx].

        Returns:
            The image, shape (npix, npix). It may ring slightly below zero.
        """
        n, planes, dtype = self.n_fft, len(self.flips), self.weight.dtype
        light = light.ravel()

        def add_term(acc, term):
            table, source, weight, reflection, shift = term
            amp = jnp.zeros((planes, n, n), dtype)
            amp = amp.at[reflection, shift[:, 0], shift[:, 1]].add(
                light[source] * weight
            )
            return acc + jnp.fft.rfft2(amp) * table, None

        acc = jnp.zeros((planes, n, n // 2 + 1), self.table.dtype)
        terms = (self.table, self.source, self.weight, self.reflection, self.shift_yx)
        acc, _ = jax.lax.scan(add_term, acc, terms)
        parts = jnp.fft.irfft2(acc, s=(n, n))[:, : self.npix, : self.npix]
        return sum(
            part[:: -1 if fy else 1, :: -1 if fx else 1]
            for part, (fx, fy) in zip(parts, self.flips, strict=True)
        )
