"""The delivered images of centered stars, read at any diameter between them."""

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff.grids import Image, PixelGrid

from .sampling import STELLAR_RECONSTRUCTION, density_image


class _Cubic(interpax.CubicSpline):
    """A cubic spline whose arrays are leaves of the module that holds it."""


class _Monotone(interpax.PchipInterpolator):
    """A monotone cubic whose arrays are leaves of the module that holds it."""


class StarImages(eqx.Module):
    """The images of centered stars, read between the delivered diameters.

    What a mask leaves of a star grows as a power of its diameter. So the light of a
    pixel is a cubic spline through its logarithm, over the logarithm of the diameter.
    From a star of diameter zero, which may leave the pixel dark, to the smallest other
    one the light grows as the power that the spline has there, which is at least the
    second. Where any other star leaves the pixel dark it is a monotone cubic through
    the light itself, over the diameter, held between the two samples around it. A
    delivered diameter gives its image to the last bit.

    Attributes:
        grid: Pixel grid of the images, in lambda/D.
        images: Delivered images as light per pixel, shape (N, ny, nx).
        diameters_lod: Their diameters in lambda/D, shape (N,).
    """

    grid: PixelGrid
    images: Array
    diameters_lod: Array
    _log: _Cubic | None
    _linear: _Monotone | None
    _with_point: bool = eqx.field(static=True)

    def __init__(self, images, diameters_lod, grid: PixelGrid):
        """Fit the curves on the host.

        Args:
            images: Delivered images, one for each star, as samples of the intensity
                times the area of a pixel.
            diameters_lod: Rising diameters of the stars in lambda/D.
            grid: Pixel grid of the images.

        Raises:
            ValueError: If a sample is not a finite number of light.
        """
        dark = images == 0
        if not np.all(np.isfinite(images) & (dark | (images >= np.finfo(float).tiny))):
            raise ValueError("samples must be finite, and zero or a normal number")
        self.grid, self.images = grid, as_float_leaf(images)
        self.diameters_lod = sizes = as_float_leaf(diameters_lod)
        self._with_point = bool(sizes[0] == 0)
        wide = slice(int(self._with_point), None)
        dark = np.any(dark[wide], axis=0)
        self._linear = _Monotone(sizes, self.images) if np.any(dark) else None
        light = jnp.log(jnp.where(dark, 1, self.images[wide]))
        # A point and one star do not tell a power.
        lone = self._with_point and sizes.size == 2
        self._log = None if lone else _Cubic(jnp.log(sizes[wide]), light)

    def image(self, diameter_lod) -> Image:
        """Return the image of a centered star, as a density.

        Args:
            diameter_lod: Diameter in lambda/D, between the delivered ones.
        """
        diameters = self.diameters_lod
        knot = jnp.searchsorted(diameters, diameter_lod, side="right") - 1
        knot = jnp.clip(knot, 0, diameters.size - 1)
        data = self._follow_power(diameter_lod)
        if self._linear is not None:
            left = jnp.minimum(knot, diameters.size - 2)
            pair = self.images[left], self.images[left + 1]
            low, high = jnp.minimum(*pair), jnp.maximum(*pair)
            light = self._linear(diameter_lod)
            # Select and not clip, so that a value on a bound keeps its slope.
            light = jnp.where(light < low, low, jnp.where(light > high, high, light))
            dark = jnp.any(self.images[int(self._with_point) :] == 0, axis=0)
            data = jnp.where(dark, light, data)
        # The sample itself at a delivered diameter, with the slopes of the curve, which
        # holds those of the samples too.
        held = jax.lax.stop_gradient
        exact = held(self.images[knot]) + (data - held(data))
        data = jnp.where(diameters[knot] == diameter_lod, exact, data)
        return density_image(data, self.grid, STELLAR_RECONSTRUCTION)

    def _follow_power(self, diameter_lod):
        """Return the light of the pixels that no star but a point leaves dark."""
        smallest = self.diameters_lod[int(self._with_point)]
        # With one star beside the point no spline goes on from it, and its slope is
        # that of the power.
        lone = self._log is None
        near = diameter_lod <= smallest if lone else diameter_lod < smallest
        data, power = self.images[-1], 2.0
        if self._log is not None:
            data = jnp.exp(self._log(jnp.log(jnp.where(near, smallest, diameter_lod))))
        if not self._with_point:
            return data
        point, star = self.images[:2]
        rise = star - point
        if self._log is not None:
            # The power that meets the spline without a kink.
            steep = star * self._log(jnp.log(smallest), 1)
            power = jnp.clip(steep / jnp.where(rise == 0, 1, rise), 2, 12)
        part = jnp.where(near, diameter_lod / smallest, 1)
        return jnp.where(near, point + rise * part**power, data)
