"""The delivered images of centered stars, read at any diameter between them."""

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, require_increasing
from jaxtyping import Array
from optixstuff.grids import Image, PixelGrid

from .sampling import STELLAR_RECONSTRUCTION, density_image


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
    _with_point: bool = eqx.field(static=True)

    def __init__(self, images, diameters_lod, grid: PixelGrid):
        """Check the samples on the host.

        Args:
            images: Delivered images, one for each star, as samples of the intensity
                times the area of a pixel.
            diameters_lod: Rising diameters of the stars in lambda/D.
            grid: Pixel grid of the images.

        Raises:
            ValueError: If a sample is invalid or the diameters do not increase.
        """
        dark = images == 0
        if not np.all(np.isfinite(images) & (dark | (images >= np.finfo(float).tiny))):
            raise ValueError("samples must be finite, and zero or a normal number")
        self.grid, self.images = grid, as_float_leaf(images)
        self.diameters_lod = as_float_leaf(diameters_lod)
        sizes = require_increasing("diameters_lod", self.diameters_lod)
        if sizes.size != len(images) or sizes.size < 2 or sizes[0] < 0:
            raise ValueError("need at least two nonnegative diameters, one per image")
        self._with_point = bool(sizes[0] == 0)

    def image(self, diameter_lod) -> Image:
        """Return the image of a centered star, as a density.

        Args:
            diameter_lod: Diameter in lambda/D, between the delivered ones.
        """
        diameters = self.diameters_lod
        knot = jnp.searchsorted(diameters, diameter_lod, side="right") - 1
        knot = jnp.clip(knot, 0, diameters.size - 1)
        wide = slice(int(self._with_point), None)
        images = self.images[wide]
        dark = jnp.any(images == 0, axis=0)
        data = self._follow_power(
            diameter_lod, diameters[wide], jnp.where(dark, 1, images)
        )

        def with_dark():
            left = jnp.minimum(knot, diameters.size - 2)
            pair = self.images[left], self.images[left + 1]
            low, high = jnp.minimum(*pair), jnp.maximum(*pair)
            light = interpax.interp1d(
                diameter_lod, diameters, self.images, method="monotonic"
            )
            # A value on a bound keeps the slope of the curve.
            light = jnp.where(light < low, low, jnp.where(light > high, high, light))
            return jnp.where(dark, light, data)

        data = jax.lax.cond(jnp.any(dark), with_dark, lambda: data)
        # The sample itself at a delivered diameter, with the slopes of the curve, which
        # holds those of the samples too.
        held = jax.lax.stop_gradient
        exact = held(self.images[knot]) + (data - held(data))
        data = jnp.where(diameters[knot] == diameter_lod, exact, data)
        return density_image(data, self.grid, STELLAR_RECONSTRUCTION)

    def _follow_power(self, diameter_lod, sizes, images):
        """Return the light of the pixels that no star but a point leaves dark."""
        smallest = sizes[0]
        # With one star beside the point no spline goes on from it, and its slope is
        # that of the power.
        lone = sizes.size == 1
        near = diameter_lod <= smallest if lone else diameter_lod < smallest
        data, power = self.images[-1], 2.0
        if not lone:
            # Every pixel uses the same weights on its log samples.
            unit = jnp.eye(sizes.size, dtype=sizes.dtype)
            weights = interpax.Interpolator1D(jnp.log(sizes), unit, method="cubic2")
            light = jnp.log(images)
            at = jnp.log(jnp.where(near, smallest, diameter_lod))
            data = jnp.exp(jnp.tensordot(weights(at), light, 1))
        if not self._with_point:
            return data
        point, star = self.images[:2]
        rise = star - point
        if not lone:
            # The power that meets the spline without a kink.
            steep = star * jnp.tensordot(weights(jnp.log(smallest), 1), light, 1)
            power = jnp.clip(steep / jnp.where(rise == 0, 1, rise), 2, 12)
        part = jnp.where(near, diameter_lod / smallest, 1)
        return jnp.where(near, point + rise * part**power, data)
