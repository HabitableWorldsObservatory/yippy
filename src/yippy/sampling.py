"""Units of stored samples, and the images that they stand for."""

from optixstuff.grids import Image, Measure

# A stored stellar map holds the intensity sampled at each cell center times the
# cell area. The halo spans about eight decades and the table ends inside the bright
# field, so a band-limited (sinc) reconstruction carries the cut into the dark hole and
# rings below its floor. The not-a-knot cubic spline is accurate on a field band-limited
# at the table pitch (about 0.05 percent at the median and 0.3 percent at the 95th
# percentile per pixel in the hole) and uses the table alone at its edge; linear smooths
# the hole by several percent per pixel.
STELLAR_RECONSTRUCTION = "cubic_spline"


def sample_units(sample_kind, grid):
    """Return the decoded measure and the factor from stored to decoded values.

    Args:
        sample_kind: How stored pixel values sample the image: ``"point"``,
            ``"integral"`` or ``"mean"``.
        grid: Pixel grid whose cell area converts stored values to the measure.

    Returns:
        Pair of (decoded measure, multiplicative factor taking stored values to
        decoded values).
    """
    if sample_kind == "point":
        return Measure.density("grid"), 1.0 / grid.cell_area("grid")
    if sample_kind == "integral":
        return Measure.integral(), 1.0
    if sample_kind == "mean":
        return Measure.integral(), grid.cell_area("grid")
    raise ValueError("sample_kind must be point, integral or mean")


def density_image(data, grid, reconstruction="band_limited") -> Image:
    """Return the density that samples stored as light per pixel stand for.

    Args:
        data: Samples of the intensity times the area of a pixel.
        grid: Pixel grid of the samples.
        reconstruction: Curve between the samples.

    Returns:
        The image, in light per square unit of ``grid``.
    """
    image = Image(
        data,
        grid,
        (),
        Measure.integral(),
        "stellar_flux_fraction",
        reconstruction=reconstruction,
    )
    return image.density("grid")
