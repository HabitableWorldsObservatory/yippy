"""The images of a package between the places and diameters that it holds."""

import closed_form as cf
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.testbudget.compiles import compile_count, install
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band
from scipy.interpolate import PchipInterpolator
from synthetic_yip import write_synthetic_yip

from yippy import open_yip
from yippy._jax_funcs import shift_images
from yippy._layout import complete_layout
from yippy._points import PointImages
from yippy._stars import StarImages
from yippy.scene import BlendSceneOperator


def _table(path, **options):
    """Write a small package and return its images."""
    options = {"npix": 12, "max_offset_lod": 2.0} | options
    return open_yip(write_synthetic_yip(path, **options).path).prepare()


def test_a_moved_image_follows_its_formula():
    """Fails if light that is cut at an edge comes back, or a shift has a wrong slope.

    One lit sample in a corner becomes a sinc along each axis, over the whole image. A
    Gaussian of 2.5 pixels holds 4e-14 of its peak at the highest sampled frequency, so
    it moves as its formula does, and so do its slopes, which a fit of a place takes.
    """
    y, x = np.mgrid[:48, :44].astype(float)
    move, width = np.array([2.3, -1.4]), 2.5

    def gaussian(at):
        square = (x - 20 - at[0]) ** 2 + (y - 23 - at[1]) ** 2
        return np.exp(-square / (2 * width**2))

    images = np.stack([np.zeros(x.shape), gaussian([0, 0])])
    images[0, 0, -1] = 1.0

    @jax.jit
    def shifted(at):
        return shift_images(images, *jnp.broadcast_to(at[:, None], (2, 2)))

    corner, moved = shifted(move)
    sinc = np.sinc(x - 43 - move[0]) * np.sinc(y - move[1])
    np.testing.assert_allclose(corner, sinc, rtol=0, atol=ulps(8, 1.0))
    np.testing.assert_allclose(moved, gaussian(move), rtol=0, atol=1e-12)
    away = np.stack([x - 20 - move[0], y - 23 - move[1]], axis=-1) / width**2
    slopes = jax.jacfwd(shifted)(move)[1]
    due = away * gaussian(move)[..., None]
    np.testing.assert_allclose(slopes, due, rtol=0, atol=1e-12)


def test_star_between_diameters():
    """Fails if a pixel is not read from its own curve, or a delivered star is changed.

    Two pixels hold what a mask of sixth order leaves, beside 1e-30 of a point and
    beside nothing of it, and are read as that law. One that a star leaves dark follows
    the monotone cubic of SciPy through its light, which may neither fall below zero
    beside a dark sample nor lose its slope there. With three positive diameters
    the log spline is a parabola. Its slope in the middle log sample is the
    quadratic that is one there and zero at the outer two.
    """
    diameters = np.array([0.0, 0.1, 0.25, 0.5])

    def leak(size):
        return 1e-30 + 3e-4 * size**6

    lit = leak(diameters)
    dark = np.array(
        [[0, 0, 3e-10, 5e-10], [0, 0, 0, 0], [0.8, 0, 0.8, 0.9], [1, 1, 1, 0]]
    )
    images = np.full((4, 3, 3), 1e-9)
    images[:, 0, 0], images[:, 1:, 1:] = lit, dark.T.reshape(4, 2, 2)
    images[:, 0, 1] = lit - 1e-30
    stars = StarImages(images, diameters, PixelGrid.focal(3, 0.25, cf.FRAME))
    read = jax.jit(lambda size: stars.image(size).integrated().data)
    below = np.nextafter(0.1, 0.0)
    for size in (0.03, below, 0.2, 0.4):
        found = read(size)
        np.testing.assert_allclose(
            found[0, :2], leak(size), rtol=0, atol=ulps(128, leak(size))
        )
        expected = PchipInterpolator(diameters, dark, axis=1)(size)
        error = np.abs(found[1:, 1:].ravel() - np.maximum(expected, 0))
        assert np.all(error <= ulps(16, dark.max(axis=1)))
        assert np.all(found >= 0)
    for size, image in zip(diameters, stars.images, strict=True):
        area = stars.grid.pixel_area
        np.testing.assert_array_equal(stars.image(size).data, image / area)
    slope = jax.jit(jax.jacfwd(read))
    for size in (0.1, 0.25):
        at, beside = slope(size), slope(size + 1e-6)
        np.testing.assert_allclose(at, beside, rtol=1e-3, atol=1e-3)

    def pixel(value, size):
        changed = stars.images.at[2, 0, 0].set(value)
        moved = eqx.tree_at(lambda star: star.images, stars, changed)
        return moved.image(size).integrated().data[0, 0]

    sizes = np.array([0.25, 0.25 + 1e-6, 0.4])
    weight = np.log(sizes / 0.1) * np.log(sizes / 0.5)
    weight /= weight[0]
    read_pixel = jax.jit(jax.vmap(jax.value_and_grad(pixel), (None, 0)))
    value, slope = read_pixel(2 * lit[2], sizes)
    expected = leak(sizes) * 2**weight
    np.testing.assert_allclose(value, expected, rtol=0, atol=ulps(64, expected.max()))
    due = weight * expected / (2 * lit[2])
    np.testing.assert_allclose(slope, due, rtol=0, atol=ulps(64, due.max()))
    # Of one star beside the point the light grows as the square, up to that star.
    two = StarImages(images[:2], diameters[:2], stars.grid)
    slope = jax.jacfwd(lambda size: two.image(size).integrated().data)(0.1)
    due = 2 * (lit[1] - lit[0]) / 0.1
    np.testing.assert_allclose(slope[0, 0], due, rtol=0, atol=ulps(8, due))


def test_a_line_on_both_sides_of_the_axis_says_what_it_leaves_out():
    """Fails if images at x < 0 are dropped without a word, or extend the table."""
    images = np.ones((3, 8, 8))
    line = np.array([[-2.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    with pytest.warns(UserWarning, match="left out"):
        points = PointImages(images, line, PixelGrid.focal(8, 0.25, cf.FRAME))
    placed = points.in_source_domain(np.array([-0.9, 1.1]), 0.0)
    np.testing.assert_array_equal(placed, [True, False])


def test_a_rounding_beside_an_offset_cuts_nothing(table_2d):
    """Fails if an image with a share of 1e-15 ends the light of its neighbor.

    A place in arcsec comes back to lambda/D with a rounding. The delivered image is
    then the whole answer still, and only a real step away from it has an end.
    """
    points = table_2d.points
    for place in (3.0, np.nextafter(3.0, 4.0), np.nextafter(3.0, 2.0)):
        assert np.all(np.isinf(points.window(place, 0.0)))
    assert np.any(np.isfinite(points.window(3.1, 0.0)))


@pytest.mark.parametrize("sample", [-1e-10, np.nan, np.inf, 1e-310])
def test_refuse_light_that_is_no_number(tmp_path, sample):
    """Fails if a star with a bad sample is read, or the error does not say which file.

    A number below the normal ones would be zero to JAX and lose the logarithm.
    """
    path = write_synthetic_yip(tmp_path, npix=8, max_offset_lod=1.0).path
    with fits.open(path / "stellar_intens.fits", mode="update") as hdus:
        hdus[0].data[0, 0, 0] = sample
    with pytest.raises(ValueError, match=r"stellar_intens\.fits"):
        open_yip(path).prepare()


POINTS, STARS, SKY = "offaxis_psfs", "stellar_intensity", "sky_transmission"
# Fine enough at LAMBDA, 500 nm, and at the red edge, and too coarse for the blue one.
COARSE = {
    "PIXSCALE": 0.45,
    "MINLAM": (400.0, "nm"),
    "MAXLAM": (600.0, "nm"),
    "N_LAM": 5,
}


@pytest.mark.parametrize(
    ("cards", "reason"),
    [
        ({POINTS: {"D": None}}, "D is required"),
        ({SKY: {"LAMBDA": (600.0, "nm")}}, "share a frame"),
        ({POINTS: {"XCENTER": 7.0}}, "grid differs"),
        ({STARS: {"MINLAM": None}}, r"matching \(MINLAM, MAXLAM\)"),
        ({POINTS: {"MINLAM": None, "MAXLAM": None}}, r"matching \(MINLAM, MAXLAM\)"),
        ({STARS: {"MINLAM": (480.0, "nm")}}, r"matching \(MINLAM, MAXLAM\)"),
        ({STARS: {"MAXLAM": (520.0, "nm")}}, r"matching \(MINLAM, MAXLAM\)"),
        ({POINTS: {"PUPIL_ID": "A"}, SKY: {"PUPIL_ID": "B"}}, "different PUPIL_ID"),
        ({POINTS: {"SAMPKIND": "integral"}}, "SAMPKIND=point"),
        ({STARS: {"SAMPKIND": "mean"}}, "SAMPKIND=point"),
        ({name: COARSE for name in (POINTS, STARS, SKY)}, "undersamples"),
    ],
)
def test_refuse_files_that_do_not_fit(tmp_path, cards, reason):
    """Fails if files of different products are mixed, or samples of a pixel's mean."""
    with pytest.raises(ValueError, match=reason):
        _table(tmp_path, header_overrides=cards)


def test_declared_band(tmp_path):
    """Fails if edges in other units or of single precision make or break a band.

    A band beside a count of one wavelength is kept, with a warning.
    """
    single = float(np.float32(565.1))
    for case, (points, stars, band) in enumerate(
        (
            ((None, None), (None, None), None),
            (((0.6, "microns"), (600, "nm")), ((600, "nm"), (0.6, "microns")), None),
            (((500, "nm"), (565.1, "nm")), ((500, "nm"), (single, "nm")), (500, 565.1)),
            (((450, "nm"), (550, "nm")), ((0.45, "um"), (0.55, "um")), (450, 550)),
        )
    ):
        cards = {
            name: dict(zip(("MINLAM", "MAXLAM"), edges, strict=True))
            for name, edges in ((POINTS, points), (STARS, stars))
        }
        if band is None:
            assert _table(tmp_path / str(case), header_overrides=cards).band is None
        else:
            with pytest.warns(UserWarning, match=r"N_LAM = 1.*declared band"):
                table = _table(tmp_path / str(case), header_overrides=cards)
            assert table.band == Band(*map(float, band))


def test_places_of_a_table(tmp_path, table_1d):
    """Fails if a source beyond the delivered ones gets light, or one inside gets none.

    A square lattice out to 2 serves its polygon, not the disk through its corners. A
    line serves the disk. A position that is no number has no place.
    """
    square = _table(tmp_path, kind="2dq")
    for table, at, expected in (
        (square, (1.9, -1.9), True),
        (square, (2.0, 0.0), True),
        (square, (2.3, 0.0), False),
        (square, (np.nan, 0.0), False),
        (table_1d, (0.0, -5.9), True),
        (table_1d, (4.3, 4.3), False),
    ):
        image, placed, _ = table.read_point(*at)
        assert bool(placed) is expected, at
        assert np.any(image.data) == expected and np.all(np.isfinite(image.data))


@pytest.mark.parametrize(
    ("at", "beyond"),
    [((5.375, 0.0), np.s_[:, :5]), ((0.0, -5.375), np.s_[-5:, :])],
    ids=["x", "y"],
)
def test_no_light_beyond_the_moved_stamps(tmp_path, at, beyond):
    """Fails if a read puts light where none of its delivered images reaches.

    The images are 4 lambda/D wide on stamps of 8, far from dark at their ends. Both
    that this source is read from are moved by 5.5 pixels, so 5 rows or columns hold no
    data. Mixing the spectra before one transform left up to 7 percent of the peak.
    """
    table = _table(
        tmp_path,
        kind="2dq",
        npix=32,
        psf_sigma_lod=4.0,
        occulter_floor=1.0,
        max_offset_lod=8.0,
        offset_step_lod=4.0,
    )
    image, _, _ = table.read_point(*at)
    peak = float(image.data.max())
    np.testing.assert_allclose(image.data[beyond], 0, rtol=0, atol=ulps(128, peak))


@pytest.mark.parametrize(
    ("offsets", "center", "error"),
    [
        ([[0.0, 0.0], [0.0, 1.0]], 3.5, NotImplementedError),
        ([[0.0, 0.0], [1.0, 0.0]], 4.0, ValueError),
    ],
    ids=["along y", "off center"],
)
def test_refuse_a_table_that_cannot_be_mirrored(offsets, center, error):
    """Fails if a line along y passes for one along x, or a mirror misses the star."""
    grid = PixelGrid((8, 8), center, center, ((0.5, 0.0), (0.0, 0.5)), "lod", cf.FRAME)
    with pytest.raises(error, match=r"along y only|geometric"):
        PointImages(np.ones((2, 8, 8)), np.array(offsets), grid)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_a_quadrant_without_its_axes_is_mirrored(axis):
    """Fails if a source on an axis is read from the images of one side alone.

    The offsets start half a lambda/D from each axis. The mask makes the images uneven
    about their sources, but the image of a source on an axis is even about it. Light at
    the ends of these short stamps leaves it uneven by 1e-4 of the peak.
    """
    grid = PixelGrid.focal(32, 0.25, cf.FRAME)
    image = cf.images(*(np.asarray(v) for v in grid.coordinates()))
    offsets = np.stack(np.meshgrid([0.5, 1.5, 2.5], [0.5, 1.5, 2.5]), -1).reshape(-1, 2)
    stored = np.stack([image(*at) for at in offsets]) * grid.pixel_area
    # The transverse coordinates of the mirrored stamps must follow image order.
    offsets, stored = offsets[::-1], stored[::-1]
    at = np.roll([1.3, 0.0], axis)
    read = np.asarray(PointImages(stored, offsets, grid).image(*at).data)
    even = np.flip(read, axis=axis)
    np.testing.assert_allclose(read, even, rtol=0, atol=1e-3 * read.max())


def test_negative_radial_offsets_and_extreme_distances():
    """Reflection sends a left-hand source and its image to the right together."""
    grid = PixelGrid.focal(8, 0.25, cf.FRAME)
    data = np.arange(128).reshape(2, 8, 8)
    _, images, offsets = complete_layout(
        data, np.array([[0.0, 0.0], [-1.0, 0.0]]), grid
    )
    np.testing.assert_array_equal(offsets[:, 0], [0.0, 1.0])
    np.testing.assert_array_equal(images[1], data[1, :, ::-1])


def test_another_table_of_one_shape_compiles_nothing(tmp_path, table_2d):
    """Fails if the places of a table are constants of the program that plans a scene.

    Every package of one format then costs the compilation again.
    """
    lit = np.ones(table_2d.grid.shape, bool)
    lit[np.hypot(*table_2d.grid.coordinates()) > 6] = False
    other = _table(tmp_path, kind="2dq", npix=64, max_offset_lod=6.0, psf_sigma_lod=1.3)
    BlendSceneOperator(table_2d.points, table_2d.grid, lit)
    install()
    before = compile_count()
    BlendSceneOperator(other.points, other.grid, lit)
    assert compile_count() == before


def test_public_package_is_centered_between_its_pixels(shipped_table):
    """Fails if the center of a real package is read as the index of a pixel.

    Its star is the same after a half turn about 127.5, to 2e-6, and differs by 0.4
    about a pixel beside it. A planet lies where its offset says, to a tenth of a pixel.
    """
    table = shipped_table
    assert (table.grid.center_x, table.grid.center_y) == (127.5, 127.5)
    star = np.asarray(table.stars.image(0.0).data)

    def turned(image):
        return np.linalg.norm(image - image[::-1, ::-1]) / np.linalg.norm(image)

    assert turned(star) < 1e-5 < 0.1 < min(turned(star[:-1, :-1]), turned(star[1:, 1:]))
    for at in (5.0, 10.0, 20.0):
        planet = np.asarray(table.points.image(jnp.asarray(at), 0.0).data)
        row, column = np.unravel_index(np.argmax(planet), planet.shape)
        a, b, c = np.log(planet[row, column - 1 : column + 2])
        peak = column + 0.5 * (a - c) / (a - 2 * b + c)
        assert abs(peak - (127.5 + at / 0.25)) < 0.1
