"""A package written from an optic reads back as that optic.

Two optics stand in: a clear round pupil, whose image, core throughput and sky have
closed forms, and the toy coronagraph of ``optixstuff``, which removes a star on the
axis and is not round.
"""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.constants import arcsec2rad
from optixstuff.grids import PixelGrid
from optixstuff.light import Image, Lattice
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph
from scipy.integrate import quad
from scipy.special import j0, j1

from yippy import open_yip, write_optics
from yippy.from_optics import _nodes_of, _sky_map
from yippy.table import TableOptics

pytestmark = pytest.mark.float64_only(reason="an optic works in double precision")

D = 6.0
BAND = Band(525.0, 575.0)
CENTER = BAND.center_nm
LOD = CENTER * 1e-9 / D / arcsec2rad
"""One lambda/D at the center of the band, in arcsec."""
MAS = 1e-3


class ClearPupil(AbstractOptics):
    """A round pupil of width D with nothing behind it: the Airy pattern."""

    support: Support = Support(1e9, "all of the plane")
    diameter_m: None = None

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """Return the Airy pattern of a point or a disk at each node."""
        nodes = jnp.asarray(nodes_nm)
        outside = (nodes < BAND.low_nm) | (nodes > BAND.high_nm)
        nodes = eqx.error_if(nodes, outside, "a node lies outside the band")
        x, y = (jnp.asarray(axis) for axis in grid.coordinates())
        diameter = 0.0 if diameter_arcsec is None else diameter_arcsec

        def airy(x, y, offset, diameter, nodes):
            # A disk as 37 points, exact far below what these stars need.
            radius, weight = np.polynomial.legendre.leggauss(3)
            radius = np.sqrt((radius + 1) / 2) * float(diameter) / 2
            turn = 2 * np.pi * np.arange(12) / 12
            u = offset[0] + np.outer(radius, np.cos(turn))[..., None, None, None]
            v = offset[1] + np.outer(radius, np.sin(turn))[..., None, None, None]
            per = D / (np.asarray(nodes)[:, None, None] * 1e-9) * arcsec2rad
            z = np.maximum(np.pi * per * np.hypot(x - u, y - v), 1e-9)
            images = np.pi / 4 * per**2 * (2 * j1(z) / z) ** 2
            return np.einsum("r,rtqyx->qyx", weight / 2, images) / 12

        shape = jax.ShapeDtypeStruct((nodes.size, *x.shape), jnp.float64)
        data = jax.pure_callback(airy, shape, x, y, offset_arcsec, diameter, nodes)
        status = jnp.zeros(x.shape, jnp.int32)
        cutoff = D / (BAND.low_nm * 1e-9) * arcsec2rad
        return Image(data, status, grid, ("node",), "density", cutoff)

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None):
        """Return the sky: nothing is in the way of it."""
        data = jnp.full(grid.shape, jnp.sum(light) * arcsec2rad**2)
        status = jnp.zeros(grid.shape, jnp.int32)
        return Image(data, status, grid, (), "density", self.lattice(grid).cutoff)

    def lattice(self, grid):
        """Return a few points, for their cutoff."""
        cutoff = D / (BAND.low_nm * 1e-9) * arcsec2rad
        return Lattice(PixelGrid.regular((41, 41), 0.25 / cutoff, "arcsec"), cutoff)


class RingedSky(ClearPupil):
    """The clear pupil with a narrow dark ring in its sky, 0.02 deep."""

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None):
        """Return the sky with the ring."""
        even = super().uniform(light, nodes_nm, grid, wavefront, pose)
        x, y = grid.coordinates()
        if pose is not None:
            x, y = x - pose.shift_arcsec[0], y - pose.shift_arcsec[1]
        return replace(even, data=even.data * _ring(x, y))


def _ring(x, y):
    return 1 - 0.02 * jnp.exp(-(((jnp.hypot(x, y) / LOD - 3.05) / 0.12) ** 2))


def _toy():
    return ToyCoronagraph(BAND, D, 0.25)


def _write(folder, optics, reach, star):
    path = write_optics(folder, optics, BAND, reach, star)
    table = open_yip(path).prepare()
    return path, TableOptics(table)


@pytest.fixture(scope="module")
def clear(tmp_path_factory):
    """The package of the clear pupil and its reader."""
    return _write(tmp_path_factory.mktemp("clear"), ClearPupil(), 6.0, 5 * MAS)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The package of the toy coronagraph and its reader."""
    return _write(tmp_path_factory.mktemp("toy"), _toy(), 8.0, 5 * MAS)


def _band_mean(function):
    """Return the flat average of a function of the wavelength over the band."""
    value = quad(function, BAND.low_nm, BAND.high_nm, epsabs=0, epsrel=1e-10)[0]
    return value / BAND.width_nm


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
@vv.case("airy-fraunhofer", "code-verification", basis="spike")
def test_clear_pupil_keeps_its_closed_forms(clear, record_property):
    """Peak, light within 0.7 lambda/D and the sky of an even source.

    The peak of the flat average over the band is pi/4 times the mean of
    (center/lambda)^2 per square lambda/D, and the light within a radius r of the
    center's lambda/D is the mean of 1 - J0^2 - J1^2 at pi r center/lambda.
    """
    path, optic = clear
    # This optic cannot say its open share, so the header says nothing of it.
    assert "OBSCURED" not in fits.getheader(path / "offax_psf.fits")
    assert optic.open_share is None
    bound = fits.getheader(path / "offax_psf.fits")["ERRBOUND"]
    step = 0.02 * LOD
    grid = PixelGrid.regular((72, 72), step, "arcsec")
    read = optic.columns(jnp.zeros(2), None, [CENTER], grid).data.reshape(grid.shape)
    peak = np.pi / 4 * _band_mean(lambda nm: (CENTER / nm) ** 2) / LOD**2
    off = abs(float(read.max()) / peak - 1)
    record_property("peak", off)
    assert off <= bound, f"the peak is off by {off:.3g}"

    inside = np.hypot(*(np.asarray(a) for a in grid.coordinates())) <= 0.7 * LOD
    core = float(np.sum(np.asarray(read)[inside])) * grid.pixel_area

    def encircled(nm):
        z = np.pi * 0.7 * CENTER / nm
        return 1 - j0(z) ** 2 - j1(z) ** 2

    off = abs(core / _band_mean(encircled) - 1)
    record_property("core", off)
    assert off <= bound, f"the core throughput is off by {off:.3g}"

    sky = optic.uniform(jnp.full(1, arcsec2rad**-2), [CENTER], grid).data
    off = float(jnp.abs(sky - 1).max())
    record_property("sky", off)
    assert off <= bound, f"the sky is off by {off:.3g}"

    # In lambda/D the image of one wavelength is that of any other, so the band's edges
    # differ from the average as much as its center does.
    header, worst = fits.getheader(path / "offax_psf.fits"), 0.0
    shape = (header["NAXIS1"],) * 2
    whole = PixelGrid.regular(shape, header["PIXSCALE"] * LOD, "arcsec")
    for at in (2.0, 0.7 * header["REACH"]):
        at = jnp.array([at * LOD, 0.0])
        mean = _mean_image(ClearPupil(), at, None, whole)
        one = ClearPupil().columns(at, None, [CENTER], whole).data[0]
        worst = max(worst, float(np.max(np.abs(one - mean)) / np.max(mean)))
    assert header["CHROMERR"] == pytest.approx(worst, rel=0.05)


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
def test_line_of_sources_serves_a_round_optic(clear):
    """A clear pupil reads right off its axis, so one row of sources holds it."""
    path, optic = clear
    assert fits.getdata(path / "offax_psf_offset_list.fits").ndim == 1
    grid = PixelGrid.regular((64, 64), 0.25 * LOD, "arcsec")
    at = jnp.array([-2.1, 3.3]) * LOD
    read = optic.columns(at, None, [CENTER], grid).data.reshape(grid.shape)
    truth = _mean_image(ClearPupil(), at, None, grid)
    bound = fits.getheader(path / "offax_psf.fits")["ERRBOUND"]
    assert np.max(np.abs(read - truth)) <= bound * np.max(truth)


def _mean_image(optics, offset, diameter, grid):
    """Return the flat band average by 16 midpoints, unlike the writer's rule."""
    nodes = BAND.low_nm + BAND.width_nm * (np.arange(16) + 0.5) / 16
    image = optics.columns(offset, diameter, jnp.asarray(nodes), grid)
    return np.asarray(image.data).mean(axis=0)


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
@vv.case("airy-fraunhofer", "code-verification", basis="spike")
@vv.seam("yippy", "optixstuff")
def test_round_trip_of_the_toy_is_within_the_stated_error(toy, record_property):
    """200 sources, stars of 1 and 5 mas and an even sky, against the optic."""
    path, optic = toy
    header = fits.getheader(path / "offax_psf.fits")
    bound = header["ERRBOUND"]
    assert header["WRITER"].startswith("yippy") and header["OPTDIG"]
    optics = _toy()
    assert header["OBSCURED"] == 0.0
    assert optic.open_share == 1.0 and optic.diameter_m == optics.diameter_m
    peak = fits.getdata(path / "offax_psf.fits").max()
    size = fits.getheader(path / "offax_psf.fits")["NAXIS1"]
    grid = PixelGrid.regular((size, size), header["PIXSCALE"] * LOD, "arcsec")
    read = eqx.filter_jit(lambda o, d: optic.columns(o, d, [CENTER], grid).data)
    truth = eqx.filter_jit(
        lambda o: optics.columns(o, None, _NODES, grid).data.mean(axis=0)
    )

    rng = np.random.default_rng(1)
    radius, angle = 8.0 * np.sqrt(rng.uniform(0, 1, 200)), rng.uniform(0, 7, 200)
    worst = 0.0
    for r, t in zip(radius, angle, strict=True):
        at = jnp.array([r * np.cos(t), r * np.sin(t)]) * LOD
        difference = np.abs(np.asarray(read(at, None)) - truth(at)).max()
        worst = max(worst, float(difference) * grid.pixel_area / peak)
    record_property("sources", worst)
    assert worst <= bound, f"sources are off by {worst:.3g} of the peak"

    for diameter in (1 * MAS, 5 * MAS):
        star = _mean_image(optics, jnp.zeros(2), diameter, grid)
        seen = np.asarray(read(jnp.zeros(2), jnp.asarray(diameter)))
        off = np.abs(seen - star).max() / star.max()
        record_property(f"star_{diameter / MAS:g}mas", float(off))
        assert off <= bound, f"a star of {diameter / MAS:g} mas is off by {off:.3g}"

    light = jnp.full(16, arcsec2rad**-2 / 16)
    sky = optics.uniform(light, _NODES, grid).data
    seen = optic.uniform(jnp.full(1, arcsec2rad**-2), [CENTER], grid).data
    off = float(jnp.abs(seen - sky).max())
    record_property("sky", off)
    assert off <= bound, f"the sky is off by {off:.3g} in transmission"


_NODES = jnp.asarray(BAND.low_nm + BAND.width_nm * (np.arange(16) + 0.5) / 16)


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
def test_an_optic_without_a_band_must_be_given_its_diameter(tmp_path):
    """The cutoff of a lattice is at the blue edge of the optic, unknown here."""

    class AnyWave(ClearPupil):
        def columns(self, *args, **kwargs):
            data = super().columns(args[0], args[1], [CENTER], *args[3:])
            return data

    with pytest.raises(ValueError, match="give diameter_m"):
        write_optics(tmp_path, AnyWave(), BAND, 6.0, 5 * MAS)


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
def test_a_mirror_larger_than_its_disk_is_refused(tmp_path):
    """Fails if a square whose diameter is its side becomes a disk of that width.

    The disk has pi / 4 of the area, so a reader would lose 21 percent of the light.
    """

    class Square(ClearPupil):
        diameter_m: float = D
        open_share: float = 4 / np.pi

    with pytest.raises(ValueError, match=r"1\.273 times the area"):
        write_optics(tmp_path, Square(), BAND, 6.0, 5 * MAS)


@pytest.mark.slow(reason="writing a package asks an optic for hundreds of images")
def test_the_sky_error_is_that_of_the_written_pixels(tmp_path):
    """The header has to say how far the sky in the file is from that of the optic.

    The map is drawn through places 0.4 lambda/D apart and tried at 24 others. The
    ring lies between them: the file is off by 0.011, and the 24 say a quarter of it.
    """
    path = write_optics(tmp_path, RingedSky(), BAND, 4.0, 5 * MAS, diameter_m=D)
    stored, header = fits.getdata(path / "sky_trans.fits", header=True)
    said = fits.getheader(path / "offax_psf.fits")["ERRSKY"]
    at = (np.arange(len(stored)) - (len(stored) - 1) / 2) * header["PIXSCALE"] * LOD
    x, y = np.meshgrid(at, at)
    off = np.abs(stored - np.asarray(_ring(x, y)))[np.hypot(x, y) <= 4 * LOD].max()
    assert off > 0.01
    assert said == pytest.approx(off, rel=0.01)


class Film(ToyCoronagraph):
    """Passes five percent more or less light along its band."""

    def columns(self, offset, diameter, nodes_nm, *rest):
        """Return the images of the toy, times what the film passes."""
        image = super().columns(offset, diameter, nodes_nm, *rest)
        share = 1 + 0.05 * jnp.cos((nodes_nm - 560) / 15)
        return replace(image, data=image.data * share[:, None, None])


def test_a_band_with_structure_gets_enough_wavelengths():
    """Fails if the average over a band is off by more than a tenth of the error."""
    band, error = Band(500.0, 620.0), 0.02
    optic = Film(band, D, 0.25)
    grid = PixelGrid.regular((56, 56), 0.22 * LOD, "arcsec")
    at = jnp.array([5 * LOD, 0.0])
    ours, best = (
        np.tensordot(weights, optic.columns(at, None, jnp.array(nodes), grid).data, 1)
        for nodes, weights in (
            _nodes_of(optic, band, LOD, grid, 5.0, error),
            band.mean_rule(25),
        )
    )
    assert np.max(np.abs(ours - best)) < error / 10 * np.max(best)


def test_a_source_beyond_the_optic_is_refused(tmp_path):
    """The toy places sources to about 10 lambda/D of its blue edge."""
    with pytest.raises(ValueError, match="cannot place a source"):
        write_optics(tmp_path, _toy(), BAND, 14.0, 5 * MAS)


def test_sky_round_near_its_axis_and_square_far_out_is_read():
    """A map that only looks round near the axis is not read along one radius."""
    grid = PixelGrid.regular((65, 65), 0.25, "arcsec")
    far = 8.0

    def square_far_out(places, at=(0.0, 0.0)):
        x, y = (
            np.asarray(axis) + shift
            for axis, shift in zip(places.regular_axes(), at, strict=True)
        )
        return 0.6 - 0.2 * ((x / far) ** 8 + (y[:, None] / far) ** 8)

    rng = np.random.default_rng(1)
    sky, worst, round_ = _sky_map(square_far_out, grid, 1.0, 0.02, rng)
    x, _ = (np.asarray(axis) for axis in grid.regular_axes())
    assert not round_
    assert worst <= 0.02
    assert np.abs(sky - square_far_out(grid)).max() <= 0.02
    assert x[-1] == far
