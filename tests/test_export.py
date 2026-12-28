"""The EXOSIMS and AYO files, measured from the images of an optic."""

import json

import numpy as np
import pytest
from astropy.io import fits
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff.aperture_table import IdealCircle
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, Image
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph
from synthetic_yip import write_synthetic_yip

from yippy import open_yip
from yippy.export import (
    _contrast,
    _inner_working_angle,
    _measure,
    export_ayo_csv,
    export_exosims,
)
from yippy.table import TableOptics

CURVES = ("core_thruput", "core_area", "raw_contrast", "core_mean_intensity")

# Of the public package: a circle of 0.7 lambda/D, the leakage averaged over position
# angle. Separations, then the curves above, then occ_trans. Throughput and sky are from
# tabulated records that an older version kept. The star is 1e6 times brighter beyond 28
# lambda/D, and the Fourier series of its image rings from there: the leakage is that of
# the series after the light beyond 26.5 lambda/D is cut out smoothly.
PUBLIC = (
    [2.8631735754837253, 5.302995261381108, 11.270327401534638, 23.270327091619475],
    [0.0837152, 0.164084, 0.224912, 0.254665],
    [1.53938, 1.53938, 1.53938, 1.53938],
    [1.73766e-10, 2.70368e-11, 1.71416e-11, 3.16173e-11],
    [5.90660e-13, 1.80133e-13, 1.56546e-13, 3.26946e-13],
    [0.276167, 0.403713, 0.479463, 0.511424],
)


def _closed_form(package, separations):
    """The curves of a package of moved Gaussians and an even star, by hand."""
    area = np.pi * 0.7**2
    throughput = package.expected_throughput(separations)
    leakage = package.stellar_level * area / package.pixscale**2
    ones = np.ones(len(separations))
    contrast, level = leakage / throughput, package.stellar_level * ones
    return throughput, area * ones, contrast, level, package.sky_trans_at(separations)


@pytest.fixture(scope="module")
def optic(table_2d):
    """The quadrant package with a closed form, as an optic."""
    return TableOptics(table_2d)


def _column(directory, name):
    return fits.getdata(directory / f"{name}.fits")[:, 1]


@pytest.mark.parametrize(
    ("throughput", "expected"),
    [
        ([0.0, 0.5, 1.0, 0.4], 1.0),  # at a sample, and not where the light falls again
        ([0.6, 1.0, 1.0, 0.1], 0.0),  # beyond the angle everywhere: the first one
        ([1.0, 0.8, 0.6, 0.5], 0.0),  # a field stop is no inner working angle
    ],
)
def test_the_working_angle_is_where_the_light_rises(throughput, expected):
    """Fails if the edge of a field stop passes for the inner working angle."""
    assert _inner_working_angle(np.arange(4.0), np.array(throughput)) == expected


def test_the_files_hold_the_closed_form(optic, synthetic_2d, tmp_path):
    """Fails if light is lost in a circle, or a contrast is a mean and not a sum.

    The even star stops at the end of the image, which is worth 1e-4 in the last
    circles. The working angle is read between the separations of the files, 0.5
    lambda/D apart.
    """
    specs = export_exosims(optic, output_dir=tmp_path)
    system = specs["starlightSuppressionSystems"]
    assert specs["obscurFac"] == 0.0, "the whole disk of this pupil is open"
    separations = fits.getdata(tmp_path / "core_thruput.fits")[:, 0]
    *curves, sky = _closed_form(synthetic_2d, separations)
    for curve, expected in zip(CURVES, curves, strict=True):
        np.testing.assert_allclose(_column(tmp_path, curve), expected, rtol=2e-4)
    np.testing.assert_allclose(_column(tmp_path, "occ_trans"), sky, rtol=0, atol=0.02)
    assert (
        system
        == json.loads((tmp_path / "specs.json").read_text())[
            "starlightSuppressionSystems"
        ]
    )
    np.testing.assert_allclose(system[0]["IWA"], synthetic_2d.expected_iwa(), rtol=2e-3)


def test_the_files_of_a_public_package(shipped_table, tmp_path):
    """Fails if a curve of the public package moves, or if its bright rim leaks inward.

    The older records interpolated the images on ten points per pixel, which is worth
    1e-4. The sky transmission is averaged over the symmetry of the table first: up to
    6e-3 of its largest value.
    """
    separations, *curves, sky = PUBLIC
    optic = TableOptics(shipped_table)
    export_exosims(optic, separations_lod=separations, output_dir=tmp_path)
    for curve, expected in zip(CURVES, curves, strict=True):
        np.testing.assert_allclose(_column(tmp_path, curve), expected, rtol=2e-4)
    np.testing.assert_allclose(
        _column(tmp_path, "occ_trans"), sky, rtol=0, atol=6e-3 * max(sky)
    )


def test_arcsec_converts_separation_area_and_pitch(optic, tmp_path):
    """Fails if angles are only relabelled or the area misses the square."""
    systems = [
        export_exosims(
            optic, units, separations_lod=[1.0, 3.0], output_dir=tmp_path / units[0]
        )["starlightSuppressionSystems"][0]
        for units in ("LAMBDA/D", "arcsec")
    ]
    scale = lambda_d_to_arcsec(1, 500, 6)
    for angle in ("IWA", "core_platescale"):
        lod, arcsec = (system[angle] for system in systems)
        np.testing.assert_allclose(arcsec, lod * scale, rtol=1e-12)
    for curve in (*CURVES, "occ_trans"):
        lod, arcsec = (
            fits.getdata(tmp_path / units / f"{curve}.fits") for units in ("L", "a")
        )
        np.testing.assert_allclose(arcsec[:, 0], lod[:, 0] * scale, rtol=1e-12)
        factor = scale**2 if curve == "core_area" else 1.0
        np.testing.assert_allclose(arcsec[:, 1], lod[:, 1] * factor, rtol=1e-12)
    header = fits.getheader(tmp_path / "a" / "core_thruput.fits")
    np.testing.assert_allclose(header["PIXSCALE"], 0.25 * scale, rtol=1e-6)


def test_any_optic_with_images_can_be_exported(tmp_path):
    """Fails if the measurement needs a table, or misses light that the circle holds.

    The reference integrates the optic's own image inside the circle with sinc
    functions, on a grid of its own.
    """
    toy = ToyCoronagraph(Band(499.0, 501.0), 6.0, 0.2)
    export_exosims(
        toy,
        separations_lod=[3.0],
        stellar_diameter_arcsec=0.5 * toy.lod_arcsec(500.0),
        output_dir=tmp_path,
    )
    lod = toy.lod_arcsec(500.0)
    frame = Frame(500.0, 6.0, "circumscribed")
    fine = PixelGrid.regular((61, 61), 0.2 * lod, "arcsec", frame=frame)
    image = toy.columns([3.0 * lod, 0.0], None, np.array([500.0]), fine)
    weights = IdealCircle(0.7).weights_on(frame, fine, (3.0 * lod, 0.0))
    held = np.sum(np.asarray(weights) * np.asarray(image.data).reshape(fine.shape))
    np.testing.assert_allclose(_column(tmp_path, "core_thruput"), held, rtol=3e-3)
    header = fits.getheader(tmp_path / "core_thruput.fits")
    micrometers = header["LAMBDA"], header["DELTALAM"]
    np.testing.assert_allclose(micrometers, [0.5, 0.002], rtol=1e-12)


def test_a_dark_star_is_refused_before_writing(tmp_path):
    """Fails if a leakage of zero is written, or half of the files are."""
    package = tmp_path / "package"
    write_synthetic_yip(package, npix=24, max_offset_lod=2.0)
    with fits.open(package / "stellar_intens.fits", mode="update") as hdus:
        hdus[0].data[0] = 0
    table = TableOptics(open_yip(package).prepare())
    with pytest.raises(ValueError, match="stellar leakage"):
        export_exosims(table, separations_lod=[0.5, 1.0], output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_separation_without_an_image_is_refused(optic, tmp_path):
    """Fails if a source beyond the table is exported as darkness."""
    with pytest.raises(ValueError, match="no image"):
        export_exosims(optic, separations_lod=[30.0], output_dir=tmp_path)


def test_an_unknown_edge_costs_the_circles_that_reach_it(tmp_path):
    """Fails if the two outer pixels, which no reader knows, refuse the whole export.

    They begin at 3.625 lambda/D. The circle of 0.7 around 2.875 ends before that.
    """
    package = tmp_path / "package"
    write_synthetic_yip(package, npix=32, max_offset_lod=4.0)
    path = export_ayo_csv(
        TableOptics(open_yip(package).prepare()), tmp_path / "ayo.csv", 30.0
    )
    separations = np.loadtxt(path, delimiter=",", skiprows=1)[:, 0]
    np.testing.assert_array_equal(separations, np.arange(0.125, 3.0, 0.25))

    # A pixel outside the circle can still enter the interpolation stencil.
    # One that is no number does not spoil either exported integral.
    class MissingPixel(ToyCoronagraph):
        fill: float = 0.0

        def columns(self, offset, diameter, nodes, grid, *args, **kwargs):
            x, y = grid.coordinates()
            missing = (x > 1.7 * self.lod_arcsec(500.0)) & (y == 0)
            data = np.where(missing, self.fill, 1.0)
            return Image(
                data,
                np.where(missing, PIXEL_UNKNOWN, 0),
                grid,
                (),
                "density",
                1 / self.lod_arcsec(500.0),
            )

    def export(fill):
        optic = MissingPixel(Band(499.0, 501.0), 6.0, 0.2, fill=fill)
        return _measure(optic, 500.0, [1.0], 0.7, 0.0)[1]

    baseline, changed = export(0.0), export(np.nan)
    for name in ("throughput", "leakage"):
        assert baseline[name].size == 1
        np.testing.assert_array_equal(baseline[name], changed[name])


def test_ayo_columns_and_the_contrast_floor(optic, synthetic_2d, tmp_path):
    """Fails if the floor is applied without being asked for, or the columns move.

    Where no light of a planet arrives the contrast is as bad as can be, and not zero.
    """
    curves = {"throughput": np.array([0.0, 0.5]), "leakage": np.full(2, 1e-10)}
    np.testing.assert_array_equal(_contrast(curves), [1e20, 2e-10])
    with pytest.raises(ValueError, match="ppf"):
        export_ayo_csv(optic, tmp_path / "zero.csv", 0.0)
    plain, floored = (
        np.loadtxt(
            export_ayo_csv(
                optic,
                tmp_path / f"{floor}.csv",
                30.0,
                contrast_floor=floor,
                separations_lod=[3.0, 5.0],
            ),
            delimiter=",",
            skiprows=1,
        )
        for floor in (None, 1e-8)
    )
    throughput, _, contrast, *_ = _closed_form(synthetic_2d, np.array([3.0, 5.0]))
    np.testing.assert_allclose(plain[:, 1], contrast, rtol=2e-3)
    np.testing.assert_allclose(plain[:, 2], plain[:, 1] / 30, rtol=1e-15)
    np.testing.assert_allclose(plain[:, 3], throughput, rtol=2e-3)
    np.testing.assert_array_equal(floored[:, 1], [1e-8, 1e-8])


def test_iwa_is_independent_of_sample_order():
    """With two points the interpolant is a line with a unique crossing."""
    assert _inner_working_angle(np.array([3.0, 0.0]), np.array([1.0, 0.0])) == 1.5
