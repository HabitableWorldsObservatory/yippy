"""The EXOSIMS and AYO files, measured from the images of an optic."""

import json

import numpy as np
import pytest
from astropy.io import fits
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff.aperture_table import IdealCircle
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph
from synthetic_yip import write_synthetic_yip

from yippy import open_yip
from yippy.export import export_ayo_csv, export_exosims
from yippy.table import TableOptics

CURVES = ("core_thruput", "core_area", "raw_contrast", "core_mean_intensity")

# Written by the exports that read tabulated performance records (yippy at the parent
# of the commit that added this file): a circle of 0.7 lambda/D, the leakage averaged
# over position angle. Separations, then the curves above, then occ_trans and the IWA.
PINNED = {
    "synthetic": (
        [1.0, 3.0, 5.0],
        [0.138167, 0.558788, 0.623417],
        [1.53938, 1.53938, 1.53938],
        [1.78264e-08, 4.40777e-09, 3.95082e-09],
        [1e-10, 1e-10, 1e-10],
        [0.218197, 0.894899, 0.997983],
        1.66688,
    ),
    "eac1_aavc_2d": (
        [2.8631735754837253, 5.302995261381108, 11.270327401534638, 23.270327091619475],
        [0.0837152, 0.164084, 0.224912, 0.254665],
        [1.53938, 1.53938, 1.53938, 1.53938],
        [1.73817e-10, 2.71006e-11, 1.7262e-11, 3.19118e-11],
        [5.90786e-13, 1.80542e-13, 1.57629e-13, 3.29956e-13],
        [0.276167, 0.403713, 0.479463, 0.511424],
        4.054787,
    ),
}


@pytest.fixture(scope="module")
def optic(tmp_path_factory):
    """The quadrant package with a closed form, as an optic."""
    directory = tmp_path_factory.mktemp("export") / "synthetic"
    write_synthetic_yip(directory, kind="2dq")
    return TableOptics(open_yip(directory).prepare())


def _column(directory, name):
    return fits.getdata(directory / f"{name}.fits")[:, 1]


@pytest.mark.medium(reason="an image and a Fourier read for each separation")
@pytest.mark.parametrize("name", PINNED)
def test_the_files_hold_the_values_of_the_tabulated_records(name, request, tmp_path):
    """Fails if a curve differs from the one that the records gave.

    The records interpolated the images on ten points per pixel and the files are now
    measured on eight, which is worth 1e-3. The sky transmission is now read from the
    optic's image of an even sky, which is averaged over the symmetry of the table
    first: up to 6e-3 of its largest value.
    """
    if name == "synthetic":
        table = request.getfixturevalue("optic")
    else:
        table = TableOptics(request.getfixturevalue("shipped_coro"))
    separations, *curves, sky, iwa = PINNED[name]
    system = export_exosims(table, separations_lod=separations, output_dir=tmp_path)[
        "starlightSuppressionSystems"
    ][0]
    for curve, expected in zip(CURVES, curves, strict=True):
        np.testing.assert_allclose(_column(tmp_path, curve), expected, rtol=2e-3)
    np.testing.assert_allclose(
        _column(tmp_path, "occ_trans"), sky, rtol=0, atol=6e-3 * max(sky)
    )
    if name == "synthetic":
        # The angle is read between the separations of the files.
        export_exosims(table, output_dir=tmp_path)
        system = json.loads((tmp_path / "specs.json").read_text())[
            "starlightSuppressionSystems"
        ][0]
        np.testing.assert_allclose(system["IWA"], iwa, rtol=2e-3)


def test_arcsec_converts_separation_area_and_pitch(optic, tmp_path):
    """Fails if angles are only relabelled or the area misses the square."""
    for units in ("LAMBDA/D", "arcsec"):
        export_exosims(
            optic, units, separations_lod=[1.0, 3.0], output_dir=tmp_path / units[0]
        )
    scale = lambda_d_to_arcsec(1, 500, 6)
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


def test_ayo_columns_and_the_contrast_floor(optic, tmp_path):
    """Fails if the floor is applied without being asked for, or the columns move."""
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
    np.testing.assert_allclose(plain[:, 1], [4.40777e-09, 3.95082e-09], rtol=2e-3)
    np.testing.assert_allclose(plain[:, 2], plain[:, 1] / 30, rtol=1e-15)
    np.testing.assert_allclose(plain[:, 3], [0.558788, 0.623417], rtol=2e-3)
    np.testing.assert_array_equal(floored[:, 1], [1e-8, 1e-8])
