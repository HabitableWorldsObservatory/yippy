"""A package keeps its files as they are: read once, checked, and written back."""

import os

import numpy as np
import pytest
from astropy.io import fits
from synthetic_yip import write_synthetic_yip

from yippy import lod_inscribed_to_circumscribed, open_yip, write_yip
from yippy.header import HeaderData
from yippy.schema import PRODUCT_FILES
from yippy.table import TableOptics
from yippy.writer import yip_header


@pytest.mark.parametrize("shipped", [False, True], ids=["synthetic", "public-eac1"])
def test_round_trip_native_products(synthetic_2d, shipped, tmp_path):
    """Fails if a round trip changes sample order, units, cards or corner counts."""
    package = open_yip("eac1_aavc_2d" if shipped else synthetic_2d.path)
    other = open_yip(write_yip(tmp_path / "copy", package))
    assert other.header == package.header
    assert (other.source.digest == package.source.digest) == (
        "SAMPKIND" in package.fits_header("offaxis_psfs")
        and "SAMPKIND" in package.fits_header("stellar_intensity")
    )
    assert other.source.path != package.source.path
    for product, filename in PRODUCT_FILES.items():
        np.testing.assert_array_equal(
            getattr(other, product), getattr(package, product)
        )
        original = package.source.path / filename
        restored = other.source.path / filename
        saved, loaded = fits.getheader(original), fits.getheader(restored)
        if product in ("offaxis_psfs", "stellar_intensity") and "SAMPKIND" not in saved:
            assert loaded.pop("SAMPKIND") == "point"
        assert loaded.tostring() == saved.tostring()
        np.testing.assert_array_equal(fits.getdata(restored), fits.getdata(original))
    for name in ("offaxis_psfs", "stellar_intensity", "sky_transmission"):
        assert (
            getattr(other.header, name).pixel_grid()
            == getattr(package.header, name).pixel_grid()
        )


def test_a_package_that_is_not_ready_or_not_there_is_told(synthetic_1d):
    """Fails if a slip ends in an attribute that is missing, or in 12 kB of cards."""
    package = open_yip(synthetic_1d.path)
    with pytest.raises(TypeError, match=r"open_yip\(path\)\.prepare\(\)"):
        TableOptics(package)
    with pytest.raises(FileNotFoundError, match=r"Did you mean: eac1_aavc_2d"):
        open_yip("eac1_aavc")
    assert "SIMPLE" not in repr(package) and len(repr(package)) < 1000


def test_generation_checks_content(synthetic_1d, tmp_path):
    """Fails if equal size and mtime hide a changed generation before a lazy read."""
    package = open_yip(write_yip(tmp_path / "copy", open_yip(synthetic_1d.path)))
    path = package.source.path / PRODUCT_FILES["sky_transmission"]
    stat = path.stat()
    with fits.open(path, mode="update") as hdus:
        hdus[0].data[0, 0] += 1
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert open_yip(package.source.path).source != package.source
    with pytest.raises(ValueError, match="source files changed"):
        _ = package.sky_transmission


def test_each_file_is_read_once(tmp_path, monkeypatch):
    """Fails if opening reads images, or preparing a second table reads them again."""
    fixture = write_synthetic_yip(tmp_path / "tiny", npix=8, max_offset_lod=1.5)
    reads = []
    original = fits.getdata

    def record(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(fits, "getdata", record)
    # A list of offsets may also be a row of all x above a row of all y.
    listed = fixture.path / PRODUCT_FILES["offsets_xy_lod"]
    fits.writeto(listed, fixture.offsets.T, overwrite=True)
    package = open_yip(fixture.path)
    assert not reads
    # A new date alone is no change.
    (fixture.path / PRODUCT_FILES["sky_transmission"]).touch()
    for _ in range(2):
        package.prepare()
        assert len(reads) == len(PRODUCT_FILES)
    np.testing.assert_array_equal(package.offsets_xy_lod, fixture.offsets)
    assert not package.offaxis_psfs.flags.writeable
    assert not package.offsets_xy_lod.flags.writeable


def test_header_facts(tmp_path):
    """Fails if a length in another unit, or a pupil's name, is lost on the way.

    A card that names no unit is in its default one: um for wavelengths, m for D. A
    package that names no center has it in the middle of the image.
    """
    cards = {
        name: {
            "D": (600.0, "diameter in cm"),
            "PUPIL_ID": "A",
            "LAMBDA": (0.5, "no unit"),
            "MINLAM": (0.5, "no unit"),
            "MAXLAM": (500.0, "nm"),
            "D_INSC": (5.0, "no unit"),
            "JITTER": (1.5, "mas"),
            "WFE": (0.25, "nm"),
            "XCENTER": None,
            "YCENTER": None,
        }
        for name in ("offaxis_psfs", "stellar_intensity", "sky_transmission")
    }
    fixture = write_synthetic_yip(
        tmp_path / "cm", npix=8, max_offset_lod=1.0, header_overrides=cards
    )
    copy = open_yip(write_yip(tmp_path / "copy", open_yip(fixture.path)))
    table = copy.prepare()
    assert table.grid.frame.diameter_m == 6.0
    assert (table.grid.center_x, table.grid.center_y) == (3.5, 3.5)
    header = table.header
    assert header.diameter_m == 6.0 and header.diameter_inscribed_m == 5.0
    assert header.pixscale_lod == 0.25 and header.maxlam_nm == 500.0
    assert header.lambda0_nm == pytest.approx(500.0, rel=1e-12)
    assert header.minlam_nm == pytest.approx(500.0, rel=1e-12)
    assert header.jitter_mas == 1.5 and header.wfe_pm == pytest.approx(250.0)
    assert table.header.pupil_id == "A" and table.name == "copy"
    assert lod_inscribed_to_circumscribed(5.0, table.grid.frame, 5.0) == 6.0
    with pytest.raises(ValueError, match="no larger than D"):
        lod_inscribed_to_circumscribed(5.0, table.grid.frame, 7.0)
    assert yip_header(table.grid, pupil_id="N")["PUPIL_ID"] == "N"
    with pytest.raises(ValueError, match="non-empty"):
        yip_header(table.grid, pupil_id="")


@pytest.mark.parametrize(
    ("card", "value", "comment", "field", "due"),
    [
        ("LAMBDA", 5500.0, "[Angstrom] central wavelength", "lambda0_nm", 550.0),
        ("LAMBDA", 5500.0, "central wavelength, Angstrom", "lambda0_nm", 550.0),
        ("LAMBDA", 5.5e-7, "[m]", "lambda0_nm", 550.0),
        ("JITTER", 300.0, "[uas]", "jitter_mas", 0.3),
        ("WFE", 0.012, "[nm]", "wfe_pm", 12.0),
        ("D", 7.2, "[meters]", "diameter_m", 7.2),
        ("LAMBDA", 0.55, "central wavelength", "lambda0_nm", 550.0),
    ],
)
def test_the_unit_of_a_card_is_the_one_that_it_states(card, value, comment, field, due):
    """Fails if a unit is passed over and the default takes its place.

    Read as micrometers, 5500 Angstrom would be 5.5 mm. The last card states none.
    """
    header = fits.Header([(card, value, comment)])
    read = getattr(HeaderData.from_fits_header(header), field)
    np.testing.assert_allclose(read, due, rtol=1e-12)


def test_a_card_in_an_unknown_unit_is_refused():
    """Fails if a unit that nobody knows is taken for the default."""
    with pytest.raises(ValueError, match="PIXSCALE"):
        HeaderData.from_fits_header(fits.Header([("PIXSCALE", 20.0, "mas/pixel")]))
    # With a wavelength and a diameter an angle has one meaning: 20.626 mas at 600 nm
    # and 6 m is one lambda/D.
    angle = fits.Header(
        [("PIXSCALE", 10.313, "mas/pixel"), ("LAMBDA", 0.6, "um"), ("D", 6.0, "m")]
    )
    np.testing.assert_allclose(
        HeaderData.from_fits_header(angle).pixscale_lod, 0.5, rtol=1e-4
    )
    angle["PIXSCALE"] = (5e-5, "[mrad/pixel]")
    np.testing.assert_allclose(
        HeaderData.from_fits_header(angle).pixscale_lod, 0.5, rtol=1e-12
    )
    both = fits.Header([("PIXSCALE", 0.25, "in lambda0/D, which is 18.9 mas")])
    assert HeaderData.from_fits_header(both).pixscale_lod == 0.25
    header = fits.Header([("LAMBDA", 0.55, "[furlogs]")])
    with pytest.raises(ValueError, match="furlogs"):
        HeaderData.from_fits_header(header)
