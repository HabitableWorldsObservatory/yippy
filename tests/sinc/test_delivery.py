"""Optional off-axis routing, geometry and refusal regression tests."""

import copy
import json
from operator import attrgetter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sinchole as sc
from astropy.io import fits
from hwoutils.provenance import file_sha256
from hwoutils.testing import ulps
from optixstuff.grids import Measure, PixelGrid
from sinc_fixture import save_manifest, write_delivery
from sinchole.evidence import Reason, Status
from synthetic_yip import write_synthetic_yip

from yippy import SincOptions, open_yip
from yippy.delivery.format import detect_delivery, load_delivery
from yippy.delivery.routing import route_interpolation
from yippy.table import TableOptics


@pytest.fixture(scope="module")
def admitted(tmp_path_factory):
    """One tiny admitted quadrant for all reads."""
    root = tmp_path_factory.mktemp("sinc")
    metadata = write_delivery(root)
    # Independent-check intake has its own test. Keep the shared reader's
    # cold setup small by admitting only the mandatory mirror evidence.
    metadata["checks"] = []
    metadata["served"]["bounds_lod"] = [[-0.2, 0.2], [-0.2, 0.5]]
    save_manifest(root, metadata)

    def reject(*args, **kwargs):
        raise AssertionError("a versioned delivery entered the reader of packages")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("yippy.image_table.PointImages", reject)
        table = open_yip(root).prepare(interpolation="sinc")
    yield table
    jax.clear_caches()


def test_unmarked_blend_and_auto(tmp_path):
    """A package without a manifest is mixed also on "auto", which says why."""
    fixture = write_synthetic_yip(tmp_path / "legacy", npix=4, max_offset_lod=1.0)
    package = open_yip(fixture.path)
    with pytest.raises(ValueError, match="product_id"):
        open_yip(fixture.path, product_id="mono")
    blend, auto = (package.prepare(interpolation=i) for i in ("blend", "auto"))
    assert auto.interpolation_info.reasons == ("LAYOUT_UNSUPPORTED",)
    np.testing.assert_array_equal(
        blend.read_point(0.3, 0.2)[0].data, auto.read_point(0.3, 0.2)[0].data
    )
    with pytest.raises(ValueError, match="versioned"):
        package.prepare(interpolation="sinc")


@pytest.mark.parametrize("reader", ["blend", "sinc", "prefiltered"])
def test_optic_of_a_delivery(tmp_path, reader):
    """Fails if an optic loses a factor of a delivery or its refusals.

    The images are cosines, so the density of a source at any place is known: the blend
    is right to 3 percent, the raw kernel and the prefiltered one to 1e-5 of the peak.
    The stars come from the package beside it, on pixels of 0.4. A source outside the
    served box has no place, and a changed sample needs no new compilation.
    """
    metadata = write_delivery(tmp_path, full=True, npix=24)
    metadata["served"]["bounds_lod"] = [[-0.5, 0.5], [-0.5, 0.5]]
    if reader == "prefiltered":
        metadata["support_extent_D"] = [0.8, 0.8]
    metadata["checks"] = []
    save_manifest(tmp_path, metadata)
    mode = "blend" if reader == "blend" else "sinc"
    optic = TableOptics(open_yip(tmp_path).prepare(interpolation=mode))
    assert optic.table.interpolation_info.effective == mode
    lod = optic.lod_arcsec(500.0)
    grid = PixelGrid.regular((6, 8), 0.25 * lod, "arcsec")
    x, y = (np.asarray(axis) / lod for axis in grid.coordinates())

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def read(optic, at, diameter):
        return optic.columns(at * lod, diameter, jnp.array([500.0]), grid)

    u, v = 0.31, -0.17
    truth = (1 + 0.2 * np.cos(2 * np.pi * 0.2 * (x - u))) * 1e-3 / 0.25**2
    truth *= 1 + 0.1 * np.cos(2 * np.pi * 0.3 * (y - v))
    image = read(optic, jnp.array([u, v]), None)
    atol = truth.max() * (0.03 if reader == "blend" else 1e-5)
    np.testing.assert_allclose(image.data * lod**2, truth, rtol=0, atol=atol)
    assert not np.any(image.status)
    if reader != "blend":
        outside = jnp.array([0.6, 0.0])
        beyond = read(optic, outside, None)
        marks = optic.mark_source(False, outside * lod, None, grid)
        np.testing.assert_array_equal(beyond.status, marks)
        assert np.all(marks) and not np.any(beyond.data)
        name = "coefficients" if reader == "prefiltered" else "grid.intensity"
        where = attrgetter(f"table.points.reader.{name}")
        double = eqx.tree_at(where, optic, replace_fn=lambda leaf: 2 * leaf)
        twice = read(double, jnp.array([u, v]), None)
        np.testing.assert_allclose(twice.data, 2 * image.data, rtol=1e-6)
    star = optic.columns(np.zeros(2), 0.1 * lod, jnp.array([500.0]), grid)
    np.testing.assert_allclose(star.data * lod**2, 1e-10 / 0.4**2, rtol=1e-9)


@pytest.mark.parametrize(
    "defect", ["schema", "hash", "header", "negative", "duplicate", "hole"]
)
def test_delivery_corruption(tmp_path, defect):
    """Fails if auto hides malformed declarations or corrupt measured data.

    The samples are looked at 65536 at a time, and the negative one is the last of more.
    """
    m = write_delivery(tmp_path, npix=16 if defect == "negative" else 4)
    if defect == "schema":
        m["schema"] = "sinc-delivery-99"
    elif defect == "hash":
        m["planes"][0]["psf_sha256"] = "0" * 64
    elif defect in ("header", "negative"):
        with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
            if defect == "header":
                hdus[0].header["PIXSCALE"] = 0.2
            else:
                hdus[0].data[-1, -1, -1] = -1e-3
        m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    else:
        path = tmp_path / "training.csv"
        rows = path.read_text().splitlines()
        row = rows[-1].split(",")
        if defect == "duplicate":
            row[1:3] = ["0", "0"]
        else:
            row[1] = "18"
        rows[-1] = ",".join(row)
        path.write_text("\n".join(rows) + "\n")
    save_manifest(tmp_path, m)
    why = "negative or nonfinite" if defect == "negative" else None
    with pytest.raises(ValueError, match=why):
        route_interpolation(tmp_path, "auto")


def test_full_blend_photon_conversion(tmp_path):
    """Measured mean densities receive the photon and pixel-area factors once."""
    metadata = write_delivery(tmp_path, full=True)
    metadata["normalization"]["kind"] = "unocculted_peak"
    metadata["planes"][0]["photon_conversion"] = 2.0
    metadata["sample_kind"] = "mean"
    save_manifest(tmp_path, metadata)
    delivery, blend, _ = route_interpolation(tmp_path, "blend")
    assert delivery.measure == Measure.integral()
    expected = fits.getdata(tmp_path / "nodes.fits")[16 * 33 + 16] * (2.0 * 0.25**2)
    np.testing.assert_allclose(blend.create_psf(0.0, 0.0).data, expected, rtol=2e-7)


def test_product_selection(tmp_path):
    """Fails if a multi-plane manifest silently selects by list position."""
    m = write_delivery(tmp_path)
    m["diameter_convention"] = "inscribed"
    m["planes"].append(dict(m["planes"][0], id="other"))
    m["spectral_sampling"]["node_count"] = 2
    save_manifest(tmp_path, m)
    assert detect_delivery(tmp_path)["layout"] == "quadrant_rectangle"
    with pytest.raises(ValueError, match="product_id"):
        load_delivery(tmp_path, m, SincOptions())
    # A selected plane must not open another product's files.
    m["planes"][0]["psf_path"] = "nodes.fits"
    with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
        hdus[0].header["LAMBDA"] = (0.5, "um")
        hdus[0].header["D"] = (600.0, "cm")
        hdus[0].header["PIXSCALE"] = (m["pixel_scale_arcsec_xy"][0], "arcsec/pixel")
    m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    m["planes"][1]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    save_manifest(tmp_path, m)
    package = open_yip(tmp_path, product_id="other")
    from yippy import write_yip

    copied = open_yip(write_yip(tmp_path / "copied", package), product_id="other")
    assert copied.source.digest == package.source.digest
    assert copied.fits_header("offaxis_psfs") == package.fits_header("offaxis_psfs")
    chosen = load_delivery(
        copied.source.path,
        detect_delivery(copied.source.path),
        SincOptions(product_id="other"),
        package=copied,
    )
    assert package.header.offaxis_psfs.pixel_grid() == chosen.grid
    assert chosen.grid.frame.diameter_convention == "inscribed"
    np.testing.assert_array_equal(package.offaxis_psfs / 0.25**2, chosen.nodes)
    np.testing.assert_array_equal(package.offsets_xy_lod, chosen.offsets)
    assert chosen.header.pixscale_lod == 0.25
    np.testing.assert_allclose(chosen.header.lambda0_nm, 500.0, atol=1e-12)
    again = load_delivery(
        copied.source.path,
        copied._manifest,
        SincOptions(product_id="other"),
        package=copied,
    )
    np.testing.assert_array_equal(chosen.nodes, again.nodes)
    np.testing.assert_array_equal(copied.offaxis_psfs / 0.25**2, again.nodes)
    assert chosen.plane["id"] == "other"
    assert chosen.nodes.dtype == np.float32
    bad_check = dict(m["checks"][0], image_index=-1)
    with pytest.raises(ValueError, match="image_index"):
        chosen.read_images([bad_check])


def test_quadrant_native_intake(admitted):
    """Fails if manifest intake applies legacy center, mirrors or float casting."""
    grid = admitted.points.reader.grid
    assert admitted.band is None
    assert grid.products.measure == Measure.density("grid")
    assert grid.intensity.dtype == jnp.float32
    assert grid.intensity.shape == (1, 18, 18, 4, 4)
    np.testing.assert_array_equal(
        (grid.products.pixels.center_x, grid.products.pixels.center_y), [1.5, 1.5]
    )


def test_reads_units_refusals(admitted):
    """Fails on integral/mean conversion, clipped sinc output or NaN acceptance."""
    points = admitted.points
    # Use the same compiled sinc sum to isolate the per-pixel unit conversion.
    direct = eqx.filter_jit(points.reader.read)(jnp.array([0.07, -0.04]), jnp.int32(0))
    read = points.create_psfs_with_info([0.07, np.nan], [-0.04, 0.0])
    np.testing.assert_allclose(
        read.intensity[0], direct.intensity * 0.25**2, atol=1e-18
    )
    np.testing.assert_array_equal(read.selected_backend, [1, 1])
    np.testing.assert_array_equal(read.accepted, [True, False])
    assert int(read.reason_bits[1]) & int(Reason.NONFINITE_QUERY)
    # Replacing leaves here tests the conversion operator only. Public reuse
    # requires fresh admission and evidence for changed samples.
    signed = eqx.tree_at(
        lambda b: b.reader.grid.intensity, points, -points.reader.grid.intensity
    )
    np.testing.assert_allclose(
        signed.create_psf(0.07, -0.04).data, -direct.intensity, atol=1e-18
    )
    # A refused source has no place and its image is exactly zero, not NaN.
    image, placed, _ = eqx.filter_jit(admitted.read_point)(jnp.nan, 0.0)
    assert not placed and np.all(image.data == 0.0)
    assert points.create_psfs_with_info([], []).intensity.shape == (0, 4, 4)


@pytest.mark.parametrize("defect", ["missing", "failed", "declaration", "center"])
def test_quadrant_precedence(tmp_path, defect):
    """Fails if rejected quadrant data can escape through auto or blend."""
    m = write_delivery(tmp_path)
    if defect == "missing":
        m["mirror_checks"] = []
    elif defect == "failed":
        with fits.open(tmp_path / "mirror.fits", mode="update") as hdus:
            hdus[0].data *= 2
        for record in m["mirror_checks"]:
            record["psf_sha256"] = file_sha256(tmp_path / "mirror.fits")
    elif defect == "declaration":
        m["reflection"]["x_mirror"] = False
    else:
        m["detector_center_xy"] = [2.0, 2.0]
    save_manifest(tmp_path, m)
    expected = {
        "missing": Reason.SYMMETRY_CHECK_MISSING,
        "failed": Reason.SYMMETRY_CHECK_FAILED,
        "declaration": Reason.SYMMETRY_UNSUPPORTED,
    }
    if defect == "center":
        with pytest.raises(ValueError, match=r"Conflicting|midpoint") as caught:
            route_interpolation(tmp_path, "auto")
        assert not isinstance(caught.value, sc.AdmissionRefused)
    else:
        with pytest.raises(sc.AdmissionRefused) as caught:
            route_interpolation(tmp_path, "auto")
        assert caught.value.reason_bits & int(expected[defect])
        assert not caught.value.reason_bits & int(Reason.FALLBACK_USED)
    with pytest.raises(ValueError, match="midpoint-aware"):
        route_interpolation(tmp_path, "blend")


def test_independent_checks(tmp_path):
    """Fails if independent images join training or empirical units are lost."""
    write_delivery(tmp_path)
    _, backend, info = route_interpolation(tmp_path, "sinc")
    assert backend.reader.grid.intensity.shape[1:3] == (18, 18)
    assert len(info.receipt.empirical_absolute) == 1
    result = backend.create_psf_with_info(0.07, -0.04)
    truth = fits.getdata(tmp_path / "checks.fits")[0]
    np.testing.assert_allclose(
        result.empirical_max_abs,
        np.max(np.abs(np.asarray(result.intensity) - truth)),
        rtol=1e-12,
        # Admission and compiled contraction can differ by a few pixel ULPs.
        atol=8 * np.spacing(np.float64(truth.max())),
    )


def test_auto_fallback(tmp_path):
    """Fails if auto ignores its allowlist or mixes branches, or does not say so.

    Every read that fell back says that it did, whether the reader refused the whole
    table or one place. A pixel that is no number refuses the image.
    """
    m = write_delivery(tmp_path, full=True)
    _, backend, info = route_interpolation(tmp_path, "auto")
    assert info.effective == "sinc"
    result = backend.create_psfs_with_info(jnp.array([0.07, 0.2, np.nan]), jnp.zeros(3))
    np.testing.assert_array_equal(result.selected_backend, [1, 0, 1])
    np.testing.assert_array_equal(result.accepted, [True, True, False])
    fell_back = np.asarray(result.reason_bits) & int(Reason.FALLBACK_USED) != 0
    np.testing.assert_array_equal(fell_back, [False, True, False])
    assert int(result.reason_bits[1]) & int(Reason.OUTSIDE_DOMAIN)
    small_memory = SincOptions(memory=sc.MemoryBudget(1, 1, 1, 1))
    _, _, memory_info = route_interpolation(tmp_path, "auto", small_memory)
    assert memory_info.reasons == ("MEMORY_LIMIT",)
    with pytest.raises(sc.MemoryLimit):
        route_interpolation(tmp_path, "sinc", small_memory)
    m["support_extent_D"] = [2.0, 2.0]
    save_manifest(tmp_path, m)
    _, fallback, info = route_interpolation(tmp_path, "auto")
    assert info.effective == "blend"
    assert "NYQUIST_FAIL" in info.reasons
    read = fallback.create_psf_with_info(0.0, 0.0)
    assert read.accepted and read.status == Status.FALLBACK and not read.sampling_ok
    assert int(read.reason_bits) & int(Reason.FALLBACK_USED)
    assert int(read.reason_bits) & int(Reason.NYQUIST_FAIL)
    lost = fallback.create_psf_with_info(np.nan, 0.0)
    assert not lost.accepted and lost.status == Status.REFUSED
    assert int(lost.reason_bits) & int(Reason.NONFINITE_QUERY)
    damaged = eqx.tree_at(
        lambda b: b.blend_nodes,
        fallback,
        replace_fn=lambda nodes: nodes.at[:, 1, 2].set(jnp.nan),
    )
    refused = damaged.create_psf_with_info(0.0, 0.0)
    assert not refused.accepted and np.all(np.isnan(refused.intensity))
    with pytest.raises(sc.AdmissionRefused):
        route_interpolation(tmp_path, "sinc")


def test_auto_and_explicit_sinc_admit_in_float64(tmp_path, precision):
    """Both construction routes must select the sinc reader and accept the origin."""
    write_delivery(tmp_path, full=True)
    for requested in ("auto", "sinc"):
        _, backend, info = route_interpolation(tmp_path, requested)
        assert info.effective == "sinc"
        assert not info.reasons
        result = backend.create_psf_with_info(0.0, 0.0)
        assert result.accepted
        assert result.intensity.dtype == precision


@pytest.mark.parametrize(
    "unit", ["deg", "rad", "arcsec", "mas", "lambda/D", "lod", "", "absent"]
)
def test_header_explicit_angular_units(tmp_path, unit):
    """Equivalent angular header pitches agree after explicit conversion."""
    m = write_delivery(tmp_path, full=True)
    radians = 0.25 * (500e-9 / 6.0)
    values = {
        "deg": radians * (180 / np.pi),
        "rad": radians,
        "arcsec": m["pixel_scale_arcsec_xy"][0],
        "mas": m["pixel_scale_arcsec_xy"][0] * 1000,
        "lambda/D": 0.25,
        "lod": 0.25,
        "": 0.25,
        "absent": 0.25,
    }
    with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
        del hdus[0].header["PIXSCALE"]
        if unit == "absent":
            hdus[0].header["PIXSCALE"] = values[unit]
        else:
            hdus[0].header["PIXSCALE"] = (values[unit], unit + "/pixel" if unit else "")
    m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    save_manifest(tmp_path, m)
    assert load_delivery(tmp_path, m, SincOptions()).header.pixscale_lod == 0.25


@pytest.mark.parametrize("unit", ["deg/pixel", "furlongs"])
def test_header_invalid_angular_units(tmp_path, unit):
    """Fails if conflicting degrees or unknown nonempty units are accepted."""
    m = write_delivery(tmp_path, full=True)
    with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
        hdus[0].header["PIXSCALE"] = (0.25, unit)
    m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    save_manifest(tmp_path, m)
    with pytest.raises(ValueError, match=r"PIXSCALE|unit"):
        route_interpolation(tmp_path, "auto")


@pytest.mark.parametrize(
    "gate",
    [
        "memory",
    ],
)
@pytest.mark.parametrize(
    "defect",
    [
        "check_hash",
        "domain",
        "reflection",
        "mirror_hash",
        "index",
        "psf_hash",
        "header",
        "duplicate",
        "hole",
        "row",
        "coordinates",
    ],
)
def test_validation_precedes_fallback(tmp_path, gate, defect):
    """Resource routing cannot hide corrupt declarations or independent files."""
    m = write_delivery(tmp_path, full=True)
    if defect == "psf_hash":
        m["planes"][0]["psf_sha256"] = "0" * 64
    elif defect == "header":
        with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
            hdus[0].header["PIXSCALE"] = (0.2, "lambda/D/pixel")
        m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    elif defect in ("duplicate", "hole", "row", "coordinates"):
        path = tmp_path / "training.csv"
        rows = path.read_text().splitlines()
        final = rows[-1].split(",")
        if defect == "duplicate":
            final[1:3] = rows[-2].split(",")[1:3]
        elif defect == "hole":
            final[1] = "18"
        elif defect == "row":
            final[0] = "0"
        else:
            final[3] = "99.0"
        rows[-1] = ",".join(final)
        path.write_text("\n".join(rows) + "\n")
    elif defect == "check_hash":
        m["checks"][0]["psf_sha256"] = "0" * 64
    elif defect == "domain":
        m["served"]["bounds_lod"][0] = [0.1, -0.1]
    elif defect == "reflection":
        m["reflection"] = {"kind": "bad"}
    elif defect == "mirror_hash":
        m["mirror_checks"] = [dict(m["checks"][0], base_index=0, psf_sha256="0" * 64)]
    else:
        m["checks"][0]["image_index"] = -1
    save_manifest(tmp_path, m)
    options = (
        SincOptions(memory=sc.MemoryBudget(1, 1, 1, 1)) if gate == "memory" else None
    )
    with pytest.raises(ValueError):
        route_interpolation(tmp_path, "auto", options)


@pytest.mark.parametrize(
    "field",
    [
        "coordinate_model",
        "diameter_convention",
        "optical_state",
        "premises",
        "support_extent_D",
        "support_evidence",
        "sampling_min_wavelength_m",
        "served",
    ],
)
def test_missing_admission_metadata(tmp_path, field):
    """Absent physical claims route auto with METADATA_MISSING, never KeyError."""
    m = write_delivery(tmp_path, full=True)
    del (m["planes"][0] if field == "sampling_min_wavelength_m" else m)[field]
    save_manifest(tmp_path, m)
    _, backend, info = route_interpolation(tmp_path, "auto")
    assert info.reasons == ("METADATA_MISSING",)
    assert backend.create_psf_with_info(0.0, 0.0).accepted
    with pytest.raises(sc.AdmissionRefused) as caught:
        route_interpolation(tmp_path, "sinc")
    assert caught.value.reason_bits == int(Reason.METADATA_MISSING)


def test_campaign_claim_refuses(tmp_path):
    """A failed explicit campaign claim needs a revised manifest to proceed."""
    m = write_delivery(tmp_path, full=True)
    m["spectral_sampling"]["campaign_sampling_min_m"] = 450e-9
    save_manifest(tmp_path, m)
    with pytest.raises(ValueError, match=r"campaign.*revised manifest"):
        route_interpolation(tmp_path, "auto")
    m["spectral_sampling"]["campaign_sampling_min_m"] = None
    save_manifest(tmp_path, m)
    assert route_interpolation(tmp_path, "auto")[2].effective == "sinc"


@pytest.mark.parametrize(
    "measure,factor", [("point", 2.0), ("integral", 2.0), ("mean", 0.125)]
)
def test_intake_finite_error_units(tmp_path, measure, factor):
    """Real intake scales nonzero finite empirical residuals with pixel values."""
    m = write_delivery(tmp_path)
    _, reference, _ = route_interpolation(tmp_path, "sinc")
    raw = reference.create_psf_with_info(0.07, -0.04)
    assert np.isfinite(raw.empirical_max_abs) and raw.empirical_max_abs > 0
    m["sample_kind"] = measure
    m["normalization"]["kind"] = "unocculted_peak"
    m["normalization"]["denominator_definition"] = "Full incident reference intensity"
    m["planes"][0]["photon_conversion"] = 2.0
    save_manifest(tmp_path, m)
    _, backend, info = route_interpolation(tmp_path, "sinc")
    converted = backend.create_psf_with_info(0.07, -0.04)
    image = backend.create_psf(0.07, -0.04)
    expected_measure = (
        Measure.density("grid") if measure == "point" else Measure.integral()
    )
    assert image.measure == expected_measure == backend.reader.grid.products.measure
    np.testing.assert_allclose(
        image.integrated().data, raw.intensity * factor, rtol=1e-14
    )
    np.testing.assert_allclose(converted.intensity, raw.intensity * factor, rtol=1e-14)
    np.testing.assert_allclose(
        converted.empirical_max_abs, raw.empirical_max_abs * factor, rtol=1e-12
    )
    retained = dict(info.receipt.provenance)["manifest"]
    assert json.loads(retained) == m
    assert info.receipt.offset_dtype == "float64"
    assert all(info.receipt.axis_exact)


def test_original_offset_precision(tmp_path):
    """The core receipt retains the delivered float32 offset precision."""
    m = write_delivery(tmp_path)
    path = tmp_path / "offsets.fits"
    values = fits.getdata(path).astype(np.float32)
    fits.writeto(path, values, overwrite=True)
    m["planes"][0]["offsets_sha256"] = file_sha256(path)
    save_manifest(tmp_path, m)
    _, backend, info = route_interpolation(tmp_path, "sinc")
    assert info.receipt.offset_dtype == "float32"
    assert info.receipt.offset_tolerance_xy[0] > 1e-6
    assert backend.create_psf_with_info(0.07, -0.04).accepted


@pytest.mark.parametrize(
    "gate",
    [
        "normal",
        "blend",
        "memory",
        "metadata",
        "sampling",
    ],
)
@pytest.mark.parametrize(
    "defect",
    [
        "normalization",
        "support",
        "external_evidence",
        "peak_zero",
        "peak_negative",
        "peak_inf",
        "peak_nan",
        "entrance_tilt_model",
        "fixed_linear_optics",
        "fixed_detector_registration",
        "fixed_pixel_response",
        "source_independent_normalization",
        "source_independent_spectral_weights",
        "false_with_missing_support",
        "wavelength_inf",
        "wavelength_overflow",
        "negative_subnormal",
        "empty_product_id",
        "band_edges",
        "check_domain",
        "check_stencil",
    ],
)
def test_admission_declaration_errors(tmp_path, gate, defect):
    """Fails if a fallback masks hard invalid evidence or a physical conflict."""
    m = write_delivery(tmp_path, full=True)
    if defect == "normalization":
        m["normalization"]["kind"] = "unknown_reference"
    elif defect == "support":
        m["support_extent_D"] = [1.0]
    elif defect == "external_evidence":
        m["premises"]["fixed_linear_optics"]["evidence"] = 2
    elif defect.startswith("peak_"):
        m["checks"][0]["local_peak_reference"] = {
            "peak_zero": 0.0,
            "peak_negative": -1.0,
            "peak_inf": np.inf,
            "peak_nan": np.nan,
        }[defect]
    elif defect == "false_with_missing_support":
        m["premises"]["source_independent_spectral_weights"]["value"] = False
        del m["support_evidence"]
    elif defect in ("wavelength_inf", "wavelength_overflow"):
        wavelength = np.inf if defect == "wavelength_inf" else 1e308
        m["planes"][0]["wavelength_m"] = wavelength
        m["planes"][0]["shortest_contributing_m"] = wavelength
        m["planes"][0]["band_edges_m"] = [wavelength, wavelength]
        m["spectral_sampling"]["shortest_contributing_m"] = wavelength
        if defect == "wavelength_overflow":
            with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
                hdus[0].header["MINLAM"] = (wavelength, "m")
                hdus[0].header["MAXLAM"] = (wavelength, "m")
            m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    elif defect == "negative_subnormal":
        with fits.open(tmp_path / "nodes.fits", mode="update") as hdus:
            hdus[0].data.view(">u4")[0, 0, 0] = 0x80000001
        m["planes"][0]["psf_sha256"] = file_sha256(tmp_path / "nodes.fits")
    elif defect == "empty_product_id":
        m["planes"][0]["id"] = ""
        m["checks"][0]["plane_id"] = ""
    elif defect == "band_edges":
        m["planes"][0]["band_edges_m"] = [400e-9, 600e-9]
    elif defect == "check_domain":
        m["checks"][0]["source_lod_xy"] = [0.2, 0.0]
    elif defect == "check_stencil":
        m["checks"][0]["source_lod_xy"] = [0.5, 0.0]
        m["served"]["bounds_lod"] = [[-0.6, 0.6], [-0.6, 0.6]]
    else:
        m["premises"][defect]["value"] = False
    if gate == "metadata":
        del m["coordinate_model"]
    elif gate == "sampling" and defect != "support":
        m["support_extent_D"] = [2.0, 2.0]
    save_manifest(tmp_path, m)
    options = (
        SincOptions(memory=sc.MemoryBudget(1, 1, 1, 1)) if gate == "memory" else None
    )
    with pytest.raises(ValueError):
        route_interpolation(tmp_path, "blend" if gate == "blend" else "auto", options)


@pytest.mark.medium
@pytest.mark.parametrize("peak", ["absent", None, 0.001])
def test_peak_reference_controls(tmp_path, peak):
    """Fails if unknown or positive peak evidence prevents admission or fallback.

    Cold independent-check admission and finite reads cover the available routes.
    """
    m = write_delivery(tmp_path, full=True)
    if peak == "absent":
        del m["checks"][0]["local_peak_reference"]
    else:
        m["checks"][0]["local_peak_reference"] = peak
    gates = ["blend", "memory", "metadata", "sampling", "normal"]
    for gate in gates:
        metadata = copy.deepcopy(m)
        if gate == "metadata":
            del metadata["coordinate_model"]
        elif gate == "sampling":
            metadata["support_extent_D"] = [2.0, 2.0]
        save_manifest(tmp_path, metadata)
        options = (
            SincOptions(memory=sc.MemoryBudget(1, 1, 1, 1))
            if gate == "memory"
            else None
        )
        _, backend, info = route_interpolation(
            tmp_path, "blend" if gate == "blend" else "auto", options
        )
        assert info.effective == ("sinc" if gate == "normal" else "blend")
        result = backend.create_psf_with_info(0.0, 0.0)
        assert result.accepted and np.isfinite(result.intensity).all()


def test_override_domain_excludes_unreadable_checks(tmp_path):
    """A narrower caller domain excludes, rather than rejects, delivered checks."""
    m = write_delivery(tmp_path, full=True)
    save_manifest(tmp_path, m)
    check_ids = [r["id"] for r in m["checks"]]
    # No absolute binary32 x coordinate lies strictly between these edges.
    x = np.array([0.0300000001, 0.0300000002])
    narrow = sc.Domain("box", "closed", [[x[0], -0.05], [x[1], 0.05]], [0, 0])
    _, backend, info = route_interpolation(tmp_path, "sinc", SincOptions(domain=narrow))
    provenance = dict(info.receipt.provenance)
    excluded = json.loads(provenance["excluded_checks"])
    assert excluded and set(excluded) <= set(check_ids)
    result = backend.create_psf_with_info(x[0], 0.0)
    assert bool(result.accepted)
    batch = backend.create_psfs_with_info(x, np.zeros(2))
    np.testing.assert_array_equal(batch.accepted, [True, True])
    assert not bool(
        backend.create_psf_with_info(np.nextafter(x[0], -np.inf), 0.0).accepted
    )


def test_delivery_blend_angular_wrap_with_float32_offsets(tmp_path):
    """At the negative x-axis, a float64 read uses the full angular period.

    The reference uses the stored binary32 samples and offsets widened before
    arithmetic. For pitch p = float32(0.38), the bracketing rings have radii
    p and sqrt(2)*p. In each ring the angular span is pi/2. Two windows cover
    pixel (y=1, x=0), centered originally at (-p, 0) and (-p, p). The moved value
    of each is the sum of its 16 samples times a sinc for each axis, taken in 40
    digits. A periodic transform of 16 points falls 0.63 percent below it and one
    of 64 points 3e-4, and from 256 points on they agree to 5e-6. Allow 128
    roundings at the reference pixel scale.
    """
    manifest = write_delivery(tmp_path, full=True)
    offsets = tmp_path / "offsets.fits"
    with fits.open(offsets, mode="update") as hdus:
        hdus[0].data = hdus[0].data.astype(np.float32)
    manifest["planes"][0]["offsets_sha256"] = file_sha256(offsets)
    manifest["checks"] = []
    save_manifest(tmp_path, manifest)
    _, backend, _ = route_interpolation(tmp_path, "blend")
    read = backend.create_psf_with_info(-0.443123456789, -1.678123456789e-9)
    assert read.accepted and read.intensity.dtype == np.float64
    pixel = 0.0202748987389540427 * 0.25**2
    atol = float(ulps(128, pixel))
    np.testing.assert_allclose(read.intensity[1, 0], pixel, rtol=0, atol=atol)
