"""Write EXOSIMS FITS files and AYO CSV files from the images of an optic.

Both exports ask the optic for images and measure them here, so they take a
``TableOptics`` or any other optic. At each separation the throughput is the light of a
point at ``(separation, 0)`` inside a circle about it. The leakage is the light of a
centered star inside the same circle, averaged over position angle. The sky transmission
is the radial mean of the image of an even sky.
"""

import csv
import json
from pathlib import Path

import astropy.io.fits as pyfits
import numpy as np
from hwoutils.constants import arcsec2rad, um2nm
from hwoutils.map_coordinates import map_coordinates
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.light import is_unknown
from optixstuff.radial import radial_profile
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root_scalar
from scipy.signal import fftconvolve

from .logger import logger
from .table import TableOptics

_PITCH_LOD = 0.25
"""Pitch of the images of an optic that has no pixels of its own, in lambda/D."""

_FINER = 8
"""Points for each pixel, on each side, of the map of the light inside a circle."""

_ARC_LOD = 0.25
"""Largest step along a ring, in lambda/D."""


class _Circle:
    """The light inside a circle about any place of a map of light.

    The map is band limited, so its Fourier series reads it on ``_FINER`` points for
    each pixel, and the circle weighs each point by the share of its cell inside.
    """

    def __init__(self, grid, radius_lod, wavelength_nm, lod):
        """Prepare the points and the weights of a circle for the maps of a grid."""
        pitch = grid.step / lod
        self.step = pitch / _FINER
        x, y = (np.asarray(axis, dtype=float) / lod for axis in grid.coordinates())
        self.x0 = x[0, 0] - pitch / 2 + self.step / 2
        self.y0 = y[0, 0] - pitch / 2 + self.step / 2
        offset = (1 / _FINER - 1) / 2
        # Rows of the discrete Fourier transform read at the centers of the fine cells.
        self.by, self.bx = (
            np.exp(
                2j
                * np.pi
                * np.outer(np.arange(n * _FINER) / _FINER + offset, np.fft.fftfreq(n))
            )
            / n
            for n in grid.shape
        )
        half = int(np.ceil(radius_lod / self.step)) + 1
        frame = grid.frame
        small = PixelGrid.regular(
            (2 * half + 1, 2 * half + 1),
            self.step * lod,
            "arcsec",
            frame=frame,
        )
        weights = Circular(radius_lod).weights_on(
            small, np.array([half, half], dtype=float), wavelength_nm=wavelength_nm
        )
        self.weights = np.asarray(weights.weights, dtype=float) * self.step**2
        self.pitch = pitch

    def map(self, density):
        """The light inside the circle about each point of a density per lod^2."""
        fine = np.real(self.by @ np.fft.fft2(density) @ self.bx.T)
        return fftconvolve(fine, self.weights, mode="same")

    def at(self, circles, x, y):
        """Read such a map at places in lambda/D."""
        coords = np.stack([(y - self.y0) / self.step, (x - self.x0) / self.step])
        return np.asarray(
            map_coordinates(circles, coords, order=3, mode="constant", cval=0.0),
            dtype=float,
        )


def _images(optics, wavelength_nm, separations_lod):
    """The grid of the images and the default separations of an optic."""
    lod = optics.lod_arcsec(wavelength_nm)
    if isinstance(optics, TableOptics):
        grid = optics.table.grid.to_arcsec(wavelength_nm)
        sky = optics.table.sky.grid.to_arcsec(wavelength_nm)
        if separations_lod is None:
            x, y = optics.table.offsets_xy_lod.values.T
            half = (min(grid.shape) - 1) / 2 * grid.step / lod
            cut = y == y[np.argmin(np.abs(y))]
            placed = (x >= optics._first_offsets[0]) & (x <= half)
            separations_lod = np.unique(x[cut & placed])
    elif separations_lod is None:
        raise ValueError("give separations_lod for an optic that is not a table")
    separations = np.asarray(separations_lod, dtype=float)
    if not isinstance(optics, TableOptics):
        half = separations.max() + 4.0
        n = 2 * int(np.ceil(half / _PITCH_LOD)) + 1
        frame = Frame(wavelength_nm, optics.diameter_m, "circumscribed")
        grid = sky = PixelGrid.regular((n, n), _PITCH_LOD * lod, "arcsec", frame=frame)
    return grid, sky, separations


def _measure(
    optics,
    wavelength_nm,
    separations_lod,
    radius_lod,
    diameter_arcsec,
    *,
    default=False,
):
    """Measure the images of an optic at separations, all in float64 on the host.

    Returns:
        The separations in lambda/D, a dict of the curves and the pitches in lambda/D
        of the images and of the sky.
    """
    if wavelength_nm is None:
        band = getattr(optics, "band", None)
        if band is None:
            raise ValueError("give the wavelength of an optic without a band")
        wavelength_nm = band.center_nm
    lod = optics.lod_arcsec(wavelength_nm)
    default = default or separations_lod is None
    grid, sky_grid, separations = _images(optics, wavelength_nm, separations_lod)
    if diameter_arcsec is None:
        diameter_arcsec = 0.0
        if isinstance(optics, TableOptics):
            smallest = np.asarray(optics.table.stars.diameters_lod).min()
            diameter_arcsec = float(smallest) * optics.lod_arcsec(wavelength_nm)
    nodes = np.array([wavelength_nm])
    circle = _Circle(grid, radius_lod, wavelength_nm, lod)

    x, y = (np.asarray(axis) / lod for axis in grid.coordinates())

    def density(offset, diameter):
        """The image of a source as light per lod^2, and where it is unknown.

        The image is None if it is unknown in the circle around the source.
        """
        image = optics.columns(offset, diameter, nodes, grid)
        column, row = (round(float(v)) for v in grid.unit_to_pixel(*offset))
        inside = 0 <= row < grid.shape[0] and 0 <= column < grid.shape[1]
        unknown = np.asarray(is_unknown(image.status)).reshape(grid.shape)
        near = np.hypot(x - offset[0] / lod, y - offset[1] / lod) <= radius_lod
        if not inside or np.any(unknown & near):
            return None, unknown
        data = np.asarray(image.data, dtype=float).reshape(grid.shape) * lod**2
        return data, unknown

    star, unknown = density([0.0, 0.0], diameter_arcsec)
    if star is None:
        raise ValueError("the optic has no image of this star")
    star, dark = circle.map(star), np.hypot(x, y)[unknown]
    throughput = np.full(separations.size, np.nan)
    leakage = np.empty(separations.size)
    for i, s in enumerate(separations):
        planet, _ = density([s * lod, 0.0], None)
        # The light of the star is averaged over circles all around it.
        if planet is None or np.any(np.abs(dark - s) <= radius_lod):
            if not default:
                raise ValueError(
                    f"the optic has no image of a source at {s:g} lambda/D"
                )
            continue
        light = circle.at(circle.map(planet), np.array([s]), np.zeros(1))[0]
        throughput[i] = max(light, 0.0)
        count = max(16, int(np.ceil(2 * np.pi * s / _ARC_LOD)))
        angle = 2 * np.pi * np.arange(count) / count
        leakage[i] = circle.at(star, s * np.cos(angle), s * np.sin(angle)).mean()
    held = np.isfinite(throughput)
    separations, throughput = separations[held], throughput[held]
    leakage, pitch = leakage[held], circle.pitch
    # A sky of 1 per arcsec^2 gives the transmission itself.
    sky = optics.uniform(np.array([arcsec2rad**-2]), nodes, sky_grid)
    transmission = np.asarray(sky.data, dtype=float).reshape(sky_grid.shape)
    valid = ~np.asarray(is_unknown(sky.status)).reshape(sky_grid.shape)
    valid &= np.isfinite(transmission)

    def profile(data):
        return radial_profile(
            Image(data, sky_grid, (), Measure.density("grid"), "transmission")
        )

    radii, means, counts = profile(np.where(valid, transmission, 0.0))
    _, fraction, _ = profile(valid.astype(transmission.dtype))
    held = (np.asarray(counts) > 0) & (np.asarray(fraction) > 0)
    if not np.any(held):
        raise ValueError("unknown sky transmission")
    means = np.asarray(means)[held] / np.asarray(fraction)[held]
    sky_pitch = sky_grid.step / lod
    curves = {
        "throughput": throughput,
        "leakage": leakage,
        "core_area": np.full(separations.size, np.pi * radius_lod**2),
        "occ_trans": np.interp(separations * lod, np.asarray(radii)[held], means),
    }
    return separations, curves, wavelength_nm, pitch, sky_pitch


def _inner_working_angle(separations, throughput):
    """The separation at which the throughput rises to half of its largest value.

    It is the first separation if the throughput is that large there already. The angle
    then lies at that separation or closer in.
    """
    half = np.max(throughput) / 2
    right = int(np.argmax(throughput >= half))
    if right == 0 or throughput[right] == half:
        return float(separations[right])
    fit = PchipInterpolator(separations, throughput)
    ends = separations[right - 1], separations[right]
    return float(root_scalar(lambda s: fit(s) - half, bracket=ends).root)


def _contrast(curves):
    """The leakage over the throughput, and 1e20 where no light of a planet arrives."""
    tau = curves["throughput"]
    return np.where(tau > 0, curves["leakage"] / np.where(tau > 0, tau, 1.0), 1e20)


def _refuse_dark(separations, leakage):
    """Refuse a separation where the leakage of the star is not positive."""
    bad = ~(np.isfinite(leakage) & (leakage > 0))
    if np.any(bad):
        raise ValueError(
            "the export found nonpositive or nonfinite stellar leakage at "
            f"separations (lambda/D) {separations[bad].tolist()}"
        )


def export_exosims(
    optics,
    units: str = "LAMBDA/D",
    *,
    output_dir,
    separations_lod=None,
    wavelength_nm: float | None = None,
    aperture_radius_lod: float = 0.7,
    stellar_diameter_arcsec: float | None = None,
    name: str | None = None,
) -> dict:
    """Write the EXOSIMS files of an optic.

    ``arcsec`` converts both separation and aperture area. The core-mean-intensity
    file holds the mean stellar flux fraction per image pixel inside the circle. The
    inner working angle is read between the separations of the files, so a few
    separations give a coarse one, and it is the first of them if the throughput is
    half of its largest value there already. Array extent is not an outer working angle
    and is not exported as one.

    Args:
        optics: A ``TableOptics``, or another optic that gives images.
        units: Angle units of the files, ``"LAMBDA/D"`` or ``"arcsec"``
            (case-insensitive).
        output_dir: Directory to write into.
        separations_lod: Separations in lambda/D. None, for a table, uses its offsets
            along +x that lie on its images.
        wavelength_nm: Wavelength in nm; None uses the center of the optic's band.
        aperture_radius_lod: Radius of the photometric circle in lambda/D.
        stellar_diameter_arcsec: Diameter of the star. None uses zero, or the smallest
            diameter that a table holds.
        name: Name of the system in ``specs.json``; None uses the folder of a table's
            package, or the class of the optic.

    Returns:
        The ``specs.json`` content: pupil diameter in m, obscuration fraction and the
        starlight suppression system entry.

    Raises:
        ValueError: The units are unsupported, the optic has no image of a source at
            a separation, or the stellar leakage is not positive there.
    """
    if units.upper() not in ("LAMBDA/D", "ARCSEC"):
        raise ValueError("units must be 'LAMBDA/D' or 'arcsec'")
    units = "arcsec" if units.lower() == "arcsec" else "LAMBDA/D"
    separations, curves, nm, pitch, sky_pitch = _measure(
        optics,
        wavelength_nm,
        separations_lod,
        aperture_radius_lod,
        stellar_diameter_arcsec,
    )
    _refuse_dark(separations, curves["leakage"])
    scale = optics.lod_arcsec(nm) if units == "arcsec" else 1.0
    if optics.open_share is None:
        raise ValueError("the optic does not say what share of its disk is open")
    obscured = 1.0 - float(optics.open_share)
    if name is None:
        name = (
            optics.table.name
            if isinstance(optics, TableOptics)
            else type(optics).__name__
        )
    band = getattr(optics, "band", None)
    width_nm = band.width_nm if band is not None and band.width_nm else None
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    header = pyfits.Header()
    header["LAMBDA"] = (nm / um2nm, "Wavelength in micrometers")
    header["D"] = (optics.diameter_m, "Telescope diameter in meters")
    header["OBSCURED"] = (obscured, "Obscuration fraction")
    header["UNITS"] = (units, "Angular units")
    header["APERRULE"] = ("Circular", "Photometric weighting rule")
    header["LEAKRULE"] = ("aperture_ring_mean", "Stellar leakage averaging rule")
    header["RADLOD"] = (aperture_radius_lod, "Aperture radius in lambda/D")
    if width_nm is not None:
        header["DELTALAM"] = (width_nm / um2nm, "Bandpass width in micrometers")

    pixels = np.pi * aperture_radius_lod**2 / pitch**2
    files = {
        "core_thruput": curves["throughput"],
        "core_area": curves["core_area"] * scale**2,
        "raw_contrast": _contrast(curves),
        "core_mean_intensity": curves["leakage"] / pixels,
        "occ_trans": curves["occ_trans"],
    }
    for filename, values in files.items():
        card = header.copy()
        step = sky_pitch if filename == "occ_trans" else pitch
        card["PIXSCALE"] = (step * scale, f"Pixel pitch [{units}/pixel]")
        if filename == "core_mean_intensity":
            card["BUNIT"] = "stellar flux fraction/pixel"
        elif filename == "core_area":
            card["BUNIT"] = "arcsec2" if units == "arcsec" else "lod2"
        pyfits.PrimaryHDU(
            np.column_stack((separations * scale, values)), header=card
        ).writeto(directory / f"{filename}.fits", overwrite=True)

    specs = {
        "pupilDiam": optics.diameter_m,
        "obscurFac": obscured,
        "starlightSuppressionSystems": [
            {
                "name": name,
                "lam": nm,
                "deltaLam": width_nm,
                "occ_trans": "occ_trans.fits",
                "core_thruput": "core_thruput.fits",
                "core_mean_intensity": "core_mean_intensity.fits",
                "core_platescale": pitch * scale,
                "core_platescale_units": units,
                "core_area": "core_area.fits",
                "IWA": _inner_working_angle(separations, curves["throughput"]) * scale,
                "input_angle_units": units,
            }
        ],
    }
    with open(directory / "specs.json", "w") as stream:
        json.dump(specs, stream, indent=2)
    logger.info(f"EXOSIMS files saved to {directory}")
    return specs


def export_ayo_csv(
    optics,
    output_path,
    ppf: float,
    *,
    separation_min_lod: float = 0.125,
    separation_max_lod: float = 32.0,
    separation_step_lod: float = 0.25,
    contrast_floor: float | None = None,
    separations_lod=None,
    wavelength_nm: float | None = None,
    aperture_radius_lod: float = 0.7,
    stellar_diameter_arcsec: float | None = None,
) -> Path:
    """Write the AYO columns of an optic.

    The contrast is the leakage of the star inside the circle over the throughput. The
    noise floor is this contrast over ``ppf``, the post-processing factor the caller
    assumes, after any contrast floor. Skytrans is the radial sky transmission.
    Seventeen significant digits keep float64 values through a CSV round trip.

    Args:
        optics: A ``TableOptics``, or another optic that gives images.
        output_path: Path of the CSV file to write.
        ppf: Post-processing factor by which the noise-floor column divides the
            contrast.
        separation_min_lod: First separation of the default grid, in lambda/D.
        separation_max_lod: Last separation of the default grid, in lambda/D.
        separation_step_lod: Spacing of the default grid, in lambda/D.
        contrast_floor: Optional lower bound applied to the contrast column.
        separations_lod: Explicit separations in lambda/D; None uses the default grid,
            which for a table stops at the edge of its images.
        wavelength_nm: Wavelength in nm; None uses the center of the optic's band.
        aperture_radius_lod: Radius of the photometric circle in lambda/D.
        stellar_diameter_arcsec: As for ``export_exosims``.

    Returns:
        The path of the CSV file.

    Raises:
        ValueError: The optic has no image of a source at a separation.
    """
    if not np.isfinite(ppf) or ppf <= 0:
        raise ValueError("ppf must be finite and positive")
    default = separations_lod is None
    if default:
        separations_lod = np.arange(
            separation_min_lod,
            separation_max_lod + 1e-9 * separation_step_lod,
            separation_step_lod,
        )
        if isinstance(optics, TableOptics):
            grid = optics.table.grid
            half = (min(grid.shape) - 1) / 2 * grid.step
            end = min(half, optics.table.offsets_xy_lod[:, 0].max())
            placed = separations_lod >= optics._first_offsets[0]
            separations_lod = separations_lod[placed & (separations_lod <= end)]
    separations, curves, *_ = _measure(
        optics,
        wavelength_nm,
        separations_lod,
        aperture_radius_lod,
        stellar_diameter_arcsec,
        default=default,
    )
    contrast = _contrast(curves)
    if contrast_floor is not None:
        contrast = np.maximum(contrast, contrast_floor)
    columns = np.column_stack(
        (
            separations,
            contrast,
            contrast / ppf,
            curves["throughput"],
            curves["occ_trans"],
        )
    )
    output_path = Path(output_path)
    with open(output_path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Sep (l/D)",
                "Contrast (for a point source)",
                "Noise floor (point source 1-sigma)",
                "Core throughput",
                "Skytrans",
            ]
        )
        writer.writerows([format(value, ".17g") for value in row] for row in columns)
    logger.info(f"AYO-format CSV saved to {output_path}")
    return output_path
