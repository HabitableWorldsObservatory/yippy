"""Module for handling FITS header data."""

import re
from dataclasses import dataclass

import astropy.units as u
from astropy.io import fits
from optixstuff.grids import Frame, PixelGrid

from .logger import logger


@dataclass(frozen=True)
class HeaderData:
    """FITS package metadata as plain numbers, each name stating its unit.

    Lengths, wavelengths and angles are converted once, when the header is read,
    from the unit that the card comment names.

    xcenter and ycenter retain the header's 00LL pixel corner counts.
    Use pixel_grid() for pixel-center coordinates and the reference frame.
    D_INSC remains metadata; it does not change the native circumscribed frame.

    In offax_psf.fits, MINLAM below MAXLAM declares the flat spectral average
    over those limits on the lambda/D grid at LAMBDA. Place the grid at each
    observing band's centre, as described by Stark and Krist (2019),
    "Standardized Coronagraph Parameters for Input into Yield Calculations".
    A producer computing one wavelength must write equal limits. Absent limits
    also indicate one wavelength. stellar_intens.fits must declare matching
    edges, while sky_trans.fits may differ.

    Attributes:
        simple: FITS SIMPLE flag.
        bitpix: FITS BITPIX data type code.
        naxis: Number of FITS axes.
        naxis1: Length of the first (x) axis, in pixels.
        naxis2: Length of the second (y) axis, in pixels.
        naxis3: Length of the third axis, zero when absent.
        design: Optical design name from DESIGN.
        diameter_m: Circumscribed telescope diameter from D, in m.
        diameter_inscribed_m: Inscribed telescope diameter from D_INSC, in m.
        pixscale_lod: Pixel scale from PIXSCALE, in lambda/D per pixel. A card in an
            angle is converted with LAMBDA and D.
        lambda0_nm: Reference wavelength from LAMBDA, in nm (card default um).
        minlam_nm: Shortest bandpass wavelength from MINLAM, in nm (card default um).
        maxlam_nm: Longest bandpass wavelength from MAXLAM, in nm (card default um).
        xcenter: Optical axis in x, in pixel corner counts (XCENTER).
        ycenter: Optical axis in y, in pixel corner counts (YCENTER).
        obscured: Obscured aperture-area fraction from OBSCURED.
        jitter_mas: RMS jitter per axis from JITTER, in mas.
        n_lam: Number of wavelength samples from N_LAM, an optional consistency
            check outside the specification.
        n_star: Number of stellar samples from N_STAR.
        zernike: Aberration set name from ZERNIKE.
        wfe_pm: Wavefront error from WFE, in pm.
        sample_kind: Intensity sampling convention, ``"point"``, ``"integral"`` or
            ``"mean"`` (SAMPKIND).
        diameter_convention: Diameter convention of the native frame.
        coordinate_model: Coordinate model of the native frame.
        pupil_id: Pupil prescription identifier from PUPIL_ID, or None when the
            product declares none.
    """

    simple: bool
    bitpix: int
    naxis: int
    naxis1: int
    naxis2: int
    naxis3: int
    design: str
    diameter_m: float | None = None
    diameter_inscribed_m: float | None = None
    pixscale_lod: float | None = None
    lambda0_nm: float | None = None
    minlam_nm: float | None = None
    maxlam_nm: float | None = None
    xcenter: float | None = None
    ycenter: float | None = None
    obscured: float | None = None
    jitter_mas: float | None = None
    n_lam: int | None = None
    n_star: int | None = None
    zernike: str | None = None
    wfe_pm: float | None = None
    sample_kind: str = "point"
    diameter_convention: str = "circumscribed"
    coordinate_model: str = "paraxial_entrance_tilt"
    pupil_id: str | None = None

    def __post_init__(self):
        """Refuse an unknown sampling convention."""
        if self.sample_kind not in ("point", "integral", "mean"):
            raise ValueError("SAMPKIND must be point, integral or mean")

    def pixel_grid(self, shape=None) -> PixelGrid:
        """Native grid; FITS 00LL centers count from the outer pixel corner.

        Missing centers use the geometric midpoint of the supplied (ny, nx)
        shape, or the header image shape. Native FITS products use circumscribed D.

        Args:
            shape: Optional (ny, nx) shape of the grid in pixels; None uses the header
                image shape.

        Returns:
            The native pixel grid in lambda/D with its reference frame.
        """
        shape = (self.naxis2, self.naxis1) if shape is None else tuple(shape)
        for key, value in (
            ("PIXSCALE", self.pixscale_lod),
            ("LAMBDA", self.lambda0_nm),
            ("D", self.diameter_m),
        ):
            if value is None:
                raise ValueError(f"{key} is required to build a pixel grid")
        step = self.pixscale_lod
        return PixelGrid.from_corner_count(
            shape,
            shape[1] / 2 if self.xcenter is None else self.xcenter,
            shape[0] / 2 if self.ycenter is None else self.ycenter,
            basis=((step, 0.0), (0.0, step)),
            unit="lod",
            frame=Frame(
                self.lambda0_nm,
                self.diameter_m,
                self.diameter_convention,
                self.coordinate_model,
            ),
        )

    @staticmethod
    def extract_unit(comment: str, default_unit: u.Unit, key: str) -> u.Unit:
        """Return the unit that the comment of a FITS card names.

        A unit in square brackets is read as astropy reads it, so any unit can stand
        there. Without brackets the comment is searched for the usual names.

        Args:
            comment: The comment string associated with a FITS header key.
            default_unit: The unit when the comment names none.
            key: The key of the header entry to extract the unit from.

        Returns:
            The unit, or the default, with a warning in the log, when the comment names
            none.

        Raises:
            ValueError: If the brackets hold something that is no unit. The default in
                its place could be wrong by many powers of ten.
        """
        # Define a regex pattern for commonly expected units
        unit_patterns = {
            "nm": u.nm,
            "micron": u.micron,
            "microns": u.micron,
            "um": u.um,
            "mm": u.mm,
            "cm": u.cm,
            "meter": u.m,
            "m": u.m,
            "arcsec": u.arcsec,
            "arcmin": u.arcmin,
            "deg": u.deg,
            "mas": u.mas,
            "pm": u.pm,
            "uas": u.uas,
            "angstrom": u.AA,
            "angstroms": u.AA,
            "meters": u.m,
        }

        bracket = re.search(r"\[([^\]]*)\]", comment)
        if bracket and bracket[1].strip():
            name = bracket[1].strip()
            if name.lower() in unit_patterns:
                return unit_patterns[name.lower()]
            try:
                return u.Unit(name)
            except ValueError as exc:
                raise ValueError(
                    f"{key} is stated in {name!r}, which is no unit"
                ) from exc

        # Match for patterns that look like compound units, e.g., "mas/pixel"
        compound_unit_pattern = r"\b(\w+)/(\w+)\b"
        match = re.search(compound_unit_pattern, comment, re.IGNORECASE)
        if match:
            num_unit, den_unit = match.groups()
            num_astropy_unit = unit_patterns.get(num_unit.lower(), None)
            den_astropy_unit = unit_patterns.get(den_unit.lower(), None)
            if num_astropy_unit and den_astropy_unit:
                logger.debug(
                    f"Extracted compound unit {num_astropy_unit}/{den_astropy_unit}"
                    f' for {key} from "{comment}"'
                )
                return num_astropy_unit / den_astropy_unit

        # Search for any of these single units in the comment
        for pattern, unit in unit_patterns.items():
            if re.search(r"\b" + re.escape(pattern) + r"\b", comment, re.IGNORECASE):
                logger.debug(f'Extracted {unit} from "{comment}" for {key}')
                return unit

        logger.warning(
            f"Using default unit for {key}: {default_unit}. "
            f'Could not extract unit from comment: "{comment}"'
        )
        return default_unit

    @staticmethod
    def get_header_value(
        header: fits.Header, key: str, default_unit: u.Unit, unit: u.Unit
    ):
        """Read one card as a number in a chosen unit.

        Args:
            header: The FITS header from which to retrieve the value.
            key: The key of the header entry to retrieve.
            default_unit: The unit of the card when its comment names none.
            unit: The unit of the returned number.

        Returns:
            The value in ``unit``, or None if the key is not present.

        Raises:
            astropy.units.UnitConversionError: If the comment names a unit of another
                physical type than ``unit``.
        """
        if key not in header:
            return None
        card = HeaderData.extract_unit(header.comments[key], default_unit, key)
        return float((float(header[key]) * card).to_value(unit))

    @staticmethod
    def from_fits_header(header: fits.Header):
        """Parses a FITS header.

        This parses the FITS header to initialize the HeaderData class,
        checking for any unhandled fields.

        Args:
            header: The FITS header to parse.

        Returns:
            An initialized HeaderData object populated with values from the FITS
            header.

        Raises:
            Warning:
                Logs a warning for any unhandled fields in the FITS header.
        """
        recognized_keys = set(
            [
                "SIMPLE",
                "BITPIX",
                "NAXIS",
                "NAXIS1",
                "NAXIS2",
                "NAXIS3",
                "DESIGN",
                "PUPIL_ID",
                "D",
                "D_INSC",
                "PIXSCALE",
                "SAMPKIND",
                "LAMBDA",
                "MINLAM",
                "MAXLAM",
                "XCENTER",
                "YCENTER",
                "OBSCURED",
                "JITTER",
                "N_LAM",
                "N_STAR",
                "ZERNIKE",
                "WFE",
                # What the writer from an optic records about its package.
                "HISTORY",
                "WRITER",
                "OPTDIG",
                "ERRBOUND",
                "ERRSRC",
                "ERRSTAR",
                "ERRSKY",
                "CHROMERR",
                "UNKNPIX",
                "REACH",
            ]
        )
        header_keys = set(header.keys())

        unhandled_keys = header_keys - recognized_keys
        if unhandled_keys:
            logger.warning(f"Unhandled header fields: {unhandled_keys}")

        def number(key, default_unit, unit):
            return HeaderData.get_header_value(header, key, default_unit, unit)

        diameter_m, lambda0_nm = number("D", u.m, u.m), number("LAMBDA", u.um, u.nm)
        pitch, comment = None, ""
        if "PIXSCALE" in header:
            pitch, comment = float(header["PIXSCALE"]), header.comments["PIXSCALE"]
        angle = re.search(
            r"\b(?:arcsec|mas|uas|deg|arcmin|rad|mrad|urad)\b", comment, re.I
        )
        if angle and not re.search(r"/\s*D\b", comment):
            if diameter_m is None or lambda0_nm is None:
                raise ValueError(
                    "PIXSCALE is an angle, and the header lacks the LAMBDA or the D "
                    "that turn it into lambda/D per pixel"
                )
            pitch *= u.Unit(angle[0].lower()).to(u.rad) * diameter_m / lambda0_nm * 1e9
        return HeaderData(
            simple=header.get("SIMPLE", False) in (True, "T"),
            bitpix=int(header.get("BITPIX", 0)),
            naxis=int(header.get("NAXIS", 0)),
            naxis1=int(header.get("NAXIS1", 0)),
            naxis2=int(header.get("NAXIS2", 0)),
            naxis3=int(header.get("NAXIS3", 0)),
            design=header.get("DESIGN", ""),
            diameter_m=diameter_m,
            diameter_inscribed_m=number("D_INSC", u.m, u.m),
            pixscale_lod=pitch,
            lambda0_nm=lambda0_nm,
            minlam_nm=number("MINLAM", u.um, u.nm),
            maxlam_nm=number("MAXLAM", u.um, u.nm),
            sample_kind=header.get("SAMPKIND", "point"),
            xcenter=header.get("XCENTER", None),
            ycenter=header.get("YCENTER", None),
            obscured=header.get("OBSCURED", None),
            jitter_mas=number("JITTER", u.mas, u.mas),
            n_lam=header.get("N_LAM", None),
            n_star=header.get("N_STAR", None),
            zernike=header.get("ZERNIKE", ""),
            wfe_pm=number("WFE", u.pm, u.pm),
            pupil_id=_card_pupil_id(header.get("PUPIL_ID")),
        )


def _card_pupil_id(value):
    """Return a declared pupil identifier, None when absent; an empty card raises."""
    if value is None:
        return None
    value = str(value)
    if not value:
        raise ValueError("PUPIL_ID must be a non-empty string")
    return value


def lod_inscribed_to_circumscribed(separation_lod, frame: Frame, diameter_inscribed_m):
    """Convert inscribed lambda/D offsets to the supplied circumscribed frame.

    Pass header.diameter_inscribed_m for diameter_inscribed_m.
    The separation may be an array or a traced scalar.

    Args:
        separation_lod: Offsets in lambda/D of the inscribed diameter; an array or a
            traced scalar.
        frame: Circumscribed frame supplying the telescope diameter in m.
        diameter_inscribed_m: Inscribed telescope diameter in m; positive and no larger
            than the frame diameter.

    Returns:
        The offsets in lambda/D of the circumscribed frame, with the shape of
        ``separation_lod``.
    """
    if frame.diameter_convention != "circumscribed":
        raise ValueError("frame must use the circumscribed diameter")
    if not 0 < diameter_inscribed_m <= frame.diameter_m:
        raise ValueError("inscribed diameter must be positive and no larger than D")
    return separation_lod * (frame.diameter_m / diameter_inscribed_m)
