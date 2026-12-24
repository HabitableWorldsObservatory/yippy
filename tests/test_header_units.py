"""The unit of a FITS card is the one that its comment states."""

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

from yippy.header import HeaderData


@pytest.mark.parametrize(
    ("card", "value", "comment", "field", "due"),
    [
        ("LAMBDA", 5500.0, "[Angstrom] central wavelength", "lambda0", 550 * u.nm),
        ("LAMBDA", 5500.0, "central wavelength, Angstrom", "lambda0", 550 * u.nm),
        ("LAMBDA", 5.5e-7, "[m]", "lambda0", 550 * u.nm),
        ("LAMBDA", 5.5e-4, "[mm] central wavelength", "lambda0", 550 * u.nm),
        ("JITTER", 300.0, "[uas]", "jitter", 0.3 * u.mas),
        ("D", 7.2, "[meters]", "diameter", 7.2 * u.m),
        ("LAMBDA", 0.55, "central wavelength", "lambda0", 550 * u.nm),
        ("LAMBDA", 0.55, "[see the paper]", "lambda0", 550 * u.nm),
    ],
)
def test_the_unit_of_a_card_is_the_one_that_it_states(card, value, comment, field, due):
    """Fails if a unit is passed over and the default takes its place.

    Read as micrometers, 5500 Angstrom would be 5.5 mm. The last two cards name no
    unit, so the default of the format holds.
    """
    header = fits.Header([(card, value, comment)])
    read = getattr(HeaderData.from_fits_header(header), field)
    np.testing.assert_allclose(read.to_value(due.unit), due.value, rtol=1e-12)
