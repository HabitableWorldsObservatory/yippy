"""A live vortex coronagraph written to a package and read back.

It runs where ``physicaloptix`` is installed. The writer does not import it.
"""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.constants import arcsec2rad
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band

from yippy import open_yip, write_optics
from yippy.table import TableOptics

core = pytest.importorskip("physicaloptix.core")
elements = pytest.importorskip("physicaloptix.elements")
live = pytest.importorskip("physicaloptix.live")
path_module = pytest.importorskip("physicaloptix.path")

pytestmark = pytest.mark.float64_only(reason="an optic works in double precision")

D = 6.0
BAND = Band(540.0, 560.0)
LOD = BAND.center_nm * 1e-9 / D / arcsec2rad
MAS = 1e-3
REACH = 6.0


def _vortex(samples=64):
    """A charge 6 vortex behind a clear pupil, with a round stop."""
    pupil = PixelGrid.pupil(samples)
    r = jnp.hypot(*pupil.coordinates())

    def disk(radius):
        return jax.nn.sigmoid(4 * samples * (radius - r)) * (r < 0.5)

    entrance = core.Field(disk(0.47), pupil, core.PlaneKind.PUPIL)
    mask = elements.MultiScaleVortex.build(6, samples, q=8, window_size=4)
    stop = elements.SampledOptic(disk(0.38), pupil, core.PlaneKind.PUPIL)
    stages = path_module.Stage("mask", mask), path_module.Stage("stop", stop)
    return live.LiveOptics(entrance, path_module.OpticalPath(stages), BAND, D)


@pytest.mark.slow(reason="a package of a live optic takes hundreds of propagations")
@vv.seam("yippy", "physicaloptix")
@vv.case("table-against-live-vortex", "code-verification", basis="spike")
def test_round_trip_of_a_live_vortex_is_within_the_stated_error(
    tmp_path, record_property
):
    """200 sources, stars of 1 and 5 mas and an even sky, against the optic."""
    optics = _vortex()
    path = write_optics(tmp_path, optics, BAND, REACH, 5 * MAS)
    table = TableOptics(open_yip(path).prepare())
    header = fits.getheader(path / "offax_psf.fits")
    bound = header["ERRBOUND"]
    peak = fits.getdata(path / "offax_psf.fits").max()
    size = header["NAXIS1"]
    grid = PixelGrid.regular((size, size), header["PIXSCALE"] * LOD, "arcsec")
    nodes = jnp.asarray(BAND.low_nm + BAND.width_nm * (np.arange(8) + 0.5) / 8)
    center = [BAND.center_nm]

    read = eqx.filter_jit(lambda t, o, d: t.columns(o, d, center, grid).data)

    @eqx.filter_jit
    def truth(optics, offset, diameter):
        return optics.columns(offset, diameter, nodes, grid).data.mean(axis=0)

    rng = np.random.default_rng(1)
    radius = REACH * np.sqrt(rng.uniform(0, 1, 200))
    angle = rng.uniform(0, 2 * np.pi, 200)
    worst = 0.0
    for r, t in zip(radius, angle, strict=True):
        at = jnp.array([r * np.cos(t), r * np.sin(t)]) * LOD
        difference = np.abs(read(table, at, None) - truth(optics, at, None)).max()
        worst = max(worst, float(difference) * grid.pixel_area / peak)
    record_property("sources", worst)
    assert worst <= bound, f"sources are off by {worst:.3g} of the peak"

    for diameter in (1 * MAS, 5 * MAS):
        d = jnp.asarray(diameter)
        star = truth(optics, jnp.zeros(2), d)
        off = float(jnp.abs(read(table, jnp.zeros(2), d) - star).max() / star.max())
        record_property(f"star_{diameter / MAS:g}mas", off)
        assert off <= bound, f"a star of {diameter / MAS:g} mas is off by {off:.3g}"

    # Patches on a grid that no pixel of the writer lies on.
    step = 0.23 * LOD
    worst = 0.0
    for x, y in ((0.1, 0.2), (1.7, -0.9), (-3.1, 2.6), (4.3, 4.1)):
        center_x, center_y = 2 - x * LOD / step, 2 - y * LOD / step
        basis = ((step, 0.0), (0.0, step))
        patch = PixelGrid((5, 5), center_x, center_y, basis, "arcsec")
        even = optics.uniform(jnp.full(8, arcsec2rad**-2 / 8), nodes, patch).data
        seen = table.uniform(jnp.full(1, arcsec2rad**-2), center, patch).data
        worst = max(worst, float(jnp.abs(seen - even).max()))
    record_property("sky", worst)
    assert worst <= bound, f"the sky is off by {worst:.3g} in transmission"
