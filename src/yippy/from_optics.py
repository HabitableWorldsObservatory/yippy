"""Write a yield input package from any optic.

:func:`write_optics` asks an optic of ``optixstuff`` for its images and writes the five
files of a package. It uses ``columns``, ``uniform`` and ``lattice``. Unless
``obscured`` is given, it also reads ``open_share``. The ``OPTDIG`` header
card holds a digest of the whole optic.
"""

import logging
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.precision import require_float64
from hwoutils.provenance import stamp_tree
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, SOURCE_UNKNOWN, Pose
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band
from scipy.interpolate import CubicSpline, RectBivariateSpline

from ._points import PointImages
from ._stars import StarImages
from ._version import __version__
from .package import open_yip
from .table import TableOptics
from .writer import write_yip, yip_header

logger = logging.getLogger(__name__)

_STEP = 0.25
"""Distance of the pixels, in lambda/D of the shortest wave."""

_MARGIN = 4.0
"""Room in lambda/D between the farthest source and the edge of its image."""

_DARK = 1e-30
"""Least value of a stored sample: the reader takes the logarithm of a star's image."""

_NO_LIGHT = 1e-12  # tol: physical, a peak below what any mask leaves of a star
"""Largest peak per pixel of a star's image that is taken for rounding."""

_CLOSEST = 0.04
"""Closest rings and angles that are laid, in lambda/D."""

_MARGIN_OF_ERROR = 0.7
"""Share of the error that the reader may have at the checked places. Elsewhere it is
larger: by up to 1.3 times on the optics of the tests."""

_SHARES = (0.3, 0.7)
"""Where between two rings the reader is checked, in distance and in angle."""

_LARGEST_SHARE = 1.05  # tol: physical, the sampled edge of a clear pupil
"""Largest open share of a mirror that is taken for a whole disk."""

_MOST_IMAGES = 1500
"""Most sources that a table gets before the writer gives up."""

_ROUNDS = 12
"""Most times that the offsets are refined."""

_LEFT_OUT = (
    "Images are per light that arrives on the entrance pupil. They do not",
    "hold mirror and filter losses, the mirror area or the throughput",
    "without mask. One image in lambda/D serves the band: see CHROMERR.",
    "The wavefront is the optic's own. A reader cannot add one.",
)
"""What the five files cannot hold."""


@eqx.filter_jit
def _source(optics, nodes, weights, offset, diameter, grid):
    """Return the values and the status of one source, averaged over the band."""
    image = optics.columns(offset, diameter, nodes, grid).weigh("node", weights)
    return image.data, image.status


@eqx.filter_jit
def _even_sky(optics, nodes, weights, grid, shift):
    """Return an even sky on a grid whose middle stands at a place of the sky."""
    return optics.uniform(weights, nodes, grid, None, Pose(-shift))


class _Views:
    """The images of an optic, averaged over the band, in values per pixel."""

    def __init__(self, optics, nodes, weights, grid):
        self.grid, self.unknown = grid, 0.0
        self._nodes, self._weights = jnp.asarray(nodes), jnp.asarray(weights)
        self._optics = optics
        self._seen = {}

    def image(self, x_arcsec, y_arcsec, diameter_arcsec=None):
        """Return the values per pixel of one source, and refuse one without a place."""
        key = (float(x_arcsec), float(y_arcsec), diameter_arcsec)
        if key not in self._seen:
            diameter = None
            if diameter_arcsec is not None:
                diameter = jnp.asarray(float(diameter_arcsec))
            data, status = _source(
                self._optics,
                self._nodes,
                self._weights,
                jnp.asarray(key[:2]),
                diameter,
                self.grid,
            )
            data, status = np.asarray(data), np.asarray(status)
            if np.any(status & (SOURCE_LEFT_OUT | SOURCE_UNKNOWN)):
                raise ValueError(
                    f"the optic cannot place a source at {key[:2]} arcsec of diameter "
                    f"{diameter_arcsec}: ask for a smaller reach or star"
                )
            unknown = (status & PIXEL_UNKNOWN) != 0
            data = data * self.grid.pixel_area
            if np.any(unknown):
                self.unknown = max(self.unknown, float(np.max(np.abs(data[unknown]))))
            self._seen[key] = np.maximum(data, _DARK).astype(np.float32)
        return self._seen[key]


def _sky(optics, nodes, weights, grid, reach_arcsec, at=(0.0, 0.0)):
    """Return the transmission of an even sky at the points of ``grid`` moved to ``at``.

    An optic that does not know it within the reach of the sources is refused. The
    margin around them, and most of all its corners, may lie beyond what it knows.
    """
    light, at = jnp.asarray(weights), np.asarray(at, float)
    image = _even_sky(optics, jnp.asarray(nodes), light, grid, jnp.asarray(at))
    x, y = (np.asarray(axis) for axis in grid.coordinates())
    near = np.hypot(x + at[0], y + at[1]) <= reach_arcsec
    words = np.where(near, np.asarray(image.status), 0)
    if np.any(words & (PIXEL_UNKNOWN | SOURCE_UNKNOWN | SOURCE_LEFT_OUT)):
        raise ValueError("the optic does not know its sky within the reach")
    return np.asarray(image.data) / arcsec2rad**2


def _sky_map(sky_at, grid, blue, error, rng):
    """Return the sky map on ``grid``, and its largest error at random places.

    The map is smooth, so it is read from a coarser set of places: along one radius if
    it is round, and on one quadrant if it has two mirrors.

    Returns:
        The map, its error, and whether it is round.
    """
    x, y = (np.asarray(axis) for axis in grid.regular_axes())
    far = x[-1]
    # One point at many places, and not many grids: a grid is part of a program.
    one = PixelGrid.regular((1, 1), grid.step, "arcsec")

    def value(u, v):
        return float(sky_at(one, (u, v))[0, 0])

    # The last two are far out, one of them the corner, where the samples of a
    # pupil can make a square of an optic that is round near its axis.
    shares = ((0.03, 0.01), (0.1, 0.07), (0.4, 0.2), (1.0, 1.0), (1.0, 0.25))
    places = [(far * f, far * g) for f, g in shares]
    mirrored = all(
        abs(value(u, v) - value(a * u, b * v)) <= error / 10
        for u, v in places
        for a, b in ((-1, 1), (1, -1))
    )
    round_ = mirrored and all(
        abs(value(u, v) - value(*(np.hypot(u, v) * np.array(turn)))) <= error / 10
        for u, v in places
        for turn in ((1.0, 0.0), (0.0, 1.0), (np.sqrt(0.5), np.sqrt(0.5)))
    )
    tries = rng.uniform(-far, far, (24, 2))
    tries[:8] *= 0.15
    exact = np.array([value(u, v) for u, v in tries])

    # An optic refuses points that are too far apart for its blue edge.
    spacing = 0.4 * blue
    while True:
        if round_:
            count = int(np.ceil(np.sqrt(2) * far / spacing)) + 3
            line = PixelGrid(
                (1, count),
                center_x=0.0,
                center_y=0.0,
                basis=((spacing, 0.0), (0.0, spacing)),
                unit="arcsec",
            )
            radius = spacing * np.arange(count)
            # A map that is even in the radius has no slope on the axis.
            spline = CubicSpline(radius, sky_at(line)[0], bc_type=((1, 0.0), "natural"))

            def read(u, v, spline=spline):
                return spline(np.hypot(u, v))

        else:
            count = int(np.ceil(far / spacing)) + 4
            low = 3 if mirrored else count
            size = count + low
            wide = PixelGrid(
                (size, size),
                center_x=float(low),
                center_y=float(low),
                basis=((spacing, 0.0), (0.0, spacing)),
                unit="arcsec",
            )
            at = spacing * (np.arange(size) - low)
            spline = RectBivariateSpline(at, at, sky_at(wide))

            def read(u, v, spline=spline, mirrored=mirrored):
                if mirrored:
                    u, v = np.abs(u), np.abs(v)
                return spline.ev(v, u)

        worst = float(np.max(np.abs(read(*tries.T) - exact)))
        finest = spacing < 0.15 * blue
        if worst <= error or (finest and not round_):
            return read(x, y[:, None]).astype(np.float32), worst, round_
        if finest:
            # The few places took it for round and the random ones do not.
            round_, spacing = False, 0.4 * blue
        else:
            spacing /= 2


class _Table:
    """Offsets of the sources, and their images, as the reader will hold them."""

    def __init__(self, views, lod, grid_lod, layout, sky):
        self.views, self.lod, self.grid, self.layout = views, lod, grid_lod, layout
        self.sky = Image(
            np.asarray(sky, float),
            grid_lod,
            (),
            Measure.intensive(),
            "transmission",
            reconstruction="linear",
        )
        self.rings: dict[float, list[float]] = {}

    def offsets(self):
        """Return the offsets in lambda/D, ring by ring."""
        points = [
            (radius * np.cos(angle), radius * np.sin(angle))
            for radius in sorted(self.rings)
            for angle in (sorted(self.rings[radius]) if radius else [0.0])
        ]
        return np.round(np.array(points), 12) + 0.0

    def images(self, offsets):
        """Return the optic's images for sources at ``offsets`` in lambda/D."""
        return np.stack([self.views.image(*(self.lod * point)) for point in offsets])

    def reader(self):
        """Return the reader of these images."""
        offsets = self.offsets()
        return PointImages(self.images(offsets), offsets, self.grid, self.sky)

    def error(self, reader, point, peak):
        """Return the largest error of the reader for a source, over the peak."""
        read = reader.image(*point).integrated().data
        return float(np.max(np.abs(np.asarray(read) - self.images([point])[0]))) / peak


def _polar(radius, angle):
    return np.array([radius * np.cos(angle), radius * np.sin(angle)])


def _refine(table, turn, reach, error):
    """Add rings and angles until the reader is within ``error`` between them.

    Args:
        table: The offsets so far, edited in place.
        turn: Angle that the offsets of a ring cover, 0 for a line.
        reach: Farthest source in lambda/D.
        error: Largest error over the peak.
    """
    for round_number in range(_ROUNDS):
        reader = table.reader()
        peak = float(np.max(reader.images))
        radii = sorted(table.rings)
        new_rings, new_angles, worst = {}, [], 0.0

        def check(point, peak=peak, reader=reader):
            nonlocal worst
            # The corners of the outer ring lie beyond the reach.
            scale = min(1.0, reach / max(np.hypot(*point), reach))
            value = table.error(reader, point * scale, peak)
            worst = max(worst, value)
            return value > error

        for inner, outer in pairwise(radii):
            if outer - inner < 3 * _CLOSEST:
                continue
            angles = sorted(set(table.rings[inner]) | set(table.rings[outer]))
            tries = [0.0]
            if turn:
                if turn > 2:
                    angles.append(angles[0] + turn)
                tries = [
                    a + share * (b - a)
                    for a, b in pairwise(angles)
                    for share in _SHARES
                ]
            for share in _SHARES:
                between = inner + share * (outer - inner)
                if any(check(_polar(between, angle)) for angle in tries):
                    wider = max(table.rings[outer], table.rings[inner], key=len)
                    new_rings[between] = list(wider)
                    break
        for radius in radii:
            angles = sorted(table.rings[radius])
            if not turn or not radius:
                continue
            ends = [*angles, angles[0] + turn] if turn > 2 else angles
            for a, b in pairwise(ends):
                middle = (a + b) / 2
                if radius * (b - a) > 2 * _CLOSEST and check(_polar(radius, middle)):
                    new_angles.append((radius, middle % (2 * np.pi)))
        logger.info(
            "round %d: %d images, worst check %.2g",
            round_number,
            len(table.offsets()),
            worst,
        )
        if not new_rings and not new_angles:
            if worst > error:
                break
            return worst
        table.rings.update(new_rings)
        for radius, angle in new_angles:
            table.rings[radius].append(angle)
        if len(table.offsets()) > _MOST_IMAGES:
            break
    raise ValueError(
        f"the reader is off by {worst:.3g} of the peak with {len(table.offsets())} "
        "images: ask for a larger error"
    )


def _lay_rings(layout, reach):
    """Return the first rings: close near the axis, and wider farther out."""
    radii = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    while radii[-1] < reach:
        radii.append(radii[-1] + min(0.5 * radii[-1], 3.0))
    radii = [r for r in radii if r < reach - 0.2] + [reach]
    if layout == "line":
        return {r: [0.0] for r in radii}
    if layout == "quadrant":
        angles = np.linspace(0, np.pi / 2, 4)
    else:
        angles = np.arange(12) * np.pi / 6
    # The hull of the outer ring must hold the disk of the reach.
    widest = angles[1] - angles[0]
    radii.append(reach / np.cos(widest / 2) * (1 + 1e-6))
    return {r: [float(a) for a in angles] for r in radii}


def _is_mirrored(views, lod, reach, error):
    """Whether the optic has two mirrors, by sources at a few places."""
    peak = float(np.max(views.image(reach * lod, 0.0)))
    for radius, angle in ((0.7, 0.5), (2.3, 1.1), (0.6 * reach, 0.25)):
        x, y = lod * _polar(min(radius, reach), angle)
        image = views.image(x, y)
        for other, flipped in (
            (views.image(-x, y), image[:, ::-1]),
            (views.image(x, -y), image[::-1]),
        ):
            if np.max(np.abs(other - flipped)) > error / 10 * peak:
                return False
    return True


def _reads_as_line(views, lod, grid_lod, sky, reach, error):
    """Whether images of sources along +x give the images in other directions."""
    table = _Table(views, lod, grid_lod, "line", sky)
    radii = [min(r, reach) for r in (0.7, 2.3, 0.6 * reach)]
    table.rings = {r: [0.0] for r in sorted({0.0, *radii, reach})}
    reader = table.reader()
    peak = float(np.max(reader.images))
    return all(
        table.error(reader, _polar(radius, angle), peak) <= error / 2
        for radius in radii
        for angle in (0.8, np.pi / 2, 3.9)
    )


def _star_images(views, lod, grid_lod, largest_lod, error):
    """Return diameters in lambda/D and the star's image for each, fine enough."""
    diameters = list(largest_lod * np.array([0, 1 / 32, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1]))

    def image(diameter):
        data = views.image(0.0, 0.0, float(diameter * lod))
        return data.astype(np.float64)  # precision-ok: PREC-3 spline fit on the host

    for _ in range(_ROUNDS):
        reader = StarImages(
            np.stack([image(d) for d in diameters]), diameters, grid_lod
        )
        new, worst = [], 0.0
        for inner, outer in pairwise(diameters):
            middle = (inner + outer) / 2
            truth = image(middle)
            read = np.asarray(reader.image(middle).integrated().data)
            value = np.max(np.abs(read - truth)) / np.max(truth)
            # The images of the smallest stars are rounding and no light.
            if np.max(truth) <= _NO_LIGHT:
                continue
            worst = max(worst, float(value))
            if value > error and outer - inner > largest_lod / 512:
                new.append(middle)
        if not new:
            break
        diameters = sorted(diameters + new)
    if worst > error:
        raise ValueError(f"the images of stars are off by {worst:.3g} of their peak")
    return np.array(diameters), np.stack([image(d) for d in diameters])


def _nodes_of(optics, band, lod, grid, reach, error):
    """Return a rule fine enough for the images of the nearest and farthest source."""
    count = 3
    while True:
        rules = [band.mean_rule(count), band.mean_rule(2 * count + 1)]
        if not band.width_nm:
            return rules[0]
        views = [_Views(optics, *rule, grid) for rule in rules]
        worst = 0.0
        for place in (min(1.0, reach), reach):
            coarse, fine = (v.image(place * lod, 0.0) for v in views)
            worst = max(worst, np.max(np.abs(coarse - fine)) / np.max(fine))
        if worst <= error / 10:
            return rules[0]
        if count > 24:
            raise ValueError(f"{count} wavelengths are too few for the band: narrow it")
        count = 2 * count + 1


def _diameter_m(optics, band):
    """Return the diameter of the pupil from the cutoff of the optic's lattice.

    The cutoff holds at the blue edge of the optic's own band, which is found as the
    shortest wavelength that the optic does not refuse.
    """
    probe = PixelGrid.regular((1, 1), 1e-3, "arcsec")
    cutoff = optics.lattice(probe).cutoff

    @eqx.filter_jit
    def light(optics, nodes):
        image = optics.columns(jnp.zeros(2), None, nodes, probe)
        return jnp.all(jnp.isfinite(image.data)) & ~jnp.any(
            image.status & (PIXEL_UNKNOWN | SOURCE_UNKNOWN | SOURCE_LEFT_OUT)
        )

    def takes(nm):
        try:
            return bool(light(optics, jnp.asarray([nm])))
        except (RuntimeError, ValueError):
            return False

    low, high = band.low_nm / 2, band.low_nm
    if not takes(high):
        raise ValueError(f"the optic refuses {high:g} nm, the blue edge of the band")
    if takes(low):
        raise ValueError(
            "the optic takes any wavelength, so its cutoff does not say its size: "
            "give diameter_m"
        )
    for _ in range(34):
        middle = (low + high) / 2
        low, high = (low, middle) if takes(middle) else (middle, high)
    # The refusal allows for rounding, far below what a diameter is known to.
    return float(f"{lambda_d_to_arcsec(cutoff, high, 1.0):.8g}")


def _chromatic(optics, nodes, weights, band, grid, places):
    """Return how much the images at the band's edges differ from the average's.

    Each edge is compared at the same places in lambda/D, which is all that a reader
    of one image can give.
    """
    if not band.width_nm:
        return 0.0
    middle = _Views(optics, nodes, weights, grid)
    worst = 0.0
    for nm in (band.low_nm, band.high_nm):
        scale = nm / band.center_nm
        step = grid.step * scale
        edge = _Views(
            optics,
            [nm],
            [1.0],
            PixelGrid.regular(grid.shape, step, "arcsec"),
        )
        for x, y in places:
            average = middle.image(x, y)
            # Per pixel of the scaled grid, so light and not density is compared.
            other = edge.image(x * scale, y * scale)
            worst = max(worst, np.max(np.abs(other - average)) / np.max(average))
    return float(worst)


def _measure(path, views, lod, reach, largest, rng):
    """Read the written package back and return its largest errors.

    Returns:
        The errors of sources over the largest peak, of stars over their own peak, and
        of the sky in transmission.
    """
    package = open_yip(path)
    reader = TableOptics(package.prepare())
    grid = views.grid
    nodes = jnp.asarray([reader.band.center_nm])
    columns = eqx.filter_jit(lambda r, o, d: r.columns(o, d, nodes, grid).data)

    def read(*args):
        data = columns(reader, *args)
        return np.asarray(data).reshape(grid.shape) * grid.pixel_area

    peak = float(np.max(package.offaxis_psfs))
    source = 0.0
    radius = reach * rng.uniform(0, 1, 40)
    angle = rng.uniform(0, 2 * np.pi, 40)
    for point in np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1):
        x, y = lod * point
        difference = np.abs(read(jnp.asarray([x, y]), None) - views.image(x, y))
        source = max(source, float(np.max(difference)) / peak)
    star = 0.0
    for diameter in largest * lod * rng.uniform(0.1, 1, 8):
        truth = views.image(0.0, 0.0, float(diameter))
        difference = np.abs(read(jnp.zeros(2), jnp.asarray(diameter)) - truth)
        if np.max(truth) > _NO_LIGHT:
            star = max(star, float(np.max(difference) / np.max(truth)))
    # The padded outer margin supports reconstruction of the requested field.
    # Its own edge pixels need samples beyond the delivered table.
    side = min(grid.shape[0], 2 * int(reach * lod / grid.step))
    field = PixelGrid.regular((side, side), grid.step, "arcsec")
    direct = _sky(views._optics, views._nodes, views._weights, field, reach * lod)
    stored = _sky(reader, nodes, [1.0], field, reach * lod)
    return source, star, float(np.max(np.abs(stored - direct)))


def write_optics(
    path: str | Path,
    optics: AbstractOptics,
    band: Band,
    reach_lod: float,
    star_arcsec: float,
    *,
    error: float = 0.02,
    diameter_m: float | None = None,
    inscribed_diameter_m: float | None = None,
    obscured: float | None = None,
) -> Path:
    """Write the yield input package of an optic.

    Args:
        path: Folder of the package; created when absent.
        optics: The optic. Its wavefront is its own; none can be added later.
        band: Wavelengths of the package, inside the optic's band. The images are the
            flat average over it, placed at its center.
        reach_lod: Farthest source in lambda/D of the center of the band.
        star_arcsec: Largest diameter of a star.
        error: Largest error of the reader, for a source over the largest peak of an
            image, for a star over the peak of its image, and for the sky in
            transmission.
        diameter_m: Diameter of the pupil, for an optic that takes any wavelength.
            Otherwise it is found from the optic. It is that of the circle around the
            mirror, for a square its diagonal.
        inscribed_diameter_m: Inscribed diameter of the pupil, for the header. The
            mirror area does not follow from it. The diameter if not given.
        obscured: Share of the disk of ``diameter_m`` that is not open, from which the
            mirror area follows. If not given, one minus the optic's ``open_share``;
            the header says nothing of it if the optic does not.

    Returns:
        The folder.

    Raises:
        ValueError: If the optic refuses the band, cannot place a source within the
            reach, or cannot be read from a table within ``error``. Also if
            ``obscured`` is omitted and the open share exceeds 1.05.
    """
    require_float64("write_optics")
    if not (reach_lod >= 1 and star_arcsec > 0 and 0 < error < 0.5):
        raise ValueError("expected reach_lod >= 1, star_arcsec > 0 and 0 < error < 0.5")
    rng = np.random.default_rng(0)
    diameter_m = diameter_m or _diameter_m(optics, band)
    center = band.center_nm
    if obscured is None and (share := optics.open_share) is not None:
        if share > _LARGEST_SHARE:
            raise ValueError(
                f"the mirror has {float(share):.3f} times the area of a disk of its "
                f"diameter_m, {diameter_m:g} m. The diameter of a package is that of "
                "the circle around the mirror, for a square its diagonal: draw the "
                "optic on that circle"
            )
        obscured = max(1.0 - float(share), 0.0)
    lod = float(lambda_d_to_arcsec(1.0, center, diameter_m))
    step_lod = _STEP * band.low_nm / center
    size = 2 * int(np.ceil((reach_lod + _MARGIN) / step_lod))
    grid = PixelGrid.regular((size, size), step_lod * lod, "arcsec")
    nodes, weights = _nodes_of(optics, band, lod, grid, reach_lod, error)

    header_values = dict(
        inscribed_diameter_m=inscribed_diameter_m or diameter_m,
        low_nm=band.low_nm,
        high_nm=band.high_nm,
        obscured=obscured,
        jitter_mas=0.0,
        n_wavelengths=len(nodes),
        n_pointings=1,
        zernike="none",
        wfe_nm=0.0,
    )
    frame = Frame(center, diameter_m, "circumscribed")
    grid_lod = PixelGrid.focal(size, step_lod, frame)

    views = _Views(optics, nodes, weights, grid)

    def sky_at(points, at=(0.0, 0.0)):
        return _sky(optics, nodes, weights, points, reach_lod * lod, at)

    blue = lod * band.low_nm / center
    sky, sky_error, round_sky = _sky_map(sky_at, grid, blue, error, rng)
    if sky_error > error:
        raise ValueError(f"the sky map is off by {sky_error:.3g} in transmission")

    mirrored = _is_mirrored(views, lod, reach_lod, error)
    line = (
        mirrored
        and round_sky
        and _reads_as_line(views, lod, grid_lod, sky, reach_lod, error)
    )
    layout = "line" if line else "quadrant" if mirrored else "full"
    table = _Table(views, lod, grid_lod, layout, sky)
    table.rings = _lay_rings(layout, reach_lod)
    turn = {"line": 0.0, "quadrant": np.pi / 2, "full": 2 * np.pi}[layout]
    checked = _refine(table, turn, reach_lod, _MARGIN_OF_ERROR * error)

    largest = star_arcsec / lod
    diameters, stars = _star_images(views, lod, grid_lod, largest, error)
    offsets = table.offsets()
    arrays = {
        "grid": grid_lod,
        "offaxis_psfs": table.images(offsets).astype(np.float32),
        "offsets_xy_lod": offsets[:, 0] if line else offsets,
        "stellar_intensity": stars.astype(np.float32),
        "stellar_diameters_lod": diameters,
        "sky_transmission": sky,
    }
    chromatic = _chromatic(
        optics,
        nodes,
        weights,
        band,
        grid,
        [(lod * min(2.0, reach_lod), 0.0), (0.7 * lod * reach_lod, 0.0)],
    )

    def cards(extra):
        header = yip_header(grid_lod, **header_values)
        header["WRITER"] = (f"yippy {__version__}", "written from an optic")
        header["OPTDIG"] = stamp_tree(optics, label="optics")
        for key, value, comment in extra:
            header[key] = (value, comment)
        for note in _LEFT_OUT:
            header["HISTORY"] = note
        if inscribed_diameter_m is None:
            header["HISTORY"] = "D_INSC was not given and is D."
        if obscured is None:
            header["HISTORY"] = "OBSCURED was not given, and the optic does not say it."
        return header

    with TemporaryDirectory() as folder:
        write_yip(folder, {**arrays, "headers": cards(())})
        source, star, stored_error = _measure(
            folder, views, lod, reach_lod, largest, rng
        )
    sky_error = max(sky_error, stored_error)
    if sky_error > error:
        raise ValueError(
            f"read back, the sky is off by {sky_error:.3g} in transmission"
        )
    if max(source, star) > error:
        raise ValueError(
            f"read back, sources are off by {source:.3g} and stars by {star:.3g}, "
            f"more than {error:g}"
        )
    measured = (
        ("ERRBOUND", error, "bound of the errors below"),
        ("ERRSRC", max(source, checked), "of sources, over the largest peak"),
        ("ERRSTAR", star, "of stars, over the image's peak"),
        ("ERRSKY", sky_error, "of the sky, in transmission"),
        ("CHROMERR", chromatic, "band edges against the average, over peak"),
        ("UNKNPIX", views.unknown, "largest value that the optic calls unknown"),
        ("REACH", float(reach_lod), "farthest source in lambda/D"),
    )
    if views.unknown > error * float(np.max(arrays["offaxis_psfs"])):
        raise ValueError("the optic does not know pixels that hold much light")
    write_yip(path, {**arrays, "headers": cards(measured)})
    return Path(path)
