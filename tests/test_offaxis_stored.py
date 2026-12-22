"""Stored off-axis backends: the layout arrays and 200 PSF reads of each case.

The first four cases are a radially symmetric table, a quarter table that holds the
origin, a quarter table that starts off the axes (so both mirror images are added)
and a full table with negative offsets. Two more rebin the stored PSFs: the
off-axis quarter table to a 4 by 4 grid, and the quarter table read as pixel means.
Each is built from synthetic arrays without files. The host record is checked on
the NumPy class, and the device arrays and the reads on the JAX class in float64.

The 200 read positions are stored with the outputs and fed back to the reads, so
only the arithmetic of the reads can differ between platforms.

Regenerate the stored values by running this file with
``YIPPY_REGEN_GOLDEN=1``.
"""

import os
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff.grids import Frame, PixelGrid

from yippy._offax import OffAx
from yippy._offjax import OffJAX

STORED = Path(__file__).parent / "data" / "offaxis_stored.npz"
N_READS = 200
NPIX = 8

# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis: the stored
# values are CPU output, and a rerun on the same machine reproduces every leaf
# bitwise. Another XLA build vectorizes the FFT frequencies and the interpolation
# sums differently, so 64 roundings is the allowance for that vectorization, the
# same as in the orbix and tiptilt pins; it is not a measured Linux maximum.
_BOUND = PeakUlps(64)

HOST_LEAVES = (
    "flat_psfs",
    "flat_offsets",
    "x_offsets",
    "y_offsets",
    "x_inds",
    "y_inds",
    "offset_to_flat_idx",
    "x_range",
    "y_range",
)


def _nodes(xs, ys):
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


LAYOUTS = {
    "radial": (
        np.column_stack([np.arange(0.0, 4.0), np.zeros(4)]),
        True,
        True,
    ),
    "quarter": (_nodes(np.arange(0.0, 3.0), np.arange(0.0, 3.0)), True, True),
    "quarter_off_axis": (
        _nodes(np.array([0.5, 1.5, 2.5]), np.array([0.75, 1.75, 2.75])),
        True,
        True,
    ),
    "full": (_nodes(np.arange(-1.5, 2.0), np.arange(-1.5, 2.0)), False, False),
}


# Stored cases: the layout each one is built from and the options it passes.
CASES = {
    "radial": ("radial", {}),
    "quarter": ("quarter", {}),
    "quarter_off_axis": ("quarter_off_axis", {}),
    "full": ("full", {}),
    "quarter_off_axis_downsampled": (
        "quarter_off_axis",
        {"downsample_shape": (4, 4)},
    ),
    "quarter_mean": ("quarter", {"sample_kind": "mean"}),
}
# The device class keeps the arrays that its reads need.
DEVICE_LEAVES = (
    "flat_psfs",
    "flat_offsets",
    "x_offsets",
    "y_offsets",
    "offset_to_flat_idx",
    "kx",
    "ky",
)
LAYOUT_KINDS = ("1d", "2dq", "2df")


def _grid():
    return PixelGrid.focal(NPIX, 0.25, Frame(500.0, 6.0, "circumscribed"))


def _psfs(n):
    return np.random.default_rng(0).random((n, NPIX, NPIX))


def _build(cls, name, **options):
    offsets, x_symmetric, y_symmetric = LAYOUTS[name]
    return cls(
        _psfs(len(offsets)), offsets, _grid(), x_symmetric, y_symmetric, **options
    )


def _draw_positions(backend):
    rng = np.random.default_rng(0)
    x_max, y_max = backend.source_extent_lod
    return rng.uniform(-x_max, x_max, N_READS), rng.uniform(-y_max, y_max, N_READS)


def _stored_positions(lane, case):
    with np.load(STORED) as stored:
        return stored[f"{lane}/{case}/x"], stored[f"{lane}/{case}/y"]


def _leaves(case, positions):
    """Return every leaf of one case; ``positions`` is None to draw them."""
    layout, options = CASES[case]
    out = {}
    host = _build(OffAx, layout, **options)
    for key in HOST_LEAVES:
        out[f"host.{key}"] = np.asarray(getattr(host, key))
    out["host.layout"] = np.asarray(LAYOUT_KINDS.index(host.type))
    out["host.n_psfs"] = np.asarray(host.n_psfs)
    backend = _build(OffJAX, layout, **options)
    for key in DEVICE_LEAVES:
        out[f"jax.{key}"] = np.asarray(getattr(backend, key))
    out["jax.layout"] = np.asarray(LAYOUT_KINDS.index(backend.type))
    out["jax.n_psfs"] = np.asarray(backend.n_psfs)
    out["jax.source_radius_lod"] = np.asarray(backend.source_radius_lod)
    out["jax.source_extent_lod"] = np.asarray(backend.source_extent_lod)
    x, y = _draw_positions(backend) if positions is None else positions
    out["x"], out["y"] = x, y
    out["reads"] = np.asarray(backend.create_psfs(x, y).data)
    return out


def test_offaxis_backend_matches_the_stored_arrays_and_reads(precision):
    """Fails if a case's arrays, index map or 200 PSF reads depart from the store.

    Basis: stored CPU output made before the layout code was restructured, which
    this code reproduces bitwise on the machine that made it. Integer leaves (the
    layout kind, counts, indices) compare exactly; the host record and the casts to
    float64 are copies, flips and inserts. Float leaves compare to
    ``PeakUlps(64)`` of the leaf, which allows another XLA build's vectorization of
    the FFT frequencies and the interpolation sums. The read positions are stored
    and fed back to the reads, so a platform's rounding in drawing them cannot
    reach the comparison. The cases cover the radial, quarter (with and without the
    origin, which adds one or two mirror images) and full tables, a rebin of the
    stored PSFs to a 4 by 4 grid, and the pixel-mean sampling convention.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("the stored values are CPU output")
    lane = np.dtype(precision).name
    regenerate = os.environ.get("YIPPY_REGEN_GOLDEN") == "1"
    values = {}
    for case in CASES:
        positions = None if regenerate else _stored_positions(lane, case)
        for key, leaf in _leaves(case, positions).items():
            values[f"{case}/{key}"] = leaf
    stored_reference(STORED, lane, values, _BOUND, "YIPPY_REGEN_GOLDEN")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("radial", "1d"),
        ("quarter", "2dq"),
        ("quarter_off_axis", "2dq"),
        ("full", "2df"),
    ],
)
def test_layout_kind_still_compares_as_its_string(name, value):
    """Fails if a layout kind stops behaving as the string older callers compare to.

    The coronagraph, the scene operators and the kernels test ``backend.type`` with
    ``==``, ``in`` over tuples of strings, f-strings and dict keys. The kind must be
    a ``LayoutKind`` on both classes and hash like its value.
    """
    from yippy._offax import LayoutKind

    for cls in (OffAx, OffJAX):
        kind = _build(cls, name).type
        assert isinstance(kind, LayoutKind)
        assert kind == value
        assert kind in (value, "other")
        assert f"{kind}" == str(kind) == value
        assert {value: 1}[kind] == 1
        assert hash(kind) == hash(value)


def test_offsets_that_vary_along_y_only_are_refused():
    """Fails if a y-only table is accepted instead of refused with its reason."""
    offsets = np.column_stack([np.zeros(4), np.arange(4.0)])
    with pytest.raises(NotImplementedError, match="vary along y only"):
        OffAx(_psfs(4), offsets, _grid(), True, True)


def test_off_center_table_cannot_mirror_about_stamp_center():
    """Fails if reflection would move a source one pixel past the star.

    A centered stamp is accepted at every rebinned size: 100 to 11 pixels is one
    where dividing the center by the pixel ratio misses the midpoint by roundoff.
    """
    frame = Frame(500.0, 6.0, "circumscribed")
    centered = OffJAX(
        np.ones((2, 100, 100)),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        PixelGrid.focal(100, 0.5, frame),
        True,
        True,
        downsample_shape=(11, 11),
    )
    assert centered.grid.is_geometric
    grid = replace(PixelGrid.focal(8, 0.5, frame), center_x=4.0)
    offsets = np.array([[0.0, 0.0], [1.0, 0.0]])
    psfs = np.zeros((2, 8, 8))
    psfs[1, 4, 6] = 1
    with pytest.raises(ValueError, match="geometric"):
        OffJAX(psfs, offsets, grid, True, True).create_psf(-1.0, 0.0)
