"""What a source between two delivered offsets looks like, against a closed form."""

import closed_form as cf
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.grids import PixelGrid

from yippy._blend import OffsetBlend

# The offsets of a public quadrant package beside its mask, on a stamp that ends at 10.
SPARSE_LOD = (0.0, 0.695, 1.017, 1.602, 2.863, 5.303, 8.0)


@pytest.fixture(scope="module")
def sparse(tmp_path_factory):
    """The closed form at few offsets along one axis."""
    path = tmp_path_factory.mktemp("yip") / "sparse"
    return cf.write_closed_form(path, SPARSE_LOD)


@eqx.filter_jit
def _read(table, at):
    return table.source_psfs(500.0, *at).image.data[0]


def test_light_between_offsets(sparse):
    """Fails if the light of a source is a straight line from one offset to the next.

    That line is 12 percent too faint at 2.2 lambda/D, and its core 16 percent. The sky
    map of this mask is the light of a source, so with it the light is right to 1
    percent and the core to 4, which is what the changing shape leaves.
    """
    x, y = (np.asarray(axis) for axis in sparse.grid.coordinates())
    image = cf.images(x, y)
    straight = eqx.tree_at(lambda t: t._offaxis_backend.blend, sparse, None)
    worst = 0.0
    for at in (1.3, 1.9, 2.2, 2.6, 3.5, 4.5, 6.5):
        truth = image(at, 0.0)
        core = np.hypot(x - at, y) < 0.7
        read = _read(sparse, (at, 0.0))
        np.testing.assert_allclose(read.sum(), truth.sum(), rtol=0.01, err_msg=f"{at}")
        np.testing.assert_allclose(
            read[core].sum(), truth[core].sum(), rtol=0.04, err_msg=f"{at}"
        )
        line = _read(straight, (at, 0.0))
        worst = max(worst, abs(float(line[core].sum() / truth[core].sum()) - 1))
    assert worst > 0.1


@pytest.mark.parametrize("kind", ["axis", "rings"])
def test_delivered_offset_is_exact(tmp_path, sparse, kind):
    """Fails if a delivered offset does not give its image, or has no slope there.

    The image is equal to the last bit, mirrored where the source is. The slope at the
    offset lies between those just beside it, where the reading has a kink.
    """
    table, at = sparse, (1.602, 0.0)
    if kind == "rings":
        table = cf.write_closed_form(tmp_path / "rings", cf.rings((0.9, 1.6, 3.0)))
        at = tuple(cf.rings((1.6,))[2])
    backend = table._offaxis_backend
    offsets = np.asarray(backend.flat_offsets)
    index = int(np.argmin(np.hypot(*(offsets - at).T)))
    stored = backend.flat_psfs[index] / table.grid.pixel_area
    np.testing.assert_array_equal(_read(table, at), stored)
    np.testing.assert_array_equal(_read(table, (-at[0], at[1])), stored[:, ::-1])

    weights = jnp.asarray(np.random.default_rng(0).normal(size=stored.shape))
    slope = eqx.filter_jit(
        jax.jacfwd(lambda r: jnp.vdot(weights, _read(table, (r * at[0], r * at[1]))))
    )
    here, before, after = (
        float(slope(jnp.asarray(r))) for r in (1.0, 1 - 1e-9, 1 + 1e-9)
    )
    assert min(before, after) - 1e-6 <= here <= max(before, after) + 1e-6
    assert np.isfinite(float(slope(jnp.asarray(0.0))))


def _blend(levels, offsets=(0.0, 1.0, 2.0, 4.0, 5.5)):
    """Return a blend of flat images with these totals, on a stamp that ends at 6."""
    grid = PixelGrid.focal(12, 1.0, cf.FRAME)
    images = np.asarray(levels, float)[:, None, None] * np.ones(grid.shape) / 144
    offsets = np.asarray(offsets)
    if offsets.ndim == 1:
        offsets = np.stack([offsets, 0 * offsets], axis=1)
    return OffsetBlend(images, offsets, grid)


def test_curve_without_a_sky_map():
    """Fails if the totals of the images are not met, or are overshot between them.

    Without a map the light follows a monotone cubic through the totals. A gap whose
    outer source is within 2 lambda/D of the end of the stamp has its light cut, so its
    images are mixed in proportion to the distance. So are those of equal light, and
    those of a square lattice, where the next distance is at another angle.
    """
    levels = np.array([0.0, 0.1, 0.5, 0.7, 0.1])
    blend = _blend(levels)

    def light(radius):
        ring, weights = blend(jnp.asarray(radius))
        return float(weights @ levels[int(ring) : int(ring) + 2])

    for radius, level in zip((0.0, 1.0, 2.0, 4.0, 5.5), levels, strict=True):
        assert light(radius) == pytest.approx(level, abs=1e-15)
    rise = [light(radius) for radius in np.linspace(1, 4, 25)]
    assert np.all(np.diff(rise) > 0) and light(3.0) > 0.6
    np.testing.assert_allclose(blend(jnp.asarray(4.75))[1], [0.5, 0.5], rtol=1e-12)
    flat = _blend(np.full(5, 0.3))
    np.testing.assert_allclose(flat(jnp.asarray(1.25))[1], [0.75, 0.25], rtol=1e-12)
    lattice = _blend(
        [0.0, 0.1, 0.1, 0.4], [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    )
    middle = jnp.asarray((1 + np.sqrt(2)) / 2)
    np.testing.assert_allclose(lattice(middle)[1], [0.5, 0.5], rtol=1e-12)
