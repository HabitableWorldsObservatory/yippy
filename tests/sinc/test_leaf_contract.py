"""Check the leaves of admitted delivery backends."""

from hwoutils.leaves import check_tree
from sinc_fixture import write_delivery

from yippy.delivery.routing import route_interpolation


def test_admitted_delivery_holds_strong_leaves(tmp_path):
    """Fails if an admitted delivery keeps a NumPy, Python or mixed leaf.

    Truth source: the leaf rule of ``hwoutils.leaves.check_tree``, applied to
    every record of an admitted quadrant delivery with independent checks
    (products, reflection, grid, reader, backend) and to a full
    delivery read through the blend route. Exact: empty violation tuples.
    """
    write_delivery(tmp_path / "quadrant")
    _, backend, _ = route_interpolation(tmp_path / "quadrant", "sinc", None, None)
    write_delivery(tmp_path / "full", full=True)
    _, blended, _ = route_interpolation(tmp_path / "full", "auto", None, None)
    grid = backend.reader.grid
    trees = (
        grid.products,
        grid.reflection,
        grid,
        backend.reader,
        backend,
        blended,
    )
    for tree in trees:
        assert check_tree(tree) == (), type(tree).__name__
    assert blended.blend_nodes is not None and backend.training_nodes is None
