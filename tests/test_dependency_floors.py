"""The declared sibling floors match the versions this release is tested with.

A floor that names an older release would let an install pair yippy with siblings
it was never run against. The pins live in ``pyproject.toml``; this test reads them
without installing anything.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# Lowest release of each sibling that yippy is tested with.
FLOORS = {
    "hwoutils": Version("4.0.0"),
    "optixstuff": Version("8.0.0"),
    "sinchole": Version("0.3.0"),
}


def _requirements():
    """Yield (group, Requirement) for every declared dependency."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    for text in project["dependencies"]:
        yield "dependencies", Requirement(text)
    for extra, texts in project.get("optional-dependencies", {}).items():
        for text in texts:
            yield f"extra:{extra}", Requirement(text)


def _floor(requirement):
    lowers = [
        Version(s.version) for s in requirement.specifier if s.operator in (">=", "==")
    ]
    return max(lowers) if lowers else None


def test_runtime_floors_are_declared():
    """The runtime dependencies on the sibling libraries carry the tested floors."""
    floors = {
        req.name: _floor(req)
        for group, req in _requirements()
        if group == "dependencies" and req.name in FLOORS
    }
    assert floors == FLOORS


def test_every_sibling_pin_is_at_or_above_the_floor():
    """No dependency or extra names an older sibling than the tested floor."""
    for group, req in _requirements():
        if req.name in FLOORS:
            floor = _floor(req)
            assert floor is not None, f"{req.name} is unpinned in {group}"
            assert floor >= FLOORS[req.name], f"{req.name} floor in {group}"
