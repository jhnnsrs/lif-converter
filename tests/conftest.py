"""Loads arkitekt's test fixtures: `call` and `teststack`, and the app they call."""

import sys
import tarfile
from pathlib import Path

import pytest

# The app is a module of the project, not of tests/: a test imports it from there.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest_plugins = ["arkitekt.testing"]

SAMPLES = Path(__file__).parent / "data" / "samples.tar.xz"


@pytest.fixture(scope="session")
def opened(tmp_path_factory):
    """The images of a packed sample, by how its name begins."""
    from liffile import LifFile

    folder = tmp_path_factory.mktemp("opened")

    def open_(prefix: str) -> list:
        with tarfile.open(SAMPLES) as members:
            name = next(n for n in members.getnames() if n.startswith(prefix))
            if not (folder / name).exists():
                members.extract(name, folder, filter="data")
        return list(LifFile(folder / name).images)

    return open_
