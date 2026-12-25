import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


@pytest.fixture(scope="session")
def meshes():
    path = os.environ.get("ECLIPSE_MESHES")
    if not path:
        pytest.skip("set ECLIPSE_MESHES to the folder with the collision meshes")
    return path
