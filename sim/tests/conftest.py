import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from vera_sim.head_env import HeadEnv  # noqa: E402


@pytest.fixture(scope="session")
def env():
    """One env for the whole session (loading the meshes takes ~0.5 s). Tests reset() it."""
    e = HeadEnv(control_dt=0.02)
    yield e
    e.close()
