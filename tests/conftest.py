import dataclasses
from pathlib import Path

import pytest

from acras.config import CFG, Config


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> Config:
    """Config whose data directory is an isolated tmp dir."""
    return dataclasses.replace(CFG, data_root=tmp_path)
