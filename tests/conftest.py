import dataclasses
from datetime import date
from pathlib import Path

import pytest
from helpers import write_slot

from acras.config import CFG, Config
from acras.download import SoundSlot, load_slots


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> Config:
    """Config whose data and output directories are an isolated tmp dir."""
    return dataclasses.replace(CFG, data_root=tmp_path, out_root=tmp_path)


@pytest.fixture
def one_slot_study(tmp_cfg: Config) -> tuple[Config, SoundSlot]:
    """One 900 s prop slot (sound, labels, slots.parquet) on a winter study day; (cfg, slot)."""
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    return tmp_cfg, load_slots(tmp_cfg)[0]
