"""Window models: every detector consumes WindowArrays and returns P(propeller)."""

from pathlib import Path
from typing import Protocol

import numpy as np

from acras_v1.dataset import WindowArrays, WindowSet


class WindowModel(Protocol):
    def fit(self, train: WindowSet, val: WindowSet) -> None: ...

    def predict_proba(self, x: WindowArrays) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> "WindowModel": ...
