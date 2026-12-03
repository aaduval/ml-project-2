"""What a research result was computed from: the code's git SHA and a data fingerprint."""

import hashlib
import subprocess
from pathlib import Path

from acras.config import Config
from acras.dataset import windows_dir
from acras.labels import calibration_path, inaudible_path


def git_sha() -> str:
    """`git describe --always --dirty` of the code's checkout ("-dirty": uncommitted edits)."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"],
                             cwd=Path(__file__).parent, capture_output=True, text=True,
                             check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip()


def data_fingerprint(cfg: Config) -> str:
    """16 hex digits over the path, size and mtime of every file of the labels and windows
    trees, inaudible.parquet and calibration.json: a rebuild of any of them changes it."""
    data = cfg.data_dir()
    h = hashlib.sha256()
    for root in (data / "interim" / "labels", windows_dir(cfg), inaudible_path(cfg),
                 calibration_path(cfg)):
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for f in files:
            st = f.stat() if f.is_file() else None
            stamp = f"{st.st_size}|{st.st_mtime_ns}" if st else "missing"
            h.update(f"{f.relative_to(data)}|{stamp}\n".encode())
    return h.hexdigest()[:16]
