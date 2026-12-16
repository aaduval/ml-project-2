"""What a research result was computed from: the src/ tree's git SHA and a data fingerprint."""

import hashlib
import logging
import subprocess
from pathlib import Path

from acras_v1.config import Config
from acras_v1.dataset import windows_dir
from acras_v1.labels import calibration_path, inaudible_path

log = logging.getLogger(__name__)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True,
                          timeout=30).stdout.strip()


def code_version(allow_dirty: bool = False, repo: Path | None = None) -> str:
    """The last commit that touched src/ (docs and plan commits do not move it). Raises
    RuntimeError if src/ has uncommitted changes, unless `allow_dirty` (then "<sha>-dirty", with
    a warning). "unknown", with a warning, if git cannot say."""
    cwd = repo or Path(__file__).parent
    try:
        sha = _git(cwd, "log", "-1", "--format=%H", "--", ":/src")
        dirty = _git(cwd, "status", "--porcelain", "--", ":/src")
    except (OSError, subprocess.SubprocessError):
        sha, dirty = "", ""
    if not sha:
        log.warning("code version is UNKNOWN: git could not name the last src/ commit")
        return "unknown"
    if dirty and not allow_dirty:
        raise RuntimeError("src/ has uncommitted changes, so the results would not name their "
                           "code; commit them, or pass --allow-dirty-src")
    if dirty:
        log.warning("src/ is dirty: results are recorded as %s-dirty", sha)
        return f"{sha}-dirty"
    return sha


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
