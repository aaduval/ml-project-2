import logging
import subprocess
from pathlib import Path

import pytest

from acras_v1.research.provenance import code_version


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
        capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "docs" / "plan.md").write_text("v1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_code_version_is_the_last_commit_touching_src(repo):
    first = code_version(repo=repo)
    assert first == git(repo, "rev-parse", "HEAD")
    (repo / "docs" / "plan.md").write_text("v2\n")  # a doc edit neither dirties nor moves it
    assert code_version(repo=repo) == first
    git(repo, "commit", "-qam", "docs")
    assert git(repo, "rev-parse", "HEAD") != first and code_version(repo=repo) == first
    (repo / "src" / "a.py").write_text("x = 2\n")
    git(repo, "commit", "-qam", "src")
    assert code_version(repo=repo) != first  # a src change is a new version


def test_a_dirty_src_refuses_unless_allowed(repo, caplog):
    sha = code_version(repo=repo)
    (repo / "src" / "a.py").write_text("x = 3\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        code_version(repo=repo)
    with caplog.at_level(logging.WARNING):
        assert code_version(allow_dirty=True, repo=repo) == f"{sha}-dirty"
    assert "dirty" in caplog.text


def test_an_untracked_src_file_is_dirty(repo):
    (repo / "src" / "new.py").write_text("y = 1\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        code_version(repo=repo)


def test_no_git_is_unknown_with_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert code_version(repo=tmp_path) == "unknown"
    assert "UNKNOWN" in caplog.text
