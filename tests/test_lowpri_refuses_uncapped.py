"""The lowpri targets refuse to run without their memory cap.

When `systemd-run` was missing they printed a warning and ran uncapped,
which is the case the cap exists for. `ALLOW_UNCAPPED=1` is the opt-out.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    shutil.which("make") is None or shutil.which("ionice") is None,
    reason="needs make and ionice",
)


def path_without_systemd_run(tmp_path: Path) -> str:
    """A PATH holding every command on the current one but `systemd-run`."""
    shims = tmp_path / "bin"
    shims.mkdir()
    for directory in os.environ["PATH"].split(os.pathsep):
        folder = Path(directory)
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            # A dangling link is no command: skip it, so it neither shadows a
            # live one later on PATH nor collides with its own second copy.
            if (
                entry.name == "systemd-run"
                or not os.path.exists(entry)
                or os.path.lexists(shims / entry.name)
            ):
                continue
            (shims / entry.name).symlink_to(entry)
    return str(shims)


def run_target(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", "-s", "test-lowpri", "ARGS=--version"],
        cwd=REPO,
        env={**os.environ, "PATH": path_without_systemd_run(tmp_path), **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


def _path_of(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Two PATH directories, each with a `systemd-run` and a dangling link."""
    folders = (tmp_path / "first", tmp_path / "second")
    for folder in folders:
        folder.mkdir()
        (folder / "gone-tool").symlink_to(tmp_path / "no-such-file")
        (folder / "systemd-run").write_text("", encoding="utf-8")
    monkeypatch.setenv("PATH", os.pathsep.join(str(folder) for folder in folders))
    return folders


def test_a_dangling_link_in_two_path_directories_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CI runner's PATH held one, in `/bin` and again in `/usr/bin`."""
    _path_of(tmp_path, monkeypatch)

    shims = Path(path_without_systemd_run(tmp_path))

    assert list(shims.iterdir()) == []


def test_a_dangling_link_does_not_shadow_a_live_command_later_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, second = _path_of(tmp_path, monkeypatch)
    (second / "gone-tool").unlink()
    (second / "gone-tool").write_text("", encoding="utf-8")

    shims = Path(path_without_systemd_run(tmp_path))

    assert [entry.name for entry in shims.iterdir()] == ["gone-tool"]
    assert (shims / "gone-tool").resolve() == second / "gone-tool"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_a_link_into_a_directory_it_cannot_read_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Path.exists()` raises there; the helper must not."""
    first, _ = _path_of(tmp_path, monkeypatch)
    closed = tmp_path / "closed"
    closed.mkdir()
    (closed / "tool").write_text("", encoding="utf-8")
    (first / "closed-tool").symlink_to(closed / "tool")
    closed.chmod(0)
    try:
        shims = Path(path_without_systemd_run(tmp_path))
        assert list(shims.iterdir()) == []
    finally:
        closed.chmod(0o700)


@pytest.mark.req("REQ-OPS-040")
def test_without_systemd_run_the_target_refuses(tmp_path: Path) -> None:
    result = run_target(tmp_path)
    assert result.returncode != 0
    assert "refusing to run without the memory cap" in result.stdout + result.stderr


@pytest.mark.req("REQ-OPS-040")
def test_allow_uncapped_runs_it_anyway(tmp_path: Path) -> None:
    result = run_target(tmp_path, ALLOW_UNCAPPED="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no memory cap" in result.stdout


LOWPRI_TARGETS = [
    "test-lowpri",
    "batch-lowpri",
    "scrape-lowpri",
    "produce-lowpri",
    "publish-lowpri",
    "topics-batch",
]


@pytest.mark.req("REQ-OPS-104")
@pytest.mark.parametrize("target", LOWPRI_TARGETS)
def test_every_lowpri_run_is_the_oom_victim(target: str) -> None:
    """A capped run asks oomd to kill it, and every run raises its OOM score."""
    recipe = subprocess.run(
        ["make", "-n", target, "TOPICS=t.yaml"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    capped, _, uncapped = recipe.partition("ALLOW_UNCAPPED")

    assert "MemoryMax=" in capped and "MemorySwapMax=0" in capped
    assert "ManagedOOMMemoryPressure=kill" in capped
    assert "choom -n 1000 --" in capped
    assert "choom -n 1000 --" in uncapped
