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
            target = shims / entry.name
            # `exists()` follows links, so it misses a shim that points at a
            # dangling link, and the same name in a later directory collides.
            if entry.name != "systemd-run" and not os.path.lexists(target):
                target.symlink_to(entry)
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


def test_a_dangling_link_named_in_two_path_directories_is_shimmed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CI runner's PATH held one, in `/bin` and again in `/usr/bin`."""
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "gone-tool").symlink_to(tmp_path / "no-such-file")
        (folder / "systemd-run").write_text("", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{tmp_path / 'first'}{os.pathsep}{tmp_path / 'second'}")

    shims = Path(path_without_systemd_run(tmp_path))

    assert [entry.name for entry in shims.iterdir()] == ["gone-tool"]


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
