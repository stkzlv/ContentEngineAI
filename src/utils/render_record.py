"""A render's kept record: the files a later read needs (design 0050).

The producer keeps the timing files out of `temp/` before a successful run
removes it; cleanup copies the record into `<archive_dir>/records/<id>/`
before it deletes the product directory; a reply reads the parent's title and
script back from it. Both sides name the files here, since the publisher may
not import the video package.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from src.utils.config_overlay import read_config_yaml
from src.utils.outputs_paths import get_project_root

logger = logging.getLogger(__name__)

# Inside a product directory: what the producer keeps from `temp/`.
KEPT_DIR = "record"
RECORDS_DIR = "records"
MANIFEST = "record.json"
FINAL_VIDEO = "video_*.mp4"

# Files in `temp/` worth more than the run: the script, the word and caption
# timings, the assembly command, and what later steps write (beat plan, fact
# check, model decisions, render report).
KEPT_TEMP_FILES: tuple[str, ...] = (
    "script.txt",
    "whisper_transcript.json",
    "subtitles*",
    "pycaps_metadata.json",
    "*ffmpeg_command.log",
    "beat_plan.json",
    "script_fact_check.json",
    "model_decisions.json",
    "render_report.json",
)

# Relative to the product directory. A debug run keeps `temp/`; a normal run
# leaves the same files in `record/`.
DEFAULT_RECORD_FILES: tuple[str, ...] = (
    FINAL_VIDEO,
    "*.cover.json",
    "data.json",
    "metadata.json",
    "script.json",
    *(f"{KEPT_DIR}/{name}" for name in KEPT_TEMP_FILES),
    *(f"temp/{name}" for name in KEPT_TEMP_FILES),
)


def keep_render_files(product_dir: Path, temp_dir: Path) -> list[Path]:
    """Copy the record's files out of `temp_dir` before it is removed.

    Best effort, like the script record: the render still succeeded. A
    re-render replaces the earlier files, so none outlives its render.
    """
    kept: list[Path] = []
    target = product_dir / KEPT_DIR
    try:
        files = sorted(
            f
            for f in temp_dir.iterdir()
            if f.is_file()
            and any(fnmatch.fnmatch(f.name, pat) for pat in KEPT_TEMP_FILES)
        )
        if target.is_dir():
            shutil.rmtree(target)
        if not files:
            return kept
        target.mkdir()
        for f in files:
            shutil.copy2(f, target / f.name)
            kept.append(target / f.name)
    except OSError as e:
        logger.warning("Could not keep the render files of %s: %s", product_dir, e)
    return kept


def match_record_files(
    product_dir: Path, patterns: list[str] | tuple[str, ...]
) -> list[str]:
    """The files under `product_dir` that match a pattern, as relative paths."""
    found: set[str] = set()
    for pattern in patterns:
        for path in product_dir.glob(pattern):
            if path.is_file():
                found.add(path.relative_to(product_dir).as_posix())
    return sorted(found)


def has_final_video(files: list[str]) -> bool:
    """Whether a record's file list holds a final video at its root."""
    return any("/" not in f and fnmatch.fnmatch(f, FINAL_VIDEO) for f in files)


def files_size(product_dir: Path, files: list[str]) -> int:
    """Total size in bytes of `files` under `product_dir`."""
    return sum((product_dir / f).stat().st_size for f in files)


def copy_record(
    product_dir: Path, dest: Path, files: list[str], kind: str | None
) -> Path:
    """Copy `files` into `dest`, replacing an older record of the same id.

    The copy is staged beside `dest` and renamed into place, so a failed copy
    leaves the older record, or none, and never half of one. Raises OSError.
    """
    staging = dest.with_name(f".{dest.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        for rel in files:
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(product_dir / rel, target)
        manifest = {
            "record_id": dest.name,
            "kind": kind,
            "kept_at": datetime.now(UTC).isoformat(),
            "files": files,
            "size_bytes": files_size(product_dir, files),
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2), "utf-8")
        if dest.exists():
            shutil.rmtree(dest)
        staging.rename(dest)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest


def records_root(archive_dir: Path) -> Path:
    """Where kept records live under an archive directory."""
    return archive_dir / RECORDS_DIR


def configured_archive_dir() -> Path | None:
    """The publisher's `cleanup.archive_dir`, read without validating the rest.

    The producer reads it to find a kept record; loading the publisher's own
    config would demand its API key.
    """
    try:
        raw = read_config_yaml(get_project_root() / "config" / "publisher.yaml")
    except (OSError, ValueError, yaml.YAMLError) as e:
        logger.debug("No publisher config for the archive directory: %s", e)
        return None
    cleanup = raw.get("cleanup") if isinstance(raw, dict) else None
    if not isinstance(cleanup, dict):
        return None
    value = cleanup.get("archive_dir")
    if not isinstance(value, str) or not value:
        return None
    return Path(value)


def find_kept_record(outputs_dir: Path, record_id: str) -> Path | None:
    """A record's kept copy: under the outputs root's archive, else the
    configured archive directory.
    """
    candidates = [records_root(outputs_dir / "archive") / record_id]
    configured = configured_archive_dir()
    if configured is not None:
        # Cleanup resolves a relative archive_dir against its own working
        # directory; the project root is where scheduled runs start.
        candidates.append(records_root(configured) / record_id)
        if not configured.is_absolute():
            root = get_project_root() / configured
            candidates.append(records_root(root) / record_id)
    return next((c for c in candidates if c.is_dir()), None)


@dataclass(frozen=True)
class KeptRecord:
    """One kept record, as its manifest describes it."""

    path: Path
    record_id: str
    kind: str | None
    kept_at: datetime | None
    size_bytes: int


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads((path / MANIFEST).read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def list_records(root: Path) -> list[KeptRecord]:
    """Every kept record under `root`, oldest first; unknown dates last."""
    if not root.is_dir():
        return []
    records = []
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        if path.name.startswith("."):
            continue  # a staged copy
        data = _read_manifest(path)
        kept_at = None
        if isinstance(data.get("kept_at"), str):
            try:
                kept_at = datetime.fromisoformat(data["kept_at"])
            except ValueError:
                kept_at = None
        size = data.get("size_bytes")
        records.append(
            KeptRecord(
                path=path,
                record_id=path.name,
                kind=data.get("kind") if isinstance(data.get("kind"), str) else None,
                kept_at=kept_at,
                size_bytes=size if isinstance(size, int) else 0,
            )
        )
    far = datetime.max.replace(tzinfo=UTC)
    return sorted(records, key=lambda r: r.kept_at or far)


def records_older_than(
    root: Path, days: int, now: datetime | None = None
) -> list[KeptRecord]:
    """Kept records older than `days`; one without a date is never old."""
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
    return [r for r in list_records(root) if r.kept_at and r.kept_at < cutoff]
