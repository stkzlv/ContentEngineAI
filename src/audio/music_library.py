"""A local music library with moods and rotation (design 0048).

A folder holds the tracks and a `library.yaml` manifest naming each track's
file, mood, licence and attribution. Within a mood the track used longest ago
is taken first, read from the render-choices log, and each track is brought to
one measured loudness so every bed sits the same distance under the voice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.audio.licence import is_allowed
from src.utils.render_choices_store import latest_per_product, load_recent

logger = logging.getLogger(__name__)

MANIFEST_NAME = "library.yaml"
LOUDNESS_CACHE = ".loudness.json"
# The render-choices field that names a library track by its file.
TRACK_FIELD = "music_track"


class LibraryTrack(BaseModel):
    """One track in the manifest."""

    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    mood: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    license_url: str = ""
    # Replaces the measured level when set.
    gain_db: float | None = Field(None, ge=-40.0, le=20.0)

    @model_validator(mode="after")
    def _normalise(self) -> LibraryTrack:
        self.mood = self.mood.strip().lower()
        # One word, so a model's one-word answer can name it (REQ-CNT-211).
        if not self.mood or any(c.isspace() for c in self.mood):
            raise ValueError(f"mood {self.mood!r} must be one word")
        return self


class LibraryManifest(BaseModel):
    """`library.yaml`: the default mood and the tracks."""

    model_config = ConfigDict(extra="forbid")

    default_mood: str = Field(min_length=1)
    tracks: list[LibraryTrack] = Field(min_length=1)

    @model_validator(mode="after")
    def _moods_and_files(self) -> LibraryManifest:
        self.default_mood = self.default_mood.strip().lower()
        if self.default_mood not in self.moods():
            raise ValueError(
                f"default_mood {self.default_mood!r} has no track; "
                f"moods: {', '.join(self.moods())}"
            )
        files = [t.file for t in self.tracks]
        doubled = sorted({f for f in files if files.count(f) > 1})
        if doubled:
            raise ValueError(f"tracks listed twice: {', '.join(doubled)}")
        return self

    def moods(self) -> list[str]:
        return sorted({t.mood for t in self.tracks})

    def track(self, name: str) -> LibraryTrack | None:
        """A track by its file, its file name, or its file name's stem.

        Raises ValueError when the name matches more than one track.
        """
        exact = [t for t in self.tracks if t.file == name]
        if exact:
            return exact[0]
        matches = [
            t for t in self.tracks if name in (Path(t.file).name, Path(t.file).stem)
        ]
        if len(matches) > 1:
            raise ValueError(
                f"{name!r} matches more than one track: "
                + ", ".join(t.file for t in matches)
            )
        return matches[0] if matches else None


def load_manifest(folder: Path, allowed_licences: list[str] | None) -> LibraryManifest:
    """Read and check `folder/library.yaml`.

    Raises ValueError naming each track whose file is missing or whose licence
    is not allowed, so the config is refused at load rather than a render.
    """
    path = folder / MANIFEST_NAME
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        manifest = LibraryManifest.model_validate(raw)
    except OSError as e:
        raise ValueError(f"music library manifest {path} can't be read: {e}") from e
    except (yaml.YAMLError, ValidationError) as e:
        raise ValueError(f"music library manifest {path} is invalid: {e}") from e
    problems = []
    for track in manifest.tracks:
        if Path(track.file).is_absolute() or ".." in Path(track.file).parts:
            problems.append(f"{track.file}: must be a file inside {folder}")
        elif not (folder / track.file).is_file():
            problems.append(f"{track.file}: file not found")
        elif not is_allowed(track.license, allowed_licences):
            problems.append(
                f"{track.file}: licence {track.license!r} is not in "
                "allowed_music_licenses"
            )
    if problems:
        raise ValueError("music library refused: " + "; ".join(problems))
    return manifest


def last_uses(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Each library track's last use, as its index in the rows; higher is newer."""
    uses: dict[str, int] = {}
    for i, row in enumerate(latest_per_product(rows)):
        name = row.get(TRACK_FIELD)
        if isinstance(name, str) and name:
            uses[name] = i
    return uses


def pick_track(
    manifest: LibraryManifest, mood: str, uses: dict[str, int]
) -> LibraryTrack:
    """The track in `mood` used longest ago; a never-used one first, ties by name.

    A mood with no track falls back to the default mood.
    """
    in_mood = [t for t in manifest.tracks if t.mood == mood]
    if not in_mood:
        logger.warning(
            "Music library has no %r track; using the default mood %r",
            mood,
            manifest.default_mood,
        )
        in_mood = [t for t in manifest.tracks if t.mood == manifest.default_mood]
    return min(in_mood, key=lambda t: (uses.get(t.file, -1), t.file))


def recent_uses(outputs_dir: Path) -> dict[str, int]:
    """`last_uses` over every recorded render."""
    return last_uses(load_recent(outputs_dir, 0))


_INPUT_I = re.compile(r'"input_i"\s*:\s*"(-?[\d.]+|-inf)"')


def measure_lufs(path: Path, ffmpeg: str = "ffmpeg") -> float | None:
    """The file's integrated loudness in LUFS, from FFmpeg's `loudnorm` pass."""
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        "loudnorm=print_format=json",
        "-f",
        "null",
        "-",
    ]
    try:
        done = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            # FFmpeg prints a file's tags as stored; a Latin-1 tag is not UTF-8.
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("Could not measure the loudness of %s: %s", path.name, e)
        return None
    match = _INPUT_I.search(done.stderr)
    if done.returncode != 0 or not match or match.group(1) == "-inf":
        logger.warning("Could not measure the loudness of %s", path.name)
        return None
    return float(match.group(1))


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def track_loudness(
    folder: Path, track: LibraryTrack, ffmpeg: str = "ffmpeg"
) -> float | None:
    """The track's measured loudness, cached beside the manifest by file hash."""
    path = folder / track.file
    cache_path = folder / LOUDNESS_CACHE
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):
        cache = {}
    try:
        digest = _digest(path)
    except OSError as e:
        logger.warning("Could not read %s: %s", path, e)
        return None
    cached = cache.get(digest)
    if isinstance(cached, int | float):
        return float(cached)
    measured = measure_lufs(path, ffmpeg)
    if measured is None:
        return None
    cache[digest] = measured
    try:
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), "utf-8")
    except OSError as e:
        # A read-only library still works; the track is measured each run.
        logger.debug("Could not cache the loudness in %s: %s", cache_path, e)
    return measured


def track_gain_db(
    folder: Path, track: LibraryTrack, target_lufs: float, ffmpeg: str = "ffmpeg"
) -> float:
    """The gain that brings the track to `target_lufs`; the manifest's wins.

    An unmeasurable track gets no gain rather than failing the render.
    """
    if track.gain_db is not None:
        return track.gain_db
    measured = track_loudness(folder, track, ffmpeg)
    if measured is None:
        return 0.0
    return round(target_lufs - measured, 2)
