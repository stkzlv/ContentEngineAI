"""Checks on the finished render (design 0049, REQ-VID-190 to REQ-VID-196).

One decoding pass measures the file's loudness, black stretches and frozen
stretches; the MP4 box layout says whether the index comes first; the
container gives the length. Two misses are corrected without touching the
video stream: loudness by a second `loudnorm` pass over the audio, and the
layout by a remux. Everything measured goes into one report.
"""

from __future__ import annotations

import json
import logging
import re
import struct
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LOUDNESS = "loudness"
BLACK = "black"
FREEZE = "freeze"
FASTSTART = "faststart"
LENGTH = "length"
CHECKS = (LOUDNESS, BLACK, FREEZE, FASTSTART, LENGTH)
# In the run's temp directory, beside the other assembly records.
VISUAL_TIMELINE = "visual_timeline.json"
REPORT = "render_report.json"

PASS = "pass"  # noqa: S105 (a result label)
FAIL = "fail"
CORRECTED = "corrected"
UNMEASURED = "unmeasured"
SKIPPED = "skipped"
# A check that ends here has done its job; `fail_on` fails the run otherwise.
PASSING = (PASS, CORRECTED, SKIPPED)

_BLACK = re.compile(
    r"black_start:\s*(?P<start>-?[\d.]+)\s+black_end:\s*(?P<end>-?[\d.]+)"
)
_FREEZE_START = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*(-?[\d.]+)")
_FREEZE_END = re.compile(r"lavfi\.freezedetect\.freeze_end:\s*(-?[\d.]+)")
_LOUDNORM_JSON = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}")
_LOUDNORM_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")


@dataclass(frozen=True)
class Stretch:
    """A span of the video, in seconds from its start."""

    start: float
    end: float

    @property
    def length(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float]:
        return {"start": round(self.start, 2), "length": round(self.length, 2)}


@dataclass
class Analysis:
    """What one decoding pass measured; `None` where it measured nothing."""

    loudness: dict[str, float] | None = None
    black: list[Stretch] = field(default_factory=list)
    freeze: list[Stretch] = field(default_factory=list)
    video_measured: bool = False


@dataclass(frozen=True)
class LoudnessTarget:
    """The mix's own target, from `audio_settings`."""

    lufs: float
    true_peak_db: float
    range_lu: float
    sample_rate: int
    codec: str
    bitrate: str


@dataclass(frozen=True)
class CheckLimits:
    """The `render_checks` settings a run needs, as plain values."""

    correct: bool = True
    loudness_tolerance_lu: float = 1.0
    min_black_sec: float = 0.5
    max_freeze_sec: float = 2.0
    length_tolerance_sec: float = 3.0
    timeout_sec: float = 300.0


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            # FFmpeg prints a file's tags as stored; a Latin-1 tag is not UTF-8.
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("Render check command failed to run: %s", e)
        return None


def parse_loudness(stderr: str) -> dict[str, float] | None:
    """The measured values from `loudnorm=print_format=json`, or None."""
    match = _LOUDNORM_JSON.search(stderr)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        values = {key: float(data[key]) for key in _LOUDNORM_KEYS}
    except (ValueError, KeyError, TypeError):
        return None
    # Silence measures as -inf, which loudnorm can't correct from.
    if any(v != v or v in (float("inf"), float("-inf")) for v in values.values()):
        return None
    return values


def parse_stretches(
    stderr: str, end: float | None = None
) -> tuple[list[Stretch], list[Stretch]]:
    """Black and frozen stretches from `blackdetect` and `freezedetect`.

    A freeze still running when the file ends has a start and no end; it runs
    to `end`, the file's length, and is dropped when that is unknown.
    """
    black = [
        Stretch(float(m.group("start")), float(m.group("end")))
        for m in _BLACK.finditer(stderr)
    ]
    starts = [float(s) for s in _FREEZE_START.findall(stderr)]
    ends = [float(e) for e in _FREEZE_END.findall(stderr)]
    freeze = [Stretch(s, e) for s, e in zip(starts, ends, strict=False)]
    if end is not None and len(starts) == len(ends) + 1 and end > starts[-1]:
        freeze.append(Stretch(starts[-1], end))
    return black, freeze


def analyse(
    path: Path,
    ffmpeg: str,
    limits: CheckLimits,
    *,
    video: bool = True,
    end: float | None = None,
) -> Analysis:
    """Measure loudness, and with `video` black and frozen stretches, in one pass."""
    if video:
        graph = (
            f"[0:v]blackdetect=d={limits.min_black_sec},"
            f"freezedetect=d={limits.max_freeze_sec}[v];"
            "[0:a]loudnorm=print_format=json[a]"
        )
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        graph = "[0:a]loudnorm=print_format=json[a]"
        maps = ["-map", "[a]"]
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-filter_complex",
        graph,
        *maps,
        "-f",
        "null",
        "-",
    ]
    done = _run(cmd, limits.timeout_sec)
    if done is None or done.returncode != 0:
        if done is not None:
            logger.warning(
                "Could not analyse %s: %s", path.name, done.stderr.strip()[-300:]
            )
        return Analysis()
    black, freeze = parse_stretches(done.stderr, end) if video else ([], [])
    return Analysis(
        loudness=parse_loudness(done.stderr),
        black=black,
        freeze=freeze,
        video_measured=video,
    )


def index_first(path: Path) -> bool | None:
    """Whether the MP4 index (`moov`) comes before the media data (`mdat`).

    Walks the top-level boxes; None when the file has neither, or isn't an
    MP4 the walk can read.
    """
    try:
        with path.open("rb") as f:
            size_total = path.stat().st_size
            offset = 0
            while offset + 8 <= size_total:
                f.seek(offset)
                header = f.read(8)
                size, kind = struct.unpack(">I4s", header)
                if size == 1:
                    size = struct.unpack(">Q", f.read(8))[0]
                elif size == 0:
                    size = size_total - offset
                if kind == b"moov":
                    return True
                if kind == b"mdat":
                    return False
                if size < 8:
                    return None
                offset += size
    except (OSError, struct.error):
        return None
    return None


def uncovered(stretch: Stretch, holds: Iterable[Stretch]) -> float:
    """How much of `stretch` lies outside every hold, in seconds."""
    pieces = [stretch]
    for hold in holds:
        nxt: list[Stretch] = []
        for piece in pieces:
            if hold.end <= piece.start or hold.start >= piece.end:
                nxt.append(piece)
                continue
            if hold.start > piece.start:
                nxt.append(Stretch(piece.start, hold.start))
            if hold.end < piece.end:
                nxt.append(Stretch(hold.end, piece.end))
        pieces = nxt
    return sum(p.length for p in pieces)


def _off_target(loudness: dict[str, float], target: LoudnessTarget) -> float:
    return abs(loudness["input_i"] - target.lufs)


def correct_loudness(
    path: Path,
    out: Path,
    ffmpeg: str,
    measured: dict[str, float],
    target: LoudnessTarget,
    timeout: float,
) -> bool:
    """Write `out` with the audio brought to the target and the video copied.

    The second pass of the `loudnorm` author's two-pass method: the measured
    values and the offset go back into the filter, which applies one gain
    where the true-peak limit allows it. The index goes first while the file
    is being written anyway.
    """
    audio = (
        f"loudnorm=I={target.lufs}:TP={target.true_peak_db}:LRA={target.range_lu}:"
        f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:"
        f"measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:linear=true,"
        f"aresample={target.sample_rate}"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v",
        "-map",
        "0:a",
        "-map_metadata",
        "0",
        "-c:v",
        "copy",
        "-af",
        audio,
        "-c:a",
        target.codec,
        "-b:a",
        target.bitrate,
        "-movflags",
        "+faststart",
        str(out),
    ]
    done = _run(cmd, timeout)
    if done is None or done.returncode != 0 or not out.exists():
        if done is not None:
            logger.warning("Loudness correction failed: %s", done.stderr.strip()[-300:])
        out.unlink(missing_ok=True)
        return False
    return True


def remux_faststart(path: Path, out: Path, ffmpeg: str, timeout: float) -> bool:
    """Write `out` with every stream copied and the index first."""
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0",
        "-map_metadata",
        "0",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(out),
    ]
    done = _run(cmd, timeout)
    if done is None or done.returncode != 0 or not out.exists():
        if done is not None:
            logger.warning("Faststart remux failed: %s", done.stderr.strip()[-300:])
        out.unlink(missing_ok=True)
        return False
    return True


def length_range(
    seconds: Sequence[int] | None, tolerance: float
) -> tuple[float, float] | None:
    """The accepted length: the spoken target widened by `tolerance` each side."""
    if not seconds:
        return None
    low, high = seconds
    return max(0.0, low - tolerance), high + tolerance


def loudness_entry(
    before: dict[str, float] | None,
    after: dict[str, float] | None,
    target: LoudnessTarget,
    tolerance: float,
    *,
    attempted: bool,
) -> dict[str, Any]:
    """The report entry for loudness, both measurements when corrected."""
    entry: dict[str, Any] = {
        "target_lufs": target.lufs,
        "tolerance_lu": tolerance,
        "measured_lufs": None if before is None else before["input_i"],
        "true_peak_db": None if before is None else before["input_tp"],
    }
    if before is None:
        entry["result"] = UNMEASURED
        return entry
    if _off_target(before, target) <= tolerance:
        entry["result"] = PASS
        return entry
    if not attempted:
        entry["result"] = FAIL
        return entry
    if after is None:
        entry["result"] = FAIL
        entry["correction"] = "failed"
        return entry
    entry["corrected_lufs"] = after["input_i"]
    entry["corrected_true_peak_db"] = after["input_tp"]
    entry["result"] = CORRECTED if _off_target(after, target) <= tolerance else FAIL
    return entry


def stretch_entry(
    stretches: list[Stretch],
    measured: bool,
    limit: float,
    holds: Sequence[Stretch] = (),
    *,
    inclusive: bool = False,
) -> dict[str, Any]:
    """The report entry for black or frozen stretches outside `holds`.

    A stretch is a finding when the part outside every hold is longer than
    `limit`, or `limit` or longer with `inclusive`.
    """
    if not measured:
        return {"result": UNMEASURED, "limit_sec": limit, "findings": []}
    findings = []
    for s in stretches:
        outside = uncovered(s, holds)
        if outside > limit or (inclusive and outside >= limit):
            findings.append({**s.to_dict(), "outside_holds_sec": round(outside, 2)})
    return {
        "result": FAIL if findings else PASS,
        "limit_sec": limit,
        "findings": findings,
    }


def failing(report: dict[str, Any], fail_on: Iterable[str]) -> list[str]:
    """The checks in `fail_on` whose result is not a passing one."""
    checks = report.get("checks", {})
    return [
        name
        for name in fail_on
        if (checks.get(name) or {}).get("result", UNMEASURED) not in PASSING
    ]


def run_checks(
    path: Path,
    ffmpeg: str,
    limits: CheckLimits,
    work_dir: Path,
    *,
    loudness_target: LoudnessTarget | None,
    holds: Sequence[Stretch],
    duration: float,
    length_seconds: Sequence[int] | None,
) -> dict[str, Any]:
    """Measure `path`, correct what `limits.correct` allows, and report.

    A correction writes into `work_dir` and replaces `path` only once the new
    file exists, so a failed pass leaves the render as it was.
    """
    analysis = analyse(path, ffmpeg, limits, end=duration if duration > 0 else None)
    first = index_first(path)
    checks: dict[str, Any] = {}

    # Loudness.
    if loudness_target is None:
        checks[LOUDNESS] = {"result": SKIPPED, "reason": "normalization off"}
    else:
        before = analysis.loudness
        after = None
        attempted = (
            limits.correct
            and before is not None
            and _off_target(before, loudness_target) > limits.loudness_tolerance_lu
        )
        if attempted and before is not None:
            fixed = work_dir / f"{path.stem}_loudness{path.suffix}"
            if correct_loudness(
                path, fixed, ffmpeg, before, loudness_target, limits.timeout_sec
            ):
                fixed.replace(path)
                after = analyse(path, ffmpeg, limits, video=False).loudness
        checks[LOUDNESS] = loudness_entry(
            before,
            after,
            loudness_target,
            limits.loudness_tolerance_lu,
            attempted=attempted,
        )

    # Black stretches, then freezes; a black stretch is reported once, as black.
    checks[BLACK] = stretch_entry(
        analysis.black, analysis.video_measured, limits.min_black_sec, inclusive=True
    )
    freeze_holds = [*holds, *analysis.black]
    checks[FREEZE] = stretch_entry(
        analysis.freeze, analysis.video_measured, limits.max_freeze_sec, freeze_holds
    )
    checks[FREEZE]["holds"] = [h.to_dict() for h in holds]

    # Streaming layout, judged on the file as rendered.
    now_first = index_first(path)
    if first is None:
        checks[FASTSTART] = {"result": UNMEASURED, "index_first": None}
    elif first:
        checks[FASTSTART] = {"result": PASS, "index_first": True}
    elif now_first:
        # The loudness pass already wrote the index first.
        checks[FASTSTART] = {"result": CORRECTED, "index_first": False}
    elif limits.correct:
        remuxed = work_dir / f"{path.stem}_faststart{path.suffix}"
        if remux_faststart(path, remuxed, ffmpeg, limits.timeout_sec):
            remuxed.replace(path)
        checks[FASTSTART] = {
            "result": CORRECTED if index_first(path) else FAIL,
            "index_first": False,
        }
    else:
        checks[FASTSTART] = {"result": FAIL, "index_first": False}

    # Length.
    accepted = length_range(length_seconds, limits.length_tolerance_sec)
    if duration <= 0:
        checks[LENGTH] = {"result": UNMEASURED, "measured_sec": None}
    elif accepted is None:
        checks[LENGTH] = {"result": SKIPPED, "measured_sec": round(duration, 2)}
    else:
        low, high = accepted
        checks[LENGTH] = {
            "result": PASS if low <= duration <= high else FAIL,
            "measured_sec": round(duration, 2),
            "accepted_sec": [round(low, 2), round(high, 2)],
        }

    return {"file": path.name, "checks": checks}


def timeline_record(
    timed_visuals: Sequence[tuple[Path, float, bool]],
    transition_sec: float,
    screens: Sequence[tuple[Path, float, float]] = (),
) -> dict[str, Any]:
    """The assembled timeline, for the freeze check's planned holds.

    Segment starts follow the crossfade offsets the visual chain uses: each
    segment after the first starts one transition before the last one ends.
    """
    overlap = transition_sec if len(timed_visuals) > 1 else 0.0
    segments = []
    start = 0.0
    for media, length, is_video in timed_visuals:
        segments.append(
            {
                "start": round(start, 3),
                "length": round(length, 3),
                "media": str(media),
                "still": not is_video,
            }
        )
        start += length - overlap
    return {
        "segments": segments,
        "screens": [
            {"start": round(s, 3), "end": round(e, 3), "media": str(media)}
            for media, s, e in screens
        ],
    }


def holds_from_timeline(record: dict[str, Any] | None) -> list[Stretch]:
    """The still segments and step screens of a stored timeline."""
    if not record:
        return []
    holds = []
    try:
        for seg in record.get("segments", []):
            if seg.get("still"):
                start = float(seg["start"])
                holds.append(Stretch(start, start + float(seg["length"])))
        for screen in record.get("screens", []):
            holds.append(Stretch(float(screen["start"]), float(screen["end"])))
    except (KeyError, TypeError, ValueError) as e:
        logger.warning("Unreadable visual timeline, no planned holds: %s", e)
        return []
    return holds
