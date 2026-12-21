"""Beat plans: what is on screen for each part of a topic's script (design 0046).

A topic's `beats` list ties each visual to the words it shows. Each beat names
`at`, a run of words copied from the script where the beat starts, and one
source: `stock` (a search phrase), `file` (a local video or image), `card`
(a line of text drawn as a frame) or `chart` (a chart drawn from a CSV file,
design 0047).

The plan is checked against the script before any media is fetched
(REQ-VID-176) and timed from the voiceover's word timings after
transcription (REQ-VID-177, REQ-VID-178).
"""

from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.video.chart_beats import (
    DEFAULT_MAX_POINTS,
    ChartError,
    ChartSpec,
    load_chart,
    parse_chart,
)
from src.video.delivery_plan import check_words
from src.video.step_visuals import BACKGROUND, font

logger = logging.getLogger(__name__)

SOURCES = ("stock", "file", "card", "chart")
# A drawn card's text: the frame's width share, and the most lines it wraps to
# before the type shrinks.
_CARD_TEXT_WIDTH = 0.84
_CARD_MAX_LINES = 4
_CARD_TEXT_SIZE = 0.09
_CARD_INK = "#ffffff"


class BeatPlanError(ValueError):
    """A beat plan that can't be rendered, with the beat named."""


@dataclass(frozen=True)
class Beat:
    """One beat: where it starts and what it shows.

    `kind` is one of `SOURCES`; `value` is the search phrase, the resolved
    file path, the card's text or a chart's data path. A chart's whole spec
    is `chart`.
    """

    at: str
    kind: str
    value: str
    chart: ChartSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.chart is not None:
            return {"at": self.at, "chart": self.chart.to_dict()}
        return {"at": self.at, self.kind: self.value}


def _name(index: int, beat: Any) -> str:
    at = beat.get("at") if isinstance(beat, dict) else getattr(beat, "at", None)
    return f"beat {index + 1}" + (f" ({at!r})" if isinstance(at, str) else "")


def parse_beats(raw: Any, base_dir: Path) -> list[Beat]:
    """Beats from a topic entry's `beats` list, in the shape it must have.

    A relative `file` resolves against `base_dir`, the directory of the file
    that names it, so a topics file and its media move together.
    """
    if not isinstance(raw, list) or not raw:
        raise BeatPlanError("'beats' must be a non-empty list")
    beats: list[Beat] = []
    for i, entry in enumerate(raw):
        name = _name(i, entry)
        if not isinstance(entry, dict):
            raise BeatPlanError(f"{name}: expected a mapping")
        unknown = set(entry) - {"at", *SOURCES}
        if unknown:
            raise BeatPlanError(
                f"{name}: unknown key(s): {', '.join(sorted(map(str, unknown)))}"
            )
        at = entry.get("at")
        if not isinstance(at, str) or not check_words(at):
            raise BeatPlanError(f"{name}: 'at' must be words copied from the script")
        kinds = [k for k in SOURCES if k in entry]
        if len(kinds) != 1:
            raise BeatPlanError(
                f"{name}: needs exactly one of {', '.join(SOURCES)}, got "
                + (", ".join(kinds) if kinds else "none")
            )
        kind = kinds[0]
        if kind == "chart":
            try:
                spec = parse_chart(entry[kind], base_dir)
            except ChartError as exc:
                raise BeatPlanError(f"{name}: {exc}") from None
            at_words = " ".join(at.split())
            beats.append(Beat(at=at_words, kind=kind, value=spec.data, chart=spec))
            continue
        value = entry[kind]
        if not isinstance(value, str) or not value.strip():
            raise BeatPlanError(f"{name}: '{kind}' must be non-empty text")
        value = " ".join(value.split())
        if kind == "file":
            path = Path(value).expanduser()
            # Absolute, so the stored plan means the same file from any
            # working directory.
            value = str((path if path.is_absolute() else base_dir / path).resolve())
        beats.append(Beat(at=" ".join(at.split()), kind=kind, value=value))
    return beats


def beats_from_records(raw: list[dict[str, Any]]) -> list[Beat]:
    """Beats from their stored form (`Beat.to_dict`), paths already resolved."""
    return parse_beats(raw, Path("/"))


def _find(words: list[str], key: list[str], start: int) -> int | None:
    for i in range(start, len(words) - len(key) + 1):
        if words[i : i + len(key)] == key:
            return i
    return None


def check_beats(
    beats: list[Beat], script: str, max_points: int | None = DEFAULT_MAX_POINTS
) -> list[int]:
    """Where each beat starts, as an index into the script's words.

    Refuses the plan, naming the beat, when an `at` is not in the script,
    the beats are out of script order, the first beat does not start at the
    first word, a `file` is missing (REQ-VID-176), or a chart's data can't be
    drawn (REQ-VID-185). Words are compared the way the voice word check
    compares them: case, punctuation, accents and apostrophes folded.
    """
    words = check_words(script)
    if not words:
        raise BeatPlanError("the script has no words to place beats on")
    starts: list[int] = []
    for i, beat in enumerate(beats):
        name = _name(i, beat)
        key = check_words(beat.at)
        after = starts[-1] + 1 if starts else 0
        found = _find(words, key, after)
        if found is None:
            where = (
                "out of script order"
                if _find(words, key, 0) is not None
                else ("not in the script")
            )
            raise BeatPlanError(f"{name}: 'at' is {where}")
        if i == 0 and found != 0:
            raise BeatPlanError(f"{name}: the first beat must start at the first word")
        if beat.kind == "file" and not Path(beat.value).is_file():
            raise BeatPlanError(f"{name}: file not found: {beat.value}")
        if beat.chart is not None:
            try:
                load_chart(beat.chart, max_points)
            except ChartError as exc:
                raise BeatPlanError(f"{name}: {exc}") from None
        starts.append(found)
    return starts


@dataclass
class TimedBeat:
    """A beat's place in the render, in seconds of the final video."""

    index: int
    start: float
    length: float
    matched: bool
    merged_into: int | None = None


def _script_to_transcript(
    script_words: list[str], spoken: list[dict[str, Any]]
) -> dict[int, float]:
    """Script word index -> start time of the transcript word it was heard as.

    Aligned once over the whole take. A replaced span maps its first word to
    the start of what replaced it, so "three" heard as "3" still places the
    beat on its word.
    """
    got: list[str] = []
    times: list[float] = []
    for w in spoken:
        try:
            start = float(w["start_time"])
        except (KeyError, TypeError, ValueError):
            continue
        for token in check_words(str(w.get("word", ""))):
            got.append(token)
            times.append(start)
    found: dict[int, float] = {}
    matcher = difflib.SequenceMatcher(a=script_words, b=got, autojunk=False)
    for op, a0, a1, b0, _b1 in matcher.get_opcodes():
        if op == "equal":
            for k in range(a1 - a0):
                found[a0 + k] = times[b0 + k]
        elif op == "replace":
            found[a0] = times[b0]
    return found


# Public for chart beats, which place their values by the same alignment.
script_word_times = _script_to_transcript


def time_beats(
    beats: list[Beat],
    starts: list[int],
    script: str,
    spoken: list[dict[str, Any]] | None,
    total: float,
    min_length: float,
) -> list[TimedBeat]:
    """Each beat's start and length in a render `total` seconds long.

    A beat starts at the first word of its `at` the transcript has, and holds
    until the next beat starts; the first starts at 0 and the last holds to
    the end. A beat whose words aren't heard, or heard no later than the beat
    before, shares the time between its timed neighbours (REQ-VID-177). With
    no word timings at all, every beat after the first shares the render
    evenly. A beat shorter than `min_length` merges into the one before; the
    first merges into the next (REQ-VID-178). Every beat is returned; a merged
    one keeps the time it had and names the beat that took it.
    """
    script_words = check_words(script)
    heard = _script_to_transcript(script_words, spoken or [])
    times: list[float | None] = []
    last = 0.0
    for i, (beat, start) in enumerate(zip(beats, starts, strict=True)):
        if i == 0:
            times.append(0.0)
            continue
        span = range(start, start + len(check_words(beat.at)))
        t = next((heard[k] for k in span if k in heard), None)
        if t is None or t <= last or t >= total:
            times.append(None)
            continue
        times.append(t)
        last = t
    timed = [TimedBeat(i, 0.0, 0.0, matched=t is not None) for i, t in enumerate(times)]
    i = 0
    while i < len(times):
        known = times[i]
        if known is not None:
            timed[i].start = known
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        before = timed[i - 1].start
        after = times[j] if j < len(times) else total
        share = ((after or total) - before) / (j - i + 1)
        for k in range(i, j):
            timed[k].start = before + share * (k - i + 1)
        i = j
    for k, entry in enumerate(timed):
        end = timed[k + 1].start if k + 1 < len(timed) else total
        entry.length = max(0.0, end - entry.start)
    return _merge_short(timed, min_length)


def _merge_short(timed: list[TimedBeat], min_length: float) -> list[TimedBeat]:
    total = sum(b.length for b in timed)
    kept: list[TimedBeat] = []
    carry: TimedBeat | None = None
    for beat in timed:
        if carry is not None:
            # The first beat was too short: the next one opens the render.
            beat.length += beat.start - carry.start
            beat.start = carry.start
            carry.merged_into = beat.index
            carry = None
        if beat.length >= min_length:
            kept.append(beat)
        elif kept:
            kept[-1].length += beat.length
            beat.merged_into = kept[-1].index
        else:
            carry = beat
    if not kept:
        # A render shorter than one beat's minimum: the first beat holds it.
        for beat in timed:
            beat.merged_into = None if beat.index == 0 else 0
        timed[0].start, timed[0].length = 0.0, total
    return timed


def shown(timed: list[TimedBeat]) -> list[TimedBeat]:
    """The beats on screen: those not merged into a neighbour."""
    return [b for b in timed if b.merged_into is None]


def _wrap(
    draw: ImageDraw.ImageDraw, text: str, width: int, size: int
) -> tuple[Any, list[str]]:
    words = text.split()
    current = size
    while True:
        face = font(current, bold=True)
        lines: list[str] = []
        for word in words:
            trial = f"{lines[-1]} {word}" if lines else word
            if lines and draw.textlength(trial, font=face) <= width:
                lines[-1] = trial
            else:
                lines.append(word)
        if len(lines) <= _CARD_MAX_LINES or current <= size // 2:
            return face, lines
        current -= 4


def draw_card(text: str, path: Path, size: tuple[int, int]) -> Path:
    """A card beat as a frame-sized image: the text, centred and wrapped."""
    width, height = size
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    face, lines = _wrap(
        draw, text, int(width * _CARD_TEXT_WIDTH), int(height * _CARD_TEXT_SIZE)
    )
    line_height = int(face.size * 1.25) if hasattr(face, "size") else 40
    top = height // 2 - line_height * len(lines) // 2 + line_height // 2
    for n, line in enumerate(lines):
        draw.text(
            (width // 2, top + n * line_height),
            line,
            font=face,
            fill=_CARD_INK,
            anchor="mm",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
