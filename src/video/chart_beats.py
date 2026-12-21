"""Chart beats: a beat drawn as a chart from a CSV file (design 0047).

A `chart` beat names a data file, an `x` and a `y` column, a `form` (`bars`,
`line` or `count`), a title and optional `highlight` rows. Every number it
shows is read from the file (REQ-VID-185). The values are revealed in `x`
order across the beat, and a value the script names under the beat is on
screen before the word that says it ends (REQ-VID-186). Frames are drawn with
PIL in the step screens' face and colours, above the caption block, and piped
to FFmpeg once the beat's time on screen is known.
"""

from __future__ import annotations

import bisect
import csv
import hashlib
import logging
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.video.step_visuals import BACKGROUND, font
from src.video.topic_sources import number_spans, numbers_in

logger = logging.getLogger(__name__)

FORMS = ("bars", "line", "count")
CHART_KEYS = ("data", "x", "y", "form", "title", "highlight", "cover")
DEFAULT_MAX_POINTS = 12

# Three colours (REQ-VID-184): the series, the highlight, and the text.
_SERIES = "#6b7385"
_HIGHLIGHT = "#2f6fec"
_INK = "#ffffff"
# The plot sits where the step screens put their panel, above the captions.
_TITLE_Y = 0.15
_PLOT_TOP = 0.23
_PLOT_BOTTOM = 0.53
_PLOT_LEFT = 0.1
_PLOT_RIGHT = 0.9
# Unnamed values finish revealing at this share of the beat.
_UNNAMED_END_SHARE = 2 / 3
# A named value is fully on screen this long before its word starts.
_WORD_MARGIN_SEC = 0.05
_FPS = 30


class ChartError(ValueError):
    """A chart beat that can't be drawn, with the reason."""


@dataclass(frozen=True)
class ChartSpec:
    """A chart beat as written, its data path resolved."""

    data: str
    x: str
    y: str
    form: str = "bars"
    title: str = ""
    highlight: tuple[str, ...] = ()
    cover: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "data": self.data,
            "x": self.x,
            "y": self.y,
            "form": self.form,
            "title": self.title,
        }
        if self.highlight:
            out["highlight"] = list(self.highlight)
        if self.cover:
            out["cover"] = True
        return out


@dataclass(frozen=True)
class ChartData:
    """The rows a chart draws: `x` labels, `y` values and their text."""

    labels: list[str]
    values: list[Decimal]
    texts: list[str]
    digest: str


def _text(entry: dict[str, Any], key: str, required: bool = True) -> str:
    value = entry.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        raise ChartError(f"chart '{key}' must be text")
    text = " ".join(str(value).split())
    if required and not text:
        raise ChartError(f"chart '{key}' must be non-empty text")
    return text


def parse_chart(raw: Any, base_dir: Path) -> ChartSpec:
    """A chart beat's spec in the shape it must have; the file is read later.

    A relative `data` resolves against `base_dir`, the directory of the file
    that names it.
    """
    if not isinstance(raw, dict):
        raise ChartError("'chart' must be a mapping")
    unknown = set(raw) - set(CHART_KEYS)
    if unknown:
        raise ChartError(
            f"unknown chart key(s): {', '.join(sorted(map(str, unknown)))}"
        )
    data = Path(_text(raw, "data")).expanduser()
    form = _text(raw, "form", required=False) or "bars"
    if form not in FORMS:
        raise ChartError(f"chart 'form' must be one of {', '.join(FORMS)}")
    highlight = raw.get("highlight", [])
    if isinstance(highlight, str | int | float) and not isinstance(highlight, bool):
        highlight = [highlight]
    if not isinstance(highlight, list):
        raise ChartError("chart 'highlight' must be a list of x values")
    rows = tuple(_text({"row": h}, "row") for h in highlight)
    if form == "count" and len(rows) > 1:
        raise ChartError("a 'count' chart takes one 'highlight' row")
    cover = raw.get("cover", False)
    if not isinstance(cover, bool):
        raise ChartError("chart 'cover' must be true or false")
    return ChartSpec(
        data=str((data if data.is_absolute() else base_dir / data).resolve()),
        x=_text(raw, "x"),
        y=_text(raw, "y"),
        form=form,
        title=_text(raw, "title", required=False),
        highlight=rows,
        cover=cover,
    )


def chart_from_record(raw: dict[str, Any]) -> ChartSpec:
    """A spec from its stored form (`ChartSpec.to_dict`), path resolved."""
    return parse_chart(raw, Path("/"))


def _number(text: str) -> Decimal | None:
    cleaned = text.strip().replace(",", "").rstrip("%")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def load_chart(
    spec: ChartSpec, max_points: int | None = DEFAULT_MAX_POINTS
) -> ChartData:
    """The chart's rows from its file, refused with the reason (REQ-VID-185).

    `max_points` None skips the row cap: the topic loader has no config, and
    the visuals step checks the cap from `charts.max_points` before voicing.
    """
    path = Path(spec.data)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ChartError(f"data file not readable: {spec.data} ({exc})") from None
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    header = list(reader.fieldnames or [])
    rows = list(reader)
    for column in (spec.x, spec.y):
        if column not in header:
            raise ChartError(f"column {column!r} is not in {path.name}")
    if not rows:
        raise ChartError(f"{path.name} has no rows")
    if max_points is not None and len(rows) > max_points:
        raise ChartError(
            f"{path.name} has {len(rows)} rows; a chart holds {max_points}"
        )
    labels = [" ".join(str(r[spec.x] or "").split()) for r in rows]
    texts = [str(r[spec.y] or "").strip() for r in rows]
    values = []
    for label, text in zip(labels, texts, strict=True):
        value = _number(text)
        if value is None:
            raise ChartError(f"{spec.y!r} for {label!r} is not a number: {text!r}")
        values.append(value)
    for row in spec.highlight:
        if row not in labels:
            raise ChartError(f"highlight {row!r} is not a {spec.x!r} in {path.name}")
    return ChartData(labels, values, texts, hashlib.sha256(raw).hexdigest())


def chart_numbers(data: ChartData) -> set[Decimal]:
    """Every value the file gives: the `y` values and numbers in the labels."""
    given = set(data.values)
    for text in (*data.texts, *data.labels):
        given.update(n.value for n in numbers_in(text))
    return given


def unmatched_numbers(text: str, data: ChartData) -> list[str]:
    """Numbers in `text` the chart's file doesn't give (REQ-VID-187)."""
    given = chart_numbers(data)
    return [n.text for n in numbers_in(text) if n.value not in given]


_TOKEN = re.compile(r"[^\s-]+")
_WORD_CHARS = re.compile(r"[a-z0-9]")


def word_spans(text: str) -> list[tuple[int, int]]:
    """Each script word's span in `text`, the words `check_words` counts.

    Tokens split at whitespace and hyphens; a token with no letter or digit
    is no word, as `check_words` drops it.
    """
    import unicodedata

    spans = []
    for match in _TOKEN.finditer(text):
        folded = (
            unicodedata.normalize("NFKD", match[0])
            .encode("ascii", "ignore")
            .decode()
            .lower()
        )
        if _WORD_CHARS.search(folded):
            spans.append((match.start(), match.end()))
    return spans


def shown_rows(data: ChartData, spec: ChartSpec) -> list[int]:
    """The rows the chart draws: every row, or a count's one row."""
    if spec.form != "count":
        return list(range(len(data.labels)))
    row = spec.highlight[0] if spec.highlight else data.labels[-1]
    return [data.labels.index(row)]


def named_times(
    data: ChartData,
    spec: ChartSpec,
    script: str,
    words: tuple[int, int],
    heard: dict[int, float],
    start: float,
) -> dict[int, float]:
    """Row index -> when its value starts being said, in beat seconds.

    The script's words `words[0]` up to `words[1]`, the ones under the beat,
    are read for numbers, and each number's first word is looked up in
    `heard` (script word index -> transcript start, the alignment the beats
    are placed with). Reading the script rather than the transcript keeps a
    value Whisper merged or misheard ("300 in 2021" heard as "321") on its
    word. A number equal to a drawn row's value names that row, once.
    """
    spans = word_spans(script)
    first, last = words
    if first >= len(spans):
        return {}
    begin = spans[first][0]
    end = spans[last][0] if last < len(spans) else len(script)
    starts = [a for a, _b in spans]
    found: dict[int, float] = {}
    rows = shown_rows(data, spec)
    for s, _e, number in number_spans(script[begin:end]):
        index = bisect.bisect_right(starts, begin + s) - 1
        said = heard.get(index)
        if said is None:
            continue
        for row in rows:
            if row not in found and data.values[row] == number.value:
                found[row] = said - start
                break
    return found


def reveal_times(
    count: int, named: dict[int, float], length: float, reveal_sec: float
) -> list[float]:
    """When each of `count` values is fully shown, in order, in beat seconds.

    A named value is in `_WORD_MARGIN_SEC` before its word starts; one named
    after a later value is moved earlier with it, so the order holds. The
    others share the time between their neighbours, and those after the last
    named value end at two thirds of the beat, or after it.
    """
    if count <= 0:
        return []
    anchors = {
        i: max(0.0, min(t - _WORD_MARGIN_SEC, length))
        for i, t in named.items()
        if 0 <= i < count
    }
    later = float("inf")
    for i in sorted(anchors, reverse=True):
        anchors[i] = min(anchors[i], later)
        later = anchors[i]
    end = max(length * _UNNAMED_END_SHARE, min(reveal_sec, length))
    times = [0.0] * count
    previous_index, previous_time = -1, 0.0
    for k in [*sorted(anchors), count]:
        target = anchors[k] if k < count else max(end, previous_time)
        last = k if k < count else count - 1
        steps = last - previous_index
        for step, j in enumerate(range(previous_index + 1, last + 1), start=1):
            times[j] = previous_time + (target - previous_time) * step / steps
        previous_index, previous_time = last, target
    return times


def plan_reveal(
    data: ChartData,
    spec: ChartSpec,
    named: dict[int, float],
    length: float,
    reveal_sec: float,
) -> tuple[list[int], list[float]]:
    """The rows drawn and when each is fully shown, given the named rows."""
    rows = shown_rows(data, spec)
    order = {row: k for k, row in enumerate(rows)}
    times = reveal_times(
        len(rows),
        {order[r]: t for r, t in named.items() if r in order},
        length,
        reveal_sec,
    )
    return rows, times


class ChartDrawer:
    """Draws a chart's frames at a given reveal state."""

    def __init__(self, data: ChartData, spec: ChartSpec, size: tuple[int, int]):
        self.data, self.spec, self.size = data, spec, size
        self.rows = shown_rows(data, spec)
        self.highlight = {data.labels.index(r) for r in spec.highlight}
        w, h = size
        self.unit = h / 1920
        self.box = (
            int(_PLOT_LEFT * w),
            int(_PLOT_TOP * h),
            int(_PLOT_RIGHT * w),
            int(_PLOT_BOTTOM * h),
        )
        values = [data.values[r] for r in self.rows]
        self.low = min(Decimal(0), *values)
        self.high = max(Decimal(0), *values)
        if self.high == self.low:
            self.high = self.low + 1

    def _y(self, value: Decimal) -> float:
        top, bottom = self.box[1], self.box[3]
        share = float((value - self.low) / (self.high - self.low))
        return bottom - share * (bottom - top)

    def _colour(self, row: int) -> str:
        return _HIGHLIGHT if row in self.highlight else _SERIES

    def _label(
        self,
        draw: ImageDraw.ImageDraw,
        xy: tuple[float, float],
        text: str,
        size: int,
        width: int,
        anchor: str,
    ) -> None:
        current = size
        face = font(current, bold=True)
        while draw.textlength(text, font=face) > width and current > size // 2:
            current -= 2
            face = font(current, bold=True)
        draw.text(xy, text, font=face, fill=_INK, anchor=anchor)

    def frame(self, progress: Sequence[float]) -> Image.Image:
        """The chart with each drawn row `progress` (0 to 1) of the way in."""
        w, h = self.size
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        if self.spec.title:
            self._label(
                draw,
                (w // 2, int(_TITLE_Y * h)),
                self.spec.title,
                int(64 * self.unit),
                int(0.8 * w),
                "mm",
            )
        if self.spec.form == "count":
            self._count(draw, progress[0])
        elif self.spec.form == "line":
            self._line(draw, progress)
        else:
            self._bars(draw, progress)
        return image

    def _bars(self, draw: ImageDraw.ImageDraw, progress: Sequence[float]) -> None:
        left, top, right, bottom = self.box
        n = len(self.rows)
        slot = (right - left) / n
        bar = slot * 0.7
        base = self._y(Decimal(0))
        draw.line(
            (left, base, right, base), fill=_SERIES, width=max(2, int(3 * self.unit))
        )
        label_size = int(40 * self.unit)
        for k, row in enumerate(self.rows):
            p = max(0.0, min(1.0, progress[k]))
            x0 = left + k * slot + (slot - bar) / 2
            cx = x0 + bar / 2
            self._label(
                draw,
                (cx, bottom + int(36 * self.unit)),
                self.data.labels[row],
                label_size,
                int(slot * 0.95),
                "mm",
            )
            if p <= 0:
                continue
            target = self._y(self.data.values[row])
            y = base + (target - base) * p
            draw.rectangle(
                (x0, min(y, base), x0 + bar, max(y, base)), fill=self._colour(row)
            )
            if p >= 1:
                above = target <= base
                self._label(
                    draw,
                    (
                        cx,
                        target - int(28 * self.unit)
                        if above
                        else target + int(28 * self.unit),
                    ),
                    self.data.texts[row],
                    label_size,
                    int(slot * 0.95),
                    "mm",
                )

    def _line(self, draw: ImageDraw.ImageDraw, progress: Sequence[float]) -> None:
        left, _top, right, bottom = self.box
        n = len(self.rows)
        # Centred in equal slots, as the bars are, so the end labels fit.
        step = (right - left) / n
        points = [
            (left + (k + 0.5) * step, self._y(self.data.values[r]))
            for k, r in enumerate(self.rows)
        ]
        width = max(3, int(6 * self.unit))
        label_size = int(40 * self.unit)
        dot = int(12 * self.unit)
        for k, row in enumerate(self.rows):
            self._label(
                draw,
                (points[k][0], bottom + int(36 * self.unit)),
                self.data.labels[row],
                label_size,
                int(step * 0.95),
                "mm",
            )
        for k in range(1, n):
            p = max(0.0, min(1.0, progress[k]))
            if p <= 0:
                continue
            (x0, y0), (x1, y1) = points[k - 1], points[k]
            draw.line(
                (x0, y0, x0 + (x1 - x0) * p, y0 + (y1 - y0) * p),
                fill=_SERIES,
                width=width,
            )
        for k, row in enumerate(self.rows):
            if progress[k] < 1:
                continue
            x, y = points[k]
            draw.ellipse((x - dot, y - dot, x + dot, y + dot), fill=self._colour(row))
            self._label(
                draw,
                (x, y - int(40 * self.unit)),
                self.data.texts[row],
                label_size,
                int(step * 0.95),
                "mm",
            )

    def _count(self, draw: ImageDraw.ImageDraw, progress: float) -> None:
        left, top, right, bottom = self.box
        row = self.rows[0]
        p = max(0.0, min(1.0, progress))
        text = (
            self.data.texts[row]
            if p >= 1
            else _partial(self.data.texts[row], self.data.values[row], p)
        )
        cy = (top + bottom) / 2
        self._label(
            draw,
            ((left + right) / 2, cy),
            text,
            int(220 * self.unit),
            right - left,
            "mm",
        )
        self._label(
            draw,
            ((left + right) / 2, cy + int(170 * self.unit)),
            self.data.labels[row],
            int(56 * self.unit),
            right - left,
            "mm",
        )


def _partial(text: str, value: Decimal, share: float) -> str:
    """The count-up's number `share` of the way to `value`, written like it."""
    decimals = len(text.split(".")[1].rstrip("%")) if "." in text else 0
    current = value * Decimal(str(round(share, 4)))
    shown = f"{current:,.{decimals}f}" if "," in text else f"{current:.{decimals}f}"
    return shown + ("%" if text.endswith("%") else "")


def progress_at(t: float, times: Sequence[float], reveal_sec: float) -> list[float]:
    """Each value's reveal share at beat time `t`."""
    out = []
    for end in times:
        begin = max(0.0, end - reveal_sec)
        if t >= end:
            out.append(1.0)
        elif t <= begin or end <= begin:
            out.append(0.0)
        else:
            out.append((t - begin) / (end - begin))
    return out


def final_frame(
    data: ChartData, spec: ChartSpec, size: tuple[int, int], path: Path
) -> Path:
    """The chart fully drawn, as an image: the plan's still and the cover."""
    drawer = ChartDrawer(data, spec, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    drawer.frame([1.0] * len(drawer.rows)).save(path)
    return path


def render_chart(
    data: ChartData,
    spec: ChartSpec,
    size: tuple[int, int],
    length: float,
    times: Sequence[float],
    reveal_sec: float,
    path: Path,
    ffmpeg: str = "ffmpeg",
    timeout_sec: float = 300.0,
) -> Path:
    """Encode the chart's reveal as a `length`-second clip at `path`.

    Frames are drawn only when the reveal state changes; the held frames are
    the same bytes written again.
    """
    drawer = ChartDrawer(data, spec, size)
    frames = max(1, round(length * _FPS))
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(_FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(  # noqa: S603
        cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert proc.stdin is not None and proc.stderr is not None
    last_state: tuple[float, ...] | None = None
    raw = b""
    try:
        for n in range(frames):
            state = tuple(round(p, 3) for p in progress_at(n / _FPS, times, reveal_sec))
            if state != last_state:
                raw = drawer.frame(state).tobytes()
                last_state = state
            proc.stdin.write(raw)
        proc.stdin.close()
        proc.wait(timeout=timeout_sec)
    except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
        # FFmpeg exited or stalled: its own reason is in stderr.
        proc.kill()
        proc.wait()
        err = proc.stderr.read().decode(errors="replace").strip()
        raise ChartError(f"chart clip not written: {exc}: {err[-300:]}") from None
    err = proc.stderr.read().decode(errors="replace")
    proc.stderr.close()
    if proc.returncode != 0 or not path.is_file():
        raise ChartError(f"chart clip not written: {err[-300:]}")
    return path
