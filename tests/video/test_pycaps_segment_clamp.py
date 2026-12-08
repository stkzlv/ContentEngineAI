"""A caption segment ends where the next one starts (REQ-VID-171).

The timing smoother starts each word 0.04 s early and leaves ends alone, so
the last word of a segment ended after the first word of the next one began,
and pycaps drew both segments for one frame.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.video.config import config
from src.video.config.subtitle_models import PycapsSettings
from tests.video.test_phrase_breaks import _build

pycaps_common = pytest.importorskip("pycaps.common")

REPO = Path(__file__).resolve().parents[2]

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-VID-171")]


def _document(*segments: list[tuple[str, float, float]]):
    """A pycaps document shaped as the phrase splitter leaves it."""
    document = pycaps_common.Document()
    for words in segments:
        time = pycaps_common.TimeFragment(start=words[0][1], end=words[-1][2])
        segment = pycaps_common.Segment(time=time)
        line = pycaps_common.Line(time=time)
        line.words.set_all(
            [
                pycaps_common.Word(
                    text=text, time=pycaps_common.TimeFragment(start=start, end=end)
                )
                for text, start, end in words
            ]
        )
        segment.lines.add(line)
        document.segments.add(segment)
    return document


def _clamp(document) -> None:
    from src.video.pycaps_engine.renderer import _SegmentEndClamp

    _SegmentEndClamp().split(document)


def _ends(document) -> list[tuple[float, float, float]]:
    """Each segment's end, its last line's end and its last word's end."""
    return [
        (s.time.end, s.lines[-1].time.end, s.get_words()[-1].time.end)
        for s in document.segments
    ]


class TestTheClamp:
    def test_a_segment_ends_where_the_next_one_starts(self) -> None:
        document = _document(
            [("a", 0.0, 0.34), ("desk", 0.30, 0.64)],
            [("lamp", 0.60, 0.94), ("needs", 0.90, 1.24)],
        )

        _clamp(document)

        assert _ends(document) == [(0.60, 0.60, 0.60), (1.24, 1.24, 1.24)]

    def test_words_inside_a_segment_keep_their_overlap(self) -> None:
        document = _document(
            [("a", 0.0, 0.34), ("desk", 0.30, 0.64)], [("lamp", 0.60, 0.94)]
        )

        _clamp(document)

        first = document.segments[0].get_words()[0]
        assert (first.time.start, first.time.end) == (0.0, 0.34)

    def test_a_gap_between_segments_is_left_alone(self) -> None:
        document = _document([("bright.", 0.0, 0.5)], [("Not", 0.9, 1.2)])

        _clamp(document)

        assert _ends(document)[0] == (0.5, 0.5, 0.5)

    def test_a_next_segment_starting_first_does_not_empty_this_one(self) -> None:
        document = _document([("Everyone", 0.10, 0.40)], [("thinks", 0.05, 0.60)])

        _clamp(document)

        assert _ends(document)[0] == (0.40, 0.40, 0.40)

    def test_each_clamp_is_logged_once(self, caplog: pytest.LogCaptureFixture) -> None:
        document = _document(
            [("desk", 0.30, 0.64)], [("lamp", 0.60, 0.94)], [("needs", 0.90, 1.24)]
        )

        with caplog.at_level("INFO", logger="src.video.pycaps_engine.renderer"):
            _clamp(document)

        assert "next one's start: 2" in caplog.text


class TestTheSwitch:
    def test_on_runs_the_clamp_after_the_template_splitters(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        template_splitter = object()

        splitters = _build(
            monkeypatch, tmp_path, [template_splitter], separate_segments=True
        )

        assert splitters[0] is template_splitter
        assert type(splitters[-1]).__name__ == "_SegmentEndClamp"
        assert len(splitters) == 2

    def test_off_adds_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        template_splitter = object()

        assert _build(monkeypatch, tmp_path, [template_splitter]) == [template_splitter]

    def test_the_shipped_config_turns_it_on(self) -> None:
        import yaml

        raw = yaml.safe_load((REPO / "config" / "subtitles.yaml").read_text())

        assert PycapsSettings(**raw["subtitle_settings"]["pycaps"]).separate_segments

    def test_a_merged_profile_carries_it(self) -> None:
        merged = config.get_profile_merged_settings("slideshow_stock", {})

        pycaps = merged.subtitle_settings.pycaps
        assert pycaps is not None and pycaps.separate_segments is True
