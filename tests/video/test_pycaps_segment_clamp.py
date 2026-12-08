"""Two pycaps caption segments are kept out of the same frame (REQ-VID-171).

The timing smoother starts words early and holds a sentence's last word, so
a segment could end after the next one started, and pycaps drew both.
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
        start, end = words[0][1], words[-1][2]
        segment = pycaps_common.Segment(
            time=pycaps_common.TimeFragment(start=start, end=end)
        )
        line = pycaps_common.Line(time=pycaps_common.TimeFragment(start=start, end=end))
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


def _spans(document) -> list[tuple[float, float]]:
    return [(s.time.start, s.time.end) for s in document.segments]


def _drawn(document) -> list[tuple[float, float]]:
    """When pycaps shows each segment: from its earliest clip to its latest."""
    spans = []
    for segment in document.segments:
        times = [segment.time.start, segment.time.end]
        for line in segment.lines:
            times += [line.time.start, line.time.end]
            for word in line.words:
                times += [word.time.start, word.time.end]
        spans.append((min(times), max(times)))
    return spans


def _flat(spans: list[tuple[float, float]]) -> list[float]:
    """The spans' times in one list, for an approximate comparison."""
    return [time for span in spans for time in span]


class TestTheClamp:
    def test_a_base_lead_overlap_ends_the_segment_at_the_next_start(self) -> None:
        document = _document(
            [("a", 0.0, 0.34), ("desk", 0.30, 0.64)],
            [("lamp", 0.60, 0.94), ("needs", 0.90, 1.24)],
        )

        _clamp(document)

        assert _ends(document) == [(0.60, 0.60, 0.60), (1.24, 1.24, 1.24)]
        assert document.segments[1].time.start == 0.60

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

        assert _spans(document) == [(0.0, 0.5), (0.9, 1.2)]

    def test_a_one_word_opener_stays_for_its_minimum(self) -> None:
        # The hook lead pulls the second sentence to 0.02 s; the hold keeps
        # the opener until 0.50 s.
        document = _document(
            [("Wait.", 0.0, 0.50)], [("Your", 0.02, 0.50), ("lamp", 0.46, 0.80)]
        )

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.2), (0.2, 0.80)]
        assert document.segments[1].lines[0].time.start == 0.2

    def test_a_held_sentence_end_gives_way_to_the_next_sentence(self) -> None:
        document = _document([("why.", 5.0, 5.6)], [("Lamps", 5.42, 5.80)])

        _clamp(document)

        assert _drawn(document) == [(5.0, 5.42), (5.42, 5.80)]

    def test_two_openers_starting_together_are_kept_apart(self) -> None:
        document = _document([("Wait.", 0.0, 0.15)], [("Your", 0.0, 0.50)])

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.15), (0.15, 0.50)]

    def test_a_short_first_word_is_not_drawn_before_its_segment(self) -> None:
        document = _document(
            [("Wait.", 0.0, 0.50)], [("I", 0.10, 0.16), ("tested", 0.14, 0.90)]
        )

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.2), (0.2, 0.90)]
        short = document.segments[1].get_words()[0]
        assert (short.time.start, short.time.end) == (0.2, 0.2)

    def test_a_delayed_segment_is_then_kept_from_the_one_after(self) -> None:
        document = _document(
            [("Wait.", 0.0, 0.50)], [("Stop.", 0.02, 0.80)], [("Look", 0.30, 1.50)]
        )

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.2), (0.2, 0.4), (0.4, 1.50)]

    def test_a_segment_that_would_vanish_is_left_alone(self) -> None:
        document = _document([("Everyone", 0.0, 0.90)], [("thinks", 0.10, 0.18)])

        _clamp(document)

        assert _spans(document) == [(0.0, 0.90), (0.10, 0.18)]

    def test_a_tight_sentence_boundary_does_not_delay_the_next_caption(self) -> None:
        # The outgoing segment has had its time, so only its last word's
        # readable minimum holds the next caption back.
        document = _document(
            [("Do", 4.70, 5.00), ("it.", 5.00, 5.34)], [("Lamps", 5.10, 5.50)]
        )

        _clamp(document)

        assert _drawn(document) == [(4.70, 5.10), (5.10, 5.50)]

    def test_the_last_word_keeps_a_readable_minimum(self) -> None:
        document = _document(
            [("a", 0.0, 0.30), ("desk", 0.30, 0.64)], [("lamp", 0.32, 0.90)]
        )

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.40), (0.40, 0.90)]

    def test_an_incoming_segment_is_not_cut_below_a_readable_length(self) -> None:
        # Cutting "go" and "on" at 1.20 would draw "on" for 0.02 s, so "go"
        # gives up part of its 0.2 s.
        document = _document(
            [("go", 1.00, 1.30)], [("on", 1.10, 1.22)], [("then", 1.18, 1.60)]
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(1.00, 1.12), (1.12, 1.22), (1.22, 1.60)])
        )

    def test_an_earlier_cut_does_not_leave_a_segment_over_its_neighbours(
        self,
    ) -> None:
        # "Wait." starts at 0.2 after its own cut, and its 0.2 s would leave
        # "Look" 0.07 s.
        document = _document(
            [("No.", 0.0, 0.35)],
            [("Wait.", 0.0, 0.55)],
            [("Look", 0.11, 0.47)],
            [("at", 0.48, 0.84), ("this", 0.90, 1.26)],
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(0.0, 0.2), (0.2, 0.37), (0.37, 0.47), (0.48, 1.26)])
        )

    @pytest.mark.parametrize("offset", [0.0, 0.2, 1.0])
    def test_an_incoming_segment_left_exactly_the_minimum_is_cut(
        self, offset: float
    ) -> None:
        # 0.5 - 0.4 is a hair under 0.1 in floating point.
        document = _document(
            [("go", offset, offset + 0.30)], [("on", offset + 0.10, offset + 0.30)]
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(offset, offset + 0.20), (offset + 0.20, offset + 0.30)])
        )

    def test_a_pair_that_cannot_both_be_readable_is_left_alone(self) -> None:
        # "on" would need a cut at 1.03, and "go" has had 0.03 s by then. The
        # segment after it is still kept apart from "go".
        document = _document(
            [("go", 1.00, 1.30)], [("on", 1.01, 1.13)], [("then", 1.12, 1.60)]
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(1.00, 1.20), (1.01, 1.13), (1.20, 1.60)])
        )

    def test_a_short_incoming_segment_is_cut_at_its_own_start(self) -> None:
        # The cut takes nothing from "ok", so its length is no reason to
        # leave the two drawn together.
        document = _document([("lamp", 0.0, 0.50)], [("ok", 0.46, 0.55)])

        _clamp(document)

        assert _drawn(document) == [(0.0, 0.46), (0.46, 0.55)]

    def test_the_earlier_cut_is_measured_from_the_last_word(self) -> None:
        document = _document(
            [("a", 0.0, 0.30), ("desk", 0.30, 0.70)],
            [("on", 0.34, 0.50)],
            [("then", 0.50, 0.90)],
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(0.0, 0.40), (0.40, 0.50), (0.50, 0.90)])
        )

    def test_the_earlier_cut_is_refused_inside_the_last_words_minimum(self) -> None:
        # "on" would need a cut at 0.35, 0.05 s into "desk".
        document = _document(
            [("a", 0.0, 0.30), ("desk", 0.30, 0.70)],
            [("on", 0.34, 0.45)],
            [("then", 0.50, 0.90)],
        )

        _clamp(document)

        assert _flat(_drawn(document)) == pytest.approx(
            _flat([(0.0, 0.50), (0.34, 0.45), (0.50, 0.90)])
        )

    def test_the_log_counts_the_breaks_moved(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        document = _document(
            [("desk", 0.30, 0.64)], [("lamp", 0.60, 0.94)], [("needs", 0.90, 1.24)]
        )

        with caplog.at_level("INFO", logger="src.video.pycaps_engine.renderer"):
            _clamp(document)

        assert "keep two apart: 2" in caplog.text

    def test_nothing_moved_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("INFO", logger="src.video.pycaps_engine.renderer"):
            _clamp(_document([("bright.", 0.0, 0.5)], [("Not", 0.9, 1.2)]))

        assert "keep two apart" not in caplog.text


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

    def test_the_model_default_is_off(self) -> None:
        assert PycapsSettings().separate_segments is False

    def test_the_shipped_config_turns_it_on(self) -> None:
        import yaml

        raw = yaml.safe_load((REPO / "config" / "subtitles.yaml").read_text())

        assert PycapsSettings(**raw["subtitle_settings"]["pycaps"]).separate_segments

    def test_a_merged_profile_carries_it(self) -> None:
        merged = config.get_profile_merged_settings("slideshow_stock", {})

        pycaps = merged.subtitle_settings.pycaps
        assert pycaps is not None and pycaps.separate_segments is True
