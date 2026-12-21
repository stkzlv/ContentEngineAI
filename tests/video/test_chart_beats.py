"""Chart beats drawn from a data file (design 0047)."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import ImageChops

from src.video.beat_plan import (
    BeatPlanError,
    check_beats,
    parse_beats,
    script_word_times,
)
from src.video.chart_beats import (
    ChartDrawer,
    ChartError,
    load_chart,
    named_times,
    parse_chart,
    plan_reveal,
    progress_at,
    reveal_times,
    unmatched_numbers,
    word_spans,
)
from src.video.delivery_plan import check_words

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")

ROWS = [
    ("2015", "410"),
    ("2016", "430"),
    ("2017", "425"),
    ("2018", "400"),
    ("2019", "370"),
    ("2020", "390"),
    ("2021", "300"),
    ("2022", "250"),
    ("2023", "160"),
    ("2024", "90"),
]
SCRIPT = (
    "Harvests stayed high for years. Then the harvest fell to 300 in 2021, "
    "and to 90 by 2024. Nobody plants there anymore."
)


def _csv(tmp_path: Path, rows: list[tuple[str, str]] = ROWS, name: str = "counts.csv"):
    path = tmp_path / name
    path.write_text(
        "year,kilos\n" + "".join(f"{x},{y}\n" for x, y in rows), encoding="utf-8"
    )
    return path


def _spec(tmp_path: Path, **chart: Any):
    raw = {"data": "counts.csv", "x": "year", "y": "kilos", **chart}
    return parse_chart(raw, tmp_path)


def _words(script: str, start: float = 0.2, step: float = 0.4) -> list[dict]:
    out = []
    for i, word in enumerate(script.split()):
        t = start + i * step
        out.append({"word": word, "start_time": t, "end_time": t + step * 0.8})
    return out


class TestTheSpec:
    @pytest.mark.req("REQ-VID-184")
    def test_a_relative_data_path_resolves_against_the_topics_file(
        self, tmp_path: Path
    ) -> None:
        spec = _spec(tmp_path, form="line", title="Per year", highlight=["2021"])
        assert spec.data == str(tmp_path / "counts.csv")
        assert spec.to_dict() == {
            "data": str(tmp_path / "counts.csv"),
            "x": "year",
            "y": "kilos",
            "form": "line",
            "title": "Per year",
            "highlight": ["2021"],
        }

    @pytest.mark.req("REQ-VID-184")
    @pytest.mark.parametrize(
        ("raw", "reason"),
        [
            ({"x": "year", "y": "q"}, "'data'"),
            ({"data": "a.csv", "x": "year", "y": "q", "form": "pie"}, "'form'"),
            ({"data": "a.csv", "x": "year", "y": "q", "colour": "red"}, "unknown"),
            (
                {
                    "data": "a.csv",
                    "x": "y",
                    "y": "q",
                    "form": "count",
                    "highlight": ["1", "2"],
                },
                "one 'highlight'",
            ),
            ({"data": "a.csv", "x": "year", "y": "q", "cover": "yes"}, "'cover'"),
        ],
    )
    def test_a_malformed_spec_is_refused(self, raw: dict, reason: str) -> None:
        with pytest.raises(ChartError, match=reason):
            parse_chart(raw, Path("/"))

    @pytest.mark.req("REQ-VID-184")
    def test_a_chart_beat_round_trips_through_its_record(self, tmp_path: Path) -> None:
        _csv(tmp_path)
        raw = [
            {
                "at": "Harvests stayed high",
                "chart": {"data": "counts.csv", "x": "year", "y": "kilos"},
            }
        ]
        [beat] = parse_beats(raw, tmp_path)
        assert beat.kind == "chart"
        assert parse_beats([beat.to_dict()], Path("/")) == [beat]


class TestTheData:
    @pytest.mark.req("REQ-VID-185")
    def test_the_rows_are_read_from_the_file(self, tmp_path: Path) -> None:
        _csv(tmp_path)
        data = load_chart(_spec(tmp_path))
        assert data.labels[6] == "2021"
        assert data.texts[6] == "300"
        assert len(data.values) == 10

    @pytest.mark.req("REQ-VID-185")
    @pytest.mark.parametrize(
        ("chart", "rows", "reason"),
        [
            ({"y": "answers"}, ROWS, "column 'answers'"),
            ({}, [*ROWS[:3], ("2018", "n/a")], "not a number"),
            ({"highlight": ["1999"]}, ROWS, "highlight '1999'"),
            ({}, ROWS * 2, "holds 12"),
            ({"data": "missing.csv"}, ROWS, "not readable"),
        ],
    )
    def test_a_file_the_chart_cant_draw_refuses_the_plan(
        self, tmp_path: Path, chart: dict, rows: list, reason: str
    ) -> None:
        _csv(tmp_path, rows)
        beats = parse_beats(
            [
                {
                    "at": "Harvests stayed high",
                    "chart": {
                        "data": "counts.csv",
                        "x": "year",
                        "y": "kilos",
                        **chart,
                    },
                }
            ],
            tmp_path,
        )
        with pytest.raises(BeatPlanError, match=f"beat 1 .*{reason}"):
            check_beats(beats, SCRIPT)

    @pytest.mark.req("REQ-VID-187")
    def test_a_script_number_the_file_lacks_is_found(self, tmp_path: Path) -> None:
        _csv(tmp_path)
        data = load_chart(_spec(tmp_path))
        assert unmatched_numbers("fell to 300 in 2021, then 85 by 2024", data) == ["85"]
        assert unmatched_numbers("it fell to three hundred", data) == []

    @pytest.mark.req("REQ-VID-187")
    def test_word_spans_count_the_words_the_beats_count(self) -> None:
        text = "A well-known café -- U.S. sales, 3,000 units!"
        assert len(word_spans(text)) == len(check_words(text))


class TestTheReveal:
    @pytest.mark.req("REQ-VID-186")
    def test_unnamed_values_are_revealed_in_order_by_two_thirds(self) -> None:
        times = reveal_times(4, {}, 6.0, 0.5)
        assert times == sorted(times)
        assert times[-1] == pytest.approx(4.0)

    @pytest.mark.req("REQ-VID-186")
    def test_a_named_value_is_in_before_its_word_ends(self) -> None:
        times = reveal_times(10, {6: 3.2, 9: 5.0}, 6.0, 0.5)
        assert times[6] < 3.2
        assert times[9] < 5.0
        assert times == sorted(times)

    @pytest.mark.req("REQ-VID-186")
    def test_a_value_named_before_an_earlier_one_brings_it_forward(self) -> None:
        # Row 8 is named at 2.0 s, row 2 at 4.0 s: row 2 still comes first.
        times = reveal_times(10, {2: 4.0, 8: 2.0}, 6.0, 0.5)
        assert times == sorted(times)
        assert times[8] < 2.0
        assert times[2] <= times[8]

    def _named(self, tmp_path: Path, spoken: list[dict], **chart: Any):
        _csv(tmp_path)
        spec = _spec(tmp_path, **chart)
        data = load_chart(spec)
        heard = script_word_times(check_words(SCRIPT), spoken)
        named = named_times(data, spec, SCRIPT, (0, 10**9), heard, 0.0)
        return data, spec, named

    @pytest.mark.req("REQ-VID-186")
    def test_the_script_s_words_name_the_values(self, tmp_path: Path) -> None:
        spoken = _words(SCRIPT)
        data, spec, named = self._named(tmp_path, spoken, highlight=["2021"])
        assert sorted(named) == [6, 9]
        rows, times = plan_reveal(data, spec, named, 9.0, 0.5)
        said_300 = next(w for w in spoken if w["word"] == "300")["start_time"]
        said_90 = next(w for w in spoken if w["word"] == "90")["start_time"]
        assert times[6] < said_300
        assert times[9] < said_90
        assert progress_at(said_300, times, 0.5)[6] == 1.0

    @pytest.mark.req("REQ-VID-186")
    def test_a_value_whisper_merged_still_names_its_row(self, tmp_path: Path) -> None:
        # "300 in 2021," heard as one word "321", as a real take was.
        spoken = _words(SCRIPT.replace("300 in 2021,", "321"))
        _data, _spec_, named = self._named(tmp_path, spoken)
        merged = next(w for w in spoken if w["word"] == "321")["start_time"]
        assert named[6] == pytest.approx(merged)

    @pytest.mark.req("REQ-VID-186")
    def test_a_count_up_finishes_before_its_word(self, tmp_path: Path) -> None:
        spoken = _words(SCRIPT)
        data, spec, named = self._named(
            tmp_path, spoken, form="count", highlight=["2024"]
        )
        rows, times = plan_reveal(data, spec, named, 9.0, 0.5)
        assert rows == [9]
        said = next(w for w in spoken if w["word"] == "90")["start_time"]
        assert times == [pytest.approx(said - 0.05)]

    @pytest.mark.req("REQ-VID-184")
    def test_frames_differ_across_the_reveal_and_the_last_shows_every_value(
        self, tmp_path: Path
    ) -> None:
        _csv(tmp_path)
        spec = _spec(tmp_path, title="Harvest per year", highlight=["2021"])
        drawer = ChartDrawer(load_chart(spec), spec, (216, 384))
        empty = drawer.frame([0.0] * 10)
        half = drawer.frame([1.0] * 5 + [0.0] * 5)
        full = drawer.frame([1.0] * 10)
        assert ImageChops.difference(empty, half).getbbox() is not None
        assert ImageChops.difference(half, full).getbbox() is not None
        # The series and the highlight colour are both drawn.
        counted = full.getcolors(maxcolors=1 << 16)
        assert counted is not None
        colours = {c for _n, c in counted}
        assert {(0x2F, 0x6F, 0xEC), (0x6B, 0x73, 0x85)} <= colours


@needs_ffmpeg
@pytest.mark.req("REQ-VID-186")
def test_the_clip_runs_the_beat_and_ends_on_the_drawn_chart(tmp_path: Path) -> None:
    from src.video.chart_beats import final_frame, render_chart

    _csv(tmp_path)
    spec = _spec(tmp_path)
    data = load_chart(spec)
    clip = render_chart(
        data,
        spec,
        (216, 384),
        2.0,
        reveal_times(10, {}, 2.0, 0.5),
        0.5,
        tmp_path / "chart.mp4",
    )
    duration = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(clip),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert float(duration) == pytest.approx(2.0, abs=0.1)
    assert final_frame(data, spec, (216, 384), tmp_path / "last.png").is_file()


# The producer steps.


def _ctx(tmp_path: Path, beats: list[dict], action: str = "report") -> SimpleNamespace:
    temp = tmp_path / "temp"
    temp.mkdir(parents=True)
    video_settings = SimpleNamespace(
        min_visual_segment_duration_sec=0.1, transition_duration_sec=0.5
    )
    return SimpleNamespace(
        product=SimpleNamespace(beats=beats, supplied_script=SCRIPT),
        script=SCRIPT,
        config=SimpleNamespace(
            stock_media_settings=None,
            media_settings=None,
            api_settings=None,
            llm_settings=None,
            video_settings=SimpleNamespace(resolution=(108, 192)),
            get_profile_merged_settings=lambda *_a: SimpleNamespace(
                video_settings=video_settings
            ),
            charts=SimpleNamespace(max_points=12, reveal_sec=0.5),
            topic_sources=SimpleNamespace(unsourced_numbers=action),
            ffmpeg_settings=SimpleNamespace(executable_path=None),
        ),
        profile_name="slideshow_stock",
        cli_overrides={},
        secrets={},
        session=None,
        tts_warmer=None,
        state={},
        recent_stock_ids=None,
        run_paths={
            "intermediate_base": temp,
            "assets_dir": tmp_path / "assets",
            "beat_plan_file": temp / "beat_plan.json",
            "gathered_visuals_file": tmp_path / "gathered_visuals.json",
        },
    )


def _plan(tmp_path: Path, **chart: Any) -> list[dict]:
    _csv(tmp_path)
    raw = [
        {"at": "Harvests stayed high", "card": "Harvests"},
        {
            "at": "Then the harvest fell",
            "chart": {"data": "counts.csv", "x": "year", "y": "kilos", **chart},
        },
        {"at": "Nobody plants there anymore", "card": "Silence"},
    ]
    return [b.to_dict() for b in parse_beats(raw, tmp_path)]


def _gather(ctx: SimpleNamespace) -> None:
    from src.video.producer import steps

    with (
        patch.object(steps, "StockMediaFetcher", return_value=MagicMock()),
        patch.object(steps, "_recent_stock_ids", return_value=None),
    ):
        asyncio.run(steps._gather_beat_visuals(ctx, steps._product_beats(ctx.product)))


class TestTheProducer:
    @pytest.mark.req("REQ-VID-184")
    def test_gathering_draws_the_chart_s_still(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, _plan(tmp_path))
        _gather(ctx)
        rows = json.loads(ctx.run_paths["beat_plan_file"].read_text())["beats"]
        assert rows[1]["media"].endswith("beat_chart_2.png")
        assert Path(rows[1]["media"]).is_file()
        assert len(rows[1]["data_sha256"]) == 64

    @pytest.mark.req("REQ-VID-187")
    def test_a_number_under_the_chart_the_file_lacks_is_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        ctx = _ctx(tmp_path, _plan(tmp_path))
        ctx.script = ctx.product.supplied_script = SCRIPT.replace("to 90", "to 85")
        with caplog.at_level("WARNING"):
            _gather(ctx)
        assert "'85' (beat 2)" in caplog.text
        assert "'300'" not in caplog.text

    @pytest.mark.req("REQ-VID-187")
    def test_with_stop_the_mismatch_ends_the_run_before_voicing(
        self, tmp_path: Path
    ) -> None:
        from src.video.producer.context import PipelineError

        ctx = _ctx(tmp_path, _plan(tmp_path), action="stop")
        ctx.script = ctx.product.supplied_script = SCRIPT.replace("to 90", "to 85")
        with pytest.raises(PipelineError, match="'85'"):
            _gather(ctx)
        assert not ctx.run_paths["beat_plan_file"].exists()

    @needs_ffmpeg
    @pytest.mark.req("REQ-VID-186")
    @pytest.mark.req("REQ-VID-189")
    def test_the_timeline_draws_the_clip_and_records_its_reveal(
        self, tmp_path: Path
    ) -> None:
        from src.video.producer import steps

        ctx = _ctx(tmp_path, _plan(tmp_path, highlight=["2021"], cover=True))
        _gather(ctx)
        words = _words(SCRIPT)
        with patch.object(steps, "_word_timings", return_value=words):
            timeline, _summary = steps._beat_timeline(
                ctx, steps._product_beats(ctx.product), 12.0
            )
        plan_file = ctx.run_paths["beat_plan_file"]
        row = json.loads(plan_file.read_text())["beats"][1]
        assert timeline[1][0].name == "beat_chart_2.mp4"
        assert timeline[1][0].is_file()
        assert row["named"] == ["2021", "2024"]
        said_300 = next(w for w in words if w["word"] == "300")["start_time"]
        shown_2021 = next(p for p in row["points"] if p["x"] == "2021")["shown_at"]
        assert row["start"] + shown_2021 < said_300
        end = row["start"] + row["length"]
        assert steps.chart_cover_time(plan_file) == pytest.approx(end - 0.1)
        assert steps.chart_holds(plan_file) == [(row["start"], end)]

    @pytest.mark.req("REQ-VID-189")
    def test_no_cover_chart_leaves_the_cover_to_the_hook(self, tmp_path: Path) -> None:
        from src.video.producer import steps

        plan_file = tmp_path / "beat_plan.json"
        plan_file.write_text(
            json.dumps(
                {
                    "beats": [
                        {"chart": {"x": "a"}, "start": 1.0, "length": 2.0},
                        {
                            "chart": {"cover": True},
                            "start": 3.0,
                            "length": 2.0,
                            "merged_into": 1,
                        },
                    ]
                }
            )
        )
        assert steps.chart_cover_time(plan_file) is None
        assert steps.chart_holds(plan_file) == [(1.0, 3.0)]
        assert steps.chart_cover_time(tmp_path / "absent.json") is None


@pytest.mark.req("REQ-VID-185")
def test_a_topic_with_an_unreadable_chart_is_refused_at_load(tmp_path: Path) -> None:
    from src.video.producer.topic_input import TopicInputError, load_topics_file

    topics = tmp_path / "topics.yaml"
    topics.write_text(
        "- title: Harvests\n"
        "  kind: commentary\n"
        f'  script: "{SCRIPT}"\n'
        "  beats:\n"
        "    - at: Harvests stayed high\n"
        "      chart: {data: counts.csv, x: year, y: kilos}\n",
        encoding="utf-8",
    )
    with pytest.raises(TopicInputError, match="not readable"):
        load_topics_file(topics)
    _csv(tmp_path)
    [spec] = load_topics_file(topics)
    assert spec.beats[0]["chart"]["data"] == str(tmp_path / "counts.csv")


class TestReviewEdges:
    @pytest.mark.req("REQ-VID-185")
    def test_a_header_only_file_says_it_has_no_rows(self, tmp_path: Path) -> None:
        (tmp_path / "counts.csv").write_text("year,kilos\n", encoding="utf-8")
        with pytest.raises(ChartError, match="has no rows"):
            load_chart(_spec(tmp_path))

    @pytest.mark.req("REQ-VID-185")
    def test_the_row_cap_is_the_configured_one(self, tmp_path: Path) -> None:
        from src.video.producer.context import PipelineError

        rows = [(str(2000 + i), str(i)) for i in range(15)]
        _csv(tmp_path, rows)
        raw = [
            {
                "at": "Harvests stayed high",
                "chart": {"data": "counts.csv", "x": "year", "y": "kilos"},
            }
        ]
        beats = parse_beats(raw, tmp_path)
        # The topic loader has no config: it checks everything but the cap.
        check_beats(beats, SCRIPT, None)
        ctx = _ctx(tmp_path, [b.to_dict() for b in beats])
        with pytest.raises(PipelineError, match="holds 12"):
            _gather(ctx)
        ctx = _ctx(tmp_path / "wide", [b.to_dict() for b in beats])
        ctx.config.charts.max_points = 20
        _gather(ctx)

    @pytest.mark.req("REQ-VID-184")
    def test_an_edited_file_is_drawn_again_on_a_rerun(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, _plan(tmp_path))
        _gather(ctx)
        plan_file = ctx.run_paths["beat_plan_file"]
        first = json.loads(plan_file.read_text())["beats"][1]["data_sha256"]
        _csv(tmp_path, [*ROWS[:-1], ("2024", "95")])
        _gather(ctx)
        again = json.loads(plan_file.read_text())["beats"][1]["data_sha256"]
        assert again != first

    @pytest.mark.req("REQ-VID-186")
    def test_ffmpeg_s_reason_reaches_the_error(self, tmp_path: Path) -> None:
        from src.video.chart_beats import render_chart

        _csv(tmp_path)
        spec = _spec(tmp_path)
        fake = tmp_path / "ffmpeg"
        fake.write_text("#!/bin/sh\necho 'Unknown encoder libx264' >&2\nexit 1\n")
        fake.chmod(0o755)
        with pytest.raises(ChartError, match="Unknown encoder"):
            render_chart(
                load_chart(spec),
                spec,
                (216, 384),
                2.0,
                reveal_times(10, {}, 2.0, 0.5),
                0.5,
                tmp_path / "chart.mp4",
                str(fake),
            )


@pytest.mark.req("REQ-VID-189")
def test_the_render_takes_its_cover_and_holds_from_a_chart(tmp_path: Path) -> None:
    import inspect

    from src.video.producer import orchestration, steps

    ctx = _ctx(tmp_path, _plan(tmp_path, cover=True))
    plan_file = ctx.run_paths["beat_plan_file"]
    plan_file.write_text(
        json.dumps(
            {
                "beats": [
                    {"card": "a", "start": 0.0, "length": 2.0},
                    {"chart": {"cover": True}, "start": 2.0, "length": 3.0},
                ]
            }
        )
    )
    ctx.run_paths["final_video_output"] = tmp_path / "video.mp4"
    assert steps.chart_cover_at(ctx) == pytest.approx(4.9)
    assert (2.0, 5.0) in [(h.start, h.end) for h in steps._planned_holds(ctx)]
    # A topic whose plan was dropped ignores the plan left in temp/.
    ctx.product.beats = None
    assert steps.chart_cover_at(ctx) is None
    assert steps._planned_holds(ctx) == []
    # The cover call reads it, which no test renders far enough to reach.
    source = inspect.getsource(orchestration.create_video_for_product)
    assert "chart_cover_at(ctx)" in source


@pytest.mark.req("REQ-VID-185")
def test_the_topic_loader_leaves_the_row_cap_to_the_config(tmp_path: Path) -> None:
    from src.video.producer.topic_input import load_topics_file

    _csv(tmp_path, [(str(2000 + i), str(i)) for i in range(15)])
    topics = tmp_path / "topics.yaml"
    topics.write_text(
        "- title: Harvests\n"
        "  kind: commentary\n"
        f'  script: "{SCRIPT}"\n'
        "  beats:\n"
        "    - at: Harvests stayed high\n"
        "      chart: {data: counts.csv, x: year, y: kilos}\n",
        encoding="utf-8",
    )
    [spec] = load_topics_file(topics)
    assert spec.beats[0]["chart"]["y"] == "kilos"
