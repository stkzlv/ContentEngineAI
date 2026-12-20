"""Beat plans: each visual tied to the words it shows (REQ-VID-175..179)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from src.video.assembler.video_strategies import VideoStrategyFactory
from src.video.assembler.visual_builder import VisualFilterBuilder
from src.video.beat_plan import (
    Beat,
    BeatPlanError,
    check_beats,
    draw_card,
    parse_beats,
    shown,
    time_beats,
)
from src.video.config import config
from src.video.producer.topic_input import (
    TopicInputError,
    build_topic_product,
    specs_from_mappings,
)

SCRIPT = (
    "Three weeks ago the garden was dry. Then the tomatoes fell by half. "
    "So what happened? A heat wave arrived the same week. "
    "Now the plants get water at night."
)


def _words(script: str, start: float = 0.2, step: float = 0.4) -> list[dict]:
    """Word timings for a script read at an even pace, as Whisper writes them."""
    out = []
    for i, word in enumerate(script.split()):
        t = start + i * step
        out.append({"word": word, "start_time": t, "end_time": t + step * 0.8})
    return out


def _beats(*pairs: tuple[str, str, str]) -> list[Beat]:
    return [Beat(at=at, kind=kind, value=value) for at, kind, value in pairs]


FIVE = _beats(
    ("Three weeks ago", "stock", "dry garden"),
    ("fell by half", "card", "Half the crop"),
    ("So what happened", "stock", "question mark"),
    ("the same week", "stock", "calendar"),
    ("Now the plants", "stock", "watering can"),
)


@pytest.mark.req("REQ-VID-175")
class TestParse:
    def test_each_beat_has_at_and_one_source(self, tmp_path):
        beats = parse_beats(
            [
                {"at": "Three weeks ago", "stock": "dry garden"},
                {"at": "fell  by half", "card": "Half"},
                {"at": "So what", "file": "media/a.png"},
            ],
            tmp_path,
        )
        assert [b.kind for b in beats] == ["stock", "card", "file"]
        assert beats[1].at == "fell by half"
        # Relative to the file that names it.
        assert beats[2].value == str(tmp_path / "media/a.png")

    @pytest.mark.req("REQ-VID-176")
    @pytest.mark.parametrize(
        ("entry", "reason"),
        [
            ({"at": "So what"}, "needs exactly one of"),
            ({"at": "So what", "stock": "a", "card": "b"}, "got stock, card"),
            ({"stock": "a"}, "'at' must be words"),
            ({"at": "So what", "stock": "a", "clip": "x"}, "unknown key"),
            ({"at": "So what", "chart": "a"}, "not supported yet"),
            ({"at": "So what", "card": "  "}, "non-empty"),
        ],
    )
    def test_a_malformed_beat_is_refused_and_named(self, tmp_path, entry, reason):
        with pytest.raises(BeatPlanError, match=reason) as exc:
            parse_beats([{"at": "Three", "card": "x"}, entry], tmp_path)
        assert str(exc.value).startswith("beat 2")


@pytest.mark.req("REQ-VID-176")
class TestCheck:
    def test_starts_are_word_indexes(self):
        assert check_beats(FIVE, SCRIPT) == [0, 10, 13, 20, 23]

    def test_case_and_punctuation_are_folded(self):
        beats = _beats(("THREE weeks, ago", "card", "a"), ("happened?", "card", "b"))
        assert check_beats(beats, SCRIPT) == [0, 15]

    @pytest.mark.parametrize(
        ("beats", "reason"),
        [
            (
                _beats(("Three", "card", "a"), ("fell by a third", "card", "b")),
                "beat 2 \\('fell by a third'\\): 'at' is not in the script",
            ),
            (
                _beats(
                    ("Three", "card", "a"),
                    ("So what", "card", "b"),
                    ("fell by half", "card", "c"),
                ),
                "beat 3 .*out of script order",
            ),
            (
                _beats(("the garden", "card", "a")),
                "beat 1 .*must start at the first word",
            ),
        ],
    )
    def test_a_plan_the_script_does_not_hold_is_refused(self, beats, reason):
        with pytest.raises(BeatPlanError, match=reason):
            check_beats(beats, SCRIPT)

    def test_a_missing_file_is_refused(self, tmp_path):
        beats = _beats(("Three", "file", str(tmp_path / "gone.png")))
        with pytest.raises(BeatPlanError, match="beat 1 .*file not found"):
            check_beats(beats, SCRIPT)


@pytest.mark.req("REQ-VID-175")
class TestTopicFile:
    def _entry(self, **extra: Any) -> dict[str, Any]:
        return {"title": "Garden dry", "kind": "commentary", **extra}

    def test_beats_reach_the_record(self):
        beats = [{"at": "Three weeks ago", "card": "x"}, {"at": "fell", "card": "y"}]
        (spec,) = specs_from_mappings(
            [self._entry(script=SCRIPT, beats=beats)], "topics.yaml"
        )
        product = build_topic_product(spec)
        assert product.beats == beats
        assert product.to_dict()["beats"] == beats

    def test_a_topic_without_beats_has_none(self):
        (spec,) = specs_from_mappings([self._entry(script=SCRIPT)], "topics.yaml")
        assert build_topic_product(spec).beats is None

    @pytest.mark.req("REQ-VID-176")
    def test_a_plan_naming_words_the_script_lacks_is_refused(self):
        beats = [{"at": "Three", "card": "x"}, {"at": "nobody asked", "card": "y"}]
        with pytest.raises(TopicInputError, match="entry 1: beat 2 .*not in the"):
            specs_from_mappings([self._entry(script=SCRIPT, beats=beats)], "t.yaml")

    def test_a_file_beat_in_a_topics_file_named_by_a_relative_path(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "topics" / "media").mkdir(parents=True)
        (tmp_path / "topics" / "media" / "clip.mp4").write_bytes(b"x")
        monkeypatch.chdir(tmp_path)
        beats = [{"at": "Three", "card": "x"}, {"at": "fell", "file": "media/clip.mp4"}]
        (spec,) = specs_from_mappings(
            [self._entry(script=SCRIPT, beats=beats)], "topics/topics.yaml"
        )
        path = Path(spec.beats[1]["file"])
        assert path.is_absolute()
        assert path == tmp_path / "topics" / "media" / "clip.mp4"

    def test_beats_need_a_supplied_script(self):
        with pytest.raises(TopicInputError, match="need a supplied script"):
            specs_from_mappings(
                [self._entry(beats=[{"at": "Three", "card": "x"}])], "t.yaml"
            )


@pytest.mark.req("REQ-VID-177")
class TestTiming:
    def test_five_beats_start_on_their_words(self):
        words = _words(SCRIPT)
        starts = check_beats(FIVE, SCRIPT)
        timed = time_beats(FIVE, starts, SCRIPT, words, 20.0, 0.5)
        assert [round(b.start, 3) for b in timed] == [
            0.0,
            *(round(words[i]["start_time"], 3) for i in starts[1:]),
        ]
        assert all(b.matched for b in timed)
        assert timed[-1].start + timed[-1].length == pytest.approx(20.0)
        assert sum(b.length for b in timed) == pytest.approx(20.0)

    def test_a_numeral_in_the_transcript_matches_its_words(self):
        script = "We waited. Three weeks ago it changed."
        heard = _words("We waited. 3 years ago it changed.")
        beats = _beats(("We waited", "card", "a"), ("Three weeks ago", "card", "b"))
        timed = time_beats(beats, check_beats(beats, script), script, heard, 5, 0.5)
        assert timed[1].start == pytest.approx(heard[2]["start_time"])

    def test_an_unheard_beat_shares_its_neighbours_time(self):
        words = _words(SCRIPT)
        # The voice dropped "So what happened?".
        heard = [w for w in words if w["word"] not in ("So", "what", "happened?")]
        starts = check_beats(FIVE, SCRIPT)
        timed = time_beats(FIVE, starts, SCRIPT, heard, 20.0, 0.5)
        assert not timed[2].matched
        before, after = timed[1].start, timed[3].start
        assert timed[2].start == pytest.approx((before + after) / 2)

    def test_no_word_timings_split_the_render_evenly(self):
        starts = check_beats(FIVE, SCRIPT)
        timed = time_beats(FIVE, starts, SCRIPT, None, 20.0, 0.5)
        assert [b.start for b in timed] == pytest.approx([0, 4, 8, 12, 16])
        assert [b.matched for b in timed] == [True, False, False, False, False]

    def test_a_beat_heard_before_the_one_before_counts_as_unheard(self):
        words = _words(SCRIPT)
        words[13]["start_time"] = 0.5  # "So" heard before "fell"
        starts = check_beats(FIVE, SCRIPT)
        timed = time_beats(FIVE, starts, SCRIPT, words, 20.0, 0.5)
        assert not timed[2].matched
        assert timed[1].start < timed[2].start < timed[3].start


@pytest.mark.req("REQ-VID-178")
class TestShortBeats:
    def test_a_short_beat_merges_into_the_one_before(self):
        script = "One two three four five six"
        beats = _beats(
            ("One", "card", "a"), ("four", "card", "b"), ("five", "card", "c")
        )
        words = _words(script, start=0.0, step=1.0)
        words[4]["start_time"] = 3.2  # "five" 0.2 s after "four"
        timed = time_beats(beats, check_beats(beats, script), script, words, 8.0, 0.5)
        assert timed[1].merged_into == 0
        kept = shown(timed)
        assert [b.index for b in kept] == [0, 2]
        assert kept[0].length == pytest.approx(3.2)
        assert sum(b.length for b in kept) == pytest.approx(8.0)

    def test_a_short_first_beat_merges_into_the_next(self):
        script = "One two three four"
        beats = _beats(("One", "card", "a"), ("two", "card", "b"))
        words = _words(script, start=0.0, step=0.2)
        timed = time_beats(beats, check_beats(beats, script), script, words, 4.0, 0.5)
        assert timed[0].merged_into == 1
        (kept,) = shown(timed)
        assert (kept.start, kept.length) == (0.0, pytest.approx(4.0))


def _builder(inspector: Any) -> VisualFilterBuilder:
    cfg = config.model_copy(deep=True)
    cfg.video_settings.beat_snap.enabled = True
    return VisualFilterBuilder(
        media_inspector=inspector,
        config=cfg,
        strategy_factory=VideoStrategyFactory(inspector, cfg, "B0TEST"),
        profile_settings=None,
        normalize_video_callback=None,
    )


@pytest.mark.req("REQ-VID-177")
async def test_the_assembler_starts_each_fade_on_its_beat() -> None:
    inspector = MagicMock()
    inspector.is_video.side_effect = lambda p: Path(p).suffix == ".mp4"
    inspector.get_media_duration = AsyncMock(return_value=1.0)
    inspector.get_media_dimensions = AsyncMock(return_value=(1080, 1920))
    builder = _builder(inspector)
    # Beat snap is on; a planned timeline ignores it.
    builder.beat_times = [2.1, 5.6]  # within the snap window of both cuts
    plan = [
        (Path("B0TEST_a.mp4"), 2.0),
        (Path("B0TEST_card.png"), 3.5),
        (Path("B0TEST_b.mp4"), 4.5),
    ]
    builder.timeline = plan
    filters, inputs, timed, *_ = await builder.build_visual_chain(
        visual_inputs=[p for p, _ in plan],
        total_video_duration=10.0,
        is_relative_mode=True,
        video_settings_dict=builder.config.video_settings.model_dump(),
    )
    fade = builder.config.video_settings.transition_duration_sec
    assert [p for p, _, _ in timed] == [p for p, _ in plan]
    assert [d for _, d, _ in timed] == [2.0 + fade, 3.5 + fade, 4.5]
    offsets = [f.split("offset=")[1].split("[")[0] for f in filters if "xfade" in f]
    assert [float(o) for o in offsets] == [2.0, 5.5]
    # A clip shorter than its beat loops.
    assert inputs.count("-stream_loop") == 2
    # A clip runs at the stills' frame rate, or xfade refuses the timebases.
    rate = builder.config.video_settings.frame_rate
    clips = [f for f in filters if f.endswith(("[v_proc_0]", "[v_proc_2]"))]
    assert clips and all(f"setpts=PTS-STARTPTS,fps={rate}" in f for f in clips)


def test_a_card_is_a_frame_sized_image(tmp_path):
    path = draw_card(
        "What changed in the week the crop fell?", tmp_path / "c.png", (1080, 1920)
    )
    with Image.open(path) as image:
        assert image.size == (1080, 1920)


# The producer steps.


def _ctx(tmp_path: Path, beats: list[dict[str, str]]) -> SimpleNamespace:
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


def _stock(path: Path) -> SimpleNamespace:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return SimpleNamespace(
        source="Pexels",
        type=path.suffix,
        url="https://example.com",
        author="A",
        path=path,
        duration=None,
        query="",
        stock_id=f"pexels:{path.stem}",
    )


PLAN = [
    {"at": "Three weeks ago", "stock": "dry garden"},
    {"at": "fell by half", "card": "Half the crop"},
    {"at": "So what happened", "stock": "nothing matches this"},
]


@pytest.mark.req("REQ-VID-179")
class TestTheProducer:
    def _gather(
        self, ctx: SimpleNamespace, fetch: AsyncMock, fetcher: Any = None
    ) -> None:
        from src.video.producer import steps

        fetcher = fetcher or MagicMock(fetch_and_download_stock=fetch)
        with (
            patch.object(steps, "StockMediaFetcher", return_value=fetcher),
            patch.object(steps, "_recent_stock_ids", return_value=None),
        ):
            asyncio.run(
                steps._gather_beat_visuals(ctx, steps._product_beats(ctx.product))
            )

    def test_gathering_records_one_visual_per_beat(self, tmp_path):
        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        # A clip for the first phrase; nothing at all for the third.
        fetch = AsyncMock(side_effect=[[clip], [], []])
        self._gather(ctx, fetch)
        record = json.loads(ctx.run_paths["beat_plan_file"].read_text())
        assert record["plan"] == PLAN
        rows = record["beats"]
        assert [r["beat"] for r in rows] == [1, 2, 3]
        assert rows[0]["media"] == str(clip.path)
        assert rows[1]["media"].endswith("beat_card_2.png")
        assert rows[2]["fallback"] == "card"
        assert Path(rows[2]["media"]).is_file()
        assert ctx.visuals == [Path(r["media"]) for r in rows]
        gathered = json.loads(ctx.run_paths["gathered_visuals_file"].read_text())
        assert gathered["search_queries"] == ["dry garden", "nothing matches this"]

    def test_a_clip_one_beat_took_is_kept_from_the_next(self, tmp_path):
        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        seen: list[dict[str, int]] = []
        fetcher = MagicMock(recent_stock_ids={})

        async def fetch(*_a: Any, **_k: Any) -> list[Any]:
            seen.append(dict(fetcher.recent_stock_ids))
            return [clip]

        fetcher.fetch_and_download_stock = fetch
        self._gather(ctx, AsyncMock(), fetcher)
        assert seen == [{}, {"pexels:clip": 0}]

    def test_a_rerun_keeps_the_plan_s_media(self, tmp_path):
        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        self._gather(ctx, AsyncMock(side_effect=[[clip], [], []]))
        again = AsyncMock()
        self._gather(ctx, again)
        again.assert_not_called()

    def test_a_changed_plan_gathers_again(self, tmp_path):
        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        self._gather(ctx, AsyncMock(side_effect=[[clip], [], []]))
        ctx.product.beats = [*PLAN[:2], {"at": "So what happened", "card": "?"}]
        again = AsyncMock(side_effect=[[clip]])
        self._gather(ctx, again)
        assert again.await_count == 1

    def test_the_timeline_is_stored_with_the_plan(self, tmp_path):
        from src.video.producer import steps

        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        self._gather(ctx, AsyncMock(side_effect=[[clip], [], []]))
        words = _words(SCRIPT)
        with patch.object(steps, "_word_timings", return_value=words):
            timeline, summary = steps._beat_timeline(
                ctx, steps._product_beats(ctx.product), 20.0
            )
        rows = json.loads(ctx.run_paths["beat_plan_file"].read_text())["beats"]
        assert [r["start"] for r in rows] == [
            0.0,
            round(words[10]["start_time"], 3),
            round(words[13]["start_time"], 3),
        ]
        assert [r["length"] for r in rows][-1] == pytest.approx(
            20.0 - words[13]["start_time"], abs=1e-3
        )
        assert [p for p, _ in timeline] == [Path(r["media"]) for r in rows]
        assert summary == {
            "beats": 3,
            "word_timings": True,
            "unmatched": [],
            "merged": [],
        }

    def test_beats_are_checked_against_the_script_voiced(self, tmp_path):
        from src.video.producer.context import PipelineError

        ctx = _ctx(tmp_path, PLAN)
        # A hand edit of script.txt is voiced in place of the supplied text.
        ctx.script = SCRIPT.replace("So what happened?", "Why?")
        with pytest.raises(PipelineError, match="beat 3 .*not in the script"):
            self._gather(ctx, AsyncMock(return_value=[]))

    def test_assembly_refuses_a_plan_changed_since_gathering(self, tmp_path):
        from src.video.producer import steps
        from src.video.producer.context import PipelineError

        ctx = _ctx(tmp_path, PLAN)
        clip = _stock(tmp_path / "assets" / "clip.mp4")
        self._gather(ctx, AsyncMock(side_effect=[[clip], [], []]))
        ctx.product.beats = [PLAN[0], {"at": "fell by half", "card": "New"}, PLAN[2]]
        assert steps.beat_plan_is_stale(ctx)
        with pytest.raises(PipelineError, match="run gather_visuals again"):
            steps._beat_timeline(ctx, steps._product_beats(ctx.product), 20.0)

    def test_a_resume_gathers_a_changed_plan_again(self, tmp_path):
        # The visuals and the steps that read them run again; the paid
        # steps that only follow them in run order keep their output.
        from src.video.producer.state import forget_step

        done = {"status": "done", "artifacts": {}}
        steps_done = (
            "generate_script",
            "create_voiceover",
            "generate_description",
            "gather_visuals",
            "generate_subtitles",
            "assemble_video",
            "burn_pycaps_subtitles",
        )
        ctx = SimpleNamespace(
            profile=SimpleNamespace(
                use_scraped_images=False,
                use_scraped_videos=False,
                use_stock_images=True,
                use_stock_videos=False,
            ),
            state={name: dict(done) for name in steps_done},
            run_paths={"run_root": tmp_path},
        )
        forget_step(ctx, "gather_visuals")
        assert set(ctx.state) == {
            "generate_script",
            "create_voiceover",
            "generate_description",
            "generate_subtitles",
        }

    def test_a_topic_without_beats_has_no_plan(self):
        from src.video.producer import steps

        assert steps._product_beats(SimpleNamespace(beats=None)) == []
        assert steps._product_beats(SimpleNamespace()) == []
