"""Checks on the finished render (design 0049)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.video.producer.context import PipelineError
from src.video.render_checks import (
    BLACK,
    CORRECTED,
    FAIL,
    FASTSTART,
    FREEZE,
    LENGTH,
    LOUDNESS,
    PASS,
    CheckLimits,
    LoudnessTarget,
    Stretch,
    analyse,
    failing,
    holds_from_timeline,
    index_first,
    length_range,
    parse_loudness,
    parse_stretches,
    run_checks,
    timeline_record,
    uncovered,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")

TARGET = LoudnessTarget(
    lufs=-14.0,
    true_peak_db=-1.0,
    range_lu=7.0,
    sample_rate=48000,
    codec="aac",
    bitrate="128k",
)


def _render(
    path: Path,
    *,
    video_filter: str = "null",
    lufs: float = -14.0,
    seconds: float = 6.0,
    faststart: bool = True,
) -> Path:
    """A small H.264 + AAC file: moving test pattern, tone at `lufs`."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=320x568:r=30:d={seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=f=440:d={seconds}:sample_rate=48000",
        "-filter_complex",
        f"[0:v]{video_filter}[v];[1:a]loudnorm=I={lufs}:TP=-1,aresample=48000[a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        *(["-movflags", "+faststart"] if faststart else []),
        str(path),
    ]
    subprocess.run(cmd, check=True)  # noqa: S603
    return path


def _video_md5(path: Path) -> str:
    done = subprocess.run(  # noqa: S603
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v",
            "-c",
            "copy",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _checks(path: Path, work: Path, **kwargs):
    defaults = {
        "loudness_target": TARGET,
        "holds": [],
        "duration": 6.0,
        "length_seconds": (4, 8),
    }
    defaults.update(kwargs)
    limits = defaults.pop("limits", CheckLimits())
    return run_checks(path, "ffmpeg", limits, work, **defaults)


class TestParsing:
    @pytest.mark.req("REQ-VID-192")
    def test_black_and_freeze_lines_are_read(self) -> None:
        stderr = (
            "[blackdetect @ 0x1] black_start:2 black_end:4.0333 "
            "black_duration:2.0333\n"
            "[freezedetect @ 0x2] lavfi.freezedetect.freeze_start: 1.5\n"
            "[freezedetect @ 0x2] lavfi.freezedetect.freeze_duration: 3\n"
            "[freezedetect @ 0x2] lavfi.freezedetect.freeze_end: 4.5\n"
        )
        black, freeze = parse_stretches(stderr)
        assert black == [Stretch(2.0, 4.0333)]
        assert freeze == [Stretch(1.5, 4.5)]

    @pytest.mark.req("REQ-VID-192")
    def test_a_freeze_running_to_the_end_ends_with_the_file(self) -> None:
        stderr = "[freezedetect @ 0x2] lavfi.freezedetect.freeze_start: 7.0\n"
        assert parse_stretches(stderr, 10.0)[1] == [Stretch(7.0, 10.0)]
        assert parse_stretches(stderr)[1] == []

    @pytest.mark.req("REQ-VID-191")
    def test_loudnorm_json_is_read(self) -> None:
        stderr = (
            "[Parsed_loudnorm_0 @ 0x1]\n{\n"
            '\t"input_i" : "-17.02",\n\t"input_tp" : "-4.10",\n'
            '\t"input_lra" : "0.40",\n\t"input_thresh" : "-27.10",\n'
            '\t"output_i" : "-14.0",\n\t"target_offset" : "0.02"\n}\n'
        )
        assert parse_loudness(stderr) == {
            "input_i": -17.02,
            "input_tp": -4.10,
            "input_lra": 0.40,
            "input_thresh": -27.10,
            "target_offset": 0.02,
        }

    @pytest.mark.req("REQ-VID-191")
    def test_silence_measures_as_nothing(self) -> None:
        stderr = (
            '{"input_i" : "-inf", "input_tp" : "-inf", "input_lra" : "0.0",'
            ' "input_thresh" : "-70.0", "target_offset" : "0.0"}'
        )
        assert parse_loudness(stderr) is None


class TestHolds:
    @pytest.mark.req("REQ-VID-192")
    def test_the_part_outside_the_holds_is_measured(self) -> None:
        freeze = Stretch(1.0, 6.0)
        assert uncovered(freeze, []) == 5.0
        assert uncovered(freeze, [Stretch(0.0, 4.0)]) == 2.0
        assert uncovered(freeze, [Stretch(2.0, 3.0), Stretch(4.0, 5.0)]) == 3.0
        assert uncovered(freeze, [Stretch(0.0, 10.0)]) == 0.0

    @pytest.mark.req("REQ-VID-192")
    def test_the_timeline_follows_the_crossfade_offsets(self) -> None:
        record = timeline_record(
            [
                (Path("a.mp4"), 4.0, True),
                (Path("b.png"), 3.0, False),
                (Path("c.mp4"), 2.0, True),
            ],
            0.5,
            [(Path("step.png"), 6.0, 7.5)],
        )
        starts = [s["start"] for s in record["segments"]]
        assert starts == [0.0, 3.5, 6.0]
        assert holds_from_timeline(record) == [Stretch(3.5, 6.5), Stretch(6.0, 7.5)]

    @pytest.mark.req("REQ-VID-192")
    def test_an_unreadable_timeline_has_no_holds(self) -> None:
        assert holds_from_timeline({"segments": [{"still": True}]}) == []
        assert holds_from_timeline(None) == []


class TestLengthAndFailing:
    @pytest.mark.req("REQ-VID-195")
    def test_the_spoken_target_is_widened_each_side(self) -> None:
        assert length_range((30, 40), 3.0) == (27.0, 43.0)
        assert length_range((2, 40), 3.0) == (0.0, 43.0)

    @pytest.mark.req("REQ-VID-196")
    def test_only_listed_checks_that_did_not_pass_fail(self) -> None:
        report = {
            "checks": {
                BLACK: {"result": FAIL},
                LOUDNESS: {"result": CORRECTED},
                LENGTH: {"result": FAIL},
            }
        }
        assert failing(report, []) == []
        assert failing(report, [BLACK, LOUDNESS]) == [BLACK]
        # A check with no entry measured nothing, which is not a pass.
        assert failing(report, [FREEZE]) == [FREEZE]


@needs_ffmpeg
class TestOnRealFiles:
    @pytest.mark.req("REQ-VID-191")
    def test_a_quiet_render_is_corrected_and_both_values_reported(
        self, tmp_path: Path
    ) -> None:
        video = _render(tmp_path / "quiet.mp4", lufs=-17.0)
        before = _video_md5(video)
        report = _checks(video, tmp_path)
        entry = report["checks"][LOUDNESS]
        assert entry["result"] == CORRECTED
        assert entry["measured_lufs"] < -16.0
        assert abs(entry["corrected_lufs"] - TARGET.lufs) <= 1.0
        assert _video_md5(video) == before

    @pytest.mark.req("REQ-VID-191")
    def test_a_quiet_render_is_only_reported_with_correct_off(
        self, tmp_path: Path
    ) -> None:
        video = _render(tmp_path / "quiet.mp4", lufs=-17.0)
        report = _checks(video, tmp_path, limits=CheckLimits(correct=False))
        assert report["checks"][LOUDNESS]["result"] == FAIL
        assert "corrected_lufs" not in report["checks"][LOUDNESS]

    @pytest.mark.req("REQ-VID-192")
    def test_a_two_second_black_stretch_is_reported_with_its_time(
        self, tmp_path: Path
    ) -> None:
        video = _render(
            tmp_path / "black.mp4",
            video_filter="drawbox=enable='between(t,2,4)':c=black:t=fill",
        )
        report = _checks(video, tmp_path)
        entry = report["checks"][BLACK]
        assert entry["result"] == FAIL
        [finding] = entry["findings"]
        assert finding["start"] == pytest.approx(2.0, abs=0.1)
        assert finding["length"] == pytest.approx(2.0, abs=0.1)
        # Reported once, as black, not again as a freeze.
        assert report["checks"][FREEZE]["result"] == PASS

    @pytest.mark.req("REQ-VID-192")
    def test_a_freeze_is_a_finding_only_outside_a_hold(self, tmp_path: Path) -> None:
        # Frames 2.0 s to 5.0 s repeat one frame.
        video = _render(
            tmp_path / "freeze.mp4",
            video_filter="split[a][b];[a][b]freezeframes=first=60:last=150:replace=60",
        )
        outside = _checks(video, tmp_path)["checks"][FREEZE]
        assert outside["result"] == FAIL
        assert outside["findings"][0]["start"] == pytest.approx(2.0, abs=0.1)
        inside = _checks(video, tmp_path, holds=[Stretch(1.9, 5.1)])["checks"][FREEZE]
        assert inside["result"] == PASS

    @pytest.mark.req("REQ-VID-193")
    def test_an_index_last_file_is_remuxed_with_its_video_unchanged(
        self, tmp_path: Path
    ) -> None:
        video = _render(tmp_path / "late.mp4", faststart=False)
        assert index_first(video) is False
        before = _video_md5(video)
        report = _checks(video, tmp_path)
        assert report["checks"][FASTSTART] == {
            "result": CORRECTED,
            "index_first": False,
        }
        assert index_first(video) is True
        assert _video_md5(video) == before

    @pytest.mark.req("REQ-VID-190")
    def test_a_clean_render_passes_and_is_left_alone(self, tmp_path: Path) -> None:
        video = _render(tmp_path / "clean.mp4")
        before = video.read_bytes()
        report = _checks(video, tmp_path)
        assert {k: v["result"] for k, v in report["checks"].items()} == {
            LOUDNESS: PASS,
            BLACK: PASS,
            FREEZE: PASS,
            FASTSTART: PASS,
            LENGTH: PASS,
        }
        assert video.read_bytes() == before

    @pytest.mark.req("REQ-VID-195")
    def test_a_length_outside_the_target_fails(self, tmp_path: Path) -> None:
        video = _render(tmp_path / "short.mp4")
        entry = _checks(video, tmp_path, length_seconds=(30, 40))["checks"][LENGTH]
        assert entry["result"] == FAIL
        assert entry["accepted_sec"] == [27.0, 43.0]

    @pytest.mark.req("REQ-VID-190")
    def test_an_unreadable_file_measures_nothing(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"not a video")
        analysis = analyse(bad, "ffmpeg", CheckLimits())
        assert analysis.loudness is None
        assert not analysis.video_measured


def _step_ctx(tmp_path: Path, video: Path, video_config, **render_checks):
    config = video_config.model_copy(deep=True)
    for key, value in render_checks.items():
        setattr(config.render_checks, key, value)
    ctx = MagicMock()
    ctx.config = config
    ctx.profile = SimpleNamespace()
    ctx.product = SimpleNamespace(asin="B0TESTTEST", topic=None)
    ctx.run_paths = {
        "final_video_output": video,
        "intermediate_base": tmp_path / "temp",
        "pycaps_burn_marker_file": tmp_path / "temp" / "pycaps_burned.json",
    }
    return ctx


@pytest.fixture(scope="module")
def video_config():
    from src.video.config import load_video_config_modular

    return load_video_config_modular()


@needs_ffmpeg
class TestTheStep:
    @pytest.mark.req("REQ-VID-190")
    async def test_the_report_is_written_to_temp(
        self, tmp_path: Path, video_config
    ) -> None:
        from src.video.producer.steps import step_check_render

        video = _render(tmp_path / "video_B0TESTTEST.mp4")
        ctx = _step_ctx(tmp_path, video, video_config)
        await step_check_render(ctx)
        report = json.loads((tmp_path / "temp" / "render_report.json").read_text())
        assert set(report["checks"]) == {LOUDNESS, BLACK, FREEZE, FASTSTART, LENGTH}

    @pytest.mark.req("REQ-VID-196")
    async def test_a_listed_check_fails_the_run_and_others_do_not(
        self, tmp_path: Path, video_config
    ) -> None:
        from src.video.producer.steps import step_check_render

        video = _render(
            tmp_path / "video_B0TESTTEST.mp4",
            video_filter="drawbox=enable='between(t,2,4)':c=black:t=fill",
        )
        await step_check_render(_step_ctx(tmp_path, video, video_config))
        with pytest.raises(PipelineError, match="black"):
            await step_check_render(
                _step_ctx(tmp_path, video, video_config, fail_on=["black"])
            )

    @pytest.mark.req("REQ-VID-190")
    async def test_switched_off_it_writes_nothing(
        self, tmp_path: Path, video_config
    ) -> None:
        from src.video.producer.steps import step_check_render

        video = _render(tmp_path / "video_B0TESTTEST.mp4", faststart=False)
        before = video.read_bytes()
        await step_check_render(_step_ctx(tmp_path, video, video_config, enabled=False))
        assert not (tmp_path / "temp" / "render_report.json").exists()
        assert video.read_bytes() == before

    @pytest.mark.req("REQ-VID-193")
    async def test_a_corrected_file_keeps_its_burn_marker(
        self, tmp_path: Path, video_config
    ) -> None:
        from src.video.producer.steps import (
            _already_burned,
            _record_burn,
            step_check_render,
        )

        video = _render(tmp_path / "video_B0TESTTEST.mp4", faststart=False)
        ctx = _step_ctx(tmp_path, video, video_config)
        marker = ctx.run_paths["pycaps_burn_marker_file"]
        _record_burn(marker, video, engine="ffmpeg_fallback")
        await step_check_render(ctx)
        # Rewritten by the remux, and still known as burned, so a later
        # `--step burn_pycaps_subtitles` does not draw the captions twice.
        assert index_first(video) is True
        assert _already_burned(marker, video)
        assert json.loads(marker.read_text())["engine"] == "ffmpeg_fallback"


@needs_ffmpeg
@pytest.mark.req("REQ-VID-192")
async def test_the_step_reads_its_holds_from_the_assembled_timeline(
    tmp_path: Path, video_config
) -> None:
    from src.video.producer.steps import step_check_render

    # Frames 2.0 s to 5.0 s repeat one frame, as a still image would.
    video = _render(
        tmp_path / "video_B0TESTTEST.mp4",
        video_filter="split[a][b];[a][b]freezeframes=first=60:last=150:replace=60",
    )
    temp = tmp_path / "temp"
    temp.mkdir()
    (temp / "visual_timeline.json").write_text(
        json.dumps(
            timeline_record(
                [
                    (Path("clip.mp4"), 2.5, True),
                    (Path("still.png"), 3.5, False),
                    (Path("clip2.mp4"), 1.0, True),
                ],
                0.5,
            )
        )
    )
    await step_check_render(_step_ctx(tmp_path, video, video_config))
    report = json.loads((temp / "render_report.json").read_text())
    assert report["checks"][FREEZE]["holds"] == [{"start": 2.0, "length": 3.5}]
    assert report["checks"][FREEZE]["result"] == PASS


@pytest.mark.req("REQ-VID-192")
def test_the_assembler_writes_the_timeline_with_the_profiles_fade(
    tmp_path: Path,
) -> None:
    import inspect

    from src.video.assembler.core import VideoAssembler

    profile = SimpleNamespace(
        video_settings=SimpleNamespace(transition_duration_sec=0.4)
    )
    assembler = SimpleNamespace(
        visual_builder=SimpleNamespace(profile_settings=profile),
        config=SimpleNamespace(
            video_settings=SimpleNamespace(transition_duration_sec=9.0)
        ),
    )
    VideoAssembler._write_visual_timeline(
        assembler,
        tmp_path,
        [(Path("a.png"), 2.0, False), (Path("b.mp4"), 2.0, True)],
        [(Path("step.png"), 1.0, 2.0)],
    )
    record = json.loads((tmp_path / "visual_timeline.json").read_text())
    assert [s["start"] for s in record["segments"]] == [0.0, 1.6]
    assert record["screens"] == [{"start": 1.0, "end": 2.0, "media": "step.png"}]
    # The tests above drive the helper; this pins its call in the assembly,
    # which no test renders far enough to reach.
    source = inspect.getsource(VideoAssembler.assemble_video)
    assert "self._write_visual_timeline(" in source
