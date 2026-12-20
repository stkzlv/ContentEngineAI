"""The local music library: manifest, rotation, loudness and mood (design 0048).

REQ-CNT-207 (the manifest is checked at load), REQ-CNT-208 (rotation within a
mood), REQ-CNT-209 (one loudness for every track), REQ-CNT-210 (the record and
`--music-track`), REQ-CNT-211 (the mood from the script).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from src.audio.music_library import (
    LOUDNESS_CACHE,
    LibraryManifest,
    last_uses,
    load_manifest,
    pick_track,
    track_gain_db,
    track_loudness,
)
from src.scraper.amazon.models import ProductData
from src.utils.render_choices_store import choices_path
from src.video.config.identity_models import NarratorIdentity
from src.video.producer.context import PipelineError

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
LICENCES = ["cc0", "by"]


def _tone(path: Path, volume: float = 1.0, seconds: float = 3.0) -> Path:
    if shutil.which("ffmpeg") is None:
        path.write_bytes(b"x")
        return path
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"sine=frequency=440:sample_rate=48000,volume={volume}",
         "-t", str(seconds), str(path)],
        check=True,
    )  # fmt: skip
    return path


def _library(folder: Path, tracks: list[dict[str, Any]], default: str = "calm") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for t in tracks:
        if not (folder / t["file"]).exists() and ".." not in t["file"]:
            (folder / t["file"]).parent.mkdir(parents=True, exist_ok=True)
            _tone(folder / t["file"])
    manifest = {"default_mood": default, "tracks": tracks}
    (folder / "library.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return folder


def _track(file: str, mood: str = "calm", licence: str = "by") -> dict[str, Any]:
    return {"file": file, "mood": mood, "license": licence, "attribution": "A. Maker"}


@pytest.mark.req("REQ-CNT-207")
class TestTheManifest:
    def test_a_good_manifest_loads(self, tmp_path):
        folder = _library(tmp_path / "lib", [_track("a.wav"), _track("b.wav", "up")])
        manifest = load_manifest(folder, LICENCES)
        assert manifest.moods() == ["calm", "up"]
        assert manifest.track("b") is manifest.tracks[1]

    def test_a_licence_outside_the_list_is_refused(self, tmp_path):
        folder = _library(tmp_path / "lib", [_track("a.wav", licence="by-nc")])
        with pytest.raises(ValueError, match="a.wav: licence 'by-nc'"):
            load_manifest(folder, LICENCES)

    def test_a_missing_file_is_refused(self, tmp_path):
        folder = _library(tmp_path / "lib", [_track("a.wav")])
        (folder / "a.wav").unlink()
        with pytest.raises(ValueError, match="a.wav: file not found"):
            load_manifest(folder, LICENCES)

    def test_a_file_outside_the_folder_is_refused(self, tmp_path):
        _tone(tmp_path / "outside.wav")
        folder = _library(tmp_path / "lib", [_track("../outside.wav")])
        with pytest.raises(ValueError, match="must be a file inside"):
            load_manifest(folder, LICENCES)

    def test_a_mood_of_two_words_is_refused(self):
        with pytest.raises(ValueError, match="must be one word"):
            _manifest(_track("a.wav", "late night"))

    def test_a_default_mood_with_no_track_is_refused(self, tmp_path):
        folder = _library(tmp_path / "lib", [_track("a.wav")], default="dark")
        with pytest.raises(ValueError, match="default_mood 'dark' has no track"):
            load_manifest(folder, LICENCES)


def _raw_config() -> dict[str, Any]:
    from src.config_manager import get_unified_config_manager

    merged = get_unified_config_manager().get_video_config(None)
    raw: dict[str, Any] = yaml.safe_load(yaml.dump(merged))
    return raw


def _build(raw: dict[str, Any]):
    from src.video.config.core_models import VideoConfig

    return VideoConfig(**raw)


@pytest.mark.req("REQ-CNT-207")
class TestTheConfig:
    def test_the_library_loads_with_the_config(self, tmp_path):
        raw = _raw_config()
        folder = _library(tmp_path / "lib", [_track("a.wav")])
        raw["audio_settings"]["music_library"] = {"path": str(folder)}
        raw.setdefault("narrator_identity", {})["topic"] = {"music_library": True}
        config = _build(raw)
        assert config.audio_settings.music_library.manifest.moods() == ["calm"]

    def test_a_bad_track_refuses_the_config(self, tmp_path):
        raw = _raw_config()
        folder = _library(tmp_path / "lib", [_track("a.wav", licence="by-nc")])
        raw["audio_settings"]["music_library"] = {"path": str(folder)}
        with pytest.raises(ValueError, match="music library refused"):
            _build(raw)

    def test_an_identity_without_a_library_refuses_the_config(self):
        raw = _raw_config()
        raw["audio_settings"]["music_library"] = None
        raw.setdefault("narrator_identity", {})["topic"] = {"music_library": True}
        with pytest.raises(ValueError, match="music_library is not set"):
            _build(raw)

    def test_an_unknown_mood_refuses_the_config(self, tmp_path):
        raw = _raw_config()
        folder = _library(tmp_path / "lib", [_track("a.wav")])
        raw["audio_settings"]["music_library"] = {"path": str(folder)}
        raw.setdefault("narrator_identity", {})["topic"] = {
            "music_library": True,
            "music_mood": "Dark",
        }
        with pytest.raises(ValueError, match="music_mood 'dark' is not a mood"):
            _build(raw)

    def test_the_library_excludes_the_other_music_pins(self):
        with pytest.raises(ValueError, match="excludes music_files"):
            NarratorIdentity(music_library=True, music_queries=["calm piano"])


def _manifest(*tracks: dict[str, Any]) -> LibraryManifest:
    return LibraryManifest.model_validate(
        {"default_mood": "calm", "tracks": list(tracks)}
    )


@pytest.mark.req("REQ-CNT-208")
class TestRotation:
    def test_three_renders_take_three_tracks_and_the_fourth_repeats(self):
        manifest = _manifest(
            _track("c.wav"), _track("a.wav"), _track("b.wav"), _track("x.wav", "up")
        )
        rows: list[dict[str, Any]] = []
        picked = []
        for i in range(4):
            track = pick_track(manifest, "calm", last_uses(rows))
            picked.append(track.file)
            rows.append({"product_id": f"B0TEST000{i}", "music_track": track.file})
        assert picked[:3] == ["a.wav", "b.wav", "c.wav"]
        assert picked[3] == "a.wav"

    def test_rows_without_a_library_track_are_ignored(self):
        manifest = _manifest(_track("a.wav"), _track("b.wav"))
        rows = [
            {"product_id": "B0TEST0001", "music_track": "a.wav"},
            {"product_id": "B0TEST0002", "music": "provider song"},
            {"product_id": "B0TEST0003", "music_track": None},
        ]
        assert last_uses(rows) == {"a.wav": 0}
        assert pick_track(manifest, "calm", last_uses(rows)).file == "b.wav"

    def test_a_mood_with_no_track_falls_back_to_the_default(self, caplog):
        manifest = _manifest(_track("a.wav"))
        assert pick_track(manifest, "dark", {}).file == "a.wav"
        assert "no 'dark' track" in caplog.text


@needs_ffmpeg
@pytest.mark.req("REQ-CNT-209")
class TestLoudness:
    def test_quiet_and_loud_tracks_end_at_the_same_level(self, tmp_path):
        from src.audio.music_library import measure_lufs

        quiet = _tone(tmp_path / "quiet.wav", volume=0.05)
        loud = _tone(tmp_path / "loud.wav", volume=0.8)
        manifest = _manifest(_track("quiet.wav"), _track("loud.wav"))
        gains = {t.file: track_gain_db(tmp_path, t, -20.0) for t in manifest.tracks}
        assert gains["quiet.wav"] > gains["loud.wav"] + 20
        for name, path in (("quiet.wav", quiet), ("loud.wav", loud)):
            # Apply the gain the way the mix does, then measure the result.
            out = tmp_path / f"gained-{name}"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(path),
                 "-af", f"volume={gains[name]}dB", str(out)],
                check=True,
            )  # fmt: skip
            measured = measure_lufs(out)
            assert measured is not None
            assert abs(measured - -20.0) < 0.5

    def test_the_measure_is_cached_by_content(self, tmp_path):
        _tone(tmp_path / "a.wav", volume=0.3)
        track = _manifest(_track("a.wav")).tracks[0]
        first = track_loudness(tmp_path, track)
        cache = json.loads((tmp_path / LOUDNESS_CACHE).read_text(encoding="utf-8"))
        assert list(cache.values()) == [first]
        with patch("src.audio.music_library.measure_lufs") as measure:
            assert track_loudness(tmp_path, track) == first
        measure.assert_not_called()

    def test_a_latin1_tag_still_measures(self, tmp_path):
        import struct

        from src.audio.music_library import measure_lufs

        tone = _tone(tmp_path / "tone.wav", volume=0.3)
        # A RIFF INFO title in Latin-1, which FFmpeg prints as stored.
        title = b"Caf\xe9\0"
        info = b"INFO" + b"INAM" + struct.pack("<I", len(title)) + title
        data = bytearray(tone.read_bytes())
        data += b"LIST" + struct.pack("<I", len(info)) + info
        data[4:8] = struct.pack("<I", len(data) - 8)
        tone.write_bytes(bytes(data))
        assert measure_lufs(tone) is not None

    def test_the_manifests_gain_wins(self, tmp_path):
        _tone(tmp_path / "a.wav")
        track = _manifest({**_track("a.wav"), "gain_db": -3.5}).tracks[0]
        assert track_gain_db(tmp_path, track, -20.0) == -3.5

    def test_the_gain_reaches_the_music_filter(self, tmp_path):
        from src.video.assembler.audio_builder import AudioFilterBuilder
        from src.video.config_adapter import load_video_config_modular

        config = load_video_config_modular()
        config.audio_settings.music_lift.enabled = False
        config.audio_settings.music_volume_db = -18.0
        builder = AudioFilterBuilder(config)
        filters, _ = builder.build_audio_filters(None, 1, 10.0, music_gain_db=-4.25)
        assert any("volume=-22.25dB" in f for f in filters)


def _ctx(config, tmp_path: Path, overrides: dict | None = None):
    run_root = tmp_path / "outputs" / "B0TEST0009"
    (run_root / "assets").mkdir(parents=True)
    return SimpleNamespace(
        config=config,
        cli_overrides=overrides or {},
        product=ProductData(
            title="A thing", price="", url="", platform="test", asin="B0TEST0009"
        ),
        run_paths={"run_root": run_root, "assets_dir": run_root / "assets"},
        script="A calm explanation of a laptop port.",
        secrets={config.llm_settings.api_key_env_var: "x"},
        session=None,
    )


@pytest.fixture
def library_config(tmp_path):
    raw = _raw_config()
    folder = _library(
        tmp_path / "lib",
        [_track("a.wav"), _track("b.wav"), {**_track("u.wav", "up"), "gain_db": 2}],
    )
    raw["audio_settings"]["music_library"] = {"path": str(folder)}
    raw.setdefault("narrator_identity", {})["product"] = {"music_library": True}
    return _build(raw)


@pytest.mark.req("REQ-CNT-210")
class TestTheStep:
    def _run(self, ctx) -> dict[str, Any] | None:
        from src.video.producer.steps import _library_music

        with patch("src.audio.music_library.track_gain_db", return_value=1.5):
            return asyncio.run(_library_music(ctx))

    def test_the_identity_draws_the_least_recent_track(self, library_config, tmp_path):
        ctx = _ctx(library_config, tmp_path)
        store = choices_path(ctx.run_paths["run_root"].parent)
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(
            json.dumps({"product_id": "B0TEST0001", "music_track": "a.wav"}) + "\n",
            encoding="utf-8",
        )
        info = self._run(ctx)
        assert info is not None
        assert info["library_track"] == "b.wav"
        assert info["mood_source"] == "default"
        assert info["gain_db"] == 1.5
        assert info["author"] == "A. Maker" and info["license"] == "by"
        assert Path(info["path"]).is_file()

    def test_music_track_names_one(self, library_config, tmp_path):
        info = self._run(_ctx(library_config, tmp_path, {"music_track": "u"}))
        assert info is not None
        assert (info["library_track"], info["mood_source"]) == ("u.wav", "override")

    def test_an_ambiguous_name_stops_the_render(self, tmp_path):
        manifest = _manifest(_track("a/x.mp3"), _track("b/x.mp3"))
        assert manifest.track("a/x.mp3") is manifest.tracks[0]
        with pytest.raises(ValueError, match="matches more than one track"):
            manifest.track("x")

    def test_an_ambiguous_name_is_a_pipeline_error(self, tmp_path):
        raw = _raw_config()
        folder = _library(tmp_path / "lib", [_track("a/x.wav"), _track("b/x.wav")])
        raw["audio_settings"]["music_library"] = {"path": str(folder)}
        ctx = _ctx(_build(raw), tmp_path, {"music_track": "x"})
        with pytest.raises(PipelineError, match="matches more than one track"):
            self._run(ctx)

    def test_the_gain_reaches_the_assembler(self):
        import inspect

        from src.video.producer import steps

        assert steps._music_gain_db({"gain_db": -4.5}) == -4.5
        assert steps._music_gain_db({"name": "provider song"}) == 0.0
        assert steps._music_gain_db({"gain_db": True}) == 0.0
        source = inspect.getsource(steps.step_assemble_video)
        assert "music_gain_db = _music_gain_db(music_record)" in source
        assert "music_gain_db=music_gain_db," in source

    def test_an_unknown_name_stops_the_render(self, library_config, tmp_path):
        ctx = _ctx(library_config, tmp_path, {"music_track": "nope"})
        with pytest.raises(PipelineError, match="'nope' is not in the music library"):
            self._run(ctx)

    def test_without_the_library_the_step_is_not_used(self, tmp_path):
        from src.video.config_adapter import load_video_config_modular

        assert self._run(_ctx(load_video_config_modular(), tmp_path)) is None

    def test_the_choices_row_names_the_track(self, tmp_path):
        from src.video.render_choices import _music_track

        info = tmp_path / "music_choice.json"
        info.write_text(json.dumps({"library_track": "b.wav"}), encoding="utf-8")
        assert _music_track(info) == "b.wav"
        info.write_text(json.dumps({"name": "provider song"}), encoding="utf-8")
        assert _music_track(info) is None

    def test_the_cli_flag_reaches_the_overrides(self):
        from src.video.producer.cli import _build_cli_overrides, create_argument_parser

        args = create_argument_parser().parse_args(
            ["slideshow_stock", "--music-track", "u"]
        )
        assert _build_cli_overrides(args)["music_track"] == "u"


@pytest.mark.req("REQ-CNT-211")
class TestMoodFromScript:
    def _mood(self, config, tmp_path, answer: str) -> str | None:
        from src.video.producer.steps import _mood_from_script

        ctx = _ctx(config, tmp_path)
        with patch("src.ai.llm_client.call_llm", AsyncMock(return_value=answer)):
            return asyncio.run(_mood_from_script(ctx, ["calm", "up"]))

    def test_an_answer_in_the_list_is_used(self, library_config, tmp_path):
        assert self._mood(library_config, tmp_path, " Up.\n") == "up"

    def test_a_mood_with_an_underscore_or_a_digit_is_used(
        self, library_config, tmp_path
    ):
        from src.video.producer.steps import _mood_from_script

        ctx = _ctx(library_config, tmp_path)
        for answer, moods in (
            ("High_Energy.", ["high_energy"]),
            ("chill2", ["chill2"]),
        ):
            with patch("src.ai.llm_client.call_llm", AsyncMock(return_value=answer)):
                assert asyncio.run(_mood_from_script(ctx, moods)) == moods[0]

    def test_a_reply_without_choices_keeps_the_kinds_mood(
        self, library_config, tmp_path
    ):
        from src.video.producer.steps import _mood_from_script

        ctx = _ctx(library_config, tmp_path)
        failing = AsyncMock(side_effect=IndexError("list index out of range"))
        with patch("src.ai.llm_client.call_llm", failing):
            assert asyncio.run(_mood_from_script(ctx, ["calm"])) is None

    def test_an_answer_outside_the_list_keeps_the_kinds_mood(
        self, library_config, tmp_path
    ):
        assert self._mood(library_config, tmp_path, "melancholy") is None

    def test_the_step_uses_the_scripts_mood(self, library_config, tmp_path):
        from src.video.producer.steps import _library_music

        library_config.audio_settings.music_library.mood_from_script = True
        ctx = _ctx(library_config, tmp_path)
        with (
            patch("src.ai.llm_client.call_llm", AsyncMock(return_value="up")),
            patch("src.audio.music_library.track_gain_db", return_value=0.0),
        ):
            info = asyncio.run(_library_music(ctx))
        assert info is not None
        assert (info["library_track"], info["mood_source"]) == ("u.wav", "script")
