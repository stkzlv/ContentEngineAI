"""The music credit in the caption (REQ-CMP-027).

A track whose licence requires attribution is credited on its own line after
the description, for provider and library tracks alike; a CC0 track, a
public-domain one and a local stock file add nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.audio.licence import credit_line
from src.publisher.metadata import load_platform_metadata
from src.publisher.models import Platform, PublishMetadata
from src.publisher.schedule import metadata_from_file

pytestmark = pytest.mark.req("REQ-CMP-027")

JAMENDO_BY = {
    "source": "Jamendo",
    "name": "Quiet Hours",
    "author": "Test Artist",
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "url": "https://www.jamendo.com/track/1",
}
LIBRARY_BY_SA = {
    "source": "Library",
    "name": "calm-01",
    # A manifest's attribution is the whole credit, as written by its owner.
    "author": "Calm One by Library Artist",
    "license": "by-sa",
    "url": "https://creativecommons.org/licenses/by-sa/4.0/",
}
CC0 = {**JAMENDO_BY, "license": "http://creativecommons.org/publicdomain/zero/1.0/"}


class TestTheLine:
    def test_a_provider_track_under_cc_by(self):
        assert credit_line(JAMENDO_BY) == (
            'Music: "Quiet Hours" by Test Artist, CC BY '
            "(https://www.jamendo.com/track/1)"
        )

    def test_a_library_track_uses_its_attribution_as_written(self):
        assert credit_line(LIBRARY_BY_SA) == (
            "Music: Calm One by Library Artist, CC BY-SA "
            "(https://creativecommons.org/licenses/by-sa/4.0/)"
        )

    @pytest.mark.parametrize(
        "licence",
        [
            "http://creativecommons.org/publicdomain/zero/1.0/",
            "CC0",
            "https://creativecommons.org/publicdomain/mark/1.0/",
        ],
    )
    def test_a_free_track_adds_nothing(self, licence):
        assert credit_line({**JAMENDO_BY, "license": licence}) == ""

    def test_a_local_file_adds_nothing(self):
        local = {
            "source": "Local",
            "name": "stock",
            "author": "Unknown",
            "license": "Local File",
            "url": "",
        }
        assert credit_line(local) == ""

    def test_an_unreadable_licence_is_still_credited(self):
        track = {**JAMENDO_BY, "license": "Unknown", "author": "Unknown"}
        assert credit_line(track) == (
            'Music: "Quiet Hours" (https://www.jamendo.com/track/1)'
        )

    def test_a_library_track_with_no_usable_attribution_is_still_credited(self):
        track = {**LIBRARY_BY_SA, "author": "Unknown"}
        assert credit_line(track).startswith('Music: "calm-01", CC BY-SA (')

    def test_the_free_art_licence_is_named(self):
        track = {**JAMENDO_BY, "license": "http://artlibre.org/licence/lal/en/"}
        assert ", Free Art License (" in credit_line(track)

    def test_whitespace_in_a_field_stays_on_one_line(self):
        track = {**JAMENDO_BY, "name": "Quiet\nHours "}
        assert "\n" not in credit_line(track)


class TestTheCaption:
    def _meta(self, **kw: Any) -> PublishMetadata:
        return PublishMetadata(
            platform=Platform.TIKTOK,
            title=None,
            description="A short description.",
            hashtags=["tech"],
            product_id="B0TEST0001",
            **kw,
        )

    def test_the_credit_follows_the_description(self):
        content = self._meta(music_credit="Music: credit").format_content()
        parts = content.split("\n\n")
        assert parts[-3:] == [
            "A short description.",
            "Music: credit",
            "#tech #B0TEST0001",
        ]

    def test_no_credit_no_line(self):
        content = self._meta().format_content()
        assert "Music" not in content

    def test_the_clamp_trims_the_description_not_the_credit(self):
        credit = credit_line(JAMENDO_BY)
        meta = PublishMetadata(
            platform=Platform.TIKTOK,
            title=None,
            description="word " * 600,
            music_credit=credit,
        )
        clamped = meta.clamped_for([Platform.TIKTOK])
        content = clamped.format_content()
        assert credit in content
        assert len(content) <= 2200


def _write(root: Path, name: str, record: dict[str, Any]) -> Path:
    path = root / name
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


class TestThePublisherReadsIt:
    RECORD = {
        "title": "A title",
        "description": "A short description.",
        "hashtags": ["tech"],
        "music_credit": "Music: credit",
    }

    def test_the_loader(self, tmp_path):
        (tmp_path / "B0TEST0001").mkdir()
        _write(tmp_path / "B0TEST0001", "metadata.json", self.RECORD)
        meta = load_platform_metadata("B0TEST0001", Platform.YOUTUBE, tmp_path)
        assert meta is not None
        assert "Music: credit" in meta.format_content()

    def test_the_schedule_path(self):
        meta = metadata_from_file(self.RECORD, "B0TEST0001", Platform.TIKTOK)
        assert "Music: credit" in meta.format_content()

    def test_the_schedule_repair_path(self):
        broken = {**self.RECORD, "title": ""}
        meta = metadata_from_file(broken, "B0TEST0001", Platform.YOUTUBE)
        assert "Music: credit" in meta.format_content()


def _ctx(tmp_path: Path, enabled: bool = True) -> SimpleNamespace:
    root = tmp_path / "B0TEST0001"
    (root / "temp").mkdir(parents=True)

    @contextlib.asynccontextmanager
    async def measure_step(*_a: Any, **_k: Any):
        yield

    return SimpleNamespace(
        config=SimpleNamespace(
            description_settings=SimpleNamespace(
                enabled=True, music_credit=enabled, target_platforms=[]
            ),
            audio_settings=SimpleNamespace(
                freesound_api_key_env_var="FREESOUND_API_KEY",
                freesound_search_query="calm",
                background_music_paths=[],
                music_search_budget_sec=10,
                allowed_music_licenses=["cc0", "by"],
                freesound_max_search_duration_sec=60,
                freesound_max_results=5,
            ),
        ),
        product=SimpleNamespace(title="A thing", asin="B0TEST0001"),
        performance=SimpleNamespace(measure_step=measure_step),
        secrets={},
        session=None,
        voiceover_duration=10.0,
        run_paths={
            "run_root": root,
            "assets_dir": root / "assets",
            "music_info_file": root / "temp" / "music_choice.json",
        },
    )


def _records(ctx: SimpleNamespace) -> dict[str, dict[str, Any]]:
    root = ctx.run_paths["run_root"]
    return {
        p.name: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(root.glob("metadata*.json"))
    }


class TestTheProducerStampsIt:
    def _seed(self, ctx: SimpleNamespace) -> None:
        root = ctx.run_paths["run_root"]
        _write(root, "metadata.json", {"description": "d"})
        _write(root, "metadata_youtube.json", {"description": "d", "title": "t"})

    def _music_step(self, ctx: SimpleNamespace, library: dict | None, found=None):
        from src.video.producer import steps

        manager = MagicMock()
        manager.find_music = AsyncMock(return_value=found)
        with (
            patch.object(steps, "_library_music", AsyncMock(return_value=library)),
            patch.object(steps, "_build_audio_providers", return_value=[]),
            patch.object(steps, "AudioManager", return_value=manager),
        ):
            asyncio.run(steps.step_download_music(ctx))

    def test_a_library_track_is_credited_in_every_file(self, tmp_path):
        ctx = _ctx(tmp_path)
        self._seed(ctx)
        self._music_step(ctx, dict(LIBRARY_BY_SA))
        records = _records(ctx)
        assert set(records) == {"metadata.json", "metadata_youtube.json"}
        for record in records.values():
            assert record["music_credit"] == credit_line(LIBRARY_BY_SA)

    def test_a_provider_track_is_credited(self, tmp_path):
        ctx = _ctx(tmp_path)
        self._seed(ctx)
        self._music_step(ctx, None, found=dict(JAMENDO_BY))
        assert _records(ctx)["metadata.json"]["music_credit"].startswith(
            'Music: "Quiet Hours"'
        )

    def test_a_cc0_track_clears_the_last_credit(self, tmp_path):
        ctx = _ctx(tmp_path)
        self._seed(ctx)
        self._music_step(ctx, dict(LIBRARY_BY_SA))
        self._music_step(ctx, None, found=dict(CC0))
        for record in _records(ctx).values():
            assert "music_credit" not in record

    def test_no_track_clears_the_last_credit(self, tmp_path):
        ctx = _ctx(tmp_path)
        self._seed(ctx)
        self._music_step(ctx, dict(LIBRARY_BY_SA))
        self._music_step(ctx, None, found=None)
        assert "music_credit" not in _records(ctx)["metadata.json"]

    def test_no_track_removes_the_last_run_s_music_record(self, tmp_path):
        # The assembler mixes whatever the record names, so a record left
        # behind would mix an uncredited track.
        ctx = _ctx(tmp_path)
        self._seed(ctx)
        self._music_step(ctx, dict(LIBRARY_BY_SA))
        assert ctx.run_paths["music_info_file"].exists()
        self._music_step(ctx, None, found=None)
        assert not ctx.run_paths["music_info_file"].exists()

    def test_the_switch_turns_it_off(self, tmp_path):
        ctx = _ctx(tmp_path, enabled=False)
        self._seed(ctx)
        self._music_step(ctx, dict(LIBRARY_BY_SA))
        assert "music_credit" not in _records(ctx)["metadata.json"]

    def test_the_description_step_reads_the_run_s_track(self, tmp_path):
        from src.video.producer import steps

        ctx = _ctx(tmp_path)
        self._seed(ctx)
        ctx.run_paths["music_info_file"].write_text(
            json.dumps(JAMENDO_BY), encoding="utf-8"
        )
        with patch.object(steps, "_check_existing_metadata", return_value=True):
            asyncio.run(steps.step_generate_description(ctx))
        assert _records(ctx)["metadata.json"]["music_credit"] == credit_line(JAMENDO_BY)

    def test_the_description_step_leaves_the_record_without_a_music_file(
        self, tmp_path
    ):
        from src.video.producer import steps

        ctx = _ctx(tmp_path)
        _write(ctx.run_paths["run_root"], "metadata.json", {"music_credit": "kept"})
        with patch.object(steps, "_check_existing_metadata", return_value=True):
            asyncio.run(steps.step_generate_description(ctx))
        assert _records(ctx)["metadata.json"]["music_credit"] == "kept"
