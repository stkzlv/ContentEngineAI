"""A scheduled post with no metadata file of its own borrows another's.

`schedule` auto-scheduling fell back to the scraped `data.json` while
`single` and the batches fell back to another platform's metadata, so a
platform whose optimized metadata was switched off posted the raw listing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.publisher.first_comment import first_comment_override
from src.publisher.metadata import load_platform_metadata
from src.publisher.models import Platform, RecurringSlot, ScheduleConfig
from src.publisher.schedule import ScheduleManager
from src.publisher.trial_reel import trial_override

PRODUCT = "B0FALLBACK"


def product_with(
    tmp_path: Path, files: dict[str, dict], data: str | None = None
) -> Path:
    product = tmp_path / PRODUCT
    product.mkdir()
    video = product / f"video_{PRODUCT}_slideshow.mp4"
    video.write_bytes(b"video")
    for name, record in files.items():
        (product / name).write_text(json.dumps(record))
    if data is None:
        data = json.dumps({"title": "Raw scraped listing", "description": "raw"})
    if data:
        (product / "data.json").write_text(data)
    return video


def captions(tmp_path: Path, video: Path, platforms: list[Platform]):
    manager = ScheduleManager(
        tmp_path / "schedule.json",
        ScheduleConfig(
            enabled=True,
            slots=[RecurringSlot("monday", "10:00:00", "UTC")],
            timezone="UTC",
        ),
    )
    return manager._captions_for(video, PRODUCT, platforms)


def record(title: str | None, caption: str) -> dict:
    return {"title": title, "description": caption, "hashtags": ["lamp"]}


@pytest.mark.req("REQ-CNT-137")
def test_a_platform_without_its_own_file_uses_another_platforms(
    tmp_path: Path,
) -> None:
    video = product_with(
        tmp_path, {"metadata_youtube.json": record("Optimized title", "yt")}
    )

    metas, titles, _ = captions(tmp_path, video, [Platform.TIKTOK, Platform.YOUTUBE])

    assert titles == {"tiktok": "Optimized title", "youtube": "Optimized title"}
    assert metas["tiktok"].description == "yt"


def test_a_platforms_own_file_wins(tmp_path: Path) -> None:
    video = product_with(
        tmp_path,
        {
            "metadata_youtube.json": record("YT title", "yt"),
            "metadata_tiktok.json": record(None, "tt"),
        },
    )

    metas, _, _ = captions(tmp_path, video, [Platform.TIKTOK])

    assert metas["tiktok"].description == "tt"


def test_borrowing_follows_the_order_and_keeps_a_title(tmp_path: Path) -> None:
    video = product_with(
        tmp_path,
        {
            "metadata_tiktok.json": record(None, "tt"),
            "metadata_instagram.json": record(None, "ig"),
        },
    )

    metas, titles, _ = captions(tmp_path, video, [Platform.YOUTUBE])

    assert metas["youtube"].description == "tt"
    assert titles == {"youtube": "Raw scraped listing"}


@pytest.mark.parametrize("data", ["", "{truncated"], ids=["missing", "garbled"])
def test_a_borrowed_title_survives_a_missing_listing(tmp_path: Path, data) -> None:
    video = product_with(
        tmp_path, {"metadata_tiktok.json": record(None, "tt")}, data=data
    )

    _, titles, _ = captions(tmp_path, video, [Platform.YOUTUBE, Platform.INSTAGRAM])

    assert titles["youtube"] == f"Product video for {PRODUCT}"


@pytest.mark.req("REQ-CMP-026", "REQ-CMP-014")
def test_a_product_with_nothing_on_disk_records_no_material_connection(
    tmp_path: Path,
) -> None:
    video = product_with(tmp_path, {}, data="")

    _, titles, carries = captions(tmp_path, video, [Platform.INSTAGRAM])

    assert titles["instagram"] == f"Product video for {PRODUCT}"
    assert carries == {"instagram": False}


FIELD_ONLY = [
    {"instagram_trial_reel": True},
    {"first_comment": {"youtube": "A question?"}},
    {"title": "A title alone", "description": ""},
    {"description": "#only #tags"},
    {"description": None},
    {"description": 7},
    ["not", "a", "mapping"],
]


@pytest.mark.req("REQ-PUB-179")
@pytest.mark.parametrize("unified", FIELD_ONLY)
def test_a_unified_file_with_no_description_leaves_the_platform_files(
    tmp_path: Path, unified
) -> None:
    video = product_with(
        tmp_path,
        {
            "metadata.json": unified,
            "metadata_youtube.json": record("YT title", "yt"),
            "metadata_tiktok.json": record(None, "tt"),
        },
    )

    metas, titles, _ = captions(tmp_path, video, [Platform.YOUTUBE, Platform.TIKTOK])

    assert metas["youtube"].description == "yt"
    assert metas["tiktok"].description == "tt"
    assert titles["youtube"] == "YT title"


@pytest.mark.req("REQ-PUB-179")
def test_a_unified_file_with_no_description_and_no_platform_file_takes_the_listing(
    tmp_path: Path,
) -> None:
    video = product_with(tmp_path, {"metadata.json": {"instagram_trial_reel": True}})

    metas, titles, _ = captions(tmp_path, video, [Platform.YOUTUBE])

    assert titles == {"youtube": "Raw scraped listing"}
    assert "raw" in metas["youtube"].description


@pytest.mark.req("REQ-PUB-099")
def test_a_unified_file_with_a_description_still_wins(tmp_path: Path) -> None:
    video = product_with(
        tmp_path,
        {
            "metadata.json": record("Unified title", "one caption"),
            "metadata_youtube.json": record("YT title", "yt"),
        },
    )

    metas, titles, _ = captions(tmp_path, video, [Platform.YOUTUBE, Platform.TIKTOK])

    assert {m.description for m in metas.values()} == {"one caption"}
    assert titles["youtube"] == "Unified title"


@pytest.mark.req("REQ-PUB-179", "REQ-PUB-161", "REQ-PUB-174")
def test_a_field_only_file_gives_one_caption_on_both_readers_and_keeps_its_fields(
    tmp_path: Path,
) -> None:
    targets = [Platform.YOUTUBE, Platform.TIKTOK, Platform.INSTAGRAM]
    video = product_with(
        tmp_path,
        {
            "metadata.json": {
                "instagram_trial_reel": True,
                "first_comment": {"youtube": "A question?"},
            },
            "metadata_youtube.json": record("YT title", "yt"),
            "metadata_tiktok.json": record(None, "tt"),
            "metadata_instagram.json": record(None, "ig"),
        },
    )

    scheduled, _, _ = captions(tmp_path, video, targets)

    for platform in targets:
        loaded = load_platform_metadata(PRODUCT, platform, tmp_path)
        assert loaded is not None
        assert loaded.description == scheduled[platform.value].description
        assert (loaded.title or "") == scheduled[platform.value].title
    assert trial_override(video.parent) is True
    assert first_comment_override(video.parent, "youtube") == (True, "A question?")
