"""Cleanup asks the provider about a scheduled post (REQ-PUB-052).

The local schedule says `scheduled` from the moment the provider accepted the
post, and keeps saying it after the post is deleted there or its upload fails.
Only the provider can say the video is still waiting to go out.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.publisher.cleanup import CleanupManager
from src.publisher.models import CleanupConfig, Platform
from src.utils.outputs_paths import durable_state_path

PRODUCT = "B0TEST0959"


@pytest.fixture
def outputs(tmp_path):
    out = tmp_path / "outputs"
    (out / PRODUCT).mkdir(parents=True)
    (out / PRODUCT / f"video_{PRODUCT}.mp4").write_bytes(b"v" * 2048)
    path = durable_state_path(out, "schedule.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "product_id": PRODUCT,
                        "platforms": ["youtube", "tiktok"],
                        "post_id": "post-959",
                        "status": "scheduled",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return out


def manager(outputs, get_status) -> CleanupManager:
    publisher = MagicMock()
    publisher.get_status = get_status
    config = CleanupConfig(
        enabled=True,
        verify_before_delete=True,
        require_all_platforms=True,
        archive_before_delete=False,
        keep_published_days=0,
    )
    return CleanupManager(outputs, config, publisher)


PLATFORMS = [Platform.YOUTUBE, Platform.TIKTOK]


async def test_a_post_the_provider_holds_counts(outputs):
    get_status = AsyncMock(return_value={"status": "scheduled", "media_count": 1})
    ok, statuses = await manager(outputs, get_status).verify_publication(
        PRODUCT, PLATFORMS, settle=False
    )
    assert ok is True
    assert statuses == {"youtube": "scheduled", "tiktok": "scheduled"}
    # One post carries both platforms: one call.
    get_status.assert_awaited_once_with("post-959")


async def test_a_post_the_provider_lost_keeps_the_directory(outputs, caplog):
    """A 404 comes back from the client as status `unknown`."""
    get_status = AsyncMock(
        return_value={"status": "unknown", "error_message": "404 Not Found"}
    )
    result = await manager(outputs, get_status).cleanup(PRODUCT, PLATFORMS)

    assert result["success"] is False
    assert "youtube=unknown" in str(result["message"])
    assert (outputs / PRODUCT).exists()


async def test_a_scheduled_post_with_no_media_keeps_the_directory(outputs):
    get_status = AsyncMock(return_value={"status": "scheduled", "media_count": 0})
    result = await manager(outputs, get_status).cleanup(PRODUCT, PLATFORMS)

    assert result["success"] is False
    assert "no_media" in str(result["message"])
    assert (outputs / PRODUCT).exists()


async def test_a_failing_status_call_keeps_the_directory(outputs):
    get_status = AsyncMock(side_effect=OSError("network down"))
    result = await manager(outputs, get_status).cleanup(PRODUCT, PLATFORMS)

    assert result["success"] is False
    assert (outputs / PRODUCT).exists()


async def _run_once(fn, _label):
    return await fn()


class TestTheClientReportsMedia:
    """`get_status` carries the media count cleanup reads."""

    async def test_media_items_are_counted(self):
        from src.publisher.late.client import LatePublisher

        post = SimpleNamespace(
            status="scheduled",
            scheduledFor=None,
            publishedAt=None,
            platforms=[],
            error=None,
            mediaItems=[SimpleNamespace(url="https://cdn.example/v.mp4")],
        )
        client = LatePublisher.__new__(LatePublisher)
        client._call_sdk = AsyncMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(post=post)
        )
        client._retry_with_backoff = _run_once  # type: ignore[method-assign]

        info = await client.get_status("post-959")
        assert info["status"] == "scheduled"
        assert info["media_count"] == 1

    async def test_no_media_items_count_zero(self):
        from src.publisher.late.client import LatePublisher

        post = SimpleNamespace(
            status="scheduled",
            scheduledFor=None,
            publishedAt=None,
            platforms=[],
            error=None,
            mediaItems=None,
        )
        client = LatePublisher.__new__(LatePublisher)
        client._call_sdk = AsyncMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(post=post)
        )
        client._retry_with_backoff = _run_once  # type: ignore[method-assign]

        info = await client.get_status("post-959")
        assert info["media_count"] == 0
